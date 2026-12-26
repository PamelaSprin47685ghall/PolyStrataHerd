#include "policy.hpp"
#include "decode.hpp"
#include "history.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <functional>

#include <herd/patch.hpp>
#include "engine.hpp"
#include "qwen35.hpp"
#if !defined(STRATA_GPU_METAL)
#include "qwen4.hpp"
#include "lfm2moe.hpp"
#include "strata/poly/kernels.hpp"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result" // Pinned upstream HIP error helper.
#include "runtime.hpp"
#pragma GCC diagnostic pop
#endif
#include "inkling2.hpp"
#include <leapquant/gdn_leap_gpu.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
namespace herd::grouped_moe {
bool musa_sym_pp_bgen_step(strata::poly::Engine& e, void* session,
                           const void* slots_vec, int slot_count,
                           bool (*is_eos_fn)(const void*, int32_t)) noexcept __attribute__((weak));
bool musa_sym_pp_bgen_failed() noexcept __attribute__((weak));
}
#endif

namespace {
using herd::batch_copy::Proposal;
using herd::batch_copy::max_slots;
using strata::poly::Engine;
using strata::poly::Qwen35;
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<int32_t>;

// The pinned GCC/Itanium ABI for main.cpp's anonymous Slot. Use byte access
// for the private fields; held itself is a std::vector<int32_t> in both TUs.
struct SamplingLayout {
    float temperature, top_p, min_p;
    int top_k, penalty_last_n;
    float penalty_repeat, penalty_freq, penalty_present;
    unsigned long long seed;
};
struct SlotLayout {
    bool active, stop;
    int32_t next;
    long long produced, max_new;
    SamplingLayout sampling;
    std::mt19937_64 rng;
    Tokens held;
    std::vector<float> first;
    Clock::time_point t0;
};
static_assert(sizeof(SlotLayout) == 0xa40 && offsetof(SlotLayout, sampling) == 0x18);

constexpr std::size_t slots_capture = 4 * sizeof(void*);
constexpr char module[] = "batch-copy-draft";
constexpr char step_symbol[] = "_ZZN12_GLOBAL__N_1L5serveERNS_7SessionEENKUlvE0_clEv";
constexpr char serve_symbol[] = "_ZN12_GLOBAL__N_1L5serveERNS_7SessionE";
constexpr char session_symbol[] = "_ZN12_GLOBAL__N_17SessionC1ERN6strata4poly6EngineESt6vectorIiSaIiEERKNS_10CacheFlagsEi";
constexpr char eos_symbol[] = "_ZNK12_GLOBAL__N_17Session6is_eosEi";
constexpr char alloc_symbol[] = "_ZN6strata4poly6Engine5allocEv";
constexpr char guess_symbol[] = "_ZNK6strata4poly6Engine13steps_guessesEv";
#if !defined(STRATA_GPU_METAL)
constexpr char open_symbol[] = "_ZN6strata4poly6Engine4openERKNS0_7OptionsE";
#endif
constexpr char generate_symbol[] =
    "_ZN12_GLOBAL__N_17Session8generateIZNS_L5serveERS0_EUliE1_ZNS_L5serveES2_EUllldbE_EENS0_6ResultERKSt6vectorIiSaIiEERKNS_8PicturesEillRKNS_8SamplingERKSt6atomicIbET_T0_PKSt8functionIFblEEb";
constexpr char state_symbol[] = "_ZNK6strata4poly6Engine9seq_stateEiPKf";

// A non-trivial by-value std::vector is passed by invisible reference on this ABI.
void (*original_session)(void*, Engine*, Tokens*, const void*, int) = nullptr;
#if !defined(STRATA_GPU_METAL)
std::unique_ptr<Engine> (*original_open)(const strata::poly::Options&) = nullptr;

std::unique_ptr<Engine> open_engine(const strata::poly::Options& o) {
    const char* nocopy = std::getenv("HERD_BATCH_COPY_NOCOPY");
    const bool disabled = nocopy && std::strcmp(nocopy, "1") == 0;
    const char* batch_mtp_env = std::getenv("STRATA_BATCH_MTP");
    const bool env_mtp = batch_mtp_env && std::strcmp(batch_mtp_env, "1") == 0;
#if defined(STRATA_USE_HIP)
    const char* rocm_tp2_env = std::getenv("HERD_ROCM_SYM_TP2");
    const bool rocm_sym_tp2 = rocm_tp2_env && rocm_tp2_env[0] == '1' && rocm_tp2_env[1] == '\0';
    const char* rocm_pp_env = std::getenv("HERD_ROCM_SYM_PP");
    const bool rocm_sym_pp = rocm_pp_env && rocm_pp_env[0] == '1' && rocm_pp_env[1] == '\0';
    const char* rocm_tp3_env = std::getenv("HERD_ROCM_SYM_TP3");
    const bool rocm_sym_tp3 = rocm_tp3_env && rocm_tp3_env[0] == '1' && rocm_tp3_env[1] == '\0';
#else
    constexpr bool rocm_sym_tp2 = false;
    constexpr bool rocm_sym_pp = false;
    constexpr bool rocm_sym_tp3 = false;
#endif
    if (!disabled && !rocm_sym_tp2 && !rocm_sym_pp && !rocm_sym_tp3 && o.batch > 0 && o.window > 1 && o.draft && !o.batch_mtp && !env_mtp &&
        o.draft_model.empty() && o.layer_split.empty()) {
        const strata::poly::Shards file(o.model);
        const auto* arch = file.get("general.architecture");
        if (arch && arch->s == "qwen4exp") {
            auto adj = o;
            adj.draft = false;
            return original_open(adj);
        }
    }
    return original_open(o);
}
#endif
int (*original_serve)(void*) = nullptr;
bool (*original_step)(const void*) = nullptr;
void (*original_alloc)(Engine*) = nullptr;
bool (*original_guesses)(const Engine*) = nullptr;
float* (*original_seq_state)(const Engine*, int, const float*) = nullptr;
bool (*is_eos)(const void*, int32_t) = nullptr;
using Between = std::function<bool(int64_t)>;
struct Result {
    int64_t produced, resume, read, gave_way, guessed, guessed_right;
    double prompt_ms, decode_ms;
    const char* finish;
};
// SysV register/memory arguments for the two reference-capturing lambdas.
using Generate = Result (*)(void*, const Tokens&, const void*, int32_t, int64_t,
    int64_t, const SamplingLayout&, const std::atomic<bool>&, void*, void*, const Between*, bool);
Generate original_generate = nullptr;
void* (*original_dmalloc)(Engine*, size_t, const char*) = nullptr;
void (*original_widen)(Engine*) = nullptr;
void (*original_router)(Engine*, const strata::poly::Layer&, int) = nullptr;
thread_local Engine* lean_alloc = nullptr;
bool (*original_try_pop)(void*, std::string&) = nullptr;
bool (*original_pop_for)(void*, std::string&, double) = nullptr;
bool (*original_writing)(const void*) = nullptr;
bool (*original_parse_gen)(const std::string&, long long&, SamplingLayout&, int32_t&, int64_t&,
                           std::string&, Tokens&, bool&, std::vector<uint64_t>&, const Tokens*) = nullptr;
constexpr size_t co_read_offset = 0x48e8, co_done_offset = 0x4900, pieces_offset = 0x48a0;

bool trace_enabled() {
    const char* v = std::getenv("HERD_BATCH_COPY_TRACE");
    return v && std::strcmp(v, "1") == 0;
}

bool prefill_over_decode_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_PREFILL_OVER_DECODE");
        if (!v || !*v) return true; // default ON
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 &&
               std::strcmp(v, "false") != 0 && std::strcmp(v, "none") != 0;
    }();
    return enabled;
}

thread_local bool in_prefill_over_decode = false;

struct SlotDraft {
    std::optional<herd::batch_copy::History> history;
    Clock::time_point since;
    Proposal proposal;
};
struct Serving {
    void* session;
    Engine* engine;
    int lookup;
    int width;
    bool trace;
    int admission = -1;
    bool pending_co = false;
    const void* slot_vector = nullptr;
    std::array<SlotDraft, max_slots> slots{};
};
struct Settings { void* session; Engine* engine; int lookup; };
thread_local Settings configured{};
thread_local Serving* serving = nullptr;
thread_local const Engine* verifying = nullptr;
thread_local void* prefill_session = nullptr;
thread_local const void* prefill_slot_vector = nullptr;

[[noreturn]] void refuse(const char* reason) {
    std::fprintf(stderr, "[herd] batch-copy-draft: %s\n", reason);
    std::abort();
}

template <class T> T get(const void* object, std::size_t offset) {
    T value;
    std::memcpy(&value, static_cast<const std::byte*>(object) + offset, sizeof(value));
    return value;
}
template <class T> void put(std::byte* object, std::size_t offset, const T& value) {
    std::memcpy(object + offset, &value, sizeof(value));
}

struct Slot {
    std::byte* data;
    bool active() const { return get<bool>(data, offsetof(SlotLayout, active)); }
    bool stop() const { return get<bool>(data, offsetof(SlotLayout, stop)); }
    int32_t next() const { return get<int32_t>(data, offsetof(SlotLayout, next)); }
    long long produced() const { return get<long long>(data, offsetof(SlotLayout, produced)); }
    long long max_new() const { return get<long long>(data, offsetof(SlotLayout, max_new)); }
    Clock::time_point started() const { return get<Clock::time_point>(data, offsetof(SlotLayout, t0)); }
    Tokens& held() const { return *reinterpret_cast<Tokens*>(data + offsetof(SlotLayout, held)); }
    std::vector<float>& first() const {
        return *reinterpret_cast<std::vector<float>*>(data + offsetof(SlotLayout, first));
    }
    bool greedy() const {
        const auto s = get<SamplingLayout>(data, offsetof(SlotLayout, sampling));
        return s.temperature <= 0.f && (s.penalty_last_n == 0 ||
            (s.penalty_repeat == 1.f && s.penalty_freq == 0.f && s.penalty_present == 0.f));
    }
    void finish(int b, const char* reason) const {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - started()).count();
        std::printf("BDONE %d %lld %s %.1f\n", b, produced(), reason, ms);
        put(data, offsetof(SlotLayout, active), false);
    }
    bool emit(int b, int32_t t, const Serving& run) const {
        const auto n = produced() + 1;
        put(data, offsetof(SlotLayout, produced), n);
        put(data, offsetof(SlotLayout, next), t);
        std::printf("BT %d %d\n", b, t);
        const char* reason = is_eos(run.session, t) ? "stop" : stop() ? "cancel" :
            n >= max_new() || std::ssize(held()) + 2 > run.engine->max_context() ? "length" : nullptr;
        if (reason) finish(b, reason);
        return !reason;
    }
};

std::span<std::byte> contiguous_slots(const void* vec, int n);

// Prefill and Decode are strictly non-overlapping in time under prefill-over-decode.
// This allows memory union sharing across prefill working scratch and decode buffers.
struct PrefillGuard {
    const bool active;
    int paused_slots = 0;
    PrefillGuard() : active(prefill_over_decode_enabled()) {
        if (!active) return;
        in_prefill_over_decode = true;
        const void* slot_vec = serving && serving->slot_vector ? serving->slot_vector : prefill_slot_vector;
        const Engine* eng = serving && serving->engine ? serving->engine : configured.engine;
        if (slot_vec && eng && eng->sequences() > 1) {
            const int n = eng->sequences() - 1;
            auto slots = contiguous_slots(slot_vec, n);
            for (int b = 0; b < n; ++b) {
                Slot sl{slots.data() + size_t(b) * sizeof(SlotLayout)};
                if (sl.active()) ++paused_slots;
            }
        }
        if (std::getenv("HERD_SEAM_TRACE")) {
            std::fprintf(stderr, "[herd] prefill over decode: prefill active (paused %d decode slot(s))\n",
                         paused_slots);
        }
    }
    ~PrefillGuard() {
        if (!active) return;
        in_prefill_over_decode = false;
        if (std::getenv("HERD_SEAM_TRACE")) {
            std::fprintf(stderr, "[herd] prefill over decode: prefill complete, resuming decode\n");
        }
    }
};

bool inkling(const Engine& e) { return dynamic_cast<const strata::poly::Inkling2*>(&e) != nullptr; }

bool eligible(const Engine& e) {
    const bool extra_model =
#if !defined(STRATA_GPU_METAL)
        dynamic_cast<const strata::poly::Qwen4*>(&e) || dynamic_cast<const strata::poly::Lfm2Moe*>(&e);
#else
        false;
#endif
    const bool model = ((dynamic_cast<const Qwen35*>(&e) && e.opt_.draft) || inkling(e) || extra_model);
    return model && e.opt_.batch > 0 && e.opt_.window > 1 &&
        herd::batch_copy::compatible_model(!e.opt_.draft_model.empty()) && !e.draft_ && !e.block_guess_ && !e.split_ &&
        e.opt_.kv_resident == 0 && !e.opt_.dump;
}

void allocate(Engine* e) {
    if (!eligible(*e) || inkling(*e)) return original_alloc(e);
    // Qwen4 uses Engine::step for its HC stream packing, sequence-local PLE
    // history and compressed attention metadata. The Sage fast path does not
    // carry that architecture-specific state.
    const bool lean = herd::batch_copy::lean_decode(*e);
    const bool lean_capable = herd::batch_copy::lean_decode_eligible(*e);
    struct Scope { ~Scope() { lean_alloc = nullptr; } } scope;
    if (lean) lean_alloc = e;
    // Native step sizing covers snapshot stride (including LeapQuant), logits,
    // and MoE scratch. Do not set draft_, which owns MTP weights and hn_.
    e->opt_.batch_mtp = true;
    // Shrink staging only when experts are already fully cached; shrinking
    // stage_mib before cache fill disables stage_read_mib widening on partial
    // residency cards (e.g. 8 GiB RTX 3070 Ti) and stalls batched prefill.
    if (lean && e->opt_.stage_mib == 0 && e->opt_.stage_read_mib < 0) e->opt_.stage_mib = 16;
    original_alloc(e);
    const auto rows = std::min(e->step_rows_alone(), 2 * e->opt_.batch);
    if (lean_capable || rows > std::max(e->opt_.window, e->opt_.batch + 1)) {
        // Unlike the native MTP logit arena, upstream's position arrays are not
        // sized for paired rows. Graphs capture these addresses, so widen once.
        // Note: all_cached() is false here because expert cache is filled later;
        // reserve VerifyBatch space whenever lean decode is structurally eligible.
        auto bytes = std::size_t(rows) * 2 * sizeof(long long);
        if (lean_capable && !herd::batch_copy::generic_decode(*e)) {
            int n_gdn_batches = 0;
            if (const auto* q4 = dynamic_cast<const strata::poly::Qwen4*>(e)) {
                n_gdn_batches = q4->n_gdn_ + (q4->has_ple_ && q4->runs(q4->ple_layer_) ? 1 : 0);
            } else {
                n_gdn_batches = static_cast<const strata::poly::Qwen35*>(e)->n_gdn_;
            }
            bytes = herd::batch_copy::verifier_positions(*e) * sizeof(long long) +
                    std::size_t(n_gdn_batches) * sizeof(herd::leapquant::VerifyBatch);
        }
        e->at_ = static_cast<long long*>(e->dmalloc(bytes, "batch copy positions"));
        e->h_at_ = static_cast<long long*>(e->hmalloc(bytes, "batch copy positions"));
    }
    if (lean) return;
    // step() has one unconditional MTP-output copy for each guessed row.
    // All copies are ordered on the same stream and nobody reads the output.
    e->step_h_ = static_cast<float*>(e->dmalloc(3 * std::size_t(e->n_embd_) * sizeof(float), "batch copy output sink"));
}

void* dmalloc(Engine* e, size_t bytes, const char* name) {
    if (e == lean_alloc && !herd::batch_copy::generic_decode(*e) && std::strcmp(name, "the recurrent state") == 0) {
        const size_t recurrent = e->rec_n_ * sizeof(float);
        if (e->snap_places_ > 1 && !e->snap_ && bytes == size_t(e->snap_places_) * recurrent) {
            // Native window keep already replays committed rows after the nearest
            // saved state. Keep its first rollback point without changing the
            // window size or allocating unused cohort recurrent copies.
            e->snap_places_ = 1;
            return original_dmalloc(e, recurrent, name);
        }
        if (bytes == size_t(e->opt_.batch + 1) * recurrent) {
            const size_t lean = herd::batch_copy::verifier_bytes(*e);
            if (trace_enabled()) std::fprintf(stderr, "[herd-batch-copy] verifier_bytes=%zu\n", lean);
            return original_dmalloc(e, lean, "staged GDN verifier");
        }
    }
    return original_dmalloc(e, bytes, name);
}

void widen(Engine* e) {
    if (!(serving && serving->engine == e && !inkling(*e) && e->all_cached())) original_widen(e);
}

void router(Engine* e, const strata::poly::Layer& layer, int n) {
    if (herd::batch_copy::in_cohort(*e))
        e->router_scores(layer, n);
    else
        original_router(e, layer, n);
}

Result generate(void* self, const Tokens& ids, const void* pictures, int32_t pad, int64_t turn,
                int64_t max_new, const SamplingLayout& sampling, const std::atomic<bool>& stop,
                void* on_token, void* on_progress, const Between* between, bool prefill) {
    const auto run = [&](const Between* cb) {
        return original_generate(self, ids, pictures, pad, turn, max_new, sampling, stop,
                                 on_token, on_progress, cb, prefill);
    };
    if (self != prefill_session) return run(between);

    PrefillGuard prefill_guard;

    if (!between) return run(between);
    Engine* const co_engine = (serving && serving->session == self) ? serving->engine : configured.engine;
    if (!co_engine || configured.session != self || !herd::batch_copy::text_only(ids.data(), ids.size())) {
        // Image prompts bypass batch-copy co-read while still honoring
        // prefill-over-decode preemption.
        return run(prefill_over_decode_enabled() ? nullptr : between);
    }
    auto* session_bytes = static_cast<std::byte*>(self);
    const auto& co = *reinterpret_cast<const std::vector<Engine::CoRead>*>(session_bytes + co_read_offset);
    if (co.empty()) {
        if (prefill_over_decode_enabled()) {
            // Prefill over decode: do not pass between to original_generate,
            // so prefill runs at full engine capacity without interleaved decode steps.
            return run(nullptr);
        }
        return run(between);
    }
    auto& e = *co_engine;
    if (herd::batch_copy::co_read_on_device(e)) {
        // Co-read's layer-major path spills activations to the host between
        // every layer. With all experts resident it has no uploads to amortize.
        // Stay in the ordinary device-resident prompt path, once per sequence;
        // serve will finish the last rows and publish the cohort in one step.
        auto& pending = *reinterpret_cast<std::vector<Engine::CoRead>*>(session_bytes + co_read_offset);
        auto requested = std::move(pending);
        pending.clear();
        const int home = e.bound();
        struct Restore { Engine& e; int slot; ~Restore() { e.hold(slot); } } restore{e, home};
        const int64_t calls = (int64_t(ids.size()) + e.max_rows() - 1) / e.max_rows();
        put(session_bytes, pieces_offset, int(calls));
        auto result = run(prefill_over_decode_enabled() ? nullptr : between);
        if (std::strcmp(result.finish, "cancel") == 0) return result;
        const std::function<bool(int, int)> keep_reading = [&](int, int) { return !stop.load(); };
        std::vector<const int32_t*> toks(requested.size());
        std::vector<int> lens(requested.size());
        for (size_t i = 0; i < requested.size(); ++i) {
            toks[i] = requested[i].tokens;
            lens[i] = requested[i].n;
        }
        e.hold(home);
        const bool home_ready = !ids.empty() && e.images_.empty() && e.pos() == std::ssize(ids);
        const auto plan = herd::batch_copy::plan_co_prefix_with_home(
            home_ready ? ids.data() : nullptr, home_ready ? int(ids.size()) : 0,
            toks.data(), lens.data(), requested.size());
        const auto read_slice = [&](int seq, const int32_t* ptr, int count) {
            if (count <= 0) return true;
            e.hold(seq);
            return e.read(ptr, count, nullptr, 0, &keep_reading);
        };
        if (!plan.home_indices.empty()) {
            std::vector<uint8_t> copied(requested.size(), 0);
            const size_t base_idx = plan.home_indices[0];
            e.copy_seq(home, requested[base_idx].seq);
            copied[base_idx] = 1;
            int read_pos = int(ids.size());
            for (size_t s = 0; s < plan.home_tail_splits.size(); ++s) {
                const int split_end = plan.home_tail_splits[s];
                if (split_end > read_pos) {
                    if (!read_slice(requested[base_idx].seq, requested[base_idx].tokens + read_pos, split_end - read_pos)) {
                        e.end_read();
                        result.finish = "cancel";
                        return result;
                    }
                    read_pos = split_end;
                }
                for (const size_t k : plan.home_copy_targets[s]) {
                    e.copy_seq(requested[base_idx].seq, requested[k].seq);
                    copied[k] = 1;
                }
            }
            for (size_t m = 1; m < plan.home_indices.size(); ++m) {
                const size_t idx = plan.home_indices[m];
                if (!copied[idx]) e.copy_seq(home, requested[idx].seq);
                const int off = plan.tail_offset[idx];
                if (!read_slice(requested[idx].seq, requested[idx].tokens + off, requested[idx].n - off)) {
                    e.end_read();
                    result.finish = "cancel";
                    return result;
                }
            }
        }
        if (!plan.fresh_indices.empty()) {
            if (!plan.fresh_plan.base_splits.empty()) {
                const size_t base_idx = plan.fresh_indices[0];
                int read_pos = 0;
                for (size_t s = 0; s < plan.fresh_plan.base_splits.size(); ++s) {
                    const int split_end = plan.fresh_plan.base_splits[s];
                    if (split_end > read_pos) {
                        if (!read_slice(requested[base_idx].seq, requested[base_idx].tokens + read_pos, split_end - read_pos)) {
                            e.end_read();
                            result.finish = "cancel";
                            return result;
                        }
                        read_pos = split_end;
                    }
                    for (const size_t local_k : plan.fresh_plan.copy_targets[s]) {
                        e.copy_seq(requested[base_idx].seq, requested[plan.fresh_indices[local_k]].seq);
                    }
                }
                for (size_t m = 1; m < plan.fresh_indices.size(); ++m) {
                    const size_t idx = plan.fresh_indices[m];
                    const int off = plan.tail_offset[idx];
                    if (!read_slice(requested[idx].seq, requested[idx].tokens + off, requested[idx].n - off)) {
                        e.end_read();
                        result.finish = "cancel";
                        return result;
                    }
                }
            } else {
                for (const size_t idx : plan.fresh_indices) {
                    if (!read_slice(requested[idx].seq, requested[idx].tokens, requested[idx].n)) {
                        e.end_read();
                        result.finish = "cancel";
                        return result;
                    }
                }
            }
        }
        e.end_read();
        put(session_bytes, co_done_offset, true);
        if ((serving && serving->trace) || trace_enabled())
            std::fprintf(stderr, "[herd-batch-copy] prefills=%zu resident=%d/%d cpu=%lld home=%zu\n",
                         requested.size() + 1, e.cached_experts(), e.total_experts(),
                         static_cast<long long>(e.stats_.cpu_experts), plan.home_indices.size());
        return result;
    }
    bool complete = false;
    // The audited first callback runs only after a successful piece. Keep the
    // native cancellation/BYIELD handling but never let a later empty BCO
    // piece discard an earlier success.
    Between tracked = [&](int64_t at) {
        complete |= get<bool>(self, co_done_offset);
        if (prefill_over_decode_enabled()) {
            // Prefill over decode: do not invoke (*between)(at), preventing decode step interleaving
            return true;
        }
        return (*between)(at);
    };
    // A qualified cohort fits the native max_read guard. Do not fragment the
    // lead into a second pass or decode existing requests before this cohort's
    // once-only prefix pass finishes. Native read still polls STOP per layer.
    const int64_t calls = (int64_t(ids.size()) + e.max_rows() - 1) / e.max_rows();
    put(session_bytes, pieces_offset, int(calls));
    auto result = run(&tracked);
    if (std::strcmp(result.finish, "cancel") == 0)
        put(session_bytes, co_done_offset, false);
    else if (complete)
        put(session_bytes, co_done_offset, true);
    return result;
}

#if defined(__MUSA_BUILD__)
// Wave DF2-DUAL C2: fail-closed opt-in HERD_MUSA_DF2_DUAL (default OFF; invalid values
// abort). Parsing is duplicated in grouped-moe seams.cpp (TU boundary, no shared
// header in scope); the run-time loop is musa_sym_pp_bgen_df2_tiktok there.
bool musa_df2_dual_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DF2_DUAL");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-batch-copy] FATAL: invalid HERD_MUSA_DF2_DUAL='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

bool musa_dual_batch_mtp_enabled(const Engine* e0) noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCH_MTP");
        return !(v && v[0] == '0');
    }();
    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;
    const Engine* e1 = e0->next_.get();
    if (!e1 || e1->next_ || e1->device_ != 1 || !e1->hn_) return false;
    // Wave DF2-DUAL: with HERD_MUSA_DF2_DUAL=1 a DF2 block_guess_ e1 (draft_==false)
    // passes this gate; default OFF keeps the legacy shape bit-identical.
    const bool df2_dual = musa_df2_dual_enabled();
    if (df2_dual && e1->block_guess_ && !e0->block_guess_) {
        // DF2 dual beat loop is dispatched separately by grouped-moe; MTP
        // guesses must stay off for the DF2 shape so a declined DF2 gate falls
        // back to the generic no-draft path instead of the MTP TikTok path.
        return false;
    }
    if (!e1->draft_ || e0->draft_ || e0->block_guess_ || e1->block_guess_ ||
        !e0->batch_heads() || !e1->batch_heads()) return false;
    if (e0->opt_.window < 2 || e1->opt_.window < 2) return false;
    if (e0->rec_n_ > 0 && !e0->step_snap_ && (!e0->snap_ || e0->snap_places_ <= 0)) return false;
    if (e1->rec_n_ > 0 && !e1->step_snap_ && (!e1->snap_ || e1->snap_places_ <= 0)) return false;
    return true;
}
#elif defined(STRATA_USE_HIP)
bool rocm_sym_tp2_batch_mtp_enabled(const Engine* e0) noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_SYM_TP2");
        const char* pp = std::getenv("HERD_ROCM_SYM_PP");
        const char* tp3 = std::getenv("HERD_ROCM_SYM_TP3");
        const bool tp2_on = v && v[0] == '1' && v[1] == '\0';
        const bool pp_on = pp && pp[0] == '1' && pp[1] == '\0';
        const bool tp3_on = tp3 && tp3[0] == '1' && tp3[1] == '\0';
        return tp2_on && !pp_on && !tp3_on;
    }();
    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;
    const Engine* e1 = e0->next_.get();
    if (!e1 || e1->next_ || e1->device_ != 1 || !e0->draft_ || !e1->draft_ || !e0->hn_ || !e1->hn_) return false;
    if (e0->block_guess_ || e1->block_guess_ || !e0->batch_heads() || !e1->batch_heads()) return false;
    if (e0->opt_.window < 2 || e1->opt_.window < 2) return false;
    if (e0->rec_n_ > 0 && !e0->step_snap_) return false;
    if (e1->rec_n_ > 0 && !e1->step_snap_) return false;
    return true;
}

bool rocm_sym_pp_batch_mtp_enabled(const Engine* e0) noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_SYM_PP");
        const char* tp2 = std::getenv("HERD_ROCM_SYM_TP2");
        const char* tp3 = std::getenv("HERD_ROCM_SYM_TP3");
        const bool pp_on = v && v[0] == '1' && v[1] == '\0';
        const bool tp2_on = tp2 && tp2[0] == '1' && tp2[1] == '\0';
        const bool tp3_on = tp3 && tp3[0] == '1' && tp3[1] == '\0';
        return pp_on && !tp2_on && !tp3_on;
    }();
    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;
    const Engine* e1 = e0->next_.get();
    if (!e1 || e1->next_ || e1->device_ != 1 || e0->draft_ || !e1->draft_ || !e1->hn_) return false;
    if (e0->block_guess_ || e1->block_guess_ || !e0->batch_heads() || !e1->batch_heads()) return false;
    if (e0->opt_.window < 2 || e1->opt_.window < 2) return false;
    if (e0->rec_n_ > 0 && !e0->step_snap_ && (!e0->snap_ || e0->snap_places_ <= 0)) return false;
    if (e1->rec_n_ > 0 && !e1->step_snap_ && (!e1->snap_ || e1->snap_places_ <= 0)) return false;
    return true;
}

bool rocm_sym_tp3_batch_mtp_enabled(const Engine* e0) noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_SYM_TP3");
        const char* tp2 = std::getenv("HERD_ROCM_SYM_TP2");
        const char* pp = std::getenv("HERD_ROCM_SYM_PP");
        const bool tp3_on = v && v[0] == '1' && v[1] == '\0';
        const bool tp2_on = tp2 && tp2[0] == '1' && tp2[1] == '\0';
        const bool pp_on = pp && pp[0] == '1' && pp[1] == '\0';
        return tp3_on && !tp2_on && !pp_on;
    }();
    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;
    const Engine* e1 = e0->next_.get();
    if (!e1 || !e1->next_ || e1->device_ != 1) return false;
    const Engine* e2 = e1->next_.get();
    if (!e2 || e2->next_ || e2->device_ != 2) return false;
    const Engine* trio[3] = {e0, e1, e2};
    for (int r = 0; r < 3; ++r) {
        const Engine* er = trio[r];
        if (!er->draft_ || !er->hn_ || er->block_guess_ || !er->batch_heads() || er->opt_.window < 2) {
            return false;
        }
        if (er->rec_n_ > 0 && !er->step_snap_) return false;
    }
    return true;
}
#endif

bool steps_guesses(const Engine* e) {
#if defined(__MUSA_BUILD__)
    if (musa_dual_batch_mtp_enabled(e)) return true;
#elif defined(STRATA_USE_HIP)
    if (rocm_sym_tp2_batch_mtp_enabled(e) || rocm_sym_pp_batch_mtp_enabled(e) || rocm_sym_tp3_batch_mtp_enabled(e)) {
        return true;
    }
#endif
    return verifying == e || original_guesses(e);
}
float* seq_state(const Engine* e, int s, const float* p) {
    // A CPU-expert step can finish one half's logits on the engine's aside
    // thread. Detect the sink from the engine, not scheduler thread-local state.
    if (!p && !e->draft_ && e->in_step_ && e->step_h_) return e->step_h_;
    return original_seq_state(e, s, p);
}

void session(void* self, Engine* e, Tokens* eos, const void* flags, int lookup) {
    original_session(self, e, eos, flags, lookup);
    configured = {self, e, lookup};
}

int serve(void* self) {
    if (configured.session != self) refuse("serve did not receive the audited Session ABI");
    struct PrefillScope {
        ~PrefillScope() {
            prefill_session = nullptr;
            prefill_slot_vector = nullptr;
        }
    } prefill_scope;
    prefill_session = self;
    Engine* e = configured.engine;
    const char* nocopy = std::getenv("HERD_BATCH_COPY_NOCOPY");
    const int width = nocopy && std::strcmp(nocopy, "1") == 0 ? 0 :
        herd::batch_copy::width(configured.lookup, e->max_window());
    const bool lean = herd::batch_copy::lean_decode(*e);
    const bool generic = herd::batch_copy::generic_decode(*e);
    if (!eligible(*e)) {
        if (width && trace_enabled() && e->opt_.batch > 0 &&
            (e->draft_ || e->block_guess_ || !e->opt_.draft_model.empty()))
            std::fprintf(stderr, "[herd-batch-copy] bypass=native-drafter\n");
        return original_serve(self);
    }
    if (!width && !lean) return original_serve(self);
    if (!inkling(*e) && ((!generic || e->rec_n_ > 0) && !e->step_snap_)) refuse("missing recurrent snapshot scratch");
    if (!inkling(*e) && !generic && !lean && !e->step_h_) refuse("missing verifier scratch");
    Serving run{self, e, configured.lookup, width, trace_enabled()};
    struct Scope { ~Scope() { serving = nullptr; } } scope;
    serving = &run;
    return original_serve(self);
}

std::span<std::byte> contiguous_slots(const void* vec, int n) {
    // GNU libstdc++ lays vector's begin and end pointers first; verify the
    // extent before touching any Slot field in the pinned serve ABI.
    auto* begin = get<std::byte*>(vec, 0);
    auto* end = get<std::byte*>(vec, sizeof(void*));
    const auto bytes = static_cast<std::size_t>(n) * sizeof(SlotLayout);
    if (reinterpret_cast<std::uintptr_t>(end) - reinterpret_cast<std::uintptr_t>(begin) != bytes)
        refuse("BGEN slot vector does not match the audited ABI");
    return {begin, bytes};
}

// Observe ingress, but do not consume/reorder it. The native serve loop still
// validates requests and owns BGEN bookkeeping, sampling, output and finish.
void note_line(const std::string& line) {
    if (!serving) return;
    auto& run = *serving;
    run.admission = -1;
    if (line.starts_with("BCO ")) {
        run.pending_co = true;
        return;
    }
    if (line.empty() || line == "QUIT" || line.starts_with("BSTOP ") || line.starts_with("BYIELD")) return;
    const bool co = std::exchange(run.pending_co, false);
    if (co || !line.starts_with("BGEN ")) return;
    char* end = nullptr;
    const auto index = std::strtol(line.c_str() + 5, &end, 10);
    if (end != line.c_str() + 5 && index >= 0 && index < serving->engine->opt_.batch)
        serving->admission = int(index);
}
bool try_pop(void* lines, std::string& line) {
    const bool ready = original_try_pop(lines, line);
    if (ready) note_line(line);
    return ready;
}
bool pop_for(void* lines, std::string& line, double ms) {
    const bool ready = original_pop_for(lines, line, ms);
    if (ready) note_line(line);
    return ready;
}
bool writing(const void* closure) {
    const void* vec = get<const void*>(closure, 0);
    prefill_slot_vector = vec;
    if (serving) serving->slot_vector = vec;
    return original_writing(closure);
}
bool parse_gen(const std::string& line, long long& max_new, SamplingLayout& sampling, int32_t& pad,
               int64_t& turn, std::string& file, Tokens& ids, bool& prefill,
               std::vector<uint64_t>& img_keys, const Tokens* bin_ids) {
    const bool parsed = original_parse_gen(line, max_new, sampling, pad, turn, file, ids, prefill, img_keys, bin_ids);
    if (!serving || serving->admission < 0 || !parsed || max_new != 1 || prefill || turn != -1 || !file.empty())
        return parsed;
    auto& run = *serving;
    const int slot = std::exchange(run.admission, -1);
    auto& e = *run.engine;
    if (!run.slot_vector || !herd::batch_copy::lean_decode(e) || !e.all_cached() || ids.size() < 2 ||
        std::ssize(ids) >= e.max_context() || ids.back() < 0 || ids.back() >= e.n_vocab()) return parsed;
    const auto bytes = contiguous_slots(run.slot_vector, e.opt_.batch);
    Slot target{bytes.data() + size_t(slot) * sizeof(SlotLayout)};
    const auto& held = target.held();
    if (target.active() || held.size() + 1 != ids.size() ||
        (e.bound_ == slot + 1 ? e.pos_ : e.seqs_[size_t(slot + 1)].pos) != std::ssize(held) ||
        !std::equal(held.begin(), held.end(), ids.begin())) return parsed;

    // Complete an already-held prefix in its own sequence. Publish via the
    // native Slot::first representation: serve emits the same response
    // as when this exact prompt was co-read, with no transfer through seq 0.
    const int seq = slot + 1;
    try {
        herd::batch_copy::cohort_step(e, &seq, &ids.back(), 1, nullptr, nullptr, false);
    } catch (const strata::poly::KvFull&) {
        return parsed;  // no row was run; native admission handles the limit
    }
    const float* logits = e.logits_of(0);
    target.first().assign(logits, logits + e.n_vocab());
    target.held().push_back(ids.back());
    if (run.trace)
        std::fprintf(stderr, "[herd-batch-copy] warm_in_place slot=%d prefix=%zu resident=%d/%d\n",
                     slot, ids.size() - 1, e.cached_experts(), e.total_experts());
    return parsed;
}

int prepare(Slot sl, SlotDraft& sd, const Serving& run, long long remaining) {
    const auto& held = sl.held();
    const auto limit = herd::batch_copy::draft_output_room(remaining, run.width);
    if (limit <= 0 || sl.stop() || !herd::batch_copy::pair_fits(held.size(), run.engine->max_context())) {
        sd.proposal.clear();
        return 0;
    }
    if (!sd.history) sd.history.emplace(run.lookup, 64, run.engine->max_context());
    if (sd.since != sl.started()) {
        if (sd.history->size()) sd.history->reset();
        sd.since = sl.started();
        sd.proposal.clear();
    }
    if (sd.history->size() < held.size()) {
        const auto from = sd.history->size();
        sd.history->append(held.data() + from, held.size() - from);
    }
    if (sd.proposal.pending()) return 0;
    const int32_t anchor = sl.next();
    sd.proposal.begin = 0;
    sd.proposal.end = sd.history->propose_after(&anchor, 1, static_cast<int>(limit), sd.proposal.ids.data());
    return sd.proposal.end;
}

bool step(const void* closure) {
    if (in_prefill_over_decode) {
        // Prefill over decode fail-safe: suspend all decode steps during prefill.
        return true;
    }
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
    if (configured.engine && configured.engine->split_ && configured.engine->next_ &&
        herd::grouped_moe::musa_sym_pp_bgen_step) {
        const int slot_count = configured.engine->sequences() - 1;
        if (slot_count > 0 &&
            herd::grouped_moe::musa_sym_pp_bgen_step(*configured.engine, configured.session,
                                                     get<const void*>(closure, slots_capture),
                                                     slot_count, is_eos)) {
            return true;
        }
        if (slot_count > 0 && herd::grouped_moe::musa_sym_pp_bgen_failed &&
            herd::grouped_moe::musa_sym_pp_bgen_failed()) {
            std::printf("ERR TP3 batch step failed\n");
            std::fflush(stdout);
            return false;
        }
    }
#endif
    if (!serving) return original_step(closure);
    auto& run = *serving;
    auto& e = *run.engine;
    const int slot_count = e.sequences() - 1;
    const auto slots = contiguous_slots(get<const void*>(closure, slots_capture), slot_count);
    const auto slot = [&](int b) { return Slot{slots.data() + std::size_t(b) * sizeof(SlotLayout)}; };
    int n = 0;
    std::array<int, max_slots> seqs, kept;
    std::array<int32_t, max_slots> feed, guesses;
    std::array<int32_t, 3 * max_slots> chains;
    bool greedy = true;
    for (int b = 0; b < slot_count; ++b) {
        const auto sl = slot(b);
        if (!sl.active()) continue;
        greedy = greedy && sl.greedy();
        seqs[n] = b + 1;
        feed[n++] = sl.next();
    }
    if (!n) return true;
    if (!greedy) {
        // A non-draft step may consume a token from a pending chain. Discard
        // the chain, not its committed history, before returning to upstream.
        for (auto& sd : run.slots) sd.proposal.clear();
        return original_step(closure);
    }
    if (inkling(e)) {
        std::array<int, max_slots> proposals{}, counts{};
        int total = 0;
        for (int i = 0; i < n; ++i) {
            const int b = seqs[i] - 1;
            const auto sl = slot(b);
            auto& sd = run.slots[b];
            proposals[i] = prepare(sl, sd, run, sl.max_new() - sl.produced());
            counts[i] = herd::batch_copy::draft_room(sl.held().size(), e.max_context(),
                std::min(sd.proposal.end - sd.proposal.begin, run.width));
            total += counts[i];
        }
        if (!total) return original_step(closure);
        const int home = e.bound();
        struct Restore { Engine& e; int home; ~Restore() { e.hold(home); } } restore{e, home};
        try {
            for (int i = 0; i < n; ++i) {
                const int b = seqs[i] - 1;
                const auto sl = slot(b);
                auto& draft = run.slots[b].proposal;
                const int proposed = proposals[i];
                const int offered = counts[i];
                std::array<int32_t, herd::batch_copy::max_drafts + 1> tokens{};
                tokens[0] = feed[i];
                for (int j = 0; j < offered; ++j) tokens[j + 1] = draft.ids[draft.begin + j];
                e.hold(seqs[i]);
                e.eval_picks();
                e.window(tokens.data(), offered + 1);
                sl.held().push_back(feed[i]);
                const int accepted = herd::batch_copy::accept_chain(draft, offered,
                    [&](int j) { return e.picked(j); },
                    [&](int32_t token) { return sl.emit(b, token, run); },
                    [&](int32_t token) { sl.held().push_back(token); });
                e.keep(1 + accepted);
                if (!offered) draft.clear();
                if (run.trace)
                    std::fprintf(stderr, "[herd-batch-copy] active=%d proposed=%d offered=%d accepted=%d rewound=%d resident=%d/%d inkling_window=1 slot=%d\n",
                                 n, proposed, offered, accepted, offered - accepted,
                                 e.cached_experts(), e.total_experts(), b);
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "strata-poly: batch: %s\n", error.what());
            std::printf("ERR %s\n", error.what());
            std::fflush(stdout);
            return false;
        }
        std::fflush(stdout);
        return true;
    }
    const bool lean = herd::batch_copy::lean_decode(e);
    if (lean && !e.all_cached()) return original_step(closure);
    const bool multi = lean && herd::batch_copy::multi_decode(e);
    int room = run.width ? std::max(0, (lean ? herd::batch_copy::cohort_capacity(e) : e.step_rows_alone()) - n) : 0;
    if (room <= 0 && !lean) return original_step(closure);
    int proposed = 0, pairs = 0;
    try {
        std::array<int, max_slots> available{}, assigned{};
        std::array<long long, max_slots> produced, remaining;
        for (int i = 0; i < n; ++i) {
            guesses[i] = -1;
            const int b = seqs[i] - 1;
            const auto sl = slot(b);
            produced[i] = sl.produced();
            if (room == 0) continue;
            remaining[i] = sl.max_new() - produced[i];
            auto& sd = run.slots[b];
            proposed += prepare(sl, sd, run, remaining[i]);
            const auto context_room = std::max<long long>(0, e.max_context() - std::ssize(sl.held()) - 1);
            available[i] = std::min<long long>(sd.proposal.end - sd.proposal.begin, context_room);
            available[i] = herd::batch_copy::draft_room(sl.held().size(), e.max_context(), available[i]);
        }
        herd::batch_copy::schedule_cohort_drafts(available.data(), produced.data(), remaining.data(), n, room,
                                                multi, e.opt_.graphs && !e.prompt_scratch_, assigned.data(), n < slot_count);
        for (int i = 0; i < n; ++i) {
            if (!assigned[i]) continue;
            const auto& proposal = run.slots[seqs[i] - 1].proposal;
            guesses[i] = proposal.front();
            for (int j = 0; j < assigned[i]; ++j) chains[3 * i + j] = proposal.ids[proposal.begin + j];
            pairs += assigned[i];
        }
        if (!pairs && !lean) return original_step(closure);
        struct Scope { ~Scope() { verifying = nullptr; } } scope;
        verifying = &e;
        if (lean) {
            herd::batch_copy::cohort_step(e, seqs.data(), feed.data(), n, pairs ? chains.data() : nullptr,
                                            pairs ? assigned.data() : nullptr, true);
        } else {
            e.step_picks();
            e.step(seqs.data(), feed.data(), n, guesses.data());
        }
        int accepted = 0, checked = 0, rewound = 0;
        for (int i = 0, row = 0; i < n; ++i) {
            const int b = seqs[i] - 1;
            const auto sl = slot(b);
            auto& draft = run.slots[b].proposal;
            sl.held().push_back(feed[i]);
            const int offered = assigned[i];
            const int accepted_rows = herd::batch_copy::accept_chain(draft, offered,
                [&](int j) { return e.picked(row + j); },
                [&](int32_t token) { return sl.emit(b, token, run); },
                [&](int32_t token) { sl.held().push_back(token); });
            row += 1 + offered;
            kept[i] = 1 + accepted_rows;
            checked += offered;
            accepted += accepted_rows;
            rewound += offered - accepted_rows;
            if (!offered) draft.clear();
        }
        if (pairs) {
            if (lean) herd::batch_copy::cohort_keep(e, seqs.data(), chains.data(), assigned.data(), n, kept.data());
            else e.keep_step(kept.data());
        }
        if (run.trace) {
            uint32_t offers = 0, keeps = 0, active_slots = 0;
            for (int i = 0; i < n; ++i) {
                offers |= uint32_t(assigned[i]) << (2 * i);
                keeps |= uint32_t(kept[i] - 1) << (2 * i);
                active_slots |= 1u << (seqs[i] - 1);
            }
            std::fprintf(stderr, "[herd-batch-copy] active=%d proposed=%d offered=%d accepted=%d pairs=%d rewound=%d bonus=%d resident=%d/%d cpu=%lld graphs=%zu v2=%d slots=%x offers=%x keeps=%x\n",
                         n, proposed, checked, accepted, pairs, rewound, accepted,
                         e.cached_experts(), e.total_experts(), static_cast<long long>(e.stats_.cpu_experts),
                         e.step_used_.size(), multi, active_slots, offers, keeps);
        }
    } catch (const strata::poly::KvFull& error) {
        // Only step()'s coverage preflight throws KvFull; no rows were run.
        // Retry the ordinary anchors: speculative coverage need not fit.
        for (auto& sd : run.slots) sd.proposal.clear();
        if (run.trace) std::fprintf(stderr, "[herd-batch-copy] speculative coverage: %s\n", error.what());
        return original_step(closure);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "strata-poly: batch: %s\n", error.what());
        std::printf("ERR %s\n", error.what());
        std::fflush(stdout);
        return false;
    }
    std::fflush(stdout);
    return true;
}

void* required(const char* symbol) {
    void* target = herd::resolve(symbol);
    if (!target) {
        std::fprintf(stderr, "[herd] batch-copy-draft: required symbol %s not found\n", symbol);
        std::abort();
    }
    return target;
}

#if !defined(STRATA_GPU_METAL)
using strata::poly::Lfm2Moe;
void (*original_lfm_conv)(Lfm2Moe*, Lfm2Moe::Block&, int) = nullptr;

void lfm_conv(Lfm2Moe* e, Lfm2Moe::Block& b, int n) {
    if (!herd::batch_copy::in_cohort(*e)) return original_lfm_conv(e, b, n);
    const auto* rows = e->rows_of_;
    if (std::none_of(rows, rows + n, [](const auto& row) { return row.snap != nullptr; }))
        return original_lfm_conv(e, b, n);

    // LFM2's native row path does not write Row::snap. Use the same
    // shortconv kernel with its snapshot output for each sequence's anchor.
    const int d = e->n_embd_;
    e->lin(b.in_proj, e->xn_, e->proj_, n, e->xq_);
    for (int i = 0; i < n;) {
        const auto& row = rows[i];
        const int count = i + 1 < n && rows[i + 1].seq == row.seq ? 2 : 1;
        auto* snap = row.snap ? row.snap + (b.past - e->state_) : nullptr;
        strata::poly::shortconv(e->proj_ + size_t(i) * 3 * d, e->seq_state(row.seq, b.past),
                               strata::poly::fp(b.conv), e->cv_ + size_t(i) * d, d, count, e->st_,
                               snap, e->rec_n_, snap ? 1u : 0u);
        i += count;
    }
    e->lin(b.wo, e->cv_, e->ao_, n);
}
#endif

int register_seams() {
    is_eos = reinterpret_cast<decltype(is_eos)>(required(eos_symbol));
    const struct { const char* symbol; const char* name; void* replacement; void** origin; } entries[] = {
        {session_symbol, "batch-copy-draft.session", herd::raw(&session), reinterpret_cast<void**>(&original_session)},
        {serve_symbol, "batch-copy-draft.serve", herd::raw(&serve), reinterpret_cast<void**>(&original_serve)},
        {step_symbol, "batch-copy-draft.step", herd::raw(&step), reinterpret_cast<void**>(&original_step)},
        {alloc_symbol, "batch-copy-draft.alloc", herd::raw(&allocate), reinterpret_cast<void**>(&original_alloc)},
        {generate_symbol, "batch-copy-draft.generate", herd::raw(&generate), reinterpret_cast<void**>(&original_generate)},
        {"_ZN12_GLOBAL__N_15Lines7try_popERNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE", "batch-copy-draft.try_pop", herd::raw(&try_pop), reinterpret_cast<void**>(&original_try_pop)},
        {"_ZN12_GLOBAL__N_15Lines7pop_forERNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEd", "batch-copy-draft.pop_for", herd::raw(&pop_for), reinterpret_cast<void**>(&original_pop_for)},
        {"_ZZN12_GLOBAL__N_1L5serveERNS_7SessionEENKUlvE_clEv", "batch-copy-draft.writing", herd::raw(&writing), reinterpret_cast<void**>(&original_writing)},
        {"_ZN12_GLOBAL__N_1L9parse_genERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERxRNS_8SamplingERiRlRS5_RSt6vectorIiSaIiEERbRSE_ImSaImEEPKSG_", "batch-copy-draft.parse_gen", herd::raw(&parse_gen), reinterpret_cast<void**>(&original_parse_gen)},
        {"_ZN6strata4poly6Engine7dmallocEmPKc", "batch-copy-draft.verifier_alloc", herd::raw(&dmalloc), reinterpret_cast<void**>(&original_dmalloc)},
        {"_ZN6strata4poly6Engine11widen_stageEv", "batch-copy-draft.stage", herd::raw(&widen), reinterpret_cast<void**>(&original_widen)},
        {"_ZN6strata4poly6Engine10moe_routerERKNS0_5LayerEi", "batch-copy-draft.router", herd::raw(&router), reinterpret_cast<void**>(&original_router)},
        {guess_symbol, "batch-copy-draft.steps_guesses", herd::raw(&steps_guesses), reinterpret_cast<void**>(&original_guesses)},
        {state_symbol, "batch-copy-draft.seq_state", herd::raw(&seq_state), reinterpret_cast<void**>(&original_seq_state)},
#if !defined(STRATA_GPU_METAL)
        {open_symbol, "batch-copy-draft.open", herd::raw(&open_engine), reinterpret_cast<void**>(&original_open)},
        {"_ZN6strata4poly7Lfm2Moe4convERNS1_5BlockEi", "batch-copy-draft.lfm_conv", herd::raw(&lfm_conv), reinterpret_cast<void**>(&original_lfm_conv)},
#endif
    };
    for (const auto& entry : entries)
        (void)herd::add_for(module, entry.name, required(entry.symbol), entry.replacement, entry.origin, nullptr);
    return std::size(entries);
}
}  // namespace

HERD_MODULE(batch_copy_draft, "batch-copy-draft", "Per-slot suffix drafting in greedy strata-poly BGEN", nullptr,
            false, nullptr, register_seams, nullptr)
