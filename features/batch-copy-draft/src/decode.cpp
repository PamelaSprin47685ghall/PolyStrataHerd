#include "decode.hpp"
#include "policy.hpp"

#include "qwen35.hpp"
#include "qwen4.hpp"
#if !defined(STRATA_GPU_METAL)
#include "lfm2moe.hpp"
#endif
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result" // Pinned upstream HIP error helper.
#include "runtime.hpp"
#pragma GCC diagnostic pop
#include <leapquant/gdn_leap_gpu.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <herd/env.hpp>

// Optional sibling features remain independently selectable. These entry points
// report whether their corresponding seams are live, not just linked.
namespace herd::hachi {
void prepare_batch_step(strata::poly::Engine&, const int*, int, const int32_t*) __attribute__((weak));
void prepare_batch_step_v2(strata::poly::Engine&, const int*, int, uint32_t) __attribute__((weak));
bool multi_draft_active_v2(const strata::poly::Engine&) __attribute__((weak));
bool plan_batch_graph(strata::poly::Engine&, const strata::poly::Engine::Row*, int, int,
                      std::vector<int>&) __attribute__((weak));
void clear_batch_graph() __attribute__((weak));
}
namespace herd::leapquant {
bool batch_verifier_live() __attribute__((weak));
std::size_t leap_gdn_verify_bytes(int, int, int) __attribute__((weak));
std::size_t leap_gdn_verify_bytes_v2(int, int, int) __attribute__((weak));
void prepare_batch_verifier_v2(strata::poly::Qwen35&, VerifyBatch*, VerifyBatch*, const int*, int, uint32_t) __attribute__((weak));
void settle_batch_verifier_v2(strata::poly::Qwen35&, const int*, int, uint32_t, uint32_t) __attribute__((weak));
void settle_batch_verifier(strata::poly::Qwen35&, const int*, int, unsigned, unsigned) __attribute__((weak));
void prepare_batch_verifier(strata::poly::Qwen35&, VerifyBatch*, VerifyBatch*, const int*, int,
                            unsigned) __attribute__((weak));
void prepare_batch_verifier_v2(strata::poly::Qwen4&, VerifyBatch*, VerifyBatch*, const int*, int, uint32_t) __attribute__((weak));
void settle_batch_verifier_v2(strata::poly::Qwen4&, const int*, int, uint32_t, uint32_t) __attribute__((weak));
void settle_batch_verifier(strata::poly::Qwen4&, const int*, int, unsigned, unsigned) __attribute__((weak));
void prepare_batch_verifier(strata::poly::Qwen4&, VerifyBatch*, VerifyBatch*, const int*, int,
                            unsigned) __attribute__((weak));
void clear_batch_verifier() __attribute__((weak));
}

namespace herd::batch_copy {
using namespace strata::poly;
using herd::leapquant::VerifyBatch;

namespace {
bool is_qwen4(const Engine& e) { return dynamic_cast<const Qwen4*>(&e) != nullptr; }
bool is_qwen35(const Engine& e) { return dynamic_cast<const Qwen35*>(&e) != nullptr; }

std::size_t ple_verifier_bytes(const Engine& e) {
    if (const auto* q4 = dynamic_cast<const Qwen4*>(&e)) {
        if (q4->has_ple_ && q4->runs(q4->ple_layer_)) {
            return std::size_t(VerifyBatch::kMax) * std::size_t(q4->hc_dim_) * sizeof(float);
        }
    }
    return 0;
}
} // namespace

bool generic_decode(const Engine& e) {
#if defined(STRATA_GPU_METAL)
    (void)e;
    return false;
#else
    const bool extra = dynamic_cast<const Lfm2Moe*>(&e);
    return extra &&
        e.opt_.batch > 0 && e.opt_.batch <= VerifyBatch::kMax && !e.draft_ && !e.block_guess_ &&
        !e.split_ && !e.opt_.kv_resident && !e.opt_.dump && e.opt_.prompt_batch >= e.opt_.batch;
#endif
}

bool co_read_on_device(const Engine& e) {
    return e.all_cached() && !e.split_ && !e.opt_.kv_resident && !e.opt_.dump &&
        e.opt_.batch > 0 && e.opt_.prompt_batch >= e.opt_.batch;
}

bool lean_decode_eligible(const Engine& e) {
    if (generic_decode(e)) return true;
    const bool supported = is_qwen35(e) ||
#if !defined(STRATA_GPU_METAL)
        is_qwen4(e);
#else
        false;
#endif
    return !e.split_ && !e.opt_.kv_resident && !e.opt_.dump &&
        e.opt_.batch > 0 && e.opt_.prompt_batch >= e.opt_.batch &&
        !e.draft_ && !e.block_guess_ && supported &&
        leapquant::batch_verifier_live && leapquant::batch_verifier_live();
}

bool lean_decode(const Engine& e) {
    if (generic_decode(e)) return true;
    return co_read_on_device(e) && lean_decode_eligible(e);
}

bool multi_decode(const Engine& e) {
    const bool have_v2 = is_qwen4(e)
        ? (leapquant::leap_gdn_verify_bytes_v2 &&
           static_cast<void (*)(Qwen4&, VerifyBatch*, VerifyBatch*, const int*, int, uint32_t)>(leapquant::prepare_batch_verifier_v2) &&
           static_cast<void (*)(Qwen4&, const int*, int, uint32_t, uint32_t)>(leapquant::settle_batch_verifier_v2) &&
           leapquant::clear_batch_verifier)
        : (leapquant::leap_gdn_verify_bytes_v2 &&
           static_cast<void (*)(Qwen35&, VerifyBatch*, VerifyBatch*, const int*, int, uint32_t)>(leapquant::prepare_batch_verifier_v2) &&
           static_cast<void (*)(Qwen35&, const int*, int, uint32_t, uint32_t)>(leapquant::settle_batch_verifier_v2) &&
           leapquant::clear_batch_verifier);
    return e.opt_.batch <= 8 && multi_draft_enabled(e.opt_.batch,
        hachi::prepare_batch_step_v2 && hachi::multi_draft_active_v2,
        hachi::multi_draft_active_v2 && hachi::multi_draft_active_v2(e),
        have_v2,
        leapquant::batch_verifier_live && leapquant::batch_verifier_live());
}

int cohort_capacity(const Engine& e) {
    // The pinned engine sizes GPU MoE scratch via card_rows(), not step_rows_alone().
    return draft_row_capacity(e.opt_.batch, e.rows_, e.step_rows_alone(),
                              e.card_rows() / std::max(e.n_used_, 1), multi_decode(e));
}

std::size_t verifier_bytes(const Engine& e) {
    if (generic_decode(e)) return 0;
    int n_gdn = 0, v_heads = 0, conv_dim = 0;
    if (const auto* q4 = dynamic_cast<const Qwen4*>(&e)) {
        n_gdn = q4->n_gdn_;
        v_heads = q4->v_heads_;
        conv_dim = q4->conv_dim_;
    } else {
        const auto& q = static_cast<const Qwen35&>(e);
        n_gdn = q.n_gdn_;
        v_heads = q.v_heads_;
        conv_dim = q.conv_dim_;
    }
    const std::size_t base = multi_decode(e)
        ? leapquant::leap_gdn_verify_bytes_v2(n_gdn, v_heads, conv_dim)
        : std::size_t(n_gdn) * leapquant::leap_gdn_verify_bytes(e.opt_.batch, v_heads, conv_dim);
    return base + ple_verifier_bytes(e);
}

std::size_t verifier_positions(const Engine& e) {
    return 2 * size_t(std::max(e.opt_.window, cohort_capacity(e)));
}

namespace {
thread_local const Engine* active_cohort = nullptr;
constexpr int max_rows = 2 * VerifyBatch::kMax;

int64_t slot_position(const Engine& e, int s) {
    return s == e.bound_ ? e.pos_ : e.seqs_[s].pos;
}

void cover_slot(Engine& e, int slot, int64_t end) {
#if defined(STRATA_USE_HIP)
    // Native cover and the HIP SAW4 cover seam only update the reach when
    // these rows are already mapped. SAW4's separate code planes still get
    // their own preflight below. Don't rebind all layer pointers for this case.
    auto& seq = e.seqs_[slot];
    const bool bound = slot == e.bound_;
    if (end <= (bound ? e.kv_rows_ : seq.kv_rows)) {
        auto& reach = bound ? e.kv_reach_ : seq.kv_reach;
        reach = std::max(reach, end);
        return;
    }
#endif
    e.hold(slot);
    e.cover(end);
}

bool route_cached_experts(Engine& e, int rows) {
    if (!e.all_cached()) return false;
    if (!e.d_slots_ || rows * e.n_used_ > e.card_rows() || e.opt_.dump || e.ecard_)
        return false;
    if (e.h_slots_.empty()) return e.card_moe(rows);
    // The full-residency route has no far pointers. Compare each layer's
    // pointer array in bulk; the native path still owns any changed upload.
    for (int il = e.lo_; il < e.hi_; ++il) {
        const auto& layer = e.layers_[il];
        if (layer.moe && std::memcmp(e.h_slots_.data() + size_t(il) * e.n_expert_, layer.slot.data(),
                                     size_t(e.n_expert_) * sizeof(void*)) != 0)
            return e.card_moe(rows);
    }
    return true;
}

void advance(Engine& e, int slot, int rows) {
    if (slot == e.bound_) {
        e.pos_ += rows;
        e.ahead_pos_ = -1;
    } else {
        e.seqs_[slot].pos += rows;
        e.seqs_[slot].ahead_pos = -1;
    }
    e.stats_.tokens += rows;
}
}

bool in_cohort(const Engine& e) { return active_cohort == &e; }

// Single-card Qwen35 step, with true causal rows and no MTP output or state copies.
// Native non-copy and non-Leap callers still own their regular Engine::step ABI.
void cohort_step(Engine& e, const int* seqs, const int32_t* tokens,
                 int n, const int32_t* guesses, const int* counts, bool picks) {
    if (!e.all_cached())
        throw std::runtime_error("batch verifier needs live GPU residency for all experts");
    const int home = e.bound();
    struct Restore { Engine& e; int slot; ~Restore() { e.hold(slot); } } restore{e, home};
    e.end_read();
    std::array<Engine::Row, max_rows> rows;
    std::array<int32_t, max_rows> feed;
    int r = 0;
    unsigned offers = 0, packed = 0;
    const bool generic = generic_decode(e);
    const bool multi = multi_decode(e);
    const int row_capacity = cohort_capacity(e);
    for (int i = 0; i < n; ++i) {
        const int offered = counts ? counts[i] : 0;
        offers |= unsigned(offered != 0) << i;
        packed |= unsigned(offered) << (2 * i);
        const int m = 1 + offered;
        if (offered < 0 || offered > (multi ? 3 : 1) || r + m > row_capacity)
            throw std::runtime_error("batch verifier row capacity exceeded");
        const int64_t pos = slot_position(e, seqs[i]);
        if (pos + m > e.max_context())
            throw std::runtime_error("the context is full");
        cover_slot(e, seqs[i], pos + m);
        for (int j = 0; j < m; ++j) {
            rows[r] = {seqs[i], pos + j, nullptr};
            if (generic && offered && j == 0 && e.rec_n_ > 0)
                rows[r].snap = e.step_snap_ + size_t(seqs[i]) * e.rec_n_;
            feed[r++] = j ? guesses[3 * i + j - 1] : tokens[i];
        }
    }
    e.hold(home);
    bool generic_card = false;
    if (generic) {
        generic_card = r < kStageRows && e.card_moe(r);
    } else {
        if (multi) hachi::prepare_batch_step_v2(e, seqs, n, packed);
        else if (hachi::prepare_batch_step) {
            std::array<int32_t, VerifyBatch::kMax> first;
            for (int i = 0; i < n; ++i) first[i] = counts && counts[i] ? guesses[3 * i] : -1;
            hachi::prepare_batch_step(e, seqs, n, counts ? first.data() : nullptr);
        }
    }
    ++e.step_no_;
    struct Scope {
        Engine& e;
        ~Scope() {
            if (hachi::clear_batch_graph) hachi::clear_batch_graph();
            if (leapquant::clear_batch_verifier) leapquant::clear_batch_verifier();
            active_cohort = nullptr; e.in_step_ = false; e.rows_of_ = nullptr; e.tok_ = nullptr;
        }
    } scope{e};
    active_cohort = &e;
    e.in_step_ = true;
    e.graph_room();
    if (!generic && !route_cached_experts(e, r))
        throw std::runtime_error("batch verifier cannot route all rows on the GPU");
    e.picks_ = picks;
    e.windowed_ = false;
    e.snap_bits_ = 0;
    e.moe_left_ = false;
    e.moe_left_scale_ = nullptr;
    e.reset_call();
    const bool graphs = e.opt_.graphs && !e.prompt_scratch_;
    // Graph lookup consumes the key synchronously and keeps its own map key.
    // Retain capacity on this serving thread rather than allocating per step.
    thread_local std::vector<int> key;
    key.clear();
    if (graphs) {
        key.reserve(3 + 5 * size_t(e.hi_ - e.lo_));
        key.push_back(-r);
        key.push_back(int(picks));
    }
    const size_t width = e.n_embd_;
    const float scale = e.embed_scale();
    for (int i = 0; i < r; ++i) {
        const auto& row = rows[i];
        const auto& images = row.seq == e.bound_ ? e.images_ : e.seqs_[row.seq].images;
        float* dst = e.h_r_ + i * width;
        bool picture = false;
        e.h_at_[2 * i] = row.pos;
        if (images.empty()) {
            // Qwen35's text-only turn is the (int32_t) row position. Both
            // embedding weights and the rotary position are slot-independent.
            if (feed[i] < 0 || feed[i] >= e.n_vocab_)
                throw std::runtime_error("a token id is outside the vocabulary");
            e.embed(feed[i], dst);
            e.h_at_[2 * i + 1] = static_cast<int32_t>(row.pos);
        } else {
            e.hold(row.seq);
            picture = e.input(feed[i], row.pos, dst);
            e.h_at_[2 * i + 1] = e.turn(row.pos);
        }
        if (!picture && scale != 1.f)
            for (size_t j = 0; j < width; ++j) dst[j] *= scale;
    }
    e.hold(home);
    const auto prepare_verifier = [&] {
        if (generic) return;
        const auto offset = verifier_positions(e);
        auto* host = reinterpret_cast<VerifyBatch*>(e.h_at_ + offset);
        auto* device = reinterpret_cast<VerifyBatch*>(e.at_ + offset);
        if (auto* q4 = dynamic_cast<Qwen4*>(&e)) {
            if (multi) leapquant::prepare_batch_verifier_v2(*q4, host, device, seqs, n, packed);
            else leapquant::prepare_batch_verifier(*q4, host, device, seqs, n, offers);
        } else {
            auto& q35 = static_cast<Qwen35&>(e);
            if (multi) leapquant::prepare_batch_verifier_v2(q35, host, device, seqs, n, packed);
            else leapquant::prepare_batch_verifier(q35, host, device, seqs, n, offers);
        }
    };
    if (multi) prepare_verifier();
    // Queue the pinned row upload before building the attention descriptors.
    // The planner reads host row metadata and pointer values, not the payload.
    // It can run while the stream handles the uploads and the previous keep.
    copy2(e.h_r_, e.r_, r * int(width), e.h_at_, e.at_,
          r * 2 * int(sizeof(long long) / 4), e.st_);
    const bool have_q4_prepare = static_cast<void (*)(Qwen4&, VerifyBatch*, VerifyBatch*, const int*, int, unsigned)>(leapquant::prepare_batch_verifier) != nullptr;
    const bool have_q35_prepare = static_cast<void (*)(Qwen35&, VerifyBatch*, VerifyBatch*, const int*, int, unsigned)>(leapquant::prepare_batch_verifier) != nullptr;
    const bool can_prepare_v1 = is_qwen4(e) ? have_q4_prepare : have_q35_prepare;
    const bool reusable = !generic && graphs && can_prepare_v1 && hachi::plan_batch_graph &&
        hachi::plan_batch_graph(e, rows.data(), r, n, key);
    if (graphs && !reusable) {
        key.resize(2);
        key.push_back(-1); // Distinguish legacy capture from a parameterized launch.
        key.reserve(3 + size_t(r) * (e.hi_ - e.lo_ + 1));
        for (int i = 0; i < r; ++i) {
            const auto& row = rows[i];
            e.hold(row.seq);
            key.push_back(row.seq);
            // head_key consults the bound slot's VMM coverage and seal state.
            const auto saved_pos = e.pos_;
            e.pos_ = row.pos;
            for (int il = e.lo_; il < e.hi_; ++il) key.push_back(e.head_key(il, 1));
            e.pos_ = saved_pos;
        }
        e.hold(home);
    }
    if (!multi && reusable) prepare_verifier();
    e.tok_ = feed.data();
    if (generic) {
        e.begin_step(feed.data(), r);
    } else if (is_qwen4(e)) {
        e.rows_of_ = rows.data();
        e.n_rows_of_ = r;
        e.begin_step(feed.data(), r);
        e.rows_of_ = nullptr;
        e.n_rows_of_ = 0;
    }

    const auto work = [&] {
        for (int il = e.lo_; il < e.hi_; il = e.next_layer(il)) {
            auto& layer = e.layers_[il];
            e.rows_of_ = rows.data();
            e.n_rows_of_ = r;
            e.layer_head(layer, il, r);
            e.rows_of_ = nullptr;
            if (layer.moe) {
                if (generic) {
                    if (e.batched(layer, r)) {
                        e.moe_rows(layer, il, r);
                    } else {
                        e.moe_shared(layer, il, r);
                        if (!(generic_card && e.moe_card(layer, il, r))) {
                            e.moe(layer, il, r);
                            e.moe_add(r);
                        }
                    }
                } else {
                    e.moe_shared(layer, il, r);
                    if (!e.moe_card(layer, il, r))
                        throw std::runtime_error("batch verifier found a layer without GPU expert kernels");
                }
                e.layer_tail(layer, il, r);
            }
        }
        e.output_rows(0, r, e.xn_);
        e.lin(e.output_, e.xn_, e.wlogits_, r);
        e.finish_logits(e.wlogits_, r);
        if (picks) {
            likeliest_rows(e.wlogits_, e.n_vocab_, r, e.d_picks_, e.st_);
            ck(cudaMemcpyAsync(e.h_picks_, e.d_picks_, r * sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(e.st_)),
               "cohort picks");
        } else {
            ck(cudaMemcpyAsync(e.h_wlogits_, e.wlogits_, size_t(r) * e.n_vocab_ * sizeof(float),
                               cudaMemcpyDeviceToHost, cs(e.st_)), "cohort logits");
        }
    };
    if (graphs) {
        if (!e.step_cap_) e.step_cap_ = 32;
        static const bool trace_graph = [] {
            const char* v = herd::env_str("HERD_BATCH_COPY_GRAPH_TRACE");
            return v && std::strcmp(v, "1") == 0;
        }();
        if (trace_graph) {
            const auto prior = e.step_passes_.find(key);
            const bool hit = prior != e.step_passes_.end() && prior->second;
            const auto size = e.step_used_.size();
            const auto dropped = e.step_dropped_;
            const auto start = std::chrono::steady_clock::now();
            const bool replay = e.step_replay(e.step_passes_, key, work);
            const double us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start).count();
            const auto after = e.step_used_.size();
            thread_local std::string components;
            components.clear();
            for (int part : key) {
                char number[12];
                const auto end = std::to_chars(number, number + sizeof(number), part).ptr;
                components += ',';
                components.append(number, end);
            }
            std::fprintf(stderr, "[herd-batch-graph] step=%llu active=%d offers=%02x %s us=%.3f cache=%zu->%zu evicted=%llu key=%s\n",
                         static_cast<unsigned long long>(e.step_no_), n, offers,
                         !replay ? "fallback" : hit ? "hit" : "miss", us,
                         size, after, static_cast<unsigned long long>(e.step_dropped_ - dropped),
                         components.c_str() + 1);
        } else {
            e.step_replay(e.step_passes_, key, work);
        }
    } else {
        work();
    }
    ck(cudaStreamSynchronize(cs(e.st_)), "cohort step");
    e.stats_.gpu_experts += int64_t(r) * e.n_used_ * e.n_moe_;
    if (generic) {
        e.step_seqs_.assign(seqs, seqs + n);
        e.step_rows_.resize(n);
        e.step_tok_.assign(size_t(2) * n, 0);
        for (int i = 0; i < n; ++i) {
            e.step_rows_[i] = 1 + (counts ? counts[i] : 0);
            e.step_tok_[2 * i] = tokens[i];
            if (counts && counts[i]) e.step_tok_[2 * i + 1] = guesses[3 * i];
        }
    }
    if (!guesses)
        for (int i = 0; i < n; ++i) advance(e, seqs[i], 1);
}

void cohort_keep(Engine& e, const int* seqs, const int32_t* /*guesses*/,
                 const int* counts, int n, const int* kept) {
    if (generic_decode(e)) {
        const int home = e.bound();
        for (int i = 0; i < n; ++i) {
            e.hold(seqs[i]);
            if (kept[i] < 1 + counts[i] && e.rec_n_ > 0)
                ck(cudaMemcpyAsync(e.state_, e.step_snap_ + size_t(seqs[i]) * e.rec_n_,
                                   size_t(e.rec_n_) * sizeof(float), cudaMemcpyDeviceToDevice, cs(e.st_)),
                   "batch copy rollback");
            e.pos_ += kept[i];
            e.ahead_pos_ = -1;
            e.stats_.tokens += kept[i];
        }
        e.step_seqs_.clear();
        e.hold(home);
        return;
    }
    unsigned offers = 0, accepted = 0;
    if (multi_decode(e)) {
        for (int i = 0; i < n; ++i) {
            offers |= unsigned(counts[i]) << (2 * i);
            accepted |= unsigned(kept[i] - 1) << (2 * i);
        }
        if (auto* q4 = dynamic_cast<Qwen4*>(&e))
            leapquant::settle_batch_verifier_v2(*q4, seqs, n, offers, accepted);
        else
            leapquant::settle_batch_verifier_v2(static_cast<Qwen35&>(e), seqs, n, offers, accepted);
    } else {
        for (int i = 0; i < n; ++i) {
            if (counts[i]) offers |= 1u << i;
            if (kept[i] == 2) accepted |= 1u << i;
        }
        if (auto* q4 = dynamic_cast<Qwen4*>(&e))
            leapquant::settle_batch_verifier(*q4, seqs, n, offers, accepted);
        else
            leapquant::settle_batch_verifier(static_cast<Qwen35&>(e), seqs, n, offers, accepted);
    }
    for (int i = 0; i < n; ++i) advance(e, seqs[i], kept[i]);
}

} // namespace herd::batch_copy
