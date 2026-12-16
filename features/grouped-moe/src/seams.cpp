#include "grouped.hpp"
#include "decode.hpp"
#include "hook_pad.hpp"
#include "prefill.hpp"
#if defined(__MUSA_BUILD__)
#include "gguf_types.hpp"
#include "imma_repack.hpp"
#include "imma_gr_u4_asym.hpp"
#include "imma_u4_experts.hpp"
#include "musa_fast_dflash2.hpp"
#include "musa_sym_pp.hpp"
#include "musa_sym_tp2.hpp"
#include "musa_tp2.hpp"
#include "runtime.hpp"
#include <cuda_runtime.h>
#include <dlfcn.h>
#include "musa_bgen_profile.hpp"
#include "history.hpp"
#include <strata/artifact/gguf_reader.hpp>
#include <strata/quant/dequant.hpp>
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <exception>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>
#endif

#include <herd/patch.hpp>
#include "qwen35.hpp"
#include "qwen4.hpp"
#include "qwen4_kernels.hpp"
#include "inkling2.hpp"
#if !defined(STRATA_USE_HIP)
#include "lfm2moe.hpp"
#endif
#include "mmq.hpp"

#include <atomic>
#include <cstdio>
#include <mutex>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {
using namespace strata::kernels;
using namespace strata::poly;
namespace gm = herd::grouped_moe;

constexpr char module[] = "grouped-moe";
constexpr int ggml_f32 = 0, ggml_q8_0 = 8, ggml_q4_K = 12, ggml_q5_K = 13, ggml_q6_K = 14, ggml_bf16 = 30;
decltype(&native_mmvq_ids_group) original_group;
decltype(&native_mmvq_ids) original_ids;
decltype(&native_q8_0_mmvq) original_dense;
decltype(&native_mmvq_pair) original_pair;
decltype(&native_quantize_q8_1) original_quantize;
#if defined(__MUSA_BUILD__)
decltype(&native_mmvq) original_native_mmvq;
struct MusaLastQ81Src {
    const void* q = nullptr;
    const float* x = nullptr;
    int width = 0;
    int cols = 0;
    void* stream = nullptr;
};
thread_local MusaLastQ81Src g_musa_last_q8_1_src{};
#endif
decltype(&swiglu_clamp_rows) original_swiglu_rows;
#if !defined(STRATA_GPU_METAL)
decltype(&swiglu_clamp_q8_rows) original_swiglu_q8_rows;
#endif
#if defined(STRATA_USE_HIP)
decltype(&gemm_iq_i8_grouped) original_prefill;
decltype(&gemv_f32) original_fp32;
decltype(&gemv_pair) original_fp32_pair;
void (*original_shared)(Qwen35*, const Layer&, int, int);
#endif
void (*original_q4_shared)(Qwen4*, const Layer&, int, int);
#if defined(__MUSA_BUILD__)
void (*original_q4_gr_finish)(Qwen4*, const Qwen4::GrWeights&, bool, float*, void*, float*, int);
void (*original_q4_gr_read)(Qwen4*, const Qwen4::GrWeights&, const float*, float*, void*, float*, int);
void (*original_q4_gr_read_after_write)(Qwen4*, const Qwen4::GrWeights&, float*, const float*, const float*, float*, void*, float*, int);
void (*original_q4_mul_sigmoid_q8_1)(const float*, const float*, void*, int, int, int, void*);
void (*original_q4_mtp_eh_concat)(const float*, const float*, const float*, const float*, float*, int, int, int, float, void*);
void (*original_q4_moe_combine_gr_write)(float*, const float*, const float*, const float*, const float*,
                                         const float*, const int32_t*, const float*, float*, int64_t,
                                         int, int, int, int, void*);
void (*original_q4_on_read_done)(Qwen4*, int64_t, int) = nullptr;
void (*original_q4_guess_block)(Qwen4*, int32_t) = nullptr;
void (*original_q4_on_reset)(Qwen4*) = nullptr;
void (*original_q4_layer_tail)(Qwen4*, Layer&, int, int) = nullptr;

// Wave X17-A: Lightweight forward descriptors for cross-card DFlash-2 GPU0 tap capture.
struct MusaDf2G0TapDesc {
    const float* d_cur = nullptr;
    const int* g0_slot_ids = nullptr;
    int g0_n_taps = 0;
};
bool musa_df2_g0_is_tap_layer(const Engine* e0, int il) noexcept;
bool musa_df2_g0_tap_desc(const Engine* e0, MusaDf2G0TapDesc& out) noexcept;
bool musa_df2_g1_tap_desc(const Engine* e1, MusaDf2G0TapDesc& out) noexcept;
bool (*original_q4_lin_mixed)(Qwen4*, const Dev* const*, float* const*, int, int);
bool (*original_q4_moe_sum_later)(const Qwen4*, int);
void (*original_gemm_f32)(void*, const float*, const float*, float*, int, int, int, int);
decltype(&gemv_f32) original_musa_gemv_f32;
decltype(&gemv_pair) original_musa_gemv_pair;
Dev (*original_upload_as)(Engine*, const strata::TensorInfo*, const std::string&, int64_t, int64_t,
                          Engine::Want, float (*)(float));
void (*original_fill_expert_cache)(Engine*);
bool (*original_moe_host)(Engine*, Layer&, int, int, const std::function<void()>*);
void (*original_moe_router)(Engine*, const Layer&, int);
void (*original_musa_engine_destroy)(Engine*) = nullptr;
std::unique_ptr<Engine> (*original_engine_open)(const Options&) = nullptr;
void (*original_engine_load)(Engine*, const Options&) = nullptr;
thread_local int g_sym_tp2_open_draft_req = -1;
extern "C" void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept;
extern "C" void herd_musa_sym_tp2_on_q4_geometry(void* qwen4_ptr) noexcept;
extern "C" void herd_q4_hot_tail_prepare_single(void* engine_ptr, int seq, int64_t pos) noexcept __attribute__((weak));
extern "C" void herd_q4_hot_tail_prepare_batch(void* engine_ptr, const int* seqs, int n) noexcept __attribute__((weak));
extern "C" void herd_q4_hot_tail_mark_hot_ahead(void* engine_ptr, int seq) noexcept __attribute__((weak));
extern "C" __attribute__((weak)) bool herd_q4_saw4_draft_rows_ready(const void* engine_ptr, int n) noexcept;
extern "C" __attribute__((weak)) bool herd_q4_drw2_prep_pair(void* engine_ptr, int il, int64_t pos_keep) noexcept;
extern "C" __attribute__((weak)) void herd_q4_drw2_attend_row1(void* engine_ptr, int il, int64_t pos_next);
extern "C" __attribute__((weak)) bool herd_q4_drw2b_prep_all(void* engine_ptr, int il, int hit_n, int sub_m, bool* out_any_sparse) noexcept;
extern "C" __attribute__((weak)) void herd_q4_drw2b_attend_sub(void* engine_ptr, int il, int sub_m, bool any_sparse);
#endif
bool (*original_route_card)(Qwen35*, int, int, int32_t*, float*);
bool (*original_q4_route_card)(Qwen4*, int, int, int32_t*, float*);
bool (*original_ink_route_card)(Inkling2*, int, int, int32_t*, float*);
bool (*original_moe)(Engine*, Layer&, int, int, bool, int, int, bool);
void (*original_moe_rows)(Engine*, Layer&, int, int);
enum class Family { none, inkling, qwen4, sage, lfm };
Family family(Engine* e) {
    if (dynamic_cast<Inkling2*>(e)) return Family::inkling;
    if (dynamic_cast<Qwen4*>(e)) return Family::qwen4;
    if (dynamic_cast<Qwen35*>(e)) return Family::sage;
#if !defined(STRATA_USE_HIP)
    if (dynamic_cast<Lfm2Moe*>(e)) return Family::lfm;
#endif
    return Family::none;
}

#if !defined(STRATA_USE_HIP)
void trace_launch(Family model, int phase, int type, int assignments) {
    static const bool trace = [] {
        const char* value = std::getenv("HERD_SEAM_TRACE");
        return value && value[0] == '1';
    }();
    if (!trace) return;
    struct Hits {
        std::atomic<unsigned long long> calls[5][3][43]{}, slots[5][3][43]{};
        ~Hits() {
            constexpr const char* phases[] = {"card", "resident", "prefill"};
            constexpr const char* names[] = {"unknown", "Inkling2", "Qwen4", "Sage", "LFM"};
            for (int m = 1; m < 5; ++m) for (int p = 0; p < 3; ++p) for (int t = 0; t < 43; ++t) {
                const auto n = calls[m][p][t].load(std::memory_order_relaxed);
                if (n) std::fprintf(stderr, "[herd] grouped-moe %s CUDA %s type=%d host launches=%llu assignments=%llu\n",
                                    names[m], phases[p], t, n, slots[m][p][t].load(std::memory_order_relaxed));
            }
        }
    };
    static Hits hits;
    hits.calls[int(model)][phase][type].fetch_add(1, std::memory_order_relaxed);
    hits.slots[int(model)][phase][type].fetch_add(assignments, std::memory_order_relaxed);
}
#else
void trace_launch_hip(Family model, int phase, int type, int assignments) {
    static const bool trace = [] {
        const char* value = std::getenv("HERD_SEAM_TRACE");
        return value && value[0] == '1';
    }();
    if (!trace || model == Family::none || type < 0 || type >= 43 || phase < 0 || phase >= 4) return;
    struct Hits {
        std::atomic<unsigned long long> calls[5][4][43]{}, slots[5][4][43]{};
        ~Hits() {
            constexpr const char* phases[] = {"card", "fused-gate-up", "prefill", "shared"};
            constexpr const char* names[] = {"unknown", "Inkling2", "Qwen4", "Sage", "LFM"};
            for (int m = 1; m < 5; ++m) for (int p = 0; p < 4; ++p) for (int t = 0; t < 43; ++t) {
                const auto n = calls[m][p][t].load(std::memory_order_relaxed);
                if (n) std::fprintf(stderr, "[herd] grouped-moe %s HIP %s type=%d host launches=%llu assignments=%llu\n",
                                    names[m], phases[p], t, n, slots[m][p][t].load(std::memory_order_relaxed));
            }
        }
    };
    static Hits hits;
    hits.calls[int(model)][phase][type].fetch_add(1, std::memory_order_relaxed);
    hits.slots[int(model)][phase][type].fetch_add(assignments, std::memory_order_relaxed);
}
#endif

// moe_rows may launch expert products from Behind's worker thread. A
// stream identifies the scope on either thread, without owning any buffers.
struct PromptScope;
std::mutex prompt_mutex;
PromptScope* prompts;
struct PromptScope {
    void* const stream;
    const Family model;
    PromptScope* next;
    PromptScope(void* s, Family f) : stream(s), model(f) {
        std::lock_guard lock(prompt_mutex);
        next = prompts;
        prompts = this;
    }
    ~PromptScope() {
        std::lock_guard lock(prompt_mutex);
        auto** link = &prompts;
        while (*link != this) link = &(*link)->next;
        *link = next;
    }
};

Family prompt_family(void* stream) {
    std::lock_guard lock(prompt_mutex);
    for (auto* p = prompts; p; p = p->next) if (p->stream == stream) return p->model;
    return Family::none;
}

#if defined(__MUSA_BUILD__)
struct MusaDraftSlotsEntry {
    const Engine* eng = nullptr;
    void** dev_slots = nullptr;
    int n_expert = 0;
};

static std::atomic<bool> g_draft_slots_lock{false};
static MusaDraftSlotsEntry g_draft_slots[8]{};

void musa_upload_draft_slots(Engine* e) {
    if (!e || e->recording_) return;
    if (e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size())) return;
    const Layer& L = e->layers_[size_t(e->n_layer_)];
    if (!L.moe || int(L.slot.size()) != e->n_expert_ || e->n_expert_ <= 0) return;

    const size_t bytes = size_t(e->n_expert_) * sizeof(void*);
    while (g_draft_slots_lock.exchange(true, std::memory_order_acquire)) {}
    int idx = -1;
    for (int i = 0; i < 8; ++i) {
        if (g_draft_slots[i].eng == e) { idx = i; break; }
    }
    if (idx < 0) {
        for (int i = 0; i < 8; ++i) {
            if (!g_draft_slots[i].eng) { idx = i; break; }
        }
    }
    if (idx < 0) {
        g_draft_slots_lock.store(false, std::memory_order_release);
        return;
    }
    if (g_draft_slots[idx].dev_slots && g_draft_slots[idx].n_expert != e->n_expert_) {
        cudaFree(g_draft_slots[idx].dev_slots);
        g_draft_slots[idx].dev_slots = nullptr;
        g_draft_slots[idx].n_expert = 0;
    }
    if (!g_draft_slots[idx].dev_slots) {
        void* raw = nullptr;
        if (cudaMalloc(&raw, bytes) != cudaSuccess || !raw) {
            g_draft_slots_lock.store(false, std::memory_order_release);
            return;
        }
        g_draft_slots[idx].eng = e;
        g_draft_slots[idx].dev_slots = static_cast<void**>(raw);
        g_draft_slots[idx].n_expert = e->n_expert_;
    }
    void** dst = g_draft_slots[idx].dev_slots;
    g_draft_slots_lock.store(false, std::memory_order_release);

    if (const auto err = cudaMemcpy(dst, L.slot.data(), bytes, cudaMemcpyHostToDevice); err != cudaSuccess) {
        throw std::runtime_error(std::string("musa_upload_draft_slots: cudaMemcpy failed: ") +
                                 cudaGetErrorString(err));
    }
}

const void* const* musa_layer_slots(Engine* e, int index) noexcept {
    if (!e || index < 0) return nullptr;
    if (index < e->n_layer_) {
        return e->d_slots_ ? (e->d_slots_ + size_t(index) * size_t(e->n_expert_)) : nullptr;
    }
    if (index == e->n_layer_) {
        while (g_draft_slots_lock.exchange(true, std::memory_order_acquire)) {}
        const void* const* res = nullptr;
        for (int i = 0; i < 8; ++i) {
            if (g_draft_slots[i].eng == e && g_draft_slots[i].n_expert == e->n_expert_) {
                res = g_draft_slots[i].dev_slots;
                break;
            }
        }
        g_draft_slots_lock.store(false, std::memory_order_release);
        return res;
    }
    return nullptr;
}

void ensure_musa_d_slots(Engine* e) {
    if (!e || !e->d_slots_ || e->recording_) return;
    const size_t want = size_t(e->n_layer_) * size_t(e->n_expert_);
    if (e->h_slots_.size() != want) {
        e->h_slots_.assign(want, nullptr);
        const int hi = std::min(e->hi_, e->n_layer_);
        for (int il = std::max(0, e->lo_); il < hi; ++il) {
            if (!e->layers_[size_t(il)].moe) continue;
            std::copy(e->layers_[size_t(il)].slot.begin(), e->layers_[size_t(il)].slot.end(),
                      e->h_slots_.begin() + ptrdiff_t(il) * e->n_expert_);
        }
        if (const auto err = cudaMemcpy(e->d_slots_, e->h_slots_.data(), want * sizeof(void*),
                                        cudaMemcpyHostToDevice);
            err != cudaSuccess) {
            e->h_slots_.clear();
            throw std::runtime_error(std::string("ensure_musa_d_slots: cudaMemcpy failed: ") +
                                     cudaGetErrorString(err));
        }
    }
    if (e->n_layer_ < int(e->layers_.size()) && e->layers_[size_t(e->n_layer_)].moe &&
        !musa_layer_slots(e, e->n_layer_)) {
        musa_upload_draft_slots(e);
    }
}
#endif

#if defined(__MUSA_BUILD__)
// Wave C: Cover mid-size prompt chunks (e.g. warmup n=16, where card_rows() < n*n_used and n < kStageRows)
// that bypass both moe_card() and moe_rows() and enter Engine::moe(). Without this seam, native IQ2_S/IQ3_XXS
// kernels would misread U4 Contig64 bytes inside L.slot[e].
bool musa_moe_host(Engine* e, Layer& layer, int index, int rows, const std::function<void()>* first) {
    if (e && rows >= 1 && e->all_cached() && !e->opt_.dump && e->rl_ && e->xn_ && e->h_ && e->d_ && e->fo_) {
        int sym_owner = -1;
        if (const auto* syme = gm::sym_ep2_lookup(e, index, &sym_owner)) {
            if (first && *first) (*first)();
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const int k_half = std::max(1, e->n_used_ / 2);
            const int max_chunk = std::max(1, std::min(8, e->card_rows() / k_half));
            if (ds && ds_bytes >= (size_t(1) << 20)) {
                constexpr size_t kHalf = size_t(512) << 10;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + kHalf;
                bool ok = true;
                for (int at = 0; at < rows; at += max_chunk) {
                    const int m = std::min(max_chunk, rows - at);
                    if (!gm::sym_ep2_moe_decode(
                            *syme, sym_owner, index, e->rl_ + size_t(at) * size_t(e->n_expert_),
                            e->xn_ + size_t(at) * size_t(e->n_embd_), e->h_, e->d_,
                            e->fo_ + size_t(at) * size_t(e->n_embd_),
                            x_sc, kHalf, h_sc, ds_bytes - kHalf,
                            m, e->n_used_, e->clamp_exp_[size_t(index)], e->st_)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    e->stats_.gpu_experts += int64_t(rows) * int64_t(e->n_used_);
                    return false;
                }
            }
        }
        if (const auto* tp2e = gm::tp2_lookup_experts(e, index)) {
            if (first && *first) (*first)();
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const int k_half = std::max(1, e->n_used_ / 2);
            const int max_chunk = std::max(1, std::min(8, e->card_rows() / k_half));
            if (ds && ds_bytes >= (size_t(1) << 20)) {
                constexpr size_t kHalf = size_t(512) << 10;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + kHalf;
                bool ok = true;
                for (int at = 0; at < rows; at += max_chunk) {
                    const int m = std::min(max_chunk, rows - at);
                    if (!gm::tp2_moe_decode_balanced(
                            *tp2e, index, e->rl_ + size_t(at) * size_t(e->n_expert_),
                            e->xn_ + size_t(at) * size_t(e->n_embd_), e->h_, e->d_,
                            e->fo_ + size_t(at) * size_t(e->n_embd_),
                            x_sc, kHalf, h_sc, ds_bytes - kHalf,
                            m, e->n_used_, e->clamp_exp_[size_t(index)], e->st_)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    e->stats_.gpu_experts += int64_t(rows) * int64_t(e->n_used_);
                    return false;
                }
            }
        }
    }
    if (e && rows >= 1 && e->all_cached() && !e->opt_.dump &&
        e->d_slots_ && e->d_ids_ && e->d_wts_ && e->xn_ && e->h_ && e->d_ && e->fo_) {
        if (const auto* u4e = gm::imma_lookup_u4_experts(e, index)) {
            if (first && *first) (*first)();
            ensure_musa_d_slots(e);
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const int max_chunk = std::max(1, std::min(8, e->card_rows() / std::max(1, e->n_used_)));
            if (ds && ds_bytes >= (size_t(1) << 20) && e->route_card(index, rows, e->d_ids_, e->d_wts_)) {
                constexpr size_t kHalf = size_t(512) << 10;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + kHalf;
                const void* const* layer_slots = musa_layer_slots(e, index);
                bool ok = (layer_slots != nullptr);
                for (int at = 0; ok && at < rows; at += max_chunk) {
                    const int m = std::min(max_chunk, rows - at);
                    const int32_t* ids_chunk = e->d_ids_ + size_t(at) * size_t(e->n_used_);
                    const float* wts_chunk = e->d_wts_ + size_t(at) * size_t(e->n_used_);
                    const float* xn_chunk = e->xn_ + size_t(at) * size_t(e->n_embd_);
                    float* fo_chunk = e->fo_ + size_t(at) * size_t(e->n_embd_);
                    if (!gm::imma_u4_moe_decode(*u4e, layer_slots, ids_chunk, xn_chunk, e->h_, e->d_,
                                                x_sc, kHalf, h_sc, ds_bytes - kHalf,
                                                m, e->n_used_, e->clamp_exp_[size_t(index)], e->st_)) {
                        ok = false;
                        break;
                    }
                    if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
                        if (!gm::sym_tp2_moe_sum_allreduce_f32(tp2_eng->rank, e->d_, ids_chunk, wts_chunk, fo_chunk,
                                                               e->n_embd_, e->n_used_, m, e->st_)) {
                            ok = false;
                            break;
                        }
                    } else {
                        moe_sum(e->d_, wts_chunk, fo_chunk, e->n_embd_, e->n_used_, m, e->st_);
                    }
                }
                if (ok) {
                    e->stats_.gpu_experts += int64_t(rows) * int64_t(e->n_used_);
                    return false;
                }
            }
        }
    }
    return original_moe_host(e, layer, index, rows, first);
}
#endif

void moe_rows(Engine* e, Layer& layer, int index, int rows) {
#if defined(__MUSA_BUILD__)
    if (e && rows >= 1 && e->all_cached() && !e->prompt_lent_ && !e->work_lent_ && !e->opt_.dump &&
        e->rl_ && e->mq_ && e->mq2_ && e->tab_ && e->hx_ && e->dx_) {
        int sym_owner = -1;
        if (const auto* syme = gm::sym_ep2_lookup(e, index, &sym_owner)) {
            e->router_scores(layer, rows);
            e->moe_shared(layer, index, rows);
            const size_t cap = size_t(e->rows_) * size_t(e->n_used_);
            const size_t mq_bytes = Mmq::q8_bytes(int64_t(cap), e->n_embd_);
            const size_t mq2_bytes = Mmq::q8_bytes(int64_t(cap), e->n_ff_exp_);
            const size_t tab_ints = 2u * cap + size_t(e->n_expert_) + 1u;
            if (gm::sym_ep2_moe_prefill(*syme, sym_owner, index, e->rl_, e->xn_, e->hx_, e->dx_, e->fo_,
                                        e->mq_, mq_bytes, e->mq2_, mq2_bytes,
                                        e->tab_, tab_ints, rows, e->n_used_,
                                        e->clamp_exp_[size_t(index)], e->st_)) {
                return;
            }
        }
        if (const auto* tp2e = gm::tp2_lookup_experts(e, index)) {
            e->router_scores(layer, rows);
            e->moe_shared(layer, index, rows);
            const size_t cap = size_t(e->rows_) * size_t(e->n_used_);
            const size_t mq_bytes = Mmq::q8_bytes(int64_t(cap), e->n_embd_);
            const size_t mq2_bytes = Mmq::q8_bytes(int64_t(cap), e->n_ff_exp_);
            const size_t tab_ints = 2u * cap + size_t(e->n_expert_) + 1u;
            if (gm::tp2_moe_prefill_balanced(*tp2e, index, e->rl_, e->xn_, e->hx_, e->dx_, e->fo_,
                                             e->mq_, mq_bytes, e->mq2_, mq2_bytes,
                                             e->tab_, tab_ints, rows, e->n_used_,
                                             e->clamp_exp_[size_t(index)], e->st_)) {
                return;
            }
        }
    }
    if (e && rows >= 1 && e->all_cached() && !e->prompt_lent_ && !e->work_lent_ && !e->opt_.dump &&
        e->d_slots_ && e->mq_ && e->mq2_ && e->tab_ && e->hx_ && e->dx_) {
        if (const auto* u4e = gm::imma_lookup_u4_experts(e, index)) {
            ensure_musa_d_slots(e);
            e->router_scores(layer, rows);
            if (e->route_card(index, rows, e->d_ids_, e->d_wts_)) {
                e->moe_shared(layer, index, rows);
                const size_t cap = size_t(e->rows_) * size_t(e->n_used_);
                const size_t mq_bytes = Mmq::q8_bytes(int64_t(cap), e->n_embd_);
                const size_t mq2_bytes = Mmq::q8_bytes(int64_t(cap), e->n_ff_exp_);
                const size_t tab_ints = 2u * cap + size_t(e->n_expert_) + 1u;
                const void* const* layer_slots = musa_layer_slots(e, index);
                if (layer_slots && gm::imma_u4_moe_prefill(*u4e, layer_slots, e->d_ids_, e->xn_, e->hx_, e->dx_,
                                            e->mq_, mq_bytes, e->mq2_, mq2_bytes,
                                            e->tab_, tab_ints, rows, e->n_used_,
                                            e->clamp_exp_[size_t(index)], e->st_)) {
                    bool sum_ok = false;
                    if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
                        sum_ok = gm::sym_tp2_moe_sum_allreduce_f32(tp2_eng->rank, e->dx_, e->d_ids_, e->d_wts_, e->fo_,
                                                                   e->n_embd_, e->n_used_, rows, e->st_);
                    } else {
                        moe_sum(e->dx_, e->d_wts_, e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
                        sum_ok = true;
                    }
                    if (sum_ok) return;
                }
            }
        }
    }
#endif
    const auto model = family(e);
    if (model == Family::none || model == Family::lfm) return original_moe_rows(e, layer, index, rows);
    const PromptScope scope(e->st_, model);
    original_moe_rows(e, layer, index, rows);
}

#if !defined(STRATA_USE_HIP)
decltype(&gemm_iq_f16_grouped) original_f16_prefill;
decltype(&gemm_iq_i8_grouped) original_i8_prefill;
decltype(&native_mmvq_slots) original_slots;
#if defined(__MUSA_BUILD__)
decltype(&gemm_iq_i8_takes) original_i8_takes;

bool musa_i8_takes(int type, int k) {
    if (k <= 0) return false;
    if (type == 8) return k % 32 == 0;
    if (type == 12 || type == 13 || type == 14 ||
        type == 17 || type == 18 || type == 21 || type == 22)
        return k % 256 == 0;
    return original_i8_takes(type, k);
}

void musa_gemm_f32_seam(void* blas, const float* w, const float* x, float* y,
                        int n_in, int n_out, int rows_per_x, int rows) {
    if (!gm::musa_gemm_f32(blas, w, x, y, n_in, n_out, rows_per_x, rows))
        original_gemm_f32(blas, w, x, y, n_in, n_out, rows_per_x, rows);
}

void musa_gemv_f32_seam(const float* w, const float* x, float* y,
                        int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    if (!gm::musa_gemv_f32(w, x, y, n_in, n_out, rows_per_x, rows, stream))
        original_musa_gemv_f32(w, x, y, n_in, n_out, rows_per_x, rows, stream);
}

void musa_gemv_pair_seam(int type, const void* w1, const void* w2, const float* x,
                         float* y1, float* y2, int n_in, int n_out1, int n_out2,
                         int rows, void* stream) {
    if (!gm::musa_gemv_pair(type, w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows, stream))
        original_musa_gemv_pair(type, w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows, stream);
}

// Per-Engine Pass 0 / Pass 1 tracker for carving 1 MiB resident Decode-X scratch inside e->dense_
// (zero cudaMalloc, 100% MUSA-Graph safe, multi-GPU isolated).
struct ImmaScratchReserve {
    std::atomic<bool> lock{false};
    struct Slot {
        const Engine* e;
        bool p0_reserved;
        const uint8_t* p1_dense;
    };
    Slot slots[16]{};
    int count = 0;

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    bool claim_p0(const Engine* e) noexcept {
        acq();
        for (int i = 0; i < count; ++i) {
            if (slots[i].e == e) {
                if (slots[i].p0_reserved) { rel(); return false; }
                slots[i].p0_reserved = true;
                rel();
                return true;
            }
        }
        if (count < 16) slots[count++] = {e, true, nullptr};
        rel();
        return true;
    }

    bool claim_p1(const Engine* e, const uint8_t* dense) noexcept {
        acq();
        for (int i = 0; i < count; ++i) {
            if (slots[i].e == e) {
                if (slots[i].p1_dense == dense) { rel(); return false; }
                slots[i].p1_dense = dense;
                slots[i].p0_reserved = false; // ready for any future reload
                rel();
                return true;
            }
        }
        if (count < 16) slots[count++] = {e, false, dense};
        rel();
        return true;
    }

    void reset_p0(const Engine* e) noexcept {
        acq();
        for (int i = 0; i < count; ++i) {
            if (slots[i].e == e) { slots[i].p0_reserved = false; break; }
        }
        rel();
    }
};

ImmaScratchReserve& imma_scratch_reserve() noexcept {
    static ImmaScratchReserve tr;
    return tr;
}

// Offline in-place UINT8 IMMA weight replacement at Engine::upload_as (zero duplicate weights!).
// Pass 0 (!e->dense_): reserves 1 MiB resident Decode-X scratch once per Engine + advances e->dense_at_
//   by exact repacked Contig64 IMMA layout size without reserving bytes for the original packed GGUF tensor.
// Pass 1 (e->dense_ != nullptr): multi-threaded CPU dequantize -> symmetric per-256 UINT8 Contig64 pack ->
//   single H2D copy directly into e->dense_ + register in lock-free ImmaRegistry.
static bool musa_upload_as_sym_tp2(Engine* e, const strata::TensorInfo* t, const std::string& name,
                                   int64_t n_in, int64_t n_out, Engine::Want want, float (*fix)(float),
                                   bool is_output, bool is_shexp, bool is_beta_alpha,
                                   bool is_nextn, bool is_draft_block, bool u4_dense_on, bool all_u4_on,
                                   int draft_dense_u8_mode, bool draft_dense_u8_on,
                                   Dev* out_dev) {
    // Wave CDM-10B: Symmetric TP+EP=2 per-rank weight slicing (zero upstream changes).
    // Only intercepts tensors whose GGUF shape differs from the half-width request (or output.weight);
    // replicated tensors (hc_*, ple_*, idx_*, gate_inp, sh_gate_inp, norms, nextn.*) fall through cleanly.
    if (e && t && !fix) {
        if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
            const int rank = tp2_eng->rank;
            const int64_t n_in_full = int64_t(t->shape[0]);
            const int64_t t_n_out = int64_t(t->elements() / std::max<uint64_t>(t->shape[0], 1));
            const bool is_dt_or_a =
                (name.find("ssm_dt") != std::string::npos || name.find("ssm_a") != std::string::npos);
            const bool is_row_split = (n_in_full == n_in && t_n_out == 2 * n_out);
            const bool is_col_split = (n_in_full == 2 * n_in && t_n_out == n_out);
            const bool is_1d_split = (t->shape.size() == 1 && n_out == 1 && n_in_full == 2 * n_in && is_dt_or_a);
            const int64_t col_off = int64_t(rank) * n_in;
            const bool is_tp2_output = is_output && (want == Engine::kAnyMat || want == Engine::kExactBF16) &&
                                       (n_in_full == n_in && t_n_out == n_out);

            auto dequant_one_row = [&](const uint8_t* row_src, float* row_dst, int64_t width) {
                if (t->type == ggml_f32) {
                    std::memcpy(row_dst, row_src, size_t(width) * sizeof(float));
                } else if (t->type == ggml_bf16) {
                    const auto* h = reinterpret_cast<const uint16_t*>(row_src);
                    for (int64_t j = 0; j < width; ++j) {
                        uint32_t bits = uint32_t(h[j]) << 16;
                        float val = 0.0f;
                        std::memcpy(&val, &bits, sizeof(float));
                        row_dst[j] = val;
                    }
                } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(t->type), row_src, row_dst, width)) {
                    std::memset(row_dst, 0, size_t(width) * sizeof(float));
                }
            };

            // A. Split F32 vectors / conv1d weights (ssm_conv1d [4, 8192->4096], ssm_dt / ssm_a [32->16]).
            if (want == Engine::kF32 && (is_row_split || is_1d_split)) {
                const size_t out_bytes = size_t(n_in) * size_t(n_out) * sizeof(float);
                constexpr size_t kDenseTail = 256u;
                const size_t slot_advance = ((out_bytes + 255u) & ~size_t(255u)) + kDenseTail;
                if (!e->dense_) {
                    if (imma_scratch_reserve().claim_p0(e)) e->dense_at_ += gm::kImmaDecodeXScratchBytes;
                    e->dense_at_ += slot_advance;
                    { *out_dev = Dev{nullptr, ggml_f32, int(n_in), int(n_out)}; return true; }
                }
                if (imma_scratch_reserve().claim_p1(e, e->dense_)) {
                    uint8_t* x_sc = e->dense_ + e->dense_at_;
                    e->dense_at_ += gm::kImmaDecodeXScratchBytes;
                    if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for IMMA scratch");
                    gm::imma_register_decode_scratch(e, x_sc, gm::kImmaDecodeXScratchBytes);
                }
                uint8_t* dst_dev = e->dense_ + e->dense_at_;
                e->dense_at_ += slot_advance;
                if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for sym_tp2 F32 " + name);

                const uint8_t* src = static_cast<const uint8_t*>(e->home(*t).data(*t));
                const size_t src_bytes = e->home(*t).payload(*t);
                const int orig_k = tp2_eng->orig_k_heads;
                const int orig_v = tp2_eng->orig_v_heads;
                const int kh = orig_k / 2;
                const int vh = orig_v / 2;
                const int s_dim = (orig_v > 0) ? (tp2_eng->orig_d_inner / orig_v) : 128;
                auto map_gdn_v_head = [&](int64_t lh) -> int64_t {
                    if (kh > 0 && orig_k > 0) {
                        return (lh / kh) * orig_k + int64_t(rank) * kh + (lh % kh);
                    }
                    return int64_t(rank) * vh + lh;
                };
                std::vector<float> host_f32(size_t(n_in) * size_t(n_out));
                if (is_1d_split) {
                    std::vector<float> full_v(static_cast<size_t>(n_in_full));
                    dequant_one_row(src, full_v.data(), n_in_full);
                    if (is_dt_or_a && n_in == vh && n_in_full == orig_v) {
                        for (int64_t lh = 0; lh < n_in; ++lh) {
                            host_f32[size_t(lh)] = full_v[size_t(map_gdn_v_head(lh))];
                        }
                    } else {
                        std::memcpy(host_f32.data(), full_v.data() + size_t(col_off),
                                    size_t(n_in) * sizeof(float));
                    }
                } else {
                    const size_t in_row_b = src_bytes / size_t(t_n_out);
                    const bool is_conv1d = (name.find("ssm_conv1d") != std::string::npos);
                    const int q_half = (tp2_eng->orig_conv_dim - tp2_eng->orig_d_inner) / 4;
                    const int v_half = tp2_eng->orig_d_inner / 2;
                    for (int64_t r = 0; r < n_out; ++r) {
                        int64_t src_r = 0;
                        if (is_conv1d && q_half > 0 && v_half > 0 && s_dim > 0 && (2 * q_half + v_half == n_out)) {
                            if (r < q_half) src_r = int64_t(rank) * q_half + r;
                            else if (r < 2 * q_half) src_r = 2 * q_half + int64_t(rank) * q_half + (r - q_half);
                            else {
                                const int64_t vo = r - 2 * q_half;
                                src_r = 4 * q_half + map_gdn_v_head(vo / s_dim) * s_dim + (vo % s_dim);
                            }
                        } else {
                            src_r = int64_t(rank) * n_out + r;
                        }
                        dequant_one_row(src + size_t(src_r) * in_row_b, host_f32.data() + size_t(r) * size_t(n_in), n_in);
                    }
                }
                if (const auto err = cudaMemcpy(dst_dev, host_f32.data(), out_bytes, cudaMemcpyHostToDevice);
                    err != cudaSuccess) {
                    throw std::runtime_error("musa_upload_as(sym_tp2 F32): cudaMemcpy failed for " + name + ": " +
                                             cudaGetErrorString(err));
                }
                { *out_dev = Dev{dst_dev, ggml_f32, int(n_in), int(n_out)}; return true; }
            }

            // B. Segmented-balanced output.weight (lm_head U3_g256: 50/50 for BOTH full 248k and draft 131k!).
            if (is_tp2_output) {
                const int local_rows = tp2_eng->vocab.local_rows(rank);
                const int n_out_pad = gm::imma_pad64(local_rows);
                if (!gm::imma_u3_eligible_shape(int(n_in), n_out_pad)) {
                    throw std::runtime_error("musa_upload_as(sym_tp2 output): ineligible U3 shape");
                }
                const size_t out = gm::imma_u3_bytes(int(n_in), n_out_pad);
                constexpr size_t kDenseTail = 256u;
                const size_t slot_advance = ((out + 255u) & ~size_t(255u)) + kDenseTail;
                if (!e->dense_) {
                    if (imma_scratch_reserve().claim_p0(e)) e->dense_at_ += gm::kImmaDecodeXScratchBytes;
                    e->dense_at_ += slot_advance;
                    { *out_dev = Dev{nullptr, t->type, int(n_in), int(n_out)}; return true; }
                }
                if (imma_scratch_reserve().claim_p1(e, e->dense_)) {
                    uint8_t* x_sc = e->dense_ + e->dense_at_;
                    e->dense_at_ += gm::kImmaDecodeXScratchBytes;
                    if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for IMMA scratch");
                    gm::imma_register_decode_scratch(e, x_sc, gm::kImmaDecodeXScratchBytes);
                }
                uint8_t* dst_dev = e->dense_ + e->dense_at_;
                e->dense_at_ += slot_advance;
                if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for sym_tp2 output.weight");

                const uint8_t* src = static_cast<const uint8_t*>(e->home(*t).data(*t));
                const size_t src_bytes = e->home(*t).payload(*t);
                const size_t in_row_b = src_bytes / size_t(t_n_out);
                std::vector<uint8_t> packed(out, 0u);
                const unsigned hw_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
                constexpr int kChunk = 2048;
                std::vector<float> f_chunk(size_t(std::min(n_out_pad, kChunk)) * size_t(n_in));
                for (int r0 = 0; r0 < n_out_pad; r0 += kChunk) {
                    const int m = std::min(kChunk, n_out_pad - r0);
                    const unsigned n_thr = std::min(hw_threads, unsigned((m + 63) / 64));
                    auto worker = [&](unsigned tid) {
                        const int per = (m + int(n_thr) - 1) / int(n_thr);
                        const int a = int(tid) * per;
                        const int b = std::min(m, a + per);
                        if (a >= b) return;
                        for (int row = a; row < b; ++row) {
                            const int lr = r0 + row;
                            float* dst_f = f_chunk.data() + size_t(row) * size_t(n_in);
                            if (lr >= local_rows) {
                                std::memset(dst_f, 0, size_t(n_in) * sizeof(float));
                                continue;
                            }
                            const int gr = tp2_eng->vocab.local_to_global(rank, lr);
                            dequant_one_row(src + size_t(gr) * in_row_b, dst_f, n_in);
                        }
                        gm::imma_pack_u3_dense_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed.data(),
                                                    int(n_in), n_out_pad, r0 + a, r0 + b);
                    };
                    if (n_thr <= 1) worker(0);
                    else {
                        std::vector<std::thread> pool;
                        pool.reserve(n_thr);
                        for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                        for (auto& th : pool) th.join();
                    }
                }
                if (const auto err = cudaMemcpy(dst_dev, packed.data(), out, cudaMemcpyHostToDevice);
                    err != cudaSuccess) {
                    throw std::runtime_error("musa_upload_as(sym_tp2 output): cudaMemcpy failed: " +
                                             std::string(cudaGetErrorString(err)));
                }
                gm::ImmaU4DenseMeta meta{};
                meta.base = dst_dev;
                meta.n_in = int(n_in);
                meta.n_out = local_rows;
                meta.n_out_padded = n_out_pad;
                meta.scales_off = gm::imma_u3_meta_off(int(n_in), n_out_pad);
                meta.wsums_off = 0u;
                meta.total_bytes = out;
                meta.orig_type = t->type;
                meta.is_u3 = true;
                gm::imma_register_u4_dense(meta);
                { *out_dev = Dev{dst_dev, t->type, int(n_in), int(n_out)}; return true; }
            }

            // C. Split IMMA matrices (4-way qkv_gate, 3-way qkv, 2-way beta_alpha pad64, row-split, col-split).
            if ((want == Engine::kAnyMat || want == Engine::kExactBF16) && (is_row_split || is_col_split)) {
                const int n_out_pad = gm::imma_pad64(int(n_out));
                const bool is_large_u4_cand =
                    (t->type == ggml_q4_K) ||
                    (all_u4_on && (is_shexp ||
                                   name.find("ssm_out") != std::string::npos ||
                                   name.find("attn_output") != std::string::npos ||
                                   name.find("attn_q.weight") != std::string::npos ||
                                   name.find("attn_qkv_gate") != std::string::npos));
                bool use_u4_s = false;
                if (u4_dense_on && gm::imma_u4_eligible_shape(int(n_in), n_out_pad)) {
                    if (is_nextn && draft_dense_u8_on) use_u4_s = false;
                    else if (is_draft_block && draft_dense_u8_mode == 1) use_u4_s = false;
                    else if (is_beta_alpha) use_u4_s = false;
                    else use_u4_s = is_large_u4_cand;
                }
                if (!gm::imma_u8_eligible_shape_pad(int(n_in), int(n_out))) {
                    throw std::runtime_error("musa_upload_as(sym_tp2 mat): ineligible IMMA shape for " + name);
                }
                const size_t out = use_u4_s ? gm::imma_u4_bytes(int(n_in), n_out_pad)
                                            : gm::imma_u8_bytes(int(n_in), n_out_pad);
                constexpr size_t kDenseTail = 256u;
                const size_t slot_advance = ((out + 255u) & ~size_t(255u)) + kDenseTail;
                if (!e->dense_) {
                    if (imma_scratch_reserve().claim_p0(e)) e->dense_at_ += gm::kImmaDecodeXScratchBytes;
                    e->dense_at_ += slot_advance;
                    { *out_dev = Dev{nullptr, t->type, int(n_in), int(n_out)}; return true; }
                }
                if (imma_scratch_reserve().claim_p1(e, e->dense_)) {
                    uint8_t* x_sc = e->dense_ + e->dense_at_;
                    e->dense_at_ += gm::kImmaDecodeXScratchBytes;
                    if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for IMMA scratch");
                    gm::imma_register_decode_scratch(e, x_sc, gm::kImmaDecodeXScratchBytes);
                }
                uint8_t* dst_dev = e->dense_ + e->dense_at_;
                e->dense_at_ += slot_advance;
                if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for sym_tp2 mat " + name);

                const uint8_t* src = static_cast<const uint8_t*>(e->home(*t).data(*t));
                const size_t src_bytes = e->home(*t).payload(*t);
                const size_t in_row_b = src_bytes / size_t(t_n_out);
                const bool is_qkv_gate = (name.find("attn_qkv_gate") != std::string::npos);
                const bool is_qkv_only = !is_qkv_gate && (name.find("attn_qkv.") != std::string::npos);
                const bool is_attn_gate = (name.find("attn_gate.") != std::string::npos);
                const bool is_ssm_ab_single = !is_beta_alpha &&
                    (name.find("ssm_alpha") != std::string::npos || name.find("ssm_beta") != std::string::npos);
                const bool is_ssm_out = (name.find("ssm_out") != std::string::npos);
                const int q_half = (tp2_eng->orig_conv_dim - tp2_eng->orig_d_inner) / 4;
                const int v_half = tp2_eng->orig_d_inner / 2;
                const int orig_k = tp2_eng->orig_k_heads;
                const int orig_v = tp2_eng->orig_v_heads;
                const int kh = orig_k / 2;
                const int vh = orig_v / 2;
                const int s_dim = (orig_v > 0) ? (tp2_eng->orig_d_inner / orig_v) : 128;
                auto map_gdn_v_head = [&](int64_t lh) -> int64_t {
                    if (kh > 0 && orig_k > 0) {
                        return (lh / kh) * orig_k + int64_t(rank) * kh + (lh % kh);
                    }
                    return int64_t(rank) * vh + lh;
                };

                auto map_src_row = [&](int64_t lr) -> int64_t {
                    if (is_col_split) return lr;
                    if (is_qkv_gate && q_half > 0 && v_half > 0 && s_dim > 0 && (2 * q_half + 2 * v_half == n_out)) {
                        if (lr < q_half) return int64_t(rank) * q_half + lr;
                        if (lr < 2 * q_half) return 2 * q_half + int64_t(rank) * q_half + (lr - q_half);
                        if (lr < 2 * q_half + v_half) {
                            const int64_t vo = lr - 2 * q_half;
                            return 4 * q_half + map_gdn_v_head(vo / s_dim) * s_dim + (vo % s_dim);
                        }
                        const int64_t zo = lr - 2 * q_half - v_half;
                        return 4 * q_half + 2 * v_half + map_gdn_v_head(zo / s_dim) * s_dim + (zo % s_dim);
                    }
                    if (is_qkv_only && q_half > 0 && v_half > 0 && s_dim > 0 && (2 * q_half + v_half == n_out)) {
                        if (lr < q_half) return int64_t(rank) * q_half + lr;
                        if (lr < 2 * q_half) return 2 * q_half + int64_t(rank) * q_half + (lr - q_half);
                        const int64_t vo = lr - 2 * q_half;
                        return 4 * q_half + map_gdn_v_head(vo / s_dim) * s_dim + (vo % s_dim);
                    }
                    if (is_attn_gate && v_half > 0 && s_dim > 0 && n_out == v_half) {
                        return map_gdn_v_head(lr / s_dim) * s_dim + (lr % s_dim);
                    }
                    if (is_beta_alpha && vh > 0 && n_out == 2 * vh) {
                        if (lr < vh) return map_gdn_v_head(lr);
                        return int64_t(orig_v) + map_gdn_v_head(lr - vh);
                    }
                    if (is_ssm_ab_single && vh > 0 && n_out == vh) {
                        return map_gdn_v_head(lr);
                    }
                    return int64_t(rank) * n_out + lr;
                };

                std::vector<uint8_t> packed(out, 0u);
                const unsigned hw_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
                constexpr int kChunk = 2048;
                std::vector<float> f_chunk(size_t(std::min(n_out_pad, kChunk)) * size_t(n_in));
                for (int r0 = 0; r0 < n_out_pad; r0 += kChunk) {
                    const int m = std::min(kChunk, n_out_pad - r0);
                    const unsigned n_thr = std::min(hw_threads, unsigned((m + 63) / 64));
                    auto worker = [&](unsigned tid) {
                        const int per = (m + int(n_thr) - 1) / int(n_thr);
                        const int a = int(tid) * per;
                        const int b = std::min(m, a + per);
                        if (a >= b) return;
                        std::vector<float> col_tmp(is_col_split ? size_t(n_in_full) : 0u);
                        for (int row = a; row < b; ++row) {
                            const int64_t lr = int64_t(r0 + row);
                            float* dst_f = f_chunk.data() + size_t(row) * size_t(n_in);
                            if (lr >= n_out) {
                                std::memset(dst_f, 0, size_t(n_in) * sizeof(float));
                                continue;
                            }
                            const int64_t sr = map_src_row(lr);
                            if (is_col_split) {
                                dequant_one_row(src + size_t(sr) * in_row_b, col_tmp.data(), n_in_full);
                                if (is_ssm_out && vh > 0 && s_dim > 0 && n_in == int64_t(vh) * s_dim) {
                                    for (int64_t lh = 0; lh < vh; ++lh) {
                                        std::memcpy(dst_f + size_t(lh) * size_t(s_dim),
                                                    col_tmp.data() + size_t(map_gdn_v_head(lh)) * size_t(s_dim),
                                                    size_t(s_dim) * sizeof(float));
                                    }
                                } else {
                                    std::memcpy(dst_f, col_tmp.data() + size_t(col_off),
                                                size_t(n_in) * sizeof(float));
                                }
                            } else {
                                dequant_one_row(src + size_t(sr) * in_row_b, dst_f, n_in);
                            }
                        }
                        if (use_u4_s) {
                            gm::imma_pack_u4_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed.data(),
                                                  int(n_in), n_out_pad, r0 + a, r0 + b);
                        } else {
                            gm::imma_pack_u8_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed.data(),
                                                  int(n_in), n_out_pad, r0 + a, r0 + b);
                        }
                    };
                    if (n_thr <= 1) worker(0);
                    else {
                        std::vector<std::thread> pool;
                        pool.reserve(n_thr);
                        for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                        for (auto& th : pool) th.join();
                    }
                }
                if (const auto err = cudaMemcpy(dst_dev, packed.data(), out, cudaMemcpyHostToDevice);
                    err != cudaSuccess) {
                    throw std::runtime_error("musa_upload_as(sym_tp2 mat): cudaMemcpy failed for " + name + ": " +
                                             cudaGetErrorString(err));
                }
                if (use_u4_s) {
                    gm::ImmaU4DenseMeta meta{};
                    meta.base = dst_dev;
                    meta.n_in = int(n_in);
                    meta.n_out = int(n_out);
                    meta.n_out_padded = n_out_pad;
                    meta.scales_off = gm::imma_u4_scales_off(int(n_in), n_out_pad);
                    meta.wsums_off = gm::imma_u4_wsums_off(int(n_in), n_out_pad);
                    meta.total_bytes = out;
                    meta.orig_type = t->type;
                    gm::imma_register_u4_dense(meta);
                } else {
                    gm::ImmaU8Meta meta{};
                    meta.base = dst_dev;
                    meta.n_in = int(n_in);
                    meta.n_out = int(n_out);
                    meta.n_out_padded = n_out_pad;
                    meta.scales_off = gm::imma_u8_scales_off(int(n_in), n_out_pad);
                    meta.wsums_off = gm::imma_u8_wsums_off(int(n_in), n_out_pad);
                    meta.total_bytes = out;
                    meta.orig_type = t->type;
                    gm::imma_register_u8(meta);
                }
                { *out_dev = Dev{dst_dev, t->type, int(n_in), int(n_out)}; return true; }
            }
        }
    }
    return false;
}

Dev musa_upload_as(Engine* e, const strata::TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out,
                   Engine::Want want, float (*fix)(float)) {
    static const bool repack_on = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_REPACK");
        return !(v && v[0] == '0');
    }();
    static const bool u4_dense_on = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_U4_DENSE");
        return !(v && v[0] == '0');
    }();
    static const bool all_u4_on = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_ALL_U4");
        return !(v && v[0] == '0');
    }();
    static const bool repack_shexp = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_SHEXP");
        return !(v && v[0] == '0');
    }();
    static const bool repack_router = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_ROUTER");
        return !(v && v[0] == '0');
    }();
    // HERD_MUSA_IMMA_OUTPUT: "u4" (default, 366 GB/s, saves 107 MiB VRAM), "u8", or "0" (off)
    static const int output_mode = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_OUTPUT");
        if (!v || !*v || std::strcmp(v, "u4") == 0 || std::strcmp(v, "1") == 0) return 4;
        if (std::strcmp(v, "u8") == 0) return 8;
        return 0;
    }();
    // HERD_MUSA_IMMA_HC: "u8" (default, preserves exact HC gate quality), "u4", or "0" (off)
    static const int hc_mode = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_HC");
        if (!v || !*v || std::strcmp(v, "u8") == 0 || std::strcmp(v, "1") == 0) return 8;
        if (std::strcmp(v, "u4") == 0) return 4;
        return 0;
    }();
    if (e && !e->dense_ && e->dense_at_ == 0) {
        imma_scratch_reserve().reset_p0(e);
    }
    if (e && e->dense_ && e->dense_at_ == 0 && e->dense_bytes_ > 0) {
        gm::imma_clear_u8_range(e->dense_, e->dense_bytes_);
        gm::imma_clear_u4_dense_range(e->dense_, e->dense_bytes_);
        gm::imma_clear_decode_scratch_range(e->dense_, e->dense_bytes_);
        gm::tp2_clear_dense_range(e->dense_, e->dense_bytes_);
    }
    const bool is_output = (name == "output.weight");
    const bool is_hc = (name.find("hc_") != std::string::npos);
    const bool is_shexp = (name.find("_shexp") != std::string::npos);
    const bool is_beta_alpha = (name.find("ssm_beta_alpha") != std::string::npos);
    const bool is_router = (name.find("ffn_gate_inp") != std::string::npos) && !is_shexp;
    const bool is_nextn = (name.find("nextn.") != std::string::npos);
    const std::string draft_blk_prefix = (e && e->n_layer_ > 0) ? ("blk." + std::to_string(e->n_layer_) + ".") : std::string();
    const bool is_draft_block = is_nextn || (!draft_blk_prefix.empty() && name.rfind(draft_blk_prefix, 0) == 0);
    // Wave K (MTP accuracy guard) + Wave M4-F1 (selective blk.40 U4):
    // Keep nextn.eh_proj [4096,2048] strictly in lossless IMMA U8 (crushing it collapsed acceptance to 0-20%).
    // Setting HERD_MUSA_DRAFT_BLK40_U4=1 (or HERD_MUSA_DRAFT_DENSE_U8=eh) keeps nextn.* (and blk.40.hc_* via hc_mode)
    // in U8 while letting blk.40 attn_q/attn_output/_shexp use U4 (-14.2 MiB + unlocks SharedAppend & PendingMulSigmoid).
    static const int draft_dense_u8_mode = [] {
        if (const char* v = std::getenv("HERD_MUSA_DRAFT_BLK40_U4"); v && v[0] == '0' && v[1] == '\0') return 1;
        if (const char* v = std::getenv("HERD_MUSA_DRAFT_BLK40_U4"); v && v[0] == '1' && v[1] == '\0') return 2;
        const char* v = std::getenv("HERD_MUSA_DRAFT_DENSE_U8");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '1' && v[1] == '\0') return 1;
        if (v && v[0] == 'e' && v[1] == 'h' && v[2] == '\0') return 2;
        // Wave X9-B S80 real-hardware A/B guard: stacking BLK40_U4=1 with default WO_PERHEAD128=1
        // drops MTP acc_pct by -3.3..-18.0 pp (6/6 workloads regress -0.6%..-15.6%); keep default
        // mode 1 (lossless U8 draft block), opt-in mode 2 via HERD_MUSA_DRAFT_BLK40_U4=1 or =eh.
        return 1;
    }();
    const bool draft_dense_u8_on = (draft_dense_u8_mode >= 1);

    Dev tp2_dev{};
    if (musa_upload_as_sym_tp2(e, t, name, n_in, n_out, want, fix,
                               is_output, is_shexp, is_beta_alpha,
                               is_nextn, is_draft_block, u4_dense_on, all_u4_on,
                               draft_dense_u8_mode, draft_dense_u8_on, &tp2_dev)) {
        return tp2_dev;
    }

    const bool skip_sensitive =
        (n_out < 64) || // keeps sh_gate_inp (n_out=1) & tiny vectors untouched
        (t->type == ggml_f32 && !(is_router && repack_router)) ||
        (is_output && output_mode == 0) ||
        (is_hc && hc_mode == 0) ||
        (is_router && !repack_router) ||
        (is_shexp && !repack_shexp);
    if (!repack_on || !e || !t || fix || skip_sensitive ||
        (want != Engine::kAnyMat && want != Engine::kExactBF16) ||
        !gm::imma_u8_eligible_shape_pad(int(n_in), int(n_out))) {
        return original_upload_as(e, t, name, n_in, n_out, want, fix);
    }
    const uint64_t rest = t->elements() / std::max<uint64_t>(t->shape[0], 1);
    const bool shape_ok = (int64_t(t->shape[0]) == n_in && int64_t(rest) == n_out);
    const bool type_ok = (t->type == ggml_f32 || t->type == ggml_bf16 ||
                          strata::quant::can_dequant(static_cast<strata::quant::Type>(t->type)));
    if (!shape_ok || !type_ok) {
        return original_upload_as(e, t, name, n_in, n_out, want, fix);
    }
    const size_t src_bytes = e->home(*t).payload(*t);
    const size_t in_row = src_bytes / size_t(n_out);
    if (in_row * size_t(n_out) != src_bytes) {
        return original_upload_as(e, t, name, n_in, n_out, want, fix);
    }

    const int n_out_pad = gm::imma_pad64(int(n_out));
    const bool is_hc_down = is_hc && (name.find("_down") != std::string::npos);
    const bool is_hc_up = is_hc && (name.find("_up") != std::string::npos);
    const bool is_large_u4_candidate =
        (t->type == ggml_q4_K) ||
        (all_u4_on && (is_shexp ||
                       name.find("ssm_out") != std::string::npos ||
                       name.find("attn_output") != std::string::npos ||
                       name.find("attn_q.weight") != std::string::npos ||
                       name.find("attn_qkv_gate") != std::string::npos));
    bool use_u4 = false;
    if (u4_dense_on && gm::imma_u4_eligible_shape(int(n_in), n_out_pad)) {
        if (is_output) use_u4 = (output_mode == 4);
        else if (is_nextn && draft_dense_u8_on) use_u4 = false;
        else if (is_draft_block && draft_dense_u8_mode == 1) use_u4 = false;
        else if (is_hc) use_u4 = (hc_mode == 4);
        else if (is_beta_alpha || is_router) use_u4 = false; // tiny (0.12-0.5 MiB): keep U8 for exact decay/routing!
        else use_u4 = is_large_u4_candidate;
    }
    // Wave I: Zero-LUT 3-Bit U3_g256 (0.391 B/param, +0.19 dB vs U4 per-row!) on output.weight (lm_head:
    // 720 -> 507 us @ 391.8 GB/s, -213 us on GPU1!). attn_qkv_gate stays on 40-reg Wave H U4 by default
    // (opt in via HERD_MUSA_U3_WQKV=1 to save an extra 82 MiB VRAM).
    static const bool u3_dense_on = [] {
        const char* v = std::getenv("HERD_MUSA_U3_DENSE");
        return !(v && v[0] == '0');
    }();
    static const bool u3_wqkv_on = [] {
        const char* v = std::getenv("HERD_MUSA_U3_WQKV");
        return v && v[0] == '1';
    }();
    // Wave E (TP=2): Optional Column-Parallel split for large dense projections across GPU0 & GPU1.
    // Default OFF (HERD_MUSA_TP2_DENSE=1 to opt in): keeping dense projections local on GPU0 preserves
    // fused q4_lin_mixed/lin_pair kernels, avoids 160x BAR2 P2P syncs/token, cuts MUSA Graph size in half,
    // and frees +1 GiB on GPU1 so Balanced 40/40 ALL-U4 EP=2 + Tik-Tok runs at peak speed with 0 OOM.
    static const bool tp2_dense_on = [] {
        const char* v = std::getenv("HERD_MUSA_TP2_DENSE");
        return v && v[0] == '1';
    }();
    static const size_t tp2_dense_min_bytes = [] {
        const char* v = std::getenv("HERD_MUSA_TP2_DENSE_MIN_MIB");
        const int mib = (v && std::atoi(v) >= 1) ? std::atoi(v) : 4;
        return size_t(mib) << 20;
    }();
    const bool u3_candidate =
        use_u4 && u3_dense_on && int(n_in) == 2048 && gm::imma_u3_eligible_shape(int(n_in), n_out_pad) &&
        (is_output || (u3_wqkv_on && name.find("attn_qkv_gate") != std::string::npos));
    const size_t full_repack_bytes = u3_candidate ? gm::imma_u3_bytes(int(n_in), n_out_pad)
                                                  : (use_u4 ? gm::imma_u4_bytes(int(n_in), n_out_pad)
                                                            : gm::imma_u8_bytes(int(n_in), n_out_pad));
    const bool use_tp2 = tp2_dense_on && gm::tp2_enabled_by_env() && !e->split_ && e->device_ == 0 &&
                         !u3_candidate &&
                         (n_out_pad == int(n_out)) &&
                         (n_out >= 2048) && ((n_out & 127) == 0) && ((n_in & 63) == 0) &&
                         (n_in <= 4096) && (n_out <= 16384) &&
                         (full_repack_bytes >= tp2_dense_min_bytes) &&
                         gm::tp2_init_runtime();
    // Wave CDM-12: Lossless Asymmetric Group-Quantized U4 (asym_g64 / asym_g128) + S8 Inject Tail
    // strictly scoped to blk.0..39.hc_* (excludes output_hc_* and blk.40/nextn draft block).
    static const int gr_u4_asym_group = []() -> int {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM");
        if (!v || v[0] == '\0' || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) return 0;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "g64") == 0) return 64;
        if (std::strcmp(v, "g128") == 0) return 128;
        std::fprintf(stderr,
                     "[herd-imma-u4] FATAL: invalid HERD_MUSA_GR_U4_ASYM='%s' (expected unset, 0, off, 1, g64, or g128)\n",
                     v);
        std::abort();
    }();
    const bool use_gr_u4_asym =
        (gr_u4_asym_group == 64 || gr_u4_asym_group == 128) &&
        is_hc && !is_draft_block && (name.rfind("blk.", 0) == 0) &&
        !use_tp2 && (int(n_in) >= 256) && ((int(n_in) & 127) == 0) && (int(n_out) >= 64);
    const gm::ImmaGrAsymLayout asym_lay =
        use_gr_u4_asym ? gm::imma_gr_asym_layout(int(n_in), int(n_out), gr_u4_asym_group)
                       : gm::ImmaGrAsymLayout{};
    // Wave K (Black Magic 5B): Lossless SmoothQuant U4 for Hyper-Connection hc_*_down[_inject]
    // (stores invertible FP16 per-channel scales at smooth_off, keeping w_norm & gr_xn 100% untouched!).
    static const bool gr_smooth_u4_on = [] {
        const char* v = std::getenv("HERD_MUSA_GR_SMOOTH_U4");
        return !(v && v[0] == '0');
    }();
    const bool use_u3 = u3_candidate && !use_tp2 && !use_gr_u4_asym;
    const bool use_smooth_u4 = !use_gr_u4_asym && use_u4 && !use_u3 && !use_tp2 && gr_smooth_u4_on && is_hc_down && int(n_in) == 8192;
    const int local_rows = use_tp2 ? int(n_out / 2) : n_out_pad;
    const size_t out = use_gr_u4_asym ? asym_lay.total_bytes
                                      : (use_u3 ? gm::imma_u3_bytes(int(n_in), local_rows)
                                                : (use_smooth_u4 ? gm::imma_u4_smooth_bytes(int(n_in), local_rows)
                                                                 : (use_u4 ? gm::imma_u4_bytes(int(n_in), local_rows)
                                                                           : gm::imma_u8_bytes(int(n_in), local_rows))));
    constexpr size_t kDenseTail = 256u;
    const size_t slot_advance = ((out + 255u) & ~size_t(255u)) + kDenseTail;

    if (!e->dense_) {
        if (imma_scratch_reserve().claim_p0(e)) {
            e->dense_at_ += gm::kImmaDecodeXScratchBytes;
        }
        const Dev d{nullptr, t->type, int(n_in), int(n_out)};
        e->dense_at_ += slot_advance;
        return d;
    }

    if (imma_scratch_reserve().claim_p1(e, e->dense_)) {
        uint8_t* x_sc = e->dense_ + e->dense_at_;
        e->dense_at_ += gm::kImmaDecodeXScratchBytes;
        if (e->dense_at_ > e->dense_bytes_) {
            throw std::logic_error("the dense arena is too small for IMMA decode scratch");
        }
        gm::imma_register_decode_scratch(e, x_sc, gm::kImmaDecodeXScratchBytes);
    }

    uint8_t* dst_dev = e->dense_ + e->dense_at_;
    const Dev d{dst_dev, t->type, int(n_in), int(n_out)};
    e->dense_at_ += slot_advance;
    if (e->dense_at_ > e->dense_bytes_) {
        throw std::logic_error("the dense arena is too small for IMMA " + t->name);
    }

    const uint8_t* src = static_cast<const uint8_t*>(e->home(*t).data(*t));
    const unsigned hw_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    constexpr int kChunkRows = 2048;

    auto pack_slice = [&](int row_offset, int slice_rows, std::vector<uint8_t>& packed_out) {
        packed_out.resize(out);
        if (use_gr_u4_asym) {
            const int real_rows = int(n_out);
            std::vector<float> f_full(size_t(real_rows) * size_t(n_in));
            for (int row = 0; row < real_rows; ++row) {
                float* row_dst = f_full.data() + size_t(row) * size_t(n_in);
                const uint8_t* row_src = src + size_t(row) * in_row;
                if (t->type == ggml_f32) {
                    std::memcpy(row_dst, row_src, size_t(n_in) * sizeof(float));
                } else if (t->type == ggml_bf16) {
                    const auto* h = reinterpret_cast<const uint16_t*>(row_src);
                    for (int64_t j = 0; j < n_in; ++j) {
                        uint32_t bits = uint32_t(h[j]) << 16;
                        float val = 0.0f;
                        std::memcpy(&val, &bits, sizeof(float));
                        row_dst[j] = val;
                    }
                } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(t->type), row_src, row_dst, n_in)) {
                    std::memset(row_dst, 0, size_t(n_in) * sizeof(float));
                }
            }
            if (!gm::imma_gr_asym_pack_host(f_full.data(), int(n_in), real_rows, gr_u4_asym_group, packed_out.data())) {
                throw std::runtime_error("musa_upload_as: imma_gr_asym_pack_host failed for " + t->name);
            }
            return;
        }
        if (use_smooth_u4) {
            std::vector<float> f_full(size_t(slice_rows) * size_t(n_in));
            for (int row = 0; row < slice_rows; ++row) {
                const int64_t src_row = int64_t(row_offset + row);
                float* row_dst = f_full.data() + size_t(row) * size_t(n_in);
                if (src_row >= n_out) {
                    std::memset(row_dst, 0, size_t(n_in) * sizeof(float));
                    continue;
                }
                const uint8_t* row_src = src + size_t(src_row) * in_row;
                if (t->type == ggml_f32) {
                    std::memcpy(row_dst, row_src, size_t(n_in) * sizeof(float));
                } else if (t->type == ggml_bf16) {
                    const auto* h = reinterpret_cast<const uint16_t*>(row_src);
                    for (int64_t j = 0; j < n_in; ++j) {
                        uint32_t bits = uint32_t(h[j]) << 16;
                        float val = 0.0f;
                        std::memcpy(&val, &bits, sizeof(float));
                        row_dst[j] = val;
                    }
                } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(t->type), row_src, row_dst, n_in)) {
                    std::memset(row_dst, 0, size_t(n_in) * sizeof(float));
                }
            }
            gm::imma_pack_u4_smooth_matrix(f_full.data(), packed_out.data(), int(n_in), slice_rows);
            return;
        }
        std::vector<float> f_chunk(size_t(std::min(slice_rows, kChunkRows)) * size_t(n_in));
        for (int r0 = 0; r0 < slice_rows; r0 += kChunkRows) {
            const int m = std::min(kChunkRows, slice_rows - r0);
            const unsigned n_thr = std::min(hw_threads, unsigned((m + 63) / 64));
            auto worker = [&](unsigned tid) {
                const int rows_per = (m + int(n_thr) - 1) / int(n_thr);
                const int a = int(tid) * rows_per;
                const int b = std::min(m, a + rows_per);
                if (a >= b) return;
                for (int row = a; row < b; ++row) {
                    const int64_t src_row = int64_t(row_offset + r0 + row);
                    float* row_dst = f_chunk.data() + size_t(row) * size_t(n_in);
                    if (src_row >= n_out) {
                        std::memset(row_dst, 0, size_t(n_in) * sizeof(float));
                        continue;
                    }
                    const uint8_t* row_src = src + size_t(src_row) * in_row;
                    if (t->type == ggml_f32) {
                        std::memcpy(row_dst, row_src, size_t(n_in) * sizeof(float));
                    } else if (t->type == ggml_bf16) {
                        const auto* h = reinterpret_cast<const uint16_t*>(row_src);
                        for (int64_t j = 0; j < n_in; ++j) {
                            uint32_t bits = uint32_t(h[j]) << 16;
                            float val = 0.0f;
                            std::memcpy(&val, &bits, sizeof(float));
                            row_dst[j] = val;
                        }
                    } else {
                        if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(t->type), row_src, row_dst, n_in)) {
                            std::memset(row_dst, 0, size_t(n_in) * sizeof(float));
                        }
                    }
                }
                if (use_u3) {
                    gm::imma_pack_u3_dense_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed_out.data(),
                                                int(n_in), slice_rows, r0 + a, r0 + b);
                } else if (use_u4 && is_hc_up) {
                    gm::imma_pack_u4_rows_fine(f_chunk.data() + size_t(a) * size_t(n_in), packed_out.data(),
                                               int(n_in), slice_rows, r0 + a, r0 + b);
                } else if (use_u4) {
                    gm::imma_pack_u4_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed_out.data(),
                                          int(n_in), slice_rows, r0 + a, r0 + b);
                } else {
                    gm::imma_pack_u8_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed_out.data(),
                                          int(n_in), slice_rows, r0 + a, r0 + b);
                }
            };
            if (n_thr <= 1) {
                worker(0);
            } else {
                std::vector<std::thread> pool;
                pool.reserve(n_thr);
                for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                for (auto& th : pool) th.join();
            }
        }
    };

    std::vector<uint8_t> packed;
    pack_slice(0, local_rows, packed);
    if (const auto err = cudaMemcpy(dst_dev, packed.data(), out, cudaMemcpyHostToDevice); err != cudaSuccess) {
        throw std::runtime_error("musa_upload_as: cudaMemcpy failed for " + t->name + ": " + cudaGetErrorString(err));
    }

    if (use_tp2) {
        std::vector<uint8_t> packed_hi;
        pack_slice(local_rows, local_rows, packed_hi);
        const size_t sc_off = use_u4 ? gm::imma_u4_scales_off(int(n_in), local_rows)
                                     : gm::imma_u8_scales_off(int(n_in), local_rows);
        const size_t ws_off = use_u4 ? gm::imma_u4_wsums_off(int(n_in), local_rows)
                                     : gm::imma_u8_wsums_off(int(n_in), local_rows);
        if (!gm::tp2_upload_dense_peer(dst_dev, packed_hi.data(), out, int(n_in), int(n_out),
                                       sc_off, ws_off, use_u4, t->type)) {
            throw std::runtime_error("musa_upload_as: tp2_upload_dense_peer failed for " + t->name);
        }
    } else if (use_gr_u4_asym) {
        gm::ImmaU4DenseMeta meta{};
        meta.base = dst_dev;
        meta.n_in = int(n_in);
        meta.n_out = int(n_out);
        meta.n_out_padded = n_out_pad;
        meta.scales_off = asym_lay.meta_off;
        meta.wsums_off = 0u;
        meta.total_bytes = out;
        meta.orig_type = t->type;
        meta.is_u3 = false;
        meta.smooth_off = 0u;
        meta.asym_group = gr_u4_asym_group;
        meta.u8_tail_rows = asym_lay.tail_rows;
        meta.tail_off = asym_lay.tail_off;
        meta.tail_scales_off = asym_lay.tail_scales_off;
        gm::imma_register_u4_dense(meta);
    } else if (use_u3) {
        gm::ImmaU4DenseMeta meta{};
        meta.base = dst_dev;
        meta.n_in = int(n_in);
        meta.n_out = int(n_out);
        meta.n_out_padded = n_out_pad;
        meta.scales_off = gm::imma_u3_meta_off(int(n_in), n_out_pad);
        meta.wsums_off = 0u;
        meta.total_bytes = out;
        meta.orig_type = t->type;
        meta.is_u3 = true;
        gm::imma_register_u4_dense(meta);
    } else if (use_u4) {
        gm::ImmaU4DenseMeta meta{};
        meta.base = dst_dev;
        meta.n_in = int(n_in);
        meta.n_out = int(n_out);
        meta.n_out_padded = n_out_pad;
        meta.scales_off = gm::imma_u4_scales_off(int(n_in), n_out_pad);
        meta.wsums_off = gm::imma_u4_wsums_off(int(n_in), n_out_pad);
        meta.total_bytes = out;
        meta.orig_type = t->type;
        meta.smooth_off = use_smooth_u4 ? gm::imma_u4_smooth_off(int(n_in), n_out_pad) : 0u;
        gm::imma_register_u4_dense(meta);
    } else {
        gm::ImmaU8Meta meta{};
        meta.base = dst_dev;
        meta.n_in = int(n_in);
        meta.n_out = int(n_out);
        meta.n_out_padded = n_out_pad;
        meta.scales_off = gm::imma_u8_scales_off(int(n_in), n_out_pad);
        meta.wsums_off = gm::imma_u8_wsums_off(int(n_in), n_out_pad);
        meta.total_bytes = out;
        meta.orig_type = t->type;
        gm::imma_register_u8(meta);
    }

    static std::atomic<int> logged{0};
    if (std::getenv("HERD_SEAM_TRACE") && logged.fetch_add(1, std::memory_order_relaxed) < 32) {
        std::fprintf(stderr, "[herd-imma] repacked %s [%lld x %lld (pad %d)] type=%u -> %s %zu B\n",
                     t->name.c_str(), (long long)n_in, (long long)n_out, n_out_pad, t->type, use_u4 ? "U4" : "U8", out);
    }
    return d;
}

// Wave X41-D: Exact per-layer GGUF bits-per-weight predicate (<= 3.5 bpw <=> 16*b <= 7*v).
// Fail-closed: F32/F16/BF16 or unknown types (b == 0 || v <= 0) return false (retain U4).
static inline bool musa_gguf_type_bpw_le_3p5(uint32_t tp) noexcept {
    const size_t b = strata::poly::type_block_bytes(tp);
    const int v = strata::poly::type_block_values(tp);
    if (b == 0 || v <= 0) return false;
    return (b * 16u) <= (size_t(v) * 7u);
}

// Wave X41-D: Fail-closed parser for HERD_MUSA_U3_EXPERTS=auto|AUTO (keeps legacy IIFE lambdas untouched).
// Legal values: unset, "", "0", "1", "main", "MAIN", "auto", "AUTO". Any other value aborts fail-closed.
static inline bool musa_u3_experts_auto_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
    if (!v || !v[0]) return false;
    if ((v[0] == '0' || v[0] == '1') && v[1] == '\0') return false;
    if (std::strcmp(v, "main") == 0 || std::strcmp(v, "MAIN") == 0) return false;
    if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) return true;
    std::fprintf(stderr,
                 "[herd-musa] FATAL: invalid HERD_MUSA_U3_EXPERTS='%s' "
                 "(expected unset, '', '0', '1', 'main', 'MAIN', 'auto', or 'AUTO')\n",
                 v);
    std::abort();
}

// Wave X42-B: Fail-closed toggle for single-GPU Whole-Pass Seam & compact U3 VRAM packing (default ON).
static inline bool musa_single_gpu_fastpath_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_SINGLE_GPU_FAST");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] FATAL: invalid HERD_MUSA_SINGLE_GPU_FAST='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// Wave X42-B: Fail-closed toggle for single-GPU U3 prompt_batch trim under --batch --draft (default ON).
static inline bool musa_single_gpu_trim_prompt_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_SINGLE_GPU_TRIM_PROMPT");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] FATAL: invalid HERD_MUSA_SINGLE_GPU_TRIM_PROMPT='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// Wave C: Offline in-place routed expert replacement into Engine::exp_ (ZERO duplicate weights!).
// Packs all routed experts on this GPU directly into U4 Contig64 IMMA layout and freezes the cache
// so original IQ2_S/IQ3_XXS bytes are never allocated or mixed into Engine::exp_.
void musa_fill_expert_cache(Engine* e) {
    static const bool experts_u4_on = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_EXPERTS");
        return !(v && v[0] == '0');
    }();
    if (!experts_u4_on || !e || !e->opt_.gpu_experts || e->n_moe_ <= 0 || e->expert_cap_ >= 0 ||
        e->pool_on_ || e->exp_ || e->gelu_ || (e->situ_beta_ > 0.0f) ||
        e->n_expert_ < 1 || e->n_expert_ > 256 || int(e->layers_.size()) > 64 ||
        !gm::imma_u4_eligible_shape(e->n_embd_, e->n_ff_exp_) ||
        !gm::imma_u4_eligible_shape(e->n_ff_exp_, e->n_embd_)) {
        original_fill_expert_cache(e);
        return;
    }

    const int n_embd = e->n_embd_;
    const int n_ff = e->n_ff_exp_;
    const int n_exp = e->n_expert_;

    auto dequant_ok = [](uint32_t tp) {
        return tp == ggml_f32 || tp == ggml_bf16 ||
               strata::quant::can_dequant(static_cast<strata::quant::Type>(tp));
    };

    int moe_layers = 0;
    uint64_t layer_mask = 0;
    for (int il = 0; il < int(e->layers_.size()); ++il) {
        const Layer& L = e->layers_[size_t(il)];
        if (!L.moe) continue;
        if (!L.exp_gate || !L.exp_up || !L.exp_down ||
            !L.h_s_gate.empty() || !L.h_s_up.empty() || !L.h_s_down.empty() ||
            !dequant_ok(L.gu_type) || !dequant_ok(L.u_type) || !dequant_ok(L.d_type) ||
            (L.gu_bytes % size_t(n_ff)) != 0 || (L.u_bytes % size_t(n_ff)) != 0 ||
            (L.d_bytes % size_t(n_embd)) != 0) {
            original_fill_expert_cache(e);
            return;
        }
        ++moe_layers;
        layer_mask |= (uint64_t(1) << unsigned(il));
    }
    if (moe_layers <= 0 || moe_layers != e->n_moe_) {
        original_fill_expert_cache(e);
        return;
    }

    const size_t gate_bytes = gm::imma_u4_align256(gm::imma_u4_bytes(n_embd, n_ff));
    const size_t up_bytes = gate_bytes;
    const size_t down_bytes = gm::imma_u4_align256(gm::imma_u4_bytes(n_ff, n_embd));
    const size_t u4_slot_bytes = gm::imma_u4_align256(gate_bytes + up_bytes + down_bytes) + 256u;
    const bool need_own_scratch = (gm::imma_lookup_decode_scratch(e) == nullptr);
    const size_t own_scratch_bytes = need_own_scratch ? gm::kImmaDecodeXScratchBytes : size_t(0);

    // Wave CDM-10B: Symmetric TP+EP=2 Even/Odd 128+128 ALL-U4 expert residency!
    // GPU0 (rank=0) loads only even experts (0,2,...,254) for ALL moe_layers (incl. blk.40);
    // GPU1 (rank=1) loads only odd  experts (1,3,...,255) for ALL moe_layers (~7.8-8.0 GiB/card).
    // Reuses native 256-entry L.slot table (local -> real GPU ptr, remote -> e->exp_ sentinel so
    // outside_bytes_ == 0 while q4_route_card marks non-local slots eid=-1, wt=0.0f).
    if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e); tp2_eng && (n_exp % 2 == 0)) {
        const int rank = tp2_eng->rank;
        const int n_half = n_exp / 2;
        const size_t total_per_card = size_t(moe_layers) * size_t(n_half) * u4_slot_bytes;
        size_t free_cur = 0, tot_cur = 0;
        const bool ok_mem = (cudaMemGetInfo(&free_cur, &tot_cur) == cudaSuccess);
        const size_t min_margin = size_t(1536) << 20;
        if (!ok_mem || free_cur <= total_per_card + min_margin + own_scratch_bytes + 256u) {
            throw std::runtime_error("musa_fill_expert_cache(sym-tp2): insufficient VRAM on dev=" +
                                     std::to_string(e->device_) + " (free=" +
                                     std::to_string(free_cur >> 20) + " MiB, need=" +
                                     std::to_string((total_per_card + min_margin) >> 20) + " MiB)");
        }
        e->reserve_mib_ = 1536;
        e->exp_ = static_cast<uint8_t*>(e->dmalloc(total_per_card + own_scratch_bytes + 256u, "the sym-TP2 expert cache"));
        if (cudaMemset(e->exp_, 0, total_per_card + own_scratch_bytes + 256u) != cudaSuccess) {
            throw std::runtime_error("musa_fill_expert_cache(sym-tp2): cudaMemset failed");
        }
        if (need_own_scratch) {
            gm::imma_register_decode_scratch(e, e->exp_ + total_per_card, own_scratch_bytes);
        }
        e->exp_at_ = 0;
        e->slot_max_ = u4_slot_bytes;
        e->n_trade_ = 1;

        auto dequant_mat = [](uint32_t tp, const uint8_t* src, size_t row_bytes, float* dst, int ni, int no) {
            for (int r = 0; r < no; ++r) {
                const uint8_t* rs = src + size_t(r) * row_bytes;
                float* rd = dst + size_t(r) * size_t(ni);
                if (tp == ggml_f32) {
                    std::memcpy(rd, rs, size_t(ni) * sizeof(float));
                } else if (tp == ggml_bf16) {
                    const auto* h = reinterpret_cast<const uint16_t*>(rs);
                    for (int j = 0; j < ni; ++j) {
                        uint32_t bits = uint32_t(h[j]) << 16;
                        float v = 0.0f;
                        std::memcpy(&v, &bits, sizeof(float));
                        rd[j] = v;
                    }
                } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(tp), rs, rd, ni)) {
                    std::memset(rd, 0, size_t(ni) * sizeof(float));
                }
            }
        };

        const unsigned hw_threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
        constexpr int kBatch = 32;
        std::vector<uint8_t> host_batch(size_t(kBatch) * u4_slot_bytes);
        const size_t max_mat_floats = size_t(n_embd) * size_t(n_ff);
        size_t dev_at = 0;

        for (int il = 0; il < int(e->layers_.size()); ++il) {
            Layer& L = e->layers_[size_t(il)];
            if (!L.moe) continue;
            const size_t g_row_b = L.gu_bytes / size_t(n_ff);
            const size_t u_row_b = L.u_bytes / size_t(n_ff);
            const size_t d_row_b = L.d_bytes / size_t(n_embd);
            for (int off = 0; off < n_half; off += kBatch) {
                const int cnt = std::min(kBatch, n_half - off);
                const unsigned n_thr = std::min(hw_threads, unsigned(cnt));
                auto worker = [&](unsigned tid) {
                    std::vector<float> tmp(max_mat_floats);
                    for (int j = int(tid); j < cnt; j += int(n_thr)) {
                        const size_t ei = size_t((off + j) * 2 + rank);
                        uint8_t* dst = host_batch.data() + size_t(j) * u4_slot_bytes;
                        dequant_mat(L.gu_type, L.exp_gate + ei * L.gu_stride, g_row_b, tmp.data(), n_embd, n_ff);
                        gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                        dequant_mat(L.u_type, L.exp_up + ei * L.u_stride, u_row_b, tmp.data(), n_embd, n_ff);
                        gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes, n_embd, n_ff, 0, n_ff);
                        dequant_mat(L.d_type, L.exp_down + ei * L.d_bytes, d_row_b, tmp.data(), n_ff, n_embd);
                        gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes + up_bytes, n_ff, n_embd, 0, n_embd);
                    }
                };
                if (n_thr <= 1) worker(0);
                else {
                    std::vector<std::thread> pool;
                    pool.reserve(n_thr);
                    for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                    for (auto& th : pool) th.join();
                }

                const size_t copy_bytes = size_t(cnt) * u4_slot_bytes;
                uint8_t* dev_dst = e->exp_ + dev_at;
                if (const auto err = cudaMemcpy(dev_dst, host_batch.data(), copy_bytes, cudaMemcpyHostToDevice);
                    err != cudaSuccess) {
                    throw std::runtime_error(std::string("sym_tp2 cudaMemcpy failed: ") + cudaGetErrorString(err));
                }
                for (int j = 0; j < cnt; ++j) {
                    const size_t local_ei = size_t((off + j) * 2 + rank);
                    const size_t remote_ei = local_ei ^ size_t(1);
                    L.slot[local_ei] = dev_dst + size_t(j) * u4_slot_bytes;
                    L.slot[remote_ei] = e->exp_;
                }
                dev_at += copy_bytes;
            }
            L.slot_bytes = u4_slot_bytes;
            L.trade = 0;
            L.card = 1;
        }

        e->exp_at_ = total_per_card;
        e->cached_ = moe_layers * n_exp;
        e->full_bytes_ = total_per_card;
        e->full_cached_ = e->cached_;
        e->freeze_experts_asked_ = true;
        e->freeze_experts_ = true;
        e->stage_trims_ = false;
        e->stage_wide_ = 0;
        e->stage_narrow_ = 0;
        e->stage_bytes_ = 0;

        musa_upload_draft_slots(e);
        gm::imma_clear_u4_experts(e);
        gm::ImmaU4ExpertLayer info_u4{};
        info_u4.engine_key = e;
        info_u4.n_embd = n_embd;
        info_u4.n_ff = n_ff;
        info_u4.n_expert = n_exp;
        info_u4.gate_off = 0;
        info_u4.up_off = gate_bytes;
        info_u4.down_off = gate_bytes + up_bytes;
        info_u4.gu_scales_off = gm::imma_u4_scales_off(n_embd, n_ff);
        info_u4.gu_wsums_off = gm::imma_u4_wsums_off(n_embd, n_ff);
        info_u4.d_scales_off = gm::imma_u4_scales_off(n_ff, n_embd);
        info_u4.d_wsums_off = gm::imma_u4_wsums_off(n_ff, n_embd);
        info_u4.slot_bytes = u4_slot_bytes;
        info_u4.layer_mask = layer_mask;
        info_u4.is_u3 = false;
        gm::imma_register_u4_experts(info_u4);

        size_t free_after = 0, tot_after = 0;
        (void)cudaMemGetInfo(&free_after, &tot_after);
        std::fprintf(stderr,
                     "[herd-sym-tp2] dev=%d loaded %d/%d ALL-U4 layers x %d %s experts "
                     "(%zu MiB exp_; real free=%zu MiB)\n",
                     e->device_, moe_layers, int(e->layers_.size()), n_half,
                     rank == 0 ? "EVEN" : "ODD", total_per_card >> 20, free_after >> 20);
        return;
    }

    // Wave E-Sym Plan B (HERD_MUSA_SYM_EP2=1 with --layer-split):
    // Dense/KV/GDN stay strictly PP-split 20+20 (zero mirror, saves ~2 GiB/card!), while all 40
    // MoE layers' 256 U4 experts are split 1:1 symmetrically (128 on GPU0 + 128 on GPU1 = 7.8 GiB/card).
    // Both cards finish with 4.4-4.7 GiB free, 40/40 ALL-U4, and zero single-stream MoE idle!
    if (e->split_ && gm::sym_ep2_enabled_by_env() && (n_exp % 2 == 0) &&
        (e->device_ == 0 || e->device_ == 1) && gm::sym_pp_init_runtime(/*with_ep2=*/true) &&
        gm::sym_ep2_is_ready()) {
        struct SymEp2Pairing {
            Engine* e0 = nullptr;
            std::vector<void*> h_slots0;
            size_t e0_at = 0;
            size_t total_per_card = 0;
            uint64_t mask0 = 0;
        };
        static SymEp2Pairing pair_state{};

        const int n_half = n_exp / 2;
        const int total_layers = e->n_layer_;
        const size_t total_per_card = size_t(total_layers) * size_t(n_half) * u4_slot_bytes;

        auto dequant_mat = [](uint32_t tp, const uint8_t* src, size_t row_bytes, float* dst, int ni, int no) {
            for (int r = 0; r < no; ++r) {
                const uint8_t* rs = src + size_t(r) * row_bytes;
                float* rd = dst + size_t(r) * size_t(ni);
                if (tp == ggml_f32) {
                    std::memcpy(rd, rs, size_t(ni) * sizeof(float));
                } else if (tp == ggml_bf16) {
                    const auto* h = reinterpret_cast<const uint16_t*>(rs);
                    for (int j = 0; j < ni; ++j) {
                        uint32_t bits = uint32_t(h[j]) << 16;
                        float v = 0.0f;
                        std::memcpy(&v, &bits, sizeof(float));
                        rd[j] = v;
                    }
                } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(tp), rs, rd, ni)) {
                    std::memset(rd, 0, size_t(ni) * sizeof(float));
                }
            }
        };

        auto pack_half_to_dev = [&](Engine* src_eng, int target_dev, uint8_t* dev_base, size_t& dev_at,
                                    int global_start, int count_total, std::vector<void*>& slot_table,
                                    bool fill_owner_slots) {
            const unsigned hw_threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
            constexpr int kBatch = 32;
            std::vector<uint8_t> host_batch(size_t(kBatch) * u4_slot_bytes);
            const size_t max_mat_floats = size_t(n_embd) * size_t(n_ff);
            int prev_dev = 0;
            cudaGetDevice(&prev_dev);

            for (int il = 0; il < int(src_eng->layers_.size()); ++il) {
                Layer& L = src_eng->layers_[size_t(il)];
                if (!L.moe) continue;
                const size_t g_row_b = L.gu_bytes / size_t(n_ff);
                const size_t u_row_b = L.u_bytes / size_t(n_ff);
                const size_t d_row_b = L.d_bytes / size_t(n_embd);
                for (int off = 0; off < count_total; off += kBatch) {
                    const int cnt = std::min(kBatch, count_total - off);
                    const unsigned n_thr = std::min(hw_threads, unsigned(cnt));
                    auto worker = [&](unsigned tid) {
                        std::vector<float> tmp(max_mat_floats);
                        for (int j = int(tid); j < cnt; j += int(n_thr)) {
                            const size_t ei = size_t(global_start + off + j);
                            uint8_t* dst = host_batch.data() + size_t(j) * u4_slot_bytes;
                            dequant_mat(L.gu_type, L.exp_gate + ei * L.gu_stride, g_row_b, tmp.data(), n_embd, n_ff);
                            gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                            dequant_mat(L.u_type, L.exp_up + ei * L.u_stride, u_row_b, tmp.data(), n_embd, n_ff);
                            gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes, n_embd, n_ff, 0, n_ff);
                            dequant_mat(L.d_type, L.exp_down + ei * L.d_bytes, d_row_b, tmp.data(), n_ff, n_embd);
                            gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes + up_bytes, n_ff, n_embd, 0, n_embd);
                        }
                    };
                    if (n_thr <= 1) worker(0);
                    else {
                        std::vector<std::thread> pool;
                        pool.reserve(n_thr);
                        for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                        for (auto& th : pool) th.join();
                    }

                    const size_t copy_bytes = size_t(cnt) * u4_slot_bytes;
                    uint8_t* dev_dst = dev_base + dev_at;
                    cudaSetDevice(target_dev);
                    if (const auto err = cudaMemcpy(dev_dst, host_batch.data(), copy_bytes, cudaMemcpyHostToDevice);
                        err != cudaSuccess) {
                        cudaSetDevice(prev_dev);
                        throw std::runtime_error(std::string("sym_ep2 cudaMemcpy failed: ") + cudaGetErrorString(err));
                    }
                    cudaSetDevice(prev_dev);
                    for (int j = 0; j < cnt; ++j) {
                        const int local_idx = off + j;
                        const int global_idx = global_start + local_idx;
                        uint8_t* p = dev_dst + size_t(j) * u4_slot_bytes;
                        slot_table[size_t(il) * size_t(n_half) + size_t(local_idx)] = p;
                        if (fill_owner_slots) L.slot[size_t(global_idx)] = p;
                    }
                    dev_at += copy_bytes;
                }
            }
        };

        size_t free_cur = 0, tot_cur = 0;
        const bool ok_mem = (cudaMemGetInfo(&free_cur, &tot_cur) == cudaSuccess);
        const size_t min_sym_margin = size_t(2800) << 20;
        if (ok_mem && free_cur > total_per_card + min_sym_margin + own_scratch_bytes + 256u) {
            e->reserve_mib_ = 2800;
            e->exp_ = static_cast<uint8_t*>(e->dmalloc(total_per_card + own_scratch_bytes + 256u, "the sym-EP2 expert cache"));
            if (cudaMemset(e->exp_, 0, total_per_card + own_scratch_bytes + 256u) != cudaSuccess) {
                throw std::runtime_error("musa_fill_expert_cache(sym-ep2): cudaMemset failed");
            }
            if (need_own_scratch) {
                gm::imma_register_decode_scratch(e, e->exp_ + total_per_card, own_scratch_bytes);
            }
            e->exp_at_ = 0;
            e->slot_max_ = u4_slot_bytes;
            e->n_trade_ = 1;

            if (e->device_ == 0) {
                pair_state.e0 = e;
                pair_state.h_slots0.assign(size_t(total_layers) * size_t(n_half), nullptr);
                pair_state.e0_at = 0;
                pair_state.total_per_card = total_per_card;
                pair_state.mask0 = layer_mask;
                // Pack e0's layers [lo0..hi0) experts [0..n_half) onto GPU0 immediately.
                pack_half_to_dev(e, 0, e->exp_, pair_state.e0_at, 0, n_half, pair_state.h_slots0, true);
                e->exp_at_ = total_per_card;
                for (int il = 0; il < int(e->layers_.size()); ++il) {
                    Layer& L = e->layers_[size_t(il)];
                    if (!L.moe) continue;
                    L.slot_bytes = u4_slot_bytes;
                    L.trade = 0;
                    L.card = 1;
                    // Mark remote half slots non-null temporarily so Engine::load() keeps outside_bytes_ == 0
                    // (overwritten with exact GPU1 slot pointers once e1 finishes pairing below).
                    for (int j = n_half; j < n_exp; ++j) L.slot[size_t(j)] = e->exp_;
                }
                e->cached_ = moe_layers * n_exp;
                e->full_bytes_ = total_per_card;
                e->full_cached_ = e->cached_;
                e->freeze_experts_asked_ = true;
                e->freeze_experts_ = true;
                e->stage_trims_ = false;
                e->stage_wide_ = 0;
                e->stage_narrow_ = 0;
                e->stage_bytes_ = 0;
                size_t free_after0 = 0, tot_after0 = 0;
                (void)cudaMemGetInfo(&free_after0, &tot_after0);
                std::fprintf(stderr,
                             "[herd-sym-ep2] dev=0 staged %d local layers x %d experts (%zu MiB arena; real free=%zu MiB)\n",
                             moe_layers, n_half, total_per_card >> 20, free_after0 >> 20);
                return;
            } else if (e->device_ == 1 && pair_state.e0) {
                Engine* e0 = pair_state.e0;
                std::vector<void*> h_slots1(size_t(total_layers) * size_t(n_half), nullptr);
                size_t e1_at = 0;
                // 1. Pack e0's layers [lo0..hi0) experts [n_half..n_exp) onto GPU1 (updates e0's remote L.slot).
                pack_half_to_dev(e0, 1, e->exp_, e1_at, n_half, n_half, h_slots1, true);
                // 2. Pack e1's layers [lo1..hi1) experts [0..n_half) onto GPU0 (into e0->exp_!).
                pack_half_to_dev(e, 0, e0->exp_, pair_state.e0_at, 0, n_half, pair_state.h_slots0, true);
                // 3. Pack e1's layers [lo1..hi1) experts [n_half..n_exp) onto GPU1 (into e->exp_!).
                pack_half_to_dev(e, 1, e->exp_, e1_at, n_half, n_half, h_slots1, true);

                e->exp_at_ = total_per_card;
                for (int il = 0; il < int(e->layers_.size()); ++il) {
                    Layer& L = e->layers_[size_t(il)];
                    if (!L.moe) continue;
                    L.slot_bytes = u4_slot_bytes;
                    L.trade = 0;
                    L.card = 1;
                }
                e->cached_ = moe_layers * n_exp;
                e->full_bytes_ = total_per_card;
                e->full_cached_ = e->cached_;
                e->freeze_experts_asked_ = true;
                e->freeze_experts_ = true;
                e->stage_trims_ = false;
                e->stage_wide_ = 0;
                e->stage_narrow_ = 0;
                e->stage_bytes_ = 0;

                gm::SymEp2Context sctx{};
                sctx.engine0 = e0;
                sctx.engine1 = e;
                sctx.n_embd = n_embd;
                sctx.n_ff = n_ff;
                sctx.n_expert_total = n_exp;
                sctx.n_expert_half = n_half;
                sctx.n_layers = total_layers;
                sctx.gate_off = 0;
                sctx.up_off = gate_bytes;
                sctx.down_off = gate_bytes + up_bytes;
                sctx.gu_scales_off = gm::imma_u4_scales_off(n_embd, n_ff);
                sctx.gu_wsums_off = gm::imma_u4_wsums_off(n_embd, n_ff);
                sctx.d_scales_off = gm::imma_u4_scales_off(n_ff, n_embd);
                sctx.d_wsums_off = gm::imma_u4_wsums_off(n_ff, n_embd);
                sctx.slot_bytes = u4_slot_bytes;
                sctx.layer_mask = pair_state.mask0 | layer_mask;
                if (!gm::sym_ep2_register(sctx, pair_state.h_slots0.data(), pair_state.h_slots0.size(),
                                          h_slots1.data(), h_slots1.size())) {
                    throw std::runtime_error("musa_fill_expert_cache(sym-ep2): sym_ep2_register failed");
                }
                size_t free0_real = 0, tot0_real = 0, free1_real = 0, tot1_real = 0;
                cudaSetDevice(0);
                (void)cudaMemGetInfo(&free0_real, &tot0_real);
                cudaSetDevice(1);
                (void)cudaMemGetInfo(&free1_real, &tot1_real);
                std::fprintf(stderr,
                             "[herd-sym-ep2] READY 1:1 SYMMETRIC: 20/20 PP-Dense + %d/40 ALL-U4 layers x "
                             "(%d GPU0 + %d GPU1) experts (%zu MiB/card, zero duplicate; "
                             "real free GPU0=%zu MiB, GPU1=%zu MiB)\n",
                             __builtin_popcountll(sctx.layer_mask), n_half, n_half, total_per_card >> 20,
                             free0_real >> 20, free1_real >> 20);
                pair_state = {};
                return;
            }
        } else {
            std::fprintf(stderr, "[herd-sym-ep2] VRAM check failed on dev=%d (free=%zu MiB, need=%zu MiB); falling back to PP U4\n",
                         e->device_, free_cur >> 20, (total_per_card + min_sym_margin) >> 20);
        }
    }

    // Wave E (TP=2 + EP=2): VRAM-balanced expert storage (n_exp0 + n_exp1 = n_exp) across 2x MTT S80
    // with 100% EXACT 50/50 compute balance (Top-4 on GPU0 + Top-4 on GPU1, globally normalized, zero duplicate!).
    if (gm::tp2_enabled_by_env() && !e->split_ && e->device_ == 0 && (n_exp % 2 == 0) &&
        gm::tp2_init_runtime()) {
        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        cudaSetDevice(0);
        const bool ok0 = (cudaMemGetInfo(&free0, &tot0) == cudaSuccess);
        cudaSetDevice(1);
        const bool ok1 = (cudaMemGetInfo(&free1, &tot1) == cudaSuccess);
        cudaSetDevice(0);
        // GPU0 hosts all-40-layer KV(4096) + prompt scratch (~3.5 GiB) + multiple whole-pass MUSA Graphs
        // (~250 MiB each in MUSA 4.3) + B2_1280 -> keep 6.6 GiB headroom on GPU0; GPU1 holds the larger
        // expert partition with >= 1.4 GiB headroom for Shadow MUSA Graphs (still exact Top-4+4 50/50 compute!).
        const size_t min_margin0 = size_t(6600) << 20;
        const size_t min_margin1 = size_t(1400) << 20;
        const size_t per_exp_all_layers = size_t(moe_layers) * u4_slot_bytes;
        const int max_e0 = (ok0 && free0 > min_margin0 + own_scratch_bytes + 256u)
            ? int((free0 - min_margin0 - own_scratch_bytes - 256u) / per_exp_all_layers)
            : 0;
        const int max_e1 = (ok1 && free1 > min_margin1 + 256u)
            ? int((free1 - min_margin1 - 256u) / per_exp_all_layers)
            : 0;
        // Maximize GPU0 share up to n_exp/2 (rounded down to multiple of 4) while GPU1 holds the remainder.
        int n_exp0 = std::min(n_exp / 2, (max_e0 / 4) * 4);
        if (const char* ov = std::getenv("HERD_MUSA_TP2_NEXP0"); ov && std::atoi(ov) >= 16) {
            n_exp0 = std::min(n_exp - 16, std::atoi(ov));
        }
        const int n_exp1 = n_exp - n_exp0;
        if (ok0 && ok1 && n_exp0 >= 16 && n_exp1 >= 16 && n_exp1 <= max_e1) {
            const size_t total0 = size_t(moe_layers) * size_t(n_exp0) * u4_slot_bytes;
            const size_t total1 = size_t(moe_layers) * size_t(n_exp1) * u4_slot_bytes;
            uint8_t* peer_exp = nullptr;
            if (gm::tp2_alloc_peer_experts(
                    e, e->n_layer_, n_exp, n_exp0, n_exp1, n_embd, n_ff,
                    0, gate_bytes, gate_bytes + up_bytes,
                    gm::imma_u4_scales_off(n_embd, n_ff), gm::imma_u4_wsums_off(n_embd, n_ff),
                    gm::imma_u4_scales_off(n_ff, n_embd), gm::imma_u4_wsums_off(n_ff, n_embd),
                    u4_slot_bytes, layer_mask, total1, &peer_exp)) {
                e->reserve_mib_ = 6600;
                e->exp_ = static_cast<uint8_t*>(e->dmalloc(total0 + own_scratch_bytes + 256u, "the TP2 expert cache"));
                if (cudaMemset(e->exp_, 0, total0 + own_scratch_bytes + 256u) != cudaSuccess) {
                    throw std::runtime_error("musa_fill_expert_cache(tp2): cudaMemset failed");
                }
                if (need_own_scratch) {
                    gm::imma_register_decode_scratch(e, e->exp_ + total0, own_scratch_bytes);
                }
                e->exp_at_ = 0;
                e->cached_ = 0;
                e->slot_max_ = u4_slot_bytes;
                e->n_trade_ = 1;

                const unsigned hw_threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
                constexpr int kBatch = 32;
                std::vector<uint8_t> host_batch(size_t(kBatch) * u4_slot_bytes);
                std::vector<void*> h_slots0(size_t(e->n_layer_) * size_t(n_exp0), nullptr);
                std::vector<void*> h_slots1(size_t(e->n_layer_) * size_t(n_exp1), nullptr);
                size_t peer_at = 0;
                const size_t max_mat_floats = size_t(n_embd) * size_t(n_ff);

                auto dequant_mat = [](uint32_t tp, const uint8_t* src, size_t row_bytes, float* dst, int ni, int no) {
                    for (int r = 0; r < no; ++r) {
                        const uint8_t* rs = src + size_t(r) * row_bytes;
                        float* rd = dst + size_t(r) * size_t(ni);
                        if (tp == ggml_f32) {
                            std::memcpy(rd, rs, size_t(ni) * sizeof(float));
                        } else if (tp == ggml_bf16) {
                            const auto* h = reinterpret_cast<const uint16_t*>(rs);
                            for (int j = 0; j < ni; ++j) {
                                uint32_t bits = uint32_t(h[j]) << 16;
                                float v = 0.0f;
                                std::memcpy(&v, &bits, sizeof(float));
                                rd[j] = v;
                            }
                        } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(tp), rs, rd, ni)) {
                            std::memset(rd, 0, size_t(ni) * sizeof(float));
                        }
                    }
                };

                auto pack_and_copy_range = [&](Layer& L, int il, int global_start, int count_total,
                                               int target_dev, uint8_t* dev_base, size_t& dev_at,
                                               std::vector<void*>& slot_table, int local_stride) {
                    const size_t g_row_b = L.gu_bytes / size_t(n_ff);
                    const size_t u_row_b = L.u_bytes / size_t(n_ff);
                    const size_t d_row_b = L.d_bytes / size_t(n_embd);
                    for (int off = 0; off < count_total; off += kBatch) {
                        const int cnt = std::min(kBatch, count_total - off);
                        const unsigned n_thr = std::min(hw_threads, unsigned(cnt));
                        auto worker = [&](unsigned tid) {
                            std::vector<float> tmp(max_mat_floats);
                            for (int j = int(tid); j < cnt; j += int(n_thr)) {
                                const size_t ei = size_t(global_start + off + j);
                                uint8_t* dst = host_batch.data() + size_t(j) * u4_slot_bytes;
                                dequant_mat(L.gu_type, L.exp_gate + ei * L.gu_stride, g_row_b, tmp.data(), n_embd, n_ff);
                                gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                                dequant_mat(L.u_type, L.exp_up + ei * L.u_stride, u_row_b, tmp.data(), n_embd, n_ff);
                                gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes, n_embd, n_ff, 0, n_ff);
                                dequant_mat(L.d_type, L.exp_down + ei * L.d_bytes, d_row_b, tmp.data(), n_ff, n_embd);
                                gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes + up_bytes, n_ff, n_embd, 0, n_embd);
                            }
                        };
                        if (n_thr <= 1) {
                            worker(0);
                        } else {
                            std::vector<std::thread> pool;
                            pool.reserve(n_thr);
                            for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                            for (auto& th : pool) th.join();
                        }

                        const size_t copy_bytes = size_t(cnt) * u4_slot_bytes;
                        uint8_t* dev_dst = dev_base + dev_at;
                        cudaSetDevice(target_dev);
                        if (const auto err = cudaMemcpy(dev_dst, host_batch.data(), copy_bytes, cudaMemcpyHostToDevice);
                            err != cudaSuccess) {
                            cudaSetDevice(0);
                            throw std::runtime_error(std::string("tp2_fill_experts cudaMemcpy failed: ") +
                                                     cudaGetErrorString(err));
                        }
                        cudaSetDevice(0);
                        for (int j = 0; j < cnt; ++j) {
                            const int local_idx = off + j;
                            const int global_idx = global_start + local_idx;
                            uint8_t* p = dev_dst + size_t(j) * u4_slot_bytes;
                            slot_table[size_t(il) * size_t(local_stride) + size_t(local_idx)] = p;
                            L.slot[size_t(global_idx)] = p;
                            ++e->cached_;
                        }
                        dev_at += copy_bytes;
                    }
                };

                for (int il = 0; il < int(e->layers_.size()); ++il) {
                    Layer& L = e->layers_[size_t(il)];
                    if (!L.moe) continue;
                    L.slot_bytes = u4_slot_bytes;
                    L.trade = 0;
                    pack_and_copy_range(L, il, 0, n_exp0, 0, e->exp_, e->exp_at_, h_slots0, n_exp0);
                    pack_and_copy_range(L, il, n_exp0, n_exp1, 1, peer_exp, peer_at, h_slots1, n_exp1);
                    // Pre-mark resident EP=2 layer as on-card so the very first token records whole-pass MUSA Graph!
                    L.card = 1;
                }

                if (!gm::tp2_upload_slot_tables(e, h_slots0.data(), h_slots0.size(),
                                                h_slots1.data(), h_slots1.size())) {
                    throw std::runtime_error("musa_fill_expert_cache(tp2): tp2_upload_slot_tables failed");
                }
                e->full_bytes_ = total0;
                e->full_cached_ = e->cached_;
                e->freeze_experts_asked_ = true;
                e->freeze_experts_ = true;
                e->stage_trims_ = false;
                e->stage_wide_ = 0;
                e->stage_narrow_ = 0;
                e->stage_bytes_ = 0;

                std::fprintf(stderr,
                             "[herd-tp2-ep2] packed %d/%d ALL-U4 layers x (%d GPU0 + %d GPU1) experts "
                             "(Top-%d+%d exact 50/50 compute; %zu/%zu MiB exp_, zero duplicate; "
                             "GPU0 %zu MiB left, GPU1 %zu MiB left)\n",
                             moe_layers, moe_layers, n_exp0, n_exp1, e->n_used_ / 2, e->n_used_ / 2,
                             total0 >> 20, total1 >> 20,
                             (free0 > total0 ? (free0 - total0) : size_t(0)) >> 20,
                             (free1 > total1 ? (free1 - total1) : size_t(0)) >> 20);
                return;
            }
        } else {
            std::fprintf(stderr,
                         "[herd-tp2-ep2] VRAM check failed (free0=%zu MiB max_e0=%d, free1=%zu MiB max_e1=%d)\n",
                         free0 >> 20, max_e0, free1 >> 20, max_e1);
        }
    }

    // Wave K (Black Magic 4): Default to full in-place zero-unpack Contig64 U4 routed experts
    // (1-cycle unsigned __dp4a with zero 3-bit shift unpack). Opt into U3_g256 via HERD_MUSA_U3_EXPERTS=1
    // (all layers) or Wave M10-B1 HERD_MUSA_U3_EXPERTS=main (main blk.0..n_layer-1 U3, draft blk.40 locked U4).
    static const bool u3_experts_on = [] {
        const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
        return v && v[0] == '1';
    }();
    static const bool u3_experts_main_only = [] {
        const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
        return v && (std::strcmp(v, "main") == 0 || std::strcmp(v, "MAIN") == 0);
    }();
    const bool u3_experts_auto = musa_u3_experts_auto_enabled();
    // Wave K (Black Magic 4): Deterministic Fisher-Yates physical slot permutation per layer to break
    // GDDR6 channel/bank hot-spots across co-activated experts while keeping 100% bit-exact routing.
    // Disable via HERD_MUSA_PERMUTE_EXPERTS=0 for A/B benchmarking.
    static const bool permute_experts = [] {
        const char* v = std::getenv("HERD_MUSA_PERMUTE_EXPERTS");
        return !(v && v[0] == '0');
    }();
    auto build_expert_perm = [](int n_e, int layer_idx, std::vector<int>& perm, std::vector<int>& inv_perm) {
        perm.resize(size_t(n_e));
        inv_perm.resize(size_t(n_e));
        for (int i = 0; i < n_e; ++i) perm[size_t(i)] = i;
        if (n_e > 1) {
            uint64_t state = 0x9E3779B97F4A7C15ULL ^ (uint64_t(layer_idx + 1) * 0xBF58476D1CE4E5B9ULL);
            auto next_u64 = [&state]() noexcept -> uint64_t {
                uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                return z ^ (z >> 31);
            };
            for (int i = n_e - 1; i > 0; --i) {
                const int j = int(next_u64() % uint64_t(i + 1));
                std::swap(perm[size_t(i)], perm[size_t(j)]);
            }
            bool is_identity = true;
            for (int i = 0; i < n_e; ++i) {
                if (perm[size_t(i)] != i) {
                    is_identity = false;
                    break;
                }
            }
            if (is_identity) std::swap(perm[0], perm[1]);
        }
        for (int ei = 0; ei < n_e; ++ei) inv_perm[size_t(perm[size_t(ei)])] = ei;
    };
    const bool u3_eligible = (n_embd == 2048) && (n_ff == 512) &&
                             gm::imma_u3_eligible_shape(n_embd, n_ff) &&
                             gm::imma_u3_eligible_shape(n_ff, n_embd);
    const size_t u3_gate_bytes = u3_eligible ? gm::imma_u4_align256(gm::imma_u3_bytes(n_embd, n_ff)) : 0u;
    const size_t u3_up_bytes = u3_gate_bytes;
    const size_t u3_down_bytes = u3_eligible ? gm::imma_u4_align256(gm::imma_u3_bytes(n_ff, n_embd)) : 0u;
    const size_t u3_slot_bytes = u3_eligible
        ? (gm::imma_u4_align256(u3_gate_bytes + u3_up_bytes + u3_down_bytes) + 256u)
        : 0u;

    constexpr uint8_t kFmtNative = 0;
    constexpr uint8_t kFmtU4 = 1;
    constexpr uint8_t kFmtU3 = 2;
    struct LayerPlan {
        int il;
        uint8_t fmt; // 0=native, 1=U4, 2=U3
        bool raw_ok;
        size_t raw_slot_bytes;
        size_t slot_bytes;
    };
    std::vector<LayerPlan> plans;
    plans.reserve(size_t(moe_layers));
    size_t need_total = 0;
    int u3_layers = 0;
    int u4_layers = 0;
    for (int il = 0; il < int(e->layers_.size()); ++il) {
        const Layer& L = e->layers_[size_t(il)];
        if (!L.moe) continue;
        const bool raw_ok = strata::kernels::native_mmvq_supported(int(L.gu_type)) &&
                            strata::kernels::native_mmvq_supported(int(L.u_type)) &&
                            strata::kernels::native_mmvq_supported(int(L.d_type));
        const size_t raw_unit = raw_ok
            ? std::lcm(std::lcm(std::lcm(type_block_bytes(L.gu_type), type_block_bytes(L.u_type)),
                                type_block_bytes(L.d_type)),
                       size_t(8))
            : size_t(256);
        const size_t raw_slot = (L.gu2() + L.d_bytes + kTail + raw_unit - 1) / raw_unit * raw_unit;
        const bool layer_low_bpw = musa_gguf_type_bpw_le_3p5(L.gu_type) &&
                                   musa_gguf_type_bpw_le_3p5(L.u_type) &&
                                   musa_gguf_type_bpw_le_3p5(L.d_type);
        const bool want_u3 = u3_eligible &&
            (u3_experts_on || ((u3_experts_main_only || (u3_experts_auto && layer_low_bpw)) && il < e->n_layer_));
        const uint8_t fmt = want_u3 ? kFmtU3 : kFmtU4;
        const size_t sb = want_u3 ? u3_slot_bytes : u4_slot_bytes;
        plans.push_back({il, fmt, raw_ok, raw_slot, sb});
        need_total += size_t(n_exp) * sb;
        if (want_u3) ++u3_layers;
        else ++u4_layers;
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        original_fill_expert_cache(e);
        return;
    }
    // Keep ample VRAM headroom for cover(4096), full-prompt ensure_prompt() scratch (~2.2 GiB),
    // GDN prefill workspace, and 0-LMEM MUSA Graphs on both GPUs without unnecessarily evicting
    // trailing U4 expert layers to slow 6-kernel tiled_experts under --batch 2/4!
    // Wave X4-C: Align minimum VRAM reserve with upstream --vram-reserve-mib floor (256 MiB).
    // Strictly parse HERD_MUSA_U4_RESERVE_MIB (non-empty, no leading/trailing whitespace or suffix,
    // [0, INT_MAX], no overflow) so malformed/negative/overflow env never clobbers default 2400 MiB
    // or valid explicit CLI --vram-reserve-mib; no static cache so multi-Engine re-entry is exact.
    constexpr int kMinReserveMib = 256;
    int default_res = 2400;
    bool has_env = false;
    int env_mib = 0;
    if (const char* rv = std::getenv("HERD_MUSA_U4_RESERVE_MIB")) {
        if (rv[0] != '\0' && !std::isspace(static_cast<unsigned char>(rv[0])) && rv[0] != '-') {
            errno = 0;
            char* end = nullptr;
            const long long parsed = std::strtoll(rv, &end, 10);
            if (errno == 0 && end != rv && *end == '\0' && parsed >= 0 && parsed <= INT_MAX) {
                has_env = true;
                env_mib = static_cast<int>(parsed);
            }
        }
    }
    const bool has_cli = (e->opt_.vram_reserve_mib >= 0);
    int res_mib = default_res;
    if (has_env && has_cli) {
        res_mib = std::max(std::max(env_mib, e->opt_.vram_reserve_mib), kMinReserveMib);
    } else if (has_env) {
        res_mib = std::max(env_mib, kMinReserveMib);
    } else if (has_cli) {
        res_mib = std::max(e->opt_.vram_reserve_mib, kMinReserveMib);
    }
    const size_t reserve = size_t(res_mib) << 20;
    if (free_b <= reserve + own_scratch_bytes + 256u) {
        std::fprintf(stderr, "[herd-imma-u4] VRAM headroom too tight on dev=%d (%zu MiB free, %d MiB reserve); falling back\n",
                     e->device_, free_b >> 20, res_mib);
        original_fill_expert_cache(e);
        return;
    }
    size_t budget = free_b - reserve - own_scratch_bytes - 256u;

    // Wave X42-B: Single-GPU U3_g256 adaptive reserve floor (preserves default_res = 2400 for dual-GPU
    // and strictly honors explicit HERD_MUSA_U4_RESERVE_MIB or CLI --vram-reserve-mib).
    if (!has_env && !has_cli && !e->split_ && !e->next_ && u3_layers > 0 &&
        need_total > budget && musa_single_gpu_fastpath_enabled()) {
        const int single_floor = std::max((e->opt_.batch >= 4 ? 640 : 512), 2 * kMinReserveMib);
        const size_t single_reserve = size_t(single_floor) << 20;
        if (free_b > single_reserve + own_scratch_bytes + 256u) {
            const size_t single_budget = free_b - single_reserve - own_scratch_bytes - 256u;
            if (single_budget > budget) {
                std::fprintf(stderr,
                             "[herd-imma-u4] single-GPU U3 adaptive reserve on dev=%d: "
                             "%d MiB -> %d MiB (need=%zu MiB, budget %zu -> %zu MiB)\n",
                             e->device_, res_mib, single_floor,
                             need_total >> 20, budget >> 20, single_budget >> 20);
                res_mib = single_floor;
                budget = single_budget;
            }
        }
    }

    // Adaptive per-layer U4/U3 budget: if packed experts exceed safe headroom on this GPU, downgrade
    // the minimum number of trailing layers to compact in-place native GGUF slots inside the SAME e->exp_
    // buffer (zero duplicate weights, 100% all_cached, zero OOM / zero MUSA Graph drops).
    int native_layers = 0;
    if (need_total > budget) {
        for (int idx = int(plans.size()) - 1; idx >= 0 && need_total > budget; --idx) {
            auto& p = plans[size_t(idx)];
            const size_t plan_layer_bytes = size_t(n_exp) * p.slot_bytes;
            const size_t raw_layer_bytes = size_t(n_exp) * p.raw_slot_bytes;
            if (!p.raw_ok || raw_layer_bytes >= plan_layer_bytes) continue;
            if (p.fmt == kFmtU3) --u3_layers;
            else if (p.fmt == kFmtU4) --u4_layers;
            p.fmt = kFmtNative;
            p.slot_bytes = p.raw_slot_bytes;
            need_total -= (plan_layer_bytes - raw_layer_bytes);
            ++native_layers;
        }
    }
    if ((u3_layers + u4_layers) <= 0 || need_total > budget) {
        std::fprintf(stderr, "[herd-imma-u4] VRAM headroom too tight even after adaptive trim on dev=%d "
                             "(%zu MiB need, %zu MiB budget, %d MiB reserve); falling back\n",
                     e->device_, need_total >> 20, budget >> 20, res_mib);
        original_fill_expert_cache(e);
        return;
    }

    uint64_t u3_mask = 0;
    uint64_t u4_mask = 0;
    std::vector<size_t> trade_sizes;
    size_t max_slot_bytes = 0;
    for (const auto& p : plans) {
        if (p.fmt == kFmtU3) u3_mask |= (uint64_t(1) << unsigned(p.il));
        else if (p.fmt == kFmtU4) u4_mask |= (uint64_t(1) << unsigned(p.il));
        if (std::find(trade_sizes.begin(), trade_sizes.end(), p.slot_bytes) == trade_sizes.end()) {
            trade_sizes.push_back(p.slot_bytes);
        }
        max_slot_bytes = std::max(max_slot_bytes, p.slot_bytes);
    }
    layer_mask = u3_mask | u4_mask;

    e->reserve_mib_ = res_mib;
    e->exp_ = static_cast<uint8_t*>(e->dmalloc(need_total + own_scratch_bytes + 256u, "the expert cache"));
    if (cudaMemset(e->exp_, 0, need_total + own_scratch_bytes + 256u) != cudaSuccess) {
        throw std::runtime_error("musa_fill_expert_cache: cudaMemset failed");
    }
    if (need_own_scratch) {
        gm::imma_register_decode_scratch(e, e->exp_ + need_total, own_scratch_bytes);
    }
    e->exp_at_ = 0;
    e->cached_ = 0;
    e->slot_max_ = max_slot_bytes;
    e->n_trade_ = int(trade_sizes.size());

    const unsigned hw_threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    constexpr int kBatchExperts = 32;
    std::vector<uint8_t> host_batch(size_t(kBatchExperts) * max_slot_bytes);

    auto dequant_matrix = [](uint32_t tp, const uint8_t* src, size_t row_bytes, float* dst, int n_in, int n_out) {
        for (int r = 0; r < n_out; ++r) {
            const uint8_t* rs = src + size_t(r) * row_bytes;
            float* rd = dst + size_t(r) * size_t(n_in);
            if (tp == ggml_f32) {
                std::memcpy(rd, rs, size_t(n_in) * sizeof(float));
            } else if (tp == ggml_bf16) {
                const auto* h = reinterpret_cast<const uint16_t*>(rs);
                for (int j = 0; j < n_in; ++j) {
                    uint32_t bits = uint32_t(h[j]) << 16;
                    float v = 0.0f;
                    std::memcpy(&v, &bits, sizeof(float));
                    rd[j] = v;
                }
            } else {
                if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(tp), rs, rd, n_in)) {
                    std::memset(rd, 0, size_t(n_in) * sizeof(float));
                }
            }
        }
    };

    const size_t max_mat_floats = size_t(n_embd) * size_t(n_ff);

    for (const auto& plan : plans) {
        Layer& L = e->layers_[size_t(plan.il)];
        const size_t sb = plan.slot_bytes;
        L.slot_bytes = sb;
        L.trade = int(std::find(trade_sizes.begin(), trade_sizes.end(), sb) - trade_sizes.begin());

        if (plan.fmt != kFmtNative) {
            const bool layer_is_u3 = (plan.fmt == kFmtU3);
            const size_t l_gate_bytes = layer_is_u3 ? u3_gate_bytes : gate_bytes;
            const size_t l_up_bytes = layer_is_u3 ? u3_up_bytes : up_bytes;
            const size_t g_row_b = L.gu_bytes / size_t(n_ff);
            const size_t u_row_b = L.u_bytes / size_t(n_ff);
            const size_t d_row_b = L.d_bytes / size_t(n_embd);

            std::vector<int> perm, inv_perm;
            if (permute_experts) build_expert_perm(n_exp, plan.il, perm, inv_perm);

            // Pack in contiguous physical-slot order (p = 0..n_exp-1) via inv_perm[p] so we keep
            // full kBatchExperts=32 contiguous H2D transfers while scattering logical experts physically.
            for (int p0 = 0; p0 < n_exp; p0 += kBatchExperts) {
                const int cnt = std::min(kBatchExperts, n_exp - p0);
                const unsigned n_thr = std::min(hw_threads, unsigned(cnt));
                auto worker = [&](unsigned tid) {
                    std::vector<float> tmp(max_mat_floats);
                    for (int j = int(tid); j < cnt; j += int(n_thr)) {
                        const int phys = p0 + j;
                        const size_t ei = size_t(permute_experts ? inv_perm[size_t(phys)] : phys);
                        uint8_t* dst = host_batch.data() + size_t(j) * sb;
                        // gate [n_ff x n_embd]
                        dequant_matrix(L.gu_type, L.exp_gate + ei * L.gu_stride, g_row_b, tmp.data(), n_embd, n_ff);
                        if (layer_is_u3) gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                        else gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                        // up [n_ff x n_embd]
                        dequant_matrix(L.u_type, L.exp_up + ei * L.u_stride, u_row_b, tmp.data(), n_embd, n_ff);
                        if (layer_is_u3) gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst + l_gate_bytes, n_embd, n_ff, 0, n_ff);
                        else gm::imma_pack_u4_rows(tmp.data(), dst + l_gate_bytes, n_embd, n_ff, 0, n_ff);
                        // down [n_embd x n_ff]
                        dequant_matrix(L.d_type, L.exp_down + ei * L.d_bytes, d_row_b, tmp.data(), n_ff, n_embd);
                        if (layer_is_u3) gm::imma_pack_u3_moe_down_rows(tmp.data(), dst + l_gate_bytes + l_up_bytes, n_ff, n_embd, 0, n_embd);
                        else gm::imma_pack_u4_rows(tmp.data(), dst + l_gate_bytes + l_up_bytes, n_ff, n_embd, 0, n_embd);
                    }
                };
                if (n_thr <= 1) {
                    worker(0);
                } else {
                    std::vector<std::thread> pool;
                    pool.reserve(n_thr);
                    for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                    for (auto& th : pool) th.join();
                }

                uint8_t* dev_dst = e->exp_ + e->exp_at_;
                const size_t copy_bytes = size_t(cnt) * sb;
                if (const auto err = cudaMemcpy(dev_dst, host_batch.data(), copy_bytes, cudaMemcpyHostToDevice);
                    err != cudaSuccess) {
                    throw std::runtime_error(std::string("musa_fill_expert_cache: cudaMemcpy failed: ") +
                                             cudaGetErrorString(err));
                }
                for (int j = 0; j < cnt; ++j) {
                    const int phys = p0 + j;
                    const size_t ei = size_t(permute_experts ? inv_perm[size_t(phys)] : phys);
                    L.slot[ei] = dev_dst + size_t(j) * sb;
                    ++e->cached_;
                }
                e->exp_at_ += copy_bytes;
            }
        } else {
            // Compact native GGUF layer inside the same e->exp_ buffer (bit omitted from layer_mask).
            const size_t gu2 = L.gu2();
            const size_t used = gu2 + L.d_bytes;
            for (int e0 = 0; e0 < n_exp; e0 += kBatchExperts) {
                const int cnt = std::min(kBatchExperts, n_exp - e0);
                for (int j = 0; j < cnt; ++j) {
                    const size_t ei = size_t(e0 + j);
                    uint8_t* dst = host_batch.data() + size_t(j) * sb;
                    std::memcpy(dst, L.exp_gate + ei * L.gu_stride, L.gu_bytes);
                    std::memcpy(dst + L.gu_bytes, L.exp_up + ei * L.u_stride, L.u_bytes);
                    std::memcpy(dst + gu2, L.exp_down + ei * L.d_bytes, L.d_bytes);
                    if (sb > used) std::memset(dst + used, 0, sb - used);
                }
                uint8_t* dev_dst = e->exp_ + e->exp_at_;
                const size_t copy_bytes = size_t(cnt) * sb;
                if (const auto err = cudaMemcpy(dev_dst, host_batch.data(), copy_bytes, cudaMemcpyHostToDevice);
                    err != cudaSuccess) {
                    throw std::runtime_error(std::string("musa_fill_expert_cache: native cudaMemcpy failed: ") +
                                             cudaGetErrorString(err));
                }
                for (int j = 0; j < cnt; ++j) {
                    L.slot[size_t(e0 + j)] = dev_dst + size_t(j) * sb;
                    ++e->cached_;
                }
                e->exp_at_ += copy_bytes;
            }
        }
    }

    // Pre-mark resident MoE layers as on-card (L.card = 1) so the VERY FIRST decode step
    // enters Engine::run()/step()'s whole-pass MUSA Graph directly instead of recording 120+
    // one-shot per-layer graphs (which permanently leak ~3 GiB in MUSA 4.3's graph driver pool).
    for (const auto& plan : plans) {
        Layer& L = e->layers_[size_t(plan.il)];
        if (plan.fmt != kFmtNative ||
            (strata::kernels::native_mmvq_ids_supported(int(L.gu_type)) &&
             strata::kernels::native_mmvq_ids_supported(int(L.u_type)) &&
             strata::kernels::native_mmvq_ids_supported(int(L.d_type)))) {
            L.card = 1;
        }
    }

    e->full_bytes_ = need_total;
    e->full_cached_ = e->cached_;
    // Freeze expert slots permanently so shrink_cache/grow_cache/follow never evicts or mixes raw GGUF bytes.
    e->freeze_experts_asked_ = true;
    e->freeze_experts_ = true;
    // All routed experts are permanently VRAM-resident: skip unused ~400 MiB staging allocation in ensure_stage()
    // so dev=0 keeps ample headroom for full-context KV cache and MUSA Graph instantiation.
    e->stage_trims_ = false;
    e->stage_wide_ = 0;
    e->stage_narrow_ = 0;
    e->stage_bytes_ = 0;

    // Upload d_slots_ immediately so both initial Prefill (moe_rows) and Decode (moe_card) see valid pointers.
    if (e->d_slots_) {
        e->h_slots_.assign(size_t(e->n_layer_) * size_t(n_exp), nullptr);
        const int hi = std::min(e->hi_, e->n_layer_);
        for (int il = std::max(0, e->lo_); il < hi; ++il) {
            if (!e->layers_[size_t(il)].moe) continue;
            std::copy(e->layers_[size_t(il)].slot.begin(), e->layers_[size_t(il)].slot.end(),
                      e->h_slots_.begin() + ptrdiff_t(il) * n_exp);
        }
        if (const auto err = cudaMemcpy(e->d_slots_, e->h_slots_.data(), e->h_slots_.size() * sizeof(void*),
                                        cudaMemcpyHostToDevice);
            err != cudaSuccess) {
            throw std::runtime_error(std::string("musa_fill_expert_cache: d_slots_ upload failed: ") +
                                     cudaGetErrorString(err));
        }
    }
    // Upload dedicated 2 KiB device slot table for blk.40 (il == n_layer_) without overflowing upstream e->d_slots_.
    musa_upload_draft_slots(e);

    // Wave M10-B1: Idempotent clear + disjoint per-format registration (U3_g256 main + U4 draft blk.40 coexist).
    gm::imma_clear_u4_experts(e);
    if (u3_mask != 0) {
        gm::ImmaU4ExpertLayer info_u3{};
        info_u3.engine_key = e;
        info_u3.n_embd = n_embd;
        info_u3.n_ff = n_ff;
        info_u3.n_expert = n_exp;
        info_u3.gate_off = 0;
        info_u3.up_off = u3_gate_bytes;
        info_u3.down_off = u3_gate_bytes + u3_up_bytes;
        info_u3.gu_scales_off = gm::imma_u3_meta_off(n_embd, n_ff);
        info_u3.gu_wsums_off = 0u;
        info_u3.d_scales_off = gm::imma_u3_meta_off(n_ff, n_embd);
        info_u3.d_wsums_off = 0u;
        info_u3.slot_bytes = u3_slot_bytes;
        info_u3.layer_mask = u3_mask;
        info_u3.is_u3 = true;
        gm::imma_register_u4_experts(info_u3);
    }
    if (u4_mask != 0) {
        gm::ImmaU4ExpertLayer info_u4{};
        info_u4.engine_key = e;
        info_u4.n_embd = n_embd;
        info_u4.n_ff = n_ff;
        info_u4.n_expert = n_exp;
        info_u4.gate_off = 0;
        info_u4.up_off = gate_bytes;
        info_u4.down_off = gate_bytes + up_bytes;
        info_u4.gu_scales_off = gm::imma_u4_scales_off(n_embd, n_ff);
        info_u4.gu_wsums_off = gm::imma_u4_wsums_off(n_embd, n_ff);
        info_u4.d_scales_off = gm::imma_u4_scales_off(n_ff, n_embd);
        info_u4.d_wsums_off = gm::imma_u4_wsums_off(n_ff, n_embd);
        info_u4.slot_bytes = u4_slot_bytes;
        info_u4.layer_mask = u4_mask;
        info_u4.is_u3 = false;
        gm::imma_register_u4_experts(info_u4);
    }

    if (e->split_ && e->device_ == 1 && gm::sym_pp_enabled_by_env()) {
        (void)gm::sym_pp_init_runtime(/*with_ep2=*/false);
    }
    size_t free_after = 0, tot_after = 0;
    const bool ok_after = (cudaMemGetInfo(&free_after, &tot_after) == cudaSuccess);
    const char* mode_tag = (u3_layers > 0 && u4_layers > 0) ? "u3+u4" : (u3_layers > 0 ? "u3" : "u4");
    std::fprintf(stderr,
                 "[herd-imma-%s] packed %d U3_g256 + %d U4 + %d native/%d layers x %d experts "
                 "(%zu MiB exp_, zero duplicate; dev=%d, real free=%zu MiB)\n",
                 mode_tag, u3_layers, u4_layers, native_layers, moe_layers, n_exp, need_total >> 20, e->device_,
                 ok_after ? (free_after >> 20)
                          : ((free_b > need_total ? (free_b - need_total) : size_t(0)) >> 20));
}
#endif

bool slots(int type, const MmvqSlots& a, int count, int k, int n, void* stream) {
    if (count < 2 || !gm::cuda_direct(type, a, count, k, n, stream)) return original_slots(type, a, count, k, n, stream);
    const Family owner = n == 2304 ? Family::inkling : (a.lanes ? Family::qwen4 : Family::sage);
    trace_launch(owner, 1, type, count);
    return true;
}

bool i8_prefill(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                const int32_t* bounds, int experts, int max_rows, const int32_t* ids, float* y, int64_t ld,
                void* stream, const int32_t* from, const int64_t* offsets) {
    const auto model = prompt_family(stream);
#if defined(__MUSA_BUILD__)
    // MUSA mp_21 routes supported INT8 prefill types directly to our hardware __dp4a kernel
    // and fails closed instead of falling back to upstream Ampere mma.sync kernels.
    if (gm::cuda_prefill_i8(type, w, stride, n, k, x, rows, bounds, experts, max_rows, ids, y, ld,
                            stream, from, offsets)) {
        if (model != Family::none) trace_launch(model, 2, type, 0);
        return true;
    }
    return false;
#else
    if (model != Family::none && gm::cuda_prefill_i8(type, w, stride, n, k, x, rows, bounds, experts, max_rows, ids, y, ld,
                                                     stream, from, offsets)) {
        trace_launch(model, 2, type, 0);
        return true;
    }
    return original_i8_prefill(type, w, stride, n, k, x, rows, bounds, experts, max_rows, ids, y, ld, stream, from, offsets);
#endif
}

bool f16_prefill(int type, const void* w, size_t stride, int n, int k, const void* x, int ldx,
                 const int32_t* bounds, int experts, int max_rows, float* y, int ldy, void* stream) {
    const auto model = prompt_family(stream);
    if (model != Family::none && gm::cuda_prefill(type, w, stride, n, k, x, ldx, bounds, experts, max_rows, y, ldy, stream)) {
        trace_launch(model, 2, type, 0);
        return true;
    }
    return original_f16_prefill(type, w, stride, n, k, x, ldx, bounds, experts, max_rows, y, ldy, stream);
}
#endif
void (*original_lin)(Engine*, const Dev&, const float*, float*, int, const void*, int, bool);
void (*original_lin_pair)(Engine*, const Dev&, const Dev&, const float*, float*, float*, int, const void*);

// Reuse the engine scratch for both cohort widths. Defer grouping until a
// product actually needs it, since some formats bypass the grouped kernels.
struct RouteCohort {
    Engine* engine;
    void* buffer;
    const int32_t* ids;
    bool group_consumer;
    bool ready = false;
    int quantized_width = 0;
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const Layer* fused_layer = nullptr;
    int layer_index = 0;
    int assignments = 0;
    bool gate_up_fused = false;
#endif
#if !defined(STRATA_USE_HIP)
    Family model = Family::none;
#endif
};
thread_local RouteCohort* current_route;

#if defined(__MUSA_BUILD__)
// Wave F2: Per-layer pre-quantized CompactX(e->xn_) cache shared across
//   router_scores (lin_pair) -> moe_shared (shared_impl) -> moe_card (imma_u4_moe_decode).
// Poka-Yoke buffer isolation: lives exclusively in the top 128 KiB [ds_bytes - 128 KiB, ds_bytes)
// of Engine's 1 MiB resident decode_scratch, so sh_down / gr_finish / lin_raw running in
// [0, ds_bytes - 128 KiB) can NEVER overwrite it even for multi-row B=2/4/8 decode.
constexpr size_t kMoeXnCacheBytes = size_t(128) << 10;
constexpr size_t kMoeSlotBarBytes = 1024u; // 16 x 16 uint32 cache-line-aligned slots (O-05 16-bx Last-Arriver barrier)

inline size_t imma_work_scratch_bytes(size_t ds_bytes) noexcept {
    return (ds_bytes > kMoeXnCacheBytes) ? (ds_bytes - kMoeXnCacheBytes) : ds_bytes;
}

inline uint32_t* imma_moe_slot_bar_in_scratch(void* ds, size_t ds_bytes) noexcept {
    if (!ds || ds_bytes < kMoeXnCacheBytes) return nullptr;
    return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ds) + (ds_bytes - kMoeSlotBarBytes));
}

struct MoePreQuantXn {
    const Engine* eng = nullptr;
    const float* xn = nullptr;
    int rows = 0;
    gm::ImmaCompactX cx{};
    bool valid = false;
    int sh_gate_done_layer = -1;
    int sh_gu_done_layer = -1;
    const float* sh_h_buf = nullptr;
};

thread_local MoePreQuantXn g_moe_xn_cache{};

// Wave L5: Per-layer pre-quantized CompactX(e->xn_) cache shared across consecutive attention/GDN
// projections (e.g., idx_k_proj + wk/wv or multi-projection BGEN/window decode).
// Poka-Yoke anti-stale invariant: e->xn_ reuses the exact same device pointer across all 40 layers,
// so this cache is armed ONLY immediately after q4_gr_read_musa / q4_gr_read_after_write_musa writes
// e->xn_, lives in the isolated top-128 KiB xn_slot of decode_scratch, and is UNCONDITIONALLY
// invalidated on every q4_gr_read*, q4_gr_finish, moe_card, router xn_slot write, lin_raw writing xn_,
// and graph-capture boundary!
// Wave L5 S80 hardware A/B: BGEN B=2 --batch-mtp ran faster with =0 (54.08 vs 53.52 tok/s)
// because inline-FP32 1-launch single projections beat split quant+prequant at n=2.
// Keep opt-in (=1) for A/B reproduction while defaulting OFF for peak S80 throughput.
bool musa_attn_xn_cache_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_ATTN_XN_CACHE");
        return v && v[0] == '1';
    }();
    return on;
}

struct AttnPreQuantXn {
    const Engine* eng = nullptr;
    const float* xn = nullptr;
    void* stream = nullptr;
    void* ds = nullptr;
    int n_in = 0;
    int rows = 0;
    gm::ImmaCompactX cx{};
    bool armed = false;
    bool valid = false;
};

thread_local AttnPreQuantXn g_attn_xn_cache{};

inline void invalidate_attn_xn_cache() noexcept {
    g_attn_xn_cache = {};
}

inline void arm_attn_xn_cache(const Engine* e, const float* out_mixed, int n) noexcept {
    if (musa_attn_xn_cache_enabled() && e && out_mixed && out_mixed == e->xn_ &&
        n >= 1 && n < 32 && e->n_embd_ > 0 && e->st_) {
        g_attn_xn_cache = {e, e->xn_, e->st_, nullptr, e->n_embd_, n, {}, true, false};
    } else {
        g_attn_xn_cache = {};
    }
}

inline bool lookup_or_populate_attn_xn_cache(const Engine* e, const float* x, const void* imma_xq,
                                             int n_in, int rows, void* ds, size_t ds_bytes,
                                             bool allow_populate, gm::ImmaCompactX* out_cx) {
    // Reject external pre-quantized Q8_1 inputs so FP32 e->xn_ cache entries can never alias or poison them.
    if (imma_xq != nullptr || !musa_attn_xn_cache_enabled() || !g_attn_xn_cache.armed || !e || !x || !ds || !out_cx ||
        g_attn_xn_cache.eng != e || g_attn_xn_cache.xn != x || g_attn_xn_cache.stream != e->st_ ||
        g_attn_xn_cache.n_in != n_in || g_attn_xn_cache.rows != rows ||
        ds_bytes < kMoeXnCacheBytes + (size_t(128) << 10)) {
        return false;
    }
    if (g_attn_xn_cache.valid && g_attn_xn_cache.ds == ds) {
        *out_cx = g_attn_xn_cache.cx;
        return true;
    }
    if (!allow_populate) return false;
    void* xn_slot = static_cast<uint8_t*>(ds) + (ds_bytes - kMoeXnCacheBytes);
    gm::ImmaCompactX cx{};
    if (!gm::imma_quant_compact_u8(x, nullptr, n_in, rows, xn_slot, kMoeXnCacheBytes - kMoeSlotBarBytes, e->st_, &cx)) {
        return false;
    }
    g_attn_xn_cache.ds = ds;
    g_attn_xn_cache.cx = cx;
    g_attn_xn_cache.valid = true;
    *out_cx = cx;
    return true;
}

// Wave F4: Defer U4 Shared Expert (gate+up+swiglu + down) from shared_impl into the immediately
// following moe_card so it executes as extra assignment(s) [rr .. rr + n - 1] inside the SAME
// 2 MoE launches (eliminates 80 Graph nodes for B=1..8 with zero extra VRAM via idle e->g_!).
struct DeferredSharedExpert {
    const Engine* eng = nullptr;
    int layer = -1;
    int rows = 0;
    gm::ImmaU4SharedAppend app{};
    bool valid = false;
};

thread_local DeferredSharedExpert g_deferred_shared{};

// Wave F4: Defer previous-layer q4_moe_combine_gr_write into next-layer q4_gr_read_musa
// (fusing MoE combine + residual write + next-layer GR RMSNorm + 4-stream CompactX quant into 1 launch!).
struct PendingMoeCombine {
    float* r = nullptr;
    const float* fo = nullptr;
    const float* sg = nullptr;
    const float* d = nullptr;
    const float* w = nullptr;
    const float* inject = nullptr;
    int n_embd = 0;
    int n_used = 0;
    int hc = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};

struct MoeCombineAlreadyDone {
    const Engine* eng = nullptr;
    const float* r = nullptr;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};

thread_local PendingMoeCombine g_pending_moe_combine{};
thread_local MoeCombineAlreadyDone g_moe_combine_already_done{};
thread_local bool g_allow_defer_moe_combine = false;

// If the next GR can consume the expert outputs, it already owns combine.
// Otherwise commit the residual in DOWN before it leaves this stage.
// The zerosync combine kernel hard-asserts Rows==1||2; never widen the moe_card
// gate past rows==2 (seams.cpp can_down_combine).
static bool musa_down_combine_enabled(bool allow_defer) noexcept {
    static const int mode = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_COMBINE");
        if (!v || !*v || std::strcmp(v, "auto") == 0) return -1;
        if (std::strcmp(v, "1") == 0) return 1;
        if (std::strcmp(v, "0") == 0) return 0;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_MOE_DOWN_COMBINE='%s' "
                     "(expected auto|1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return mode < 0 ? !allow_defer : mode != 0;
}


// Wave G3: Defer QSA q4_mul_sigmoid_q8_1 into the immediately following U4 attn_output lin_raw
// (fuses 16x256 mul_sigmoid + 32x256 attn_output into ONE 32x512T Split-K=2 launch, zero q8_ traffic!).
struct PendingMulSigmoid {
    const float* att = nullptr;
    const float* qg = nullptr;
    void* q8 = nullptr;
    int head_dim = 0;
    int n_head = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};

thread_local PendingMulSigmoid g_pending_mulsig{};
thread_local bool g_allow_defer_mulsig = false;

// Wave X4-A: Zero-alloc Per-Head 128-element compact U8 handoff from GDN/QSA to immediately
// following U4 `wo` lin_raw (reuses e->q8_, skips fast_quant(4096) & FP32 att_/gated_ write).
struct PendingPerHead128 {
    const void* expected_x = nullptr;
    void* q8 = nullptr;
    int n_in = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};

thread_local PendingPerHead128 g_pending_ph128{};

inline void clear_pending_ph128() noexcept {
    g_pending_ph128 = {};
}

// Wave X5-P1: Zero-copy 2-bank GDN/PLE recurrent state ping-pong (HERD_MUSA_GDN_PINGPONG=0|1).
struct RecStateBanks {
    const void* engine = nullptr;
    float* cur = nullptr;
    float* alt = nullptr;
    bool active = false;
};

thread_local RecStateBanks g_rec_state_banks{};

struct RecStateBanksGuard {
    RecStateBanks prev{};
    bool armed = false;
    RecStateBanksGuard() noexcept = default;
    RecStateBanksGuard(const void* engine, float* cur, float* alt, bool enable) noexcept {
        if (enable && engine != nullptr && cur != nullptr && alt != nullptr) {
            prev = g_rec_state_banks;
            g_rec_state_banks = RecStateBanks{engine, cur, alt, true};
            armed = true;
        }
    }
    RecStateBanksGuard(const RecStateBanksGuard&) = delete;
    RecStateBanksGuard& operator=(const RecStateBanksGuard&) = delete;
    RecStateBanksGuard(RecStateBanksGuard&& o) noexcept : prev(o.prev), armed(o.armed) {
        o.armed = false;
    }
    void disarm() noexcept {
        if (armed) {
            g_rec_state_banks = prev;
            armed = false;
        }
    }
    ~RecStateBanksGuard() { disarm(); }
};

extern "C" __attribute__((weak)) bool herd_leapquant_qwen4_rec_pingpong_ready() noexcept;

inline bool musa_leapquant_rec_pingpong_ready() noexcept {
    using ReadyFn = bool (*)() noexcept;
    static const ReadyFn cached_fn = []() noexcept -> ReadyFn {
        if (herd_leapquant_qwen4_rec_pingpong_ready != nullptr) return &herd_leapquant_qwen4_rec_pingpong_ready;
        return reinterpret_cast<ReadyFn>(dlsym(RTLD_DEFAULT, "herd_leapquant_qwen4_rec_pingpong_ready"));
    }();
    const ReadyFn fn =
        (herd_leapquant_qwen4_rec_pingpong_ready != nullptr) ? &herd_leapquant_qwen4_rec_pingpong_ready : cached_fn;
    return (fn != nullptr) && fn();
}

inline bool musa_gdn_pingpong_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_PINGPONG");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_PINGPONG='%s' "
                     "(expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// Wave X11-A: Zero-cold-record 4-Byte d_parity 2-bank state ping-pong for packed_tiktok (B=4/8).
// Completely orthogonal to legacy HERD_MUSA_GDN_PINGPONG / g_rec_state_banks.
extern "C" __attribute__((weak)) bool herd_leapquant_qwen4_dparity_ready() noexcept;

inline bool musa_leapquant_dparity_ready() noexcept {
    using ReadyFn = bool (*)() noexcept;
    static const ReadyFn cached_fn = []() noexcept -> ReadyFn {
        if (herd_leapquant_qwen4_dparity_ready != nullptr) return &herd_leapquant_qwen4_dparity_ready;
        return reinterpret_cast<ReadyFn>(dlsym(RTLD_DEFAULT, "herd_leapquant_qwen4_dparity_ready"));
    }();
    const ReadyFn fn =
        (herd_leapquant_qwen4_dparity_ready != nullptr) ? &herd_leapquant_qwen4_dparity_ready : cached_fn;
    return (fn != nullptr) && fn();
}

inline bool musa_gdn_dparity_pp_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_DPARITY_PP");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_DPARITY_PP='%s' "
                     "(expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

struct PackedDParityState {
    const void* engine = nullptr;
    const uint8_t* d_parity = nullptr;
    bool active = false;
};

thread_local PackedDParityState g_packed_dparity{};

struct PackedDParityGuard {
    PackedDParityState prev{};
    bool armed = false;
    PackedDParityGuard(const void* engine, const uint8_t* d_parity) noexcept {
        if (engine != nullptr && d_parity != nullptr) {
            prev = g_packed_dparity;
            g_packed_dparity = PackedDParityState{engine, d_parity, true};
            armed = true;
        }
    }
    ~PackedDParityGuard() {
        if (armed) {
            g_packed_dparity = prev;
        }
    }
    PackedDParityGuard(const PackedDParityGuard&) = delete;
    PackedDParityGuard& operator=(const PackedDParityGuard&) = delete;
};

// Wave M10-S2C: Defer MTP q4_mtp_eh_concat into the immediately following U8 d_proj lin_raw
// (fuses eh_concat + fast_quant(4096) into ONE 64 B-SMEM launch, eliminating 128 KiB gr_xn_ traffic!).
struct PendingEhConcat {
    const float* e = nullptr;
    const float* h = nullptr;
    const float* w_enorm = nullptr;
    const float* w_hnorm = nullptr;
    float* eh_in = nullptr;
    int n_embd = 0;
    int hc = 0;
    int rows = 0;
    float eps = 0.0f;
    void* stream = nullptr;
    bool valid = false;
};

thread_local PendingEhConcat g_pending_eh_concat{};

inline void flush_pending_eh_concat() {
    if (!g_pending_eh_concat.valid) return;
    const auto p = g_pending_eh_concat;
    g_pending_eh_concat = {};
    original_q4_mtp_eh_concat(p.e, p.h, p.w_enorm, p.w_hnorm, p.eh_in, p.n_embd, p.hc, p.rows, p.eps, p.stream);
}

inline void flush_pending_mulsig() {
    if (!g_pending_mulsig.valid) return;
    const auto p = g_pending_mulsig;
    g_pending_mulsig = {};
    if (!gm::q4_mul_sigmoid_q8_1_musa(p.att, p.qg, p.q8, p.head_dim, p.n_head, p.rows, p.stream)) {
        original_q4_mul_sigmoid_q8_1(p.att, p.qg, p.q8, p.head_dim, p.n_head, p.rows, p.stream);
    }
}

inline void flush_pending_moe_combine() {
    g_moe_combine_already_done = {};
    if (!g_pending_moe_combine.valid) return;
    const auto p = g_pending_moe_combine;
    g_pending_moe_combine = {};
    if (!gm::q4_moe_combine_gr_write_musa(p.r, p.fo, p.sg, p.d, p.w, nullptr, nullptr, p.inject,
                                          nullptr, 0, p.n_embd, p.n_used, p.hc, p.rows, p.stream)) {
        original_q4_moe_combine_gr_write(p.r, p.fo, p.sg, p.d, p.w, nullptr, nullptr, p.inject,
                                         nullptr, 0, p.n_embd, p.n_used, p.hc, p.rows, p.stream);
    }
}

struct DeferMoeCombineGuard {
    bool prev_allow;
    bool prev_mulsig;
    explicit DeferMoeCombineGuard() noexcept
        : prev_allow(g_allow_defer_moe_combine), prev_mulsig(g_allow_defer_mulsig) {
        g_allow_defer_moe_combine = false;
        g_allow_defer_mulsig = true;
    }
    ~DeferMoeCombineGuard() {
        clear_pending_ph128();
        flush_pending_eh_concat();
        flush_pending_mulsig();
        flush_pending_moe_combine();
        g_allow_defer_moe_combine = prev_allow;
        g_allow_defer_mulsig = prev_mulsig;
    }
};

// Wave G1: Skip rogue 20x/card PCIe D2H copy2_kernel(rl_, h_rl_, ..., xn_, h_x_, ...)
// inside MUSA Graph whole-pass recordings when 100% of experts reside in VRAM (all_cached()).
void musa_moe_router(Engine* e, const Layer& L, int n) {
    if (e && e->whole_rec_ && e->all_cached() && !e->opt_.dump) {
        e->router_scores(L, n);
        return;
    }
    original_moe_router(e, L, n);
}
#endif

bool moe_card(Engine* e, Layer& layer, int index, int rows,
              bool defer_active, int prev_il, int prev_pass, bool defer_cur) {
#if defined(__MUSA_BUILD__)
    if (e && rows >= 1 && rows <= 31 && e->all_cached() &&
        !e->bell_ && !e->card_far_ && !e->opt_.dump &&
        e->rl_ && e->xn_ && e->h_ && e->d_ && e->fo_) {
        int sym_owner = -1;
        if (const auto* syme = gm::sym_ep2_lookup(e, index, &sym_owner)) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const int k_half = std::max(1, e->n_used_ / 2);
            if (ds && ds_bytes >= (size_t(1) << 20) && rows * k_half <= e->card_rows()) {
                constexpr size_t kHalf = size_t(512) << 10;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + kHalf;
                if (gm::sym_ep2_moe_decode(*syme, sym_owner, index, e->rl_, e->xn_, e->h_, e->d_, e->fo_,
                                           x_sc, kHalf, h_sc, ds_bytes - kHalf,
                                           rows, e->n_used_, e->clamp_exp_[size_t(index)], e->st_)) {
                    g_moe_xn_cache.valid = false;
                    layer.card = 1;
                    e->moe_left_scale_ = nullptr;
                    e->moe_left_ = false;
                    return true;
                }
            }
        }
        if (const auto* tp2e = gm::tp2_lookup_experts(e, index)) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const int k_half = std::max(1, e->n_used_ / 2);
            if (ds && ds_bytes >= (size_t(1) << 20) && rows * k_half <= e->card_rows()) {
                constexpr size_t kHalf = size_t(512) << 10;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + kHalf;
                if (gm::tp2_moe_decode_balanced(*tp2e, index, e->rl_, e->xn_, e->h_, e->d_, e->fo_,
                                                x_sc, kHalf, h_sc, ds_bytes - kHalf,
                                                rows, e->n_used_, e->clamp_exp_[size_t(index)], e->st_)) {
                    g_moe_xn_cache.valid = false;
                    layer.card = 1;
                    e->moe_left_scale_ = nullptr;
                    e->moe_left_ = false;
                    return true;
                }
            }
        }
    }
    if (e && rows >= 1 && rows * e->n_used_ <= e->card_rows() && e->all_cached() &&
        !e->bell_ && !e->card_far_ && !e->opt_.dump &&
        e->d_slots_ && e->d_ids_ && e->d_wts_ && e->xn_ && e->h_ && e->d_) {
        if (const auto* u4e = gm::imma_lookup_u4_experts(e, index)) {
            ensure_musa_d_slots(e);
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const bool is_qwen4 = (dynamic_cast<Qwen4*>(e) != nullptr);
            const auto* tp2_eng_mc = gm::sym_tp2_lookup_engine(e);
            const bool can_inline_route =
                !tp2_eng_mc && ds && ds_bytes >= (size_t(1) << 20) && is_qwen4 &&
                e->n_used_ == 8 && e->n_expert_ >= 8 && e->n_expert_ <= 256 &&
                u4e->n_embd == 2048 && u4e->n_ff == 512 && e->rl_ != nullptr;
            bool routed_ok = can_inline_route;
            if (!routed_ok && ds && ds_bytes >= (size_t(1) << 20)) {
                if (e->n_used_ == 8 && e->n_expert_ >= 8 && e->n_expert_ <= 256 && is_qwen4) {
                    routed_ok = gm::musa_route_top8(e->rl_, e->n_expert_, rows, e->d_ids_, e->d_wts_, e->st_);
                    if (routed_ok && tp2_eng_mc) {
                        (void)gm::sym_tp2_filter_parity_ids(e->d_ids_, e->d_wts_, rows * e->n_used_,
                                                            tp2_eng_mc->rank, e->st_);
                    }
                }
                if (!routed_ok) routed_ok = e->route_card(index, rows, e->d_ids_, e->d_wts_);
            }
            if (routed_ok) {
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                const size_t half = work_bytes / 2u;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + half;
                const gm::ImmaCompactX* pq =
                    (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                     g_moe_xn_cache.xn == e->xn_ && g_moe_xn_cache.rows == rows)
                        ? &g_moe_xn_cache.cx
                        : nullptr;
                const gm::ImmaU4SharedAppend* sh_app =
                    (g_deferred_shared.valid && g_deferred_shared.eng == e &&
                     g_deferred_shared.layer == index && g_deferred_shared.rows == rows)
                        ? &g_deferred_shared.app
                        : nullptr;
                const gm::ImmaU4InlineRoute inl_rt{e->rl_, e->n_expert_, e->d_ids_, e->d_wts_};
                // A combined DOWN writes all four HC streams, not the per-expert scratch.
                auto* q4_dc = dynamic_cast<Qwen4*>(e);
                const bool has_df2_tap =
                    (q4_dc && q4_dc->df2_ && !q4_dc->rows_of_ && !q4_dc->in_step_ &&
                     index >= 0 && index < int(q4_dc->df2_tap_slot_.size()) &&
                     q4_dc->df2_tap_slot_[size_t(index)] >= 0) ||
                    (q4_dc && !q4_dc->df2_ && !q4_dc->rows_of_ && !q4_dc->in_step_ &&
                     musa_df2_g0_is_tap_layer(e, index));
                const bool can_down_combine =
                    !tp2_eng_mc && musa_down_combine_enabled(g_allow_defer_moe_combine) && q4_dc &&
                    (rows == 1 || rows == 2) && sh_app != nullptr &&
                    q4_dc->n_embd_ == 2048 && q4_dc->hc_ == 4 && e->n_used_ == 8 &&
                    e->moe_sum_later(rows) && !e->opt_.dump && !has_df2_tap &&
                    q4_dc->r_ && q4_dc->sg_ && e->d_wts_ && q4_dc->gr_inj_ffn_;
                const gm::ImmaU4DownCombine dc_desc =
                    can_down_combine
                        ? gm::ImmaU4DownCombine{q4_dc->r_, q4_dc->sg_, e->d_wts_, q4_dc->gr_inj_ffn_,
                                                q4_dc->hc_}
                        : gm::ImmaU4DownCombine{};
                bool down_combined = false;
                const void* const* layer_slots = musa_layer_slots(e, index);
                bool ok = layer_slots != nullptr && gm::imma_u4_moe_decode(
                    *u4e, layer_slots, e->d_ids_, e->xn_, e->h_, e->d_,
                    x_sc, half, h_sc, work_bytes - half,
                    rows, e->n_used_, e->clamp_exp_[size_t(index)], e->st_, pq, sh_app,
                    can_inline_route ? &inl_rt : nullptr,
                    can_down_combine ? &dc_desc : nullptr, &down_combined);
                if (!ok && layer_slots && can_inline_route) {
                    // Fail-closed fallback: run standalone route before retry or upstream fallback.
                    const bool rt_fb = gm::musa_route_top8(e->rl_, e->n_expert_, rows, e->d_ids_, e->d_wts_, e->st_) ||
                                       e->route_card(index, rows, e->d_ids_, e->d_wts_);
                    if (rt_fb) {
                        down_combined = false;
                        ok = gm::imma_u4_moe_decode(
                            *u4e, layer_slots, e->d_ids_, e->xn_, e->h_, e->d_,
                            x_sc, half, h_sc, work_bytes - half,
                            rows, e->n_used_, e->clamp_exp_[size_t(index)], e->st_, pq, sh_app, nullptr,
                            can_down_combine ? &dc_desc : nullptr, &down_combined);
                    }
                }
                g_moe_xn_cache = {};
                invalidate_attn_xn_cache();
                if (sh_app && !ok) {
                    // Fail-closed fallback: materialize deferred shared expert if combined launch declined.
                    const auto sa = *sh_app;
                    g_deferred_shared = {};
                    if (!sa.gu_already_done) {
                        gm::imma_u4_shared_gate_up_swiglu(*sa.w_gate, *sa.w_up, e->xn_, nullptr, sa.sh_h_buf,
                                                          rows, sa.clamp_limit, ds, work_bytes, e->st_,
                                                          sa.gate_scale, sa.up_scale, pq);
                    }
                    gm::imma_u4_dense_decode(*sa.w_down, sa.sh_h_buf, sa.sh_out, rows, e->st_,
                                             ds, work_bytes, nullptr, sa.down_scale);
                } else {
                    g_deferred_shared = {};
                }
                if (ok) {
                    layer.card = 1;
                    e->moe_left_scale_ = nullptr;
                    if (down_combined) {
                        g_moe_combine_already_done = {e, q4_dc->r_, rows, e->st_, true};
                        e->moe_left_ = true;
                    } else if (e->moe_sum_later(rows)) {
                        g_moe_combine_already_done = {};
                        e->moe_left_ = true;
                    } else if (tp2_eng_mc) {
                        g_moe_combine_already_done = {};
                        (void)gm::sym_tp2_moe_sum_allreduce_f32(tp2_eng_mc->rank, e->d_, e->d_ids_, e->d_wts_,
                                                                e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
                    } else {
                        g_moe_combine_already_done = {};
                        moe_sum(e->d_, e->d_wts_, e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
                    }
                    return true;
                }
            }
        }
    }
    if (g_deferred_shared.valid) {
        const auto sa = g_deferred_shared.app;
        const int sr = g_deferred_shared.rows;
        g_deferred_shared = {};
        size_t ds_bytes = 0;
        void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
        if (ds && sa.w_down && (sa.gu_already_done || (sa.w_gate && sa.w_up))) {
            const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
            if (!sa.gu_already_done) {
                gm::imma_u4_shared_gate_up_swiglu(*sa.w_gate, *sa.w_up, e->xn_, nullptr, sa.sh_h_buf,
                                                  sr, sa.clamp_limit, ds, work_bytes, e->st_,
                                                  sa.gate_scale, sa.up_scale, nullptr);
            }
            gm::imma_u4_dense_decode(*sa.w_down, sa.sh_h_buf, sa.sh_out, sr, e->st_,
                                     ds, work_bytes, nullptr, sa.down_scale);
        }
    }
#endif
    const int count = rows * e->n_used_;
#if !defined(STRATA_USE_HIP)
    const auto model = family(e);
    if (model == Family::none)
        return original_moe(e, layer, index, rows, defer_active, prev_il, prev_pass, defer_cur);
#endif
#if defined(__MUSA_BUILD__)
    // On MTT S80 (warpSize=128), rows==1 in upstream bx=32 wastes 75% of SIMD lanes;
    // route singleton decode through 128-lane fused gate/up and tiled expert kernels.
    const bool native_scalar = false;
#elif defined(STRATA_USE_HIP)
    const bool native_scalar = rows == 1;
#else
    const bool native_scalar = rows == 1;
#endif
    if (native_scalar || rows < 1 || rows > gm::max_rows || count > gm::max_assignments)
        return original_moe(e, layer, index, rows, defer_active, prev_il, prev_pass, defer_cur);
    // A one-row route cannot reuse weights between token rows. Keep its
    // native reduction and avoid building an empty-reuse expert grouping.
#if defined(__MUSA_BUILD__)
    void* buffer = count >= 2 ? e->d_grp_ : nullptr;
#else
    void* buffer = rows >= 2 && count >= 2 ? e->d_grp_ : nullptr;
#endif
    const bool group_consumer = buffer &&
        (gm::routed_supported(layer.gu_type, e->n_embd_, (layer.mixed() ? 1 : 2) * e->n_ff_exp_, e->n_used_, count) ||
         (layer.mixed() && gm::routed_supported(layer.u_type, e->n_embd_, e->n_ff_exp_, e->n_used_, count)) ||
         gm::routed_supported(layer.d_type, e->n_ff_exp_, e->n_embd_, 1, count));
    RouteCohort current{e, buffer, e->d_ids_, group_consumer};
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const bool allow_fused = !e->lane_slots_ || dynamic_cast<Qwen4*>(e) != nullptr;
    if (e->n_used_ == 8 && allow_fused && !(e->situ_beta_ > 0) && !e->gelu_ &&
        (layer.mixed() ? gm::mixed_gate_up_supported(layer.gu_type, layer.u_type, e->n_embd_, e->n_ff_exp_, count) :
                        gm::routed_gate_up_supported(layer.gu_type, e->n_embd_, e->n_ff_exp_, count))) {
        current.fused_layer = &layer;
        current.layer_index = index;
        current.assignments = count;
    }
#endif
#if !defined(STRATA_USE_HIP)
    current.model = model;
#endif
    struct Restore {
        RouteCohort* previous;
        ~Restore() { current_route = previous; }
    } restore{current_route};
    current_route = &current;
    return original_moe(e, layer, index, rows, defer_active, prev_il, prev_pass, defer_cur);
}

bool route_card(Qwen35* e, int il, int rows, int32_t* ids, float* weights) {
    auto* c = current_route;
    if (!c || c->engine != e || !c->group_consumer || c->ids != ids ||
        e->n_used_ != 8 || e->n_expert_ <= 128 || e->n_expert_ > 256 ||
        (e->block_pass_ && e->coreset_ > 0.0f))
        return original_route_card(e, il, rows, ids, weights);
    gm::route_groups(e->rl_, e->n_expert_, rows, ids, weights, c->buffer, e->st_);
    c->ready = true;
    return true;
}

bool q4_route_card(Qwen4* e, int il, int rows, int32_t* ids, float* weights) {
    auto* c = current_route;
    // Qwen4 has the same normalized softmax here, but no Sage coreset.
    if (!c || c->engine != e || !c->group_consumer || c->ids != ids ||
        e->n_used_ != 8 || e->n_expert_ < 128 || e->n_expert_ > 256) {
#if defined(__MUSA_BUILD__)
        if (e && e->n_used_ == 8 && e->n_expert_ >= 8 && e->n_expert_ <= 256 &&
            gm::musa_route_top8(e->rl_, e->n_expert_, rows, ids, weights, e->st_)) {
            if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
                (void)gm::sym_tp2_filter_parity_ids(ids, weights, rows * e->n_used_, tp2_eng->rank, e->st_);
            }
            return true;
        }
#endif
        const bool ok = original_q4_route_card(e, il, rows, ids, weights);
#if defined(__MUSA_BUILD__)
        if (ok) {
            if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
                (void)gm::sym_tp2_filter_parity_ids(ids, weights, rows * e->n_used_, tp2_eng->rank, e->st_);
            }
        }
#endif
        return ok;
    }
    gm::route_groups(e->rl_, e->n_expert_, rows, ids, weights, c->buffer, e->st_);
    c->ready = true;
    return true;
}

bool ink_route_card(Inkling2* e, int il, int rows, int32_t* ids, float* weights) {
    auto* c = current_route;
    if (!c || c->engine != e || !c->group_consumer || c->ids != ids ||
        e->n_used_ != 8 || e->n_expert_ != 128)
        return original_ink_route_card(e, il, rows, ids, weights);
    const auto& b = e->blocks_[il].probs_b_dev;
    // A RouteCohort is at most 16 rows, below Inkling's prompt threshold of 32.
    const float* bias = e->cache_b_ ? e->cache_b_ + size_t(il) * e->n_expert_ :
                      static_cast<const float*>(b.p);
    gm::route_sigmoid_groups(e->rl_, bias, e->w_scale_, rows, ids, weights, c->buffer, e->st_);
    c->ready = true;
    return true;
}

void swiglu_rows(const float* gate_up, float* out, int width, int count, float limit,
                 void* stream, const ExpertScales* scales) {
    auto* c = current_route;
    if (!c ||
#if !defined(STRATA_USE_HIP)
        !c->ready || (c->model != Family::inkling && c->model != Family::sage && c->model != Family::qwen4) ||
#endif
        gate_up != c->engine->g_ || out != c->engine->h_ || stream != c->engine->st_ ||
        width != c->engine->n_ff_exp_ || width % 32 || (scales && (scales->gate || scales->up) && !scales->ids)) {
        original_swiglu_rows(gate_up, out, width, count, limit, stream, scales);
        return;
    }
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    // The audited fused gate/up producer has already written Q8_1.
    if (c->gate_up_fused) c->gate_up_fused = false;
    else
#endif
        gm::routed_swiglu_q8(gate_up, out, c->engine->q8_, width, count, limit,
                            scales ? *scales : ExpertScales{}, stream);
    c->quantized_width = width * count;
}

#if !defined(STRATA_GPU_METAL)
void swiglu_q8_rows(const float* gate_up, void* q8, int width, int count, float limit,
                    void* stream, const ExpertScales* scales) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    auto* c = current_route;
    if (c && c->gate_up_fused && gate_up == c->engine->g_ && q8 == c->engine->q8_ &&
        stream == c->engine->st_ && width == c->engine->n_ff_exp_) {
        c->gate_up_fused = false;
        return;
    }
#endif
    original_swiglu_q8_rows(gate_up, q8, width, count, limit, stream, scales);
}
#endif

void quantize(const float* x, void* q, int width, int cols, void* stream) {
    auto* c = current_route;
    // In the pinned moe_card, the only other operation between these calls
    // changes routing weights, not the activation or Q8 scratch.
    if (c && c->quantized_width && c->quantized_width == width && x == c->engine->h_ && q == c->engine->q8_ &&
        cols == 1 && stream == c->engine->st_) {
        c->quantized_width = 0;
        return;
    }
#if defined(__MUSA_BUILD__)
    g_musa_last_q8_1_src = {q, x, width, cols, stream};
    if (gm::quantize_q8_1_musa(x, q, width, cols, stream)) return;
#endif
    original_quantize(x, q, width, cols, stream);
}

#if defined(__MUSA_BUILD__)
void musa_native_mmvq(int type, const void* w, const void* xq, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    if (const auto* u4 = gm::imma_lookup_u4_dense(w);
        u4 && u4->is_u3 && u4->n_in == n_in && u4->n_out == n_out &&
        ncols >= 1 && ncols <= 32 && xq && y && stream) {
        const size_t q8_bytes = strata::kernels::native_q8_1_bytes(n_in, ncols);
        const float* src_x =
            (g_musa_last_q8_1_src.q == xq && g_musa_last_q8_1_src.width == n_in &&
             g_musa_last_q8_1_src.cols == ncols && g_musa_last_q8_1_src.stream == stream)
                ? g_musa_last_q8_1_src.x
                : nullptr;
        if (src_x && gm::imma_u4_dense_decode(*u4, src_x, y, ncols, stream,
                                              const_cast<void*>(xq), q8_bytes, nullptr, 1.0f)) {
            return;
        }
        // Fail-closed Poka-Yoke: never pass U3_g256-repacked bytes into raw GGUF native_mmvq.
        static void* fb_scratch[8] = {};
        int dev = 0;
        (void)cudaGetDevice(&dev);
        if (dev >= 0 && dev < 8) {
            constexpr size_t kFbBytes = 65536u;
            if (!fb_scratch[dev]) (void)cudaMalloc(&fb_scratch[dev], kFbBytes);
            if (fb_scratch[dev] &&
                gm::imma_u4_dense_decode(*u4, nullptr, y, ncols, stream, fb_scratch[dev], kFbBytes, xq, 1.0f)) {
                return;
            }
        }
    }
    original_native_mmvq(type, w, xq, y, n_in, n_out, ncols, stream);
}
#endif

#if defined(STRATA_USE_HIP)
void fp32(const float* w, const float* x, float* y, int k, int n, int per, int rows, void* stream) {
    if (k == gm::fp32_k && per == n && rows >= 1 && rows <= gm::max_rows)
        gm::fp32(w, x, y, n, rows, stream);
    else original_fp32(w, x, y, k, n, per, rows, stream);
}

void fp32_pair(int type, const void* w, const void* w2, const float* x, float* y, float* y2,
               int k, int n, int n2, int rows, void* stream) {
    if (type == 0 && k == gm::fp32_k && rows >= 1 && rows <= gm::max_rows)
        gm::fp32(static_cast<const float*>(w), x, y, n, rows, stream, static_cast<const float*>(w2), y2, n2);
    else original_fp32_pair(type, w, w2, x, y, y2, k, n, n2, rows, stream);
}

#endif

void make_groups(const int32_t* ids, int count, void* scratch, void* stream) {
    const auto* c = current_route;
#if !defined(STRATA_USE_HIP)
    if (!c || !c->group_consumer || c->ids != ids || c->buffer != scratch)
        original_group(ids, count, scratch, stream);
#else
    if (c && c->ids == ids && c->buffer == scratch) return;
    if (scratch && ids && stream && count >= 2 && count <= gm::max_assignments)
        gm::group(ids, count, scratch, stream);
#endif
}

bool routed(int type, const MmvqIds& a, int count, int k, int n, void* stream) {
    const auto fallback = [&] {
#if !defined(STRATA_USE_HIP)
        // CUDA's IdsGroups has a different layout from our Groups and a
        // previous supported call may have overwritten the shared buffer.
        if (current_route && current_route->group_consumer && a.group_buf &&
            current_route->ids == a.ids && current_route->buffer == a.group_buf) {
            MmvqIds plain = a;
            plain.group_buf = nullptr;
            plain.group_ready = false;
            return original_ids(type, plain, count, k, n, stream);
        }
#endif
        return original_ids(type, a, count, k, n, stream);
    };
#if !defined(STRATA_USE_HIP)
    // The CUDA grouping ABI is private to the audited moe_card scope.
    if (!current_route) return original_ids(type, a, count, k, n, stream);
#endif
    if (!gm::routed_supported(type, k, n, a.x_every, count) || count < 2 || count > gm::max_assignments || n <= 0 || k <= 0 ||
#if defined(STRATA_USE_HIP)
        k % 256 ||
#endif
        a.x_every < 1 || a.x_stride % 36 || !a.table || !a.ids || !a.x || !a.y || !stream)
        return fallback();
    auto* cohort = current_route && current_route->ids == a.ids ? current_route : nullptr;
#if !defined(STRATA_USE_HIP)
    if (!cohort || !cohort->group_consumer || (a.group_buf && a.group_buf != cohort->buffer)) return fallback();
#endif
    void* buffer = a.group_buf ? a.group_buf : cohort ? cohort->buffer : nullptr;
    if (cohort && cohort->buffer != buffer) cohort = nullptr;
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const auto* layer = cohort ? cohort->fused_layer : nullptr;
    auto* e = cohort ? cohort->engine : nullptr;
    const bool gate_up = layer && count == cohort->assignments && (buffer || count == 8) &&
        stream == e->st_ && a.x == e->xq_ && a.x_every == 8 &&
        a.x_stride == native_q8_1_bytes(e->n_embd_) && k == e->n_embd_ && a.y_stride == size_t(2 * e->n_ff_exp_);
    // The pinned mixed path calls gate then up with the same expert table.
    // A fused gate launch already consumed both matrices from that table.
    if (gate_up && cohort->gate_up_fused && layer->mixed() && a.y == e->g_ + e->n_ff_exp_ &&
        a.offset == layer->gu_bytes && n == e->n_ff_exp_ && int(layer->u_type) == type) return true;
    const bool fused = gate_up && a.y == e->g_ && a.offset == 0 && int(layer->gu_type) == type &&
        n == (layer->mixed() ? e->n_ff_exp_ : 2 * e->n_ff_exp_);
    if (!buffer && !fused) return fallback();
#else
    if (!buffer) return fallback();
#endif
    MmvqIds grouped = a;
    grouped.group_buf = buffer;
    if (buffer && !(cohort ? cohort->ready : a.group_ready)) {
        gm::group(a.ids, count, buffer, stream);
        if (cohort) cohort->ready = true;
    }
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (fused) {
        const auto scales = e->expert_scales(*layer, a.ids);
        const float limit = e->clamp_exp_[cohort->layer_index];
        if (layer->mixed())
            gm::mixed_gate_up_q8(type, layer->u_type, grouped, count, e->n_ff_exp_, layer->gu_bytes,
                                  e->q8_, limit, scales.gate, scales.up, stream);
        else
            gm::routed_gate_up_q8(type, grouped, count, e->n_ff_exp_, e->q8_, limit, scales.gate, scales.up, stream);
        cohort->gate_up_fused = true;
#if defined(STRATA_USE_HIP)
        trace_launch_hip(family(e), 1, type, count);
#else
        trace_launch(cohort->model, 0, type, count);
#endif
        return true;
    }
#endif
    if (!gm::routed(type, grouped, count, k, n, stream)) return fallback();
#if !defined(STRATA_USE_HIP)
    trace_launch(cohort->model, 0, type, count);
#else
    trace_launch_hip(cohort ? family(cohort->engine) : Family::none, 0, type, count);
#endif
    return true;
}

bool dense_ok(const void* w, int k, int n, int rows) {
    return w && n > 0 && k > 0 && k % 32 == 0 &&
#if defined(__MUSA_BUILD__)
           rows >= 1 &&
#else
           rows >= 2 &&
#endif
           rows <= gm::max_rows &&
           native_mmvq_multi_exact() && !native_q8_0_packed_lookup(w, nullptr, nullptr, nullptr, nullptr);
}

void dense(const void* w, const void* x, float* y, int k, int n, int rows, void* stream) {
    if (x && y && stream && dense_ok(w, k, n, rows)) gm::dense(w, x, y, k, n, rows, stream);
    else original_dense(w, x, y, k, n, rows, stream);
}

bool pair(int type, const void* a, const void* b, const void* x, float* ya, float* yb,
          int k, int n, int rows, void* stream, int n2) {
    const int n_second = n2 > 0 ? n2 : n;
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if ((type == ggml_q4_K || type == ggml_q5_K || type == ggml_q6_K) &&
        a && b && x && ya && yb && stream &&
#if defined(__MUSA_BUILD__)
        rows >= 1 && rows <= gm::max_rows &&
#else
        rows >= 2 && rows <= gm::max_rows &&
#endif
        native_mmvq_multi_exact() &&
        gm::kquant_supported(type, k, n, rows) && gm::kquant_supported(type, k, n_second, rows)) {
        gm::dense_typed(type, a, x, ya, k, n, rows, stream, b, yb, n_second);
        return true;
    }
#endif
    if (type != ggml_q8_0 || !x || !ya || !yb || !stream ||
        !dense_ok(a, k, n, rows) || !dense_ok(b, k, n_second, rows))
        return original_pair(type, a, b, x, ya, yb, k, n, rows, stream, n2);
    gm::dense(a, x, ya, k, n, rows, stream, b, yb, n_second);
    return true;
}

template<class E, class Orig>
void shared_impl(E* e, const Layer& layer, int index, int rows, Orig orig, bool defer_sum) {
    const auto& down = layer.sh_down;
    const auto& gate = e->blocks_[index].sh_gate_inp;
    const auto& sh_gate = layer.sh_gate;
    const auto& sh_up = layer.sh_up;
#if defined(__MUSA_BUILD__)
    const auto* g_u4 = gm::imma_lookup_u4_dense(sh_gate.p);
    const auto* u_u4 = gm::imma_lookup_u4_dense(sh_up.p);
    const auto* d_u4 = gm::imma_lookup_u4_dense(down.p);
    const auto* g_u8 = gm::imma_lookup_u8(sh_gate.p);
    const auto* u_u8 = gm::imma_lookup_u8(sh_up.p);
    const auto* d_u8 = gm::imma_lookup_u8(down.p);
    if (d_u8 || g_u8 || u_u8 || d_u4 || g_u4 || u_u4) {
        const float limit = e->clamp_shexp_[index];
        // Wave F4 / Wave K: When defer_sum is active and routed experts run U4 imma_u4_moe_decode immediately next,
        // append the Shared Expert as assignment(s) [rr .. rr + rows - 1] inside moe_card (eliminates 80 launches!).
        // If Wave K 33-CTA Router+Shared_GU already produced sh_h_buf in e->g_, mark gu_already_done so MoE_GU
        // runs 128 CTAs (4.0 full waves) and MoE_DOWN still computes Shared_DOWN.
        const bool sh_gu_already_done =
            (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e && g_moe_xn_cache.rows == rows &&
             g_moe_xn_cache.sh_gu_done_layer == index && g_moe_xn_cache.sh_h_buf == e->g_);
        if constexpr (std::is_same_v<E, Qwen4>) {
            const bool can_append_sh =
                defer_sum && g_u4 && u_u4 && d_u4 && rows >= 1 && rows <= 31 &&
                e->xn_ && e->g_ && e->fo_ && e->all_cached() && !e->bell_ && !e->card_far_ &&
                !e->opt_.dump && !gm::tp2_is_ready() && !gm::sym_ep2_is_ready() &&
                rows * e->n_used_ <= e->card_rows() && e->n_ff_shexp_ == 512 &&
                gm::imma_lookup_u4_experts(e, index) != nullptr &&
                g_u4->n_in == e->n_embd_ && g_u4->n_out == 512 &&
                u_u4->n_in == e->n_embd_ && u_u4->n_out == 512 &&
                d_u4->n_in == 512 && d_u4->n_out == e->n_embd_ &&
                ((reinterpret_cast<uintptr_t>(e->g_) & 15u) == 0u);
            if (can_append_sh) {
                const bool sh_already_done =
                    (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                     g_moe_xn_cache.rows == rows && g_moe_xn_cache.sh_gate_done_layer == index);
                if (!sh_already_done && !e->fuse_sh_gate(layer, index, rows))
                    e->lin(gate, e->xn_, e->sg_, rows, nullptr);
                size_t ds_b_sh = 0;
                void* ds_sh = gm::imma_lookup_decode_scratch(e, &ds_b_sh);
                uint32_t* slot_bar = imma_moe_slot_bar_in_scratch(ds_sh, ds_b_sh);
                g_deferred_shared = {};
                g_deferred_shared.eng = e;
                g_deferred_shared.layer = index;
                g_deferred_shared.rows = rows;
                g_deferred_shared.app = {g_u4, u_u4, d_u4, e->g_, e->fo_, limit,
                                         sh_gate.scale, sh_up.scale, down.scale, sh_gu_already_done, slot_bar};
                g_deferred_shared.valid = true;
                return;
            }
        }
        bool fused_gu = false;
        const float* down_in_h = e->h_;
        if (sh_gu_already_done && e->g_) {
            fused_gu = true;
            down_in_h = e->g_;
        } else if (g_u4 && u_u4 && rows >= 1 && rows < 32 && e->xn_ && e->h_) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            if (ds) {
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                const gm::ImmaCompactX* pq =
                    (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                     g_moe_xn_cache.xn == e->xn_ && g_moe_xn_cache.rows == rows)
                        ? &g_moe_xn_cache.cx
                        : nullptr;
                fused_gu = gm::imma_u4_shared_gate_up_swiglu(
                    *g_u4, *u_u4, e->xn_, nullptr, e->h_, rows, limit, ds, work_bytes, e->st_,
                    sh_gate.scale, sh_up.scale, pq);
            }
        } else if (g_u8 && u_u8 && rows >= 1 && rows <= 4 && e->xn_ && e->h_) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const size_t work_bytes = ds ? imma_work_scratch_bytes(ds_bytes) : 0;
            const gm::ImmaCompactX* pq =
                (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                 g_moe_xn_cache.xn == e->xn_ && g_moe_xn_cache.rows == rows)
                    ? &g_moe_xn_cache.cx
                    : nullptr;
            if (pq || ds) {
                fused_gu = gm::imma_u8_shared_gate_up_swiglu(
                    *g_u8, *u_u8, e->xn_, nullptr, e->h_, rows, limit, ds, work_bytes, e->st_,
                    sh_gate.scale, sh_up.scale, pq);
            }
        }
        if (!fused_gu) {
            e->lin_pair(sh_gate, sh_up, e->xn_, e->g_, e->u_, rows, nullptr);
            swiglu_clamp(e->g_, e->u_, e->h_, rows * down.n_in, limit, e->st_);
        }
        bool fused_down = false;
        if (d_u8 && rows >= 1 && rows <= 4 && down.n_in == 512 && down_in_h && e->fo_) {
            fused_down = gm::imma_u8_shared_down_inline_q512(
                *d_u8, down_in_h, e->fo_, rows, e->st_, down.scale);
        }
        if (!fused_down) {
            e->lin(down, down_in_h, e->fo_, rows, nullptr);
        }
        if constexpr (std::is_same_v<E, Qwen4>) {
            const bool sh_already_done =
                (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                 g_moe_xn_cache.rows == rows && g_moe_xn_cache.sh_gate_done_layer == index);
            if (!sh_already_done && !e->fuse_sh_gate(layer, index, rows))
                e->lin(gate, e->xn_, e->sg_, rows, nullptr);
        } else {
            e->lin(gate, e->xn_, e->sg_, rows, nullptr);
        }
        if (!defer_sum) mul_sigmoid(e->fo_, e->sg_, down.n_out, rows, 1, true, e->st_);
        return;
    }
#endif
    const bool q5_down = down.type == ggml_q5_K;
    const bool q8_down = down.type == ggml_q8_0;
    const bool gate_f32 = gate.type == ggml_f32;
    const bool gate_bf16 = gate.type == ggml_bf16;
#if defined(__MUSA_BUILD__)
    constexpr int kSharedMaxRows = 8;
#else
    constexpr int kSharedMaxRows = gm::max_rows;
#endif
    if (rows < 1 || rows > kSharedMaxRows || (!q8_down && !q5_down) || (q8_down && defer_sum) ||
        down.n_in != 512 || down.scale != 1.0f || (!gate_f32 && !gate_bf16) || gate.n_in != gm::fp32_k ||
        gate.n_out != 1 || gate.scale != 1.0f || e->n_ff_shexp_ != down.n_in || !native_mmvq_multi_exact() ||
        (q8_down && native_q8_0_packed_lookup(down.p, nullptr, nullptr, nullptr, nullptr))) {
        orig(e, layer, index, rows);
        return;
    }
    const bool geom_ok = e->xq_ && sh_gate.p && sh_up.p &&
        sh_gate.n_in == gm::fp32_k && sh_up.n_in == gm::fp32_k &&
        sh_gate.n_out == down.n_in && sh_up.n_out == down.n_in &&
        sh_gate.scale == 1.0f && sh_up.scale == 1.0f;
    const bool pair_q5 = q5_down && geom_ok && sh_gate.type == ggml_q5_K && sh_up.type == ggml_q5_K;
    if (q5_down && !pair_q5) {
        orig(e, layer, index, rows);
        return;
    }
#if !defined(STRATA_USE_HIP)
    if (!pair_q5) {
        orig(e, layer, index, rows);
        return;
    }
#endif
    const float limit = e->clamp_shexp_[index];
    const void* gate_weight = gate.p;
    if (pair_q5) {
        gm::shared_gate_up_typed(ggml_q5_K, sh_gate.p, sh_up.p, e->xq_, e->q8_, rows, limit, e->st_,
                                 gate_weight, e->xn_, e->sg_, defer_sum, gate_bf16);
        gm::gated_down_typed(ggml_q5_K, down.p, e->q8_, e->fo_, down.n_in, down.n_out, rows,
                             defer_sum ? nullptr : e->sg_, e->st_);
#if defined(STRATA_USE_HIP)
        trace_launch_hip(family(e), 3, down.type, rows);
#endif
        return;
    }
#if defined(STRATA_USE_HIP)
    const bool pair_q8 = q8_down && geom_ok && sh_gate.type == ggml_q8_0 && sh_up.type == ggml_q8_0 &&
        !native_q8_0_packed_lookup(sh_gate.p, nullptr, nullptr, nullptr, nullptr) &&
        !native_q8_0_packed_lookup(sh_up.p, nullptr, nullptr, nullptr, nullptr);
    if (!pair_q8 && gate_bf16) {
        orig(e, layer, index, rows);
        return;
    }
    if (pair_q8) {
        gm::shared_gate_up_typed(ggml_q8_0, sh_gate.p, sh_up.p, e->xq_, e->q8_, rows, limit, e->st_,
                                 gate_weight, e->xn_, e->sg_, false, gate_bf16);
    } else {
        e->lin_pair(sh_gate, sh_up, e->xn_, e->g_, e->u_, rows, e->xq_);
        gm::shared_swiglu_q8(e->g_, e->u_, e->q8_, down.n_in, rows, limit, e->st_,
                             static_cast<const float*>(gate_weight), e->xn_, e->sg_);
    }
    gm::gated_down_typed(ggml_q8_0, down.p, e->q8_, e->fo_, down.n_in, down.n_out, rows, e->sg_, e->st_);
    trace_launch_hip(family(e), 3, down.type, rows);
#endif
}

#if defined(STRATA_USE_HIP)
void shared(Qwen35* e, const Layer& layer, int index, int rows) {
    shared_impl(e, layer, index, rows, original_shared, false);
}
#endif

#if defined(__MUSA_BUILD__)
bool q4_moe_sum_later(const Qwen4* e, int n) {
    // Under Wave E TP=2/EP=2 or Wave E-Sym EP=2, expert sums are accumulated directly
    // into e->fo_ (after moe_shared finishes mul_sigmoid), so never defer expert sum.
    if (gm::tp2_is_ready() || gm::sym_ep2_is_ready()) return false;
    if (e && gm::sym_tp2_lookup_engine(e) != nullptr) {
        return e->all_cached() && !e->card_far_ && !e->bell_ && !e->opt_.dump && !e->block_pass_ &&
               n >= 1 && n <= 31 && (n * e->n_used_ <= e->card_rows()) &&
               (e->n_ff_shexp_ == 256 || e->n_ff_shexp_ == 512);
    }
    if (original_q4_moe_sum_later(e, n)) return true;
    // Wave X19-A1: Unlock deferred expert sum + SharedAppend for rows in [1..16] (upstream
    // Qwen4::moe_sum_later caps at n <= 8, which forced 40x standalone Shared + 40x moe_sum at
    // B=16 true-R16) under whole_rec_ (packed graph capture/replay) or --no-graphs sequential exec.
    return e && (e->whole_rec_ || (!e->opt_.graphs && !e->recording_)) &&
           e->all_cached() && !e->card_far_ && !e->bell_ && !e->rows_of_ &&
           !e->opt_.dump && !e->block_pass_ &&
           n >= 1 && n <= 16 && (n * e->n_used_ <= e->card_rows()) &&
           e->n_ff_shexp_ == 512;
}
#endif

void q4_shared(Qwen4* e, const Layer& layer, int index, int rows) {
#if !defined(STRATA_USE_HIP) && !defined(__MUSA_BUILD__)
    // On CUDA (sm_86+), the 17-CTA shared Q5_K kernel (13.2 us) is ~3x slower than
    // upstream native_mmvq_pair + native_mmvq (4.5 us) for rows=1..8.
    original_q4_shared(e, layer, index, rows);
#elif defined(__MUSA_BUILD__)
    shared_impl(e, layer, index, rows, original_q4_shared, q4_moe_sum_later(e, rows));
#else
    shared_impl(e, layer, index, rows, original_q4_shared, e->moe_sum_later(rows));
#endif
}

#if defined(__MUSA_BUILD__)
// Zero-fence Qwen4 Gated Residual decode finish (rows 1..8) on MUSA mp_21:
// Upstream q4_gr_down_silu_quant(..., QUANT=true) and q4_gr_up_gate_mean_quant(..., QUANT=true)
// synchronize across CTAs with 2x __threadfence() + atomicAdd(), causing >100x L2 flush stalls
// on MUSA mp_21. Here Down runs upstream QUANT=false (zero fence) + native_quantize_q8_1, and
// Up runs our single-CTA 32-column zero-fence kernel. (HIP RDNA2 uses native fused GR directly.)
void q4_gr_finish(Qwen4* e, const Qwen4::GrWeights& w, bool q_first,
                  float* out_mixed, void* out_xq, float* out_inj, int n) {
    g_moe_xn_cache.valid = false;
    auto make_gr_desc = [](const Dev& d, gm::ImmaGrMatDesc* out) noexcept -> bool {
        if (!d.p || !out) return false;
        if (const auto* u4 = gm::imma_lookup_u4_dense(d.p)) {
            if (u4->asym_group != 0) return false;
            out->base = u4->base;
            out->scales_off = u4->scales_off;
            out->wsums_off = u4->wsums_off;
            out->n_in = u4->n_in;
            out->n_out = u4->n_out;
            out->n_out_padded = (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out;
            out->is_u4 = true;
            out->out_scale = d.scale;
            return true;
        }
        if (const auto* u8 = gm::imma_lookup_u8(d.p)) {
            out->base = u8->base;
            out->scales_off = u8->scales_off;
            out->wsums_off = u8->wsums_off;
            out->n_in = u8->n_in;
            out->n_out = u8->n_out;
            out->n_out_padded = (u8->n_out_padded > 0) ? u8->n_out_padded : u8->n_out;
            out->is_u4 = false;
            out->out_scale = d.scale;
            return true;
        }
        return false;
    };
    auto is_imma_ptr = [](const void* p) noexcept -> bool {
        return p && (gm::imma_lookup_u8(p) != nullptr || gm::imma_lookup_u4_dense(p) != nullptr);
    };

    gm::ImmaGrMatDesc wd{}, wu{};
    const bool fused_inj = (w.down_inject.p != nullptr);
    const bool has_down_imma = fused_inj ? make_gr_desc(w.down_inject, &wd)
                                         : (!w.inject.p && make_gr_desc(w.down, &wd));
    const bool has_up_imma = make_gr_desc(w.up, &wu);

    // Wave F2: 2-launch fused IMMA/DP4A Hyper-Connection GR (rows 1..31):
    //   1) K4-Split (80 CTAs, 0 atomic) hc_down + SiLU(v/hc) + raw inject + inline CompactX(gr_lo_)
    //   2) 64-CTA full-width hc_up + sigmoid(gate)*gr_xn + stream mean (zero gr_gate_ write, kills 80x 1-CTA __shfl!)
    if (n >= 1 && n < 32 && has_down_imma && has_up_imma && e->gr_xn_ && e->gr_lo_ && out_mixed) {
        size_t ds_bytes = 0;
        void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
        const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
        gm::ImmaCompactX lo_cx{};
        if (ds &&
            gm::imma_gr_down_silu_split_compact(wd, e->gr_xn_, e->gr_lo_, out_inj,
                                                e->hc_lr_, e->hc_, fused_inj, n,
                                                ds, work_bytes, e->st_, &lo_cx) &&
            gm::imma_gr_up_gate_mean(wu, lo_cx, e->gr_xn_, out_mixed,
                                     e->n_embd_, e->hc_, n, e->st_)) {
            if (out_xq && e->n_embd_ % 32 == 0) {
                // Poka-Yoke: skip redundant Q8_1 quantization into out_xq ONLY when every downstream
                // consumer of e->xn_ for this exact hc_attn / hc_ffn site is verified IMMA-repacked.
                bool skip_out_xq = false;
                if (out_mixed == e->xn_) {
                    const int il_lo = std::max(0, e->lo_);
                    const int il_hi = std::min<int>(int(e->blocks_.size()), e->hi_);
                    for (int il = il_lo; il < il_hi; ++il) {
                        const auto& B = e->blocks_[size_t(il)];
                        if (&B.hc_attn == &w) {
                            if (B.gdn) {
                                skip_out_xq =
                                    (!B.wqkv_gate.p || is_imma_ptr(B.wqkv_gate.p)) &&
                                    (!B.wqkv.p || is_imma_ptr(B.wqkv.p)) &&
                                    (!B.wz.p || is_imma_ptr(B.wz.p)) &&
                                    (!B.beta_alpha.p || is_imma_ptr(B.beta_alpha.p)) &&
                                    (!B.alpha.p || is_imma_ptr(B.alpha.p)) &&
                                    (!B.beta.p || is_imma_ptr(B.beta.p));
                            } else {
                                skip_out_xq =
                                    (!B.wq.p || is_imma_ptr(B.wq.p)) &&
                                    (!B.wk.p || is_imma_ptr(B.wk.p)) &&
                                    (!B.wv.p || is_imma_ptr(B.wv.p)) &&
                                    (!B.idx_q_proj.p || is_imma_ptr(B.idx_q_proj.p)) &&
                                    (!B.idx_k_proj.p || is_imma_ptr(B.idx_k_proj.p));
                            }
                            break;
                        }
                        if (&B.hc_ffn == &w && il < int(e->layers_.size())) {
                            const auto& L = e->layers_[size_t(il)];
                            skip_out_xq =
                                (!L.gate_inp.p || is_imma_ptr(L.gate_inp.p)) &&
                                (!L.sh_gate.p || is_imma_ptr(L.sh_gate.p)) &&
                                (!L.sh_up.p || is_imma_ptr(L.sh_up.p)) &&
                                (!L.sh_down.p || is_imma_ptr(L.sh_down.p)) &&
                                (gm::imma_lookup_u4_experts(e, il) != nullptr);
                            break;
                        }
                    }
                }
                if (!skip_out_xq) {
                    if (!gm::quantize_q8_1_musa(out_mixed, out_xq, e->n_embd_, n, e->st_))
                        original_quantize(out_mixed, out_xq, e->n_embd_, n, e->st_);
                }
            }
            return;
        }
    }

    if (gm::imma_lookup_u8(w.down_inject.p) || gm::imma_lookup_u8(w.down.p) || gm::imma_lookup_u8(w.up.p) ||
        gm::imma_lookup_u4_dense(w.down_inject.p) || gm::imma_lookup_u4_dense(w.down.p) || gm::imma_lookup_u4_dense(w.up.p)) {
        if (w.down_inject.p) {
            e->lin(w.down_inject, e->gr_xn_, e->gr_lo_inj_, n, q_first ? e->q8_ : nullptr);
            q4_gr_split_silu_quant(e->gr_lo_inj_, e->gr_lo_, nullptr, out_inj, e->hc_lr_, e->hc_, n, e->st_);
        } else {
            e->lin(w.down, e->gr_xn_, e->gr_lo_, n, q_first ? e->q8_ : nullptr);
            if (w.inject.p && out_inj)
                e->lin(w.inject, e->gr_xn_, out_inj, n, q_first ? e->q8_ : nullptr);
            q4_gr_silu_quant(e->gr_lo_, nullptr, e->hc_lr_, e->hc_, n, e->st_);
        }
        e->lin(w.up, e->gr_lo_, e->gr_gate_, n, nullptr);
        q4_gr_gate_mean_quant(e->gr_xn_, e->gr_gate_, out_mixed, out_xq, e->n_embd_, e->hc_, n, e->st_);
        return;
    }
    if (n < 1 || n > 8) {
        original_q4_gr_finish(e, w, q_first, out_mixed, out_xq, out_inj, n);
        return;
    }
    auto needs_q8 = [](const Dev& d) {
        return d.p && d.type != ggml_f32 && d.type != ggml_bf16;
    };
    const bool q_up = needs_q8(w.up) && (e->hc_lr_ % 32 == 0);
    void* lo_xq_buf = q_up ? e->q8_ : nullptr;

    bool down_done = false;
    bool down_quantized = false;
    void* const dst_lo_q8 = q_up ? (e->gr_lo_q8_ ? e->gr_lo_q8_ : e->q8_) : nullptr;
    // Wave 12: when w.up runs our zero-shfl q4_gr_up_nofence, skip global lo_xq write so q4_gr_down
    // launches 33 CTAs (saturating all 32 S80 MPs) and q4_gr_up quantizes 1 KiB FP32 gr_lo_ in-SMEM.
    const bool up_direct_f32 = q_up && w.up.p && w.up.scale == 1.0f &&
                               ((w.up.type == ggml_q6_K && (e->hc_lr_ % 256) == 0) ||
                                (w.up.type == ggml_q8_0 && (e->hc_lr_ % 32) == 0)) &&
                               e->hc_lr_ > 0 && e->hc_lr_ <= 512 && (e->hc_lr_ % 8) == 0 &&
                               e->hc_ >= 1 && e->hc_ <= 8 && (e->n_embd_ % 32) == 0;
    void* const down_lo_q8 = up_direct_f32 ? nullptr : dst_lo_q8;
    if (q_first && e->q8_ && w.down_inject.p && w.down_inject.scale == 1.0f &&
        (!q_up || up_direct_f32 || (dst_lo_q8 && dst_lo_q8 != e->q8_))) {
        down_done = gm::q4_gr_down_nofence((int) w.down_inject.type, w.down_inject.p, e->q8_,
                                           e->gr_lo_, down_lo_q8, out_inj,
                                           e->hc_dim_, e->hc_lr_, e->hc_, true, n, e->st_);
        if (down_done) down_quantized = (down_lo_q8 != nullptr);
    } else if (q_first && e->q8_ && !w.down_inject.p && w.down.p && !w.inject.p &&
               w.down.scale == 1.0f && (!q_up || up_direct_f32 || (dst_lo_q8 && dst_lo_q8 != e->q8_))) {
        down_done = gm::q4_gr_down_nofence((int) w.down.type, w.down.p, e->q8_,
                                           e->gr_lo_, down_lo_q8, nullptr,
                                           e->hc_dim_, e->hc_lr_, e->hc_, false, n, e->st_);
        if (down_done) down_quantized = (down_lo_q8 != nullptr);
    }
    if (!down_done) {
        if (w.down_inject.p && w.down_inject.scale == 1.0f && (!q_up || dst_lo_q8)) {
            down_done = q4_gr_down_silu_quant((int) w.down_inject.type, w.down_inject.p,
                                              q_first ? e->q8_ : nullptr, e->gr_xn_,
                                              e->gr_lo_, nullptr, out_inj, nullptr,
                                              e->hc_dim_, e->hc_lr_, e->hc_, true, n, e->st_);
        } else if (!w.down_inject.p && w.down.p && !w.inject.p && w.down.scale == 1.0f && (!q_up || dst_lo_q8)) {
            down_done = q4_gr_down_silu_quant((int) w.down.type, w.down.p,
                                              q_first ? e->q8_ : nullptr, e->gr_xn_,
                                              e->gr_lo_, nullptr, nullptr, nullptr,
                                              e->hc_dim_, e->hc_lr_, e->hc_, false, n, e->st_);
        }
    }
    if (down_done) {
        if (q_up && up_direct_f32 && !down_quantized) {
            if (gm::q4_gr_up_nofence((int) w.up.type, w.up.p, nullptr, e->gr_xn_,
                                     out_mixed, out_xq, e->n_embd_, e->hc_, e->hc_lr_, n, e->st_,
                                     e->gr_lo_)) {
                return;
            }
        }
        if (q_up) {
            if (!down_quantized && !gm::quantize_q8_1_musa(e->gr_lo_, dst_lo_q8, e->hc_lr_, n, e->st_))
                original_quantize(e->gr_lo_, dst_lo_q8, e->hc_lr_, n, e->st_);
            lo_xq_buf = dst_lo_q8;
        }
    } else {
        if (w.down_inject.p) {
            e->lin(w.down_inject, e->gr_xn_, e->gr_lo_inj_, n, q_first ? e->q8_ : nullptr);
            q4_gr_split_silu_quant(e->gr_lo_inj_, e->gr_lo_, lo_xq_buf, out_inj, e->hc_lr_, e->hc_, n, e->st_);
        } else {
            e->lin(w.down, e->gr_xn_, e->gr_lo_, n, q_first ? e->q8_ : nullptr);
            if (w.inject.p && out_inj)
                e->lin(w.inject, e->gr_xn_, out_inj, n, (q_first && needs_q8(w.inject)) ? e->q8_ : nullptr);
            q4_gr_silu_quant(e->gr_lo_, lo_xq_buf, e->hc_lr_, e->hc_, n, e->st_);
        }
    }

    if (w.up.p && w.up.scale == 1.0f) {
        if (q_up && lo_xq_buf &&
            gm::q4_gr_up_nofence((int) w.up.type, w.up.p, lo_xq_buf, e->gr_xn_,
                                 out_mixed, out_xq, e->n_embd_, e->hc_, e->hc_lr_, n, e->st_)) {
            return;
        }
        if (q4_gr_up_gate_mean_quant((int) w.up.type, w.up.p, lo_xq_buf, e->gr_lo_, e->gr_xn_,
                                     out_mixed, nullptr, nullptr,
                                     e->n_embd_, e->hc_, e->hc_lr_, n, e->st_)) {
            if (out_xq && e->n_embd_ % 32 == 0 && !gm::quantize_q8_1_musa(out_mixed, out_xq, e->n_embd_, n, e->st_))
                original_quantize(out_mixed, out_xq, e->n_embd_, n, e->st_);
            return;
        }
    }
    e->lin(w.up, e->gr_lo_, e->gr_gate_, n, lo_xq_buf);
    q4_gr_gate_mean_quant(e->gr_xn_, e->gr_gate_, out_mixed, out_xq, e->n_embd_, e->hc_, n, e->st_);
}

bool q4_gr_should_skip_out_xq(Qwen4* e, const Qwen4::GrWeights& w, float* out_mixed, void* out_xq, int n) noexcept {
    if (!out_xq || (e->n_embd_ % 32) != 0 || n >= 32 || out_mixed != e->xn_) return false;
    auto is_imma_ptr = [](const void* p) noexcept -> bool {
        return p && (gm::imma_lookup_u8(p) != nullptr || gm::imma_lookup_u4_dense(p) != nullptr);
    };
    // Wave L2A: Cover final MTP head collapse (d_hc_head_ -> output.weight) so blk.40 skips dead Q8_1 quant!
    if (&w == &e->d_hc_head_) {
        return is_imma_ptr(e->output_.p);
    }
    auto check_layer = [&](int il) noexcept -> int {
        const auto& B = e->blocks_[size_t(il)];
        if (&B.hc_attn == &w) {
            if (B.gdn) {
                return ((!B.wqkv_gate.p || is_imma_ptr(B.wqkv_gate.p)) &&
                        (!B.wqkv.p || is_imma_ptr(B.wqkv.p)) &&
                        (!B.wz.p || is_imma_ptr(B.wz.p)) &&
                        (!B.beta_alpha.p || is_imma_ptr(B.beta_alpha.p)) &&
                        (!B.alpha.p || is_imma_ptr(B.alpha.p)) &&
                        (!B.beta.p || is_imma_ptr(B.beta.p))) ? 1 : 0;
            }
            return ((!B.wq.p || is_imma_ptr(B.wq.p)) &&
                    (!B.wk.p || is_imma_ptr(B.wk.p)) &&
                    (!B.wv.p || is_imma_ptr(B.wv.p)) &&
                    (!B.idx_q_proj.p || is_imma_ptr(B.idx_q_proj.p)) &&
                    (!B.idx_k_proj.p || is_imma_ptr(B.idx_k_proj.p))) ? 1 : 0;
        }
        if (&B.hc_ffn == &w && il < int(e->layers_.size())) {
            const auto& L = e->layers_[size_t(il)];
            return ((!L.gate_inp.p || is_imma_ptr(L.gate_inp.p)) &&
                    (!L.sh_gate.p || is_imma_ptr(L.sh_gate.p)) &&
                    (!L.sh_up.p || is_imma_ptr(L.sh_up.p)) &&
                    (!L.sh_down.p || is_imma_ptr(L.sh_down.p)) &&
                    (gm::imma_lookup_u4_experts(e, il) != nullptr)) ? 1 : 0;
        }
        return -1;
    };
    const int il_lo = std::max(0, e->lo_);
    const int il_hi = std::min<int>(int(e->blocks_.size()), e->hi_);
    for (int il = il_lo; il < il_hi; ++il) {
        const int r = check_layer(il);
        if (r >= 0) return r != 0;
    }
    // Wave L2A: Also cover blk.40 (il == e->n_layer_) for MTP draft_step (eliminates 2 more dead quantize_q8_1!).
    if (e->draft_ && e->n_layer_ >= 0 && e->n_layer_ < int(e->blocks_.size())) {
        const int r = check_layer(e->n_layer_);
        if (r >= 0) return r != 0;
    }
    return false;
}

bool q4_gr_make_desc(const Dev& d, gm::ImmaGrMatDesc* out) noexcept {
    if (!d.p || !out) return false;
    if (const auto* u4 = gm::imma_lookup_u4_dense(d.p)) {
        if (u4->asym_group != 0) return false;
        out->base = u4->base;
        out->scales_off = u4->scales_off;
        out->wsums_off = u4->wsums_off;
        out->n_in = u4->n_in;
        out->n_out = u4->n_out;
        out->n_out_padded = (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out;
        out->is_u4 = true;
        out->out_scale = d.scale;
        out->smooth_off = u4->smooth_off;
        return true;
    }
    if (const auto* u8 = gm::imma_lookup_u8(d.p)) {
        out->base = u8->base;
        out->scales_off = u8->scales_off;
        out->wsums_off = u8->wsums_off;
        out->n_in = u8->n_in;
        out->n_out = u8->n_out;
        out->n_out_padded = (u8->n_out_padded > 0) ? u8->n_out_padded : u8->n_out;
        out->is_u4 = false;
        out->out_scale = d.scale;
        out->smooth_off = 0u;
        return true;
    }
    return false;
}

// Wave X22-C: Fail-closed toggle for Single-Launch 2-Half GR on rows in [9..16].
// Default ON ("1", "", or unset); "0" falls back to Wave X19-B 2-chunk 8+(n-8); invalid values abort.
static inline bool musa_gr_r16_single_launch_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_R16_SINGLE_LAUNCH");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_R16_SINGLE_LAUNCH='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave F3: 3-launch end-to-end fused Hyper-Connection GR (q4_gr_norm_compact_musa ->
// k4_seg_partial -> finish_up_gate_mean), eliminating BOTH 81x fast_quant_compact_u8(8192)
// AND 81x imma_gr_down_k4_finish_silu_quant_kernel (-162 Graph nodes!).
bool q4_gr_try_seg_fused(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,
                         const float* block_out, const float* prev_inj,
                         float* out_mixed, void* out_xq, float* out_inj,
                         int n, bool write_prev) {
    if (!e || n < 1 || n >= 32 || e->n_embd_ != 2048 || e->hc_ != 4 ||
        e->hc_lr_ < 16 || e->hc_lr_ > 256 || !e->gr_xn_ || !out_mixed || !w.norm.p) {
        return false;
    }
    const bool fused_inj = (w.down_inject.p != nullptr);
    const Dev& d_down = fused_inj ? w.down_inject : w.down;
    const auto* u4_down_asym = d_down.p ? gm::imma_lookup_u4_dense(d_down.p) : nullptr;
    const auto* u4_up_asym = w.up.p ? gm::imma_lookup_u4_dense(w.up.p) : nullptr;
    const bool has_asym_any =
        (u4_down_asym && u4_down_asym->asym_group != 0) ||
        (u4_up_asym && u4_up_asym->asym_group != 0);
    if (has_asym_any) {
        const bool both_asym =
            u4_down_asym && u4_up_asym &&
            u4_down_asym->asym_group != 0 && u4_up_asym->asym_group != 0 &&
            (fused_inj || !w.inject.p);
        size_t ds_bytes = 0;
        void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
        const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
        if (both_asym && ds && n >= 1 && n <= 16 && e->gr_lo_) {
            auto to_asym_desc = [](const gm::ImmaU4DenseMeta* m, float sc) noexcept -> gm::ImmaGrAsymDesc {
                const gm::ImmaGrAsymLayout lay = gm::imma_gr_asym_layout(m->n_in, m->n_out, m->asym_group);
                return gm::imma_gr_asym_make_desc(m->base, lay, sc);
            };
            const gm::ImmaGrAsymDesc ad_down = to_asym_desc(u4_down_asym, d_down.scale);
            const gm::ImmaGrAsymDesc ad_up = to_asym_desc(u4_up_asym, w.up.scale);
            const bool fuse_pending_combine_asym =
                !write_prev && g_pending_moe_combine.valid &&
                g_pending_moe_combine.r == r_io && g_pending_moe_combine.rows == n &&
                g_pending_moe_combine.n_embd == e->n_embd_ && g_pending_moe_combine.hc == e->hc_ &&
                g_pending_moe_combine.stream == e->st_;
            const int n_embd = e->n_embd_;
            const int hc = e->hc_;
            const int hc_lr = e->hc_lr_;
            const auto pm = g_pending_moe_combine;
            if (fuse_pending_combine_asym) {
                g_pending_moe_combine = {};
            } else {
                flush_pending_moe_combine();
            }
            bool ok_asym = true;
            for (int r0 = 0; r0 < n; r0 += 8) {
                const int rn = std::min(8, n - r0);
                float* r_io_c = r_io + size_t(r0) * size_t(hc) * size_t(n_embd);
                float* gr_xn_c = e->gr_xn_ + size_t(r0) * size_t(hc) * size_t(n_embd);
                float* gr_lo_c = e->gr_lo_ + size_t(r0) * size_t(hc_lr);
                float* out_mixed_c = out_mixed + size_t(r0) * size_t(n_embd);
                float* out_inj_c = out_inj ? (out_inj + size_t(r0) * size_t(hc)) : nullptr;
                const float* block_out_c = (!fuse_pending_combine_asym && block_out) ? (block_out + size_t(r0) * size_t(n_embd)) : nullptr;
                const float* prev_inj_c = (!fuse_pending_combine_asym && prev_inj) ? (prev_inj + size_t(r0) * size_t(hc)) : nullptr;
                gm::ImmaGrFusedMoeCombine mc{};
                if (fuse_pending_combine_asym) {
                    mc = gm::ImmaGrFusedMoeCombine{
                        pm.fo ? (pm.fo + size_t(r0) * size_t(n_embd)) : nullptr,
                        pm.sg ? (pm.sg + size_t(r0)) : nullptr,
                        pm.d ? (pm.d + size_t(r0) * size_t(pm.n_used) * size_t(n_embd)) : nullptr,
                        pm.w ? (pm.w + size_t(r0) * size_t(pm.n_used)) : nullptr,
                        pm.inject ? (pm.inject + size_t(r0) * size_t(hc)) : nullptr,
                        pm.n_used};
                }
                const bool chunk_ok = gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                    ad_down, ad_up, r_io_c, block_out_c, prev_inj_c, static_cast<const float*>(w.norm.p),
                    gr_xn_c, gr_lo_c, out_inj_c, out_mixed_c,
                    hc_lr, n_embd, hc, rn, e->rms_eps_, fuse_pending_combine_asym ? false : write_prev, fused_inj,
                    fuse_pending_combine_asym ? &mc : nullptr, ds, work_bytes, e->st_);
                if (!chunk_ok) {
                    if (r0 > 0) {
                        std::fprintf(stderr,
                                     "[herd-gr] FATAL: asym GR 2-chunk failed on chunk r0=%d rn=%d (n=%d)\n",
                                     r0, rn, n);
                        std::abort();
                    }
                    if (fuse_pending_combine_asym) g_pending_moe_combine = pm;
                    ok_asym = false;
                    break;
                }
            }
            if (ok_asym) {
                if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                    if (!gm::quantize_q8_1_musa(out_mixed, out_xq, e->n_embd_, n, e->st_))
                        original_quantize(out_mixed, out_xq, e->n_embd_, n, e->st_);
                }
                return true;
            }
        }
        // Explicitly return false for n >= 17 or fallback so asymmetric GR NEVER enters legacy seg_compact.
        flush_pending_moe_combine();
        return false;
    }
    gm::ImmaGrMatDesc wd{}, wu{};
    const bool has_down = fused_inj ? q4_gr_make_desc(w.down_inject, &wd)
                                    : (!w.inject.p && q4_gr_make_desc(w.down, &wd));
    if (!has_down || !q4_gr_make_desc(w.up, &wu)) return false;

    size_t ds_bytes = 0;
    void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
    const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
    gm::ImmaSegCompactX seg_cx{};
    if (!ds || !gm::imma_carve_seg_compact_x(ds, work_bytes, e->n_embd_, e->hc_, n, &seg_cx)) {
        return false;
    }
    void* part_ptr = static_cast<uint8_t*>(ds) + seg_cx.used_bytes;
    const size_t part_bytes = work_bytes - seg_cx.used_bytes;
    const int n_pad = (wd.n_out_padded > 0) ? wd.n_out_padded : wd.n_out;
    if (n_pad < wd.n_out || gm::imma_align16(size_t(n) * 4u * size_t(n_pad) * sizeof(float)) > part_bytes) {
        return false;
    }
    const bool fuse_pending_combine =
        !write_prev && g_pending_moe_combine.valid &&
        g_pending_moe_combine.r == r_io && g_pending_moe_combine.rows == n &&
        g_pending_moe_combine.n_embd == e->n_embd_ && g_pending_moe_combine.hc == e->hc_ &&
        g_pending_moe_combine.stream == e->st_;

    static const bool gr_singlepass_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SINGLEPASS_DOWN");
        if (!v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_SINGLEPASS_DOWN='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    static const bool gr_64cta_fuse_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_64CTA_FUSE");
        if (!v || !v[0] || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_64CTA_FUSE='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    // Wave H1b/c/d/J3 + Wave X8-C + Wave X10-A + Wave X19-B + Wave X22-C: Full-fused GR for rows in 1..16
    // (1..8 single pass; 9..16 single-launch 2-half fast path by default, with 2-chunk 8+(n-8) fallback).
    if (ds && n >= 1 && n <= 16 && e->n_embd_ == 2048 && e->hc_ == 4) {
        const int n_embd = e->n_embd_;
        const int hc = e->hc_;
        const int hc_lr = e->hc_lr_;
        const auto pm = g_pending_moe_combine;
        if (fuse_pending_combine) {
            g_pending_moe_combine = {};
        } else {
            flush_pending_moe_combine();
        }
        bool ok_u8 = false;
        if (n >= 9 && !gr_singlepass_on && !gr_64cta_fuse_on && musa_gr_r16_single_launch_enabled()) {
            const bool wp_all = fuse_pending_combine ? false : write_prev;
            const float* block_out_all = (!fuse_pending_combine && block_out) ? block_out : nullptr;
            const float* prev_inj_all = (!fuse_pending_combine && prev_inj) ? prev_inj : nullptr;
            gm::ImmaGrFusedMoeCombine mc_all{};
            if (fuse_pending_combine) {
                mc_all = gm::ImmaGrFusedMoeCombine{pm.fo, pm.sg, pm.d, pm.w, pm.inject, pm.n_used};
            }
            ok_u8 = gm::imma_gr_r16_single_launch_norm_down_and_up_gate_mean(
                wd, wu, r_io, block_out_all, prev_inj_all, static_cast<const float*>(w.norm.p),
                e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                hc_lr, n_embd, hc, n, e->rms_eps_, wp_all, fused_inj,
                fuse_pending_combine ? &mc_all : nullptr, ds, work_bytes, e->st_);
        }
        if (!ok_u8) {
            ok_u8 = true;
            for (int r0 = 0; r0 < n; r0 += 8) {
            const int rn = std::min(8, n - r0);
            float* r_io_c = r_io + size_t(r0) * size_t(hc) * size_t(n_embd);
            float* gr_xn_c = e->gr_xn_ + size_t(r0) * size_t(hc) * size_t(n_embd);
            float* gr_lo_c = e->gr_lo_ + size_t(r0) * size_t(hc_lr);
            float* out_mixed_c = out_mixed + size_t(r0) * size_t(n_embd);
            float* out_inj_c = out_inj ? (out_inj + size_t(r0) * size_t(hc)) : nullptr;
            const float* block_out_c = (!fuse_pending_combine && block_out) ? (block_out + size_t(r0) * size_t(n_embd)) : nullptr;
            const float* prev_inj_c = (!fuse_pending_combine && prev_inj) ? (prev_inj + size_t(r0) * size_t(hc)) : nullptr;
            gm::ImmaGrFusedMoeCombine mc{};
            if (fuse_pending_combine) {
                mc = gm::ImmaGrFusedMoeCombine{
                    pm.fo ? (pm.fo + size_t(r0) * size_t(n_embd)) : nullptr,
                    pm.sg ? (pm.sg + size_t(r0)) : nullptr,
                    pm.d ? (pm.d + size_t(r0) * size_t(pm.n_used) * size_t(n_embd)) : nullptr,
                    pm.w ? (pm.w + size_t(r0) * size_t(pm.n_used)) : nullptr,
                    pm.inject ? (pm.inject + size_t(r0) * size_t(hc)) : nullptr,
                    pm.n_used};
            }
            const bool wp_c = fuse_pending_combine ? false : write_prev;
            const gm::ImmaGrFusedMoeCombine* mc_p = fuse_pending_combine ? &mc : nullptr;
            const bool sp_ok = gr_singlepass_on && gm::imma_gr_singlepass_norm_down_and_up_gate_mean(
                wd, wu, r_io_c, block_out_c, prev_inj_c, static_cast<const float*>(w.norm.p),
                gr_xn_c, gr_lo_c, out_inj_c, out_mixed_c,
                hc_lr, n_embd, hc, rn, e->rms_eps_, wp_c, fused_inj,
                mc_p, ds, work_bytes, e->st_);
            const bool f64_ok = !sp_ok && gr_64cta_fuse_on && gm::imma_gr_64cta_fused_norm_down_and_up_gate_mean(
                wd, wu, r_io_c, block_out_c, prev_inj_c, static_cast<const float*>(w.norm.p),
                gr_xn_c, gr_lo_c, out_inj_c, out_mixed_c,
                hc_lr, n_embd, hc, rn, e->rms_eps_, wp_c, fused_inj,
                mc_p, ds, work_bytes, e->st_);
            const bool r8_imma_ok = !sp_ok && !f64_ok && rn >= 2 && rn <= 8 && !wd.is_u4 && !wu.is_u4 &&
                gm::imma_gr_r8_imma_norm_down_and_up_gate_mean(
                    wd, wu, r_io_c, block_out_c, prev_inj_c, static_cast<const float*>(w.norm.p),
                    gr_xn_c, gr_lo_c, out_inj_c, out_mixed_c,
                    hc_lr, n_embd, hc, rn, e->rms_eps_, wp_c, fused_inj,
                    mc_p, ds, work_bytes, e->st_);
            const bool chunk_ok = sp_ok || f64_ok || r8_imma_ok || gm::imma_gr_fused_norm_down_and_up_gate_mean(
                wd, wu, r_io_c, block_out_c, prev_inj_c, static_cast<const float*>(w.norm.p),
                gr_xn_c, gr_lo_c, out_inj_c, out_mixed_c,
                hc_lr, n_embd, hc, rn, e->rms_eps_, wp_c, fused_inj,
                mc_p, ds, work_bytes, e->st_);
            if (!chunk_ok) {
                if (r0 > 0) {
                    std::fprintf(stderr,
                                 "[herd-gr] FATAL: U8 GR 2-chunk failed on chunk r0=%d rn=%d (n=%d)\n",
                                 r0, rn, n);
                    std::abort();
                }
                if (fuse_pending_combine) g_pending_moe_combine = pm;
                ok_u8 = false;
                break;
            }
            }
        }
        if (ok_u8) {
            if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                if (!gm::quantize_q8_1_musa(out_mixed, out_xq, e->n_embd_, n, e->st_))
                    original_quantize(out_mixed, out_xq, e->n_embd_, n, e->st_);
            }
            return true;
        }
    }

    const uint16_t* wd_smooth =
        (wd.smooth_off != 0u) ? reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(wd.base) + wd.smooth_off)
                              : nullptr;
    if (fuse_pending_combine) {
        const auto pm = g_pending_moe_combine;
        g_pending_moe_combine = {};
        if (!gm::q4_moe_combine_gr_norm_compact_musa(
                r_io, pm.fo, pm.sg, pm.d, pm.w, pm.inject, static_cast<const float*>(w.norm.p),
                e->gr_xn_, seg_cx.seg_u32, seg_cx.seg_scales, seg_cx.seg_sums,
                e->n_embd_, pm.n_used, e->hc_, n, e->rms_eps_, e->st_, wd_smooth)) {
            g_pending_moe_combine = pm;
            flush_pending_moe_combine();
            return false;
        }
    } else {
        flush_pending_moe_combine();
        if (!gm::q4_gr_norm_compact_musa(r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
                                         e->gr_xn_, seg_cx.seg_u32, seg_cx.seg_scales, seg_cx.seg_sums,
                                         e->n_embd_, e->hc_, n, e->rms_eps_, write_prev, e->st_, wd_smooth)) {
            return false;
        }
    }
    if (!gm::imma_gr_down_k4_seg_and_up_gate_mean(wd, wu, seg_cx, e->gr_xn_, e->gr_lo_, out_inj,
                                                  out_mixed, e->hc_lr_, e->n_embd_, e->hc_,
                                                  fused_inj, part_ptr, part_bytes, e->st_)) {
        return false;
    }
    if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
        if (!gm::quantize_q8_1_musa(out_mixed, out_xq, e->n_embd_, n, e->st_))
            original_quantize(out_mixed, out_xq, e->n_embd_, n, e->st_);
    }
    return true;
}

void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in,
                     float* out_mixed, void* out_xq, float* out_inj, int n) {
    flush_pending_eh_concat();
    g_moe_xn_cache = {};
    invalidate_attn_xn_cache();
    g_deferred_shared = {};
    g_moe_combine_already_done = {};
    if (q4_gr_try_seg_fused(e, w, const_cast<float*>(r_in), nullptr, nullptr,
                            out_mixed, out_xq, out_inj, n, false)) {
        arm_attn_xn_cache(e, out_mixed, n);
        return;
    }
    flush_pending_moe_combine();
    constexpr int kMmqStageRows = 32;
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != ggml_f32 && d.type != ggml_bf16 &&
               !gm::imma_lookup_u8(d.p) && !gm::imma_lookup_u4_dense(d.p) &&
               !(e->mmq_ && n >= kMmqStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (e->n_embd_ % 32 == 0);
    if (!gm::q4_gr_norm_musa(const_cast<float*>(r_in), nullptr, nullptr, static_cast<const float*>(w.norm.p),
                             e->gr_xn_, q_first ? e->q8_ : nullptr, e->n_embd_, e->hc_, n, e->rms_eps_, false, e->st_)) {
        original_q4_gr_read(e, w, r_in, out_mixed, out_xq, out_inj, n);
        arm_attn_xn_cache(e, out_mixed, n);
        return;
    }
    q4_gr_finish(e, w, q_first, out_mixed, out_xq, out_inj, n);
    arm_attn_xn_cache(e, out_mixed, n);
}

void q4_gr_read_after_write_musa(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,
                                 const float* block_out, const float* prev_inj,
                                 float* out_mixed, void* out_xq, float* out_inj, int n) {
    flush_pending_eh_concat();
    g_moe_xn_cache = {};
    invalidate_attn_xn_cache();
    g_deferred_shared = {};
    g_moe_combine_already_done = {};
    flush_pending_moe_combine();
    // Wave CDM-10B: Symmetric TP+EP=2 AllReduce #1 (Attention/GDN row-parallel output ao_).
    if (e && block_out && n >= 1) {
        if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
            if (!gm::sym_tp2_allreduce_f32_inplace(tp2_eng->rank, const_cast<float*>(block_out),
                                                   n, e->n_embd_, e->st_)) {
                throw std::runtime_error("q4_gr_read_after_write_musa: sym_tp2_allreduce_f32_inplace failed");
            }
        }
    }
    if (q4_gr_try_seg_fused(e, w, r_io, block_out, prev_inj,
                            out_mixed, out_xq, out_inj, n, true)) {
        arm_attn_xn_cache(e, out_mixed, n);
        return;
    }
    constexpr int kMmqStageRows = 32;
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != ggml_f32 && d.type != ggml_bf16 &&
               !gm::imma_lookup_u8(d.p) && !gm::imma_lookup_u4_dense(d.p) &&
               !(e->mmq_ && n >= kMmqStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (e->n_embd_ % 32 == 0);
    if (!gm::q4_gr_norm_musa(r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p), e->gr_xn_,
                             q_first ? e->q8_ : nullptr, e->n_embd_, e->hc_, n, e->rms_eps_, true, e->st_)) {
        original_q4_gr_read_after_write(e, w, r_io, block_out, prev_inj, out_mixed, out_xq, out_inj, n);
        arm_attn_xn_cache(e, out_mixed, n);
        return;
    }
    q4_gr_finish(e, w, q_first, out_mixed, out_xq, out_inj, n);
    arm_attn_xn_cache(e, out_mixed, n);
}

void q4_mul_sigmoid_q8_1_seam(const float* att, const float* qg, void* q8,
                              int head_dim, int n_head, int rows, void* stream) {
    if (g_allow_defer_mulsig && head_dim == 256 && (n_head == 16 || n_head == 8) &&
        rows >= 1 && rows <= 31 && att && qg && q8 && stream &&
        (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) == 0u)) {
        flush_pending_mulsig();
        g_pending_mulsig = {att, qg, q8, head_dim, n_head, rows, stream, true};
        return;
    }
    flush_pending_mulsig();
    if (gm::q4_mul_sigmoid_q8_1_musa(att, qg, q8, head_dim, n_head, rows, stream)) return;
    original_q4_mul_sigmoid_q8_1(att, qg, q8, head_dim, n_head, rows, stream);
}

void q4_mtp_eh_concat_seam(const float* e, const float* h,
                           const float* w_enorm, const float* w_hnorm,
                           float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {
    flush_pending_eh_concat();
    if (g_allow_defer_mulsig && n_embd == 2048 && hc >= 1 && rows >= 1 && rows * hc <= 32 &&
        e && h && w_enorm && w_hnorm && eh_in && stream) {
        g_pending_eh_concat = {e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream, true};
        return;
    }
    original_q4_mtp_eh_concat(e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream);
}

void q4_moe_combine_gr_write_seam(float* r, const float* fo, const float* sg, const float* d,
                                  const float* w, const float* down_scale, const int32_t* ids,
                                  const float* inject, float* tap_out, int64_t tap_stride,
                                  int n_embd, int n_used, int hc, int rows, void* stream) {
    // Wave CDM-10B: Symmetric TP+EP=2 AllReduce #2 (single-kernel fused MoE combine skipping ids<0
    // to prevent 0*NaN + shared gate + zero-host BAR2 AllReduce + GR residual write).
    if (const auto* tp2_eng = gm::sym_tp2_lookup_stream(stream)) {
        g_moe_combine_already_done = {};
        flush_pending_moe_combine();
        if (!down_scale &&
            gm::sym_tp2_moe_combine_allreduce_gr_write(tp2_eng->rank, r, fo, sg, d, w, ids, inject,
                                                       tap_out, tap_stride, n_embd, n_used, hc,
                                                       rows, stream)) {
            return;
        }
        throw std::runtime_error("q4_moe_combine_gr_write_seam: sym_tp2_moe_combine_allreduce_gr_write failed");
    }
    // The warp-local DOWN path has already committed the residual.
    if (g_moe_combine_already_done.valid) {
        const auto done = g_moe_combine_already_done;
        g_moe_combine_already_done = {};
        if (!tap_out && !down_scale && done.r == r && done.rows == rows && done.stream == stream) {
            return;
        }
    }
    if (g_allow_defer_moe_combine && !tap_out && !down_scale &&
        n_embd == 2048 && hc == 4 && n_used == 8 && rows >= 1 && rows <= 31 &&
        r && fo && sg && d && w && inject && stream) {
        flush_pending_moe_combine();
        g_pending_moe_combine = {r, fo, sg, d, w, inject, n_embd, n_used, hc, rows, stream, true};
        return;
    }
    flush_pending_moe_combine();
    if (gm::q4_moe_combine_gr_write_musa(r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride,
                                         n_embd, n_used, hc, rows, stream)) return;
    original_q4_moe_combine_gr_write(r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride,
                                     n_embd, n_used, hc, rows, stream);
}

bool q4_lin_mixed(Qwen4* e, const Dev* const* ws, float* const* ys, int count, int n) {
    flush_pending_eh_concat();
    if (e && ws && ys && count >= 2 && count <= 8) {
        for (int i = 0; i < count; ++i) {
            if (ws[i] && ws[i]->p && gm::tp2_lookup_dense(ws[i]->p)) {
                return false;
            }
        }
        const gm::ImmaU4DenseMeta* u4s[8]{};
        const gm::ImmaU8Meta* u8s[8]{};
        float oscales[8]{};
        bool any_imma = false, all_imma = true, all_u8 = true;
        for (int i = 0; i < count; ++i) {
            u4s[i] = (ws[i] && ws[i]->p) ? gm::imma_lookup_u4_dense(ws[i]->p) : nullptr;
            u8s[i] = (ws[i] && ws[i]->p) ? gm::imma_lookup_u8(ws[i]->p) : nullptr;
            oscales[i] = ws[i] ? ws[i]->scale : 1.0f;
            if (u4s[i] || u8s[i]) any_imma = true;
            else all_imma = false;
            if (!u8s[i]) all_u8 = false;
        }
        if (any_imma) {
            if (all_imma && ws[0]) {
                const int n_in = ws[0]->n_in;
                bool ok_m = (n_in > 0);
                bool any_smooth = false;
                for (int i = 0; i < count && ok_m; ++i) {
                    if (!ys[i] || ws[i]->n_in != n_in) ok_m = false;
                    if (u4s[i] && u4s[i]->smooth_off != 0u) any_smooth = true;
                }
                static const bool mixed_r4_on = [] {
                    const char* v = std::getenv("HERD_MUSA_MIXED_R4");
                    return !(v && v[0] == '0');
                }();
                static const bool mixed_r8_on = [] {
                    const char* v = std::getenv("HERD_MUSA_MIXED_R8");
                    return !(v && v[0] == '0');
                }();
                const int max_inline_rows = mixed_r8_on ? 8 : (mixed_r4_on ? 4 : 2);
                if (ok_m && !any_smooth && n >= 1 && n <= max_inline_rows && n_in == 2048 && count >= 2 && count <= 5 && e->xn_) {
                    // Wave F3/F5.1/J2 + Wave M9-D: 1-launch heterogeneous U4+U8 mixed decode with inline 8 KiB/row FP32 quant
                    // (0 LMEM, <= 3 KiB 4-Pass K-Quarter for R=4 via M9-A2!). Guarded by !any_smooth & HERD_MUSA_MIXED_R4.
                    gm::ImmaGrMatDesc mats[5]{};
                    for (int i = 0; i < count; ++i) {
                        if (u4s[i]) {
                            mats[i] = {u4s[i]->base, u4s[i]->scales_off, u4s[i]->wsums_off,
                                       u4s[i]->n_in, u4s[i]->n_out,
                                       (u4s[i]->n_out_padded > 0) ? u4s[i]->n_out_padded : u4s[i]->n_out,
                                       !u4s[i]->is_u3, oscales[i], u4s[i]->is_u3};
                        } else {
                            mats[i] = {u8s[i]->base, u8s[i]->scales_off, u8s[i]->wsums_off,
                                       u8s[i]->n_in, u8s[i]->n_out,
                                       (u8s[i]->n_out_padded > 0) ? u8s[i]->n_out_padded : u8s[i]->n_out,
                                       false, oscales[i], false};
                        }
                    }
                    static const int mixed_preq_min = []() noexcept -> int {
                        const char* v = std::getenv("HERD_MUSA_MIXED_PREQ_MIN_ROWS");
                        if (v && v[0]) return std::atoi(v);
                        return 2;
                    }();
                    if (n >= mixed_preq_min && n <= 8) {
                        size_t ds_bytes = 0;
                        void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                        const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                        gm::ImmaCompactX cx{};
                        bool have_cx = lookup_or_populate_attn_xn_cache(e, e->xn_, nullptr, n_in, n, ds, ds_bytes,
                                                                        /*allow_populate=*/true, &cx);
                        if (!have_cx && ds) {
                            have_cx = gm::imma_quant_compact_u8(e->xn_, nullptr, n_in, n, ds, work_bytes, e->st_, &cx);
                        }
                        if (have_cx && gm::imma_mixed_u4u8_decode_prequant(mats, ys, count, cx, e->st_)) {
                            return true;
                        }
                    }
                    if (gm::imma_mixed_u4u8_decode(mats, ys, count, e->xn_, n, e->st_)) {
                        return true;
                    }
                }
                if (ok_m && n >= 1 && n < 32 && e->xn_) {
                    // Wave F + Wave L5: Unified U4+U8 mixed decode sharing ONE compact FP32 X quantization
                    // via g_attn_xn_cache when armed for this layer's e->xn_ (zero redundant quant!).
                    size_t ds_bytes = 0;
                    void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                    const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                    gm::ImmaCompactX cx{};
                    bool have_cx = (!any_smooth) &&
                                   lookup_or_populate_attn_xn_cache(e, e->xn_, nullptr, n_in, n, ds, ds_bytes,
                                                                    /*allow_populate=*/true, &cx);
                    if (!have_cx && ds) {
                        have_cx = gm::imma_quant_compact_u8(e->xn_, nullptr, n_in, n, ds, work_bytes, e->st_, &cx);
                    }
                    if (have_cx) {
                        bool ok_all = true;
                        for (int i = 0; i < count && ok_all; ++i) {
                            if (u4s[i]) ok_all = gm::imma_u4_dense_decode_prequant(*u4s[i], cx, ys[i], e->st_, oscales[i]);
                            else ok_all = gm::imma_u8_decode_prequant(*u8s[i], cx, ys[i], e->st_, oscales[i]);
                        }
                        if (ok_all) return true;
                    }
                } else if (ok_m && all_u8 && n >= 32 && e->xn_ && e->mqx_ &&
                           !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                    const size_t per_row = gm::imma_u8_x_scratch_bytes(n_in, 64) / 64u + 64u;
                    const int cap_rows = int(std::min<size_t>(size_t(n), e->mqx_bytes_ / std::max<size_t>(per_row, 1u)));
                    const int step = std::max(64, (cap_rows / 64) * 64);
                    if (step > 0 && gm::imma_u8_x_scratch_bytes(n_in, std::min(n, step)) <= e->mqx_bytes_) {
                        for (int r0 = 0; r0 < n; r0 += step) {
                            const int m = std::min(step, n - r0);
                            float* ys_off[8]{};
                            for (int i = 0; i < count; ++i) ys_off[i] = ys[i] + size_t(r0) * size_t(ws[i]->n_out);
                            gm::imma_u8_prefill_multi(u8s, ys_off, count,
                                                      e->xn_ + size_t(r0) * size_t(n_in), m,
                                                      e->mqx_, e->mqx_bytes_, e->st_, oscales);
                        }
                        return true;
                    }
                }
            }
            return false;
        }
    }
    // On MTT S80 (mp_21, warpSize=128, l2CacheSize=0), fuse 2..8 heterogeneous Q8_0/K-quant
    // projections for n=1..8 into ONE 128-lane launch (eliminating both 1-row/CTA upstream
    // native_mmvq_mixed/many x re-reads at n=1 and multi-launch splits at n>=2).
    if (e && e->xq_ && n >= 1 && n <= 8 && count >= 2 && count <= 8 &&
        ws && ys && ws[0] && ws[0]->p && native_mmvq_multi_exact()) {
        const int n_in = ws[0]->n_in;
        gm::MixedSpec spec{};
        spec.count = count;
        bool ok = (n_in > 0);
        for (int i = 0; i < count && ok; ++i) {
            const Dev* w = ws[i];
            if (!w || !w->p || !ys[i] || w->scale != 1.0f || w->n_in != n_in || w->n_out <= 0) {
                ok = false;
                break;
            }
            const int tp = int(w->type);
            if (tp == ggml_q8_0) {
                if ((n_in % 32) != 0 || native_q8_0_packed_lookup(w->p, nullptr, nullptr, nullptr, nullptr)) ok = false;
            } else if (tp == ggml_q4_K || tp == ggml_q5_K || tp == ggml_q6_K) {
                if ((n_in % 256) != 0) ok = false;
            } else {
                ok = false;
            }
            spec.types[i] = tp;
            spec.w[i] = w->p;
            spec.y[i] = ys[i];
            spec.n_out[i] = w->n_out;
        }
        if (ok && gm::mixed_typed(spec, e->xq_, n_in, n, e->st_)) return true;
    }
    return original_q4_lin_mixed(e, ws, ys, count, n);
}
#endif

#if defined(STRATA_USE_HIP)
bool routed_prefill(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                    const int32_t* bounds, int matrices, int max_rows, const int32_t* ids, float* y, int64_t ld,
                    void* stream, const int32_t* from, const int64_t* offsets) {
    const bool gate_up = k == 2048 && (n == 1024 || n == 512);
    const bool down = k == 512 && n == 2048;
    const bool iq3 = (type == 18 || type == 21) && (gate_up || down);
    const bool iq2 = (type == 17 || type == 22) && (gate_up || down);
    // RX 6800 (gfx1030) A/B verified bitwise-identical 1.09x-1.43x wins on dense K-quant backbone/shared/HC matrices.
    const bool kq_dense = (type == ggml_q4_K || type == ggml_q5_K || type == ggml_q6_K) &&
        matrices == 1 && k >= 256 && k % 256 == 0 &&
        ((n >= 2048 && max_rows >= 64) || (n >= 512 && max_rows >= 512));
    // These tiles keep the stock accumulation order without its LDS/VGPR pressure.
    if ((((iq3 || iq2) && bounds && max_rows > 16) || kq_dense) &&
        gemm_iq_i8_takes(type, k) &&
        gm::prefill_i8(type, w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) {
        trace_launch_hip(prompt_family(stream), 2, type, 0);
        return true;
    }
    return original_prefill(type, w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets);
}

#endif

void lin_raw(Engine* e, const Dev& w, const float* x, float* y, int rows, const void* xq,
             int rows_per_x, bool xq_is_half) {
#if defined(__MUSA_BUILD__)
    // Wave M10-S2C: Consume deferred q4_mtp_eh_concat directly into fused eh_concat + CompactX(4096) + U8 d_proj!
    if (g_pending_eh_concat.valid) {
        if (!xq_is_half && !xq && (rows_per_x == 0 || rows_per_x == w.n_out) &&
            g_pending_eh_concat.eh_in == x &&
            g_pending_eh_concat.rows * g_pending_eh_concat.hc == rows &&
            2 * g_pending_eh_concat.n_embd == w.n_in &&
            g_pending_eh_concat.stream == e->st_) {
            if (const auto* u8 = gm::imma_lookup_u8(w.p)) {
                const auto p = g_pending_eh_concat;
                g_pending_eh_concat = {};
                size_t ds_bytes = 0;
                void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                gm::ImmaCompactX cx{};
                if (ds &&
                    gm::imma_u8_eh_concat_compact_4096(p.e, p.h, p.w_enorm, p.w_hnorm,
                                                       p.n_embd, p.hc, p.rows, p.eps,
                                                       ds, work_bytes, e->st_, &cx) &&
                    gm::imma_u8_decode_prequant(*u8, cx, y, e->st_, w.scale)) {
                    if (y == e->xn_) invalidate_attn_xn_cache();
                    return;
                }
                g_pending_eh_concat = p;
            }
        }
        flush_pending_eh_concat();
    }
    // Wave X4-A: Consume zero-alloc PerHead128 U8 activation from GDN/QSA directly into
    // 256-CTA 0-shfl U4 `wo` decode. Unconditionally clears flag at top so stale flags never leak.
    if (g_pending_ph128.valid) {
        const auto p = g_pending_ph128;
        clear_pending_ph128();
        if (p.expected_x == x && p.stream == e->st_) {
            if (!e->opt_.dump && !xq_is_half && (rows_per_x == 0 || rows_per_x == w.n_out) &&
                p.q8 != nullptr && p.rows == rows && p.n_in == w.n_in) {
                if (const auto* u4 = gm::imma_lookup_u4_dense(w.p)) {
                    if ((u4->n_in == 2048 || u4->n_in == 4096) && u4->smooth_off == 0u &&
                        u4->asym_group == 0 && !u4->is_u3 && rows >= 1 && rows <= 16) {
                        const gm::ImmaPerHead128X px = gm::imma_ph128_view_from_q8(p.q8, u4->n_in, rows);
                        if (gm::imma_u4_dense_decode_perhead128(*u4, px, y, e->st_, w.scale)) {
                            if (y == e->xn_) invalidate_attn_xn_cache();
                            return;
                        }
                    }
                }
            }
            // Wave X41-D Poka-Yoke: upstream GDN/QSA skipped writing `e->att_` and handed off
            // PerHead128 activation in `p.q8`; silently falling back to stale `e->att_` corrupts output.
            std::fprintf(stderr,
                         "[herd-musa] FATAL: pending PerHead128 wo dispatch rejected "
                         "(rows=%d n_in=%d)\n",
                         rows, w.n_in);
            std::abort();
        }
    }
    // Wave G3 + Wave M10-S2A: Consume deferred QSA q4_mul_sigmoid_q8_1 directly inside
    // U4 (40 backbone layers) or U8 (blk.40) 64x512T SK4 inline-mulsig attn_output!
    if (g_pending_mulsig.valid) {
        if (!xq_is_half && (rows_per_x == 0 || rows_per_x == w.n_out) &&
            g_pending_mulsig.att == x && g_pending_mulsig.q8 == xq &&
            g_pending_mulsig.rows == rows && g_pending_mulsig.stream == e->st_) {
            if (const auto* u4 = gm::imma_lookup_u4_dense(w.p)) {
                const auto p = g_pending_mulsig;
                g_pending_mulsig = {};
                size_t ds_bytes = 0;
                void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                if (gm::imma_u4_dense_decode_mulsig(*u4, p.att, p.qg, y, rows, e->st_, w.scale, ds, work_bytes)) {
                    return;
                }
                g_pending_mulsig = p;
            } else if (const auto* u8 = gm::imma_lookup_u8(w.p)) {
                const auto p = g_pending_mulsig;
                g_pending_mulsig = {};
                size_t ds_bytes = 0;
                void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                if (gm::imma_u8_dense_decode_mulsig(*u8, p.att, p.qg, y, rows, e->st_, w.scale, ds, work_bytes)) {
                    return;
                }
                g_pending_mulsig = p;
            }
        }
        flush_pending_mulsig();
    }
#endif
    if (xq_is_half) {
        original_lin(e, w, x, y, rows, xq, rows_per_x, xq_is_half);
        return;
    }
#if defined(__MUSA_BUILD__)
    if (const auto* tp2w = gm::tp2_lookup_dense(w.p)) {
        if (rows_per_x == 0 || rows_per_x == w.n_out) {
            void* sc = nullptr;
            size_t sc_bytes = 0;
            if (rows >= 32 && e->mqx_ && !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                sc = e->mqx_;
                sc_bytes = e->mqx_bytes_;
            } else {
                sc = gm::imma_lookup_decode_scratch(e, &sc_bytes);
            }
            if (sc && gm::tp2_dense_forward(*tp2w, x, y, rows, w.scale, sc, sc_bytes, e->st_)) {
                return;
            }
        }
    }
    if (const auto* u4 = gm::imma_lookup_u4_dense(w.p)) {
        if (rows_per_x == 0 || rows_per_x == w.n_out) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
            // Only treat xq as authoritative when xq != e->xq_ (e.g., e->q8_ from mul_sigmoid);
            // when x == e->xn_ && xq == e->xq_, or Qwen4 GDN ssm_out (x == q4->gated_ && xq == e->q8_,
            // where GDN already wrote exact gated RMSNorm FP32 into gated_), FP32 is strictly higher
            // precision (skips double-quant) and unlocks the 31.46 us FP32-inline 32x512T SK2 kernel!
            auto* q4_lin_e = dynamic_cast<Qwen4*>(e);
            const bool is_gdn_gated = (q4_lin_e && x && x == q4_lin_e->gated_ && xq == e->q8_);
            const void* imma_xq = ((x && x == e->xn_ && xq == e->xq_) || is_gdn_gated) ? nullptr : xq;
            if (rows >= 1 && rows < 32) {
                gm::ImmaU4DenseMeta u4_view = *u4;
                if (w.n_out > 0 && w.n_out < u4_view.n_out) {
                    const int pad = gm::imma_pad64(w.n_out);
                    if (pad <= (u4_view.n_out_padded > 0 ? u4_view.n_out_padded : u4_view.n_out)) {
                        u4_view.n_out = w.n_out;
                        u4_view.n_out_padded = pad;
                    }
                }
                if (ds && u4_view.smooth_off == 0u && u4_view.asym_group == 0 && !u4_view.is_u3 && x && x == e->xn_) {
                    gm::ImmaCompactX cached_cx{};
                    if (lookup_or_populate_attn_xn_cache(e, x, imma_xq, u4_view.n_in, rows, ds, ds_bytes,
                                                         /*allow_populate=*/(rows >= 2), &cached_cx)) {
                        if (gm::imma_u4_dense_decode_prequant(u4_view, cached_cx, y, e->st_, w.scale)) {
                            if (y == e->xn_) invalidate_attn_xn_cache();
                            return;
                        }
                    }
                }
                if (ds && gm::imma_u4_dense_decode(u4_view, x, y, rows, e->st_, ds, work_bytes, imma_xq, w.scale)) {
                    if (y == e->xn_) invalidate_attn_xn_cache();
                    return;
                }
            } else if (rows >= 32) {
                invalidate_attn_xn_cache();
                if (e->mqx_ && !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                    const size_t per_row = gm::imma_u4_x_per256_bytes(w.n_in, 64) / 64u + 64u;
                    const int cap_rows = int(std::min<size_t>(size_t(rows), e->mqx_bytes_ / std::max<size_t>(per_row, 1u)));
                    const int step = std::max(64, (cap_rows / 64) * 64);
                    if (step > 0 && gm::imma_u4_x_per256_bytes(w.n_in, std::min(rows, step)) <= e->mqx_bytes_) {
                        for (int r0 = 0; r0 < rows; r0 += step) {
                            const int m = std::min(step, rows - r0);
                            gm::imma_u4_dense_prefill(*u4, x + size_t(r0) * size_t(w.n_in),
                                                      y + size_t(r0) * size_t(w.n_out),
                                                      m, e->mqx_, e->mqx_bytes_, e->st_, w.scale);
                        }
                        return;
                    }
                }
                if (ds) {
                    for (int r0 = 0; r0 < rows; r0 += 24) {
                        const int m = std::min(24, rows - r0);
                        gm::imma_u4_dense_decode(*u4, x + size_t(r0) * size_t(w.n_in),
                                                 y + size_t(r0) * size_t(w.n_out),
                                                 m, e->st_, ds, work_bytes, nullptr, w.scale);
                    }
                    return;
                }
            }
        }
    }
    if (const auto* imma = gm::imma_lookup_u8(w.p)) {
        if (rows_per_x == 0 || rows_per_x == w.n_out) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
            const void* imma_xq = (x && x == e->xn_ && xq == e->xq_) ? nullptr : xq;
            if (rows >= 1 && rows < 32) {
                // Wave F3: In Qwen4-35B-A3B, L.gate_inp is F32 while B.sh_gate_inp is BF16, so upstream
                // Qwen4::fuse_sh_gate() returns false and calls lin(L.gate_inp, xn_, rl_, n) directly.
                // Intercept here to fuse Router + sh_gate_inp into 1 launch AND populate isolated top-128 KiB
                // g_moe_xn_cache so moe_shared & moe_card reuse CompactX(xn_) with ZERO redundant quant!
                if (x && x == e->xn_ && y == e->rl_ && ds && ds_bytes >= kMoeXnCacheBytes + (size_t(128) << 10)) {
                    if (auto* q4 = dynamic_cast<Qwen4*>(e)) {
                        const int il_lo = std::max(0, q4->lo_);
                        const int hi_cap = (q4->draft_ && q4->hi_ == q4->n_layer_) ? (q4->n_layer_ + 1) : q4->hi_;
                        const int il_hi = std::min<int>(int(q4->layers_.size()), hi_cap);
                        for (int il = il_lo; il < il_hi; ++il) {
                            if (q4->layers_[size_t(il)].gate_inp.p == w.p && il < int(q4->blocks_.size())) {
                                const Dev& shg = q4->blocks_[size_t(il)].sh_gate_inp;
                                if (shg.p && shg.n_out == 1 && shg.n_in == w.n_in && shg.scale == 1.0f &&
                                    (shg.type == ggml_bf16 || shg.type == ggml_f32) && q4->sg_) {
                                    void* xn_slot = static_cast<uint8_t*>(ds) + (ds_bytes - kMoeXnCacheBytes);
                                    gm::ImmaCompactX cx{};
                                    // Wave K (Black Magic 3): Co-launch 32-CTA Router + sh_gate + U4 Shared_GU
                                    // for rows == 1. Default OFF based on 2x MTT S80 A/B (+0.64 ms/step due to
                                    // branch divergence / 512T register pressure vs split kernels); opt-in via =1.
                                    static const bool router_shgu_on = [] {
                                        const char* v = std::getenv("HERD_MUSA_ROUTER_SHGU");
                                        return v && v[0] == '1';
                                    }();
                                    if (router_shgu_on && rows == 1 && q4->n_embd_ == 2048 &&
                                        q4->n_ff_shexp_ == 512 && q4->g_ &&
                                        ((reinterpret_cast<uintptr_t>(q4->g_) & 15u) == 0u) &&
                                        q4->all_cached() && !q4->bell_ && !q4->card_far_ && !q4->opt_.dump &&
                                        !gm::tp2_is_ready() && !gm::sym_ep2_is_ready()) {
                                        const Layer& L = q4->layers_[size_t(il)];
                                        const auto* g_u4 = gm::imma_lookup_u4_dense(L.sh_gate.p);
                                        const auto* u_u4 = gm::imma_lookup_u4_dense(L.sh_up.p);
                                        const auto* d_u4 = gm::imma_lookup_u4_dense(L.sh_down.p);
                                        if (g_u4 && u_u4 && d_u4 && !g_u4->is_u3 && !u_u4->is_u3 && !d_u4->is_u3 &&
                                            g_u4->n_in == 2048 && g_u4->n_out == 512 &&
                                            u_u4->n_in == 2048 && u_u4->n_out == 512 &&
                                            d_u4->n_in == 512 && d_u4->n_out == 2048) {
                                            gm::ImmaRouterSharedGuDesc sh_desc{
                                                g_u4->base, g_u4->scales_off, g_u4->wsums_off,
                                                u_u4->base, u_u4->scales_off, u_u4->wsums_off,
                                                q4->g_, q4->clamp_shexp_[size_t(il)],
                                                L.sh_gate.scale, L.sh_up.scale,
                                                imma_moe_slot_bar_in_scratch(ds, ds_bytes)};
                                            if (gm::imma_u8_router_shgate_shgu_r1(
                                                    *imma, shg.p, shg.type == ggml_bf16, sh_desc,
                                                    x, y, q4->sg_, xn_slot, kMoeXnCacheBytes - kMoeSlotBarBytes,
                                                    e->st_, w.scale, &cx)) {
                                                g_moe_xn_cache = {e, e->xn_, rows, cx, true, il, -1, nullptr};
                                                g_moe_xn_cache.sh_gu_done_layer = il;
                                                g_moe_xn_cache.sh_h_buf = q4->g_;
                                                invalidate_attn_xn_cache();
                                                return;
                                            }
                                        }
                                    }
                                    if (gm::imma_u8_router_and_shgate(*imma, shg.p, shg.type == ggml_bf16,
                                            x, y, q4->sg_, rows, xn_slot, kMoeXnCacheBytes - kMoeSlotBarBytes,
                                            e->st_, w.scale, &cx)) {
                                        g_moe_xn_cache = {e, e->xn_, rows, cx, true, il, -1, nullptr};
                                        invalidate_attn_xn_cache();
                                        return;
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                if (ds && x && x == e->xn_) {
                    gm::ImmaCompactX cached_cx{};
                    if (lookup_or_populate_attn_xn_cache(e, x, imma_xq, imma->n_in, rows, ds, ds_bytes,
                                                         /*allow_populate=*/(rows >= 2), &cached_cx)) {
                        if (gm::imma_u8_decode_prequant(*imma, cached_cx, y, e->st_, w.scale)) {
                            if (y == e->xn_) invalidate_attn_xn_cache();
                            return;
                        }
                    }
                }
                if (ds && gm::imma_u8_decode(*imma, x, y, rows, e->st_, ds, work_bytes,
                                             nullptr, nullptr, imma_xq, w.scale, 1.0f)) {
                    if (y == e->xn_) invalidate_attn_xn_cache();
                    return;
                }
            } else if (rows >= 32) {
                invalidate_attn_xn_cache();
                if (e->mqx_ && !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                    const size_t per_row = gm::imma_u8_x_scratch_bytes(w.n_in, 64) / 64u + 64u;
                    const int cap_rows = int(std::min<size_t>(size_t(rows), e->mqx_bytes_ / std::max<size_t>(per_row, 1u)));
                    const int step = std::max(64, (cap_rows / 64) * 64);
                    if (step > 0 && gm::imma_u8_x_scratch_bytes(w.n_in, std::min(rows, step)) <= e->mqx_bytes_) {
                        for (int r0 = 0; r0 < rows; r0 += step) {
                            const int m = std::min(step, rows - r0);
                            gm::imma_u8_prefill(*imma, x + size_t(r0) * size_t(w.n_in),
                                                y + size_t(r0) * size_t(w.n_out),
                                                m, e->mqx_, e->mqx_bytes_, e->st_, w.scale);
                        }
                        return;
                    }
                }
                if (ds) {
                    for (int r0 = 0; r0 < rows; r0 += 24) {
                        const int m = std::min(24, rows - r0);
                        gm::imma_u8_decode(*imma, x + size_t(r0) * size_t(w.n_in),
                                           y + size_t(r0) * size_t(w.n_out), m, e->st_,
                                           ds, work_bytes, nullptr, nullptr, nullptr, w.scale, 1.0f);
                    }
                    return;
                }
            }
        }
    }
#endif
#if defined(STRATA_USE_HIP)
    // Use the prompt's planar INT8 buffer, not the decode Q8_1 image.
    const bool shape = (w.n_in == 2048 || w.n_in == 4096) && w.n_out > 0 && w.n_out % 64 == 0;
    if (w.type == ggml_q8_0 && shape && rows >= 512 && rows <= 65535 * 64 &&
        e->mmq_ && !e->prompt_lent_ && !e->work_lent_ && Mmq::int8(w.type, w.n_in)) {
        Mmq::quantize(x, nullptr, e->mqx_, w.type, w.n_in, w.n_in, rows, e->st_);
        gm::prefill_i8(w.type, w.p, 0, w.n_out, w.n_in, e->mqx_, rows, nullptr, 1, rows, nullptr, y, w.n_out, e->st_);
        return;
    }
#endif
    // Below kStageRows, the upstream path would prepare these same Q8_1
    // bytes and split the projection into an 8-row call and a remainder.
    // On CUDA, upstream native_mmvq already uses exact s26ts reduction for K-quants;
    // on HIP and MUSA (where upstream b=32 wastes 75% of 128-lane warps), route to 128-thread batched_kquant.
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const bool kquant = (w.type == ggml_q4_K || w.type == ggml_q5_K || w.type == ggml_q6_K) &&
                        w.scale == 1.0f && (rows_per_x == 0 || rows_per_x == w.n_out) &&
#if defined(__MUSA_BUILD__)
                        rows >= 1 && rows <= gm::max_rows &&
#else
                        rows >= 2 && rows <= gm::max_rows &&
#endif
                        native_mmvq_multi_exact() &&
                        gm::kquant_supported(w.type, w.n_in, w.n_out, rows);
#else
    constexpr bool kquant = false;
#endif
#if defined(__MUSA_BUILD__)
    const bool q8_fast = w.type == ggml_q8_0 && w.scale == 1.0f &&
                         (rows_per_x == 0 || rows_per_x == w.n_out) &&
                         dense_ok(w.p, w.n_in, w.n_out, rows);
    if (!kquant && !q8_fast) {
#else
    if (!kquant && (w.type != ggml_q8_0 || rows <= 8 || !dense_ok(w.p, w.n_in, w.n_out, rows))) {
#endif
        original_lin(e, w, x, y, rows, xq, rows_per_x, xq_is_half);
        return;
    }
    if (!xq) {
        native_quantize_q8_1(x, e->q8_, w.n_in * rows, 1, e->st_);
        xq = e->q8_;
    }
    gm::dense_typed(w.type, w.p, xq, y, w.n_in, w.n_out, rows, e->st_);
}

void lin_pair(Engine* e, const Dev& a, const Dev& b, const float* x, float* ya, float* yb, int rows, const void* xq) {
#if defined(__MUSA_BUILD__)
    flush_pending_eh_concat();
    if (gm::tp2_lookup_dense(a.p) || gm::tp2_lookup_dense(b.p)) {
        e->lin(a, x, ya, rows, xq);
        e->lin(b, x, yb, rows, xq);
        return;
    }
    {
        const auto* u4a = gm::imma_lookup_u4_dense(a.p);
        const auto* u4b = gm::imma_lookup_u4_dense(b.p);
        const auto* ia = gm::imma_lookup_u8(a.p);
        const auto* ib = gm::imma_lookup_u8(b.p);
        // Wave F2: 1-launch fused U8 Router (ffn_gate_inp) + BF16/F32 Shared Gate (sh_gate_inp, n_out=1).
        // Quantizes FP32 xn ONCE into the isolated top 128 KiB xn_slot so downstream moe_shared &
        // moe_card reuse it with ZERO redundant quantization and ZERO slow gemv_kernel<unsigned short>!
        if (ia && !u4b && !ib && b.p && b.n_out == 1 && b.scale == 1.0f &&
            (b.type == ggml_bf16 || b.type == ggml_f32) && a.n_in == b.n_in &&
            rows >= 1 && rows < 32 && x && ya && yb && e->st_) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            if (ds && ds_bytes >= (size_t(256) << 10)) {
                const bool cache_xn = (x == e->xn_) && (ds_bytes >= kMoeXnCacheBytes + (size_t(128) << 10));
                void* q_buf = cache_xn ? static_cast<void*>(static_cast<uint8_t*>(ds) + (ds_bytes - kMoeXnCacheBytes))
                                       : ds;
                const size_t q_bytes = cache_xn ? (kMoeXnCacheBytes - kMoeSlotBarBytes) : imma_work_scratch_bytes(ds_bytes);
                gm::ImmaCompactX cx{};
                if (gm::imma_u8_router_and_shgate(*ia, b.p, b.type == ggml_bf16, x, ya, yb,
                                                  rows, q_buf, q_bytes, e->st_, a.scale, &cx)) {
                    if (cache_xn) {
                        g_moe_xn_cache = {e, e->xn_, rows, cx, true};
                        invalidate_attn_xn_cache();
                    }
                    return;
                }
            }
        }
        if (u4a || u4b || ia || ib) {
            if ((u4a || ia) && (u4b || ib) && a.n_in == b.n_in && ya && yb && e->st_) {
                const auto first = reinterpret_cast<uintptr_t>(ya), second = reinterpret_cast<uintptr_t>(yb);
                const auto bytes = size_t(first <= second ? a.n_out : b.n_out) * size_t(rows) * sizeof(float);
                const bool disjoint = (first <= second ? second - first : first - second) >= bytes;
                if (disjoint && rows >= 1 && rows < 32) {
                    const void* imma_xq = (x && x == e->xn_ && xq == e->xq_) ? nullptr : xq;
                    // Wave L2A (P1-3): Coalesce 2-matrix n_in==2048 pairs (e.g., GPU0 L1 PLE key+value: 3 -> 1 launch!)
                    // directly into 1-launch inline-quant imma_mixed_u4u8_decode (160x256T, 0 LMEM!).
                    if (rows <= 2 && a.n_in == 2048 && x && !imma_xq) {
                        auto make_desc = [](const gm::ImmaU4DenseMeta* u4, const gm::ImmaU8Meta* u8,
                                            float oscale) -> gm::ImmaGrMatDesc {
                            if (u4) {
                                return {u4->base, u4->scales_off, u4->wsums_off, u4->n_in, u4->n_out,
                                        (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out,
                                        !u4->is_u3, oscale, u4->is_u3, u4->smooth_off};
                            }
                            return {u8->base, u8->scales_off, u8->wsums_off, u8->n_in, u8->n_out,
                                    (u8->n_out_padded > 0) ? u8->n_out_padded : u8->n_out,
                                    false, oscale, false, 0u};
                        };
                        gm::ImmaGrMatDesc mats[2] = {make_desc(u4a, ia, a.scale), make_desc(u4b, ib, b.scale)};
                        float* ys[2] = {ya, yb};
                        if (gm::imma_mixed_u4u8_decode(mats, ys, 2, x, rows, e->st_)) return;
                    }
                    size_t ds_bytes = 0;
                    void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                    const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                    const bool any_smooth = (u4a && u4a->smooth_off != 0u) || (u4b && u4b->smooth_off != 0u);
                    gm::ImmaCompactX cx{};
                    bool have_cx = (!any_smooth && x && x == e->xn_) &&
                                   lookup_or_populate_attn_xn_cache(e, x, imma_xq, a.n_in, rows, ds, ds_bytes,
                                                                    /*allow_populate=*/true, &cx);
                    if (!have_cx && ds) {
                        have_cx = gm::imma_quant_compact_u8(x, imma_xq, a.n_in, rows, ds, work_bytes, e->st_, &cx);
                    }
                    if (have_cx) {
                        const bool ok1 = u4a ? gm::imma_u4_dense_decode_prequant(*u4a, cx, ya, e->st_, a.scale)
                                             : gm::imma_u8_decode_prequant(*ia, cx, ya, e->st_, a.scale);
                        const bool ok2 = u4b ? gm::imma_u4_dense_decode_prequant(*u4b, cx, yb, e->st_, b.scale)
                                             : gm::imma_u8_decode_prequant(*ib, cx, yb, e->st_, b.scale);
                        if (ya == e->xn_ || yb == e->xn_) invalidate_attn_xn_cache();
                        if (ok1 && ok2) return;
                    }
                } else if (disjoint && ia && ib && rows >= 32 && x && e->mqx_ &&
                           !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                    invalidate_attn_xn_cache();
                    const gm::ImmaU8Meta* metas[2] = {ia, ib};
                    const float oscales[2] = {a.scale, b.scale};
                    const size_t per_row = gm::imma_u8_x_scratch_bytes(a.n_in, 64) / 64u + 64u;
                    const int cap_rows = int(std::min<size_t>(size_t(rows), e->mqx_bytes_ / std::max<size_t>(per_row, 1u)));
                    const int step = std::max(64, (cap_rows / 64) * 64);
                    if (step > 0 && gm::imma_u8_x_scratch_bytes(a.n_in, std::min(rows, step)) <= e->mqx_bytes_) {
                        for (int r0 = 0; r0 < rows; r0 += step) {
                            const int m = std::min(step, rows - r0);
                            float* ys_off[2] = {
                                ya + size_t(r0) * size_t(a.n_out),
                                yb + size_t(r0) * size_t(b.n_out),
                            };
                            gm::imma_u8_prefill_multi(metas, ys_off, 2,
                                                      x + size_t(r0) * size_t(a.n_in), m,
                                                      e->mqx_, e->mqx_bytes_, e->st_, oscales);
                        }
                        return;
                    }
                }
            }
            e->lin(a, x, ya, rows, xq);
            e->lin(b, x, yb, rows, xq);
            return;
        }
    }
#endif
    // The audited callers provide Q8_1 for the common input. Keep the
    // original quantization and scaling paths for all other calls.
    static_assert(gm::max_rows == 16); // below the pinned upstream kStageRows (32)
    const bool same_q8 = a.type == ggml_q8_0 && b.type == ggml_q8_0 &&
#if defined(__MUSA_BUILD__)
        rows >= 1 &&
#else
        rows > 8 &&
#endif
        dense_ok(a.p, a.n_in, a.n_out, rows) && dense_ok(b.p, b.n_in, b.n_out, rows);
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const bool same_kq = (a.type == ggml_q4_K || a.type == ggml_q5_K || a.type == ggml_q6_K) &&
        a.type == b.type &&
#if defined(__MUSA_BUILD__)
        rows >= 1 &&
#else
        rows >= 2 &&
#endif
        native_mmvq_multi_exact() &&
        gm::kquant_supported(a.type, a.n_in, a.n_out, rows) &&
        gm::kquant_supported(b.type, b.n_in, b.n_out, rows);
#else
    constexpr bool same_kq = false;
#endif
    if (rows <= gm::max_rows && xq && ya && yb && e->st_ && a.n_in == b.n_in &&
        a.scale == 1.0f && b.scale == 1.0f && (same_q8 || same_kq) &&
        a.n_out <= std::numeric_limits<int>::max() - b.n_out) {
        const auto first = reinterpret_cast<uintptr_t>(ya), second = reinterpret_cast<uintptr_t>(yb);
        const auto bytes = size_t(first <= second ? a.n_out : b.n_out) * rows * sizeof(float);
        if ((first <= second ? second - first : first - second) >= bytes) {
            gm::dense_typed(a.type, a.p, xq, ya, a.n_in, a.n_out, rows, e->st_, b.p, yb, b.n_out);
            return;
        }
    }
    original_lin_pair(e, a, b, x, ya, yb, rows, xq);
}

#if defined(__MUSA_BUILD__)
void (*original_sym_step3)(Engine*, const int*, const int32_t*, int) = nullptr;
void (*original_sym_step4)(Engine*, const int*, const int32_t*, int, const int32_t*) = nullptr;
void (*original_sym_draft_many)(Engine*, const int*, const int32_t*, int, int32_t*) = nullptr;
void (*original_sym_keep_step)(Engine*, const int*) = nullptr;
void (*original_sym_eval)(Engine*, const int32_t*, int, bool) = nullptr;
bool (*original_sym_read)(Engine*, const int32_t*, int, const Engine::Mark*, int,
                          const std::function<bool(int, int)>*, const Engine::CoRead*, int) = nullptr;
void (*original_sym_window)(Engine*, const int32_t*, int) = nullptr;
int32_t (*original_sym_draft)(Engine*, int32_t, int, float*) = nullptr;
void (*original_q4_draft_step)(Qwen4*, int32_t, int) = nullptr;
void (*original_q4_draft_rows)(Qwen4*, const int32_t*, int, int) = nullptr;
int (*original_most_likely)(const float*, int) = nullptr;

// Wave L5: Single-stream MTP fast_picks — audited main.cpp Session::generate ABI
// (verified via CUDA & S80 objdump: Session::follow @ 0xc28, Session::reads_logits @ 0xc38).
struct SymSamplingAbi {
    float temperature, top_p, min_p;
    int top_k, penalty_last_n;
    float penalty_repeat, penalty_freq, penalty_present;
    unsigned long long seed;
};

struct SymGenResultAbi {
    int64_t produced, resume, read, gave_way, guessed, guessed_right;
    double prompt_ms, decode_ms;
    const char* finish;
};

struct SymOnceOnTokenAbi {
    void* a;
    void* b;
    void* c;
};
struct SymOnceOnProgressAbi {};

using SymGenerateServeFn = SymGenResultAbi (*)(
    void*, const std::vector<int32_t>&, const void*, int32_t, int64_t, int64_t,
    const SymSamplingAbi&, const std::atomic<bool>&, void*, void*,
    const std::function<bool(int64_t)>*, bool);
using SymGenerateOnceFn = SymGenResultAbi (*)(
    void*, const std::vector<int32_t>&, const void*, int32_t, int64_t, int64_t,
    const SymSamplingAbi&, const std::atomic<bool>&, SymOnceOnTokenAbi, SymOnceOnProgressAbi,
    const std::function<bool(int64_t)>*, bool);

constexpr char kSymGenerateServeSymbol[] =
    "_ZN12_GLOBAL__N_17Session8generateIZNS_L5serveERS0_EUliE1_ZNS_L5serveES2_EUllldbE_EENS0_6ResultERKSt6vectorIiSaIiEERKNS_8PicturesEillRKNS_8SamplingERKSt6atomicIbET_T0_PKSt8functionIFblEEb";
constexpr char kSymGenerateOnceSymbol[] =
    "_ZN12_GLOBAL__N_17Session8generateIZNS_L4onceERS0_RKSt6vectorIiSaIiEERKNS_8PicturesEixRKNS_8SamplingEiEUliE_ZNS_L4onceES2_S7_SA_ixSD_iEUllldbE_EENS0_6ResultES7_SA_illSD_RKSt6atomicIbET_T0_PKSt8functionIFblEEb";
constexpr size_t kSymSessionFollowOffset = 0xc28;
constexpr size_t kSymSessionReadsLogitsOffset = 0xc38;

SymGenerateServeFn original_generate_serve = nullptr;
SymGenerateOnceFn original_generate_once = nullptr;

bool musa_mtp_fast_picks_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_FAST_PICKS");
        return !(v && v[0] == '0');
    }();
    return on;
}

// Wave L5 S80 hardware A/B: Pure MTP nl_ids reached 59.03 tok/s (16.94 ms) with =0 vs 58.70 tok/s with =1
// (ungraphed async draft_rows overlaps cleanly with CPU pick without graph capture overhead).
// Keep opt-in (=1) for A/B reproduction while defaulting OFF for peak S80 throughput.
bool musa_draft_rows_graph_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_DRAFT_ROWS_GRAPH");
        return v && v[0] == '1';
    }();
    return on;
}

inline bool sym_sampling_is_greedy(const SymSamplingAbi& s) noexcept {
    return s.temperature <= 0.f &&
           (s.penalty_last_n == 0 ||
            (s.penalty_repeat == 1.f && s.penalty_freq == 0.f && s.penalty_present == 0.f));
}

struct SymFastPicksCtx {
    bool eligible = false;
    const float* base_ptr = nullptr;
    int vocab = 0;
    int valid_rows = 0;
    const Likeliest* picks_ptr = nullptr;
};

thread_local SymFastPicksCtx g_fast_picks{};

inline void sym_fast_picks_clear_window() noexcept {
    g_fast_picks.base_ptr = nullptr;
    g_fast_picks.vocab = 0;
    g_fast_picks.valid_rows = 0;
    g_fast_picks.picks_ptr = nullptr;
}

struct SymFastPicksGuard {
    bool prev_eligible;
    explicit SymFastPicksGuard(bool eligible) noexcept : prev_eligible(g_fast_picks.eligible) {
        g_fast_picks = {};
        g_fast_picks.eligible = eligible;
    }
    ~SymFastPicksGuard() noexcept {
        // Restore ONLY outer eligibility and ALWAYS clear window ticket so nested/re-entrant calls
        // can never resurrect stale picks from a clobbered h_picks_ buffer.
        g_fast_picks = {};
        g_fast_picks.eligible = prev_eligible;
    }
};

inline bool sym_session_fast_picks_eligible(const void* session_self, const SymSamplingAbi& s,
                                            bool prefill_only) noexcept {
    if (!musa_mtp_fast_picks_enabled() || !session_self || prefill_only || !sym_sampling_is_greedy(s)) {
        return false;
    }
    const auto* base = static_cast<const uint8_t*>(session_self);
    const void* follow_ptr = nullptr;
    bool reads_logits = false;
    std::memcpy(&follow_ptr, base + kSymSessionFollowOffset, sizeof(follow_ptr));
    std::memcpy(&reads_logits, base + kSymSessionReadsLogitsOffset, sizeof(reads_logits));
    return (follow_ptr == nullptr) && !reads_logits;
}

SymGenResultAbi musa_generate_serve(void* self, const std::vector<int32_t>& ids, const void* pictures,
                                    int32_t pad, int64_t turn_at, int64_t max_new,
                                    const SymSamplingAbi& s, const std::atomic<bool>& stop,
                                    void* on_token, void* on_progress,
                                    const std::function<bool(int64_t)>* between, bool prefill_only) {
    SymFastPicksGuard guard(sym_session_fast_picks_eligible(self, s, prefill_only));
    return original_generate_serve(self, ids, pictures, pad, turn_at, max_new, s, stop,
                                   on_token, on_progress, between, prefill_only);
}

SymGenResultAbi musa_generate_once(void* self, const std::vector<int32_t>& ids, const void* pictures,
                                   int32_t pad, int64_t turn_at, int64_t max_new,
                                   const SymSamplingAbi& s, const std::atomic<bool>& stop,
                                   SymOnceOnTokenAbi on_token, SymOnceOnProgressAbi on_progress,
                                   const std::function<bool(int64_t)>* between, bool prefill_only) {
    SymFastPicksGuard guard(sym_session_fast_picks_eligible(self, s, prefill_only));
    return original_generate_once(self, ids, pictures, pad, turn_at, max_new, s, stop,
                                  on_token, on_progress, between, prefill_only);
}

int musa_most_likely(const float* logits, int n) {
    if (g_fast_picks.valid_rows > 0 && g_fast_picks.base_ptr && g_fast_picks.picks_ptr &&
        logits && g_fast_picks.vocab > 0 && n == g_fast_picks.vocab) {
        const uintptr_t p_addr = reinterpret_cast<uintptr_t>(logits);
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(g_fast_picks.base_ptr);
        const size_t stride_bytes = size_t(g_fast_picks.vocab) * sizeof(float);
        const size_t total_bytes = size_t(g_fast_picks.valid_rows) * stride_bytes;
        if (p_addr >= base_addr) {
            const size_t byte_off = size_t(p_addr - base_addr);
            if (byte_off < total_bytes && (byte_off % stride_bytes) == 0u) {
                const int row = int(byte_off / stride_bytes);
                return g_fast_picks.picks_ptr[row].token;
            }
        }
    }
    return original_most_likely(logits, n);
}

bool musa_sym_pp_draft_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_SYM_PP_DRAFT");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool musa_draft_graph_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_DRAFT_GRAPH");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool musa_batch_mtp_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCH_MTP");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool musa_lmhead_fused_argmax_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_LMHEAD_FUSED_ARGMAX");
        return !(v && v[0] == '0');
    }();
    return on;
}

// Wave K (Road 1) + Wave M1B (O-22): DRY GPU1 tail logits & fused U3 argmax helper shared by sym_pp_launch_stage1 and sym_pp_window_stage1.
// Caller MUST run output_rows() + flush_pending_moe_combine() (+ optional MTP r_ -> hn_+dh copy) BEFORE calling this!
void sym_pp_gpu1_tail_logits(Engine* e1, int n, bool picks, bool eval_logits_dst, cudaStream_t st1,
                             int out_row_off = 0, bool split_lmhead = false) {
    const bool use_eval_buf = eval_logits_dst && n == 1 && out_row_off == 0;
    float* lg = use_eval_buf ? e1->logits_ : (e1->wlogits_ + size_t(out_row_off) * size_t(e1->n_vocab_));
    if (picks && e1->d_picks_ && e1->h_picks_) {
        size_t lds_b = 0;
        void* lds = gm::imma_lookup_decode_scratch(e1, &lds_b);
        const bool is_qwen4 = (dynamic_cast<Qwen4*>(e1) != nullptr); // Qwen4::finish_logits is a pure no-op
        const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
        if (split_lmhead && out_row_off == 0 && n >= 1 && n <= 4 &&
            musa_lmhead_fused_argmax_enabled() && is_qwen4 && !e1->opt_.dump &&
            out_u4 && out_u4->is_u3 && lds &&
            gm::sym_lmhead_run_gpu1(*out_u4, e1->xn_, n, e1->n_vocab_, e1->output_.scale,
                                    e1->d_picks_, lds, imma_work_scratch_bytes(lds_b), e1->st_)) {
            (void)cudaMemcpyAsync(e1->h_picks_, e1->d_picks_,
                                  size_t(n) * sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1);
            return;
        }
        // R3.6: If GPU0 was already armed for split_lmhead but GPU1 fell through, unlock GPU0 before falling back!
        if (split_lmhead) gm::sym_lmhead_abort_gpu0_wait(e1->st_);
        if (musa_lmhead_fused_argmax_enabled() && is_qwen4 && !e1->opt_.dump &&
            out_u4 && out_u4->is_u3 && lds &&
            gm::imma_u3_lmhead_argmax(*out_u4, e1->xn_, n, e1->d_picks_ + out_row_off,
                                      lds, imma_work_scratch_bytes(lds_b), e1->st_, e1->output_.scale)) {
            (void)cudaMemcpyAsync(e1->h_picks_ + out_row_off, e1->d_picks_ + out_row_off,
                                  size_t(n) * sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1);
            return;
        }
        e1->lin(e1->output_, e1->xn_, lg, n);
        e1->finish_logits(lg, n);
        if (!(lds && gm::likeliest_rows_musa(lg, e1->n_vocab_, n, e1->d_picks_ + out_row_off,
                                             lds, imma_work_scratch_bytes(lds_b), e1->st_))) {
            likeliest_rows(lg, e1->n_vocab_, n, e1->d_picks_ + out_row_off, e1->st_);
        }
        (void)cudaMemcpyAsync(e1->h_picks_ + out_row_off, e1->d_picks_ + out_row_off,
                              size_t(n) * sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1);
    } else {
        if (split_lmhead) gm::sym_lmhead_abort_gpu0_wait(e1->st_);
        e1->lin(e1->output_, e1->xn_, lg, n);
        e1->finish_logits(lg, n);
        float* h_dst = use_eval_buf ? e1->h_logits_ : (e1->h_wlogits_ + size_t(out_row_off) * size_t(e1->n_vocab_));
        (void)cudaMemcpyAsync(h_dst, lg, size_t(n) * size_t(e1->n_vocab_) * sizeof(float),
                              cudaMemcpyDeviceToHost, st1);
    }
}

// Wave K (Slice 5 MTP): Accelerated GPU1-local Qwen4::draft_step using on-card Contig64 U4 experts
// (replaces upstream non-Metal `const bool draft_card = false;` slow host/moe path!).
// Fails closed to original_q4_draft_step whenever any precondition is unmet.
void musa_q4_draft_step(Qwen4* e, int32_t token, int i) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!mtp_draft_on || !e || !e->all_cached() ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe || !e->hn_ ||
        e->bell_ || e->card_far_ || e->opt_.dump || e->card_rows() < e->n_used_ ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        original_q4_draft_step(e, token, i);
        return;
    }

    flush_pending_moe_combine();
    g_moe_combine_already_done = {};
    g_moe_xn_cache = {};
    g_deferred_shared = {};
    g_allow_defer_moe_combine = false;

    const int il = e->n_layer_;
    Layer& L = e->layers_[size_t(il)];
    auto& B = e->blocks_[size_t(il)];
    float* own = e->hn_ + e->hc_dim_;

    e->moe_left_ = false;
    e->moe_left_scale_ = nullptr;
    e->draft_input_q4(&token, e->pos_ + i, i == 0 ? e->hn_ : own, 1, /*synced_metal=*/false);
    e->block_attend(e->pos_ + i, 1);
    e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
    e->moe_router(L, 1);
    e->moe_shared(L, il, 1);
    e->tok_ = nullptr;
    const bool card_ok = e->moe_card(L, il, 1, false, -1, 0, false);
    if (!card_ok) {
        // Fail-closed: if moe_card declined, finish via upstream moe + moe_add.
        if (e->moe(L, il, 1)) e->moe_add(1);
    }
    // layer_tail() + flush_pending_moe_combine() consumes moe_left_ (q4_moe_combine_gr_write) into e->r_
    // strictly BEFORE copying finalized r_ -> own!
    e->layer_tail(L, il, 1);
    flush_pending_moe_combine();
    (void)cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float),
                          cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(e->st_));
    // Collapse 4 streams via nextn.hc_head_* then project via shared output.weight (honoring Engine::draft_rows()).
    e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
    Dev head = e->output_;
    head.n_out = e->draft_rows();
    e->lin(head, e->xn_, e->logits_, 1, e->xq_);
    e->finish_logits(e->logits_, 1);
}

struct SymGraphLruSlot {
    Engine* eng = nullptr;
    std::vector<int> key;
    void* exec = nullptr;
};

struct SymPpTelemetry {
    std::atomic<uint64_t> eval_hits{0};
    std::atomic<uint64_t> window_hits{0};
    std::atomic<uint64_t> step3_hits{0};
    std::atomic<uint64_t> bgen_beats{0};
    std::atomic<uint64_t> graph_rec[2]{{0}, {0}};
    std::atomic<uint64_t> graph_hit[2]{{0}, {0}};
    std::atomic<uint64_t> graph_evict[2]{{0}, {0}};
    std::atomic<uint64_t> graph_fail[2]{{0}, {0}};
    std::atomic<bool> atexit_reg{false};
};

SymPpTelemetry& sym_pp_tel() noexcept {
    static SymPpTelemetry t;
    return t;
}

void sym_pp_register_tel_dump() noexcept {
    auto& t = sym_pp_tel();
    if (t.atexit_reg.exchange(true, std::memory_order_acq_rel)) return;
    if (const char* dbg = std::getenv("HERD_DEBUG"); dbg && std::strcmp(dbg, "1") == 0) {
        std::atexit([]() noexcept {
            const auto& x = sym_pp_tel();
            std::fprintf(stderr,
                         "[herd-sym-pp] stats: eval=%llu window=%llu step3=%llu bgen_beats=%llu "
                         "gpu0(hit=%llu rec=%llu evict=%llu fail=%llu) "
                         "gpu1(hit=%llu rec=%llu evict=%llu fail=%llu)\n",
                         (unsigned long long)x.eval_hits.load(),
                         (unsigned long long)x.window_hits.load(),
                         (unsigned long long)x.step3_hits.load(),
                         (unsigned long long)x.bgen_beats.load(),
                         (unsigned long long)x.graph_hit[0].load(),
                         (unsigned long long)x.graph_rec[0].load(),
                         (unsigned long long)x.graph_evict[0].load(),
                         (unsigned long long)x.graph_fail[0].load(),
                         (unsigned long long)x.graph_hit[1].load(),
                         (unsigned long long)x.graph_rec[1].load(),
                         (unsigned long long)x.graph_evict[1].load(),
                         (unsigned long long)x.graph_fail[1].load());
        });
    }
}

int sym_pp_graph_cap() noexcept {
    static const int cap = [] {
        // Wave M1B/M4: Whole-Pass MUSA Graphs allocate substantial driver command-pool VRAM on mp_21
        // (~100-180 MiB per 340-node graph). Pair cap with sym_pp_graph_min_free_bytes() below so
        // multi-batch B=2/4/8 sweeps evict stale graphs BEFORE VRAM falls below prefill headroom!
        if (const char* v = std::getenv("HERD_MUSA_SYM_GRAPH_CAP")) {
            const int n = std::atoi(v);
            if (n >= 0 && n <= 64) return n;
        }
        return 24;
    }();
    return cap;
}

size_t sym_pp_graph_min_free_bytes() noexcept {
    static const size_t min_bytes = [] {
        if (const char* v = std::getenv("HERD_MUSA_GRAPH_MIN_FREE_MIB")) {
            const long mib = std::atol(v);
            if (mib >= 0 && mib <= 8192) return size_t(mib) << 20;
        }
        return size_t(768) << 20; // Keep >= 768 MiB headroom for prefill workspace & dynamic buffers
    }();
    return min_bytes;
}

std::vector<SymGraphLruSlot>& sym_graph_lru(int dev) noexcept {
    static std::vector<SymGraphLruSlot> lru[2];
    return lru[(dev != 0) ? 1 : 0];
}

// The map owns a recording. The LRU is an index, not a second owner: an
// external drop_recordings() can free an exec and the driver can reuse its address.
void sym_graph_retire(Engine* e, void*& owner) noexcept {
    const auto it = std::find(e->graphs_.begin(), e->graphs_.end(), owner);
    if (it == e->graphs_.end() || !e->rec_made_.count(owner) ||
        cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_)) != cudaSuccess ||
        cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(owner)) != cudaSuccess) {
        std::fprintf(stderr, "[herd-sym-pp] cannot retire graph on device %d\n", e->device_);
        std::abort();
    }
    e->rec_made_.erase(owner);
    e->graphs_.erase(it);
    owner = nullptr; // References to the map value survive reclamation.
}

// Capture or replay a whole-pass MUSA Graph on `e->st_` with LRU eviction
// and full Engine::graphs_/rec_made_ ownership so drop_recordings() and ~Engine() reclaim cleanly.
template <class Fn>
void sym_pp_exec_graph(Engine* e, const std::vector<int>& wkey, bool allow_graph, Fn&& work) {
    const int cap = sym_pp_graph_cap();
    if (!allow_graph || cap <= 0) {
        work();
        return;
    }
    const int dev = (e->device_ != 0) ? 1 : 0;
    auto& lru = sym_graph_lru(dev);
    void*& cached = e->step_passes_[wkey];
    auto launch = [&] {
        const auto rc = cudaGraphLaunch(static_cast<cudaGraphExec_t>(cached), static_cast<cudaStream_t>(e->st_));
        if (rc == cudaSuccess) return true;
        (void)cudaGetLastError();
        sym_pp_tel().graph_fail[dev].fetch_add(1, std::memory_order_relaxed);
        sym_graph_retire(e, cached);
        return false;
    };
    if (cached) {
        // Most passes recur within a few launches. Avoid moving the MRU entry.
        auto it = std::find_if(lru.rbegin(), lru.rend(), [&](const SymGraphLruSlot& s) {
            return s.eng == e && s.exec == cached && s.key == wkey;
        });
        if (!launch()) {
            if (it != lru.rend()) lru.erase(it.base() - 1);
            work();
            return;
        }
        sym_pp_tel().graph_hit[dev].fetch_add(1, std::memory_order_relaxed);
        if (it != lru.rend() && it != lru.rbegin()) std::rotate(it.base() - 1, it.base(), lru.end());
        return;
    }

    // Only a miss can add a new owner. Discard its engine's expired keys
    // before counting slots, including handles now live under another key.
    size_t active = 0;
    lru.erase(std::remove_if(lru.begin(), lru.end(), [&](const SymGraphLruSlot& s) {
        if (s.eng != e) return false;
        const auto it = e->step_passes_.find(s.key);
        if (it == e->step_passes_.end() || it->second != s.exec) return true;
        ++active;
        return false;
    }), lru.end());
    if (e->graphs_.size() > active) {
        if (cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_)) != cudaSuccess) {
            std::fprintf(stderr, "[herd-sym-pp] graph stream not drained before drop\n");
            std::abort();
        }
        ++e->rec_call_;
        e->drop_recordings();
        lru.erase(std::remove_if(lru.begin(), lru.end(), [e](const SymGraphLruSlot& s) {
            return s.eng == e;
        }), lru.end());
        active = 0;
    }
    auto evict = [&] {
        const auto it = std::find_if(lru.begin(), lru.end(), [e](const SymGraphLruSlot& s) { return s.eng == e; });
        sym_graph_retire(e, e->step_passes_.at(it->key));
        lru.erase(it);
        --active;
        sym_pp_tel().graph_evict[dev].fetch_add(1, std::memory_order_relaxed);
    };
    while (active >= size_t(cap)) evict();
    // Wave M4 VRAM headroom guard: proactively evict older cached graphs before capture/instantiate
    // if free VRAM drops below sym_pp_graph_min_free_bytes() (prevents driver graph pool OOM and
    // preserves prefill_workspace headroom across B=2/4/8 sweeps).
    const size_t min_free = sym_pp_graph_min_free_bytes();
    if (min_free > 0) {
        size_t f_now = 0, t_now = 0;
        while (active && cudaMemGetInfo(&f_now, &t_now) == cudaSuccess && f_now < min_free) evict();
        (void)cudaGetLastError();
        if (cudaMemGetInfo(&f_now, &t_now) == cudaSuccess && f_now < (size_t(256) << 20)) {
            work();
            return;
        }
        (void)cudaGetLastError();
    }

    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    if (gm::sym_ep2_is_ready()) gm::sym_ep2_sync_peer(1 - dev);
    const bool dbg_mem = (std::getenv("HERD_DEBUG") && std::strcmp(std::getenv("HERD_DEBUG"), "1") == 0);
    size_t f_pre = 0, t_tot = 0, f_end = 0, f_inst = 0;
    if (dbg_mem) (void)cudaMemGetInfo(&f_pre, &t_tot);
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        (void)cudaGetLastError();
        work();
        return;
    }
    e->recording_ = true;
    e->recorded_ = true;
    invalidate_attn_xn_cache();
    try {
        work();
    } catch (...) {
        invalidate_attn_xn_cache();
        e->recording_ = false;
        cudaGraph_t g_abort = nullptr;
        (void)cudaStreamEndCapture(st, &g_abort);
        if (g_abort) (void)cudaGraphDestroy(g_abort);
        (void)cudaGetLastError();
        throw;
    }
    invalidate_attn_xn_cache();
    e->recording_ = false;
    cudaGraph_t g = nullptr;
    const auto eerr = cudaStreamEndCapture(st, &g);
    if (dbg_mem) (void)cudaMemGetInfo(&f_end, &t_tot);
    if (eerr != cudaSuccess || !g) {
        (void)cudaGetLastError();
        if (g) (void)cudaGraphDestroy(g);
        sym_pp_tel().graph_fail[dev].fetch_add(1, std::memory_order_relaxed);
        work();
        return;
    }
    if (const char* aud = std::getenv("HERD_MUSA_AUDIT_LMEM"); aud && std::strcmp(aud, "1") == 0) {
        static std::atomic<int> audited[2]{{0}, {0}};
        if (audited[dev].fetch_add(1, std::memory_order_relaxed) == 0) {
            size_t nn = 0;
            (void)musaGraphGetNodes(g, nullptr, &nn);
            std::vector<musaGraphNode_t> nodes(nn);
            if (nn > 0) (void)musaGraphGetNodes(g, nodes.data(), &nn);
            struct Info { int cnt = 0; size_t lmem = 0; size_t smem = 0; int regs = 0; unsigned gx = 0, bx = 0; };
            std::map<const void*, Info> by_fn;
            int k_nodes = 0, other_nodes = 0;
            for (size_t i = 0; i < nn; ++i) {
                musaGraphNodeType ty{};
                if (musaGraphNodeGetType(nodes[i], &ty) != musaSuccess) continue;
                if (ty == musaGraphNodeTypeKernel) {
                    ++k_nodes;
                    musaKernelNodeParams kp{};
                    if (musaGraphKernelNodeGetParams(nodes[i], &kp) == musaSuccess && kp.func) {
                        auto& inf = by_fn[kp.func];
                        if (inf.cnt == 0) {
                            musaFuncAttributes fa{};
                            if (musaFuncGetAttributes(&fa, kp.func) == musaSuccess) {
                                inf.lmem = fa.localSizeBytes;
                                inf.smem = fa.sharedSizeBytes;
                                inf.regs = fa.numRegs;
                            }
                            inf.gx = kp.gridDim.x * kp.gridDim.y * kp.gridDim.z;
                            inf.bx = kp.blockDim.x * kp.blockDim.y * kp.blockDim.z;
                        }
                        ++inf.cnt;
                    }
                } else {
                    ++other_nodes;
                }
            }
            size_t sum_lmem_bytes = 0;
            std::fprintf(stderr, "[herd-lmem-audit] dev=%d total_nodes=%zu (kernel=%d other=%d unique_fn=%zu)\n",
                         dev, nn, k_nodes, other_nodes, by_fn.size());
            for (const auto& [fn, inf] : by_fn) {
                if (inf.lmem > 0) {
                    sum_lmem_bytes += size_t(inf.cnt) * inf.lmem;
                    std::fprintf(stderr,
                                 "[herd-lmem-audit]   dev=%d func=%p cnt=%3d lmem=%5zu B smem=%5zu B regs=%3d grid=%u blk=%u\n",
                                 dev, fn, inf.cnt, inf.lmem, inf.smem, inf.regs, inf.gx, inf.bx);
                }
            }
            std::fprintf(stderr, "[herd-lmem-audit] dev=%d sum(cnt*lmem)=%zu B/thread\n", dev, sum_lmem_bytes);
            (void)cudaGetLastError();
        }
    }
    cudaGraphExec_t exec = nullptr;
    auto ierr = cudaGraphInstantiateWithFlags(&exec, g, 0);
    if ((ierr != cudaSuccess || !exec) && active) {
        (void)cudaGetLastError();
        // Evict remaining older graph(s) to free driver graph pool and retry once.
        while (active) evict();
        exec = nullptr;
        ierr = cudaGraphInstantiateWithFlags(&exec, g, 0);
    }
    if (dbg_mem) {
        (void)cudaMemGetInfo(&f_inst, &t_tot);
        std::fprintf(stderr, "[herd-sym-pp] graph dev=%d err=%d free_mib: pre=%zu end=%zu inst=%zu\n",
                     dev, int(ierr), f_pre >> 20, f_end >> 20, f_inst >> 20);
    }
    (void)cudaGraphDestroy(g);
    if (ierr != cudaSuccess || !exec) {
        (void)cudaGetLastError();
        sym_pp_tel().graph_fail[dev].fetch_add(1, std::memory_order_relaxed);
        work();
        return;
    }
    cached = exec;
    e->graphs_.push_back(exec);
    e->rec_made_[exec] = e->rec_call_;
    if (!launch()) {
        work();
        return;
    }
    lru.push_back(SymGraphLruSlot{e, wkey, exec});
    sym_pp_tel().graph_rec[dev].fetch_add(1, std::memory_order_relaxed);
}

bool sym_pp_can_take_pair(const Engine* e0, int n) noexcept {
    const auto fail_dbg = [&](const char* why) noexcept {
        if (const char* dbg = std::getenv("HERD_DEBUG"); dbg && std::strcmp(dbg, "1") == 0) {
            static std::atomic<int> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 6) {
                const Engine* e1 = e0 ? e0->next_.get() : nullptr;
                std::fprintf(stderr,
                             "[herd-sym-pp] can_take_pair FALSE (%s): n=%d split=%d dev0=%d dev1=%d ready=%d "
                             "rows=(%d,%d) cached=(%d/%d,%d/%d) bh=(%d,%d) tbr=(%d,%d) carry=(%d,%d) swap=(%d,%d) defer=(%d,%d)\n",
                             why, n, e0 ? int(e0->split_) : -1, e0 ? e0->device_ : -1, e1 ? e1->device_ : -1,
                             int(gm::sym_pp_is_ready()),
                             e0 ? e0->rows_ : -1, e1 ? e1->rows_ : -1,
                             e0 ? e0->cached_ : -1, e0 ? e0->n_moe_ * e0->n_expert_ : -1,
                             e1 ? e1->cached_ : -1, e1 ? e1->n_moe_ * e1->n_expert_ : -1,
                             e0 ? int(e0->batch_heads()) : -1, e1 ? int(e1->batch_heads()) : -1,
                             e0 ? int(e0->tail_by_rows()) : -1, e1 ? int(e1->tail_by_rows()) : -1,
                             e0 ? e0->carry_rows() : -1, e1 ? e1->carry_rows() : -1,
                             e0 ? e0->n_swap_ : -1, e1 ? e1->n_swap_ : -1,
                             e0 ? e0->opt_.defer_rank : -9, e1 ? e1->opt_.defer_rank : -9);
            }
        }
        return false;
    };
    if (!e0 || !e0->split_ || !e0->next_ || e0->device_ != 0) return fail_dbg("e0_chain");
    const Engine* e1 = e0->next_.get();
    if (!e1 || e1->next_ || e1->device_ != 1) return fail_dbg("e1_chain");
    if (!gm::sym_pp_enabled_by_env() || !gm::sym_pp_is_ready()) return fail_dbg("env_or_ready");
    if (n < 1 || n > 32 || n > e0->rows_ || n > e1->rows_) return fail_dbg("rows");
    // NOTE: Do NOT reject prompt_scratch_ here! Immediately after a prefill, prompt_scratch_ is still
    // true until sym_pp_launch_stage0/1 calls end_read() -> lend_prompt() -> use_scratch(false).
    if (e0->opt_.dump || e1->opt_.dump) return fail_dbg("dump");
    if (!e0->all_cached() || !e1->all_cached()) return fail_dbg("all_cached");
    if (!e0->batch_heads() || !e1->batch_heads() || e0->tail_by_rows() || e1->tail_by_rows()) return fail_dbg("heads_or_tail");
    if (e0->carry_rows() != 0 || e1->carry_rows() != 0) return fail_dbg("carry");
    if (e0->opt_.defer_rank >= 0 || e1->opt_.defer_rank >= 0) return fail_dbg("defer");
    sym_pp_register_tel_dump();
    return true;
}

// Launch GPU0 stage (layers [lo0, hi0)) asynchronously on e0->st_ + fork Direct DMA D2D to GPU1 inbox1[slot]!
// Returns false if context/state preconditions require fallback.
bool sym_pp_launch_stage0(Engine* e0, const int* seqs, const int32_t* tokens, int n,
                          int slot, int prev_slot_to_protect, bool allow_graph) {
    cudaSetDevice(0);
    e0->end_read();
    for (int i = 0; i < n; ++i) {
        if (seqs[i] < 0 || seqs[i] >= e0->sequences()) return false;
        const int64_t sp = (seqs[i] == e0->bound_) ? e0->pos_ : e0->seqs_[size_t(seqs[i])].pos;
        if (sp + 1 > e0->opt_.max_context)
            throw std::runtime_error("the context is full (" + std::to_string(e0->opt_.max_context) + " tokens)");
    }

    const int home = e0->bound_;
    struct RestoreBound {
        Engine& e;
        int h;
        ~RestoreBound() {
            if (e.bound_ != h) {
                try { e.hold(h); } catch (...) {}
            }
        }
    } rb{*e0, home};

    std::vector<int64_t> at(static_cast<size_t>(n));
    std::vector<Engine::Row> rows(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        e0->hold(seqs[i]);
        e0->cover(e0->pos_ + 1);
        at[size_t(i)] = e0->pos_;
        rows[size_t(i)] = {seqs[i], e0->pos_, nullptr};
    }

    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    float* h_r = gm::sym_pp_host_r(slot, size_t(n) * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, size_t(n) * 2u);
    if (!h_r || !h_at) return false;

    // Wait only until the previous use of this double-buffered host slot finished H2D (0 us in steady state).
    gm::sym_pp_wait_h2d_done(0, slot);

    const float scale = e0->embed_scale();
    for (int i = 0; i < n; ++i) {
        e0->hold(seqs[i]);
        float* r = h_r + size_t(i) * r_row;
        if (!e0->input(tokens[i], at[size_t(i)], r) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
        }
        for (int h = 1; h < e0->streams(); ++h) {
            std::memcpy(r + size_t(h) * e_row, r, e_row * sizeof(float));
        }
        h_at[2 * i] = at[size_t(i)];
        h_at[2 * i + 1] = e0->turn(at[size_t(i)]);
    }

    // Protect e0->r_ from being overwritten before previous beat's Direct DMA finished reading it (0 us in steady state).
    if (prev_slot_to_protect >= 0) {
        (void)gm::sym_pp_protect_r0(prev_slot_to_protect, e0->st_);
    }

    e0->moe_left_ = false;
    e0->moe_left_scale_ = nullptr;
    e0->bell_ = false;
    e0->bell_defer_ = false;
    e0->windowed_ = false;
    e0->snap_bits_ = 0;
    e0->tok_ = tokens;
    e0->reset_call();

    cudaStream_t st0 = static_cast<cudaStream_t>(e0->st_);
    const size_t r_bytes = size_t(n) * r_row * sizeof(float);
    if (cudaMemcpyAsync(e0->r_, h_r, r_bytes, cudaMemcpyHostToDevice, st0) != cudaSuccess ||
        cudaMemcpyAsync(e0->at_, h_at, size_t(n) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    const bool single_row = (n == 1);
    e0->rows_of_ = single_row ? nullptr : rows.data();
    e0->n_rows_of_ = single_row ? 0 : n;
    e0->begin_step(tokens, n);
    e0->rows_of_ = nullptr;
    gm::sym_pp_mark_h2d_done(0, slot, e0->st_);

    MusaDf2G0TapDesc g0_tap{};
    const bool g0_has_df2_tap = musa_df2_g0_tap_desc(e0, g0_tap) && n <= DFlash2Drafter::kMaxRows;

    bool whole_ok = allow_graph && e0->opt_.graphs && !e0->prompt_scratch_;
    for (int il = e0->lo_; il < e0->hi_ && whole_ok; ++il) {
        const Layer& L = e0->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e0->batched(L, n)));
    }
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(3 + n * (2 + (e0->hi_ - e0->lo_))));
        wkey.push_back(0x53594D00 | (g0_has_df2_tap ? 16 : 0)); // 'SYM\0' namespace avoids colliding with upstream step_passes_ keys
        wkey.push_back(n);
        const int64_t keep_pos = e0->pos_;
        for (int i = 0; i < n; ++i) {
            e0->pos_ = at[size_t(i)];
            wkey.push_back(seqs[i]);
            for (int il = e0->lo_; il < e0->hi_; ++il) wkey.push_back(e0->head_key(il, 1));
        }
        e0->pos_ = keep_pos;
    }

    const char* prof_env = std::getenv("HERD_MUSA_PROFILE_STAGE");
    const int prof_mode = (prof_env && prof_env[0] == '2') ? 2 : ((prof_env && prof_env[0] == '1') ? 1 : 0);
    static std::atomic<int> prof_cnt0[16]{};
    const int pslot0 = (n >= 0 && n < 16) ? n : 0;
    const bool do_prof = (prof_mode == 1 && prof_cnt0[0].fetch_add(1, std::memory_order_relaxed) == 5) ||
                         (prof_mode == 2 && (n == 1 || n == 2 || n == 4 || n == 8) &&
                          prof_cnt0[pslot0].fetch_add(1, std::memory_order_relaxed) == 8);
    if (do_prof) {
        cudaEvent_t ev[8];
        for (int k = 0; k < 8; ++k) cudaEventCreate(&ev[k]);
        double t_gdn = 0, t_qsa = 0, t_sh = 0, t_moe = 0, t_tail = 0;
        struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e0->whole_rec_, e0->whole_rec_};
        e0->whole_rec_ = true;
        e0->moe_left_ = false;
        e0->moe_left_scale_ = nullptr;
        cudaEventRecord(ev[6], st0);
        for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
            Layer& L = e0->layers_[size_t(il)];
            e0->rows_of_ = single_row ? nullptr : rows.data();
            e0->n_rows_of_ = single_row ? 0 : n;
            cudaEventRecord(ev[0], st0);
            e0->layer_head(L, il, n);
            e0->rows_of_ = nullptr;
            e0->n_rows_of_ = 0;
            cudaEventRecord(ev[1], st0);
            if (!L.moe) {
                cudaEventSynchronize(ev[1]);
                float dt = 0; cudaEventElapsedTime(&dt, ev[0], ev[1]);
                if ((il & 3) == 3) t_qsa += dt; else t_gdn += dt;
                continue;
            }
            e0->moe_shared(L, il, n);
            cudaEventRecord(ev[2], st0);
            e0->moe_card(L, il, n, false, -1, 0, false);
            cudaEventRecord(ev[3], st0);
            e0->layer_tail(L, il, n);
            cudaEventRecord(ev[4], st0);
            cudaEventSynchronize(ev[4]);
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            cudaEventElapsedTime(&d0, ev[0], ev[1]);
            cudaEventElapsedTime(&d1, ev[1], ev[2]);
            cudaEventElapsedTime(&d2, ev[2], ev[3]);
            cudaEventElapsedTime(&d3, ev[3], ev[4]);
            if ((il & 3) == 3) t_qsa += d0; else t_gdn += d0;
            t_sh += d1; t_moe += d2; t_tail += d3;
        }
        cudaEventRecord(ev[7], st0);
        cudaEventSynchronize(ev[7]);
        float t_all = 0; cudaEventElapsedTime(&t_all, ev[6], ev[7]);
        std::fprintf(stderr,
                     "[herd-prof] GPU0 (L%d..%d, n=%d): total=%.2f ms | 15xGDN=%.2f (%.2f/L) | 5xQSA=%.2f (%.2f/L) | "
                     "20xShared=%.2f (%.2f/L) | 20xRouted=%.2f (%.2f/L) | 20xTail=%.2f (%.2f/L)\n",
                     e0->lo_, e0->hi_ - 1, n, t_all, t_gdn, t_gdn / 15.0, t_qsa, t_qsa / 5.0,
                     t_sh, t_sh / 20.0, t_moe, t_moe / 20.0, t_tail, t_tail / 20.0);
        for (int k = 0; k < 8; ++k) cudaEventDestroy(ev[k]);
    } else
    sym_pp_exec_graph(e0, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e0->whole_rec_, e0->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        auto* q4_0 = dynamic_cast<Qwen4*>(e0);
        e0->whole_rec_ = true;
        e0->moe_left_ = false;
        e0->moe_left_scale_ = nullptr;
        for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
            Layer& L = e0->layers_[size_t(il)];
            e0->rows_of_ = single_row ? nullptr : rows.data();
            e0->n_rows_of_ = single_row ? 0 : n;
            e0->layer_head(L, il, n);
            // Match upstream engine.cpp:9867 (!tail_by_rows() -> clear rows_of_ immediately after layer_head)
            // so Qwen4::moe_sum_later(n) stays TRUE for multi-row B=4 (n=2) & B=8 (n=4) Tik-Tok beats,
            // unlocking SharedAppend + Deferred MoE Combine + zero moe_sum/mul_sigmoid (-200 Graph nodes!).
            e0->rows_of_ = nullptr;
            e0->n_rows_of_ = 0;
            if (!L.moe) continue;
            e0->moe_shared(L, il, n);
            const int nxt = e0->next_layer(il);
            const bool is_g0_tap = g0_has_df2_tap && musa_df2_g0_is_tap_layer(e0, il);
            g_allow_defer_moe_combine =
                (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                 !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !is_g0_tap && !q4_0->opt_.dump);
            e0->moe_card(L, il, n, false, -1, 0, false);
            e0->layer_tail(L, il, n);
            g_allow_defer_moe_combine = false;
        }
        flush_pending_moe_combine();
    });

    // Tell-Not-Ask 2-Engine Direct DMA D2D: GPU0 dma_st[0] pushes e0->r_ (+ optional GPU0 DF2 tap) + 4B flag to GPU1!
    const float* g0_tap_src = g0_has_df2_tap ? g0_tap.d_cur : nullptr;
    const size_t g0_tap_bytes = g0_has_df2_tap
        ? size_t(n) * size_t(g0_tap.g0_n_taps) * size_t(e0->n_embd_) * sizeof(float)
        : 0u;
    if (!gm::sym_pp_send_r_async(slot, e0->r_, r_bytes, e0->st_, nullptr, g0_tap_src, g0_tap_bytes)) return false;

    for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
        if (e0->layers_[size_t(il)].moe) e0->stats_.gpu_experts += int64_t(n) * int64_t(e0->n_used_);
    }
    for (int i = 0; i < n; ++i) {
        e0->hold(seqs[i]);
        e0->pos_ = at[size_t(i)] + 1;
        e0->ahead_pos_ = -1;
    }
    if (n == 1 && herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e0, seqs[0]);
    }
    e0->stats_.tokens += n;
    return true;
}

// Launch GPU1 stage (Late-WaitFlag + layers [lo1, hi1) + logits/likeliest_rows) asynchronously on e1->st_!
bool sym_pp_launch_stage1(Engine* e1, const int* seqs, const int32_t* tokens, int n,
                          int slot, bool picks, bool eval_logits_dst, bool allow_graph,
                          bool split_lmhead = false) {
    cudaSetDevice(1);
    e1->end_read();
    for (int i = 0; i < n; ++i) {
        if (seqs[i] < 0 || seqs[i] >= e1->sequences()) return false;
        const int64_t sp = (seqs[i] == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(seqs[i])].pos;
        if (sp + 1 > e1->opt_.max_context)
            throw std::runtime_error("the context is full (" + std::to_string(e1->opt_.max_context) + " tokens)");
    }

    const int home = e1->bound_;
    struct RestoreBound {
        Engine& e;
        int h;
        ~RestoreBound() {
            if (e.bound_ != h) {
                try { e.hold(h); } catch (...) {}
            }
        }
    } rb{*e1, home};

    std::vector<int64_t> at(static_cast<size_t>(n));
    std::vector<Engine::Row> rows(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        e1->hold(seqs[i]);
        e1->cover(e1->pos_ + 1);
        at[size_t(i)] = e1->pos_;
        rows[size_t(i)] = {seqs[i], e1->pos_, nullptr};
    }

    const size_t e_row = size_t(e1->n_embd_);
    const size_t r_row = size_t(e1->streams()) * e_row;
    const size_t r_bytes = size_t(n) * r_row * sizeof(float);
    long long* h_at = gm::sym_pp_host_at(1, slot, size_t(n) * 2u);
    if (!h_at) return false;

    gm::sym_pp_wait_h2d_done(1, slot);
    for (int i = 0; i < n; ++i) {
        h_at[2 * i] = at[size_t(i)];
        h_at[2 * i + 1] = e1->turn(at[size_t(i)]);
    }

    e1->picks_ = picks;
    e1->step_picks_ = false;
    e1->moe_left_ = false;
    e1->moe_left_scale_ = nullptr;
    e1->bell_ = false;
    e1->bell_defer_ = false;
    e1->windowed_ = false;
    e1->snap_bits_ = 0;
    e1->tok_ = tokens;
    e1->reset_call();

    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    if (cudaMemcpyAsync(e1->at_, h_at, size_t(n) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(1, slot, e1->st_);

    // Late-WaitFlag (clock64() 8-cycle backoff) + local GPU1 inbox1[slot] -> e1->r_ copy (1 us)
    if (!gm::sym_pp_recv_r_async(slot, e1->r_, r_bytes, e1->st_)) return false;

    const bool single_row = (n == 1);
    e1->rows_of_ = single_row ? nullptr : rows.data();
    e1->n_rows_of_ = single_row ? 0 : n;
    e1->begin_step(tokens, n);
    e1->rows_of_ = nullptr;

    bool whole_ok = allow_graph && e1->opt_.graphs && !e1->prompt_scratch_;
    for (int il = e1->lo_; il < e1->hi_ && whole_ok; ++il) {
        const Layer& L = e1->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e1->batched(L, n)));
    }
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(4 + n * (2 + (e1->hi_ - e1->lo_))));
        wkey.push_back(0x53594D10 | (eval_logits_dst ? 2 : 0) | (picks ? 1 : 0) |
                       (e1->draft_ ? 4 : 0) | (split_lmhead ? 8 : 0) |
                       ((dynamic_cast<Qwen4*>(e1) && dynamic_cast<Qwen4*>(e1)->df2_) ? 16 : 0));
        wkey.push_back(n);
        const int64_t keep_pos = e1->pos_;
        for (int i = 0; i < n; ++i) {
            e1->pos_ = at[size_t(i)];
            wkey.push_back(seqs[i]);
            for (int il = e1->lo_; il < e1->hi_; ++il) wkey.push_back(e1->head_key(il, 1));
        }
        e1->pos_ = keep_pos;
    }

    const char* prof_env1 = std::getenv("HERD_MUSA_PROFILE_STAGE");
    const int prof_mode1 = (prof_env1 && prof_env1[0] == '2') ? 2 : ((prof_env1 && prof_env1[0] == '1') ? 1 : 0);
    static std::atomic<int> prof_cnt1[16]{};
    const int pslot1 = (n >= 0 && n < 16) ? n : 0;
    const bool do_prof1 = (prof_mode1 == 1 && prof_cnt1[0].fetch_add(1, std::memory_order_relaxed) == 5) ||
                          (prof_mode1 == 2 && (n == 1 || n == 2 || n == 4 || n == 8) &&
                           prof_cnt1[pslot1].fetch_add(1, std::memory_order_relaxed) == 8);
    if (do_prof1) {
        cudaEvent_t ev[9];
        for (int k = 0; k < 9; ++k) cudaEventCreate(&ev[k]);
        double t_gdn = 0, t_qsa = 0, t_sh = 0, t_moe = 0, t_tail = 0;
        struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e1->whole_rec_, e1->whole_rec_};
        e1->whole_rec_ = true;
        e1->moe_left_ = false;
        e1->moe_left_scale_ = nullptr;
        cudaEventRecord(ev[6], st1);
        for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
            Layer& L = e1->layers_[size_t(il)];
            e1->rows_of_ = single_row ? nullptr : rows.data();
            e1->n_rows_of_ = single_row ? 0 : n;
            cudaEventRecord(ev[0], st1);
            e1->layer_head(L, il, n);
            e1->rows_of_ = nullptr;
            e1->n_rows_of_ = 0;
            cudaEventRecord(ev[1], st1);
            if (!L.moe) {
                cudaEventSynchronize(ev[1]);
                float dt = 0; cudaEventElapsedTime(&dt, ev[0], ev[1]);
                if ((il & 3) == 3) t_qsa += dt; else t_gdn += dt;
                continue;
            }
            e1->moe_shared(L, il, n);
            cudaEventRecord(ev[2], st1);
            e1->moe_card(L, il, n, false, -1, 0, false);
            cudaEventRecord(ev[3], st1);
            e1->layer_tail(L, il, n);
            cudaEventRecord(ev[4], st1);
            cudaEventSynchronize(ev[4]);
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            cudaEventElapsedTime(&d0, ev[0], ev[1]);
            cudaEventElapsedTime(&d1, ev[1], ev[2]);
            cudaEventElapsedTime(&d2, ev[2], ev[3]);
            cudaEventElapsedTime(&d3, ev[3], ev[4]);
            if ((il & 3) == 3) t_qsa += d0; else t_gdn += d0;
            t_sh += d1; t_moe += d2; t_tail += d3;
        }
        cudaEventRecord(ev[5], st1);
        e1->output_rows(0, n, e1->xn_);
        flush_pending_moe_combine();
        sym_pp_gpu1_tail_logits(e1, n, picks, eval_logits_dst, st1, 0, split_lmhead);
        cudaEventRecord(ev[7], st1);
        cudaEventSynchronize(ev[7]);
        float t_out = 0, t_all = 0;
        cudaEventElapsedTime(&t_out, ev[5], ev[7]);
        cudaEventElapsedTime(&t_all, ev[6], ev[7]);
        std::fprintf(stderr,
                     "[herd-prof] GPU1 (L%d..%d, n=%d): total=%.2f ms | 15xGDN=%.2f (%.2f/L) | 5xQSA=%.2f (%.2f/L) | "
                     "20xShared=%.2f (%.2f/L) | 20xRouted=%.2f (%.2f/L) | 20xTail=%.2f (%.2f/L) | Output=%.2f\n",
                     e1->lo_, e1->hi_ - 1, n, t_all, t_gdn, t_gdn / 15.0, t_qsa, t_qsa / 5.0,
                     t_sh, t_sh / 20.0, t_moe, t_moe / 20.0, t_tail, t_tail / 20.0, t_out);
        for (int k = 0; k < 9; ++k) cudaEventDestroy(ev[k]);
    } else
    sym_pp_exec_graph(e1, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e1->whole_rec_, e1->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        auto* q4_1 = dynamic_cast<Qwen4*>(e1);
        e1->whole_rec_ = true;
        e1->moe_left_ = false;
        e1->moe_left_scale_ = nullptr;
        for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
            Layer& L = e1->layers_[size_t(il)];
            e1->rows_of_ = single_row ? nullptr : rows.data();
            e1->n_rows_of_ = single_row ? 0 : n;
            e1->layer_head(L, il, n);
            e1->rows_of_ = nullptr;
            e1->n_rows_of_ = 0;
            if (!L.moe) continue;
            e1->moe_shared(L, il, n);
            const int nxt = e1->next_layer(il);
            const bool is_df2_tap =
                (q4_1 != nullptr && q4_1->df2_ != nullptr &&
                 il < int(q4_1->df2_tap_slot_.size()) && q4_1->df2_tap_slot_[size_t(il)] >= 0);
            g_allow_defer_moe_combine =
                (q4_1 != nullptr && !is_df2_tap && !q4_1->opt_.dump &&
                 (nxt < e1->hi_ ? (nxt < int(q4_1->blocks_.size()) && !q4_1->blocks_[size_t(nxt)].has_ple) : true));
            e1->moe_card(L, il, n, false, -1, 0, false);
            e1->layer_tail(L, il, n);
            g_allow_defer_moe_combine = false;
        }
        e1->output_rows(0, n, e1->xn_);
        flush_pending_moe_combine();
        if (e1->draft_ && e1->draft_h_from_residual() && e1->hn_) {
            const size_t dh = size_t(e1->draft_h_floats());
            (void)cudaMemcpyAsync(e1->hn_ + dh, e1->r_, size_t(n) * dh * sizeof(float),
                                  cudaMemcpyDeviceToDevice, st1);
        }
        sym_pp_gpu1_tail_logits(e1, n, picks, eval_logits_dst, st1, 0, split_lmhead);
    });

    if (auto* q4_1_tap = dynamic_cast<Qwen4*>(e1); q4_1_tap && q4_1_tap->df2_ && n <= DFlash2Drafter::kMaxRows) {
        MusaDf2G0TapDesc g0_tap{};
        if (musa_df2_g1_tap_desc(e1, g0_tap)) {
            if (!gm::sym_pp_scatter_g0_taps_async(slot, q4_1_tap->df2_->landing(), /*out_row_off=*/0, n,
                                                  q4_1_tap->df2_->n_taps(), g0_tap.g0_n_taps,
                                                  g0_tap.g0_slot_ids, e1->n_embd_, e1->st_)) {
                return false;
            }
        }
    }

    for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
        if (e1->layers_[size_t(il)].moe) e1->stats_.gpu_experts += int64_t(n) * int64_t(e1->n_used_);
    }
    for (int i = 0; i < n; ++i) {
        e1->hold(seqs[i]);
        e1->pos_ = at[size_t(i)] + 1;
        e1->ahead_pos_ = -1;
    }
    if (n == 1 && herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e1, seqs[0]);
    }
    e1->stats_.tokens += n;
    return true;
}

// Seam for 3-arg Engine::step(seqs, tokens, n):
//   - Fixes GPU0 missing Whole-Pass Graph + uses 2-Engine Direct DMA D2D handoff!
//   - For n >= 2 under Plan A (non-EP2), overlaps G0 stage1 on GPU1 with G1 stage0 on GPU0!
// ============================================================================
// Wave CDM-10B: Symmetric Zero-Host BAR2-Spin TP+EP=2 Dual-Engine Orchestrator
// ============================================================================

template <typename Fn>
cudaGraphExec_t sym_tp2_capture_graph_only(Engine* e, const std::vector<int>& wkey, Fn&& work) {
    if (!e || !e->opt_.graphs || e->prompt_scratch_ || wkey.empty()) return nullptr;
    const int dev = e->device_;
    cudaSetDevice(dev);
    void*& cached = e->step_passes_[wkey];
    if (cached) {
        e->rec_made_[cached] = e->rec_call_;
        return static_cast<cudaGraphExec_t>(cached);
    }
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    e->recording_ = true;
    bool work_ok = true;
    try {
        work();
    } catch (...) {
        work_ok = false;
    }
    e->recording_ = false;
    cudaGraph_t g = nullptr;
    const cudaError_t cerr = cudaStreamEndCapture(st, &g);
    if (!work_ok || cerr != cudaSuccess || !g) {
        (void)cudaGetLastError();
        if (g) (void)cudaGraphDestroy(g);
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t ierr = cudaGraphInstantiateWithFlags(&exec, g, 0);
    (void)cudaGraphDestroy(g);
    if (ierr != cudaSuccess || !exec) {
        (void)cudaGetLastError();
        return nullptr;
    }
    cached = exec;
    e->graphs_.push_back(exec);
    e->rec_made_[exec] = e->rec_call_;
    return exec;
}

bool sym_tp2_can_take_pair(const Engine* e0, int n) noexcept {
    if (!e0 || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;
    const Engine* e1 = e0->next_.get();
    if (!e1 || e1->next_ || e1->device_ != 1) return false;
    if (!gm::sym_tp2_is_ready()) return false;
    if (!gm::sym_tp2_lookup_engine(e0) || !gm::sym_tp2_lookup_engine(e1)) return false;
    if (n < 1 || n > 32 || n > e0->rows_ || n > e1->rows_) return false;
    if (e0->opt_.dump || e1->opt_.dump) return false;
    if (!e0->all_cached() || !e1->all_cached()) return false;
    if (e0->carry_rows() != 0 || e1->carry_rows() != 0) return false;
    if (e0->opt_.defer_rank >= 0 || e1->opt_.defer_rank >= 0) return false;
    return true;
}

// Execute a symmetric 40-layer TP+EP=2 forward pass for `n` rows (n in [1..8]) across GPU0 & GPU1.
// Supports repeated seq IDs (e.g., B=2 --batch-mtp M=4: [s0, s0, s1, s1]) with per-row snap pointers!
// Hot path (want_picks && graphs): captures ge0 on GPU0 & ge1 on GPU1 sequentially (0 GPU execution ->
// 0 deadlock) then launches ge0 & ge1 back-to-back (~4 us host overhead, 80x BAR2 AllReduce + 12B/row
// segmented-balanced lm_head argmax merge). Cold path (!want_picks or graph fallback): lockstep GPU0||GPU1!
bool sym_tp2_run_rows_pair(Engine* e0, Engine* e1,
                           const int* seqs, const int32_t* tokens, int n,
                           const int* snap_slot_for_row,
                           bool want_picks, bool want_logits,
                           bool save_hn_eval, bool allow_graph,
                           int64_t* out_at = nullptr) {
    const auto* tp0 = gm::sym_tp2_lookup_engine(e0);
    const auto* tp1 = gm::sym_tp2_lookup_engine(e1);
    if (!tp0 || !tp1 || !seqs || !tokens || n < 1 || n > 8) return false;
    auto* q4_0 = dynamic_cast<Qwen4*>(e0);
    auto* q4_1 = dynamic_cast<Qwen4*>(e1);
    if (!q4_0 || !q4_1) return false;

    const int home0 = e0->bound_;
    const int home1 = e1->bound_;
    struct RestoreBoth {
        Engine* a;
        Engine* b;
        int ha;
        int hb;
        ~RestoreBoth() {
            if (a && a->bound_ != ha) {
                cudaSetDevice(0);
                try { a->hold(ha); } catch (...) {}
            }
            if (b && b->bound_ != hb) {
                cudaSetDevice(1);
                try { b->hold(hb); } catch (...) {}
            }
        }
    } rb{e0, e1, home0, home1};

    cudaSetDevice(0);
    e0->end_read();
    cudaSetDevice(1);
    e1->end_read();

    // Compute exact per-row positions (handles repeated seqs in MTP verification!).
    std::vector<int64_t> at(size_t(n), 0);
    std::vector<int> uniq_seqs;
    std::vector<int64_t> uniq_cur;
    std::vector<int64_t> uniq_end;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || s >= e0->sequences() || s >= e1->sequences()) return false;
        int idx = -1;
        for (size_t u = 0; u < uniq_seqs.size(); ++u) {
            if (uniq_seqs[u] == s) { idx = int(u); break; }
        }
        if (idx < 0) {
            const int64_t p = (s == e0->bound_) ? e0->pos_ : e0->seqs_[size_t(s)].pos;
            uniq_seqs.push_back(s);
            uniq_cur.push_back(p);
            uniq_end.push_back(p);
            idx = int(uniq_seqs.size()) - 1;
        }
        at[size_t(i)] = uniq_cur[size_t(idx)];
        uniq_cur[size_t(idx)] += 1;
        uniq_end[size_t(idx)] = uniq_cur[size_t(idx)];
        if (uniq_end[size_t(idx)] > e0->opt_.max_context) {
            throw std::runtime_error("the context is full (" + std::to_string(e0->opt_.max_context) + " tokens)");
        }
    }
    if (out_at) {
        for (int i = 0; i < n; ++i) out_at[i] = at[size_t(i)];
    }

    // Cover KV cache & sync hot-tail on both GPUs before graph capture/replay.
    for (size_t u = 0; u < uniq_seqs.size(); ++u) {
        cudaSetDevice(0);
        e0->hold(uniq_seqs[u]);
        e0->cover(uniq_end[u]);
        cudaSetDevice(1);
        e1->hold(uniq_seqs[u]);
        e1->cover(uniq_end[u]);
    }
    if (n == 1 && herd_q4_hot_tail_prepare_single) {
        cudaSetDevice(0); herd_q4_hot_tail_prepare_single(e0, seqs[0], -1);
        cudaSetDevice(1); herd_q4_hot_tail_prepare_single(e1, seqs[0], -1);
    } else if (n > 1 && herd_q4_hot_tail_prepare_batch) {
        cudaSetDevice(0); herd_q4_hot_tail_prepare_batch(e0, uniq_seqs.data(), int(uniq_seqs.size()));
        cudaSetDevice(1); herd_q4_hot_tail_prepare_batch(e1, uniq_seqs.data(), int(uniq_seqs.size()));
    }

    // Single CPU embed pass -> compact [n, n_embd] H2D to both GPUs + GPU 1->streams broadcast!
    const size_t e_row = size_t(e0->n_embd_);
    std::vector<float> h_emb(size_t(n) * e_row);
    std::vector<long long> h_at(size_t(n) * 2u);
    const float scale = e0->embed_scale();
    cudaSetDevice(0);
    for (int i = 0; i < n; ++i) {
        e0->hold(seqs[i]);
        float* dst = h_emb.data() + size_t(i) * e_row;
        if (!e0->input(tokens[i], at[size_t(i)], dst) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) dst[k] *= scale;
        }
        h_at[size_t(2 * i)] = at[size_t(i)];
        h_at[size_t(2 * i + 1)] = e0->turn(at[size_t(i)]);
    }

    const bool single_row = (n == 1);
    std::vector<Engine::Row> rows0(static_cast<size_t>(n));
    std::vector<Engine::Row> rows1(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        float* sn0 = (snap_slot_for_row && snap_slot_for_row[i] >= 0 && e0->step_snap_ && e0->rec_n_ > 0)
                         ? (e0->step_snap_ + size_t(snap_slot_for_row[i]) * e0->rec_n_)
                         : nullptr;
        float* sn1 = (snap_slot_for_row && snap_slot_for_row[i] >= 0 && e1->step_snap_ && e1->rec_n_ > 0)
                         ? (e1->step_snap_ + size_t(snap_slot_for_row[i]) * e1->rec_n_)
                         : nullptr;
        rows0[size_t(i)] = {seqs[i], at[size_t(i)], sn0};
        rows1[size_t(i)] = {seqs[i], at[size_t(i)], sn1};
    }

    auto stage_inputs = [&](Engine* e, Engine::Row* rvec) {
        cudaSetDevice(e->device_);
        cudaStream_t st = static_cast<cudaStream_t>(e->st_);
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        e->bell_ = false;
        e->bell_defer_ = false;
        e->windowed_ = false;
        e->snap_bits_ = 0;
        e->tok_ = tokens;
        e->reset_call();
        if (cudaMemcpyAsync(e->cur_, h_emb.data(), size_t(n) * e_row * sizeof(float),
                            cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(e->at_, h_at.data(), size_t(n) * 2u * sizeof(long long),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            throw std::runtime_error("sym_tp2_run_rows_pair: H2D failed");
        }
        (void)gm::sym_pp_broadcast_hc_rows(e->cur_, e->r_, n, e->streams(), e->n_embd_, e->st_);
        e->rows_of_ = single_row ? nullptr : rvec;
        e->n_rows_of_ = single_row ? 0 : n;
        e->begin_step(tokens, n);
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;
    };
    stage_inputs(e0, rows0.data());
    stage_inputs(e1, rows1.data());

    const auto* out_u4_0 = gm::imma_lookup_u4_dense(e0->output_.p);
    const auto* out_u4_1 = gm::imma_lookup_u4_dense(e1->output_.p);
    size_t ds0_b = 0, ds1_b = 0;
    void* ds0 = gm::imma_lookup_decode_scratch(e0, &ds0_b);
    void* ds1 = gm::imma_lookup_decode_scratch(e1, &ds1_b);
    const bool can_fast_picks = want_picks && out_u4_0 && out_u4_0->is_u3 &&
                                out_u4_1 && out_u4_1->is_u3 && ds0 && ds1 &&
                                e1->d_picks_ && e1->h_picks_;

    auto build_body = [&](Engine* e, Qwen4* q4, const gm::SymTp2EngineInfo* tp,
                          const gm::ImmaU4DenseMeta* out_u4, void* ds, size_t ds_b,
                          Engine::Row* rvec, bool emit_picks_d2h) {
        return [e, q4, tp, out_u4, ds, ds_b, rvec, emit_picks_d2h,
                single_row, n, want_logits, save_hn_eval, can_fast_picks]() {
            struct WholeRecGuard {
                bool& on;
                bool prev;
                ~WholeRecGuard() { on = prev; }
            } wrg{e->whole_rec_, e->whole_rec_};
            e->whole_rec_ = true;
            e->moe_left_ = false;
            e->moe_left_scale_ = nullptr;
            g_allow_defer_moe_combine = false;
            for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {
                Layer& L = e->layers_[size_t(il)];
                e->rows_of_ = single_row ? nullptr : rvec;
                e->n_rows_of_ = single_row ? 0 : n;
                e->layer_head(L, il, n);
                e->rows_of_ = nullptr;
                e->n_rows_of_ = 0;
                if (!L.moe) continue;
                e->moe_shared(L, il, n);
                e->moe_card(L, il, n, false, -1, 0, false);
                e->layer_tail(L, il, n);
            }
            if (save_hn_eval && e->draft_ && e->hn_) {
                const size_t dh = size_t(e->draft_h_floats());
                copy2(e->r_, e->hn_ + dh, n * int(dh), nullptr, nullptr, 0, e->st_);
            }
            if (want_logits || can_fast_picks) {
                q4->output_rows(0, n, e->xn_);
                if (can_fast_picks) {
                    void* out_dst = emit_picks_d2h ? static_cast<void*>(e->d_picks_) : nullptr;
                    if (!gm::sym_tp2_lmhead_argmax_segmented(
                            tp->rank, tp->vocab, *out_u4, e->xn_, n, e->n_vocab_, e->output_.scale,
                            out_dst, ds, imma_work_scratch_bytes(ds_b), e->st_)) {
                        throw std::runtime_error("sym_tp2_lmhead_argmax_segmented failed");
                    }
                    if (emit_picks_d2h) {
                        (void)cudaMemcpyAsync(e->h_picks_, e->d_picks_, size_t(n) * sizeof(Likeliest),
                                              cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                    }
                } else if (want_logits && out_u4 && ds) {
                    // Cold full-logits path (non-greedy / --dump): compute local half-vocab into e->logits_.
                    float* dst_y = (n == 1) ? e->logits_ : e->wlogits_;
                    if (!dst_y || !gm::imma_u4_dense_decode(*out_u4, e->xn_, dst_y, n, e->st_,
                                                            ds, imma_work_scratch_bytes(ds_b),
                                                            nullptr, e->output_.scale)) {
                        throw std::runtime_error("sym_tp2 full-logits imma_u4_dense_decode failed");
                    }
                }
            }
        };
    };

    auto work0 = build_body(e0, q4_0, tp0, out_u4_0, ds0, ds0_b, rows0.data(), false);
    auto work1 = build_body(e1, q4_1, tp1, out_u4_1, ds1, ds1_b, rows1.data(), true);

    bool whole_ok = allow_graph &&
                    e0->opt_.graphs && e1->opt_.graphs &&
                    !e0->prompt_scratch_ && !e1->prompt_scratch_ &&
                    (can_fast_picks || !want_logits);
    for (int il = e0->lo_; il < e0->hi_ && whole_ok; ++il) {
        const Layer& L0 = e0->layers_[size_t(il)];
        const Layer& L1 = e1->layers_[size_t(il)];
        whole_ok = L0.fixed && L1.fixed &&
                   (!L0.moe || (L0.card == 1 && !e0->batched(L0, n))) &&
                   (!L1.moe || (L1.card == 1 && !e1->batched(L1, n)));
    }

    bool ran_graph = false;
    if (whole_ok) {
        auto make_key = [&](Engine* e) {
            std::vector<int> k;
            k.reserve(size_t(8 + n * (3 + (e->hi_ - e->lo_))));
            k.push_back(0x53545032); // 'STP2' symmetric TP+EP=2 namespace
            k.push_back(n);
            k.push_back((can_fast_picks ? 1 : 0) | (save_hn_eval ? 2 : 0) | (want_logits ? 4 : 0));
            const int64_t keep_pos = e->pos_;
            for (int i = 0; i < n; ++i) {
                e->pos_ = at[size_t(i)];
                k.push_back(seqs[i]);
                k.push_back(snap_slot_for_row ? snap_slot_for_row[i] : -1);
                for (int il = e->lo_; il < e->hi_; ++il) k.push_back(e->head_key(il, 1));
            }
            e->pos_ = keep_pos;
            return k;
        };
        const auto key0 = make_key(e0);
        const auto key1 = make_key(e1);
        cudaGraphExec_t ge0 = sym_tp2_capture_graph_only(e0, key0, work0);
        cudaGraphExec_t ge1 = ge0 ? sym_tp2_capture_graph_only(e1, key1, work1) : nullptr;
        if (ge0 && ge1) {
            // Back-to-back zero-thread dual-GPU launch!
            cudaSetDevice(0);
            const cudaError_t l0 = cudaGraphLaunch(ge0, static_cast<cudaStream_t>(e0->st_));
            cudaSetDevice(1);
            const cudaError_t l1 = cudaGraphLaunch(ge1, static_cast<cudaStream_t>(e1->st_));
            if (l0 == cudaSuccess && l1 == cudaSuccess) {
                ran_graph = true;
            } else {
                (void)cudaGetLastError();
            }
        }
    }

    if (!ran_graph) {
        gm::sym_tp2_run_parallel_with_gpu1(work0, work1);
    }

    // Cold full-logits path: gather & scatter both half-vocabs into e1->h_logits_ / e1->h_wlogits_.
    if (want_logits && !can_fast_picks) {
        const int lr0 = tp0->vocab.local_rows(0);
        const int lr1 = tp1->vocab.local_rows(1);
        std::vector<float> h0(size_t(n) * size_t(lr0));
        std::vector<float> h1(size_t(n) * size_t(lr1));
        cudaSetDevice(0);
        (void)cudaMemcpyAsync(h0.data(), (n == 1) ? e0->logits_ : e0->wlogits_,
                              h0.size() * sizeof(float), cudaMemcpyDeviceToHost,
                              static_cast<cudaStream_t>(e0->st_));
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        cudaSetDevice(1);
        (void)cudaMemcpyAsync(h1.data(), (n == 1) ? e1->logits_ : e1->wlogits_,
                              h1.size() * sizeof(float), cudaMemcpyDeviceToHost,
                              static_cast<cudaStream_t>(e1->st_));
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
        float* dst_h = (n == 1) ? e1->h_logits_ : e1->h_wlogits_;
        if (dst_h) {
            for (int r = 0; r < n; ++r) {
                float* dr = dst_h + size_t(r) * size_t(e1->n_vocab_);
                const float* s0 = h0.data() + size_t(r) * size_t(lr0);
                const float* s1 = h1.data() + size_t(r) * size_t(lr1);
                for (int j = 0; j < lr0; ++j) dr[tp0->vocab.local_to_global(0, j)] = s0[j];
                for (int j = 0; j < lr1; ++j) dr[tp1->vocab.local_to_global(1, j)] = s1[j];
            }
        }
    }

    // Update stats & advance sequence positions symmetrically on both GPUs.
    for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
        if (e0->layers_[size_t(il)].moe) e0->stats_.gpu_experts += int64_t(n) * int64_t(e0->n_used_);
        if (e1->layers_[size_t(il)].moe) e1->stats_.gpu_experts += int64_t(n) * int64_t(e1->n_used_);
    }
    for (size_t u = 0; u < uniq_seqs.size(); ++u) {
        cudaSetDevice(0);
        e0->hold(uniq_seqs[u]);
        e0->pos_ = uniq_end[u];
        e0->ahead_pos_ = -1;
        cudaSetDevice(1);
        e1->hold(uniq_seqs[u]);
        e1->pos_ = uniq_end[u];
        e1->ahead_pos_ = -1;
    }
    if (n == 1 && herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e0, seqs[0]);
        herd_q4_hot_tail_mark_hot_ahead(e1, seqs[0]);
    }
    e0->stats_.tokens += n;
    e1->stats_.tokens += n;
    return true;
}

// Symmetric TP+EP=2 Engine::eval(tokens, n, want_logits) handling BOTH prefill (n > 1) and G1 decode (n == 1).
void sym_tp2_eval_pair(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    Engine* e1 = e0->next_.get();
    if (!e1 || n <= 0) return;

    // 1. Prefill prefix (n > 1): temporarily detach e0->next_ under RAII so GPU0 & GPU1 run
    //    upstream original_sym_eval(..., want_logits=false) in true lockstep (zero lm_head,
    //    automatic prompt_batch chunking, PLE, draft_rows KV sync, and 2x BAR2 AllReduce/layer!).
    const int prefill_n = want_logits ? (n - 1) : n;
    if (prefill_n > 0) {
        if (e1->bound_ != e0->bound_) {
            cudaSetDevice(1);
            e1->hold(e0->bound_);
            cudaSetDevice(0);
        }
        std::unique_ptr<Engine> saved_next = std::move(e0->next_);
        const float* saved_p0 = std::exchange(e0->pass_, nullptr);
        const float* saved_p1 = std::exchange(e1->pass_, nullptr);
        struct ReattachNext {
            Engine* head;
            Engine* tail;
            std::unique_ptr<Engine>& saved;
            const float* p0;
            const float* p1;
            ~ReattachNext() {
                head->pass_ = p0;
                tail->pass_ = p1;
                head->next_ = std::move(saved);
            }
        } reattach{e0, e1, saved_next, saved_p0, saved_p1};
        e0->eval_picks_ = false;
        e1->eval_picks_ = false;
        gm::sym_tp2_run_parallel_with_gpu1(
            [&]() { original_sym_eval(e0, tokens, prefill_n, false); },
            [&]() { original_sym_eval(e1, tokens, prefill_n, false); });
    }
    if (!want_logits) return;

    // 2. Final token (n == 1 or tail of prefill): symmetric dual-GPU MUSA Graph + segmented lm_head!
    const int seq = e0->bound_;
    const int32_t last_tok = tokens[n - 1];
    const bool picks = (std::exchange(e1->eval_picks_, false) || std::exchange(e0->eval_picks_, false)) &&
                       (e1->d_picks_ != nullptr);
    const auto* out_u4_1 = gm::imma_lookup_u4_dense(e1->output_.p);
    const bool want_fast_picks = !picks && g_fast_picks.eligible &&
                                 e1->d_picks_ != nullptr && e1->h_picks_ != nullptr && e1->h_logits_ != nullptr &&
                                 !e1->opt_.dump && musa_lmhead_fused_argmax_enabled() &&
                                 out_u4_1 != nullptr && out_u4_1->is_u3;
    const bool eff_picks = picks || want_fast_picks;
    const int64_t pos_before = e1->pos_;
    const bool had_ahead = e1->draft_ && (e1->ahead_pos_ == pos_before) && (last_tok == e1->ahead_tok_);

    if (!sym_tp2_run_rows_pair(e0, e1, &seq, &last_tok, 1, nullptr,
                               eff_picks, /*want_logits=*/true, /*save_hn_eval=*/true,
                               /*allow_graph=*/true)) {
        throw std::runtime_error("sym_tp2_eval_pair: sym_tp2_run_rows_pair failed");
    }
    if (eff_picks) {
        cudaSetDevice(1);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    }
    e1->picks_ = eff_picks;
    if (want_fast_picks) {
        g_fast_picks.base_ptr = e1->h_logits_;
        g_fast_picks.vocab = e1->n_vocab_;
        g_fast_picks.valid_rows = 1;
        g_fast_picks.picks_ptr = e1->h_picks_;
    }
    // Keep blk.40 draft KV synchronized symmetrically on both GPUs if draft block is enabled.
    if (e0->draft_ && e1->draft_) {
        const int first = had_ahead ? 1 : 0;
        gm::sym_tp2_run_parallel_with_gpu1(
            [&]() {
                e0->pos_ = pos_before;
                e0->draft_rows(&last_tok, first, 1);
                e0->pos_ = pos_before + 1;
            },
            [&]() {
                e1->pos_ = pos_before;
                e1->draft_rows(&last_tok, first, 1);
                e1->pos_ = pos_before + 1;
            });
    }
    cudaSetDevice(0);
}

// Symmetric TP+EP=2 batched blk.40 draft for m in [1..4] sequences (50/50 split blk.40 + 50/50 draft_vocab!).
bool sym_tp2_draft_batch_pair(Engine* e0, Engine* e1,
                              const int* seqs, const int32_t* tokens, int m,
                              int32_t* out_guesses, bool allow_graph = true) {
    if (!e0 || !e1 || !seqs || !tokens || !out_guesses || m < 1 || m > 4) return false;
    auto* q4_0 = dynamic_cast<Qwen4*>(e0);
    auto* q4_1 = dynamic_cast<Qwen4*>(e1);
    const auto* tp0 = gm::sym_tp2_lookup_engine(e0);
    const auto* tp1 = gm::sym_tp2_lookup_engine(e1);
    if (!q4_0 || !q4_1 || !tp0 || !tp1 || !e0->draft_ || !e1->draft_) return false;
    const int il = e0->n_layer_;
    if (il < 0 || il >= int(e0->layers_.size()) || il >= int(q4_0->blocks_.size())) return false;
    const auto* out_u4_0 = gm::imma_lookup_u4_dense(e0->output_.p);
    const auto* out_u4_1 = gm::imma_lookup_u4_dense(e1->output_.p);
    size_t ds0_b = 0, ds1_b = 0;
    void* ds0 = gm::imma_lookup_decode_scratch(e0, &ds0_b);
    void* ds1 = gm::imma_lookup_decode_scratch(e1, &ds1_b);
    if (!out_u4_0 || !out_u4_0->is_u3 || !out_u4_1 || !out_u4_1->is_u3 || !ds0 || !ds1 ||
        !e1->d_picks_ || !e1->h_picks_) {
        return false;
    }

    const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));
    const size_t e_row = size_t(e0->n_embd_);
    int64_t pos_arr[4] = {};
    int64_t turn_arr[4] = {};
    Engine::Row rows0[4]{}, rows1[4]{};
    gm::SymMtpHPtrs h_ptrs0{{nullptr, nullptr, nullptr, nullptr}};
    gm::SymMtpHPtrs h_ptrs1{{nullptr, nullptr, nullptr, nullptr}};

    std::vector<float> h_emb(size_t(m) * e_row);
    long long h_at[8]{};
    const float scale = e0->embed_scale();
    const int home0 = e0->bound_, home1 = e1->bound_;
    struct RestoreBoth {
        Engine* a; Engine* b; int ha; int hb;
        ~RestoreBoth() {
            if (a && a->bound_ != ha) { cudaSetDevice(0); try { a->hold(ha); } catch (...) {} }
            if (b && b->bound_ != hb) { cudaSetDevice(1); try { b->hold(hb); } catch (...) {} }
        }
    } rb{e0, e1, home0, home1};

    for (int k = 0; k < m; ++k) {
        const int sk = seqs[k];
        cudaSetDevice(0);
        e0->hold(sk);
        if (e0->pos_ + 1 > e0->opt_.max_context) return false;
        e0->cover(e0->pos_ + 1);
        pos_arr[k] = e0->pos_;
        turn_arr[k] = e0->turn(pos_arr[k]);
        float* dst = h_emb.data() + size_t(k) * e_row;
        if (!e0->input(tokens[k], pos_arr[k], dst) && scale != 1.f) {
            for (size_t j = 0; j < e_row; ++j) dst[j] *= scale;
        }
        h_at[2 * k] = pos_arr[k];
        h_at[2 * k + 1] = turn_arr[k];
        h_ptrs0.p[k] = e0->seq_state(sk, e0->hn_);
        rows0[k] = {sk, pos_arr[k], nullptr};

        cudaSetDevice(1);
        e1->hold(sk);
        e1->cover(pos_arr[k] + 1);
        h_ptrs1.p[k] = e1->seq_state(sk, e1->hn_);
        rows1[k] = {sk, pos_arr[k], nullptr};
    }

    auto stage_draft = [&](Engine* e) {
        cudaSetDevice(e->device_);
        cudaStream_t st = static_cast<cudaStream_t>(e->st_);
        (void)cudaMemcpyAsync(e->cur_, h_emb.data(), size_t(m) * e_row * sizeof(float),
                              cudaMemcpyHostToDevice, st);
        (void)cudaMemcpyAsync(e->at_, h_at, size_t(m) * 2u * sizeof(long long),
                              cudaMemcpyHostToDevice, st);
    };
    stage_draft(e0);
    stage_draft(e1);

    auto make_draft_body = [&](Qwen4* q4, const gm::SymTp2EngineInfo* tp,
                               const gm::ImmaU4DenseMeta* out_u4, void* ds, size_t ds_b,
                               gm::SymMtpHPtrs h_ptrs, Engine::Row* rvec, bool emit_d2h) {
        return [q4, tp, out_u4, ds, ds_b, h_ptrs, rvec, emit_d2h, il, m, dr, e_row]() {
            struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{q4->whole_rec_, q4->whole_rec_};
            q4->whole_rec_ = q4->recording_;
            g_allow_defer_moe_combine = false;
            g_moe_xn_cache = {};
            g_deferred_shared = {};
            q4->moe_left_ = false;
            q4->moe_left_scale_ = nullptr;

            Layer& L = q4->layers_[size_t(il)];
            auto& B = q4->blocks_[size_t(il)];
            if (!gm::sym_mtp_eh_concat_ptrs(q4->cur_, h_ptrs,
                                            static_cast<const float*>(q4->d_enorm_.p),
                                            static_cast<const float*>(q4->d_hnorm_.p),
                                            q4->gr_xn_, q4->n_embd_, q4->hc_, m, q4->rms_eps_, q4->st_)) {
                throw std::runtime_error("sym_tp2_draft_batch_pair: sym_mtp_eh_concat_ptrs failed");
            }
            const int total_s = m * q4->hc_;
            if (total_s <= q4->rows_) {
                q4->lin(q4->d_proj_, q4->gr_xn_, q4->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, q4->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    q4->lin(q4->d_proj_, q4->gr_xn_ + size_t(s) * size_t(2 * q4->n_embd_),
                            q4->r_ + size_t(s) * e_row, ms);
                }
            }
            q4->gr_read(B.hc_attn, q4->r_, q4->xn_, q4->xq_, q4->gr_inj_attn_, m);
            q4->rows_of_ = rvec;
            q4->n_rows_of_ = m;
            q4->block_attend(0, m);
            q4->rows_of_ = nullptr;
            q4->n_rows_of_ = 0;
            q4->gr_read_after_write(B.hc_ffn, q4->r_, q4->ao_, q4->gr_inj_attn_, q4->xn_, q4->xq_, q4->gr_inj_ffn_, m);
            q4->moe_router(L, m);
            q4->moe_shared(L, il, m);
            q4->tok_ = nullptr;
            if (!q4->moe_card(L, il, m, false, -1, 0, false)) {
                if (q4->moe(L, il, m)) q4->moe_add(m);
            }
            q4->layer_tail(L, il, m);
            q4->gr_read(q4->d_hc_head_, q4->r_, q4->xn_, q4->xq_, nullptr, m);
            void* out_dst = emit_d2h ? static_cast<void*>(q4->d_picks_) : nullptr;
            if (!gm::sym_tp2_lmhead_argmax_segmented(
                    tp->rank, tp->vocab, *out_u4, q4->xn_, m, dr, q4->output_.scale,
                    out_dst, ds, imma_work_scratch_bytes(ds_b), q4->st_)) {
                throw std::runtime_error("sym_tp2_draft_batch_pair: lmhead_argmax_segmented failed");
            }
            if (emit_d2h) {
                (void)cudaMemcpyAsync(q4->h_picks_, q4->d_picks_, size_t(m) * sizeof(Likeliest),
                                      cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(q4->st_));
            }
        };
    };

    auto work0 = make_draft_body(q4_0, tp0, out_u4_0, ds0, ds0_b, h_ptrs0, rows0, false);
    auto work1 = make_draft_body(q4_1, tp1, out_u4_1, ds1, ds1_b, h_ptrs1, rows1, true);

    bool ran_graph = false;
    if (allow_graph && e0->opt_.graphs && e1->opt_.graphs && !e0->prompt_scratch_ && !e1->prompt_scratch_) {
        auto make_dkey = [&](Engine* e) {
            std::vector<int> k;
            k.push_back(0x53544452); // 'STDR' symmetric TP2 draft namespace
            k.push_back(m);
            k.push_back(dr);
            const int64_t keep_pos = e->pos_;
            for (int i = 0; i < m; ++i) {
                e->pos_ = pos_arr[i];
                k.push_back(seqs[i]);
                k.push_back(e->head_key(il, 1));
            }
            e->pos_ = keep_pos;
            return k;
        };
        cudaGraphExec_t ge0 = sym_tp2_capture_graph_only(e0, make_dkey(e0), work0);
        cudaGraphExec_t ge1 = ge0 ? sym_tp2_capture_graph_only(e1, make_dkey(e1), work1) : nullptr;
        if (ge0 && ge1) {
            cudaSetDevice(0);
            const cudaError_t l0 = cudaGraphLaunch(ge0, static_cast<cudaStream_t>(e0->st_));
            cudaSetDevice(1);
            const cudaError_t l1 = cudaGraphLaunch(ge1, static_cast<cudaStream_t>(e1->st_));
            if (l0 == cudaSuccess && l1 == cudaSuccess) ran_graph = true;
            else (void)cudaGetLastError();
        }
    }
    if (!ran_graph) {
        gm::sym_tp2_run_parallel_with_gpu1(work0, work1);
    }

    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    for (int k = 0; k < m; ++k) {
        out_guesses[k] = e1->h_picks_[k].token;
        cudaSetDevice(0);
        e0->hold(seqs[k]);
        e0->ahead_pos_ = pos_arr[k];
        e0->ahead_tok_ = tokens[k];
        cudaSetDevice(1);
        e1->hold(seqs[k]);
        e1->ahead_pos_ = pos_arr[k];
        e1->ahead_tok_ = tokens[k];
    }
    cudaSetDevice(0);
    return true;
}

// Wave X42-B: Single-GPU Whole-Pass Seam (!split_ && !next_) enabling deferred MoE combine,
// fused U3 lm_head argmax (8 B/row D2H), and bounded sym_pp_exec_graph LRU pool (DP=2 fast path).
bool musa_single_gpu_can_take(const Engine* e, int n) noexcept {
    if (!musa_single_gpu_fastpath_enabled()) return false;
    if (!e || e->split_ || e->next_) return false;
    if (e->device_ != 0 && e->device_ != 1) return false;
    if (dynamic_cast<const Qwen4*>(e) == nullptr) return false;
    if (!e->all_cached() || e->opt_.dump) return false;
    if (!e->batch_heads() || e->tail_by_rows() || e->carry_rows() != 0 || e->opt_.defer_rank >= 0) {
        return false;
    }
    if (!e->st_) return false;
    if (n < 1 || n > std::min(32, e->rows_)) return false;
    return true;
}

bool musa_single_gpu_run_rows(Engine* e, const int* seqs, const int32_t* tokens, int n,
                              bool picks, bool eval_logits_dst, bool allow_graph) {
    if (!e || !seqs || !tokens || !musa_single_gpu_can_take(e, n)) return false;

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) (void)cudaSetDevice(e->device_);
    struct DevRestore {
        int prev;
        int cur;
        ~DevRestore() {
            if (prev != cur) (void)cudaSetDevice(prev);
        }
    } dev_restore{prev_dev, e->device_};

    e->end_read();
    for (int i = 0; i < n; ++i) {
        if (seqs[i] < 0 || seqs[i] >= e->sequences()) return false;
        const int64_t sp = (seqs[i] == e->bound_) ? e->pos_ : e->seqs_[size_t(seqs[i])].pos;
        if (sp + 1 > e->opt_.max_context) {
            throw std::runtime_error("the context is full (" + std::to_string(e->opt_.max_context) + " tokens)");
        }
    }

    const int home = e->bound_;
    struct RestoreBound {
        Engine& eng;
        int h;
        ~RestoreBound() {
            if (eng.bound_ != h) {
                try { eng.hold(h); } catch (...) {}
            }
        }
    } rb{*e, home};

    std::vector<int64_t> at(size_t(n));
    std::vector<Engine::Row> rows(size_t(n));
    for (int i = 0; i < n; ++i) {
        e->hold(seqs[i]);
        if (e->image_at(e->pos_)) return false;
        e->cover(e->pos_ + 1);
        at[size_t(i)] = e->pos_;
        rows[size_t(i)] = {seqs[i], e->pos_, nullptr};
    }

    const size_t e_row = size_t(e->n_embd_);
    const size_t r_row = size_t(e->streams()) * e_row;
    const size_t r_bytes = size_t(n) * r_row * sizeof(float);
    std::vector<float> h_r(size_t(n) * r_row);
    std::vector<long long> h_at(size_t(n) * 2u);

    const float scale = e->embed_scale();
    for (int i = 0; i < n; ++i) {
        e->hold(seqs[i]);
        float* r = h_r.data() + size_t(i) * r_row;
        if (!e->input(tokens[i], at[size_t(i)], r) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
        }
        for (int h = 1; h < e->streams(); ++h) {
            std::memcpy(r + size_t(h) * e_row, r, e_row * sizeof(float));
        }
        h_at[2 * i] = at[size_t(i)];
        h_at[2 * i + 1] = e->turn(at[size_t(i)]);
    }

    e->picks_ = picks;
    e->step_picks_ = false;
    e->moe_left_ = false;
    e->moe_left_scale_ = nullptr;
    e->bell_ = false;
    e->bell_defer_ = false;
    e->windowed_ = false;
    e->snap_bits_ = 0;
    e->tok_ = tokens;
    e->reset_call();

    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    bool h2d_in_flight = false;
    struct H2dDrainGuard {
        cudaStream_t stream;
        bool& active;
        ~H2dDrainGuard() {
            if (active) {
                (void)cudaStreamSynchronize(stream);
                (void)cudaGetLastError();
            }
        }
    } h2d_guard{st, h2d_in_flight};

    if (cudaMemcpyAsync(e->r_, h_r.data(), r_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->at_, h_at.data(), size_t(n) * 2u * sizeof(long long),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h2d_in_flight = true;

    const bool single_row = (n == 1);
    e->rows_of_ = single_row ? nullptr : rows.data();
    e->n_rows_of_ = single_row ? 0 : n;
    e->begin_step(tokens, n);
    e->rows_of_ = nullptr;
    e->n_rows_of_ = 0;

    bool whole_ok = allow_graph && e->opt_.graphs && !e->prompt_scratch_;
    for (int il = e->lo_; il < e->hi_ && whole_ok; ++il) {
        const Layer& L = e->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e->batched(L, n)));
    }
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(4 + n * (2 + (e->hi_ - e->lo_))));
        wkey.push_back(0x53475000 | (eval_logits_dst ? 2 : 0) | (picks ? 1 : 0) |
                       (e->draft_ ? 4 : 0) |
                       ((dynamic_cast<Qwen4*>(e) && dynamic_cast<Qwen4*>(e)->df2_) ? 16 : 0)); // 'SGP\0' single-GPU namespace
        wkey.push_back(n);
        const int64_t keep_pos = e->pos_;
        for (int i = 0; i < n; ++i) {
            e->pos_ = at[size_t(i)];
            wkey.push_back(seqs[i]);
            for (int il = e->lo_; il < e->hi_; ++il) wkey.push_back(e->head_key(il, 1));
        }
        e->pos_ = keep_pos;
    }

    sym_pp_exec_graph(e, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        auto* q4 = dynamic_cast<Qwen4*>(e);
        e->whole_rec_ = true;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {
            Layer& L = e->layers_[size_t(il)];
            e->rows_of_ = single_row ? nullptr : rows.data();
            e->n_rows_of_ = single_row ? 0 : n;
            e->layer_head(L, il, n);
            e->rows_of_ = nullptr;
            e->n_rows_of_ = 0;
            if (!L.moe) continue;
            e->moe_shared(L, il, n);
            const int nxt = e->next_layer(il);
            const bool is_df2_tap =
                (q4 != nullptr && q4->df2_ != nullptr &&
                 il < int(q4->df2_tap_slot_.size()) && q4->df2_tap_slot_[size_t(il)] >= 0);
            g_allow_defer_moe_combine =
                (q4 != nullptr && !is_df2_tap && !q4->opt_.dump &&
                 (nxt < e->hi_ ? (nxt < int(q4->blocks_.size()) && !q4->blocks_[size_t(nxt)].has_ple) : true));
            e->moe_card(L, il, n, false, -1, 0, false);
            e->layer_tail(L, il, n);
            g_allow_defer_moe_combine = false;
        }
        e->output_rows(0, n, e->xn_);
        flush_pending_moe_combine();
        if (e->draft_ && e->draft_h_from_residual() && e->hn_) {
            const size_t dh = size_t(e->draft_h_floats());
            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(n) * dh * sizeof(float),
                                  cudaMemcpyDeviceToDevice, st);
        }
        sym_pp_gpu1_tail_logits(e, n, picks, eval_logits_dst, st, /*out_row_off=*/0, /*split_lmhead=*/false);
    });

    for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {
        if (e->layers_[size_t(il)].moe) e->stats_.gpu_experts += int64_t(n) * int64_t(e->n_used_);
    }
    for (int i = 0; i < n; ++i) {
        e->hold(seqs[i]);
        e->pos_ = at[size_t(i)] + 1;
        e->ahead_pos_ = -1;
    }
    if (n == 1 && herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e, seqs[0]);
    }
    e->stats_.tokens += n;
    (void)cudaStreamSynchronize(st);
    h2d_in_flight = false;
    return true;
}

bool musa_single_gpu_step3(Engine* e, const int* seqs, const int32_t* tokens, int n) {
    if (!e || !seqs || !tokens || !musa_single_gpu_can_take(e, n)) return false;
    const bool orig_step_picks = e->step_picks_;
    const bool picks = std::exchange(e->step_picks_, false) && (e->d_picks_ != nullptr);
    if (n == 1) {
        if (herd_q4_hot_tail_prepare_single) herd_q4_hot_tail_prepare_single(e, seqs[0], -1);
    } else if (herd_q4_hot_tail_prepare_batch) {
        herd_q4_hot_tail_prepare_batch(e, seqs, n);
    }
    if (!musa_single_gpu_run_rows(e, seqs, tokens, n, picks, /*eval_logits_dst=*/false, /*allow_graph=*/true)) {
        e->step_picks_ = orig_step_picks;
        return false;
    }
    return true;
}

bool musa_single_gpu_eval(Engine* e, const int32_t* tokens, int n, bool want_logits) {
    if (n != 1 || !want_logits || !tokens || !musa_single_gpu_can_take(e, 1)) return false;
    if ((e->draft_ && !musa_sym_pp_draft_enabled()) || e->image_at(e->pos_)) return false;
    const int seq = e->bound_;
    const int64_t pos_before = e->pos_;
    const bool had_ahead = e->draft_ && (e->ahead_pos_ == pos_before) && (tokens[0] == e->ahead_tok_);
    const bool orig_eval_picks = e->eval_picks_;
    const bool picks = std::exchange(e->eval_picks_, false) && (e->d_picks_ != nullptr);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    const bool want_fast_picks = !picks && g_fast_picks.eligible &&
                                 e->d_picks_ != nullptr && e->h_picks_ != nullptr && e->h_logits_ != nullptr &&
                                 !e->opt_.dump && musa_lmhead_fused_argmax_enabled() &&
                                 (dynamic_cast<Qwen4*>(e) != nullptr) && out_u4 != nullptr && out_u4->is_u3;
    const bool eff_picks = picks || want_fast_picks;
    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e, seq, -1);
    }
    if (!musa_single_gpu_run_rows(e, &seq, tokens, 1, eff_picks, /*eval_logits_dst=*/true, /*allow_graph=*/true)) {
        e->eval_picks_ = orig_eval_picks;
        return false;
    }
    if (want_fast_picks) {
        g_fast_picks.base_ptr = e->h_logits_;
        g_fast_picks.vocab = e->n_vocab_;
        g_fast_picks.valid_rows = 1;
        g_fast_picks.picks_ptr = e->h_picks_;
    }
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) (void)cudaSetDevice(e->device_);
    struct DevRestore {
        int prev;
        int cur;
        ~DevRestore() {
            if (prev != cur) (void)cudaSetDevice(prev);
        }
    } dev_restore{prev_dev, e->device_};
    if (e->draft_) {
        const int64_t pos_after = e->pos_;
        e->pos_ = pos_before;
        e->draft_rows(tokens, had_ahead ? 1 : 0, 1);
        e->pos_ = pos_after;
    }
    e->on_eval_done(pos_before, 1);
    return true;
}

void musa_sym_pp_step3(Engine* e0, const int* seqs, const int32_t* tokens, int n) {
    if (sym_tp2_can_take_pair(e0, n)) {
        Engine* e1 = e0->next_.get();
        const bool picks = (std::exchange(e0->step_picks_, false) || std::exchange(e1->step_picks_, false)) &&
                           (e1->d_picks_ != nullptr);
        if (sym_tp2_run_rows_pair(e0, e1, seqs, tokens, n, nullptr,
                                  picks, /*want_logits=*/true, /*save_hn_eval=*/false,
                                  /*allow_graph=*/true)) {
            if (picks) {
                cudaSetDevice(1);
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            }
            e1->picks_ = picks;
            cudaSetDevice(0);
            return;
        }
    }
    if (!sym_pp_can_take_pair(e0, n)) {
        if (musa_single_gpu_step3(e0, seqs, tokens, n)) return;
        if (herd_q4_hot_tail_prepare_batch && e0 && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step3(e0, seqs, tokens, n);
        return;
    }
    auto fallback_step3 = [&]() {
        if (herd_q4_hot_tail_prepare_batch && e0 && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step3(e0, seqs, tokens, n);
    };
    sym_pp_tel().step3_hits.fetch_add(1, std::memory_order_relaxed);
    Engine* e1 = e0->next_.get();
    // Propagate step_picks_ when set on e0 or e1 (note: upstream Engine::step_picks() sets step_picks_ = !next_).
    const bool picks = (std::exchange(e0->step_picks_, false) || std::exchange(e1->step_picks_, false)) &&
                       (e1->d_picks_ != nullptr);
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    // Wave M10-M: Sync QSA hot-tail per actual execution group size instead of unconditionally
    // marking n==1 or Plan-A 1-row sub-groups ColdAhead (sym_pp_launch_stage0/1 runs single-row
    // q4attn when m==1 -> dual-card prepare_single; m>=2 runs q4rows -> prepare_batch).
    auto prepare_group = [&](const int* sub_seqs, int m) {
        if (!sub_seqs || m <= 0) return;
        if (m == 1) {
            if (herd_q4_hot_tail_prepare_single) {
                herd_q4_hot_tail_prepare_single(e0, sub_seqs[0], -1);
                herd_q4_hot_tail_prepare_single(e1, sub_seqs[0], -1);
            }
        } else if (herd_q4_hot_tail_prepare_batch) {
            herd_q4_hot_tail_prepare_batch(e0, sub_seqs, m);
            herd_q4_hot_tail_prepare_batch(e1, sub_seqs, m);
        }
    };

    // For n == 1 or under symmetric EP=2 (where both GPUs cooperate inside every layer), run single beat.
    if (n == 1 || gm::sym_ep2_is_ready()) {
        prepare_group(seqs, n);
        if (!sym_pp_launch_stage0(e0, seqs, tokens, n, /*slot=*/0, /*prev_slot=*/-1, /*allow_graph=*/true)) {
            cudaSetDevice(prev_dev);
            fallback_step3();
            return;
        }
        if (gm::sym_ep2_is_ready()) {
            // MTT S80 same-card dual-compute-stream serialization invariant:
            // drain GPU0 stage0 + GPU1 ep_peer_st[1] before launching GPU1 e1->st_ wait_flag!
            cudaSetDevice(0);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
            gm::sym_ep2_sync_peer(1);
        }
        if (!sym_pp_launch_stage1(e1, seqs, tokens, n, /*slot=*/0, picks, /*eval_dst=*/false, /*allow_graph=*/true)) {
            cudaSetDevice(prev_dev);
            fallback_step3();
            return;
        }
        cudaSetDevice(1);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
        if (gm::sym_ep2_is_ready()) gm::sym_ep2_sync_peer(0);
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        cudaSetDevice(prev_dev);
        return;
    }

    // Plan A single-step micro-batch Tik-Tok overlap (splits n >= 2 into G0 and G1):
    // GPU0 computes G1 L0..19 concurrently while GPU1 computes G0 L20..39!
    const int m0 = n / 2;
    const int m1 = n - m0;
    using PickT = std::remove_pointer_t<decltype(e1->h_picks_)>;
    std::vector<PickT> saved_picks0;
    std::vector<float> saved_logits0;

    prepare_group(seqs, m0);
    prepare_group(seqs + m0, m1);

    if (!sym_pp_launch_stage0(e0, seqs, tokens, m0, /*slot=*/0, /*prev_slot=*/-1, true) ||
        !sym_pp_launch_stage1(e1, seqs, tokens, m0, /*slot=*/0, picks, false, true) ||
        !sym_pp_launch_stage0(e0, seqs + m0, tokens + m0, m1, /*slot=*/1, /*prev_slot=*/0, true)) {
        cudaSetDevice(prev_dev);
        fallback_step3();
        return;
    }
    // Wait for G0 stage1 on GPU1 and snapshot G0 results before G1 overwrites h_picks_/h_wlogits_[0..m1)
    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    if (picks) {
        saved_picks0.assign(e1->h_picks_, e1->h_picks_ + m0);
    } else {
        saved_logits0.assign(e1->h_wlogits_, e1->h_wlogits_ + size_t(m0) * size_t(e1->n_vocab_));
    }

    if (!sym_pp_launch_stage1(e1, seqs + m0, tokens + m0, m1, /*slot=*/1, picks, false, true)) {
        cudaSetDevice(prev_dev);
        fallback_step3();
        return;
    }
    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    // Assemble contiguous [0..m0) + [m0..n) output in e1->h_picks_ / e1->h_wlogits_
    if (picks) {
        std::memmove(e1->h_picks_ + m0, e1->h_picks_, size_t(m1) * sizeof(PickT));
        std::memcpy(e1->h_picks_, saved_picks0.data(), size_t(m0) * sizeof(PickT));
    } else {
        const size_t v = size_t(e1->n_vocab_);
        std::memmove(e1->h_wlogits_ + size_t(m0) * v, e1->h_wlogits_, size_t(m1) * v * sizeof(float));
        std::memcpy(e1->h_wlogits_, saved_logits0.data(), size_t(m0) * v * sizeof(float));
    }
    cudaSetDevice(0);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
    cudaSetDevice(prev_dev);
}

// Seam for Engine::eval(tokens, n, want_logits):
//   - Single-token decode (n == 1 && want_logits) uses 2-Engine Direct DMA D2D (zero host D2H+sync+H2D)!
// Wave CDM-10B: Symmetric TP+EP=2 Engine::read() hook.
// Upstream Engine::read() processes card 0 serially before forwarding to next_->read(), which would
// deadlock GPU0 on its Layer-0 BAR2 AllReduce before GPU1 ever starts. When sym_tp2 is active,
// detach e0->next_ and clear pass_ on both cards under RAII, then run each chunk (or co-read) in
// true GPU0/GPU1 lockstep via SymTp2PeerWorker. Default OFF: 0 overhead pass-through.
bool musa_sym_pp_read(Engine* e0, const int32_t* tokens, int n, const Engine::Mark* marks, int n_marks,
                      const std::function<bool(int, int)>* turn, const Engine::CoRead* co, int n_co) {
    if (!e0 || !sym_tp2_can_take_pair(e0, 1)) {
        return original_sym_read(e0, tokens, n, marks, n_marks, turn, co, n_co);
    }
    if (n_co > 0 && e0 && e0->next_ && e0->next_->block_guess_ &&
        dynamic_cast<Qwen4*>(e0->next_.get()) && dynamic_cast<Qwen4*>(e0->next_.get())->df2_) {
        // DFlash-2 requires per-sequence read() so e1->on_read_done() populates each slot's causal KV ring.
        bool ok = true;
        for (int j = 0; j < n_co; ++j) {
            if (co[j].tokens && co[j].n > 0) {
                cudaSetDevice(0);
                e0->hold(co[j].seq);
                cudaSetDevice(1);
                e0->next_->hold(co[j].seq);
                ok = original_sym_read(e0, co[j].tokens, co[j].n, nullptr, 0, nullptr, nullptr, 0) && ok;
            }
        }
        return ok;
    }
    sym_fast_picks_clear_window();
    Engine* e1 = e0->next_.get();
    if (!e1) return original_sym_read(e0, tokens, n, marks, n_marks, turn, co, n_co);

    if (e1->bound_ != e0->bound_) {
        cudaSetDevice(1);
        e1->hold(e0->bound_);
        cudaSetDevice(0);
    }

    std::unique_ptr<Engine> saved_next = std::move(e0->next_);
    const float* saved_p0 = std::exchange(e0->pass_, nullptr);
    const float* saved_p1 = std::exchange(e1->pass_, nullptr);
    struct ReattachNext {
        Engine* head;
        Engine* tail;
        std::unique_ptr<Engine>& saved;
        const float* p0;
        const float* p1;
        ~ReattachNext() {
            head->pass_ = p0;
            tail->pass_ = p1;
            head->next_ = std::move(saved);
        }
    } reattach{e0, e1, saved_next, saved_p0, saved_p1};

    // Fast lockstep path for standard single-sequence prompt reads (n_co == 0, all experts cached):
    // chunks identically to Engine::read() along rows_ & marks, checks cancel callback synchronously
    // on the main thread between chunks so GPU0 & GPU1 never diverge on cancellation.
    if (n_co == 0 && n > 0 && tokens && e0->all_cached() && e1->all_cached()) {
        for (int k = 0; k < n_marks; ++k) {
            if (marks[k].at <= (k ? marks[k - 1].at : 0) || marks[k].at >= n) {
                throw std::logic_error("read: the marks rise, above 0 and below the tokens read");
            }
        }
        const int max_rows = std::max(1, std::min(e0->rows_, e1->rows_));
        struct Chunk { int at, m, mark; };
        std::vector<Chunk> chunks;
        for (int at = 0, k = 0; at < n;) {
            const int m = std::min(max_rows, (k < n_marks ? marks[k].at : n) - at);
            const bool ends = (k < n_marks && at + m == marks[k].at);
            chunks.push_back({at, m, ends ? k : -1});
            at += m;
            k += ends ? 1 : 0;
        }
        e0->eval_picks_ = false;
        e1->eval_picks_ = false;
        const int total_calls = int(chunks.size());
        for (int c = 0; c < total_calls; ++c) {
            const Chunk& ch = chunks[size_t(c)];
            gm::sym_tp2_run_parallel_with_gpu1(
                [&]() { original_sym_eval(e0, tokens + ch.at, ch.m, false); },
                [&]() { original_sym_eval(e1, tokens + ch.at, ch.m, false); });
            if (ch.mark >= 0 && marks && marks[ch.mark].state) {
                cudaSetDevice(0);
                e0->save_state(marks[ch.mark].state);
                cudaSetDevice(1);
                e1->save_state(marks[ch.mark].state + e0->card_state_bytes());
                cudaSetDevice(0);
            }
            if (turn && c + 1 < total_calls && !(*turn)(c + 1, total_calls)) {
                return false;
            }
        }
        return true;
    }

    // General lockstep fallback (e.g. co-reads): run upstream original_sym_read on both GPUs in parallel.
    std::vector<Engine::Mark> marks1;
    if (n_marks > 0 && marks) {
        marks1.assign(marks, marks + n_marks);
        const size_t off = e0->card_state_bytes();
        for (auto& m : marks1) {
            if (m.state) m.state += off;
        }
    }
    bool ok0 = false, ok1 = false;
    gm::sym_tp2_run_parallel_with_gpu1(
        [&]() { ok0 = original_sym_read(e0, tokens, n, marks, n_marks, turn, co, n_co); },
        [&]() {
            ok1 = original_sym_read(e1, tokens, n, marks1.empty() ? nullptr : marks1.data(),
                                    n_marks, nullptr, co, n_co);
        });
    return ok0 && ok1;
}

void musa_sym_pp_eval(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    sym_fast_picks_clear_window();
    if (e0 && tokens && n >= 1 && sym_tp2_can_take_pair(e0, 1)) {
        sym_tp2_eval_pair(e0, tokens, n, want_logits);
        return;
    }
    if (const char* dbg = std::getenv("HERD_DEBUG"); dbg && std::strcmp(dbg, "1") == 0) {
        static std::atomic<int> seen{0};
        if (n == 1 && seen.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "[herd-sym-pp] ENTER musa_sym_pp_eval(n=%d, want=%d, e0=%p)\n", n, int(want_logits), (void*)e0);
        }
    }
    if (n != 1 || !want_logits || !sym_pp_can_take_pair(e0, 1) ||
        e0->draft_ || (e0->next_->draft_ && !musa_sym_pp_draft_enabled()) || e0->image_at(e0->pos_)) {
        if (musa_single_gpu_eval(e0, tokens, n, want_logits)) return;
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
    sym_pp_tel().eval_hits.fetch_add(1, std::memory_order_relaxed);
    Engine* e1 = e0->next_.get();
    const int seq = e0->bound_;
    const int64_t pos_before = e1->pos_;
    // Capture ahead_pos_/ahead_tok_ BEFORE sym_pp_launch_stage1 resets e1->ahead_pos_ = -1!
    const bool had_ahead = e1->draft_ && (e1->ahead_pos_ == pos_before) && (tokens[0] == e1->ahead_tok_);
    const bool picks = (std::exchange(e1->eval_picks_, false) || std::exchange(e0->eval_picks_, false)) &&
                       (e1->d_picks_ != nullptr);
    e0->eval_picks_ = false;
    const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
    const bool want_fast_picks = !picks && g_fast_picks.eligible &&
                                 e1->d_picks_ != nullptr && e1->h_picks_ != nullptr && e1->h_logits_ != nullptr &&
                                 !e1->opt_.dump && musa_lmhead_fused_argmax_enabled() &&
                                 (dynamic_cast<Qwen4*>(e1) != nullptr) && out_u4 != nullptr && out_u4->is_u3;
    const bool eff_picks = picks || want_fast_picks;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    const bool ep2_on = gm::sym_ep2_is_ready();
    const bool use_split_lmhead = !ep2_on && eff_picks && gm::sym_split_lmhead_enabled_by_env() &&
                                  !e1->opt_.dump && musa_lmhead_fused_argmax_enabled() &&
                                  (dynamic_cast<Qwen4*>(e1) != nullptr) && out_u4 != nullptr && out_u4->is_u3 &&
                                  gm::sym_lmhead_split_ensure(*out_u4);

    // Wave M10-R4 (P0): Restore cold->hot on BOTH cards BEFORE sym_pp_launch_stage0 can
    // capture/replay a MUSA Graph (recording_=true or replay skips host q4attn() restore!).
    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e0, seq, -1);
        herd_q4_hot_tail_prepare_single(e1, seq, -1);
    }

    if (!sym_pp_launch_stage0(e0, &seq, tokens, 1, /*slot=*/0, /*prev_slot=*/-1, /*allow_graph=*/true)) {
        cudaSetDevice(prev_dev);
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
    const bool lm0_ok = use_split_lmhead &&
                        gm::sym_lmhead_launch_gpu0(1, e1->n_vocab_, e1->output_.scale, e0->st_);
    if (ep2_on) {
        // MTT S80 hardware invariant: drain GPU1 ep_peer_st[1] before starting GPU1 e1->st_ wait_flag!
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        gm::sym_ep2_sync_peer(1);
    }
    if (!sym_pp_launch_stage1(e1, &seq, tokens, 1, /*slot=*/0, eff_picks, /*eval_dst=*/true, /*allow_graph=*/true,
                              lm0_ok)) {
        if (lm0_ok) {
            gm::sym_lmhead_abort_gpu0_wait(e1->st_);
            cudaSetDevice(0);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        }
        cudaSetDevice(prev_dev);
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    if (ep2_on) gm::sym_ep2_sync_peer(0);
    if (want_fast_picks) {
        g_fast_picks.base_ptr = e1->h_logits_;
        g_fast_picks.vocab = e1->n_vocab_;
        g_fast_picks.valid_rows = 1;
        g_fast_picks.picks_ptr = e1->h_picks_;
    }
    // Wave K (Slice 5 MTP): Commit token into GPU1 MTP draft block KV & update hn_[0..dh-1]
    // (temporarily rewind pos_ to pos_before to match upstream Engine::eval order before pos_ += n!).
    if (e1->draft_) {
        const int64_t pos_after = e1->pos_;
        e1->pos_ = pos_before;
        e1->draft_rows(tokens, had_ahead ? 1 : 0, 1);
        e1->pos_ = pos_after;
    }
    e1->on_eval_done(pos_before, 1);
    // Wave L5: In direct-DMA non-EP2 mode, sym_pp_launch_stage0 submits zero work after
    // sym_pp_send_r_async and GPU1 e1->st_ already waited on GPU0's completion flag before syncing above,
    // so an extra cross-device cudaStreamSynchronize(e0->st_) is purely redundant.
    if (ep2_on) {
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
    }
    cudaSetDevice(prev_dev);
}

// Wave J2/J3: DRY on-card MoE + tail helper for Engine::window(t) in 2..8.
// When t * n_used <= card_rows(), executes in a single pass with deferred MoE combine.
// When t * n_used > card_rows() (e.g., default --window 8 --no-draft where card_rows() == 32),
// chunks MoE+combine cleanly into <=4-row on-card slices via shift_rows() while slicing the
// pre-quantized g_moe_xn_cache (zero redundant xn_ quant, zero e->d_ overflow, 100% static graph!).
void sym_pp_window_moe_layer(Engine* e, Layer& L, int il, int t, bool allow_defer) {
    if (t * e->n_used_ <= e->card_rows()) {
        e->moe_shared(L, il, t);
        g_allow_defer_moe_combine = allow_defer;
        e->moe_card(L, il, t, false, -1, 0, false);
        e->layer_tail(L, il, t);
        g_allow_defer_moe_combine = false;
        return;
    }
    const int chunk = std::max(1, e->card_rows() / e->n_used_);
    const auto base_cache = g_moe_xn_cache;
    g_moe_xn_cache = {};
    int shifted = 0;
    struct ShiftRestoreGuard {
        Engine* eng;
        int& sh;
        ~ShiftRestoreGuard() {
            if (sh != 0) eng->shift_rows(-sh);
            g_moe_xn_cache = {};
            g_allow_defer_moe_combine = false;
        }
    } srg{e, shifted};

    for (int r0 = 0; r0 < t; r0 += chunk) {
        const int m = std::min(chunk, t - r0);
        if (r0 > 0) {
            e->shift_rows(chunk);
            shifted += chunk;
        }
        if (base_cache.valid && base_cache.eng == e && base_cache.rows == t &&
            base_cache.cx.x_u32 && base_cache.cx.x_scales && base_cache.cx.x_sums &&
            (base_cache.cx.n_in & 3) == 0) {
            gm::ImmaCompactX sub = base_cache.cx;
            sub.x_u32 = base_cache.cx.x_u32 + size_t(r0) * size_t(base_cache.cx.n_in >> 2);
            sub.x_scales = base_cache.cx.x_scales + r0;
            sub.x_sums = base_cache.cx.x_sums + r0;
            sub.rows = m;
            g_moe_xn_cache = {e, e->xn_, m, sub, true, base_cache.sh_gate_done_layer, -1, nullptr};
        } else {
            g_moe_xn_cache = {};
        }
        e->moe_shared(L, il, m);
        e->moe_card(L, il, m, false, -1, 0, false);
        g_allow_defer_moe_combine = false;
        e->layer_tail(L, il, m);
    }
}

// Wave J2 + Wave K (Black Magic 6): Multi-slot window stage0/stage1 for single-stream window() AND
// 2-stream Tik-Tok concurrent MTP (--batch-mtp) on 2x MTT S80!
//   - GPU0 Whole-Pass MUSA Graph with Deferred MoE Combine + 2-Engine Direct DMA D2D handoff (slot 0/1)
//   - GPU1 Whole-Pass MUSA Graph with Deferred MoE Combine + output_rows + U3 lm_head +
// Wave M6-B: Pure-CPU row-0 embedding + (pos, turn) preload into pinned host staging (h_r0[slot], h_at[0][slot])
// while GPU1 runs keep1+draft in N == 2, hiding CPU input lookup latency behind cudaEventSynchronize(ev_dr)!
// Strictly NO e0->cover(...), NO cudaMemcpyAsync H2D, and NO touch to e0->r_ / e0->st_.
bool sym_pp_preload_stage0_row0(Engine* e0, int32_t tok0, int slot) {
    if (!e0 || tok0 < 0 || tok0 >= e0->n_vocab_ || e0->image_at(e0->pos_)) return false;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != 0) cudaSetDevice(0);
    struct DevGuard {
        int dev;
        ~DevGuard() {
            if (dev != 0) cudaSetDevice(dev);
        }
    } dg{prev_dev};

    e0->end_read();
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    float* h_r = gm::sym_pp_host_r(slot, 4u * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, 8u);
    if (!h_r || !h_at) return false;

    gm::sym_pp_wait_h2d_done(0, slot);
    const float scale = e0->embed_scale();
    if (!e0->input(tok0, e0->pos_, h_r) && scale != 1.f) {
        for (size_t k = 0; k < e_row; ++k) h_r[k] *= scale;
    }
    for (int h = 1; h < e0->streams(); ++h) {
        std::memcpy(h_r + size_t(h) * e_row, h_r, e_row * sizeof(float));
    }
    h_at[0] = e0->pos_;
    h_at[1] = e0->turn(e0->pos_);
    return true;
}

//     fused argmax / likeliest_rows_musa + 8B*t D2H ALL inside the graph (with per-slot out_row_off!)
bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t, float* host_pass_dst,
                          int slot = 0, int prev_slot = -1, float* snap_dst = nullptr, int snap_key = 0,
                          bool row0_preloaded = false) {
    cudaSetDevice(0);
    e0->end_read();
    e0->cover(e0->pos_ + t);

    if (row0_preloaded && t > 4) row0_preloaded = false;
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    const size_t r_bytes = size_t(t) * r_row * sizeof(float);
    float* h_r = gm::sym_pp_host_r(slot, size_t(t) * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, size_t(t) * 2u);
    if (!h_r || !h_at) return false;

    if (!row0_preloaded) gm::sym_pp_wait_h2d_done(0, slot);
    const float scale = e0->embed_scale();
    for (int i = row0_preloaded ? 1 : 0; i < t; ++i) {
        float* r = h_r + size_t(i) * r_row;
        if (!e0->input(tokens[i], e0->pos_ + i, r) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
        }
        for (int h = 1; h < e0->streams(); ++h) {
            std::memcpy(r + size_t(h) * e_row, r, e_row * sizeof(float));
        }
        h_at[2 * i] = e0->pos_ + i;
        h_at[2 * i + 1] = e0->turn(e0->pos_ + i);
    }

    const unsigned snap_bits = (t > 1) ? e0->snap_tokens(t) : 0u;
    e0->moe_left_ = false;
    e0->moe_left_scale_ = nullptr;
    e0->bell_ = false;
    e0->bell_defer_ = false;
    e0->rows_of_ = nullptr;
    e0->n_rows_of_ = 0;
    e0->windowed_ = (t > 1);
    e0->snap_bits_ = snap_bits;
    e0->snap_at_ = snap_dst ? snap_dst : e0->snap_;
    e0->tok_ = tokens;
    e0->reset_call();

    struct WinResetGuard {
        Engine* e;
        ~WinResetGuard() {
            e->windowed_ = false;
            e->snap_bits_ = 0;
            e->snap_at_ = e->snap_;
        }
    } wrg_win{e0};

    if (!gm::sym_pp_protect_r0(prev_slot >= 0 ? prev_slot : slot, e0->st_)) return false;
    cudaStream_t st0 = static_cast<cudaStream_t>(e0->st_);
    if (cudaMemcpyAsync(e0->r_, h_r, r_bytes, cudaMemcpyHostToDevice, st0) != cudaSuccess ||
        cudaMemcpyAsync(e0->at_, h_at, size_t(t) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    e0->begin_step(tokens, t);
    gm::sym_pp_mark_h2d_done(0, slot, e0->st_);

    bool whole_ok = e0->opt_.graphs && !e0->prompt_scratch_ && e0->can_record(t);
    for (int il = e0->lo_; il < e0->hi_ && whole_ok; ++il) {
        const Layer& L = e0->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e0->batched(L, t)));
    }
    MusaDf2G0TapDesc g0_tap{};
    const bool g0_has_df2_tap = musa_df2_g0_tap_desc(e0, g0_tap) && t <= DFlash2Drafter::kMaxRows;

    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(5 + (e0->hi_ - e0->lo_)));
        wkey.push_back(0x53594D20 | (g0_has_df2_tap ? 16 : 0)); // 'SYM ' window GPU0 namespace
        wkey.push_back(t);
        wkey.push_back(int(snap_bits));
        wkey.push_back(e0->bound_);
        wkey.push_back(snap_key);
        for (int il = e0->lo_; il < e0->hi_; ++il) wkey.push_back(e0->head_key(il, t));
    }

    sym_pp_exec_graph(e0, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e0->whole_rec_, e0->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        auto* q4_0 = dynamic_cast<Qwen4*>(e0);
        e0->whole_rec_ = true;
        e0->moe_left_ = false;
        e0->moe_left_scale_ = nullptr;
        for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
            Layer& L = e0->layers_[size_t(il)];
            e0->layer_head(L, il, t);
            if (!L.moe) continue;
            const int nxt = e0->next_layer(il);
            const bool is_g0_tap = g0_has_df2_tap && musa_df2_g0_is_tap_layer(e0, il);
            const bool allow_defer =
                (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                 !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !is_g0_tap && !q4_0->opt_.dump);
            sym_pp_window_moe_layer(e0, L, il, t, allow_defer);
        }
        flush_pending_moe_combine();
    });

    const float* g0_tap_src = g0_has_df2_tap ? g0_tap.d_cur : nullptr;
    const size_t g0_tap_bytes = g0_has_df2_tap
        ? size_t(t) * size_t(g0_tap.g0_n_taps) * size_t(e0->n_embd_) * sizeof(float)
        : 0u;
    if (!gm::sym_pp_send_r_async(slot, e0->r_, r_bytes, e0->st_, host_pass_dst, g0_tap_src, g0_tap_bytes)) {
        std::fprintf(stderr, "[herd-sym-pp] cannot send window after GPU0 verification\n");
        std::abort();
    }

    for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
        if (e0->layers_[size_t(il)].moe) e0->stats_.gpu_experts += int64_t(t) * int64_t(e0->n_used_);
    }
    std::copy(tokens, tokens + t, e0->win_tok_);
    e0->win_ = t;
    if (herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e0, e0->bound());
    }
    return true;
}

bool sym_pp_window_stage1(Engine* e1, const int32_t* tokens, int t, bool picks,
                          int slot = 0, int out_row_off = 0, float* snap_dst = nullptr, int snap_key = 0,
                          bool split_lmhead = false,
                          int push_hn_slot = -1, int prev_hn_slot = -1) {
    cudaSetDevice(1);
    e1->end_read();
    e1->cover(e1->pos_ + t);

    const size_t e_row = size_t(e1->n_embd_);
    const size_t r_row = size_t(e1->streams()) * e_row;
    const size_t r_bytes = size_t(t) * r_row * sizeof(float);
    long long* h_at = gm::sym_pp_host_at(1, slot, size_t(t) * 2u);
    if (!h_at) return false;

    gm::sym_pp_wait_h2d_done(1, slot);
    for (int i = 0; i < t; ++i) {
        h_at[2 * i] = e1->pos_ + i;
        h_at[2 * i + 1] = e1->turn(e1->pos_ + i);
    }

    const unsigned snap_bits = (t > 1) ? e1->snap_tokens(t) : 0u;
    e1->picks_ = picks;
    e1->step_picks_ = false;
    e1->moe_left_ = false;
    e1->moe_left_scale_ = nullptr;
    e1->bell_ = false;
    e1->bell_defer_ = false;
    e1->rows_of_ = nullptr;
    e1->n_rows_of_ = 0;
    e1->windowed_ = (t > 1);
    e1->snap_bits_ = snap_bits;
    e1->snap_at_ = snap_dst ? snap_dst : e1->snap_;
    e1->tok_ = tokens;
    e1->reset_call();

    struct WinResetGuard {
        Engine* e;
        ~WinResetGuard() {
            e->windowed_ = false;
            e->snap_bits_ = 0;
            e->snap_at_ = e->snap_;
        }
    } wrg_win{e1};

    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    if (cudaMemcpyAsync(e1->at_, h_at, size_t(t) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(1, slot, e1->st_);

    if (!gm::sym_pp_recv_r_async(slot, e1->r_, r_bytes, e1->st_)) return false;
    if (prev_hn_slot >= 0 && !gm::sym_pp_protect_hn1(prev_hn_slot, e1->st_)) return false;

    e1->begin_step(tokens, t);

    bool whole_ok = e1->opt_.graphs && !e1->prompt_scratch_ && e1->can_record(t);
    for (int il = e1->lo_; il < e1->hi_ && whole_ok; ++il) {
        const Layer& L = e1->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e1->batched(L, t)));
    }
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(6 + (e1->hi_ - e1->lo_)));
        wkey.push_back(0x53594D30 | (picks ? 1 : 0) | (e1->draft_ ? 4 : 0) | (split_lmhead ? 8 : 0) |
                       ((dynamic_cast<Qwen4*>(e1) && dynamic_cast<Qwen4*>(e1)->df2_) ? 16 : 0)); // 'SYM0' window GPU1 namespace
        wkey.push_back(t);
        wkey.push_back(int(snap_bits));
        wkey.push_back(e1->bound_);
        wkey.push_back(out_row_off);
        wkey.push_back(snap_key); // 0x100 + sequence and 0x200 + slot select different snapshots.
        for (int il = e1->lo_; il < e1->hi_; ++il) wkey.push_back(e1->head_key(il, t));
    }

    sym_pp_exec_graph(e1, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e1->whole_rec_, e1->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        auto* q4_1 = dynamic_cast<Qwen4*>(e1);
        e1->whole_rec_ = true;
        e1->moe_left_ = false;
        e1->moe_left_scale_ = nullptr;
        for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
            Layer& L = e1->layers_[size_t(il)];
            e1->layer_head(L, il, t);
            if (!L.moe) continue;
            const int nxt = e1->next_layer(il);
            // Wave X16-A: Narrow df2_ defer exclusion to tap layers only (matches qwen4.cpp:2341),
            // preserving deferred moe_combine on all non-tap GPU1 layers while guaranteeing tap writes.
            const bool is_df2_tap =
                (q4_1 != nullptr && q4_1->df2_ != nullptr &&
                 il < int(q4_1->df2_tap_slot_.size()) && q4_1->df2_tap_slot_[size_t(il)] >= 0);
            const bool allow_defer =
                (q4_1 != nullptr && !is_df2_tap && !q4_1->opt_.dump &&
                 (nxt < e1->hi_ ? (nxt < int(q4_1->blocks_.size()) && !q4_1->blocks_[size_t(nxt)].has_ple) : true));
            sym_pp_window_moe_layer(e1, L, il, t, allow_defer);
        }
        e1->output_rows(0, t, e1->xn_);
        flush_pending_moe_combine();
        if (e1->draft_ && e1->draft_h_from_residual() && e1->hn_) {
            const size_t dh = size_t(e1->draft_h_floats());
            (void)cudaMemcpyAsync(e1->hn_ + dh, e1->r_, size_t(t) * dh * sizeof(float),
                                  cudaMemcpyDeviceToDevice, st1);
        }
        sym_pp_gpu1_tail_logits(e1, t, picks, /*eval_logits_dst=*/false, st1, out_row_off, split_lmhead);
    });

    if (auto* q4_1_tap = dynamic_cast<Qwen4*>(e1); q4_1_tap && q4_1_tap->df2_ && t <= DFlash2Drafter::kMaxRows) {
        MusaDf2G0TapDesc g0_tap{};
        if (musa_df2_g1_tap_desc(e1, g0_tap)) {
            if (!gm::sym_pp_scatter_g0_taps_async(slot, q4_1_tap->df2_->landing(), out_row_off, t,
                                                  q4_1_tap->df2_->n_taps(), g0_tap.g0_n_taps,
                                                  g0_tap.g0_slot_ids, e1->n_embd_, e1->st_)) {
                return false;
            }
        }
    }

    if (push_hn_slot >= 0 && e1->draft_ && e1->draft_h_from_residual() && e1->hn_) {
        const size_t dh = size_t(e1->draft_h_floats());
        if (!gm::sym_pp_send_hn_to_gpu0_async(push_hn_slot, e1->hn_ + dh,
                                              size_t(t) * dh * sizeof(float), e1->st_)) {
            return false;
        }
    }

    for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
        if (e1->layers_[size_t(il)].moe) e1->stats_.gpu_experts += int64_t(t) * int64_t(e1->n_used_);
    }
    std::copy(tokens, tokens + t, e1->win_tok_);
    e1->win_ = t;
    if (herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e1, e1->bound());
    }
    return true;
}

// ============================================================================
// Wave K (Black Magic 6): 2-Stream (and multi-stream) Concurrent Native MTP
//   (BGEN --batch-mtp) on 2x MTT S80 with 100% GPU0/GPU1 Tik-Tok Window Overlap!
//   - draft_many: GPU1 runs accelerated U4 musa_q4_draft_step per live slot (8B D2H top-1)
//   - step(4-arg): overlaps slot 0 on GPU1 with slot 1 on GPU0 via dual Direct DMA mailboxes,
//                  storing per-seq GDN rollback snapshots in step_snap_[seq] (0 extra cudaMalloc!)
//   - keep_step: commits/rewinds GDN state & updates GPU1 blk.40 KV + hn_ per kept[i] in {1, 2}.
// ============================================================================
struct SymBatchMtpEntry {
    int seq = 0;
    int win_len = 1;
    int row_off = 0;
    int snap_key = 0;
    int32_t toks[2] = {0, 0};
    float* snap0 = nullptr;
    float* snap1 = nullptr;
};

struct SymBatchMtpPending {
    std::vector<SymBatchMtpEntry> entries;
};

std::mutex& sym_batch_mtp_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<Engine*, SymBatchMtpPending>& sym_batch_mtp_map() {
    static std::unordered_map<Engine*, SymBatchMtpPending> m;
    return m;
}

// Wave L3: Whole-Draft MUSA Graph for blk.40 MTP + Fused draft_rows U3 Argmax + 8B D2H!
// Shared by single-stream Engine::draft (musa_sym_pp_draft) AND 2-stream --batch-mtp (musa_sym_pp_draft_many).
// Keeps embed H2D + at_ (pos, turn) H2D strictly OUTSIDE the graph (per-slot staging prevents host overwrite races)
// and captures all ~15 blk.40 kernels + U3 truncated argmax + 8B D2H into 1 cached GPU1 cudaGraphLaunch!
bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t token, int i,
                                    Likeliest* d_dst, Likeliest* h_dst,
                                    int dst_slot, int host_slot,
                                    int split_blocks = 0,
                                    bool need_own = true,
                                    int at_slot_base = 0) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!mtp_draft_on || !e || !e->all_cached() ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe || !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst || !h_dst ||
        e->bell_ || e->card_far_ || e->opt_.dump || e->card_rows() < e->n_used_ ||
        e->basinkv_on() || e->kv_ring() > 0 || e->image_at(e->pos_ + i) ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!musa_lmhead_fused_argmax_enabled() || !out_u4 || !out_u4->is_u3 || !lds) {
        return false;
    }

    const int il = e->n_layer_;
    const int64_t pos = e->pos_ + i;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const size_t e_row = size_t(e->n_embd_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    // Protect pinned host staging buffer e->h_r_ across multi-slot async launches.
    // Wave M5-A1: Use physically disjoint h_r_[2..3] + dedicated per-slot ev_hr_slot[2] for host_slot
    // in {0, 1} when hr_cap >= 4, so upstream ungraphed draft_input_q4 (h_r_[0..1] + e->ev_hr_),
    // graphed draft_step (h_r_[2..3] + ev_hr_slot), and graphed musa_q4_draft_rows (h_r_[4..11])
    // NEVER collide or stall each other!
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int hr_cap = std::max(1, e->rows_);
    static cudaEvent_t ev_hr_slot[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    static bool ev_hr_slot_armed[2][2] = {{false, false}, {false, false}};
    const bool use_slot_ev = (host_slot >= 0 && host_slot < 2 && hr_cap >= 4);
    const int hr_slot = use_slot_ev ? (2 + host_slot) : ((host_slot >= 0) ? (host_slot % hr_cap) : 0);
    if (use_slot_ev) {
        if (!ev_hr_slot[dev_idx][host_slot]) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
                ev_hr_slot[dev_idx][host_slot] = ev;
            }
        } else if (ev_hr_slot_armed[dev_idx][host_slot]) {
            (void)cudaEventSynchronize(ev_hr_slot[dev_idx][host_slot]);
            ev_hr_slot_armed[dev_idx][host_slot] = false;
        }
    } else {
        if (!e->ev_hr_) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) e->ev_hr_ = ev;
        } else if (host_slot <= 0 || host_slot >= hr_cap) {
            (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
        }
    }
    float* h_r_ptr = e->h_r_ + size_t(hr_slot) * e_row;
    e->input(token, pos, h_r_ptr);
    if (cudaMemcpyAsync(e->cur_, h_r_ptr, e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (use_slot_ev) {
        if (ev_hr_slot[dev_idx][host_slot] &&
            cudaEventRecord(ev_hr_slot[dev_idx][host_slot], st) == cudaSuccess) {
            ev_hr_slot_armed[dev_idx][host_slot] = true;
        }
    } else if (e->ev_hr_) {
        (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);
    }

    // Update device-side (pos, turn) in e->at_ OUTSIDE the graph via 2-slot pinned staging.
    const int at_slot = at_slot_base + ((host_slot >= 0) ? (host_slot & 1) : 0);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 2u);
    if (h_at) {
        gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
        h_at[0] = pos;
        h_at[1] = e->turn(pos);
        if (cudaMemcpyAsync(e->at_, h_at, 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);
    }

    // Poka-yoke boundary guard: recorded block_attend uses e->room(1), so for i > 0 we MUST verify
    // pos = pos_ + i < e->room(1) before capturing/replaying Whole-Draft Graph (zero KV OOB!).
    // Wave M10-I: Upstream defaults opt_.window to 8 (or 4), so gate `own` copy & blk.40 `defer_head`
    // on caller-declared `need_own && (window > 2)` instead of `window <= 2` alone!
    const bool save_own = need_own && (e->opt_.window > 2);
    const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);
    const bool allow_graph = musa_draft_graph_enabled() && e->opt_.graphs && !e->prompt_scratch_ &&
                             e->can_record(1) && (pos < e->room(1)) && (h_at != nullptr);
    std::vector<int> wkey;
    if (allow_graph) {
        wkey.reserve(9);
        wkey.push_back(0x44524654); // 'DRFT' Whole-Draft Graph namespace
        wkey.push_back(e->bound_);
        wkey.push_back((i == 0) ? 0 : 1);
        wkey.push_back(e->head_key(il, 1));
        wkey.push_back(dr);
        wkey.push_back(dst_slot);
        wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
        wkey.push_back(split_blocks); // Wave M3 (O-22b): isolate split vs single-GPU Whole-Draft Graph!
        wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));
    }

    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        float* own = e->hn_ + e->hc_dim_;

        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        q4_mtp_eh_concat(e->cur_, (i == 0) ? e->hn_ : own,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        const int total_s = e->hc_;
        if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
            e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        } else {
            const int chunk = std::max(1, std::min({8, 31, e->rows_}));
            for (int s = 0; s < total_s; s += chunk) {
                const int ms = std::min(chunk, total_s - s);
                e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                       e->r_ + size_t(s) * e_row, ms);
            }
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
        e->block_attend(pos, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = defer_head;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        // Wave M3 (O-22b) + Wave M10-I: Only copy 32 KiB `own` when caller may chain i >= 1 AND window > 2.
        if (save_own) {
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        bool lm_ok = false;
        if (split_blocks > 0) {
            lm_ok = gm::sym_lmhead_run_gpu1(*out_u4, e->xn_, 1, dr, e->output_.scale, d_dst,
                                            lds, imma_work_scratch_bytes(lds_b), e->st_, split_blocks);
            if (!lm_ok && !e->recording_) {
                gm::sym_lmhead_abort_gpu0_wait(e->st_);
            }
        }
        if (!lm_ok && !gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst,
                                                 lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst, e->st_);
            }
        }
        if (cudaMemcpyAsync(h_dst, d_dst, sizeof(*h_dst), cudaMemcpyDeviceToHost, st) != cudaSuccess)
            throw std::runtime_error("failed to copy draft pick");
    });
    return true;
}

// Wave CDM-9E (E3): Transparent per-sequence field accessors over Engine::Seq (single source of truth
// eliminating redundant Engine::hold() alloc_caches/heads swaps on plain-text !basinkv && !df2 hot paths).
static inline int64_t& seq_pos_ref(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->pos_ : e->seqs_[size_t(s)].pos;
}
static inline int64_t& seq_ahead_pos_ref(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->ahead_pos_ : e->seqs_[size_t(s)].ahead_pos;
}
static inline int32_t& seq_ahead_tok_ref(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->ahead_tok_ : e->seqs_[size_t(s)].ahead_tok;
}
static inline float* seq_state_ptr(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->state_ : e->seqs_[size_t(s)].state;
}
static inline bool seq_kv_empty(const Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->kv_.empty() : e->seqs_[size_t(s)].kv.empty();
}
static inline int64_t seq_kv_rows_val(const Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->kv_rows_ : e->seqs_[size_t(s)].kv_rows;
}
static inline int64_t& seq_kv_reach_ref(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->kv_reach_ : e->seqs_[size_t(s)].kv_reach;
}
static inline const std::vector<strata::poly::Image>& seq_images_ref(const Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->images_ : e->seqs_[size_t(s)].images;
}
static inline const strata::poly::Image* seq_image_at(const Engine* e, int s, int64_t row) noexcept {
    for (const auto& im : seq_images_ref(e, s)) {
        if (row >= im.at && row < im.at + im.n) return &im;
    }
    return nullptr;
}
static inline int seq_room_key_for(int64_t pos, int n) noexcept {
    int key = 0;
    for (int64_t r = 1024; r < pos + n; r *= 2) ++key;
    return key;
}
static inline int seq_room_for(const Engine* e, int64_t pos, int n) noexcept {
    return int(std::min<int64_t>(int64_t(1024) << seq_room_key_for(pos, n), e->opt_.max_context));
}

// Wave M4-E1 + Wave N4-A: Batched Multi-Row blk.40 Whole-Draft MUSA Graph (m in [2..4] non-contiguous seqs).
// Runs ONE pass over blk.40 (~66 MiB) + ONE pass over 105 MiB U3 draft lm_head for an entire packed group
// (m=2 for B=4, m=4 for B=8), slashing 2x/4x weight reads, 29/87 kernel launches, and mid-group ev_dr sync!
// Optional hn_offs[k] in {0, 1, 2} stages device-side 4-pointer table outside graph (0 copy2, 0 graph-key blowup!).
bool sym_pp_draft_batch_fused_argmax(Qwen4* e, const int* seqs, const int32_t* tokens, int m,
                                     Likeliest* d_dst, Likeliest* h_dst,
                                     int drbt_slot = 0,
                                     bool need_own = false,
                                     const int* hn_offs = nullptr) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    static const bool batched_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCHED_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!mtp_draft_on || !batched_draft_on || !e || !seqs || !tokens || !d_dst || !h_dst ||
        m < 2 || m > 4 || !e->all_cached() ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe || !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p ||
        e->bell_ || e->card_far_ || e->opt_.dump ||
        m > e->rows_ || m * e->hc_ > e->rows_ || m > std::max(1, e->buf_rows_ / 2) ||
        e->card_rows() < m * e->n_used_ ||
        e->basinkv_on() || e->kv_ring() > 0 ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!musa_lmhead_fused_argmax_enabled() || !out_u4 || !out_u4->is_u3 || !lds) {
        return false;
    }

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const size_t e_row = size_t(e->n_embd_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const int home = e->bound_;
    struct RestoreBound {
        Engine& eng;
        int h;
        ~RestoreBound() {
            if (eng.bound_ != h) {
                try { eng.hold(h); } catch (...) {}
            }
        }
    } rb{*e, home};

    int64_t pos_arr[4] = {0, 0, 0, 0};
    int64_t turn_arr[4] = {0, 0, 0, 0};
    gm::SymMtpHPtrs h_ptrs{{nullptr, nullptr, nullptr, nullptr}};
    Engine::Row rows[4]{};
    bool row_plain[4] = {false, false, false, false};
    bool all_pos_in_room = true;
    const size_t dh = size_t(e->hc_dim_);
    const bool bound_images_empty = e->images_.empty();
    for (int k = 0; k < m; ++k) {
        const int sk = seqs[k];
        if (sk < 0 || sk >= e->sequences()) return false;
        const bool fast_no_hold = bound_images_empty && seq_images_ref(e, sk).empty();
        int64_t pk = 0;
        if (fast_no_hold) {
            pk = seq_pos_ref(e, sk);
            if (pk + 1 > e->opt_.max_context) return false;
            const int64_t kvr = seq_kv_rows_val(e, sk);
            const bool need_cover = !seq_kv_empty(e, sk) && (pk + 1 > kvr) &&
                                    !(e->opt_.kv_resident > 0 && kvr >= e->opt_.kv_resident);
            if (need_cover) {
                e->hold(sk);
                e->cover(pk + 1);
            } else {
                int64_t& reach = seq_kv_reach_ref(e, sk);
                if (pk + 1 > reach) reach = pk + 1;
            }
            if (pk >= seq_room_for(e, pk, 1)) all_pos_in_room = false;
            turn_arr[k] = pk;
            row_plain[k] = true;
        } else {
            e->hold(sk);
            pk = e->pos_;
            if (pk + 1 > e->opt_.max_context || e->image_at(pk)) return false;
            e->cover(pk + 1);
            if (pk >= e->room(1)) all_pos_in_room = false;
            turn_arr[k] = e->turn(pk);
            row_plain[k] = false;
        }
        pos_arr[k] = pk;
        const float* hn_k = e->seq_state(sk, e->hn_);
        if (!hn_k) return false;
        const int hoff = (hn_offs && hn_offs[k] >= 0 && hn_offs[k] <= 2) ? hn_offs[k] : 0;
        h_ptrs.p[k] = hn_k + size_t(hoff) * dh;
        rows[k] = {sk, pk, nullptr};
    }

    // Host staging strictly OUTSIDE the graph: 1x m*e_row H2D for embeddings + 1x 2*m H2D for at_.
    // Wave M10-C (P0-1): Isolate DRBT h_r_ into dedicated [12..19] (2 ping-pong x 4 rows) with
    // per-slot events and dedicate host_at slots [4..5], completely disjoint from draft_input_q4 [0..1],
    // DRFT [2..3], DRWR/DRW2 [4..11] (at [2..3]), and stage1 (at [0..1])!
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int slot_bit = drbt_slot & 1;
    constexpr int kDrbtHrBase = 12;
    constexpr int kDrbtHrStride = 4;
    const size_t hr_total_rows = size_t(std::max(1, e->buf_rows_)) * size_t(std::max(1, e->hc_));
    const bool use_drbt_hr = (hr_total_rows >= size_t(kDrbtHrBase + 2 * kDrbtHrStride));
    static cudaEvent_t ev_drbt_hr[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    static bool ev_drbt_hr_armed[2][2] = {{false, false}, {false, false}};
    if (use_drbt_hr) {
        if (!ev_drbt_hr[dev_idx][slot_bit]) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
                ev_drbt_hr[dev_idx][slot_bit] = ev;
            }
        } else if (ev_drbt_hr_armed[dev_idx][slot_bit]) {
            (void)cudaEventSynchronize(ev_drbt_hr[dev_idx][slot_bit]);
            ev_drbt_hr_armed[dev_idx][slot_bit] = false;
        }
    } else {
        if (!e->ev_hr_) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) e->ev_hr_ = ev;
        } else {
            (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
        }
    }
    const size_t hr_row_off = use_drbt_hr ? size_t(kDrbtHrBase + slot_bit * kDrbtHrStride) : 0u;
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    for (int k = 0; k < m; ++k) {
        if (row_plain[k]) {
            if (tokens[k] < 0 || tokens[k] >= e->n_vocab_) return false;
            e->embed(tokens[k], h_r_dst + size_t(k) * e_row);
        } else {
            e->hold(seqs[k]);
            e->input(tokens[k], pos_arr[k], h_r_dst + size_t(k) * e_row);
        }
    }
    if (cudaMemcpyAsync(e->cur_, h_r_dst, size_t(m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (use_drbt_hr) {
        if (ev_drbt_hr[dev_idx][slot_bit] &&
            cudaEventRecord(ev_drbt_hr[dev_idx][slot_bit], st) == cudaSuccess) {
            ev_drbt_hr_armed[dev_idx][slot_bit] = true;
        }
    } else if (e->ev_hr_) {
        (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);
    }

    const int at_slot = 4 + slot_bit;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(m) * 2u);
    if (!h_at) return false;
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    for (int k = 0; k < m; ++k) {
        h_at[2 * k] = pos_arr[k];
        h_at[2 * k + 1] = turn_arr[k];
    }
    if (cudaMemcpyAsync(e->at_, h_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    // Wave N4-A: When caller passes hn_offs (deferred zero-copy2), stage 4-pointer table to fixed
    // device address drbt_hptrs_d[slot_bit] OUTSIDE the graph so DRBT keeps 1 constant graph key per slot_bit
    // (ZERO 16x hn_off_mask graph-key blowup, ZERO eager copy2!).
    const float* const* d_h_ptrs = nullptr;
    if (hn_offs != nullptr) {
        if (!gm::sym_pp_stage_drbt_hptrs(slot_bit, h_ptrs, e->st_, &d_h_ptrs)) {
            return false;
        }
    }

    const bool save_own = need_own && (e->opt_.window > 2);
    const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);
    const bool allow_graph = musa_draft_graph_enabled() && e->opt_.graphs && !e->prompt_scratch_ &&
                             e->can_record(m) && all_pos_in_room;
    thread_local std::vector<int> wkey;
    wkey.clear();
    if (allow_graph) {
        wkey.reserve(size_t(9 + 2 * m));
        wkey.push_back(0x44524254); // 'DRBT' Batched Multi-Row Whole-Draft Graph namespace
        wkey.push_back(m);
        wkey.push_back(dr);
        wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
        wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0) | (d_h_ptrs ? (4 | (slot_bit << 3)) : 0));
        const uintptr_t d_dst_u = reinterpret_cast<uintptr_t>(d_dst);
        const uintptr_t h_dst_u = reinterpret_cast<uintptr_t>(h_dst);
        wkey.push_back(static_cast<int>(d_dst_u & 0xFFFFFFFFu));
        wkey.push_back(static_cast<int>((d_dst_u >> 32) & 0xFFFFFFFFu));
        wkey.push_back(static_cast<int>(h_dst_u & 0xFFFFFFFFu));
        wkey.push_back(static_cast<int>((h_dst_u >> 32) & 0xFFFFFFFFu));
        const bool direct_head_key = !e->basinkv_on() && !e->blocks_[size_t(il)].gdn;
        const int64_t keep_pos = e->pos_;
        for (int k = 0; k < m; ++k) {
            wkey.push_back(seqs[k]);
            if (direct_head_key) {
                wkey.push_back(seq_room_key_for(pos_arr[k], 1));
            } else {
                e->pos_ = pos_arr[k];
                wkey.push_back(e->head_key(il, 1));
            }
        }
        if (!direct_head_key) e->pos_ = keep_pos;
    }

    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        struct RowsOfResetGuard {
            Engine* ep;
            ~RowsOfResetGuard() {
                ep->rows_of_ = nullptr;
                ep->n_rows_of_ = 0;
            }
        } rorg{e};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];

        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        const int total_s = m * e->hc_;
        bool dproj_fused_done = false;
        if (d_h_ptrs && e->n_embd_ == 2048 && total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
            if (const auto* u8_dproj = gm::imma_lookup_u8(e->d_proj_.p)) {
                gm::ImmaCompactX dproj_cx{};
                if (lds &&
                    gm::imma_u8_eh_concat_compact_4096_dptrs(
                        e->cur_, d_h_ptrs,
                        static_cast<const float*>(e->d_enorm_.p),
                        static_cast<const float*>(e->d_hnorm_.p),
                        e->n_embd_, e->hc_, m, e->rms_eps_,
                        lds, imma_work_scratch_bytes(lds_b), e->st_, &dproj_cx) &&
                    gm::imma_u8_decode_prequant(*u8_dproj, dproj_cx, e->r_, e->st_, e->d_proj_.scale)) {
                    dproj_fused_done = true;
                }
            }
        }
        if (!dproj_fused_done) {
            const bool eh_ok = d_h_ptrs
                ? gm::sym_mtp_eh_concat_dptrs(e->cur_, d_h_ptrs,
                                              static_cast<const float*>(e->d_enorm_.p),
                                              static_cast<const float*>(e->d_hnorm_.p),
                                              e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_)
                : gm::sym_mtp_eh_concat_ptrs(e->cur_, h_ptrs,
                                             static_cast<const float*>(e->d_enorm_.p),
                                             static_cast<const float*>(e->d_hnorm_.p),
                                             e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_);
            if (!eh_ok) {
                throw std::runtime_error("sym_pp_draft_batch_fused_argmax: sym_mtp_eh_concat failed");
            }
            if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, m);
        e->rows_of_ = rows;
        e->n_rows_of_ = m;
        e->block_attend(0, m);
        // Immediately clear rows_of_ after block_attend so moe_shared/moe_card unlock SharedAppend + m=2/4 Dedup!
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, m);
        e->moe_router(L, m);
        e->moe_shared(L, il, m);
        e->tok_ = nullptr;
        // Wave M10-C (P1-1a) + Wave M10-I: Fuse blk.40 MoE combine into d_hc_head_ GR_READ when !save_own
        // (single-step batched MTP never chains i >= 1 and never reads own_k even with default window=8).
        g_allow_defer_moe_combine = defer_head;
        if (!e->moe_card(L, il, m, false, -1, 0, false)) {
            if (e->moe(L, il, m)) e->moe_add(m);
        }
        e->layer_tail(L, il, m);
        g_allow_defer_moe_combine = false;
        if (save_own) {
            flush_pending_moe_combine();
            for (int k = 0; k < m; ++k) {
                float* own_k = e->seq_state(seqs[k], e->hn_) + e->hc_dim_;
                (void)cudaMemcpyAsync(own_k, e->r_ + size_t(k) * size_t(e->hc_dim_),
                                      size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, m);
        flush_pending_moe_combine();

        // Multi-stream batched draft runs strictly on GPU1 (never split_lmhead while GPU0 is busy!).
        if (!gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, m, d_dst,
                                       lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, m, e->xq_);
            e->finish_logits(e->logits_, m);
            if (!gm::likeliest_rows_musa(e->logits_, dr, m, d_dst,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                for (int k = 0; k < m; ++k) {
                    likeliest(e->logits_ + size_t(k) * size_t(dr), dr, d_dst + k, e->st_);
                }
            }
        }
        (void)cudaMemcpyAsync(h_dst, d_dst, size_t(m) * sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
    });
    return true;
}

// Wave L5 + Wave M10-N3: Whole-Draft-Rows MUSA Graph for Qwen4::draft_rows + 4-slot h_r_ ring!
// Captures keep(2) hit commit path (eh_concat + d_proj + gr_read + block_rows + hn copy) into 1 cached
// GPU1 MUSA Graph, while rotating 4 single-row slots (h_r_[4..7], at_slot {2,3,6,7}) for m==1 so B=8
// k_hit>=3 never stalls on ring.ev, and 2 wide 4-row slots (h_r_[4..7]/[8..11], at_slot {2,3}) for m>=2!
struct MusaDraftRowsHrRing {
    cudaEvent_t ev[4] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t ev_wide[2] = {nullptr, nullptr};
    bool ev_armed[4] = {false, false, false, false};
    bool ev_wide_armed[2] = {false, false};
    int next_slot = 0;
    int next_wide = 0;
};

MusaDraftRowsHrRing& draft_rows_hr_ring(int dev) noexcept {
    static MusaDraftRowsHrRing ring[2];
    return ring[(dev != 0) ? 1 : 0];
}

// Draft graphs only carry a scalar turn. A pooled image block needs three RoPE axes.
bool musa_q4_draft_index_needs_axes(const Qwen4* e, int64_t pos) noexcept {
    const int block = e->blocks_[size_t(e->n_layer_)].idx_block;
    if (block <= 0 || pos % block != block - 1) return false;
    const int64_t first = pos - (block - 1);
    return std::any_of(e->images_.begin(), e->images_.end(), [first, pos](const auto& image) {
        return image.at <= pos && image.at + image.n > first;
    });
}

void musa_q4_draft_rows(Qwen4* e, const int32_t* tokens, int first, int n) {
    if (!musa_draft_rows_graph_enabled() || !e || !tokens || first < 0 || n < 0 ||
        !e->block_layer_ || !e->opt_.graphs || e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        e->basinkv_on() || e->kv_ring() > 0 || !e->h_r_ || !e->cur_ || !e->at_ || !e->hn_ ||
        !e->gr_xn_ || !e->r_ || !e->d_enorm_.p || !e->d_hnorm_.p ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->blocks_.size())) {
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }
    const size_t dh = size_t(e->hc_dim_);
    if (first >= n) {
        copy2(e->hn_ + size_t(n) * dh, e->hn_, e->hc_dim_, nullptr, nullptr, 0, e->st_);
        e->ahead_pos_ = -1;
        return;
    }
    constexpr int kDraftRowsMaxM = 4;
    constexpr int kDraftRowsHrBase = 4; // Physically disjoint from draft_step (h_r_[0..1]) & draft_input_q4 (h_r_[0..3])!
    const int m = n - first;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (m < 1 || m > kDraftRowsMaxM || m > step_cap || !e->can_record(m) || (e->pos_ + first + m - 1 >= e->room(m))) {
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }
    for (int j = 0; j < m; ++j) {
        const int32_t tok = tokens[first + j];
        const int64_t pos = e->pos_ + first + j;
        if (tok < 0 || tok >= e->n_vocab_ || e->image_at(pos) || musa_q4_draft_index_needs_axes(e, pos)) {
            original_q4_draft_rows(e, tokens, first, n);
            return;
        }
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    auto& ring = draft_rows_hr_ring(dev_idx);
    // Wave M10-N3 (Tier A): Use 4 single-row slots (h_r_[4..7], at_slot {2,3,6,7}) when m==1 so B=8
    // k_hit>=3 avoids mid-group CPU event stalls; keep 2 wide 4-row slots (h_r_[4..7]/[8..11], at_slot {2,3}) for m>=2.
    const bool four_slot_m1 = (m == 1) && (e->rows_ >= kDraftRowsHrBase + 4);
    const bool two_slot_wide = (!four_slot_m1) && (e->rows_ >= kDraftRowsHrBase + 2 * kDraftRowsMaxM);
    const int hr_slot = four_slot_m1 ? (ring.next_slot & 3) : (two_slot_wide ? (ring.next_wide & 1) : 0);
    // Maps hr_slot {0,1,2,3} -> at_slot {2,3,6,7}: disjoint from stage1 [0..1] & DRBT [4..5]!
    const int at_slot = 2 + hr_slot + (hr_slot & 2);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(m) * 2u);
    if (!h_at) {
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        ~DevGuard() { cudaSetDevice(dev); }
    } dg{prev_dev};

    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    const size_t e_row = size_t(e->n_embd_);
    if (four_slot_m1) {
        if (!ring.ev[hr_slot]) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) ring.ev[hr_slot] = ev;
        } else if (ring.ev_armed[hr_slot]) {
            (void)cudaEventSynchronize(ring.ev[hr_slot]);
            ring.ev_armed[hr_slot] = false;
        }
        // Guard against prior wide-slot-0 (h_r_[4..7]) H2D still in flight.
        if (ring.ev_wide[0] && ring.ev_wide_armed[0]) {
            (void)cudaEventSynchronize(ring.ev_wide[0]);
            ring.ev_wide_armed[0] = false;
        }
    } else if (two_slot_wide) {
        if (!ring.ev_wide[hr_slot]) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) ring.ev_wide[hr_slot] = ev;
        } else if (ring.ev_wide_armed[hr_slot]) {
            (void)cudaEventSynchronize(ring.ev_wide[hr_slot]);
            ring.ev_wide_armed[hr_slot] = false;
        }
        // Wide slot 0 shares h_r_[4..7] with 4-slot m==1 ring: wait for any in-flight narrow DMA.
        if (hr_slot == 0) {
            for (int s = 0; s < 4; ++s) {
                if (ring.ev[s] && ring.ev_armed[s]) {
                    (void)cudaEventSynchronize(ring.ev[s]);
                    ring.ev_armed[s] = false;
                }
            }
        }
    } else {
        // When falling back to shared low slot 0 (rows_ < 8/12), sync e->ev_hr_ against draft_step / draft_input_q4.
        if (e->ev_hr_) {
            (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
        }
    }
    const size_t hr_row_off = four_slot_m1 ? size_t(kDraftRowsHrBase + hr_slot)
                                           : (two_slot_wide ? size_t(kDraftRowsHrBase + hr_slot * kDraftRowsMaxM) : 0u);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    for (int j = 0; j < m; ++j) {
        e->input(tokens[first + j], e->pos_ + first + j, h_r_dst + size_t(j) * e_row);
    }
    if (cudaMemcpyAsync(e->cur_, h_r_dst, size_t(m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev_dev);
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }
    if (four_slot_m1) {
        if (ring.ev[hr_slot] && cudaEventRecord(ring.ev[hr_slot], st) == cudaSuccess) {
            ring.ev_armed[hr_slot] = true;
        }
        ring.next_slot = (ring.next_slot + 1) & 3;
    } else if (two_slot_wide) {
        if (ring.ev_wide[hr_slot] && cudaEventRecord(ring.ev_wide[hr_slot], st) == cudaSuccess) {
            ring.ev_wide_armed[hr_slot] = true;
        }
        ring.next_wide ^= 1;
    } else if (e->ev_hr_) {
        (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);
    }

    // Stage device-side (pos, turn) OUTSIDE the graph using dedicated draft_rows at_slot ({2,3,6,7})!
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    for (int j = 0; j < m; ++j) {
        const int64_t p = e->pos_ + first + j;
        h_at[2 * j] = p;
        h_at[2 * j + 1] = e->turn(p);
    }
    if (cudaMemcpyAsync(e->at_, h_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev_dev);
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    const int il = e->n_layer_;
    std::vector<int> wkey;
    wkey.reserve(6);
    wkey.push_back(0x44525752); // 'DRWR' Whole-Draft-Rows Graph namespace
    wkey.push_back(e->bound_);
    wkey.push_back(first);
    wkey.push_back(n);
    wkey.push_back(e->head_key(il, m));
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        auto& B = e->blocks_[size_t(il)];
        q4_mtp_eh_concat(e->cur_, e->hn_ + size_t(first) * dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_);
        const int total_s = m * e->hc_;
        if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
            e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        } else {
            const int chunk = std::max(1, std::min({8, 31, e->rows_}));
            for (int s = 0; s < total_s; s += chunk) {
                const int ms = std::min(chunk, total_s - s);
                e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                       e->r_ + size_t(s) * e_row, ms);
            }
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, m);
        e->block_rows(e->pos_ + first, m);
        copy2(e->hn_ + size_t(n) * dh, e->hn_, e->hc_dim_, nullptr, nullptr, 0, e->st_);
    });
    e->ahead_pos_ = -1;
}

// Wave M10-N3 (Tier B) + Wave N4-A: Batched Multi-Row blk.40 Commit Graph ('DRWB', 0x44525742) for k_hit in [1..4]
// packed-MTP hit slots (kept==2, first==1). Optional skip_hn_copy=true omits trailing copy2(hn+2*dh -> hn)
// when immediately consumed via DRBT device-side hn_off pointer table (0 copy2, 0-ULP!).
bool sym_pp_draft_rows_batch(Qwen4* e, const int* seqs, const int32_t* toks_at_1, int m,
                             bool skip_hn_copy = false) {
    static const bool batched_drwr_on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCHED_DRAFT_ROWS");
        return !(v && v[0] == '0');
    }();
    constexpr int kDraftRowsMaxM = 4;
    constexpr int kDraftRowsHrBase = 4;
    if (!batched_drwr_on || !e || !seqs || !toks_at_1 || m < 1 || m > kDraftRowsMaxM ||
        !e->block_layer_ || e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        e->basinkv_on() || e->kv_ring() > 0 || !e->h_r_ || !e->cur_ || !e->at_ || !e->hn_ ||
        !e->gr_xn_ || !e->r_ || !e->d_enorm_.p || !e->d_hnorm_.p ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->blocks_.size()) ||
          m > e->rows_ || m * e->hc_ > e->rows_ || m > std::max(1, e->buf_rows_ / 2)) {
        return false;
    }
    if (m > 1 && (!herd_q4_saw4_draft_rows_ready ||
                  !herd_q4_saw4_draft_rows_ready(static_cast<const Engine*>(e), m))) {
        return false;
    }

    const int il = e->n_layer_;
    const size_t dh = size_t(e->hc_dim_);
    const size_t e_row = size_t(e->n_embd_);
    const int dev_idx = (e->device_ != 0) ? 1 : 0;

    const int home = e->bound_;
    struct RestoreBound {
        Engine& eng;
        int h;
        ~RestoreBound() {
            if (eng.bound_ != h) {
                try { eng.hold(h); } catch (...) {}
            }
        }
    } rb{*e, home};

    int64_t pos1_arr[4] = {0, 0, 0, 0};
    int64_t turn1_arr[4] = {0, 0, 0, 0};
    gm::SymMtpHPtrs h_ptrs{{nullptr, nullptr, nullptr, nullptr}};
    float* hn_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
    Engine::Row rows[4]{};
    bool row_plain[4] = {false, false, false, false};
    // Wave CDM-9E (E3): For m >= 2 plain-text hits within pre-mapped kv_rows_, bypass redundant
    // Engine::hold() alloc_caches/heads swaps; conservatively retain hold(seqs[0]) for m == 1 direct attn_store!
    const bool allow_no_hold = (m >= 2) && e->images_.empty();
    for (int k = 0; k < m; ++k) {
        const int sk = seqs[k];
        if (sk < 0 || sk >= e->sequences()) return false;
        const int32_t tok = toks_at_1[k];
        if (tok < 0 || tok >= e->n_vocab_) return false;
        const bool fast_no_hold = allow_no_hold && seq_images_ref(e, sk).empty();
        int64_t p1 = 0;
        if (fast_no_hold) {
            p1 = seq_pos_ref(e, sk) + 1;
            if (p1 >= e->opt_.max_context) return false;
            const int64_t kvr = seq_kv_rows_val(e, sk);
            const bool need_cover = !seq_kv_empty(e, sk) && (p1 + 1 > kvr) &&
                                    !(e->opt_.kv_resident > 0 && kvr >= e->opt_.kv_resident);
            if (need_cover) {
                e->hold(sk);
                e->cover(p1 + 1);
            } else {
                int64_t& reach = seq_kv_reach_ref(e, sk);
                if (p1 + 1 > reach) reach = p1 + 1;
            }
            if (p1 >= seq_room_for(e, p1, 1)) return false;
            turn1_arr[k] = p1;
            row_plain[k] = true;
        } else {
            e->hold(sk);
            p1 = e->pos_ + 1;
            if (p1 >= e->opt_.max_context || e->image_at(p1) || musa_q4_draft_index_needs_axes(e, p1)) return false;
            e->cover(p1 + 1);
            if (p1 >= e->room(1)) return false;
            turn1_arr[k] = e->turn(p1);
            row_plain[k] = false;
        }
        float* hn_k = e->seq_state(sk, e->hn_);
        if (!hn_k) return false;
        pos1_arr[k] = p1;
        hn_ptrs[k] = hn_k;
        h_ptrs.p[k] = hn_k + dh; // first == 1 -> read hn[1]!
        rows[k] = {sk, p1, nullptr};
    }

    auto& ring = draft_rows_hr_ring(dev_idx);
    const bool two_slot_wide = (e->rows_ >= kDraftRowsHrBase + 2 * kDraftRowsMaxM);
    const int wide_slot = two_slot_wide ? (ring.next_wide & 1) : 0;
    const int at_slot = 2 + wide_slot; // Dedicated draft_rows host_at slots [2..3], disjoint from stage1 [0..1] & DRBT [4..5]!
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(m) * 2u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        ~DevGuard() { cudaSetDevice(dev); }
    } dg{prev_dev};

    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    if (two_slot_wide) {
        if (!ring.ev_wide[wide_slot]) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) ring.ev_wide[wide_slot] = ev;
        } else if (ring.ev_wide_armed[wide_slot]) {
            (void)cudaEventSynchronize(ring.ev_wide[wide_slot]);
            ring.ev_wide_armed[wide_slot] = false;
        }
        if (wide_slot == 0) {
            for (int s = 0; s < 4; ++s) {
                if (ring.ev[s] && ring.ev_armed[s]) {
                    (void)cudaEventSynchronize(ring.ev[s]);
                    ring.ev_armed[s] = false;
                }
            }
        }
    } else if (e->ev_hr_) {
        (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
    }

    const size_t hr_row_off = two_slot_wide ? size_t(kDraftRowsHrBase + wide_slot * kDraftRowsMaxM) : 0u;
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    for (int k = 0; k < m; ++k) {
        if (row_plain[k]) {
            e->embed(toks_at_1[k], h_r_dst + size_t(k) * e_row);
        } else {
            e->hold(seqs[k]);
            e->input(toks_at_1[k], pos1_arr[k], h_r_dst + size_t(k) * e_row);
        }
    }
    if (cudaMemcpyAsync(e->cur_, h_r_dst, size_t(m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (two_slot_wide) {
        if (ring.ev_wide[wide_slot] && cudaEventRecord(ring.ev_wide[wide_slot], st) == cudaSuccess) {
            ring.ev_wide_armed[wide_slot] = true;
        }
        ring.next_wide ^= 1;
    } else if (e->ev_hr_) {
        (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);
    }

    // Stage device-side (pos+1, turn(pos+1)) OUTSIDE the graph via at_slot [2..3].
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    for (int k = 0; k < m; ++k) {
        h_at[2 * k] = pos1_arr[k];
        h_at[2 * k + 1] = turn1_arr[k];
    }
    if (cudaMemcpyAsync(e->at_, h_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const bool allow_graph = musa_draft_rows_graph_enabled() && e->opt_.graphs && e->can_record(m);
    thread_local std::vector<int> wkey;
    wkey.clear();
    if (allow_graph) {
        wkey.reserve(size_t(3 + 2 * m));
        wkey.push_back(0x44525742); // 'DRWB' Batched Whole-Draft-Rows Graph namespace
        wkey.push_back(m);
        wkey.push_back(((e->prompt_lent_ || e->work_lent_) ? 1 : 0) | (skip_hn_copy ? 2 : 0));
        const bool direct_head_key = !e->basinkv_on() && !e->blocks_[size_t(il)].gdn;
        const int64_t keep_pos = e->pos_;
        for (int k = 0; k < m; ++k) {
            wkey.push_back(seqs[k]);
            if (direct_head_key) {
                wkey.push_back(seq_room_key_for(pos1_arr[k], 1));
            } else {
                e->pos_ = pos1_arr[k];
                wkey.push_back(e->head_key(il, 1));
            }
        }
        if (!direct_head_key) e->pos_ = keep_pos;
    }

    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        struct RowsOfResetGuard {
            Engine* ep;
            ~RowsOfResetGuard() {
                ep->rows_of_ = nullptr;
                ep->n_rows_of_ = 0;
            }
        } rorg{e};
        e->whole_rec_ = e->recording_;

        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        auto& B = e->blocks_[size_t(il)];
        const int total_s = m * e->hc_;
        bool dproj_fused_done = false;
        if (e->n_embd_ == 2048 && total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_) && lds) {
            if (const auto* u8_dproj = gm::imma_lookup_u8(e->d_proj_.p)) {
                gm::ImmaEhHPtrs4 eh_ptrs{{h_ptrs.p[0], h_ptrs.p[1], h_ptrs.p[2], h_ptrs.p[3]}};
                gm::ImmaCompactX dproj_cx{};
                if (gm::imma_u8_eh_concat_compact_4096_ptrs(
                        e->cur_, eh_ptrs,
                        static_cast<const float*>(e->d_enorm_.p),
                        static_cast<const float*>(e->d_hnorm_.p),
                        e->n_embd_, e->hc_, m, e->rms_eps_,
                        lds, imma_work_scratch_bytes(lds_b), e->st_, &dproj_cx) &&
                    gm::imma_u8_decode_prequant(*u8_dproj, dproj_cx, e->r_, e->st_, e->d_proj_.scale)) {
                    dproj_fused_done = true;
                }
            }
        }
        if (!dproj_fused_done) {
            if (!gm::sym_mtp_eh_concat_ptrs(e->cur_, h_ptrs,
                                            static_cast<const float*>(e->d_enorm_.p),
                                            static_cast<const float*>(e->d_hnorm_.p),
                                            e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_)) {
                throw std::runtime_error("sym_pp_draft_rows_batch: sym_mtp_eh_concat_ptrs failed");
            }
            if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, m);
        e->rows_of_ = rows;
        e->n_rows_of_ = m;
        if (B.idx_block > 0 && !e->basinkv_on()) {
            e->lin(B.idx_k_proj, e->xn_, e->idx_kraw_, m);
            strata::poly::Q4IdxSeqs iseq;
            for (int k = 0; k < m; ++k) {
                iseq.raw_ring[k] = static_cast<float*>(e->seq_buf(seqs[k], B.idx_raw_ring));
                iseq.pool[k] = static_cast<float*>(e->seq_buf(seqs[k], B.idx_pool));
            }
            strata::poly::q4_idx_store_pool_seqs(e->idx_kraw_, static_cast<const float*>(B.idx_k_norm.p),
                                                 iseq, e->at_, e->idx_dim_, B.idx_block, e->n_rot_,
                                                 e->theta_scale_, e->sections_, m, e->rms_eps_, e->st_);
        }
        // A direct single-row store uses its host position, not the staged at_.
        e->attn_store(B, pos1_arr[0], m);
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;
        if (!skip_hn_copy) {
            for (int k = 0; k < m; ++k) {
                copy2(hn_ptrs[k] + 2u * dh, hn_ptrs[k], e->hc_dim_, nullptr, nullptr, 0, e->st_);
            }
        }
    });
    return true;
}

bool musa_drw2_graph_enabled() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_DRW2_GRAPH");
        return !(v && v[0] == '0');
    }();
    return enabled;
}

bool musa_drw2_fuse_prep_enabled() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_DRW2_FUSE_PREP");
        if (!v || !v[0]) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "[herd-grouped-moe] invalid HERD_MUSA_DRW2_FUSE_PREP='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return enabled;
}

bool musa_drw2b_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DRW2B");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "[herd-grouped-moe] invalid HERD_MUSA_DRW2B='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return enabled;
}

// Wave X9-B: Merged Packed Whole-Draft-Rows (DRWB, hit_n in [1..4]) + Batched Whole-Draft-Step
// (DRBT, sub_m in [2..4]) single GPU1 MUSA Graph ('DR2B', 0x44523242).
// Layout: rows [0..hit_n-1] commit accepted draft tokens into blk.40 KV+idx_k; rows [hit_n..hit_n+sub_m-1]
// Wave X21-C: Fail-closed toggle for single-pass DRW2B_R16 (hit_n<=8, sub_m<=8, tot_m<=16),
// eliminating duplicate 198.7 MB lm_head + ~220 MB blk.40 MoE reads vs 2xDRW2B at B=16.
inline bool musa_drw2b_singlepass_r16_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DRW2B_SINGLEPASS_R16");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-sym-pp] invalid HERD_MUSA_DRW2B_SINGLEPASS_R16='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// Wave X24-A: Fail-closed toggle enabling whole_rec_=true inside sym_pp_draft_rows_and_batch_fused_argmax
// even when allow_graph==false (eager draft), restoring Wave G1 musa_moe_router, SharedAppend,
// moe_sum_later, and deferred MoE combine into d_hc_head_ GR.
inline bool musa_drw2b_eager_whole_rec_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_DRW2B_EAGER_WHOLE_REC");
    if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-sym-pp] invalid HERD_MUSA_DRW2B_EAGER_WHOLE_REC='%s' "
                 "(expected 1|0); refusing to guess\n",
                 v);
    std::abort();
}

// Wave X35-B: Fail-closed opt-in toggle coalescing DRW2B 3x H2D (cur_, at_, hptrs) into 1x contiguous 131456 B H2D.
// Default OFF after S80 b16_288 ABAB clean check (OFF avg 320.25 vs ON avg 316.66 tok/s despite h2d 0.421->0.193 ms
// and b4_mix +8.5 tok/s; cold d_drw2b_combo page + fixed 131KB copy offset the H2D win at B=16); retained opt-in.
inline bool musa_drw2b_combo_h2d_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_DRW2B_COMBO_H2D");
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-pp] invalid HERD_MUSA_DRW2B_COMBO_H2D='%s' "
                 "(expected 1|0); refusing to guess\n",
                 v);
    std::abort();
}

// Wave X35-B: Fail-closed opt-in toggle offloading DRW2B 64B picks D2H onto GPU1 dma_st[1].
// Default OFF after S80 A/B showed dma_st[1] waiting on st1 serialized dual-GPU P2P transfers (st1 +1.04 ms);
// retained fail-closed opt-in.
inline bool musa_drw2b_d2h_stream_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_DRW2B_D2H_STREAM");
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-pp] invalid HERD_MUSA_DRW2B_D2H_STREAM='%s' "
                 "(expected 1|0); refusing to guess\n",
                 v);
    std::abort();
}

// run draft forward + 131K U3 LM-head argmax. Eliminates duplicate 8.4 MB d_proj + 2.6 MB hc_attn +
// 4 MB QSA KV/idx_k weight reads, inter-graph drain, and ~10 serial launches/beat (0-ULP, 0 extra VRAM).
// Wave X21-C: Extended to hit_n in [1..8], sub_m in [2..8], tot_m in [3..16] for single-pass B=16 DRW2B_R16.
bool sym_pp_draft_rows_and_batch_fused_argmax(Qwen4* e,
                                              const int* hit_seqs, const int32_t* hit_toks,
                                              const int64_t* hit_pos, int hit_n,
                                              const int* sub_seqs, const int32_t* sub_toks,
                                              const int* sub_hn_offs, int sub_m,
                                              Likeliest* d_dst, Likeliest* h_dst,
                                              int drbt_slot = 0,
                                              bool allow_graph = true) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    static const bool batched_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCHED_DRAFT");
        return !(v && v[0] == '0');
    }();
    static const bool batched_drwr_on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCHED_DRAFT_ROWS");
        return !(v && v[0] == '0');
    }();
    static const bool fp16_kv_env_on = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_FP16_KV");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    if (!musa_drw2b_enabled() || !mtp_draft_on || !batched_draft_on || !batched_drwr_on || !fp16_kv_env_on ||
        !musa_draft_graph_enabled() ||
        !herd_q4_drw2b_prep_all || !herd_q4_drw2b_attend_sub ||
        !e || !hit_seqs || !hit_toks || !hit_pos || !sub_seqs || !sub_toks || !d_dst || !h_dst ||
        hit_n < 1 || hit_n > 8 || sub_m < 2 || sub_m > 8) {
        return false;
    }
    const int tot_m = hit_n + sub_m;
    if (tot_m < 3 || tot_m > 16 ||
        !e->all_cached() || !e->block_layer_ || !e->opt_.graphs ||
        e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        e->prompt_lent_ || e->work_lent_ ||
        e->bell_ || e->card_far_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->images_.empty() ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        e->blocks_[size_t(e->n_layer_)].gdn ||
        e->n_embd_ != 2048 || e->head_dim_ != 256 || e->hc_ <= 0 ||
        e->blocks_[size_t(e->n_layer_)].idx_block > 31 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p ||
        tot_m > e->buf_rows_ || tot_m * e->hc_ > e->rows_ ||
        sub_m * e->n_used_ > e->card_rows() ||
        !e->can_record(tot_m) ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    const auto* u8_dproj = gm::imma_lookup_u8(e->d_proj_.p);
    const int total_s = tot_m * e->hc_;
    if (!musa_lmhead_fused_argmax_enabled() || !out_u4 || !out_u4->is_u3 || !lds || !u8_dproj ||
        total_s > 64) {
        return false;
    }
    static const bool eh_compact_env_on = [] {
        const char* v = std::getenv("HERD_MUSA_U8_EH_COMPACT");
        return !(v && v[0] == '0');
    }();
    const size_t work_b = imma_work_scratch_bytes(lds_b);
    const bool gr_xn_fits = (tot_m <= std::max(1, e->buf_rows_ / 2));
    if (!gr_xn_fits && (!eh_compact_env_on || gm::imma_compact_x_bytes(4096, total_s) > work_b)) {
        return false;
    }

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int slot_bit = drbt_slot & 1;

    const int home = e->bound_;
    struct RestoreBound {
        Engine& eng;
        int h;
        ~RestoreBound() {
            if (eng.bound_ != h) {
                try { eng.hold(h); } catch (...) {}
            }
        }
    } rb{*e, home};

    int64_t all_pos[16] = {};
    int64_t all_turn[16] = {};
    gm::SymMtpHPtrs16 h_ptrs16{};
    Engine::Row all_rows[16]{};

    for (int k = 0; k < hit_n; ++k) {
        const int sk = hit_seqs[k];
        const int64_t pk = hit_pos[k];
        if (sk < 0 || sk >= e->sequences() || hit_toks[k] < 0 || hit_toks[k] >= e->n_vocab_) return false;
        if (!seq_images_ref(e, sk).empty() || pk < 0 || pk + 1 > e->opt_.max_context) return false;
        if (musa_q4_draft_index_needs_axes(e, pk)) return false;
        const int64_t kvr = seq_kv_rows_val(e, sk);
        const bool need_cover = !seq_kv_empty(e, sk) && (pk + 1 > kvr) &&
                                !(e->opt_.kv_resident > 0 && kvr >= e->opt_.kv_resident);
        if (need_cover) {
            e->hold(sk);
            e->cover(pk + 1);
        } else {
            int64_t& reach = seq_kv_reach_ref(e, sk);
            if (pk + 1 > reach) reach = pk + 1;
        }
        if (pk >= seq_room_for(e, pk, 1)) return false;
        const float* hn_k = e->seq_state(sk, e->hn_);
        if (!hn_k) return false;
        all_pos[k] = pk;
        all_turn[k] = pk;
        h_ptrs16.p[k] = hn_k + dh; // hit row at pos_old+1 always reads hn[1]
        all_rows[k] = {sk, pk, nullptr};
    }

    for (int k = 0; k < sub_m; ++k) {
        const int sk = sub_seqs[k];
        if (sk < 0 || sk >= e->sequences() || sub_toks[k] < 0 || sub_toks[k] >= e->n_vocab_) return false;
        if (!seq_images_ref(e, sk).empty()) return false;
        const int64_t pk = seq_pos_ref(e, sk);
        if (pk < 0 || pk + 1 > e->opt_.max_context) return false;
        if (musa_q4_draft_index_needs_axes(e, pk)) return false;
        const int64_t kvr = seq_kv_rows_val(e, sk);
        const bool need_cover = !seq_kv_empty(e, sk) && (pk + 1 > kvr) &&
                                !(e->opt_.kv_resident > 0 && kvr >= e->opt_.kv_resident);
        if (need_cover) {
            e->hold(sk);
            e->cover(pk + 1);
        } else {
            int64_t& reach = seq_kv_reach_ref(e, sk);
            if (pk + 1 > reach) reach = pk + 1;
        }
        if (pk >= seq_room_for(e, pk, 1)) return false;
        const float* hn_k = e->seq_state(sk, e->hn_);
        if (!hn_k) return false;
        const int hoff = (sub_hn_offs && sub_hn_offs[k] >= 0 && sub_hn_offs[k] <= 2) ? sub_hn_offs[k] : 0;
        const int r = hit_n + k;
        all_pos[r] = pk;
        all_turn[r] = pk;
        h_ptrs16.p[r] = hn_k + size_t(hoff) * dh;
        all_rows[r] = {sk, pk, nullptr};
    }

    // Dedicated 2-slot pinned 16-row host embedding staging (0 B GPU VRAM, disjoint from e->h_r_!).
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    static float* h_drw2b_emb[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    static size_t h_drw2b_emb_elems[2][2] = {{0, 0}, {0, 0}};
    static cudaEvent_t ev_drw2b_emb[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    static bool ev_drw2b_emb_armed[2][2] = {{false, false}, {false, false}};
    static bool ev_drw2b_emb_unusable[2][2] = {{false, false}, {false, false}};
    if (ev_drw2b_emb_unusable[dev_idx][slot_bit]) return false;
    const size_t need_emb_elems = 16u * e_row;
    if (!h_drw2b_emb[dev_idx][slot_bit] || h_drw2b_emb_elems[dev_idx][slot_bit] < need_emb_elems) {
        if (ev_drw2b_emb_armed[dev_idx][slot_bit] && ev_drw2b_emb[dev_idx][slot_bit]) {
            (void)cudaEventSynchronize(ev_drw2b_emb[dev_idx][slot_bit]);
            ev_drw2b_emb_armed[dev_idx][slot_bit] = false;
        }
        if (h_drw2b_emb[dev_idx][slot_bit]) {
            (void)cudaFreeHost(h_drw2b_emb[dev_idx][slot_bit]);
            h_drw2b_emb[dev_idx][slot_bit] = nullptr;
            h_drw2b_emb_elems[dev_idx][slot_bit] = 0;
        }
        float* hp = nullptr;
        if (cudaHostAlloc(&hp, need_emb_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess || !hp) {
            (void)cudaGetLastError();
            return false;
        }
        h_drw2b_emb[dev_idx][slot_bit] = hp;
        h_drw2b_emb_elems[dev_idx][slot_bit] = need_emb_elems;
    }
    if (!ev_drw2b_emb[dev_idx][slot_bit]) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
            (void)cudaGetLastError();
            return false;
        }
        ev_drw2b_emb[dev_idx][slot_bit] = ev;
    } else if (ev_drw2b_emb_armed[dev_idx][slot_bit]) {
        (void)cudaEventSynchronize(ev_drw2b_emb[dev_idx][slot_bit]);
        ev_drw2b_emb_armed[dev_idx][slot_bit] = false;
    }

    // Wave X33-A: Uncaptured RAII 12-stage GPU + 3-stage host breakdown profiler for DRW2B.
    // Default OFF (zero syscalls, zero events, zero VRAM); strictly gated on HERD_MUSA_PROFILE_DRW2B="1"
    // and uncaptured eager stream (never active when allow_graph is true or stream is capturing).
    struct Drw2bProf {
        enum : int { kEvents = 13 };
        cudaEvent_t ev[13]{};
        cudaStream_t st = nullptr;
        int prev_dev = -1;
        int dev = -1;
        bool created = false;
        bool active = false;
        bool reported = false;
        ~Drw2bProf() {
            if (created) {
                if (dev >= 0 && dev != prev_dev) (void)cudaSetDevice(dev);
                for (int i = 0; i < kEvents; ++i) {
                    if (ev[i]) {
                        (void)cudaEventDestroy(ev[i]);
                        ev[i] = nullptr;
                    }
                }
                created = false;
                active = false;
                if (prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);
            }
        }
        void init(cudaStream_t s, bool graph_allowed, int device) {
            const char* v = std::getenv("HERD_MUSA_PROFILE_DRW2B");
            if (!v || !(v[0] == '1' && v[1] == '\0')) return;
            if (graph_allowed) return;
            static int prof_drw2b_cnt = 0;
            if (prof_drw2b_cnt >= 80) return;
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return;
            int cur_dev = -1;
            if (cudaGetDevice(&cur_dev) != cudaSuccess) return;
            if (device != cur_dev) {
                if (cudaSetDevice(device) != cudaSuccess) return;
            }
            prev_dev = cur_dev;
            dev = device;
            bool ok = true;
            for (int i = 0; i < kEvents; ++i) {
                if (cudaEventCreate(&ev[i]) != cudaSuccess) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                for (int i = 0; i < kEvents; ++i) {
                    if (ev[i]) {
                        (void)cudaEventDestroy(ev[i]);
                        ev[i] = nullptr;
                    }
                }
                if (prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);
                prev_dev = -1;
                dev = -1;
                created = false;
                active = false;
                return;
            }
            ++prof_drw2b_cnt;
            st = s;
            created = true;
            active = true;
        }
        void mark(int idx) {
            if (!active || reported) return;
            if (idx >= 0 && idx < kEvents) (void)cudaEventRecord(ev[idx], st);
        }
        void finish(int hit_n_v, int sub_m_v, int tot_m_v, bool sparse_v,
                    double embed_us, double stage_us, double work_host_us) {
            if (!active || reported) return;
            reported = true;
            (void)cudaEventSynchronize(ev[12]);
            float seg_ms[12]{};
            for (int i = 0; i < 12; ++i) {
                (void)cudaEventElapsedTime(&seg_ms[i], ev[i], ev[i + 1]);
            }
            float tot_ms = 0.0f;
            (void)cudaEventElapsedTime(&tot_ms, ev[0], ev[12]);
            std::fprintf(stderr,
                         "[herd-prof-drw2b] hit_n=%d sub_m=%d tot=%d sp=%d: tot=%.3fms "
                         "(h2d=%.3f eh=%.3f dproj=%.3f grA=%.3f prepAll=%.3f attend=%.3f "
                         "grF=%.3f router=%.3f moe=%.3f grH=%.3f lm=%.3f d2h=%.3f) "
                         "host_us(embed=%.1f stage=%.1f work=%.1f)\n",
                         hit_n_v, sub_m_v, tot_m_v, sparse_v ? 1 : 0, tot_ms,
                         seg_ms[0], seg_ms[1], seg_ms[2], seg_ms[3], seg_ms[4], seg_ms[5],
                         seg_ms[6], seg_ms[7], seg_ms[8], seg_ms[9], seg_ms[10], seg_ms[11],
                         embed_us, stage_us, work_host_us);
        }
    };
    Drw2bProf drw2b_prof;
    drw2b_prof.init(st, allow_graph, e->device_);
    using ProfClock = std::chrono::steady_clock;
    ProfClock::time_point t_prof_0{}, t_prof_1{}, t_prof_2{};
    double prof_embed_us = 0.0;
    double prof_stage_us = 0.0;
    double prof_work_host_us = 0.0;
    if (drw2b_prof.active) t_prof_0 = ProfClock::now();

    float* combo_cur = nullptr;
    long long* combo_at = nullptr;
    const float* const* d_h_ptrs = nullptr;
    bool used_combo_h2d = false;
    float* h_combo_emb =
        (musa_drw2b_combo_h2d_enabled() && dev_idx == 1 && e_row == 2048u)
            ? gm::sym_pp_drw2b_combo_begin(slot_bit)
            : nullptr;

    float* h_emb_dst = h_combo_emb ? h_combo_emb : h_drw2b_emb[dev_idx][slot_bit];
    for (int k = 0; k < hit_n; ++k) {
        e->embed(hit_toks[k], h_emb_dst + size_t(k) * e_row);
    }
    for (int k = 0; k < sub_m; ++k) {
        e->embed(sub_toks[k], h_emb_dst + size_t(hit_n + k) * e_row);
    }
    if (drw2b_prof.active) {
        t_prof_1 = ProfClock::now();
        prof_embed_us = std::chrono::duration<double, std::micro>(t_prof_1 - t_prof_0).count();
    }
    drw2b_prof.mark(0);
    if (h_combo_emb) {
        if (!gm::sym_pp_drw2b_combo_stage16(slot_bit, h_ptrs16, tot_m, all_pos, all_turn,
                                            e->st_, &combo_cur, &combo_at, &d_h_ptrs)) {
            return false;
        }
        used_combo_h2d = true;
    } else {
        if (cudaMemcpyAsync(e->cur_, h_emb_dst, size_t(tot_m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaEventRecord(ev_drw2b_emb[dev_idx][slot_bit], st) != cudaSuccess) {
            (void)cudaGetLastError();
            ev_drw2b_emb_unusable[dev_idx][slot_bit] = true;
            return false;
        }
        ev_drw2b_emb_armed[dev_idx][slot_bit] = true;

        const int at_slot = 4 + slot_bit;
        long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(tot_m) * 2u);
        if (!h_at) return false;
        gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
        for (int i = 0; i < tot_m; ++i) {
            h_at[2 * i] = all_pos[i];
            h_at[2 * i + 1] = all_turn[i];
        }
        if (cudaMemcpyAsync(e->at_, h_at, size_t(tot_m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

        if (tot_m <= 8) {
            gm::SymMtpHPtrs8 h_ptrs8{};
            for (int k = 0; k < tot_m; ++k) h_ptrs8.p[k] = h_ptrs16.p[k];
            if (!gm::sym_pp_stage_drw2b_hptrs(slot_bit, h_ptrs8, tot_m, e->st_, &d_h_ptrs)) {
                return false;
            }
        } else {
            if (!gm::sym_pp_stage_drw2b_hptrs16(slot_bit, h_ptrs16, tot_m, e->st_, &d_h_ptrs)) {
                return false;
            }
        }
    }
    drw2b_prof.mark(1);
    if (drw2b_prof.active) {
        t_prof_2 = ProfClock::now();
        prof_stage_us = std::chrono::duration<double, std::micro>(t_prof_2 - t_prof_1).count();
    }

    const bool defer_head = (!e->df2_ && !e->opt_.dump);
    thread_local std::vector<int> wkey;
    wkey.clear();
    wkey.reserve(size_t(9 + 2 * tot_m));
    wkey.push_back(0x44523242); // 'DR2B' Merged Packed DRWB+DRBT Graph namespace
    wkey.push_back(hit_n);
    wkey.push_back(sub_m);
    wkey.push_back(dr);
    wkey.push_back((defer_head ? 2 : 0) | 4 | (slot_bit << 3));
    const uintptr_t d_dst_u = reinterpret_cast<uintptr_t>(d_dst);
    const uintptr_t h_dst_u = reinterpret_cast<uintptr_t>(h_dst);
    wkey.push_back(static_cast<int>(d_dst_u & 0xFFFFFFFFu));
    wkey.push_back(static_cast<int>((d_dst_u >> 32) & 0xFFFFFFFFu));
    wkey.push_back(static_cast<int>(h_dst_u & 0xFFFFFFFFu));
    wkey.push_back(static_cast<int>((h_dst_u >> 32) & 0xFFFFFFFFu));
    for (int i = 0; i < tot_m; ++i) {
        wkey.push_back(all_rows[i].seq);
        wkey.push_back(seq_room_key_for(all_pos[i], 1));
    }

    bool prof_any_sparse = false;
    const bool use_async_d2h =
        (musa_drw2b_d2h_stream_enabled() && !allow_graph && dev_idx == 1 && !drw2b_prof.active);
    struct Drw2bComboPtrGuard {
        Qwen4* q4;
        float* saved_cur;
        long long* saved_at;
        bool active;
        ~Drw2bComboPtrGuard() {
            if (active) {
                q4->cur_ = saved_cur;
                q4->at_ = saved_at;
            }
        }
    } combo_ptr_guard{e, e->cur_, e->at_, used_combo_h2d};
    if (used_combo_h2d) {
        e->cur_ = combo_cur;
        e->at_ = combo_at;
    }
    if (drw2b_prof.active) t_prof_0 = ProfClock::now();
    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        struct Drw2bShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            float* saved_q;
            float* saved_qg;
            float* saved_idx_q;
            const Engine::Row* saved_rows_of;
            int saved_n_rows_of;
            ~Drw2bShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
                q4->q_ = saved_q;
                q4->qg_ = saved_qg;
                q4->idx_q_ = saved_idx_q;
                q4->rows_of_ = saved_rows_of;
                q4->n_rows_of_ = saved_n_rows_of;
            }
        } sg{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_, e->q_, e->qg_, e->idx_q_, e->rows_of_, e->n_rows_of_};
        e->whole_rec_ = musa_drw2b_eager_whole_rec_enabled() ? true : e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;

        // 1. Merged (hit_n + sub_m) eh_concat + d_proj + GR(hc_attn): single read of 8.4 MB d_proj + 2.6 MB hc_attn!
        bool dproj_fused_done = false;
        {
            gm::ImmaCompactX dproj_cx{};
            if (gm::imma_u8_eh_concat_compact_4096_dptrs(
                    e->cur_, d_h_ptrs,
                    static_cast<const float*>(e->d_enorm_.p),
                    static_cast<const float*>(e->d_hnorm_.p),
                    e->n_embd_, e->hc_, tot_m, e->rms_eps_,
                    lds, work_b, e->st_, &dproj_cx)) {
                drw2b_prof.mark(2);
                if (gm::imma_u8_decode_prequant(*u8_dproj, dproj_cx, e->r_, e->st_, e->d_proj_.scale)) {
                    dproj_fused_done = true;
                }
            }
        }
        if (!dproj_fused_done) {
            if (!gr_xn_fits) {
                throw std::runtime_error("sym_pp_draft_rows_and_batch_fused_argmax: gr_xn_ overflow for tot_m > buf_rows_/2");
            }
            if (!gm::sym_mtp_eh_concat_dptrs(e->cur_, d_h_ptrs,
                                             static_cast<const float*>(e->d_enorm_.p),
                                             static_cast<const float*>(e->d_hnorm_.p),
                                             e->gr_xn_, e->n_embd_, e->hc_, tot_m, e->rms_eps_, e->st_)) {
                throw std::runtime_error("sym_pp_draft_rows_and_batch_fused_argmax: sym_mtp_eh_concat_dptrs failed");
            }
            drw2b_prof.mark(2);
            e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        }
        drw2b_prof.mark(3);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, tot_m);
        drw2b_prof.mark(4);

        // 2. Merged (hit_n + sub_m) QSA projection (lin_mixed) + FP16 KV & idx_k store + sub Q/idx_q prep!
        e->rows_of_ = all_rows;
        e->n_rows_of_ = tot_m;
        bool any_sparse = false;
        if (!herd_q4_drw2b_prep_all(e, il, hit_n, sub_m, &any_sparse)) {
            throw std::runtime_error("sym_pp_draft_rows_and_batch_fused_argmax: herd_q4_drw2b_prep_all failed");
        }
        prof_any_sparse = any_sparse;
        drw2b_prof.mark(5);

        // 3. Shift all per-row pointers to [hit_n .. hit_n+sub_m-1] and run sub_m attend + wo + MoE + LM-head!
        const size_t hq = size_t(e->n_head_) * size_t(e->head_dim_);
        const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
        e->at_ = sg.saved_at + 2 * hit_n;
        e->r_ = sg.saved_r + size_t(hit_n) * dh;
        e->xn_ = sg.saved_xn + size_t(hit_n) * e_row;
        e->gr_inj_attn_ = sg.saved_inj_attn + size_t(hit_n) * size_t(e->hc_);
        e->q_ = sg.saved_q + size_t(hit_n) * hq;
        e->qg_ = sg.saved_qg + size_t(hit_n) * 2u * hq;
        if (sg.saved_idx_q) e->idx_q_ = sg.saved_idx_q + size_t(hit_n) * iq;
        e->rows_of_ = all_rows + hit_n;
        e->n_rows_of_ = sub_m;
        invalidate_attn_xn_cache();

        herd_q4_drw2b_attend_sub(e, il, sub_m, any_sparse);
        drw2b_prof.mark(6);
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;

        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, sub_m);
        drw2b_prof.mark(7);
        e->moe_router(L, sub_m);
        drw2b_prof.mark(8);
        e->moe_shared(L, il, sub_m);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = defer_head;
        if (!e->moe_card(L, il, sub_m, false, -1, 0, false)) {
            if (e->moe(L, il, sub_m)) e->moe_add(sub_m);
        }
        e->layer_tail(L, il, sub_m);
        drw2b_prof.mark(9);
        g_allow_defer_moe_combine = false;
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, sub_m);
        flush_pending_moe_combine();
        drw2b_prof.mark(10);

        if (!gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, sub_m, d_dst,
                                       lds, work_b, e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, sub_m, e->xq_);
            e->finish_logits(e->logits_, sub_m);
            if (!gm::likeliest_rows_musa(e->logits_, dr, sub_m, d_dst,
                                         lds, work_b, e->st_)) {
                for (int k = 0; k < sub_m; ++k) {
                    likeliest(e->logits_ + size_t(k) * size_t(dr), dr, d_dst + k, e->st_);
                }
            }
        }
        drw2b_prof.mark(11);
        if (!use_async_d2h) {
            (void)cudaMemcpyAsync(h_dst, d_dst, size_t(sub_m) * sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
        }
        drw2b_prof.mark(12);
    });
    if (use_async_d2h) {
        if (!gm::sym_pp_drw2b_d2h_async(slot_bit, h_dst, d_dst, size_t(sub_m) * sizeof(*h_dst), e->st_)) {
            if (cudaMemcpyAsync(h_dst, d_dst, size_t(sub_m) * sizeof(*h_dst), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
    }
    if (drw2b_prof.active) {
        prof_work_host_us = std::chrono::duration<double, std::micro>(ProfClock::now() - t_prof_0).count();
    }
    drw2b_prof.finish(hit_n, sub_m, tot_m, prof_any_sparse, prof_embed_us, prof_stage_us, prof_work_host_us);
    return true;
}

// Wave M6-B: Merged Whole-Draft-Rows(first=1, m=1) + Whole-Draft-Step(i=0) single GPU1 MUSA Graph ('DRW2').
// Eliminates the inter-graph CDM drain between DRWR and DRFT, merges 2x cur_ H2D -> 1x 16 KB H2D,
// merges 2x at_ H2D -> 1x 32 B H2D, and removes the redundant 32 KB copy2(hn_+2*dh -> hn_)!
bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                           Likeliest* d_dst, Likeliest* h_dst,
                                           int dst_slot, int host_slot,
                                           int split_blocks = 0,
                                           bool need_own = false) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drw2_graph_enabled() || !musa_draft_graph_enabled() || !mtp_draft_on ||
        !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst || !h_dst ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    constexpr int kDraftRowsHrBase = 4; // Physically disjoint from draft_input_q4 [0..1] & draft_step [2..3]!
    constexpr int kDraftRowsMaxM = 4;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM || step_cap < 2) {
        return false;
    }

    const int64_t pos_keep = e->pos_ + 1;
    const int64_t pos_next = e->pos_ + 2;
    if (pos_next + 1 > e->opt_.max_context) return false;
    if (tok_keep < 0 || tok_keep >= e->n_vocab_ || tok_next < 0 || tok_next >= e->n_vocab_) {
        return false;
    }
    if (e->image_at(pos_keep) || e->image_at(pos_next)) {
        return false;
    }

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!musa_lmhead_fused_argmax_enabled() || !out_u4 || !out_u4->is_u3 || !lds) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = 2 + (host_slot & 1); // Disjoint from stage1(nxt) / draft_step at_slot [0..1]!
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 4u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos_next + 1);
    if (!e->can_record(1) || pos_next >= e->room(1) || e->rows_ < 4 || e->prompt_lent_ || e->work_lent_) {
        return false;
    }

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    // Only the two-stream loop calls DRW2, once after draining st1. Until
    // the next drain, validation uses at slots 0/1 and does not stage draft
    // embeddings. Keep DRW2 out of the independently scheduled DRWR ring.
    const size_t hr_row_off = size_t(kDraftRowsHrBase + (host_slot & 1) * kDraftRowsMaxM);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    e->input(tok_keep, pos_keep, h_r_dst);
    e->input(tok_next, pos_next, h_r_dst + e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, 2u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    // The following H2D and the draft are ordered on the same stream.
    h_at[0] = pos_keep;
    h_at[1] = e->turn(pos_keep);
    h_at[2] = pos_next;
    h_at[3] = e->turn(pos_next);
    if (cudaMemcpyAsync(e->at_, h_at, 4u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess)
        throw std::runtime_error("DRW2 failed to stage positions");

    const bool save_own = need_own && (e->opt_.window > 2);
    const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);
    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44525732); // 'DRW2' Merged Whole-Draft-Rows(1) + Whole-Draft-Step(0) Graph namespace
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(dr);
    wkey.push_back(dst_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(split_blocks);
    wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        auto run_d_proj = [&](int total_s) {
            if (total_s <= e->rows_) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        };

        // RAII guard for Phase B pointer shifts (explicitly shifts gr_inj_attn_ too,
        // avoiding Qwen4::shift_rows which does not advance gr_inj_attn_!).
        struct PhaseBShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            ~PhaseBShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
            }
        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

        // Wave M10-A (M10-BLK40-1): Merge Phase A (pos_keep) + Phase B (pos_next) prefixes into
        // ONE m=2 pass (eh_concat m=2 -> d_proj 2*hc -> gr_read hc_attn m=2): halves d_proj + hc_attn
        // weight reads (-11.7 MB) & eliminates 5-6 launches with 0-ULP parity!
        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);
        run_d_proj(2 * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 2);
        invalidate_attn_xn_cache();
        // Wave CDM-15C: Merge Phase A (block_rows m=1) + Phase B (q/k/v/idx prep m=1) into 1x full-wave
        // 146/154-CTA lin_mixed(n=2) + 1x q4_prep_5in1_window_musa(rows=2, hot=nullptr), falling back cleanly.
        const bool drw2_fused_prep =
            musa_drw2_fuse_prep_enabled() &&
            herd_q4_drw2_prep_pair && herd_q4_drw2_attend_row1 &&
            herd_q4_drw2_prep_pair(e, il, pos_keep);
        if (!drw2_fused_prep) {
            // Phase A (DRWR m=1): commit accepted draft token into blk.40 KV at pos_keep (row 0, at_[0..1]).
            e->block_rows(pos_keep, 1);
        }

        // Phase B (DRFT i=0): advance at_, r_, xn_, gr_inj_attn_ to row 1 (pos_next, at_[2..3]).
        e->at_ = pb_guard.saved_at + 2;
        e->r_ = pb_guard.saved_r + dh;
        e->xn_ = pb_guard.saved_xn + e_row;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn + e->hc_;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};

        if (drw2_fused_prep) {
            herd_q4_drw2_attend_row1(e, il, pos_next);
        } else {
            e->block_attend(pos_next, 1);
        }
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        // Wave M10-A (M10-BLK40-2) + Wave M10-I: Fuse blk.40 MoE combine into d_hc_head_ GR norm_down
        // whenever !save_own (DRW2 is single-step wlen=2 -> active even with default opt_.window == 8!).
        g_allow_defer_moe_combine = defer_head;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        if (save_own) {
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        bool lm_ok = false;
        if (split_blocks > 0) {
            lm_ok = gm::sym_lmhead_run_gpu1(*out_u4, e->xn_, 1, dr, e->output_.scale, d_dst,
                                            lds, imma_work_scratch_bytes(lds_b), e->st_, split_blocks);
            if (!lm_ok && !e->recording_) {
                gm::sym_lmhead_abort_gpu0_wait(e->st_);
            }
        }
        if (!lm_ok && !gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst,
                                                 lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst, e->st_);
            }
        }
        if (cudaMemcpyAsync(h_dst, d_dst, sizeof(*h_dst), cudaMemcpyDeviceToHost, st) != cudaSuccess)
            throw std::runtime_error("DRW2 failed to copy draft pick");
    });
    return true;
}

// Wave X3-C: Control for device-resident tok_embd + 0-bubble 2-step single-Graph draft (DRFT2 / DRW2S2).
// Default ON when wlen=3 is active; "0" falls back cleanly to legacy 2-sync host-staged 2-step draft;
// invalid values fail closed.
bool musa_drft2_dev_embed_enabled() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("HERD_MUSA_DRFT2_DEV_EMBED");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_DRFT2_DEV_EMBED='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return enabled;
}

// Wave X13-A: Fail-closed toggles for B=2 Hybrid Multi-Step Speculative Decode (wlen=4..8, MTP K=1..3 + Suffix).
// Kept strictly orthogonal to legacy HERD_MUSA_B2_SUFFIX_* and HERD_MUSA_B2_WLEN3 (0 impact when unset/"0").
int musa_b2_hybrid_max_wlen() noexcept {
    static const int val = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_B2_HYBRID_MAX_WLEN");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] >= '4' && v[0] <= '8' && v[1] == '\0') return int(v[0] - '0');
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_B2_HYBRID_MAX_WLEN='%s' (expected 0 or 4..8)\n",
                     v);
        std::abort();
    }();
    return val;
}

int musa_b2_mtp_steps() noexcept {
    static const int val = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_B2_MTP_STEPS");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '3' && v[1] == '\0') return 3;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_B2_MTP_STEPS='%s' (expected 1|2|3)\n",
                     v);
        std::abort();
    }();
    return val;
}

// Wave X13-A: DRY token-table provisioning helper for 3-step single-graph draft (keeps 2-step audit orthogonal).
static bool sym_pp_ensure_b2_hybrid_tok_table(Qwen4* e, int dr) {
    return gm::sym_pp_dev_embed_ensure(e->device_, e->tok_embd_, e->tok_type_, e->tok_row_, dr, e->n_embd_);
}

// DRY helper shared by DRFT2 & DRW2S2: runs device-side embed gather from d_dst0->token + in-place
// at_[0..1] advance, then executes step1 (using own_src = hn_ + 5*dh, defer_head=true) -> d_dst1,
// followed by ONE contiguous 16 B D2H copy d_dst0[0..1] -> h_dst0[0..1].
static void sym_pp_exec_draft_step1_in_graph(Qwen4* e, int il, int64_t pos1, int dr,
                                             int src_at_row, float* own_src,
                                             const gm::ImmaU4DenseMeta* out_u4,
                                             void* lds, size_t lds_b,
                                             Likeliest* d_dst0, Likeliest* h_dst0) {
    static_assert(offsetof(Likeliest, token) == 0 && sizeof(Likeliest) == 8,
                  "Likeliest must start with int32_t token and occupy 8 bytes for 16 B contiguous D2H");
    const size_t e_row = size_t(e->n_embd_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    Layer& L = e->layers_[size_t(il)];
    auto& B = e->blocks_[size_t(il)];

    if (!gm::sym_pp_dev_embed_from_pick(e->device_, d_dst0, e->cur_, e->at_, src_at_row, e->st_)) {
        throw std::runtime_error("DRFT2/DRW2S2 failed to launch sym_pp_dev_embed_from_pick");
    }

    e->moe_left_ = false;
    e->moe_left_scale_ = nullptr;
    g_moe_xn_cache = {};
    invalidate_attn_xn_cache();
    g_deferred_shared = {};
    g_allow_defer_moe_combine = false;

    q4_mtp_eh_concat(e->cur_, own_src,
                     static_cast<const float*>(e->d_enorm_.p),
                     static_cast<const float*>(e->d_hnorm_.p),
                     e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
    const int total_s = e->hc_;
    if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
        e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
    } else {
        const int chunk = std::max(1, std::min({8, 31, e->rows_}));
        for (int s = 0; s < total_s; s += chunk) {
            const int ms = std::min(chunk, total_s - s);
            e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                   e->r_ + size_t(s) * e_row, ms);
        }
    }
    e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
    e->block_attend(pos1, 1);
    e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
    e->moe_router(L, 1);
    e->moe_shared(L, il, 1);
    e->tok_ = nullptr;
    const bool defer_head1 = (!e->df2_ && !e->opt_.dump);
    g_allow_defer_moe_combine = defer_head1;
    if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
        if (e->moe(L, il, 1)) e->moe_add(1);
    }
    e->layer_tail(L, il, 1);
    g_allow_defer_moe_combine = false;
    e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
    flush_pending_moe_combine();

    Likeliest* d_dst1 = d_dst0 + 1;
    if (!gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst1,
                                   lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
        Dev head = e->output_;
        head.n_out = dr;
        e->lin(head, e->xn_, e->logits_, 1, e->xq_);
        e->finish_logits(e->logits_, 1);
        if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst1,
                                     lds, imma_work_scratch_bytes(lds_b), e->st_)) {
            likeliest(e->logits_, dr, d_dst1, e->st_);
        }
    }
    if (cudaMemcpyAsync(h_dst0, d_dst0, 2u * sizeof(*h_dst0), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        throw std::runtime_error("DRFT2/DRW2S2 failed to copy 16 B draft picks");
    }
}

// Wave X13-A: Generic chained blk.40 step helper for 3-step single-graph DRFT3 / DRW2S3.
static void sym_pp_exec_b2_hybrid_step_in_graph(Qwen4* e, int il, int64_t pos_step, int dr,
                                                int src_at_row, float* own_src,
                                                const gm::ImmaU4DenseMeta* out_u4,
                                                void* lds, size_t lds_b,
                                                Likeliest* d_src_pick, Likeliest* d_out_pick,
                                                bool save_own_out) {
    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    Layer& L = e->layers_[size_t(il)];
    auto& B = e->blocks_[size_t(il)];

    if (!gm::sym_pp_dev_embed_from_pick(e->device_, d_src_pick, e->cur_, e->at_, src_at_row, e->st_)) {
        throw std::runtime_error("DRFT3/DRW2S3 failed to launch sym_pp_dev_embed_from_pick");
    }

    e->moe_left_ = false;
    e->moe_left_scale_ = nullptr;
    g_moe_xn_cache = {};
    invalidate_attn_xn_cache();
    g_deferred_shared = {};
    g_allow_defer_moe_combine = false;

    q4_mtp_eh_concat(e->cur_, own_src,
                     static_cast<const float*>(e->d_enorm_.p),
                     static_cast<const float*>(e->d_hnorm_.p),
                     e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
    const int total_s = e->hc_;
    if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
        e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
    } else {
        const int chunk = std::max(1, std::min({8, 31, e->rows_}));
        for (int s = 0; s < total_s; s += chunk) {
            const int ms = std::min(chunk, total_s - s);
            e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                   e->r_ + size_t(s) * e_row, ms);
        }
    }
    e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
    e->block_attend(pos_step, 1);
    e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
    e->moe_router(L, 1);
    e->moe_shared(L, il, 1);
    e->tok_ = nullptr;
    const bool defer_head = (!save_own_out && !e->df2_ && !e->opt_.dump);
    g_allow_defer_moe_combine = defer_head;
    if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
        if (e->moe(L, il, 1)) e->moe_add(1);
    }
    e->layer_tail(L, il, 1);
    g_allow_defer_moe_combine = false;
    if (save_own_out) {
        flush_pending_moe_combine();
        (void)cudaMemcpyAsync(own_src, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }
    e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
    flush_pending_moe_combine();

    if (!gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_out_pick,
                                   lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
        Dev head = e->output_;
        head.n_out = dr;
        e->lin(head, e->xn_, e->logits_, 1, e->xq_);
        e->finish_logits(e->logits_, 1);
        if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_out_pick,
                                     lds, imma_work_scratch_bytes(lds_b), e->st_)) {
            likeliest(e->logits_, dr, d_out_pick, e->st_);
        }
    }
}

// Wave X3-C (Case C - DRFT2): Zero-host-sync 2-step single MUSA Graph (step0 -> dev_embed -> step1 -> 16B D2H).
// Eliminates the mid-draft ev_dr CPU sync, host embedding round-trip, and GPU1 idle bubble before stage1(nxt).
bool sym_pp_draft_2step_dev_embed_argmax(Qwen4* e, int32_t tok0,
                                         Likeliest* d_dst0, Likeliest* h_dst0,
                                         int dst0_slot, int host_slot) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drft2_dev_embed_enabled() || !musa_draft_graph_enabled() || !mtp_draft_on ||
        !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst0 || !h_dst0 ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->rows_ < 6 || e->opt_.window < 3 ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    const int64_t pos0 = e->pos_;
    const int64_t pos1 = pos0 + 1;
    if (pos1 + 1 > e->opt_.max_context || tok0 < 0 || tok0 >= e->n_vocab_) return false;
    if (e->image_at(pos0) || e->image_at(pos1)) return false;
    int64_t turns_first = 0;
    if (e->turns(pos0, 2, &turns_first) != nullptr) return false;
    if (e->turn(pos1) != e->turn(pos0) + 1) return false;

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!musa_lmhead_fused_argmax_enabled() || !out_u4 || !out_u4->is_u3 || !lds) return false;

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!gm::sym_pp_dev_embed_ensure(e->device_, e->tok_embd_, e->tok_type_, e->tok_row_, dr, e->n_embd_)) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = (host_slot >= 0) ? (host_slot & 1) : 0;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 2u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos0 + 2);
    if (!e->can_record(1) || pos1 >= e->room(1) || e->prompt_lent_ || e->work_lent_) return false;

    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const int hr_slot = (host_slot >= 0 && host_slot < 2) ? (2 + host_slot) : 2;
    float* h_r_ptr = e->h_r_ + size_t(hr_slot) * e_row;
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    e->input(tok0, pos0, h_r_ptr);
    if (cudaMemcpyAsync(e->cur_, h_r_ptr, e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos0;
    h_at[1] = e->turn(pos0);
    if (cudaMemcpyAsync(e->at_, h_at, 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44524632); // 'DRF2' Zero-Host-Sync 2-Step Whole-Draft Graph
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(e->head_key(il, 2));
    wkey.push_back(dr);
    wkey.push_back(dst0_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(e->df2_ ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        // Strict zero-overlap own slot: hn_[5] never aliases hn_[0..4] (guarded by e->rows_ >= 6).
        float* own = e->hn_ + 5u * dh;

        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        q4_mtp_eh_concat(e->cur_, e->hn_,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        const int total_s = e->hc_;
        if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
            e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        } else {
            const int chunk = std::max(1, std::min({8, 31, e->rows_}));
            for (int s = 0; s < total_s; s += chunk) {
                const int ms = std::min(chunk, total_s - s);
                e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                       e->r_ + size_t(s) * e_row, ms);
            }
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
        e->block_attend(pos0, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = false;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();
        (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        if (!gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst0,
                                       lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst0,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst0, e->st_);
            }
        }

        // Chain step1 entirely on GPU1 without host sync (at_[0..1] += 1 in place from row 0).
        sym_pp_exec_draft_step1_in_graph(e, il, pos1, dr, /*src_at_row=*/0, own,
                                         out_u4, lds, lds_b, d_dst0, h_dst0);
    });
    return true;
}

// Wave X3-C (Case B - DRW2S2): Merged DRWR(m=1) + step0 + dev_embed + step1 single GPU1 MUSA Graph.
bool sym_pp_draft_rows1_2step_dev_embed_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                               Likeliest* d_dst0, Likeliest* h_dst0,
                                               int dst0_slot, int host_slot) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drft2_dev_embed_enabled() || !musa_drw2_graph_enabled() || !musa_draft_graph_enabled() ||
        !mtp_draft_on || !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump ||
        e->recording_ || e->prompt_scratch_ || !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst0 || !h_dst0 ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->rows_ < 6 || e->opt_.window < 3 ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    constexpr int kDraftRowsHrBase = 4;
    constexpr int kDraftRowsMaxM = 4;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM || step_cap < 2) return false;

    const int64_t pos_keep = e->pos_ + 1;
    const int64_t pos_next = e->pos_ + 2;
    const int64_t pos_step1 = e->pos_ + 3;
    if (pos_step1 + 1 > e->opt_.max_context) return false;
    if (tok_keep < 0 || tok_keep >= e->n_vocab_ || tok_next < 0 || tok_next >= e->n_vocab_) return false;
    if (e->image_at(pos_keep) || e->image_at(pos_next) || e->image_at(pos_step1)) return false;
    int64_t turns_first = 0;
    if (e->turns(pos_keep, 3, &turns_first) != nullptr) return false;
    if (e->turn(pos_step1) != e->turn(pos_next) + 1) return false;

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!musa_lmhead_fused_argmax_enabled() || !out_u4 || !out_u4->is_u3 || !lds) return false;

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!gm::sym_pp_dev_embed_ensure(e->device_, e->tok_embd_, e->tok_type_, e->tok_row_, dr, e->n_embd_)) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = 2 + (host_slot & 1);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 4u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos_next + 2);
    if (!e->can_record(1) || pos_step1 >= e->room(1) || e->prompt_lent_ || e->work_lent_) return false;

    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const size_t hr_row_off = size_t(kDraftRowsHrBase + (host_slot & 1) * kDraftRowsMaxM);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    e->input(tok_keep, pos_keep, h_r_dst);
    e->input(tok_next, pos_next, h_r_dst + e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, 2u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos_keep;
    h_at[1] = e->turn(pos_keep);
    h_at[2] = pos_next;
    h_at[3] = e->turn(pos_next);
    if (cudaMemcpyAsync(e->at_, h_at, 4u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        throw std::runtime_error("DRW2S2 failed to stage positions");
    }

    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44525733); // 'DRW3' Merged DRW2 + dev_embed + step1 single Graph
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(e->head_key(il, 2));
    wkey.push_back(dr);
    wkey.push_back(dst0_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(e->df2_ ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        auto run_d_proj = [&](int total_s) {
            if (total_s <= e->rows_) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        };

        struct PhaseBShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            ~PhaseBShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
            }
        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);
        run_d_proj(2 * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 2);
        invalidate_attn_xn_cache();
        const bool drw2_fused_prep =
            musa_drw2_fuse_prep_enabled() &&
            herd_q4_drw2_prep_pair && herd_q4_drw2_attend_row1 &&
            herd_q4_drw2_prep_pair(e, il, pos_keep);
        if (!drw2_fused_prep) {
            e->block_rows(pos_keep, 1);
        }

        e->at_ = pb_guard.saved_at + 2;
        e->r_ = pb_guard.saved_r + dh;
        e->xn_ = pb_guard.saved_xn + e_row;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn + e->hc_;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};

        if (drw2_fused_prep) {
            herd_q4_drw2_attend_row1(e, il, pos_next);
        } else {
            e->block_attend(pos_next, 1);
        }
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = false;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();

        // Strict zero-overlap own slot: hn_[5] never aliases hn_[0..4] (guarded by e->rows_ >= 6).
        float* own = e->hn_ + 5u * dh;
        (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        if (!gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst0,
                                       lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst0,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst0, e->st_);
            }
        }

        // Restore base row-0 pointers so dev_embed reads at_[2..3] (src_at_row=1) and advances at_[0..1] in place!
        e->at_ = pb_guard.saved_at;
        e->r_ = pb_guard.saved_r;
        e->xn_ = pb_guard.saved_xn;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn;

        sym_pp_exec_draft_step1_in_graph(e, il, pos_step1, dr, /*src_at_row=*/1, own,
                                         out_u4, lds, lds_b, d_dst0, h_dst0);
    });
    return true;
}

// Wave X41-D (DRW2_M2_S1): Merged DRWR(m=2: pos+1, pos+2) + step0(pos+3) single GPU1 MUSA Graph ('DRW6').
// Used when kept_cur == 3 (wlen >= 3) with 1-step draft or fallback.
bool sym_pp_draft_rows2_step0_fused_argmax(Qwen4* e, int32_t tok_keep1, int32_t tok_keep2,
                                           int32_t tok_next, Likeliest* d_dst, Likeliest* h_dst,
                                           int dst_slot, int host_slot,
                                           int split_blocks = 0,
                                           bool need_own = false) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drw2_graph_enabled() || !musa_draft_graph_enabled() || !mtp_draft_on ||
        !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst || !h_dst ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    constexpr int kDraftRowsHrBase = 4;
    constexpr int kDraftRowsMaxM = 4;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM || step_cap < 3) {
        return false;
    }

    const int64_t pos_keep1 = e->pos_ + 1;
    const int64_t pos_keep2 = e->pos_ + 2;
    const int64_t pos_next = e->pos_ + 3;
    if (pos_next + 1 > e->opt_.max_context) return false;
    if (tok_keep1 < 0 || tok_keep1 >= e->n_vocab_ ||
        tok_keep2 < 0 || tok_keep2 >= e->n_vocab_ ||
        tok_next < 0 || tok_next >= e->n_vocab_) {
        return false;
    }
    if (e->image_at(pos_keep1) || e->image_at(pos_keep2) || e->image_at(pos_next)) {
        return false;
    }

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!musa_lmhead_fused_argmax_enabled() || !out_u4 || !out_u4->is_u3 || !lds) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = 2 + (host_slot & 1);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 6u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos_next + 1);
    if (!e->can_record(1) || pos_next >= e->room(1) || e->rows_ < 6 || e->prompt_lent_ || e->work_lent_) {
        return false;
    }

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const size_t hr_row_off = size_t(kDraftRowsHrBase + (host_slot & 1) * kDraftRowsMaxM);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    e->input(tok_keep1, pos_keep1, h_r_dst);
    e->input(tok_keep2, pos_keep2, h_r_dst + e_row);
    e->input(tok_next, pos_next, h_r_dst + 2u * e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, 3u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos_keep1;
    h_at[1] = e->turn(pos_keep1);
    h_at[2] = pos_keep2;
    h_at[3] = e->turn(pos_keep2);
    h_at[4] = pos_next;
    h_at[5] = e->turn(pos_next);
    if (cudaMemcpyAsync(e->at_, h_at, 6u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        throw std::runtime_error("DRW2_M2_S1 failed to stage positions");
    }

    const bool save_own = need_own && (e->opt_.window > 2);
    const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);
    std::vector<int> wkey;
    wkey.reserve(9);
    wkey.push_back(0x44525736); // 'DRW6' Merged Whole-Draft-Rows(2) + Whole-Draft-Step(0) Graph namespace
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 2));
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(dr);
    wkey.push_back(dst_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(split_blocks);
    wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        auto run_d_proj = [&](int total_s) {
            if (total_s <= e->rows_) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        };

        struct PhaseBShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            ~PhaseBShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
            }
        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 3, e->rms_eps_, e->st_);
        run_d_proj(3 * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 3);
        invalidate_attn_xn_cache();
        e->block_rows(pos_keep1, 2);

        e->at_ = pb_guard.saved_at + 4;
        e->r_ = pb_guard.saved_r + 2u * dh;
        e->xn_ = pb_guard.saved_xn + 2u * e_row;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn + 2 * e->hc_;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};

        e->block_attend(pos_next, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = defer_head;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        if (save_own) {
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        bool lm_ok = false;
        if (split_blocks > 0) {
            lm_ok = gm::sym_lmhead_run_gpu1(*out_u4, e->xn_, 1, dr, e->output_.scale, d_dst,
                                            lds, imma_work_scratch_bytes(lds_b), e->st_, split_blocks);
            if (!lm_ok && !e->recording_) {
                gm::sym_lmhead_abort_gpu0_wait(e->st_);
            }
        }
        if (!lm_ok && !gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst,
                                                 lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst, e->st_);
            }
        }
        if (cudaMemcpyAsync(h_dst, d_dst, sizeof(*h_dst), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            throw std::runtime_error("DRW2_M2_S1 failed to copy draft pick");
        }
    });
    return true;
}

// Wave X41-D (DRW2_M2): Merged DRWR(m=2: pos+1, pos+2) + step0(pos+3) + dev_embed + step1(pos+4)
// single GPU1 MUSA Graph ('DRW5', 0x44525735; isolated from DRW3=0x44525733 and DRW4=0x44525734).
bool sym_pp_draft_rows2_2step_dev_embed_argmax(Qwen4* e, int32_t tok_keep1, int32_t tok_keep2,
                                               int32_t tok_next, Likeliest* d_dst0, Likeliest* h_dst0,
                                               int dst0_slot, int host_slot) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drft2_dev_embed_enabled() || !musa_drw2_graph_enabled() || !musa_draft_graph_enabled() ||
        !mtp_draft_on || !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump ||
        e->recording_ || e->prompt_scratch_ || !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst0 || !h_dst0 ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->rows_ < 6 || e->opt_.window < 3 ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    constexpr int kDraftRowsHrBase = 4;
    constexpr int kDraftRowsMaxM = 4;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM || step_cap < 3) return false;

    const int64_t pos_keep1 = e->pos_ + 1;
    const int64_t pos_keep2 = e->pos_ + 2;
    const int64_t pos_next = e->pos_ + 3;
    const int64_t pos_step1 = pos_next + 1;
    if (pos_step1 + 1 > e->opt_.max_context) return false;
    if (tok_keep1 < 0 || tok_keep1 >= e->n_vocab_ ||
        tok_keep2 < 0 || tok_keep2 >= e->n_vocab_ ||
        tok_next < 0 || tok_next >= e->n_vocab_) {
        return false;
    }
    if (e->image_at(pos_keep1) || e->image_at(pos_keep2) || e->image_at(pos_next) || e->image_at(pos_step1)) {
        return false;
    }
    int64_t turns_first = 0;
    if (e->turns(pos_keep1, 4, &turns_first) != nullptr) return false;
    if (e->turn(pos_step1) != e->turn(pos_next) + 1) return false;

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!musa_lmhead_fused_argmax_enabled() || !out_u4 || !out_u4->is_u3 || !lds) return false;

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!gm::sym_pp_dev_embed_ensure(e->device_, e->tok_embd_, e->tok_type_, e->tok_row_, dr, e->n_embd_)) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = 2 + (host_slot & 1);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 6u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos_next + 2);
    if (!e->can_record(1) || pos_step1 >= e->room(1) || e->prompt_lent_ || e->work_lent_) return false;

    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const size_t hr_row_off = size_t(kDraftRowsHrBase + (host_slot & 1) * kDraftRowsMaxM);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    e->input(tok_keep1, pos_keep1, h_r_dst);
    e->input(tok_keep2, pos_keep2, h_r_dst + e_row);
    e->input(tok_next, pos_next, h_r_dst + 2u * e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, 3u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos_keep1;
    h_at[1] = e->turn(pos_keep1);
    h_at[2] = pos_keep2;
    h_at[3] = e->turn(pos_keep2);
    h_at[4] = pos_next;
    h_at[5] = e->turn(pos_next);
    if (cudaMemcpyAsync(e->at_, h_at, 6u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        throw std::runtime_error("DRW2_M2 failed to stage positions");
    }

    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44525735); // 'DRW5' Merged DRWR(m=2) + step0 + dev_embed + step1 single Graph
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(e->head_key(il, 2));
    wkey.push_back(dr);
    wkey.push_back(dst0_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(e->df2_ ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        auto run_d_proj = [&](int total_s) {
            if (total_s <= e->rows_) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        };

        struct PhaseBShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            ~PhaseBShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
            }
        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 3, e->rms_eps_, e->st_);
        run_d_proj(3 * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 3);
        invalidate_attn_xn_cache();
        e->block_rows(pos_keep1, 2);

        e->at_ = pb_guard.saved_at + 4;
        e->r_ = pb_guard.saved_r + 2u * dh;
        e->xn_ = pb_guard.saved_xn + 2u * e_row;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn + 2 * e->hc_;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};

        e->block_attend(pos_next, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = false;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();

        // Strict zero-overlap own slot: hn_[5] never aliases hn_[0..4] (guarded by e->rows_ >= 6).
        float* own = e->hn_ + 5u * dh;
        (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        if (!gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst0,
                                       lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst0,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst0, e->st_);
            }
        }

        // Restore base row-0 pointers so dev_embed reads at_[4..5] (src_at_row=2) and advances at_[0..1] in place!
        e->at_ = pb_guard.saved_at;
        e->r_ = pb_guard.saved_r;
        e->xn_ = pb_guard.saved_xn;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn;

        sym_pp_exec_draft_step1_in_graph(e, il, pos_step1, dr, /*src_at_row=*/2, own,
                                         out_u4, lds, lds_b, d_dst0, h_dst0);
    });
    return true;
}

// Wave X13-A (DRFT3): Zero-host-sync 3-step single MUSA Graph (step0 -> step1 -> step2 -> 24 B D2H).
// Preserves critical invariant: ONLY step0 corresponds to hn_[0] at pos0; own=hn_[5] is overwritten in-place for step1->step2.
bool sym_pp_draft_3step_dev_embed_argmax(Qwen4* e, int32_t tok0,
                                         Likeliest* d_dst0, Likeliest* h_dst0,
                                         int dst0_slot, int host_slot) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drft2_dev_embed_enabled() || !musa_draft_graph_enabled() || !mtp_draft_on ||
        !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst0 || !h_dst0 ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->rows_ < 6 || e->opt_.window < 4 ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    const int64_t pos0 = e->pos_;
    const int64_t pos1 = pos0 + 1;
    const int64_t pos2 = pos0 + 2;
    if (pos1 + 1 > e->opt_.max_context || pos2 + 1 > e->opt_.max_context || tok0 < 0 || tok0 >= e->n_vocab_) return false;
    if (e->image_at(pos0) || e->image_at(pos1) || e->image_at(pos2)) return false;
    int64_t turns_first = 0;
    if (e->turns(pos0, 3, &turns_first) != nullptr) return false;
    if (e->turn(pos1) != e->turn(pos0) + 1 || e->turn(pos2) != e->turn(pos1) + 1) return false;

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!musa_lmhead_fused_argmax_enabled() || !out_u4 || !out_u4->is_u3 || !lds) return false;

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!sym_pp_ensure_b2_hybrid_tok_table(e, dr)) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = (host_slot >= 0) ? (host_slot & 1) : 0;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 2u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos2 + 1);
    if (!e->can_record(1) || pos1 >= e->room(1) || pos2 >= e->room(1) || e->prompt_lent_ || e->work_lent_) return false;

    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const int hr_slot = (host_slot >= 0 && host_slot < 2) ? (2 + host_slot) : 2;
    float* h_r_ptr = e->h_r_ + size_t(hr_slot) * e_row;
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    e->input(tok0, pos0, h_r_ptr);
    if (cudaMemcpyAsync(e->cur_, h_r_ptr, e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos0;
    h_at[1] = e->turn(pos0);
    if (cudaMemcpyAsync(e->at_, h_at, 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44524633); // 'DRF3' Zero-Host-Sync 3-Step Whole-Draft Graph
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(e->head_key(il, 2));
    wkey.push_back(dr);
    wkey.push_back(dst0_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(e->df2_ ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        float* own = e->hn_ + 5u * dh; // strict zero-overlap with hn_[0..4] (guarded by e->rows_ >= 6)

        q4_mtp_eh_concat(e->cur_, e->hn_,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        const int total_s = e->hc_;
        if (total_s <= e->rows_) {
            e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        } else {
            const int chunk = std::max(1, std::min({8, 31, e->rows_}));
            for (int s = 0; s < total_s; s += chunk) {
                const int ms = std::min(chunk, total_s - s);
                e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                       e->r_ + size_t(s) * e_row, ms);
            }
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
        e->block_attend(pos0, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = false;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();
        (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        if (!gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst0,
                                       lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst0,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst0, e->st_);
            }
        }

        // Chain step1 (save_own_out=true) -> step2 (save_own_out=false), then ONE 24 B D2H copy.
        sym_pp_exec_b2_hybrid_step_in_graph(e, il, pos1, dr, /*src_at_row=*/0, own,
                                            out_u4, lds, lds_b, d_dst0, d_dst0 + 1, /*save_own_out=*/true);
        sym_pp_exec_b2_hybrid_step_in_graph(e, il, pos2, dr, /*src_at_row=*/0, own,
                                            out_u4, lds, lds_b, d_dst0 + 1, d_dst0 + 2, /*save_own_out=*/false);
        if (cudaMemcpyAsync(h_dst0, d_dst0, 3u * sizeof(*h_dst0), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            throw std::runtime_error("DRFT3 failed to copy 24 B draft picks");
        }
    });
    return true;
}

// Wave X13-A (DRW2S3): Merged DRWR(m=1) + step0 + step1 + step2 single GPU1 Graph (24 B D2H).
bool sym_pp_draft_rows1_3step_dev_embed_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                               Likeliest* d_dst0, Likeliest* h_dst0,
                                               int dst0_slot, int host_slot) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drft2_dev_embed_enabled() || !musa_drw2_graph_enabled() || !musa_draft_graph_enabled() ||
        !mtp_draft_on || !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump ||
        e->recording_ || e->prompt_scratch_ || !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst0 || !h_dst0 ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->rows_ < 6 || e->opt_.window < 4 ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    constexpr int kDraftRowsHrBase = 4;
    constexpr int kDraftRowsMaxM = 4;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM || step_cap < 2) return false;

    const int64_t pos_keep = e->pos_ + 1;
    const int64_t pos_next = e->pos_ + 2;
    const int64_t pos_step1 = e->pos_ + 3;
    const int64_t pos_step2 = e->pos_ + 4;
    if (pos_step1 + 1 > e->opt_.max_context || pos_step2 + 1 > e->opt_.max_context) return false;
    if (tok_keep < 0 || tok_keep >= e->n_vocab_ || tok_next < 0 || tok_next >= e->n_vocab_) return false;
    if (e->image_at(pos_keep) || e->image_at(pos_next) || e->image_at(pos_step1) || e->image_at(pos_step2)) return false;
    int64_t turns_first = 0;
    if (e->turns(pos_keep, 4, &turns_first) != nullptr) return false;
    if (e->turn(pos_step1) != e->turn(pos_next) + 1 || e->turn(pos_step2) != e->turn(pos_step1) + 1) return false;

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!musa_lmhead_fused_argmax_enabled() || !out_u4 || !out_u4->is_u3 || !lds) return false;

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!sym_pp_ensure_b2_hybrid_tok_table(e, dr)) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = 2 + (host_slot & 1);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 4u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos_step2 + 1);
    if (!e->can_record(1) || pos_step1 >= e->room(1) || pos_step2 >= e->room(1) || e->prompt_lent_ || e->work_lent_) return false;

    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const size_t hr_row_off = size_t(kDraftRowsHrBase + (host_slot & 1) * kDraftRowsMaxM);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    e->input(tok_keep, pos_keep, h_r_dst);
    e->input(tok_next, pos_next, h_r_dst + e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, 2u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos_keep;
    h_at[1] = e->turn(pos_keep);
    h_at[2] = pos_next;
    h_at[3] = e->turn(pos_next);
    if (cudaMemcpyAsync(e->at_, h_at, 4u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        throw std::runtime_error("DRW2S3 failed to stage positions");
    }

    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44525734); // 'DRW4' Merged DRW2 + step1 + step2 single Graph
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(e->head_key(il, 2));
    wkey.push_back(dr);
    wkey.push_back(dst0_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(e->df2_ ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        auto run_d_proj = [&](int total_s) {
            if (total_s <= e->rows_) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        };

        struct PhaseBShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            ~PhaseBShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
            }
        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);
        run_d_proj(2 * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 2);
        invalidate_attn_xn_cache();
        const bool drw2_fused_prep =
            musa_drw2_fuse_prep_enabled() &&
            herd_q4_drw2_prep_pair && herd_q4_drw2_attend_row1 &&
            herd_q4_drw2_prep_pair(e, il, pos_keep);
        if (!drw2_fused_prep) {
            e->block_rows(pos_keep, 1);
        }

        e->at_ = pb_guard.saved_at + 2;
        e->r_ = pb_guard.saved_r + dh;
        e->xn_ = pb_guard.saved_xn + e_row;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn + e->hc_;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        g_moe_xn_cache = {};
        invalidate_attn_xn_cache();
        g_deferred_shared = {};

        if (drw2_fused_prep) {
            herd_q4_drw2_attend_row1(e, il, pos_next);
        } else {
            e->block_attend(pos_next, 1);
        }
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = false;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();

        float* own = e->hn_ + 5u * dh;
        (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        if (!gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst0,
                                       lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst0,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst0, e->st_);
            }
        }

        // Restore base row-0 pointers so step1 reads at_[2..3] (src_at_row=1) -> at_[0..1],
        // and step2 reads at_[0..1] (src_at_row=0) -> at_[0..1], finishing with ONE 24 B D2H!
        e->at_ = pb_guard.saved_at;
        e->r_ = pb_guard.saved_r;
        e->xn_ = pb_guard.saved_xn;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn;

        sym_pp_exec_b2_hybrid_step_in_graph(e, il, pos_step1, dr, /*src_at_row=*/1, own,
                                            out_u4, lds, lds_b, d_dst0, d_dst0 + 1, /*save_own_out=*/true);
        sym_pp_exec_b2_hybrid_step_in_graph(e, il, pos_step2, dr, /*src_at_row=*/0, own,
                                            out_u4, lds, lds_b, d_dst0 + 1, d_dst0 + 2, /*save_own_out=*/false);
        if (cudaMemcpyAsync(h_dst0, d_dst0, 3u * sizeof(*h_dst0), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            throw std::runtime_error("DRW2S3 failed to copy 24 B draft picks");
        }
    });
    return true;
}

static void bgen_check_cuda(cudaError_t rc, const char* operation) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(rc));
}

int32_t musa_sym_pp_draft(Engine* e, int32_t token, int i, float* prob) {
    if (!e) return original_sym_draft(e, token, i, prob);
    if (sym_tp2_can_take_pair(e, 1)) {
        if (i != 0 || token < 0 || token >= e->n_vocab_) {
            if (prob) *prob = 0.0f;
            return -1;
        }
        Engine* e1 = e->next_.get();
        int32_t g = -1;
        if (!sym_tp2_draft_batch_pair(e, e1, &e->bound_, &token, 1, &g, true)) {
            if (prob) *prob = 0.0f;
            return -1;
        }
        if (prob && e1->h_picks_) *prob = e1->h_picks_[0].prob;
        return g;
    }
    if (e->next_) {
        // Wave M3 (O-22b): Single-stream blk.40 draft_step executes while GPU0 is 100% idle!
        // Split 131072-vocab lm_head (2048 blocks = 105 MiB) 1024+1024 across GPU0 (reusing already-resident
        // [0..1940) rt.lm_w0_buf with 0 extra VRAM / 0 copies!) and GPU1 [1024..2048), cutting ~100-130 us/tok!
        Engine* e1 = e->next_.get();
        auto* q4_1 = dynamic_cast<Qwen4*>(e1);
        if (q4_1 && !e1->next_ && e1->draft_ && !e1->block_guess_ &&
            token >= 0 && token < e1->n_vocab_ && i >= 0 && e1->pos_ + i < e1->opt_.max_context &&
            prob && e1->d_picks_ && e1->h_picks_ &&
            gm::sym_split_lmhead_enabled_by_env() && gm::sym_pp_is_ready() && !gm::sym_ep2_is_ready()) {
            const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
            const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));
            const int total_dr_blocks = (dr + 63) / 64;
            const int split_b = total_dr_blocks / 2;
            if (out_u4 && out_u4->is_u3 && split_b >= 1 && total_dr_blocks > split_b &&
                gm::sym_lmhead_split_ensure(*out_u4)) {
                int prev_dev = 0;
                cudaGetDevice(&prev_dev);
                struct DevGuard {
                    int dev;
                    ~DevGuard() { cudaSetDevice(dev); }
                } dg{prev_dev};

                cudaSetDevice(e1->device_);
                e1->end_read();
                e1->cover(e1->pos_ + i + 1);
                struct LmHeadWaitGuard {
                    bool armed = false;
                    void* st1 = nullptr;
                    ~LmHeadWaitGuard() {
                        if (armed) gm::sym_lmhead_abort_gpu0_wait(st1);
                    }
                } wait_guard{gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, e->st_, split_b), e1->st_};
                cudaSetDevice(e1->device_);
                if (sym_pp_draft_step_fused_argmax(q4_1, token, i, e1->d_picks_, e1->h_picks_,
                                                   /*dst_slot=*/0, /*host_slot=*/0,
                                                   wait_guard.armed ? split_b : 0,
                                                   /*need_own=*/(e1->opt_.window > i + 2))) {
                    wait_guard.armed = false;
                    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
                    if (i == 0) {
                        e1->ahead_pos_ = e1->pos_;
                        e1->ahead_tok_ = token;
                    }
                    *prob = e1->h_picks_[0].prob;
                    return e1->h_picks_[0].token;
                }
            }
        }
        if (e1 && e1->block_guess_) {
            const bool dbg_df2 = (i == 0 && std::getenv("HERD_MUSA_DFLASH2_DEBUG") != nullptr);
            const auto t_dr0 = dbg_df2 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const int32_t tok0 = e1->draft(token, i, prob);
            e->block_n_ = e1->block_n_;
            if (e->h_block_ && e1->h_block_ && e->h_block_ != e1->h_block_) {
                for (int k = 0; k < e1->block_n_; ++k) e->h_block_[k] = e1->h_block_[k];
            }
            if (dbg_df2) {
                const double dr_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dr0).count();
                std::fprintf(stderr, "[herd-df2] pos=%lld tok=%d dr_ms=%.2f n=%d d0=%d(%.2f)\n",
                             (long long)e1->pos_, token, dr_ms, e1->block_n_,
                             e1->block_n_ > 0 ? e1->h_block_[0].token : -1,
                             e1->block_n_ > 0 ? e1->h_block_[0].prob : -1.f);
            }
            return tok0;
        }
        return e->next_->draft(token, i, prob);
    }
    if (!e->draft_ || e->block_guess_ || token < 0 || token >= e->n_vocab_ ||
        i < 0 || e->pos_ + i >= e->opt_.max_context || !prob ||
        !e->d_picks_ || !e->h_picks_) {
        return original_sym_draft(e, token, i, prob);
    }
    auto* q4 = dynamic_cast<Qwen4*>(e);
    if (!q4) return original_sym_draft(e, token, i, prob);

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        ~DevGuard() { cudaSetDevice(dev); }
    } dg{prev_dev};

    e->end_read();
    e->cover(e->pos_ + i + 1);
    if (!sym_pp_draft_step_fused_argmax(q4, token, i, e->d_picks_, e->h_picks_,
                                        /*dst_slot=*/0, /*host_slot=*/0, /*split_blocks=*/0,
                                        /*need_own=*/(e->opt_.window > i + 2))) {
        cudaSetDevice(prev_dev);
        return original_sym_draft(e, token, i, prob);
    }
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
    if (i == 0) {
        e->ahead_pos_ = e->pos_;
        e->ahead_tok_ = token;
    }
    *prob = e->h_picks_[0].prob;
    return e->h_picks_[0].token;
}

static bool sym_tp2_draft_many_pair(Engine* e0, const int* seqs, const int32_t* tokens, int n, int32_t* guesses) {
    if (!(e0 && seqs && tokens && guesses && n >= 1 && sym_tp2_can_take_pair(e0, 1))) return false;
    Engine* e1 = e0->next_.get();
    for (int off = 0; off < n; off += 4) {
        const int m = std::min(4, n - off);
        if (!sym_tp2_draft_batch_pair(e0, e1, seqs + off, tokens + off, m, guesses + off, true)) {
            for (int k = 0; k < m; ++k) guesses[off + k] = -1;
        }
    }
    return true;
}

void musa_sym_pp_draft_many(Engine* e0, const int* seqs, const int32_t* tokens, int n, int32_t* guesses) {
    if (sym_tp2_draft_many_pair(e0, seqs, tokens, n, guesses)) return;
    if (e0 && e0->next_ && e0->next_->block_guess_) {
        auto* q4_1_d = dynamic_cast<Qwen4*>(e0->next_.get());
        if (q4_1_d && q4_1_d->df2_) {
            int prev_dev = 0;
            (void)cudaGetDevice(&prev_dev);
            (void)cudaSetDevice(1);
            struct DevRestore { int dev; ~DevRestore() { (void)cudaSetDevice(dev); } } dr{prev_dev};
            for (int i = 0; i < n; ++i) {
                guesses[i] = -1;
                if (seqs[i] < 0 || seqs[i] >= q4_1_d->sequences()) continue;
                q4_1_d->hold(seqs[i]);
                if (q4_1_d->pos_ + 2 > q4_1_d->opt_.max_context) continue;
                guesses[i] = q4_1_d->draft(tokens[i], 0, nullptr);
            }
            return;
        }
    }
    if (!musa_batch_mtp_enabled() || !e0 || !seqs || !tokens || !guesses || n < 1 || !sym_pp_can_take_pair(e0, 1)) {
        original_sym_draft_many(e0, seqs, tokens, n, guesses);
        return;
    }
    Engine* e1 = e0->next_.get();
    if (!e1 || e0->draft_ || !e1->draft_ || !e1->hn_ || !e1->d_picks_ || !e1->h_picks_) {
        original_sym_draft_many(e0, seqs, tokens, n, guesses);
        return;
    }
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(1);
    e1->end_read();
    const int home = e1->bound_;
    struct RestoreGuard {
        Engine* e;
        int h;
        int dev;
        ~RestoreGuard() {
            if (e && e->bound_ != h) {
                try { e->hold(h); } catch (...) {}
            }
            cudaSetDevice(dev);
        }
    } rg{e1, home, prev_dev};

    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e1, &lds_b);
    const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));
    auto* q4_1 = dynamic_cast<Qwen4*>(e1);
    const int batch_cap = std::max(1, e1->wlogits_rows_);

    struct PendingDraft {
        int out_idx;
        int slot_off;
    };
    std::vector<PendingDraft> pending;
    pending.reserve(size_t(std::min(n, batch_cap)));

    auto flush_pending = [&]() {
        if (pending.empty()) return;
        (void)cudaStreamSynchronize(st1);
        for (const auto& p : pending) {
            guesses[p.out_idx] = e1->h_picks_[p.slot_off].token;
        }
        pending.clear();
    };

    for (int i = 0; i < n; ++i) {
        guesses[i] = -1;
        if (seqs[i] < 0 || seqs[i] >= e1->sequences()) continue;
        if (int(pending.size()) >= batch_cap) flush_pending();
        e1->hold(seqs[i]);
        if (e1->pos_ + 2 > e1->opt_.max_context) continue;
        e1->cover(e1->pos_ + 1);
        const int slot_off = int(pending.size());
        if (!(q4_1 && sym_pp_draft_step_fused_argmax(q4_1, tokens[i], 0,
                                                     e1->d_picks_ + slot_off, e1->h_picks_ + slot_off,
                                                     slot_off, slot_off, /*split_blocks=*/0, /*need_own=*/false))) {
            e1->draft_step(tokens[i], 0);
            if (!(lds && gm::likeliest_rows_musa(e1->logits_, dr, 1, e1->d_picks_ + slot_off,
                                                 lds, imma_work_scratch_bytes(lds_b), e1->st_))) {
                likeliest(e1->logits_, dr, e1->d_picks_ + slot_off, e1->st_);
            }
            (void)cudaMemcpyAsync(e1->h_picks_ + slot_off, e1->d_picks_ + slot_off,
                                  sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1);
        }
        e1->ahead_pos_ = e1->pos_;
        e1->ahead_tok_ = tokens[i];
        pending.push_back(PendingDraft{i, slot_off});
    }
    flush_pending();
}

void musa_sym_pp_step4(Engine* e0, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    if (!guesses) {
        musa_sym_pp_step3(e0, seqs, tokens, n);
        return;
    }
    if (!musa_batch_mtp_enabled() || !e0 || !seqs || !tokens || n < 1 || !sym_pp_can_take_pair(e0, 2) ||
        gm::sym_ep2_is_ready()) {
        if (herd_q4_hot_tail_prepare_batch && e0 && !e0->in_step_ && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step4(e0, seqs, tokens, n, guesses);
        return;
    }
    auto fallback_step4 = [&]() {
        if (herd_q4_hot_tail_prepare_batch && e0 && !e0->in_step_ && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step4(e0, seqs, tokens, n, guesses);
    };
    Engine* e1 = e0->next_.get();
    if (!e1 || e0->draft_ || !e1->draft_ || e0->opt_.window < 2 || e1->opt_.window < 2 ||
        e0->card_rows() < 2 * e0->n_used_ || e1->card_rows() < 2 * e1->n_used_) {
        fallback_step4();
        return;
    }

    {
        std::lock_guard<std::mutex> lk(sym_batch_mtp_mu());
        if (sym_batch_mtp_map().count(e0) != 0) {
            throw std::logic_error("step: the rows of the step before are not kept yet (keep_step())");
        }
    }

    SymBatchMtpPending pend{};
    pend.entries.reserve(size_t(n));
    int total_rows = 0;
    int snap_used = 0;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || s >= e0->sequences() || s >= e1->sequences() || std::count(seqs, seqs + i, s)) {
            fallback_step4();
            return;
        }
        const int64_t p0 = (s == e0->bound_) ? e0->pos_ : e0->seqs_[size_t(s)].pos;
        const int64_t p1 = (s == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(s)].pos;
        const int wlen = (guesses[i] >= 0) ? 2 : 1;
        if (p0 != p1 || p0 + wlen > e0->opt_.max_context || p1 + wlen > e1->opt_.max_context) {
            fallback_step4();
            return;
        }
        for (int j = 0; j < wlen; ++j) {
            if (e0->image_at(p0 + j)) {
                fallback_step4();
                return;
            }
        }
        SymBatchMtpEntry ent{};
        ent.seq = s;
        ent.win_len = wlen;
        ent.row_off = total_rows;
        ent.toks[0] = tokens[i];
        ent.toks[1] = (wlen == 2) ? guesses[i] : 0;
        if (wlen == 2) {
            if (e0->rec_n_ > 0) {
                if (e0->step_snap_) {
                    ent.snap0 = e0->step_snap_ + size_t(s) * size_t(e0->rec_n_);
                    ent.snap_key = 0x100 + s;
                } else if (e0->snap_ && snap_used < e0->snap_places_) {
                    ent.snap0 = e0->snap_ + size_t(snap_used) * size_t(e0->rec_n_);
                    ent.snap_key = 0x200 + snap_used;
                } else {
                    fallback_step4();
                    return;
                }
            }
            if (e1->rec_n_ > 0) {
                if (e1->step_snap_) {
                    ent.snap1 = e1->step_snap_ + size_t(s) * size_t(e1->rec_n_);
                    if (ent.snap_key == 0) ent.snap_key = 0x100 + s;
                } else if (e1->snap_ && snap_used < e1->snap_places_) {
                    ent.snap1 = e1->snap_ + size_t(snap_used) * size_t(e1->rec_n_);
                    if (ent.snap_key == 0) ent.snap_key = 0x200 + snap_used;
                } else {
                    fallback_step4();
                    return;
                }
            }
            ++snap_used;
        }
        total_rows += wlen;
        pend.entries.push_back(ent);
    }
    if (total_rows > e1->wlogits_rows_) {
        fallback_step4();
        return;
    }

    sym_pp_tel().bgen_beats.fetch_add(1, std::memory_order_relaxed);
    const bool picks = (std::exchange(e0->step_picks_, false) || std::exchange(e1->step_picks_, false)) &&
                       (e1->d_picks_ != nullptr);
    const bool prev_rec0 = std::exchange(e0->recorded_, false);
    const bool prev_rec1 = std::exchange(e1->recorded_, false);
    const int home0 = e0->bound_;
    const int home1 = e1->bound_;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    // Wave M10-M: Fast path executes per-sequence sym_pp_window_stage0/1 (single-seq q4attn hot-tail),
    // so prepare BOTH cards via prepare_single for each entry instead of marking ColdAhead!
    if (herd_q4_hot_tail_prepare_single) {
        for (const auto& ent : pend.entries) {
            herd_q4_hot_tail_prepare_single(e0, ent.seq, -1);
            herd_q4_hot_tail_prepare_single(e1, ent.seq, -1);
        }
    }

    // Wave M1B (O-13): Use 2-slot GPU1 completion events so i >= 2 only waits for inbox1[slot] from two beats ago,
    // preserving overlap between GPU1 stage1(i-1) and GPU0 stage0(i) instead of draining all of e1->st_!
    struct Step4SlotEvents {
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool armed[2] = {false, false};
        ~Step4SlotEvents() {
            int cur_d = 0;
            (void)cudaGetDevice(&cur_d);
            (void)cudaSetDevice(1);
            for (int k = 0; k < 2; ++k) {
                if (ev[k]) (void)cudaEventDestroy(ev[k]);
            }
            (void)cudaSetDevice(cur_d);
        }
    } slot_evs;
    if (n >= 3) {
        cudaSetDevice(1);
        for (int k = 0; k < 2; ++k) {
            if (cudaEventCreateWithFlags(&slot_evs.ev[k], cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                slot_evs.ev[k] = nullptr;
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        const auto& ent = pend.entries[size_t(i)];
        const int slot = i & 1;
        const int prev_slot = (i > 0) ? ((i - 1) & 1) : -1;
        // For n >= 3, wait ONLY until GPU1 finished consuming inbox1[slot] from two beats ago before overwriting it.
        if (i >= 2) {
            cudaSetDevice(1);
            if (slot_evs.ev[slot] && slot_evs.armed[slot]) {
                (void)cudaEventSynchronize(slot_evs.ev[slot]);
            } else {
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            }
        }
        cudaSetDevice(0);
        e0->hold(ent.seq);
        if (!sym_pp_window_stage0(e0, ent.toks, ent.win_len, nullptr, slot, prev_slot, ent.snap0, ent.snap_key)) {
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            e1->hold(home1);
            cudaSetDevice(0);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
            e0->hold(home0);
            e0->recorded_ = e0->recorded_ || prev_rec0;
            e1->recorded_ = e1->recorded_ || prev_rec1;
            cudaSetDevice(prev_dev);
            if (i == 0) {
                fallback_step4();
                return;
            }
            throw std::runtime_error("musa_sym_pp_step4: GPU0 stage failed mid-batch");
        }
        cudaSetDevice(1);
        e1->hold(ent.seq);
        if (!sym_pp_window_stage1(e1, ent.toks, ent.win_len, picks, slot, ent.row_off, ent.snap1, ent.snap_key)) {
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            e1->hold(home1);
            cudaSetDevice(0);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
            e0->hold(home0);
            e0->recorded_ = e0->recorded_ || prev_rec0;
            e1->recorded_ = e1->recorded_ || prev_rec1;
            cudaSetDevice(prev_dev);
            throw std::runtime_error("musa_sym_pp_step4: GPU1 stage failed");
        }
        if (slot_evs.ev[slot]) {
            (void)cudaEventRecord(slot_evs.ev[slot], static_cast<cudaStream_t>(e1->st_));
            slot_evs.armed[slot] = true;
        }
    }

    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    e1->hold(home1);
    cudaSetDevice(0);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
    e0->hold(home0);
    e0->recorded_ = e0->recorded_ || prev_rec0;
    e1->recorded_ = e1->recorded_ || prev_rec1;
    cudaSetDevice(prev_dev);

    std::lock_guard<std::mutex> lk(sym_batch_mtp_mu());
    sym_batch_mtp_map()[e0] = std::move(pend);
}

void musa_sym_pp_keep_step(Engine* e0, const int* kept) {
    SymBatchMtpPending pend{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(sym_batch_mtp_mu());
        auto it = sym_batch_mtp_map().find(e0);
        if (it != sym_batch_mtp_map().end()) {
            pend = std::move(it->second);
            sym_batch_mtp_map().erase(it);
            found = true;
        }
    }
    if (!found) {
        original_sym_keep_step(e0, kept);
        return;
    }
    Engine* e1 = e0->next_.get();
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    const int home0 = e0->bound_;
    const int home1 = e1->bound_;
    cudaStream_t st0 = static_cast<cudaStream_t>(e0->st_);
    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);

    for (size_t i = 0; i < pend.entries.size(); ++i) {
        const auto& ent = pend.entries[i];
        const int k = kept[i];
        if (k < 1 || k > ent.win_len) {
            cudaSetDevice(0); e0->hold(home0);
            cudaSetDevice(1); e1->hold(home1);
            cudaSetDevice(prev_dev);
            throw std::logic_error("keep_step keeps 1 to the sequence's rows");
        }
        cudaSetDevice(0);
        e0->hold(ent.seq);
        if (k < ent.win_len) {
            if (e0->rec_n_ > 0 && ent.snap0) {
                (void)cudaMemcpyAsync(e0->state_, ent.snap0, size_t(e0->rec_n_) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, st0);
            }
            e0->on_keep_truncate(e0->pos_ + 1, k, ent.win_len);
        }
        e0->on_keep(e0->pos_, k);
        e0->on_after_keep(e0->pos_ + k);
        e0->pos_ += k;
        e0->ahead_pos_ = -1;
        e0->stats_.tokens += k;
        e0->win_ = 0;

        cudaSetDevice(1);
        e1->hold(ent.seq);
        if (k < ent.win_len) {
            if (e1->rec_n_ > 0 && ent.snap1) {
                (void)cudaMemcpyAsync(e1->state_, ent.snap1, size_t(e1->rec_n_) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, st1);
            }
            e1->on_keep_truncate(e1->pos_ + 1, k, ent.win_len);
        }
        if (e1->draft_) {
            const int first = (e1->ahead_pos_ == e1->pos_ && ent.toks[0] == e1->ahead_tok_) ? 1 : 0;
            e1->draft_rows(ent.toks, first, k);
        }
        e1->on_keep(e1->pos_, k);
        e1->on_after_keep(e1->pos_ + k);
        e1->pos_ += k;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += k;
        e1->win_ = 0;
    }

    cudaSetDevice(1);
    (void)cudaStreamSynchronize(st1);
    e1->hold(home1);
    cudaSetDevice(0);
    (void)cudaStreamSynchronize(st0);
    e0->hold(home0);
    cudaSetDevice(prev_dev);
}

static bool sym_tp2_window_pair(Engine* e0, const int32_t* tokens, int t) {
    if (e0 && tokens && t >= 2 && t <= 8 && sym_tp2_can_take_pair(e0, t)) {
        Engine* e1 = e0->next_.get();
        auto* q4_0 = dynamic_cast<Qwen4*>(e0);
        auto* q4_1 = dynamic_cast<Qwen4*>(e1);
        const auto* tp0 = gm::sym_tp2_lookup_engine(e0);
        const auto* tp1 = gm::sym_tp2_lookup_engine(e1);
        const auto* out_u4_0 = gm::imma_lookup_u4_dense(e0->output_.p);
        const auto* out_u4_1 = gm::imma_lookup_u4_dense(e1->output_.p);
        size_t ds0_b = 0, ds1_b = 0;
        void* ds0 = gm::imma_lookup_decode_scratch(e0, &ds0_b);
        void* ds1 = gm::imma_lookup_decode_scratch(e1, &ds1_b);
        if (q4_0 && q4_1 && tp0 && tp1 && out_u4_0 && out_u4_0->is_u3 &&
            out_u4_1 && out_u4_1->is_u3 && ds0 && ds1 && e1->d_picks_ && e1->h_picks_) {
            const int seq = e0->bound_;
            const int64_t pos0 = e0->pos_;
            const bool picks = (std::exchange(e1->eval_picks_, false) || std::exchange(e0->eval_picks_, false)) &&
                               (e1->d_picks_ != nullptr);
            const bool want_fast_picks = !picks && g_fast_picks.eligible && e1->h_wlogits_ != nullptr &&
                                         musa_lmhead_fused_argmax_enabled();
            const bool eff_picks = picks || want_fast_picks;
            e0->eval_picks_ = false;
            e1->eval_picks_ = false;
            e0->fused_draft_ready_ = false;
            e1->fused_draft_ready_ = false;

            cudaSetDevice(0); e0->end_read(); e0->cover(pos0 + t);
            cudaSetDevice(1); e1->end_read(); e1->cover(pos0 + t);
            if (herd_q4_hot_tail_prepare_single) {
                cudaSetDevice(0); herd_q4_hot_tail_prepare_single(e0, seq, -1);
                cudaSetDevice(1); herd_q4_hot_tail_prepare_single(e1, seq, -1);
            }

            const size_t e_row = size_t(e0->n_embd_);
            std::vector<float> h_emb(size_t(t) * e_row);
            std::vector<long long> h_at(size_t(t) * 2u);
            const float scale = e0->embed_scale();
            cudaSetDevice(0);
            for (int r = 0; r < t; ++r) {
                float* dst = h_emb.data() + size_t(r) * e_row;
                if (!e0->input(tokens[r], pos0 + r, dst) && scale != 1.f) {
                    for (size_t k = 0; k < e_row; ++k) dst[k] *= scale;
                }
                h_at[size_t(2 * r)] = pos0 + r;
                h_at[size_t(2 * r + 1)] = e0->turn(pos0 + r);
            }

            const uint32_t sbits = (e0->rec_n_ > 0 && e0->snap_) ? ((1u << (t - 1)) - 1u) : 0u;
            auto stage_win = [&](Engine* e) {
                cudaSetDevice(e->device_);
                cudaStream_t st = static_cast<cudaStream_t>(e->st_);
                e->moe_left_ = false;
                e->moe_left_scale_ = nullptr;
                e->bell_ = false;
                e->bell_defer_ = false;
                e->windowed_ = true;
                e->snap_bits_ = sbits;
                e->snap_at_ = e->snap_;
                e->rows_of_ = nullptr;
                e->n_rows_of_ = 0;
                e->tok_ = tokens;
                e->reset_call();
                (void)cudaMemcpyAsync(e->cur_, h_emb.data(), size_t(t) * e_row * sizeof(float),
                                      cudaMemcpyHostToDevice, st);
                (void)cudaMemcpyAsync(e->at_, h_at.data(), size_t(t) * 2u * sizeof(long long),
                                      cudaMemcpyHostToDevice, st);
                (void)gm::sym_pp_broadcast_hc_rows(e->cur_, e->r_, t, e->streams(), e->n_embd_, e->st_);
                e->begin_step(tokens, t);
            };
            stage_win(e0);
            stage_win(e1);

            auto make_win_body = [&](Engine* e, Qwen4* q4, const gm::SymTp2EngineInfo* tp,
                                     const gm::ImmaU4DenseMeta* out_u4, void* ds, size_t ds_b,
                                     bool emit_d2h) {
                return [e, q4, tp, out_u4, ds, ds_b, emit_d2h, t, eff_picks]() {
                    struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e->whole_rec_, e->whole_rec_};
                    e->whole_rec_ = true;
                    e->moe_left_ = false;
                    e->moe_left_scale_ = nullptr;
                    g_allow_defer_moe_combine = false;
                    for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {
                        Layer& L = e->layers_[size_t(il)];
                        e->layer_head(L, il, t);
                        if (!L.moe) continue;
                        e->moe_shared(L, il, t);
                        e->moe_card(L, il, t, false, -1, 0, false);
                        e->layer_tail(L, il, t);
                    }
                    if (e->draft_ && e->hn_) {
                        const size_t dh = size_t(e->draft_h_floats());
                        copy2(e->r_, e->hn_ + dh, t * int(dh), nullptr, nullptr, 0, e->st_);
                    }
                    q4->output_rows(0, t, e->xn_);
                    if (eff_picks) {
                        void* out_dst = emit_d2h ? static_cast<void*>(e->d_picks_) : nullptr;
                        if (!gm::sym_tp2_lmhead_argmax_segmented(
                                tp->rank, tp->vocab, *out_u4, e->xn_, t, e->n_vocab_, e->output_.scale,
                                out_dst, ds, imma_work_scratch_bytes(ds_b), e->st_)) {
                            throw std::runtime_error("sym_tp2_window: lmhead_argmax_segmented failed");
                        }
                        if (emit_d2h) {
                            (void)cudaMemcpyAsync(e->h_picks_, e->d_picks_, size_t(t) * sizeof(Likeliest),
                                                  cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                        }
                    } else {
                        if (!e->wlogits_ || !gm::imma_u4_dense_decode(*out_u4, e->xn_, e->wlogits_, t, e->st_,
                                                                      ds, imma_work_scratch_bytes(ds_b),
                                                                      nullptr, e->output_.scale)) {
                            throw std::runtime_error("sym_tp2_window: full-logits decode failed");
                        }
                    }
                };
            };

            auto w0 = make_win_body(e0, q4_0, tp0, out_u4_0, ds0, ds0_b, false);
            auto w1 = make_win_body(e1, q4_1, tp1, out_u4_1, ds1, ds1_b, true);

            bool ran_graph = false;
            if (eff_picks && e0->opt_.graphs && e1->opt_.graphs && !e0->prompt_scratch_ && !e1->prompt_scratch_) {
                auto make_wkey = [&](Engine* e) {
                    std::vector<int> k;
                    k.push_back(0x5354574E); // 'STWN' symmetric TP2 window namespace
                    k.push_back(t);
                    k.push_back(seq);
                    k.push_back(int(sbits));
                    for (int il = e->lo_; il < e->hi_; ++il) k.push_back(e->head_key(il, t));
                    return k;
                };
                cudaGraphExec_t ge0 = sym_tp2_capture_graph_only(e0, make_wkey(e0), w0);
                cudaGraphExec_t ge1 = ge0 ? sym_tp2_capture_graph_only(e1, make_wkey(e1), w1) : nullptr;
                if (ge0 && ge1) {
                    cudaSetDevice(0);
                    const cudaError_t l0 = cudaGraphLaunch(ge0, static_cast<cudaStream_t>(e0->st_));
                    cudaSetDevice(1);
                    const cudaError_t l1 = cudaGraphLaunch(ge1, static_cast<cudaStream_t>(e1->st_));
                    if (l0 == cudaSuccess && l1 == cudaSuccess) ran_graph = true;
                    else (void)cudaGetLastError();
                }
            }
            if (!ran_graph) {
                gm::sym_tp2_run_parallel_with_gpu1(w0, w1);
            }

            if (eff_picks) {
                cudaSetDevice(1);
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            } else {
                const int lr0 = tp0->vocab.local_rows(0);
                const int lr1 = tp1->vocab.local_rows(1);
                std::vector<float> h0(size_t(t) * size_t(lr0)), h1(size_t(t) * size_t(lr1));
                cudaSetDevice(0);
                (void)cudaMemcpyAsync(h0.data(), e0->wlogits_, h0.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e0->st_));
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
                cudaSetDevice(1);
                (void)cudaMemcpyAsync(h1.data(), e1->wlogits_, h1.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e1->st_));
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
                if (e1->h_wlogits_) {
                    for (int r = 0; r < t; ++r) {
                        float* dr = e1->h_wlogits_ + size_t(r) * size_t(e1->n_vocab_);
                        const float* s0 = h0.data() + size_t(r) * size_t(lr0);
                        const float* s1 = h1.data() + size_t(r) * size_t(lr1);
                        for (int j = 0; j < lr0; ++j) dr[tp0->vocab.local_to_global(0, j)] = s0[j];
                        for (int j = 0; j < lr1; ++j) dr[tp1->vocab.local_to_global(1, j)] = s1[j];
                    }
                }
            }
            e0->windowed_ = false;
            e1->windowed_ = false;
            e0->snap_bits_ = 0;
            e1->snap_bits_ = 0;
            e0->win_ = t;
            e1->win_ = t;
            std::copy(tokens, tokens + t, e0->win_tok_);
            std::copy(tokens, tokens + t, e1->win_tok_);
            e1->picks_ = eff_picks;
            if (want_fast_picks) {
                g_fast_picks.base_ptr = e1->h_wlogits_;
                g_fast_picks.vocab = e1->n_vocab_;
                g_fast_picks.valid_rows = t;
                g_fast_picks.picks_ptr = e1->h_picks_;
            }
            if (herd_q4_hot_tail_mark_hot_ahead) {
                herd_q4_hot_tail_mark_hot_ahead(e0, seq);
                herd_q4_hot_tail_mark_hot_ahead(e1, seq);
            }
            cudaSetDevice(0);
            return true;
        }
    }
    return false;
}

// Wave X42-B: Single-GPU Whole-Pass Window Seam (t in [2..8], deferred MoE combine + U3 argmax + LRU graph).
bool musa_single_gpu_window(Engine* e, const int32_t* tokens, int t) {
    if (!e || !tokens || t < 2 || t > 8 || t > e->opt_.window || !musa_single_gpu_can_take(e, t)) {
        return false;
    }
    if (auto* q4_df = dynamic_cast<Qwen4*>(e); q4_df && q4_df->df2_) {
        e->fuse_draft_ = false;
        e->fused_draft_ready_ = false;
    }
    if ((e->draft_ && !musa_sym_pp_draft_enabled()) || e->fuse_draft_ ||
        e->pos_ + t > e->opt_.max_context || t > e->wlogits_rows_ ||
        e->card_rows() < e->n_used_ ||
        (e->rec_n_ > 0 && (!e->snap_ || e->snap_places_ <= 0))) {
        return false;
    }
    for (int i = 0; i < t; ++i) {
        if (e->image_at(e->pos_ + i)) return false;
    }

    const bool orig_eval_picks = e->eval_picks_;
    const bool picks = std::exchange(e->eval_picks_, false) && (e->d_picks_ != nullptr);
    e->fused_draft_ready_ = false;
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    const bool want_fast_picks = !picks && g_fast_picks.eligible && t >= 1 && t <= 4 &&
                                 e->d_picks_ != nullptr && e->h_picks_ != nullptr && e->h_wlogits_ != nullptr &&
                                 !e->opt_.dump && musa_lmhead_fused_argmax_enabled() &&
                                 (dynamic_cast<Qwen4*>(e) != nullptr) && out_u4 != nullptr && out_u4->is_u3;
    const bool eff_picks = picks || want_fast_picks;
    const bool prev_rec = std::exchange(e->recorded_, false);

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) (void)cudaSetDevice(e->device_);
    struct DevRestore {
        int prev;
        int cur;
        ~DevRestore() {
            if (prev != cur) (void)cudaSetDevice(prev);
        }
    } dev_restore{prev_dev, e->device_};

    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e, e->bound_, -1);
    }

    e->end_read();
    e->cover(e->pos_ + t);

    const size_t e_row = size_t(e->n_embd_);
    const size_t r_row = size_t(e->streams()) * e_row;
    const size_t r_bytes = size_t(t) * r_row * sizeof(float);
    std::vector<float> h_r(size_t(t) * r_row);
    std::vector<long long> h_at(size_t(t) * 2u);

    const float scale = e->embed_scale();
    for (int i = 0; i < t; ++i) {
        float* r = h_r.data() + size_t(i) * r_row;
        if (!e->input(tokens[i], e->pos_ + i, r) && scale != 1.f) {
            for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
        }
        for (int h = 1; h < e->streams(); ++h) {
            std::memcpy(r + size_t(h) * e_row, r, e_row * sizeof(float));
        }
        h_at[2 * i] = e->pos_ + i;
        h_at[2 * i + 1] = e->turn(e->pos_ + i);
    }

    const unsigned snap_bits = (t > 1) ? e->snap_tokens(t) : 0u;
    e->picks_ = eff_picks;
    e->step_picks_ = false;
    e->moe_left_ = false;
    e->moe_left_scale_ = nullptr;
    e->bell_ = false;
    e->bell_defer_ = false;
    e->rows_of_ = nullptr;
    e->n_rows_of_ = 0;
    e->windowed_ = (t > 1);
    e->snap_bits_ = snap_bits;
    e->snap_at_ = e->snap_;
    e->tok_ = tokens;
    e->reset_call();

    struct WinResetGuard {
        Engine* eng;
        ~WinResetGuard() {
            eng->windowed_ = false;
            eng->snap_bits_ = 0;
            eng->snap_at_ = eng->snap_;
        }
    } wrg_win{e};

    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    bool h2d_in_flight = false;
    struct H2dDrainGuard {
        cudaStream_t stream;
        bool& active;
        ~H2dDrainGuard() {
            if (active) {
                (void)cudaStreamSynchronize(stream);
                (void)cudaGetLastError();
            }
        }
    } h2d_guard{st, h2d_in_flight};

    if (cudaMemcpyAsync(e->r_, h_r.data(), r_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(e->at_, h_at.data(), size_t(t) * 2u * sizeof(long long),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        e->recorded_ = e->recorded_ || prev_rec;
        e->eval_picks_ = orig_eval_picks;
        return false;
    }
    h2d_in_flight = true;

    e->begin_step(tokens, t);

    bool whole_ok = e->opt_.graphs && !e->prompt_scratch_ && e->can_record(t);
    for (int il = e->lo_; il < e->hi_ && whole_ok; ++il) {
        const Layer& L = e->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e->batched(L, t)));
    }
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(5 + (e->hi_ - e->lo_)));
        wkey.push_back(0x53475000 | 0x20 | (eff_picks ? 1 : 0) | (e->draft_ ? 4 : 0) |
                       ((dynamic_cast<Qwen4*>(e) && dynamic_cast<Qwen4*>(e)->df2_) ? 16 : 0)); // 'SGP ' single-GPU window namespace
        wkey.push_back(t);
        wkey.push_back(int(snap_bits));
        wkey.push_back(e->bound_);
        for (int il = e->lo_; il < e->hi_; ++il) wkey.push_back(e->head_key(il, t));
    }

    sym_pp_exec_graph(e, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        DeferMoeCombineGuard dmcg{};
        auto* q4 = dynamic_cast<Qwen4*>(e);
        e->whole_rec_ = true;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {
            Layer& L = e->layers_[size_t(il)];
            e->layer_head(L, il, t);
            if (!L.moe) continue;
            const int nxt = e->next_layer(il);
            const bool is_df2_tap =
                (q4 != nullptr && q4->df2_ != nullptr &&
                 il < int(q4->df2_tap_slot_.size()) && q4->df2_tap_slot_[size_t(il)] >= 0);
            const bool allow_defer =
                (q4 != nullptr && !is_df2_tap && !q4->opt_.dump &&
                 (nxt < e->hi_ ? (nxt < int(q4->blocks_.size()) && !q4->blocks_[size_t(nxt)].has_ple) : true));
            sym_pp_window_moe_layer(e, L, il, t, allow_defer);
        }
        e->output_rows(0, t, e->xn_);
        flush_pending_moe_combine();
        if (e->draft_ && e->draft_h_from_residual() && e->hn_) {
            const size_t dh = size_t(e->draft_h_floats());
            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(t) * dh * sizeof(float),
                                  cudaMemcpyDeviceToDevice, st);
        }
        sym_pp_gpu1_tail_logits(e, t, eff_picks, /*eval_logits_dst=*/false, st, /*out_row_off=*/0, /*split_lmhead=*/false);
    });

    for (int il = e->lo_; il < e->hi_; il = e->next_layer(il)) {
        if (e->layers_[size_t(il)].moe) e->stats_.gpu_experts += int64_t(t) * int64_t(e->n_used_);
    }
    std::copy(tokens, tokens + t, e->win_tok_);
    e->win_ = t;
    if (herd_q4_hot_tail_mark_hot_ahead) {
        herd_q4_hot_tail_mark_hot_ahead(e, e->bound());
    }
    (void)cudaStreamSynchronize(st);
    h2d_in_flight = false;
    if (want_fast_picks) {
        g_fast_picks.base_ptr = e->h_wlogits_;
        g_fast_picks.vocab = e->n_vocab_;
        g_fast_picks.valid_rows = t;
        g_fast_picks.picks_ptr = e->h_picks_;
    }
    e->recorded_ = e->recorded_ || prev_rec;
    return true;
}

void musa_sym_pp_window(Engine* e0, const int32_t* tokens, int t) {
    sym_fast_picks_clear_window();
    if (sym_tp2_window_pair(e0, tokens, t)) return;
    if (!e0 || !tokens || t < 2 || t > e0->opt_.window || !sym_pp_can_take_pair(e0, t)) {
        if (musa_single_gpu_window(e0, tokens, t)) return;
        original_sym_window(e0, tokens, t);
        return;
    }
    Engine* e1 = e0->next_.get();
    if (auto* q4_1_df = dynamic_cast<Qwen4*>(e1); q4_1_df && q4_1_df->df2_) {
        e0->fuse_draft_ = false;
        e1->fuse_draft_ = false;
        e0->fused_draft_ready_ = false;
        e1->fused_draft_ready_ = false;
    }
    if (!e1 || e0->draft_ || (e1->draft_ && !musa_sym_pp_draft_enabled()) || e0->fuse_draft_ || e1->fuse_draft_ ||
        e0->carry_rows() != 0 || e1->carry_rows() != 0 ||
        e0->bound_ != e1->bound_ || e0->pos_ != e1->pos_ ||
        e0->pos_ + t > e0->opt_.max_context || e1->pos_ + t > e0->opt_.max_context ||
        t > 8 || t > e0->wlogits_rows_ || t > e1->wlogits_rows_ ||
        e0->card_rows() < e0->n_used_ || e1->card_rows() < e1->n_used_ ||
        (e0->rec_n_ > 0 && (!e0->snap_ || e0->snap_places_ <= 0)) ||
        (e1->rec_n_ > 0 && (!e1->snap_ || e1->snap_places_ <= 0))) {
        original_sym_window(e0, tokens, t);
        return;
    }
    for (int i = 0; i < t; ++i) {
        if (e0->image_at(e0->pos_ + i)) {
            original_sym_window(e0, tokens, t);
            return;
        }
    }

    sym_pp_tel().window_hits.fetch_add(1, std::memory_order_relaxed);
    const bool picks = (std::exchange(e1->eval_picks_, false) || std::exchange(e0->eval_picks_, false)) &&
                       (e1->d_picks_ != nullptr);
    e0->eval_picks_ = false;
    e1->eval_picks_ = false;
    e0->fused_draft_ready_ = false;
    e1->fused_draft_ready_ = false;
    const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
    const bool want_fast_picks = !picks && g_fast_picks.eligible && t >= 1 && t <= 4 &&
                                 e1->d_picks_ != nullptr && e1->h_picks_ != nullptr && e1->h_wlogits_ != nullptr &&
                                 !e1->opt_.dump && musa_lmhead_fused_argmax_enabled() &&
                                 (dynamic_cast<Qwen4*>(e1) != nullptr) && out_u4 != nullptr && out_u4->is_u3;
    const bool eff_picks = picks || want_fast_picks;
    const bool prev_rec0 = std::exchange(e0->recorded_, false);
    const bool prev_rec1 = std::exchange(e1->recorded_, false);

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    // For t >= 5 (when snap_tokens(t) cannot snapshot every prefix position 0..t-2),
    // Engine::keep(n) replays unsnapshotted tokens through e1->run(), which reads GPU0's
    // mid-layer residual from e1->pass_ + (pos_ - e1->pass_at_) * r_row.
    // Queue the small async D2H on dma_st[0] AFTER waking GPU1 so it hides 100% behind GPU1 compute!
    const bool need_pass = (__builtin_popcount(e0->snap_tokens(t)) < t - 1);
    float* pass_dst = nullptr;
    if (need_pass) {
        cudaSetDevice(0);
        pass_dst = e0->pass_rows(t);
    }

    const bool ep2_on = gm::sym_ep2_is_ready();
    const bool use_split_lmhead = !ep2_on && eff_picks && t >= 1 && t <= 4 &&
                                  gm::sym_split_lmhead_enabled_by_env() && !e1->opt_.dump &&
                                  musa_lmhead_fused_argmax_enabled() &&
                                  (dynamic_cast<Qwen4*>(e1) != nullptr) && out_u4 != nullptr && out_u4->is_u3 &&
                                  gm::sym_lmhead_split_ensure(*out_u4);

    // Wave M10-R4 (P0): Restore cold->hot on BOTH cards BEFORE sym_pp_window_stage0 can
    // capture/replay a MUSA Graph (recording_=true or replay skips host q4attn() restore!).
    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e0, e0->bound_, -1);
        herd_q4_hot_tail_prepare_single(e1, e1->bound_, -1);
    }

    if (!sym_pp_window_stage0(e0, tokens, t, pass_dst)) {
        e0->recorded_ = e0->recorded_ || prev_rec0;
        e1->recorded_ = e1->recorded_ || prev_rec1;
        if (picks) { e0->eval_picks_ = true; e1->eval_picks_ = true; }
        cudaSetDevice(prev_dev);
        original_sym_window(e0, tokens, t);
        return;
    }
    const bool lm0_ok = use_split_lmhead &&
                        gm::sym_lmhead_launch_gpu0(t, e1->n_vocab_, e1->output_.scale, e0->st_);
    if (pass_dst) {
        e1->pass_ = pass_dst;
        e1->pass_at_ = e0->pos_;
        e1->pass_n_ = t;
    }
    if (ep2_on) {
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        gm::sym_ep2_sync_peer(1);
    }
    if (!sym_pp_window_stage1(e1, tokens, t, eff_picks, 0, 0, nullptr, 0, lm0_ok)) {
        if (lm0_ok) {
            gm::sym_lmhead_abort_gpu0_wait(e1->st_);
            cudaSetDevice(0);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        }
        if (pass_dst) gm::sym_pp_wait_dma_done(0);
        e0->recorded_ = e0->recorded_ || prev_rec0;
        e1->recorded_ = e1->recorded_ || prev_rec1;
        if (picks) { e0->eval_picks_ = true; e1->eval_picks_ = true; }
        cudaSetDevice(prev_dev);
        original_sym_window(e0, tokens, t);
        return;
    }

    cudaSetDevice(1);
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    if (ep2_on) gm::sym_ep2_sync_peer(0);
    if (pass_dst) gm::sym_pp_wait_dma_done(0);
    if (want_fast_picks) {
        g_fast_picks.base_ptr = e1->h_wlogits_;
        g_fast_picks.vocab = e1->n_vocab_;
        g_fast_picks.valid_rows = t;
        g_fast_picks.picks_ptr = e1->h_picks_;
    }
    if (ep2_on) {
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
    }
    e0->recorded_ = e0->recorded_ || prev_rec0;
    e1->recorded_ = e1->recorded_ || prev_rec1;
    cudaSetDevice(prev_dev);
}
#endif

#if defined(__MUSA_BUILD__)
// Wave X14-B: Dual-card L2 DFlash-2 8-row block-diffusion drafter bridge (0 upstream edits).
// Activated strictly opt-in via HERD_MUSA_DFLASH2_DIR=<dir> or --dflash2 <dir> with --layer-split <= 20
// (so all 5 tap_layers [20,24,28,32,36] reside locally on GPU1 e1 with 0 cross-card tap copies).
struct MusaDflash2SplitState {
    const Engine* owner = nullptr;
    Qwen4* e0 = nullptr;
    Qwen4* e1 = nullptr;
    void* df2_head_dev = nullptr;
    size_t df2_head_bytes = 0;
    std::unique_ptr<DFlash2Drafter> slots[2];
    std::unique_ptr<gm::MusaFastDflash2> fast_df2;
    // Wave X17-A: Cross-card GPU0 tap capture state (unlocks --layer-split 22 with taps [19,23,27,31,35]).
    std::vector<int> g0_tap_slot;   // [n_layer]: global tap slot [0..n_taps) or -1
    std::vector<int> g0_tap_local;  // [n_layer]: GPU0 local tap index [0..g0_n_taps) or -1
    std::vector<int> g0_slot_ids;   // [g0_n_taps]: global tap slot for each GPU0 local tap
    float* d_g0_tap_cur = nullptr;  // GPU0 staging buffer [kMaxRows, g0_n_taps, n_embd]
    bool g0_ring_dirty = false;
    int g0_n_taps = 0;
    bool active = false;
    ~MusaDflash2SplitState() = default;
};

std::atomic<int> g_df2_crosstap_count{0};

std::mutex& musa_dflash2_split_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const Engine*, std::unique_ptr<MusaDflash2SplitState>>& musa_dflash2_split_map() {
    static std::unordered_map<const Engine*, std::unique_ptr<MusaDflash2SplitState>> m;
    return m;
}

MusaDflash2SplitState* musa_dflash2_split_lookup(const Engine* e0) noexcept {
    if (!e0) return nullptr;
    std::lock_guard<std::mutex> lk(musa_dflash2_split_mu());
    auto& m = musa_dflash2_split_map();
    auto it = m.find(e0);
    return (it != m.end() && it->second && it->second->active) ? it->second.get() : nullptr;
}

MusaDflash2SplitState* musa_dflash2_split_lookup_by_e1(const Qwen4* q1) noexcept {
    if (!q1) return nullptr;
    std::lock_guard<std::mutex> lk(musa_dflash2_split_mu());
    for (auto& kv : musa_dflash2_split_map()) {
        if (kv.second && kv.second->active && kv.second->e1 == q1) return kv.second.get();
    }
    return nullptr;
}

bool musa_df2_g0_is_tap_layer(const Engine* e0, int il) noexcept {
    if (g_df2_crosstap_count.load(std::memory_order_relaxed) == 0 || !e0 || il < 0) return false;
    const MusaDflash2SplitState* st = musa_dflash2_split_lookup(e0);
    return st != nullptr && st->g0_n_taps > 0 &&
           il < int(st->g0_tap_local.size()) && st->g0_tap_local[size_t(il)] >= 0;
}

bool musa_df2_g0_tap_desc(const Engine* e0, MusaDf2G0TapDesc& out) noexcept {
    if (g_df2_crosstap_count.load(std::memory_order_relaxed) == 0 || !e0) return false;
    const MusaDflash2SplitState* st = musa_dflash2_split_lookup(e0);
    if (!st || st->g0_n_taps <= 0 || !st->d_g0_tap_cur) return false;
    out.d_cur = st->d_g0_tap_cur;
    out.g0_slot_ids = st->g0_slot_ids.data();
    out.g0_n_taps = st->g0_n_taps;
    return true;
}

bool musa_df2_g1_tap_desc(const Engine* e1, MusaDf2G0TapDesc& out) noexcept {
    if (g_df2_crosstap_count.load(std::memory_order_relaxed) == 0 || !e1) return false;
    const auto* q1 = dynamic_cast<const Qwen4*>(e1);
    const MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(q1);
    if (!st || st->g0_n_taps <= 0 || st->g0_slot_ids.empty()) return false;
    out.d_cur = st->d_g0_tap_cur;
    out.g0_slot_ids = st->g0_slot_ids.data();
    out.g0_n_taps = st->g0_n_taps;
    return true;
}

void musa_dflash2_split_destroy(const Engine* e0) noexcept {
    if (!e0) return;
    std::unique_ptr<MusaDflash2SplitState> st;
    {
        std::lock_guard<std::mutex> lk(musa_dflash2_split_mu());
        auto& m = musa_dflash2_split_map();
        auto it = m.find(e0);
        if (it == m.end()) return;
        st = std::move(it->second);
        m.erase(it);
    }
    if (!st) return;
    if (st->g0_n_taps > 0) {
        g_df2_crosstap_count.fetch_sub(1, std::memory_order_acq_rel);
    }
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(1);
    if (st->fast_df2) {
        st->fast_df2->release();
        st->fast_df2.reset();
    }
    if (st->e1) {
        if (st->e1->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(st->e1->st_));
        if (st->e1->ev_df2_tap_) {
            (void)cudaEventDestroy((cudaEvent_t) st->e1->ev_df2_tap_);
            st->e1->ev_df2_tap_ = nullptr;
        }
        st->e1->df2_.reset();
        st->e1->block_guess_ = false;
        st->e1->draft_ = false;
        st->e1->h_df2_ring_ = nullptr;
        st->e1->d_df2_stage_ = nullptr;
        st->e1->d_df2_backup_ = nullptr;
    }
    if (st->e0) {
        st->e0->block_guess_ = false;
    }
    st->slots[0].reset();
    st->slots[1].reset();
    if (st->df2_head_dev) {
        (void)cudaFree(st->df2_head_dev);
        st->df2_head_dev = nullptr;
    }
    if (st->d_g0_tap_cur) {
        (void)cudaSetDevice(0);
        if (st->e0 && st->e0->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(st->e0->st_));
        (void)cudaFree(st->d_g0_tap_cur);
        st->d_g0_tap_cur = nullptr;
    }
    (void)cudaSetDevice(prev_dev);
}

bool musa_dflash2_split_init(Engine* eng, const Options& o) noexcept {
    if (!eng || !eng->next_ || gm::sym_tp2_enabled_by_env()) return false;
    const char* env_dir = std::getenv("HERD_MUSA_DFLASH2_DIR");
    std::string dir;
    if (env_dir && env_dir[0] != '\0') {
        if (std::strcmp(env_dir, "0") == 0 || std::strcmp(env_dir, "off") == 0) return false;
        dir = env_dir;
    } else if (!o.draft_model.empty()) {
        const std::string& dm = o.draft_model;
        const bool ends_gguf = dm.size() >= 5 && dm.compare(dm.size() - 5, 5, ".gguf") == 0;
        if (ends_gguf) return false;
        dir = dm;
    } else {
        return false;
    }
    auto* q4_0 = dynamic_cast<Qwen4*>(eng);
    auto* q4_1 = dynamic_cast<Qwen4*>(eng->next_.get());
    if (!q4_0 || !q4_1 || eng->device_ != 0 || q4_1->device_ != 1) return false;
    if (eng->opt_.window < 2 || eng->opt_.window > 8) {
        std::fprintf(stderr,
                     "[herd-df2] FATAL: DFlash-2 requires --window in [2..8], got %d (refusing to guess)\n",
                     eng->opt_.window);
        std::abort();
    }
    const auto* out_u4 = gm::imma_lookup_u4_dense(q4_1->output_.p);
    const char* raw_head_env = std::getenv("HERD_MUSA_DF2_RAW_HEAD");
    const bool use_u3_head =
        out_u4 != nullptr && out_u4->is_u3 && out_u4->n_in == q4_1->n_embd_ &&
        out_u4->n_out == q4_1->n_vocab_ && !(raw_head_env && raw_head_env[0] == '1');

    const strata::TensorInfo* out_t = q4_1->gg_ ? q4_1->gg_->find("output.weight") : nullptr;
    size_t head_bytes = 0;
    const void* head_host = nullptr;
    if (!use_u3_head) {
        if (!q4_1->gg_ || !out_t) {
            std::fprintf(stderr, "[herd-df2] FATAL: output.weight tensor not found in GGUF for raw head bind\n");
            return false;
        }
        head_bytes = q4_1->home(*out_t).payload(*out_t);
        head_host = q4_1->home(*out_t).data(*out_t);
        if (!head_bytes || !head_host) {
            std::fprintf(stderr, "[herd-df2] FATAL: output.weight payload unavailable\n");
            return false;
        }
    }

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    struct DevRestore {
        int dev;
        ~DevRestore() { (void)cudaSetDevice(dev); }
    } dr{prev_dev};

    (void)cudaSetDevice(1);
    auto st = std::make_unique<MusaDflash2SplitState>();
    st->owner = eng;
    st->e0 = q4_0;
    st->e1 = q4_1;
    st->df2_head_bytes = head_bytes;

    const void* bind_head_ptr = nullptr;
    uint32_t bind_head_type = 14u;
    if (use_u3_head) {
        // Zero-copy U3_g256 head bind: reuse repacked q4_1->output_.p via musa_native_mmvq seam
        // (saves ~417 MiB GPU1 VRAM and cuts 7-row LM head from 42.5 ms to ~1.1 ms!).
        bind_head_ptr = q4_1->output_.p;
        bind_head_type = 14u; // Q6_K: passes native_mmvq_supported() and keeps il_on=false -> direct musa_native_mmvq
    } else {
        // Fallback: upload independent raw GGUF output.weight (never alias raw native_mmvq with non-U3 repacked bytes).
        if (cudaMalloc(&st->df2_head_dev, head_bytes) != cudaSuccess || !st->df2_head_dev) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "[herd-df2] FATAL: cudaMalloc df2_head_dev (%zu B) failed\n", head_bytes);
            return false;
        }
        if (cudaMemcpy(st->df2_head_dev, head_host, head_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            std::fprintf(stderr, "[herd-df2] FATAL: cudaMemcpy df2_head_dev failed\n");
            return false;
        }
        bind_head_ptr = st->df2_head_dev;
        bind_head_type = out_t->type;
    }

    const bool want_fast_df2 = gm::musa_fast_dflash2_enabled();
    DFlash2Drafter::LoadOptions lopts{};
    const char* q_env = std::getenv("STRATA_POLY_DF2_QUANT");
    if (want_fast_df2) {
        // Minimize upstream DFlash2 shell footprint when MusaFastDflash2 serves all forward compute.
        lopts.quant = DFlash2Drafter::WeightQuant::kQ4_0;
        lopts.codebook_q4 = true;
    } else {
        lopts.quant = (q_env && q_env[0] != '\0') ? DFlash2Drafter::WeightQuant::kAuto
                                                  : DFlash2Drafter::WeightQuant::kQ8_0;
        lopts.codebook_q4 = false;
        if (const char* cb = std::getenv("STRATA_POLY_DF2_CB_Q4"); cb && cb[0] == '1') lopts.codebook_q4 = true;
    }
    lopts.target_n_layer = q4_1->n_layer_;
    lopts.target_n_embd = q4_1->n_embd_;
    lopts.target_n_vocab = q4_1->n_vocab_;

    // Wave X16-A: When MusaFastDflash2 handles all compute, load only 1 upstream DFlash2 shell by default
    // (avoids duplicating unused second shell VRAM & startup time; explicit HERD_MUSA_DFLASH2_SLOTS=2 still honored).
    int n_slots = (want_fast_df2 || eng->opt_.batch <= 0) ? 1 : 2;
    if (const char* sl_env = std::getenv("HERD_MUSA_DFLASH2_SLOTS"); sl_env && sl_env[0] != '\0') {
        if (sl_env[0] == '1' && sl_env[1] == '\0') n_slots = 1;
        else if (sl_env[0] == '2' && sl_env[1] == '\0') n_slots = 2;
        else {
            std::fprintf(stderr, "[herd-df2] FATAL: invalid HERD_MUSA_DFLASH2_SLOTS='%s' (expected 1|2)\n", sl_env);
            std::abort();
        }
    }
    for (int s = 0; s < n_slots; ++s) {
        auto d = std::make_unique<DFlash2Drafter>();
        std::string err;
        if (!d->load(dir, 1, err, lopts)) {
            std::fprintf(stderr, "[herd-df2] FATAL: DFlash2Drafter::load(slot=%d, \"%s\") failed: %s\n",
                         s, dir.c_str(), err.c_str());
            if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        // Wave X17-A: Dual-card tap bounds guard: every tap_layer must live in GPU0 [q4_0->lo_, q4_0->hi_)
        // or GPU1 [q4_1->lo_, q4_1->hi_); taps on GPU0 are captured via musa_q4_layer_tail and piggybacked over DMA.
        const auto& taps = d->tap_layers();
        if (taps.empty()) {
            std::fprintf(stderr, "[herd-df2] FATAL: drafter loaded with empty tap_layers\n");
            if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        for (int il : taps) {
            const bool on_g0 = (il >= q4_0->lo_ && il < q4_0->hi_);
            const bool on_g1 = (il >= q4_1->lo_ && il < q4_1->hi_);
            if (!on_g0 && !on_g1) {
                std::fprintf(stderr,
                             "[herd-df2] FATAL: tap layer %d is outside dual-card ranges "
                             "GPU0 [%d..%d) / GPU1 [%d..%d)\n",
                             il, q4_0->lo_, q4_0->hi_ - 1, q4_1->lo_, q4_1->hi_ - 1);
                if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
                st->df2_head_dev = nullptr;
                return false;
            }
        }
        Qwen4* q4_cap = q4_1;
        if (!d->bind_host_embed([q4_cap](int32_t tok, float* dst) {
                (void)q4_cap->input(tok, 0, dst);
            }, err)) {
            std::fprintf(stderr, "[herd-df2] FATAL: bind_host_embed failed: %s\n", err.c_str());
            (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        if (!d->bind_head(bind_head_ptr, bind_head_type, int(q4_1->n_vocab_), {}, err, q4_1->output_.scale)) {
            std::fprintf(stderr, "[herd-df2] FATAL: bind_head failed: %s\n", err.c_str());
            if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        const int max_d = std::max(1, std::min(d->block_size() - 1, eng->opt_.window - 1));
        d->set_max_drafts(max_d);
        const char* df2_g = std::getenv("STRATA_POLY_DF2_GRAPH");
        // Default OFF on MTT S80 (mp_21): capturing 9 DFlash-2 graphs consumes >1 GiB VRAM and can OOM
        // on 16 GiB GPU1 alongside 21 Qwen4 U4 layers; opt in via STRATA_POLY_DF2_GRAPH=1.
        if (!df2_g || df2_g[0] != '1') d->set_graphs_enabled(false);
        if (!d->prepare(d->landing(), err)) {
            std::string err2;
            std::fprintf(stderr, "[herd-df2] prepare(graphs) slot=%d failed (%s); falling back to eager mode\n",
                         s, err.c_str());
            d->set_graphs_enabled(false);
            if (!d->prepare(d->landing(), err2)) {
                std::fprintf(stderr, "[herd-df2] FATAL: prepare(eager, slot=%d) failed: %s\n", s, err2.c_str());
                (void)cudaFree(st->df2_head_dev);
                st->df2_head_dev = nullptr;
                return false;
            }
        }
        st->slots[s] = std::move(d);
    }

    q4_1->df2_ = std::move(st->slots[0]);
    q4_1->df2_tap_slot_.assign(size_t(q4_1->n_layer_), -1);
    st->g0_tap_slot.assign(size_t(q4_0->n_layer_), -1);
    st->g0_tap_local.assign(size_t(q4_0->n_layer_), -1);
    st->g0_slot_ids.clear();
    const auto& taps = q4_1->df2_->tap_layers();
    for (int s = 0; s < int(taps.size()); ++s) {
        const int il = taps[size_t(s)];
        if (il >= q4_1->lo_ && il < q4_1->hi_ && il >= 0 && il < q4_1->n_layer_) {
            q4_1->df2_tap_slot_[size_t(il)] = s;
        } else if (il >= q4_0->lo_ && il < q4_0->hi_ && il >= 0 && il < q4_0->n_layer_) {
            const int lk = int(st->g0_slot_ids.size());
            st->g0_tap_slot[size_t(il)] = s;
            st->g0_tap_local[size_t(il)] = lk;
            st->g0_slot_ids.push_back(s);
        }
    }
    st->g0_n_taps = int(st->g0_slot_ids.size());
    if (st->g0_n_taps > 0) {
        if (!gm::sym_pp_enabled_by_env() || !gm::sym_pp_init_runtime(/*with_ep2=*/false)) {
            std::fprintf(stderr,
                         "[herd-df2] FATAL: %d tap layer(s) reside on GPU0 [%d..%d), requiring "
                         "HERD_MUSA_SYM_PP=1 (or use --layer-split <= %d so all taps reside on GPU1)\n",
                         st->g0_n_taps, q4_0->lo_, q4_0->hi_ - 1, taps[0]);
            q4_1->df2_.reset();
            if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        const size_t g0_bytes = size_t(DFlash2Drafter::kMaxRows) * size_t(st->g0_n_taps) *
                                size_t(q4_0->n_embd_) * sizeof(float);
        int cur_dev = 0;
        (void)cudaGetDevice(&cur_dev);
        (void)cudaSetDevice(0);
        if (cudaMalloc(&st->d_g0_tap_cur, g0_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaSetDevice(cur_dev);
            std::fprintf(stderr, "[herd-df2] FATAL: cudaMalloc GPU0 tap staging (%zu B) failed\n", g0_bytes);
            q4_1->df2_.reset();
            if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        (void)cudaSetDevice(cur_dev);
    }
    const size_t tap_floats = size_t(q4_1->df2_->n_taps()) * size_t(q4_1->n_embd_);
    q4_1->h_df2_ring_ = static_cast<float*>(q4_1->hmalloc(size_t(Qwen4::kDf2Ring) * tap_floats * sizeof(float),
                                                          "DFlash2 prompt tap ring"));
    q4_1->d_df2_stage_ = static_cast<float*>(q4_1->dmalloc(size_t(Qwen4::kDf2StageRows) * tap_floats * sizeof(float),
                                                            "DFlash2 prompt tap stage"));
    q4_1->d_df2_backup_ = static_cast<float*>(q4_1->dmalloc(
        size_t(DFlash2Drafter::kMaxRows) * tap_floats * sizeof(float), "DFlash2 landing backup"));
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        ev = nullptr;
    }
    q4_1->ev_df2_tap_ = ev;
    q4_1->df2_pending_pos0_ = 0;
    q4_1->df2_pending_n_ = 0;
    q4_1->df2_row_off_ = 0;
    q4_1->df2_in_replay_ = false;
    q4_1->df2_ring_dirty_ = false;

    // Enable block-diffusion drafting on e1 and mirror state on e0 (0 upstream edits).
    q4_1->draft_ = false;
    q4_1->block_layer_ = false;
    q4_1->block_guess_ = true;
    eng->block_guess_ = true;
    if (!q4_1->h_block_) {
        q4_1->h_block_ = static_cast<Likeliest*>(
            q4_1->hmalloc(size_t(DFlash2Drafter::kMaxDrafts) * sizeof(Likeliest), "DFlash2 e1 h_block"));
    }
    if (!eng->h_block_) {
        eng->h_block_ = static_cast<Likeliest*>(
            eng->hmalloc(size_t(DFlash2Drafter::kMaxDrafts) * sizeof(Likeliest), "DFlash2 e0 h_block"));
    }

    // Ensure full_snaps for both cards: wlen up to 8 (7 snaps) so keep(n) never triggers slow replay.
    const int need_snaps = std::max(1, std::min(7, eng->opt_.window - 1));
    auto ensure_full_snaps = [&](Qwen4* q, int dev) {
        if (!q || q->rec_n_ <= 0 || q->snap_places_ >= need_snaps) return;
        (void)cudaSetDevice(dev);
        float* ns = static_cast<float*>(
            q->dmalloc(size_t(need_snaps) * size_t(q->rec_n_) * sizeof(float), "DFlash2 full snaps"));
        q->snap_ = ns;
        q->snap_at_ = ns;
        q->snap_places_ = need_snaps;
        q->full_snaps_ = true;
    };
    ensure_full_snaps(q4_0, 0);
    ensure_full_snaps(q4_1, 1);

    if (want_fast_df2) {
        auto fdf2 = std::make_unique<gm::MusaFastDflash2>();
        std::string ferr;
        Qwen4* q4_cap = q4_1;
        if (fdf2->load(dir, 1, ferr) &&
            fdf2->bind_host_embed([q4_cap](int32_t tok, float* dst) {
                (void)q4_cap->input(tok, 0, dst);
            }, ferr) &&
            fdf2->bind_head(bind_head_ptr, bind_head_type, int64_t(q4_1->n_vocab_), q4_1->output_.scale, ferr)) {
            st->fast_df2 = std::move(fdf2);
        } else {
            std::fprintf(stderr,
                         "[herd-fast-df2] WARNING: MusaFastDflash2 init failed (%s); falling back to upstream DFlash2Drafter\n",
                         ferr.c_str());
        }
    }

    std::fprintf(stderr,
                 "[herd-df2] loaded %d-slot DFlash-2 on GPU1 (dir=%s, layers=%d, block=%d, taps=%d, g0_taps=%d, "
                 "max_drafts=%d, window=%d, head=%s, head_bytes=%zu, full_snaps=%d, fast_imma=%d, fast_vram_mb=%.1f)\n",
                 n_slots, dir.c_str(), q4_1->df2_->config().num_layers, q4_1->df2_->block_size(),
                 q4_1->df2_->n_taps(), st->g0_n_taps, q4_1->df2_->max_drafts(), eng->opt_.window,
                 use_u3_head ? "U3_g256" : "raw_gguf", head_bytes, need_snaps,
                 st->fast_df2 ? 1 : 0, st->fast_df2 ? double(st->fast_df2->vram_bytes()) / (1024.0 * 1024.0) : 0.0);
    st->active = true;
    const bool has_g0_taps = (st->g0_n_taps > 0);
    {
        std::lock_guard<std::mutex> lk(musa_dflash2_split_mu());
        musa_dflash2_split_map()[eng] = std::move(st);
    }
    if (has_g0_taps) {
        g_df2_crosstap_count.fetch_add(1, std::memory_order_release);
    }
    return true;
}

void musa_q4_layer_tail(Qwen4* self, Layer& L, int il, int n) {
    original_q4_layer_tail(self, L, il, n);
    if (g_df2_crosstap_count.load(std::memory_order_relaxed) == 0 || !self || self->df2_ != nullptr) return;
    if (self->rows_of_ || self->in_step_ || n <= 0) return;
    MusaDflash2SplitState* st = musa_dflash2_split_lookup(self);
    if (!st || st->g0_n_taps <= 0 || !st->e1 || !st->e1->df2_) return;
    if (il < 0 || il >= int(st->g0_tap_local.size())) return;
    const int local_k = st->g0_tap_local[size_t(il)];
    if (local_k < 0) return;
    const int global_slot = st->g0_tap_slot[size_t(il)];
    if (global_slot < 0) return;

    const int N = self->n_embd_;
    if (!self->in_read_ && self->df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
        if (!st->d_g0_tap_cur) return;
        float* dst = st->d_g0_tap_cur +
                     (size_t(self->df2_row_off_) * size_t(st->g0_n_taps) + size_t(local_k)) * size_t(N);
        DFlash2Drafter::tap_hc_mean(self->r_, dst, int64_t(st->g0_n_taps) * int64_t(N),
                                    N, self->hc_, n, self->st_);
    } else if (!self->recording_ && self->gr_gate_ && st->e1->h_df2_ring_) {
        const int nt = st->e1->df2_->n_taps();
        DFlash2Drafter::tap_hc_mean(self->r_, self->gr_gate_, int64_t(N), N, self->hc_, n, self->st_);
        const size_t dpitch = size_t(nt) * size_t(N) * sizeof(float);
        const size_t spitch = size_t(N) * sizeof(float);
        const int64_t p0 = self->pos_;
        int off = 0;
        while (off < n) {
            const int rslot = int((p0 + off) % Qwen4::kDf2Ring);
            const int m = std::min(n - off, Qwen4::kDf2Ring - rslot);
            float* dst = st->e1->h_df2_ring_ +
                         (size_t(rslot) * size_t(nt) + size_t(global_slot)) * size_t(N);
            const float* src = self->gr_gate_ + size_t(off) * size_t(N);
            if (cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, size_t(m),
                                  cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(self->st_)) != cudaSuccess) {
                (void)cudaGetLastError();
                throw std::runtime_error("MusaDflash2 GPU0 tap d2h failed");
            }
            off += m;
        }
        st->g0_ring_dirty = true;
    }
}

void musa_q4_on_read_done(Qwen4* self, int64_t pos0, int n) {
    MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self);
    if (st && st->g0_ring_dirty) {
        int prev_dev = 0;
        (void)cudaGetDevice(&prev_dev);
        (void)cudaSetDevice(0);
        if (st->e0 && st->e0->st_) {
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(st->e0->st_));
        }
        (void)cudaSetDevice(prev_dev);
        st->g0_ring_dirty = false;
        if (self) self->df2_ring_dirty_ = true;
    }
    if (!st || !st->fast_df2 || !self || !self->df2_ || n <= 0) {
        original_q4_on_read_done(self, pos0, n);
        return;
    }
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(1);
    struct DevRestore {
        int dev;
        ~DevRestore() { (void)cudaSetDevice(dev); }
    } dr{prev_dev};
    std::string err;
    if (self->df2_pending_n_ > 0) {
        if (self->ev_df2_tap_) {
            (void)cudaStreamWaitEvent(static_cast<cudaStream_t>(st->fast_df2->stream()),
                                      (cudaEvent_t) self->ev_df2_tap_, 0);
        }
        if (!st->fast_df2->context(self->df2_->landing(), self->df2_pending_n_, self->df2_pending_pos0_,
                                   st->fast_df2->stream(), err)) {
            throw std::runtime_error("MusaFastDflash2 pending context failed: " + err);
        }
        self->df2_pending_n_ = 0;
    }
    if (self->df2_ring_dirty_) {
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(self->st_));
        const size_t tap_floats = size_t(self->df2_->n_taps()) * size_t(self->n_embd_);
        const auto& cfg = st->fast_df2->config();
        const int64_t keep = cfg.use_sliding_window ? int64_t(cfg.sliding_window) : int64_t(Qwen4::kDf2Ring);
        const int64_t end = pos0 + int64_t(n);
        int64_t cur = std::max(pos0, end - keep);
        while (cur < end) {
            const int rslot = int(cur % Qwen4::kDf2Ring);
            const int m = int(std::min<int64_t>({int64_t(Qwen4::kDf2StageRows), end - cur,
                                                 int64_t(Qwen4::kDf2Ring - rslot)}));
            if (cudaMemcpy(self->d_df2_stage_, self->h_df2_ring_ + size_t(rslot) * tap_floats,
                           size_t(m) * tap_floats * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                throw std::runtime_error("MusaFastDflash2 ring stage h2d failed");
            }
            if (!st->fast_df2->context(self->d_df2_stage_, m, cur, st->fast_df2->stream(), err)) {
                throw std::runtime_error("MusaFastDflash2 prefill context failed: " + err);
            }
            cur += m;
        }
        self->df2_ring_dirty_ = false;
    }
}

void musa_q4_guess_block(Qwen4* self, int32_t token) {
    MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self);
    if (!st || !st->fast_df2 || !self || !self->df2_) {
        original_q4_guess_block(self, token);
        return;
    }
    self->block_n_ = 0;
    const int room = int(std::min<int64_t>(int64_t(self->opt_.window - 1), self->opt_.max_context - self->pos_ - 1));
    const int nd = std::min(room, st->fast_df2->config().block_size - 1);
    if (nd < 1) return;

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(1);
    struct DevRestore {
        int dev;
        ~DevRestore() { (void)cudaSetDevice(dev); }
    } dr{prev_dev};

    int n_new = 0;
    int64_t pos0 = self->pos_;
    const float* taps = nullptr;
    if (self->df2_pending_n_ > 0) {
        if (self->df2_pending_pos0_ + self->df2_pending_n_ == self->pos_) {
            if (self->ev_df2_tap_) {
                (void)cudaStreamWaitEvent(static_cast<cudaStream_t>(st->fast_df2->stream()),
                                          (cudaEvent_t) self->ev_df2_tap_, 0);
            }
            n_new = self->df2_pending_n_;
            pos0 = self->df2_pending_pos0_;
            taps = self->df2_->landing();
        }
        self->df2_pending_n_ = 0;
    }
    int32_t toks[gm::MusaFastDflash2::kMaxDrafts] = {};
    float probs[gm::MusaFastDflash2::kMaxDrafts] = {};
    std::string err;
    if (!st->fast_df2->draft(taps, n_new, pos0, token, nd, toks, probs, st->fast_df2->stream(), err)) {
        throw std::runtime_error("MusaFastDflash2 draft failed: " + err);
    }
    for (int i = 0; i < nd; ++i) {
        self->h_block_[i].token = toks[i];
        self->h_block_[i].prob = probs[i];
    }
    self->block_n_ = nd;
}

void musa_q4_on_reset(Qwen4* self) {
    if (MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self)) {
        st->g0_ring_dirty = false;
        if (st->fast_df2) st->fast_df2->reset();
    }
    original_q4_on_reset(self);
}
#endif

#if defined(__MUSA_BUILD__)
// Wave CDM-11: GPU0 independent blk.40-only mini-engine e_dr0 for zero-bubble B=2 Tik-Tok draft overlap.
std::mutex& musa_gpu0_draft_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const Engine*, std::unique_ptr<Qwen4>>& musa_gpu0_draft_map() {
    static std::unordered_map<const Engine*, std::unique_ptr<Qwen4>> m;
    return m;
}

Qwen4* musa_gpu0_draft_lookup(const Engine* e0) noexcept {
    if (!e0) return nullptr;
    std::lock_guard<std::mutex> lk(musa_gpu0_draft_mu());
    auto& m = musa_gpu0_draft_map();
    auto it = m.find(e0);
    return (it != m.end()) ? it->second.get() : nullptr;
}

void musa_gpu0_draft_destroy(const Engine* e0) noexcept {
    if (!e0) return;
    std::unique_ptr<Qwen4> dr0;
    {
        std::lock_guard<std::mutex> lk(musa_gpu0_draft_mu());
        auto& m = musa_gpu0_draft_map();
        auto it = m.find(e0);
        if (it == m.end()) return;
        dr0 = std::move(it->second);
        m.erase(it);
    }
    if (dr0) {
        int prev_dev = 0;
        (void)cudaGetDevice(&prev_dev);
        (void)cudaSetDevice(0);
        if (dr0->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(dr0->st_));
        dr0.reset();
        (void)cudaSetDevice(prev_dev);
    }
}

bool musa_gpu0_draft_init(Engine* e0, const Options& o) noexcept {
    if (!e0 || !e0->next_ || !e0->next_->draft_ || gm::sym_tp2_enabled_by_env() ||
        !gm::sym_pp_gpu0_draft_enabled_by_env()) {
        return false;
    }
    auto* q4_0 = dynamic_cast<Qwen4*>(e0);
    auto* q4_1 = dynamic_cast<Qwen4*>(e0->next_.get());
    if (!q4_0 || !q4_1 || e0->device_ != 0 || q4_1->device_ != 1 ||
        e0->opt_.basinkv || q4_0->kv_ring() != 0 || q4_1->kv_ring() != 0 || q4_1->kv_rs_ != 0) {
        return false;
    }
    if (!gm::sym_pp_init_runtime(/*with_ep2=*/false) || !gm::sym_pp_is_ready()) {
        return false;
    }

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    struct RestoreDev {
        int dev;
        ~RestoreDev() { (void)cudaSetDevice(dev); }
    } rd{prev_dev};

    if (cudaSetDevice(0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    try {
        auto dr0 = std::make_unique<Qwen4>();
        Options do_opt = o;
        do_opt.layer_split.clear();
        do_opt.draft = true;
        do_opt.vram_pool = false;
        do_opt.window = e0->opt_.window;
        dr0->workers_ = e0->workers_;
        dr0->lo_ = q4_1->n_layer_;
        dr0->end_ = -1;
        dr0->split_ = false;
        dr0->load(do_opt);

        // Upstream Engine::alloc() allocates d_ids_/d_wts_/d_slots_ inside `if (mmq_)`, where
        // the MMQ tile scan only covers [0, n_layer_). For blk.40-only dr0 (lo_ == hi_ == n_layer_),
        // mmq_ is null, so allocate the ~85 KiB IMMA MoE routing scratch via dr0->dmalloc() (tracked
        // & freed automatically by Engine::~Engine() on device 0 with zero leaks).
        if (!dr0->d_ids_ || !dr0->d_wts_ || !dr0->d_slots_) {
            const size_t rr = size_t(std::max(1, dr0->card_rows()));
            if (!dr0->d_ids_) {
                dr0->d_ids_ = static_cast<int32_t*>(dr0->dmalloc(rr * sizeof(int32_t), "gpu0 draft d_ids"));
            }
            if (!dr0->d_wts_) {
                dr0->d_wts_ = static_cast<float*>(dr0->dmalloc(rr * sizeof(float), "gpu0 draft d_wts"));
            }
            if (!dr0->d_slots_) {
                const size_t nslots = size_t(std::max(1, dr0->n_layer_)) * size_t(std::max(1, dr0->n_expert_));
                dr0->d_slots_ = static_cast<void**>(dr0->dmalloc(nslots * sizeof(void*), "gpu0 draft d_slots"));
                (void)cudaMemset(dr0->d_slots_, 0, nslots * sizeof(void*));
            }
        }

        const int il = dr0->n_layer_;
        const bool ok =
            dr0->draft_ && dr0->all_cached() &&
            dr0->device_ == 0 && il == q4_1->n_layer_ &&
            il >= 0 && il < int(dr0->layers_.size()) && il < int(dr0->blocks_.size()) &&
            dr0->layers_[size_t(il)].moe &&
            dr0->hn_ && dr0->d_picks_ && dr0->h_picks_ &&
            dr0->d_ids_ && dr0->d_wts_ && dr0->d_slots_ &&
            dr0->hc_dim_ == q4_1->hc_dim_ &&
            dr0->sequences() == q4_1->sequences() &&
            dr0->kv_rs_ == 0 &&
            gm::imma_lookup_u4_experts(dr0.get(), il) != nullptr &&
            musa_layer_slots(dr0.get(), il) != nullptr &&
            gm::imma_lookup_u4_dense(dr0->output_.p) != nullptr;
        if (!ok) {
            std::fprintf(stderr, "[herd-sym-pp] GPU0 blk.40 mini-engine validation failed; falling back to GPU1 draft\n");
            dr0.reset();
            return false;
        }
        size_t free_b = 0, total_b = 0;
        (void)cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr,
                     "[herd-sym-pp] GPU0 blk.40 mini-engine ACTIVE (lo=%d, cached=%d, seqs=%d, gpu0_free=%.0f MiB)\n",
                     dr0->lo_, dr0->cached_, dr0->sequences(), double(free_b) / double(1ull << 20));
        std::lock_guard<std::mutex> lk(musa_gpu0_draft_mu());
        musa_gpu0_draft_map()[e0] = std::move(dr0);
        return true;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "[herd-sym-pp] GPU0 blk.40 mini-engine init error (%s); falling back to GPU1 draft\n",
                     err.what());
        return false;
    } catch (...) {
        std::fprintf(stderr, "[herd-sym-pp] GPU0 blk.40 mini-engine unknown init error; falling back to GPU1 draft\n");
        return false;
    }
}

bool sync_blk40_kv_and_hn(Qwen4* src, Qwen4* dst, int seq, int64_t pos_from, int64_t pos_to) noexcept {
    if (!src || !dst || src->n_layer_ != dst->n_layer_ || src->hc_dim_ != dst->hc_dim_ ||
        src->kv_rs_ != 0 || dst->kv_rs_ != 0 ||
        seq < 0 || seq >= src->sequences() || seq >= dst->sequences()) {
        return false;
    }
    const int il = src->n_layer_;
    if (il < 0 || il >= int(src->blocks_.size()) || il >= int(dst->blocks_.size())) return false;

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    struct RestoreDev {
        int dev;
        ~RestoreDev() { (void)cudaSetDevice(dev); }
    } rd{prev_dev};

    try {
        // 1. Drain src compute stream so all writes in VRAM are globally visible.
        if (cudaSetDevice(src->device_) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        src->hold(seq);
        if (src->st_ && cudaStreamSynchronize(static_cast<cudaStream_t>(src->st_)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        // 2. Bind dst sequence and grow KV backing store to cover target positions (including ahead_pos_ row).
        if (cudaSetDevice(dst->device_) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        dst->hold(seq);
        dst->end_read();
        const int64_t eff_pos_to =
            (src->ahead_pos_ >= 0) ? std::max<int64_t>(pos_to, src->ahead_pos_ + 1) : pos_to;
        const int64_t need_rows = std::max<int64_t>(eff_pos_to, src->pos_) + 3;
        if (need_rows > dst->opt_.max_context) return false;
        dst->cover(need_rows);

        // 3. Synchronize scalar sequence metadata (pos, ahead_pos/tok, images -> exact turn(row)).
        const int64_t cap_rows = std::min(src->kv_rows_, dst->kv_rows_);
        const int64_t r_from = std::max<int64_t>(0, pos_from);
        const int64_t r_to = std::min<int64_t>(std::max<int64_t>(0, eff_pos_to), cap_rows);
        dst->pos_ = src->pos_;
        if (src->ahead_pos_ >= 0 && r_to > src->ahead_pos_) {
            dst->ahead_pos_ = src->ahead_pos_;
            dst->ahead_tok_ = src->ahead_tok_;
        } else {
            dst->ahead_pos_ = -1;
            dst->ahead_tok_ = -1;
        }
        dst->images_ = src->images_;
        ++dst->images_set_;

        cudaStream_t src_st = static_cast<cudaStream_t>(src->st_);
        cudaStream_t dst_st = static_cast<cudaStream_t>(dst->st_);
        std::vector<uint8_t> stage;

        // Helper: VMM-safe two-hop transfer (src-local D2H -> dst-local H2D) for VMM-backed KV planes.
        // Engine::kv_alloc() uses cuMemSetAccess(count=1) granting single-device access only,
        // so cross-GPU D2D on VMM KV planes is invalid on MUSA/CUDA. sync_blk40_kv_and_hn
        // runs only once at burst entry/exit (<0.5 MiB delta -> <0.05 ms/64 beats).
        auto copy_cross_gpu = [&](const void* src_ptr, void* dst_ptr, size_t bytes, const char* tag) -> bool {
            if (bytes == 0) return true;
            stage.resize(bytes);
            if (cudaSetDevice(src->device_) != cudaSuccess) {
                std::fprintf(stderr, "[herd-sym-pp] sync_blk40(%s): set src dev=%d failed\n", tag, src->device_);
                (void)cudaGetLastError();
                return false;
            }
            cudaError_t e1 = cudaMemcpyAsync(stage.data(), src_ptr, bytes, cudaMemcpyDeviceToHost, src_st);
            if (e1 == cudaSuccess) e1 = cudaStreamSynchronize(src_st);
            if (e1 != cudaSuccess) {
                std::fprintf(stderr, "[herd-sym-pp] sync_blk40(%s): D2H dev=%d bytes=%zu failed: %s\n",
                             tag, src->device_, bytes, cudaGetErrorString(e1));
                (void)cudaGetLastError();
                return false;
            }
            if (cudaSetDevice(dst->device_) != cudaSuccess) {
                std::fprintf(stderr, "[herd-sym-pp] sync_blk40(%s): set dst dev=%d failed\n", tag, dst->device_);
                (void)cudaGetLastError();
                return false;
            }
            cudaError_t e2 = cudaMemcpyAsync(dst_ptr, stage.data(), bytes, cudaMemcpyHostToDevice, dst_st);
            if (e2 == cudaSuccess) e2 = cudaStreamSynchronize(dst_st);
            if (e2 != cudaSuccess) {
                std::fprintf(stderr, "[herd-sym-pp] sync_blk40(%s): H2D dev=%d bytes=%zu failed: %s\n",
                             tag, dst->device_, bytes, cudaGetErrorString(e2));
                (void)cudaGetLastError();
                return false;
            }
            return true;
        };

        // 4. Copy hn_[0] (plain dmalloc non-VMM row 0 = last trunk residual, hc_dim_ floats = 32 KiB) via UVA D2D.
        const size_t hn_bytes = size_t(src->hc_dim_) * sizeof(float);
        if (src->hn_ && dst->hn_ && hn_bytes > 0) {
            cudaError_t eh = cudaMemcpyAsync(dst->hn_, src->hn_, hn_bytes, cudaMemcpyDeviceToDevice, dst_st);
            if (eh == cudaSuccess) eh = cudaStreamSynchronize(dst_st);
            if (eh != cudaSuccess) {
                std::fprintf(stderr, "[herd-sym-pp] sync_blk40(hn0): UVA D2D failed: %s\n", cudaGetErrorString(eh));
                (void)cudaGetLastError();
                return false;
            }
        }

        // 5. Copy every active blk.40 KV & indexer plane using Engine::bufs_ exact (bytes, per) metadata.
        auto find_buf = [](const Engine* eng, const void* ptr, size_t& out_bytes, int& out_per) -> bool {
            if (!eng || !ptr) return false;
            for (const auto& b : eng->bufs_) {
                if (b.p == ptr) {
                    out_bytes = b.bytes;
                    out_per = b.per;
                    return true;
                }
            }
            return false;
        };

        const auto& bs = src->blocks_[size_t(il)];
        const auto& bd = dst->blocks_[size_t(il)];
        const std::pair<const void*, void*> planes[] = {
            {bs.k_codes, bd.k_codes},
            {bs.k_scales, bd.k_scales},
            {bs.v_codes, bd.v_codes},
            {bs.v_scales, bd.v_scales},
            {bs.keys, bd.keys},
            {bs.vals, bd.vals},
            {bs.k_q4, bd.k_q4},
            {bs.v_q4, bd.v_q4},
            {bs.idx_pool, bd.idx_pool},
            {bs.idx_raw_ring, bd.idx_raw_ring},
        };

        int plane_idx = 0;
        for (const auto& [sp, dp] : planes) {
            const int pid = plane_idx++;
            if (!sp && !dp) continue;
            if (!sp || !dp) {
                std::fprintf(stderr, "[herd-sym-pp] sync_blk40: plane[%d] null mismatch sp=%p dp=%p\n", pid, sp, dp);
                return false;
            }
            size_t s_bytes = 0, d_bytes = 0;
            int s_per = 0, d_per = 0;
            if (!find_buf(src, sp, s_bytes, s_per) || !find_buf(dst, dp, d_bytes, d_per) ||
                s_bytes != d_bytes || s_per != d_per) {
                std::fprintf(stderr,
                             "[herd-sym-pp] sync_blk40: plane[%d] buf meta mismatch s=(%zu,%d) d=(%zu,%d)\n",
                             pid, s_bytes, s_per, d_bytes, d_per);
                return false;
            }
            size_t byte_off = 0;
            size_t byte_len = 0;
            if (s_per == 0) {
                // seq_alloc() fixed buffer (e.g. idx_raw_ring): always copy complete buffer.
                byte_off = 0;
                byte_len = s_bytes;
            } else if (s_per == 1) {
                // Per-row KV plane (saw4k4v codes/scales, q8_0, bf16, q4_0): exact [r_from, r_to).
                if (r_to > r_from) {
                    byte_off = size_t(r_from) * s_bytes;
                    byte_len = size_t(r_to - r_from) * s_bytes;
                }
            } else {
                // Strided block plane (idx_pool, per = idx_block): cover all blocks touching [r_from, r_to).
                const int64_t max_blk = (cap_rows + s_per - 1) / s_per;
                const int64_t b_from = r_from / s_per;
                const int64_t b_to = std::min<int64_t>((r_to + s_per - 1) / s_per, max_blk);
                if (b_to > b_from) {
                    byte_off = size_t(b_from) * s_bytes;
                    byte_len = size_t(b_to - b_from) * s_bytes;
                }
            }
            if (byte_len > 0) {
                const auto* src_ptr = static_cast<const uint8_t*>(sp) + byte_off;
                auto* dst_ptr = static_cast<uint8_t*>(dp) + byte_off;
                if (!copy_cross_gpu(src_ptr, dst_ptr, byte_len, "kv_plane")) {
                    return false;
                }
            }
        }
        return true;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "[herd-sym-pp] sync_blk40 exception: %s\n", err.what());
        (void)cudaGetLastError();
        return false;
    } catch (...) {
        std::fprintf(stderr, "[herd-sym-pp] sync_blk40 unknown exception\n");
        (void)cudaGetLastError();
        return false;
    }
}

std::unique_ptr<Engine> musa_engine_open(const Options& o) {
    struct DraftReqGuard {
        int prev;
        ~DraftReqGuard() { g_sym_tp2_open_draft_req = prev; }
    } drg{g_sym_tp2_open_draft_req};
    g_sym_tp2_open_draft_req = o.draft ? 1 : 0;
    auto eng = original_engine_open(o);
    if (eng) {
        (void)musa_dflash2_split_init(eng.get(), o);
    }
    if (eng && eng->next_ && eng->next_->draft_ &&
        !gm::sym_tp2_enabled_by_env() && gm::sym_pp_gpu0_draft_enabled_by_env()) {
        (void)musa_gpu0_draft_init(eng.get(), o);
    }
    return eng;
}

void musa_engine_load(Engine* e, const Options& o) {
    if (e && e->split_ && gm::sym_tp2_enabled_by_env() && dynamic_cast<Qwen4*>(e) != nullptr) {
        int dev = 0;
        (void)cudaGetDevice(&dev);
        if ((dev == 0 || dev == 1) && gm::sym_tp2_init_runtime()) {
            e->lo_ = 0;
            e->end_ = -1;
            Options so = o;
            if (g_sym_tp2_open_draft_req >= 0) {
                so.draft = (g_sym_tp2_open_draft_req != 0);
            }
            gm::SymTp2EngineInfo pre{};
            pre.engine = e;
            pre.stream = nullptr;
            pre.rank = dev;
            (void)gm::sym_tp2_register_engine(pre);
            try {
                original_engine_load(e, so);
            } catch (...) {
                gm::sym_tp2_unregister_engine(e);
                throw;
            }
            gm::sym_tp2_update_engine_stream(e, e->st_);
            return;
        }
    }
    // Wave X42-B: Single-GPU compact U3 load slimming (stage_mib 128->1 saves 127 MiB;
    // prompt_batch > 256 -> 256 halves draft state_floats rows_*dh on <= 18 GiB cards).
    if (e && !e->split_ && !e->next_ && dynamic_cast<Qwen4*>(e) != nullptr &&
        musa_single_gpu_fastpath_enabled()) {
        const char* u3_env = std::getenv("HERD_MUSA_U3_EXPERTS");
        const bool u3_req = u3_env &&
            ((u3_env[0] == '1' && u3_env[1] == '\0') ||
             std::strcmp(u3_env, "main") == 0 || std::strcmp(u3_env, "MAIN") == 0 ||
             std::strcmp(u3_env, "auto") == 0 || std::strcmp(u3_env, "AUTO") == 0);
        if (u3_req) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                total_b > 0 && total_b <= (size_t(18) << 30)) {
                Options so = o;
                bool trimmed = false;
                if (so.stage_mib == 0) {
                    so.stage_mib = 1;
                    trimmed = true;
                }
                if (musa_single_gpu_trim_prompt_enabled() && so.draft && so.batch > 0 && so.prompt_batch > 256) {
                    so.prompt_batch = 256;
                    trimmed = true;
                }
                if (trimmed) {
                    std::fprintf(stderr,
                                 "[herd-musa] single-GPU U3 compact load on dev=%d (total=%zu MiB): "
                                 "stage_mib=%d->%d prompt_batch=%d->%d\n",
                                 e->device_, total_b >> 20,
                                 o.stage_mib, so.stage_mib, o.prompt_batch, so.prompt_batch);
                    original_engine_load(e, so);
                    return;
                }
            } else {
                (void)cudaGetLastError();
            }
        }
    }
    original_engine_load(e, o);
}
#endif

#if defined(__MUSA_BUILD__)
// Wave M2 Hardening: Unconditionally hook Engine::~Engine() inside grouped-moe so
// herd_musa_pre_engine_destroy always runs even when HERD_TQ_KV is unset (native Q8_0 mode),
// preventing mtgpu 5.2.0 BO leak / SIGABRT teardown crashes. Chains cleanly with turboquant-kv.
void musa_engine_destroy(Engine* e) {
    herd_musa_pre_engine_destroy(e);
    original_musa_engine_destroy(e);
}
#endif

int register_seams() {
    enum class Pad { none, clang, compiler };
    bool prompt_only = false;
#if !defined(STRATA_USE_HIP)
    if (const char* setting = std::getenv("HERD_GROUPED_MOE_INKLING_PREFILL_ONLY"))
        prompt_only = std::strcmp(setting, "1") == 0;
#endif
    const struct {
        const char* symbol;
        const char* name;
        void* replacement;
        void** original;
        Pad pad = Pad::none;
        bool grouped_prompt = false;
    } seams[] = {
        {"_ZN6strata4poly6Engine8lin_pairERKNS0_3DevES4_PKfPfS7_iPKv", "grouped-moe.wide-q8-pair", herd::raw(&lin_pair), reinterpret_cast<void**>(&original_lin_pair), Pad::compiler},
        {"_ZN6strata7kernels21native_mmvq_ids_groupEPKiiPvS3_", "grouped-moe.assignments", herd::raw(&make_groups), reinterpret_cast<void**>(&original_group), Pad::clang},
        {"_ZN6strata7kernels15native_mmvq_idsEiRKNS0_7MmvqIdsEiiiPv", "grouped-moe.routed", herd::raw(&routed), reinterpret_cast<void**>(&original_ids), Pad::clang},
        {"_ZN6strata7kernels16native_q8_0_mmvqEPKvS2_PfiiiPv", "grouped-moe.q8", herd::raw(&dense), reinterpret_cast<void**>(&original_dense), Pad::clang},
        {"_ZN6strata7kernels16native_mmvq_pairEiPKvS2_S2_PfS3_iiiPvi", "grouped-moe.q8-pair", herd::raw(&pair), reinterpret_cast<void**>(&original_pair), Pad::clang},
        {"_ZN6strata4poly6Engine8moe_cardERNS0_5LayerEiibiib", "grouped-moe.wide-route", herd::raw(&moe_card), reinterpret_cast<void**>(&original_moe)},
        {"_ZN6strata4poly6Engine7lin_rawERKNS0_3DevEPKfPfiPKvib", "grouped-moe.wide-q8", herd::raw(&lin_raw), reinterpret_cast<void**>(&original_lin), Pad::compiler},
#if defined(STRATA_USE_HIP)
        {"_ZN6strata7kernels18gemm_iq_i8_groupedEiPKvmiiS2_lPKiiiS4_PflPvS4_PKl", "grouped-moe.routed-prefill", herd::raw(&routed_prefill), reinterpret_cast<void**>(&original_prefill), Pad::compiler},
        {"_ZN6strata4poly8gemv_f32EPKfS2_PfiiiiPv", "grouped-moe.fp32", herd::raw(&fp32), reinterpret_cast<void**>(&original_fp32), Pad::clang},
        {"_ZN6strata4poly9gemv_pairEiPKvS2_PKfPfS5_iiiiPv", "grouped-moe.fp32-pair", herd::raw(&fp32_pair), reinterpret_cast<void**>(&original_fp32_pair), Pad::clang},
        {"_ZN6strata4poly6Qwen3510moe_sharedERKNS0_5LayerEii", "grouped-moe.shared-decode", herd::raw(&shared), reinterpret_cast<void**>(&original_shared)},
#endif
        {"_ZN6strata4poly5Qwen410moe_sharedERKNS0_5LayerEii", "grouped-moe.qwen4-shared-decode", herd::raw(&q4_shared), reinterpret_cast<void**>(&original_q4_shared)},
#if defined(__MUSA_BUILD__)
        {"_ZN6strata4poly5Qwen49gr_finishERKNS1_9GrWeightsEbPfPvS5_i", "grouped-moe.qwen4-gr-finish", herd::raw(&q4_gr_finish), reinterpret_cast<void**>(&original_q4_gr_finish)},
        {"_ZN6strata4poly5Qwen47gr_readERKNS1_9GrWeightsEPKfPfPvS7_i", "grouped-moe.qwen4-gr-read", herd::raw(&q4_gr_read_musa), reinterpret_cast<void**>(&original_q4_gr_read), Pad::compiler},
        {"_ZN6strata4poly5Qwen419gr_read_after_writeERKNS1_9GrWeightsEPfPKfS7_S5_PvS5_i", "grouped-moe.qwen4-gr-read-after-write", herd::raw(&q4_gr_read_after_write_musa), reinterpret_cast<void**>(&original_q4_gr_read_after_write), Pad::compiler},
        {"_ZN6strata4poly19q4_mul_sigmoid_q8_1EPKfS2_PviiiS3_", "grouped-moe.qwen4-mul-sigmoid-q8", herd::raw(&q4_mul_sigmoid_q8_1_seam), reinterpret_cast<void**>(&original_q4_mul_sigmoid_q8_1)},
        {"_ZN6strata4poly16q4_mtp_eh_concatEPKfS2_S2_S2_PfiiifPv", "grouped-moe.qwen4-mtp-eh-concat", herd::raw(&q4_mtp_eh_concat_seam), reinterpret_cast<void**>(&original_q4_mtp_eh_concat)},
        {"_ZN6strata4poly23q4_moe_combine_gr_writeEPfPKfS3_S3_S3_S3_PKiS3_S1_liiiiPv", "grouped-moe.qwen4-moe-combine-gr-write", herd::raw(&q4_moe_combine_gr_write_seam), reinterpret_cast<void**>(&original_q4_moe_combine_gr_write)},
        {"_ZN6strata4poly5Qwen49lin_mixedEPKPKNS0_3DevEPKPfii", "grouped-moe.qwen4-lin-mixed", herd::raw(&q4_lin_mixed), reinterpret_cast<void**>(&original_q4_lin_mixed)},
        {"_ZNK6strata4poly5Qwen413moe_sum_laterEi", "grouped-moe.qwen4-moe-sum-later", herd::raw(&q4_moe_sum_later), reinterpret_cast<void**>(&original_q4_moe_sum_later)},
        {"_ZN6strata4poly8gemv_f32EPKfS2_PfiiiiPv", "grouped-moe.musa-fp32", herd::raw(&musa_gemv_f32_seam), reinterpret_cast<void**>(&original_musa_gemv_f32), Pad::clang},
        {"_ZN6strata4poly9gemv_pairEiPKvS2_PKfPfS5_iiiiPv", "grouped-moe.musa-fp32-pair", herd::raw(&musa_gemv_pair_seam), reinterpret_cast<void**>(&original_musa_gemv_pair), Pad::clang},
        {"_ZN6strata4poly6Engine9upload_asEPKNS_10TensorInfoERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEllNS1_4WantEPFffE", "grouped-moe.musa-imma-upload-as", herd::raw(&musa_upload_as), reinterpret_cast<void**>(&original_upload_as), Pad::compiler},
        {"_ZN6strata4poly6Engine17fill_expert_cacheEv", "grouped-moe.musa-imma-fill-experts", herd::raw(&musa_fill_expert_cache), reinterpret_cast<void**>(&original_fill_expert_cache), Pad::compiler},
        {"_ZN6strata4poly6Engine3moeERNS0_5LayerEiiPKSt8functionIFvvEE", "grouped-moe.musa-imma-moe-host", herd::raw(&musa_moe_host), reinterpret_cast<void**>(&original_moe_host), Pad::compiler},
        {"_ZN6strata4poly6Engine10moe_routerERKNS0_5LayerEi", "grouped-moe.musa-moe-router", herd::raw(&musa_moe_router), reinterpret_cast<void**>(&original_moe_router), Pad::compiler},
        {"_ZN6strata4poly6Engine4stepEPKiS3_i", "grouped-moe.musa-sym-pp-step3", herd::raw(&musa_sym_pp_step3), reinterpret_cast<void**>(&original_sym_step3), Pad::compiler},
        {"_ZN6strata4poly6Engine4stepEPKiS3_iS3_", "grouped-moe.musa-sym-pp-step4", herd::raw(&musa_sym_pp_step4), reinterpret_cast<void**>(&original_sym_step4), Pad::compiler},
        {"_ZN6strata4poly6Engine10draft_manyEPKiS3_iPi", "grouped-moe.musa-sym-pp-draft-many", herd::raw(&musa_sym_pp_draft_many), reinterpret_cast<void**>(&original_sym_draft_many), Pad::compiler},
        {"_ZN6strata4poly6Engine9keep_stepEPKi", "grouped-moe.musa-sym-pp-keep-step", herd::raw(&musa_sym_pp_keep_step), reinterpret_cast<void**>(&original_sym_keep_step), Pad::compiler},
        {"_ZN6strata4poly6Engine4evalEPKiib", "grouped-moe.musa-sym-pp-eval", herd::raw(&musa_sym_pp_eval), reinterpret_cast<void**>(&original_sym_eval), Pad::compiler},
        {"_ZN6strata4poly6Engine4readEPKiiPKNS1_4MarkEiPKSt8functionIFbiiEEPKNS1_6CoReadEi", "grouped-moe.musa-sym-pp-read", herd::raw(&musa_sym_pp_read), reinterpret_cast<void**>(&original_sym_read), Pad::compiler},
        {"_ZN6strata4poly6Engine6windowEPKii", "grouped-moe.musa-sym-pp-window", herd::raw(&musa_sym_pp_window), reinterpret_cast<void**>(&original_sym_window), Pad::compiler},
        {"_ZN6strata4poly6Engine5draftEiiPf", "grouped-moe.musa-sym-pp-draft", herd::raw(&musa_sym_pp_draft), reinterpret_cast<void**>(&original_sym_draft), Pad::compiler},
        {"_ZN6strata4poly5Qwen410draft_stepEii", "grouped-moe.qwen4-draft-step", herd::raw(&musa_q4_draft_step), reinterpret_cast<void**>(&original_q4_draft_step), Pad::compiler},
        {"_ZN6strata4poly5Qwen410draft_rowsEPKiii", "grouped-moe.qwen4-draft-rows", herd::raw(&musa_q4_draft_rows), reinterpret_cast<void**>(&original_q4_draft_rows), Pad::compiler},
        {"_ZN6strata4poly11most_likelyEPKfi", "grouped-moe.musa-most-likely", herd::raw(&musa_most_likely), reinterpret_cast<void**>(&original_most_likely), Pad::compiler},
        {"_ZN6strata4poly6Engine4openERKNS0_7OptionsE", "grouped-moe.musa-engine-open", herd::raw(&musa_engine_open), reinterpret_cast<void**>(&original_engine_open), Pad::compiler},
        {"_ZN6strata4poly6Engine4loadERKNS0_7OptionsE", "grouped-moe.musa-engine-load", herd::raw(&musa_engine_load), reinterpret_cast<void**>(&original_engine_load), Pad::compiler},
        {"_ZN6strata4poly6EngineD2Ev", "grouped-moe.musa-engine-destroy", herd::raw(&musa_engine_destroy), reinterpret_cast<void**>(&original_musa_engine_destroy), Pad::compiler},
#endif
        {"_ZN6strata4poly6Qwen3510route_cardEiiPiPf", "grouped-moe.route-group", herd::raw(&route_card), reinterpret_cast<void**>(&original_route_card)},
        {"_ZN6strata4poly5Qwen410route_cardEiiPiPf", "grouped-moe.qwen4-route-group", herd::raw(&q4_route_card), reinterpret_cast<void**>(&original_q4_route_card)},
        {"_ZN6strata4poly8Inkling210route_cardEiiPiPf", "grouped-moe.inkling-route-group", herd::raw(&ink_route_card), reinterpret_cast<void**>(&original_ink_route_card)},
        {"_ZN6strata4poly6Engine8moe_rowsERNS0_5LayerEii", "grouped-moe.prompt", herd::raw(&moe_rows), reinterpret_cast<void**>(&original_moe_rows), Pad::compiler, true},
#if !defined(STRATA_USE_HIP)
        {"_ZN6strata7kernels17native_mmvq_slotsEiRKNS0_9MmvqSlotsEiiiPv", "grouped-moe.inkling-slots", herd::raw(&slots), reinterpret_cast<void**>(&original_slots), Pad::compiler},
#if defined(__MUSA_BUILD__)
        {"_ZN6strata7kernels16gemm_iq_i8_takesEii", "grouped-moe.musa-i8-takes", herd::raw(&musa_i8_takes), reinterpret_cast<void**>(&original_i8_takes), Pad::compiler, true},
        {"_ZN6strata4poly8gemm_f32EPvPKfS3_Pfiiii", "grouped-moe.musa-gemm-f32", herd::raw(&musa_gemm_f32_seam), reinterpret_cast<void**>(&original_gemm_f32), Pad::compiler, true},
#endif
        {"_ZN6strata7kernels18gemm_iq_i8_groupedEiPKvmiiS2_lPKiiiS4_PflPvS4_PKl", "grouped-moe.prompt-i8", herd::raw(&i8_prefill), reinterpret_cast<void**>(&original_i8_prefill), Pad::compiler, true},
        {"_ZN6strata7kernels19gemm_iq_f16_groupedEiPKvmiiS2_iPKiiiPfiPv", "grouped-moe.prompt-product", herd::raw(&f16_prefill), reinterpret_cast<void**>(&original_f16_prefill), Pad::compiler, true},
#endif
        {"_ZN6strata4poly17swiglu_clamp_rowsEPKfPfiifPvPKNS0_12ExpertScalesE", "grouped-moe.routed-swiglu", herd::raw(&swiglu_rows), reinterpret_cast<void**>(&original_swiglu_rows), Pad::clang},
#if !defined(STRATA_GPU_METAL)
        {"_ZN6strata4poly20swiglu_clamp_q8_rowsEPKfPviifS3_PKNS0_12ExpertScalesE", "grouped-moe.routed-swiglu-q8", herd::raw(&swiglu_q8_rows), reinterpret_cast<void**>(&original_swiglu_q8_rows), Pad::clang},
#endif
        {"_ZN6strata7kernels20native_quantize_q8_1EPKfPviiS3_", "grouped-moe.routed-quantize", herd::raw(&quantize), reinterpret_cast<void**>(&original_quantize), Pad::clang},
#if defined(__MUSA_BUILD__)
        {"_ZN6strata7kernels11native_mmvqEiPKvS2_PfiiiPv", "grouped-moe.musa-native-mmvq-u3", herd::raw(&musa_native_mmvq), reinterpret_cast<void**>(&original_native_mmvq), Pad::compiler},
        {"_ZN6strata4poly5Qwen412on_read_doneEli", "grouped-moe.musa-q4-on-read-done", herd::raw(&musa_q4_on_read_done), reinterpret_cast<void**>(&original_q4_on_read_done), Pad::compiler},
        {"_ZN6strata4poly5Qwen411guess_blockEi", "grouped-moe.musa-q4-guess-block", herd::raw(&musa_q4_guess_block), reinterpret_cast<void**>(&original_q4_guess_block), Pad::compiler},
        {"_ZN6strata4poly5Qwen48on_resetEv", "grouped-moe.musa-q4-on-reset", herd::raw(&musa_q4_on_reset), reinterpret_cast<void**>(&original_q4_on_reset), Pad::compiler},
        {"_ZN6strata4poly5Qwen410layer_tailERNS0_5LayerEii", "grouped-moe.musa-q4-layer-tail", herd::raw(&musa_q4_layer_tail), reinterpret_cast<void**>(&original_q4_layer_tail), Pad::compiler},
#endif
    };
    // Qualify the CUDA prompt products without changing resident decode math.
    int registered = 0;
    for (const auto& seam : seams) {
        if (prompt_only && !seam.grouped_prompt) continue;
        void* target = herd::resolve(seam.symbol);
        if (!target) {
            std::fprintf(stderr, "[herd] grouped-moe: required symbol %s not found\n", seam.symbol);
            std::abort();
        }
        if (seam.pad != Pad::none)
            gm::prepare_hook_pad(target, seam.symbol,
#if defined(STRATA_USE_HIP)
                                 seam.pad == Pad::compiler
#else
                                 true
#endif
            );
        (void)herd::add_for(module, seam.name, target, seam.replacement, seam.original, nullptr);
        ++registered;
    }
#if defined(__MUSA_BUILD__)
    // Wave L5: Optional single-stream Session::generate hooks (serve & once) for MTP fast_picks.
    // Resolved optionally so engine-only test binaries without main.cpp never abort.
    const struct {
        const char* symbol;
        const char* name;
        void* replacement;
        void** original;
    } opt_seams[] = {
        {kSymGenerateServeSymbol, "grouped-moe.musa-generate-serve", herd::raw(&musa_generate_serve),
         reinterpret_cast<void**>(&original_generate_serve)},
        {kSymGenerateOnceSymbol, "grouped-moe.musa-generate-once", herd::raw(&musa_generate_once),
         reinterpret_cast<void**>(&original_generate_once)},
    };
    for (const auto& opt : opt_seams) {
        if (void* target = herd::resolve(opt.symbol)) {
            gm::prepare_hook_pad(target, opt.symbol, true);
            (void)herd::add_for(module, opt.name, target, opt.replacement, opt.original, nullptr);
            ++registered;
        }
    }
#endif
    return registered;
}
} // namespace

#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {
namespace {
// Audited main.cpp Slot layout (identical static_assert to batch-copy-draft/src/seams.cpp).
struct SymSamplingLayout {
    float temperature, top_p, min_p;
    int top_k, penalty_last_n;
    float penalty_repeat, penalty_freq, penalty_present;
    unsigned long long seed;
};
struct SymSlotLayout {
    bool active, stop;
    int32_t next;
    long long produced, max_new;
    SymSamplingLayout sampling;
    std::mt19937_64 rng;
    std::vector<int32_t> held;
    std::vector<float> first;
    std::chrono::steady_clock::time_point t0;
};
static_assert(sizeof(SymSlotLayout) == 0xa40 && offsetof(SymSlotLayout, sampling) == 0x18);

bool sym_slot_greedy(const SymSlotLayout& sl) noexcept {
    const auto& s = sl.sampling;
    return s.temperature <= 0.f &&
           (s.penalty_last_n == 0 ||
            (s.penalty_repeat == 1.f && s.penalty_freq == 0.f && s.penalty_present == 0.f));
}

// Wave L3B + Wave M1B (O-13): N-Slot Ring Cross-Step Continuous Tik-Tok + MTP Pipeline for BGEN --batch-mtp (N >= 2)!
//   - N == 2: overlaps GPU1 [stage1(cur) -> keep1(cur) + draft(cur)] with GPU0 [stage0(other) -> keep0(cur) + stage0(cur)],
//     waiting only on lightweight ev_dr (~0.8 ms) -> ~95% dual-S80 utilization.
//   - N >= 3 (e.g. B=4/8): ZERO ev_dr wait bubble! Because draft(prev) was queued onto st1 BEFORE stage1(cur),
//     syncing st1 at the start of beat b guarantees h_picks_[2] already holds draft(prev) ready for nxt2=(b+2)%N,
//     so GPU0 launches stage0(nxt2) immediately behind keep0(cur) -> ~99% dual-S80 utilization!
// Wave M3 (O-13b): 2-Group Packed Batch-MTP Tik-Tok stages (GPU0 & GPU1).
// Packs m <= 4 slots (each wlen_i in {1, 2}, tot_rows <= 8) into a single rows_of_ Whole-Pass Graph,
// amortizing weights + 199 MiB lm_head across the group while keeping GPU0/GPU1 2-Group pipelined!
// Wave M10-U1-b: Pure-CPU preloaded scaled row-0 embeddings for Packed B=4/8 Tik-Tok.
// Immune to variable wlen_k in {1, 2}: stores one e_row embedding per slot k in [0..m-1],
// verified by exact (tok, pos) match inside sym_pp_packed_mtp_stage0 before memcpy.
// Wave X18-B: A group has at most eight sequences (16 rows at B=16 true-R16), each with a 1- or 2-row window.
// Host row descriptors and token IDs must never outlive their staging storage.
struct PackedStageRows {
    static constexpr int max_slots = 8;
    static constexpr int max_rows = 2 * max_slots;
    Engine& engine;
    int home;
    std::array<Engine::Row, max_rows> rows;
    std::array<int32_t, max_rows> tokens;

    explicit PackedStageRows(Engine& e) : engine(e), home(e.bound_) {}
    ~PackedStageRows() {
        engine.tok_ = nullptr;
        engine.rows_of_ = nullptr;
        engine.n_rows_of_ = 0;
        if (engine.bound_ != home) engine.hold(home);
    }
};

void packed_graph_key(std::vector<int>& wkey, int tag, Engine& e, const Engine::Row* rows,
                      int tot_rows, const int* wlens, int m) {
    // Each two-row window adds one more room. Only its first row can have a snapshot.
    wkey.reserve(size_t(3 + m * (3 + e.hi_ - e.lo_) + (tot_rows - m)));
    wkey.push_back(tag);
    wkey.push_back(tot_rows);
    wkey.push_back(m);
    struct RestorePosition {
        Engine& engine;
        int64_t pos;
        ~RestorePosition() { engine.pos_ = pos; }
    } restore{e, e.pos_};
    for (int k = 0; k < m; ++k) {
        const int wl = wlens[k];
        e.pos_ = rows->pos;
        wkey.push_back(rows->seq);
        wkey.push_back(wl);
        wkey.push_back(rows->snap ? 1 : 0);
        // SAW4 captures both rooms. At positions 1023 and 1024 the final room
        // is 2048 in both cases, but replaying the first cap would drop key 1024.
        if (wl == 2) wkey.push_back(e.room(1));
        for (int il = e.lo_; il < e.hi_; ++il) wkey.push_back(e.head_key(il, wl));
        rows += wl;
    }
}

struct PackedRow0Preload {
    int m = 0;
    int32_t toks[8]{};
    long long pos[8]{};
    float* buf = nullptr;
    size_t e_row = 0;
    bool valid = false;
};

bool sym_pp_packed_mtp_stage0(Engine* e0, const int* seqs, const int32_t* const* slot_toks,
                              const int* wlens, float* const* snaps0, int m,
                              int mb_slot, int prev_mb_slot,
                              const PackedRow0Preload* preload = nullptr,
                              const uint8_t* slot_parity = nullptr) {
    cudaSetDevice(0);
    e0->end_read();
    int tot_rows = 0;
    for (int k = 0; k < m; ++k) {
        if (seqs[k] < 0 || seqs[k] >= e0->sequences() || wlens[k] < 1 || wlens[k] > 2) return false;
        const int64_t sp = (seqs[k] == e0->bound_) ? e0->pos_ : e0->seqs_[size_t(seqs[k])].pos;
        if (sp + wlens[k] > e0->opt_.max_context) return false;
        tot_rows += wlens[k];
    }
    if (tot_rows < 1 || tot_rows > PackedStageRows::max_rows || tot_rows > e0->rows_) return false;

    static const bool prof_st0_host = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_PACKED_HOST_PROF");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    using St0Clock = std::chrono::steady_clock;
    St0Clock::time_point st0_t0{}, st0_t1{}, st0_t2{}, st0_t3{}, st0_t4{}, st0_t5{}, st0_t6{}, st0_t7{};
    if (prof_st0_host) st0_t0 = St0Clock::now();

    PackedStageRows stage(*e0);
    auto& rows = stage.rows;
    auto& flat_toks = stage.tokens;
    std::array<int, PackedStageRows::max_rows> row_slot_k, row_slot_j;
    int index = 0;
    for (int k = 0; k < m; ++k) {
        e0->hold(seqs[k]);
        e0->cover(e0->pos_ + wlens[k]);
        const int64_t p = e0->pos_;
        for (int j = 0; j < wlens[k]; ++j) {
            rows[index] = {seqs[k], p + j, ((slot_parity != nullptr || wlens[k] == 2) && j == 0) ? snaps0[k] : nullptr};
            flat_toks[index] = slot_toks[k][j];
            row_slot_k[index] = k;
            row_slot_j[index] = j;
            ++index;
        }
    }

    if (prof_st0_host) st0_t1 = St0Clock::now();
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    const bool use_gpu_bcast = (e0->streams() > 1 && e0->cur_ != nullptr &&
                                (e_row & 3u) == 0u && tot_rows <= e0->buf_rows_);
    const size_t h_stride = use_gpu_bcast ? e_row : r_row;
    float* h_r = gm::sym_pp_host_r(mb_slot, size_t(tot_rows) * h_stride);
    long long* h_at = gm::sym_pp_host_at(0, mb_slot, size_t(tot_rows) * 2u);
    if (!h_r || !h_at) return false;

    gm::sym_pp_wait_h2d_done(0, mb_slot);
    const float scale = e0->embed_scale();
    for (int r = 0; r < tot_rows; ++r) {
        float* dst = h_r + size_t(r) * h_stride;
        const int rk = row_slot_k[size_t(r)];
        const int rj = row_slot_j[size_t(r)];
        const bool preload_hit =
            preload && preload->valid && rj == 0 && rk < preload->m &&
            preload->buf && preload->e_row == e_row &&
            flat_toks[size_t(r)] == preload->toks[rk] &&
            rows[size_t(r)].pos == preload->pos[rk];
        if (preload_hit) {
            std::memcpy(dst, preload->buf + size_t(rk) * e_row, e_row * sizeof(float));
        } else {
            if (!e0->input(flat_toks[size_t(r)], rows[size_t(r)].pos, dst) && scale != 1.f) {
                for (size_t c = 0; c < e_row; ++c) dst[c] *= scale;
            }
        }
        if (!use_gpu_bcast) {
            for (int h = 1; h < e0->streams(); ++h) {
                std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));
            }
        }
        h_at[2 * r] = rows[size_t(r)].pos;
        h_at[2 * r + 1] = e0->turn(rows[size_t(r)].pos);
    }

    if (prof_st0_host) st0_t2 = St0Clock::now();
    if (prev_mb_slot >= 0) {
        if (!gm::sym_pp_protect_r0(prev_mb_slot, e0->st_))
            throw std::runtime_error("packed GPU0 cannot fence previous transfer");
    }

    e0->picks_ = false;
    e0->step_picks_ = false;
    e0->moe_left_ = false;
    e0->moe_left_scale_ = nullptr;
    e0->bell_ = false;
    e0->bell_defer_ = false;
    e0->windowed_ = false;
    e0->snap_bits_ = 0;
    e0->tok_ = flat_toks.data();
    e0->reset_call();

    cudaStream_t st0 = static_cast<cudaStream_t>(e0->st_);
    const size_t r_bytes = size_t(tot_rows) * r_row * sizeof(float);
    if (use_gpu_bcast) {
        const size_t cur_bytes = size_t(tot_rows) * e_row * sizeof(float);
        if (cudaMemcpyAsync(e0->cur_, h_r, cur_bytes, cudaMemcpyHostToDevice, st0) != cudaSuccess ||
            cudaMemcpyAsync(e0->at_, h_at, size_t(tot_rows) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st0) != cudaSuccess ||
            !gm::sym_pp_broadcast_hc_rows(e0->cur_, e0->r_, tot_rows, e0->streams(), int(e_row), e0->st_)) {
            throw std::runtime_error("packed GPU0 failed to stage inputs");
        }
    } else if (cudaMemcpyAsync(e0->r_, h_r, r_bytes, cudaMemcpyHostToDevice, st0) != cudaSuccess ||
               cudaMemcpyAsync(e0->at_, h_at, size_t(tot_rows) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st0) != cudaSuccess) {
        throw std::runtime_error("packed GPU0 failed to stage inputs");
    }

    const uint8_t* d_parity = nullptr;
    if (slot_parity != nullptr &&
        !gm::sym_pp_stage_gdn_parity(0, mb_slot, slot_parity, m, e0->st_, &d_parity)) {
        throw std::runtime_error("packed GPU0 failed to stage GDN parity");
    }

    if (prof_st0_host) st0_t3 = St0Clock::now();
    e0->rows_of_ = rows.data();
    e0->n_rows_of_ = tot_rows;
    e0->begin_step(flat_toks.data(), tot_rows);
    e0->rows_of_ = nullptr;
    e0->n_rows_of_ = 0;
    gm::sym_pp_mark_h2d_done(0, mb_slot, e0->st_);
    if (prof_st0_host) st0_t4 = St0Clock::now();

    bool whole_ok = e0->opt_.graphs && !e0->prompt_scratch_;
    for (int il = e0->lo_; il < e0->hi_ && whole_ok; ++il) {
        const Layer& L = e0->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e0->batched(L, tot_rows)));
    }
    thread_local std::vector<int> wkey;
    wkey.clear();
    if (whole_ok) packed_graph_key(wkey, 0x53594D60, *e0, rows.data(), tot_rows, wlens, m);
    if (prof_st0_host) st0_t5 = St0Clock::now();

    auto* q4_0 = dynamic_cast<Qwen4*>(e0);
    static const bool prof_packed0 = [] {
        const char* v = std::getenv("HERD_MUSA_PROFILE_STAGE");
        return v && v[0] == '3';
    }();
    static std::atomic<int> prof_p0_cnt[17]{};
    const bool do_prof_p0 = prof_packed0 && (tot_rows == 4 || tot_rows == 8 || tot_rows == 16) &&
                            prof_p0_cnt[tot_rows].fetch_add(1, std::memory_order_relaxed) == 4;
    if (do_prof_p0) {
        cudaEvent_t ev[8];
        for (int k = 0; k < 8; ++k) cudaEventCreate(&ev[k]);
        double t_gdn = 0, t_qsa = 0, t_sh = 0, t_moe = 0, t_tail = 0;
        int n_gdn = 0, n_qsa = 0, n_moe = 0;
        struct WholeRecGuard { bool& on; bool prev; ~WholeRecGuard() { on = prev; } } wrg{e0->whole_rec_, e0->whole_rec_};
        struct RowsOfResetGuard { Engine* ep; ~RowsOfResetGuard() { ep->rows_of_ = nullptr; ep->n_rows_of_ = 0; } } rorg{e0};
        DeferMoeCombineGuard dmcg{};
        PackedDParityGuard dpg{e0, d_parity};
        e0->whole_rec_ = true;
        e0->moe_left_ = false;
        e0->moe_left_scale_ = nullptr;
        const bool defer_ok = (!q4_0 || (!q4_0->df2_ && !e0->opt_.dump));
        cudaEventRecord(ev[6], st0);
        for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
            Layer& L = e0->layers_[size_t(il)];
            e0->rows_of_ = rows.data();
            e0->n_rows_of_ = tot_rows;
            cudaEventRecord(ev[0], st0);
            e0->layer_head(L, il, tot_rows);
            if (!q4_0 || !q4_0->df2_) { e0->rows_of_ = nullptr; e0->n_rows_of_ = 0; }
            cudaEventRecord(ev[1], st0);
            if (!L.moe) {
                cudaEventSynchronize(ev[1]);
                float dt = 0; cudaEventElapsedTime(&dt, ev[0], ev[1]);
                if ((il & 3) == 3) { t_qsa += dt; ++n_qsa; } else { t_gdn += dt; ++n_gdn; }
                e0->rows_of_ = nullptr; e0->n_rows_of_ = 0;
                continue;
            }
            const int nxt = e0->next_layer(il);
            g_allow_defer_moe_combine = defer_ok && (nxt < e0->hi_) && (!q4_0 || !q4_0->blocks_[size_t(nxt)].has_ple);
            e0->moe_shared(L, il, tot_rows);
            cudaEventRecord(ev[2], st0);
            e0->moe_card(L, il, tot_rows, false, -1, 0, false);
            cudaEventRecord(ev[3], st0);
            e0->layer_tail(L, il, tot_rows);
            cudaEventRecord(ev[4], st0);
            g_allow_defer_moe_combine = false;
            e0->rows_of_ = nullptr; e0->n_rows_of_ = 0;
            cudaEventSynchronize(ev[4]);
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            cudaEventElapsedTime(&d0, ev[0], ev[1]);
            cudaEventElapsedTime(&d1, ev[1], ev[2]);
            cudaEventElapsedTime(&d2, ev[2], ev[3]);
            cudaEventElapsedTime(&d3, ev[3], ev[4]);
            if ((il & 3) == 3) { t_qsa += d0; ++n_qsa; } else { t_gdn += d0; ++n_gdn; }
            t_sh += d1; t_moe += d2; t_tail += d3; ++n_moe;
        }
        flush_pending_moe_combine();
        cudaEventRecord(ev[7], st0);
        cudaEventSynchronize(ev[7]);
        float t_all = 0; cudaEventElapsedTime(&t_all, ev[6], ev[7]);
        std::fprintf(stderr,
                     "[herd-prof-packed] GPU0 (L%d..%d, n=%d): total=%.2f ms | %dxGDN=%.2f (%.2f/L) | %dxQSA=%.2f (%.2f/L) | "
                     "%dxShared=%.2f (%.2f/L) | %dxRouted=%.2f (%.2f/L) | %dxTail=%.2f (%.2f/L)\n",
                     e0->lo_, e0->hi_ - 1, tot_rows, t_all,
                     n_gdn, t_gdn, n_gdn ? t_gdn / n_gdn : 0.0,
                     n_qsa, t_qsa, n_qsa ? t_qsa / n_qsa : 0.0,
                     n_moe, t_sh, n_moe ? t_sh / n_moe : 0.0,
                     n_moe, t_moe, n_moe ? t_moe / n_moe : 0.0,
                     n_moe, t_tail, n_moe ? t_tail / n_moe : 0.0);
        for (int k = 0; k < 8; ++k) cudaEventDestroy(ev[k]);
    } else
    sym_pp_exec_graph(e0, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e0->whole_rec_, e0->whole_rec_};
        struct RowsOfResetGuard {
            Engine* ep;
            ~RowsOfResetGuard() {
                ep->rows_of_ = nullptr;
                ep->n_rows_of_ = 0;
            }
        } rorg{e0};
        DeferMoeCombineGuard dmcg{};
        PackedDParityGuard dpg{e0, d_parity};
        e0->whole_rec_ = true;
        e0->moe_left_ = false;
        e0->moe_left_scale_ = nullptr;
        const bool defer_ok = (!q4_0 || (!q4_0->df2_ && !e0->opt_.dump));
        for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
            Layer& L = e0->layers_[size_t(il)];
            e0->rows_of_ = rows.data();
            e0->n_rows_of_ = tot_rows;
            e0->layer_head(L, il, tot_rows);
            if (!q4_0 || !q4_0->df2_) {
                e0->rows_of_ = nullptr;
                e0->n_rows_of_ = 0;
            }
            if (!L.moe) {
                e0->rows_of_ = nullptr;
                e0->n_rows_of_ = 0;
                continue;
            }
            const int nxt = e0->next_layer(il);
            g_allow_defer_moe_combine =
                defer_ok && (nxt < e0->hi_) &&
                (!q4_0 || !q4_0->blocks_[size_t(nxt)].has_ple);
            e0->moe_shared(L, il, tot_rows);
            e0->moe_card(L, il, tot_rows, false, -1, 0, false);
            e0->layer_tail(L, il, tot_rows);
            g_allow_defer_moe_combine = false;
            e0->rows_of_ = nullptr;
            e0->n_rows_of_ = 0;
        }
        flush_pending_moe_combine();
    });

    if (prof_st0_host) st0_t6 = St0Clock::now();
    if (!gm::sym_pp_send_r_async(mb_slot, e0->r_, r_bytes, e0->st_, nullptr))
        throw std::runtime_error("packed GPU0 failed to send hidden rows");
    if (prof_st0_host) {
        st0_t7 = St0Clock::now();
        auto us = [](St0Clock::time_point a, St0Clock::time_point b) -> double {
            return std::chrono::duration<double, std::micro>(b - a).count();
        };
        static int st0_prof_n = 0;
        static double st0_acc[8]{};
        if (tot_rows == 16 && st0_prof_n < 64) {
            st0_acc[0] += us(st0_t0, st0_t1);
            st0_acc[1] += us(st0_t1, st0_t2);
            st0_acc[2] += us(st0_t2, st0_t3);
            st0_acc[3] += us(st0_t3, st0_t4);
            st0_acc[4] += us(st0_t4, st0_t5);
            st0_acc[5] += us(st0_t5, st0_t6);
            st0_acc[6] += us(st0_t6, st0_t7);
            st0_acc[7] += us(st0_t0, st0_t7);
            ++st0_prof_n;
            if ((st0_prof_n & 15) == 0) {
                std::fprintf(stderr,
                             "[herd-prof-st0-host] n=%d (avg16 us): holds=%.1f emb=%.1f stage=%.1f "
                             "ple=%.1f key=%.1f graph=%.1f send=%.1f tot=%.1f\n",
                             st0_prof_n, st0_acc[0] / 16.0, st0_acc[1] / 16.0, st0_acc[2] / 16.0,
                             st0_acc[3] / 16.0, st0_acc[4] / 16.0, st0_acc[5] / 16.0,
                             st0_acc[6] / 16.0, st0_acc[7] / 16.0);
                for (double& x : st0_acc) x = 0.0;
            }
        }
    }

    for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
        if (e0->layers_[size_t(il)].moe) e0->stats_.gpu_experts += int64_t(tot_rows) * int64_t(e0->n_used_);
    }
    return true;
}

bool sym_pp_packed_mtp_stage1(Engine* e1, const int* seqs, const int32_t* const* slot_toks,
                              const int* wlens, float* const* snaps1, int m, int mb_slot,
                              const uint8_t* slot_parity = nullptr) {
    cudaSetDevice(1);
    e1->end_read();
    int tot_rows = 0;
    for (int k = 0; k < m; ++k) {
        if (seqs[k] < 0 || seqs[k] >= e1->sequences() || wlens[k] < 1 || wlens[k] > 2) return false;
        const int64_t sp = (seqs[k] == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(seqs[k])].pos;
        if (sp + wlens[k] > e1->opt_.max_context) return false;
        tot_rows += wlens[k];
    }
    if (tot_rows < 1 || tot_rows > PackedStageRows::max_rows || tot_rows > e1->rows_ || tot_rows > e1->wlogits_rows_) return false;

    PackedStageRows stage(*e1);
    auto& rows = stage.rows;
    auto& flat_toks = stage.tokens;
    int index = 0;
    for (int k = 0; k < m; ++k) {
        e1->hold(seqs[k]);
        e1->cover(e1->pos_ + wlens[k]);
        const int64_t p = e1->pos_;
        for (int j = 0; j < wlens[k]; ++j) {
            rows[index] = {seqs[k], p + j, ((slot_parity != nullptr || wlens[k] == 2) && j == 0) ? snaps1[k] : nullptr};
            flat_toks[index++] = slot_toks[k][j];
        }
    }

    const size_t e_row = size_t(e1->n_embd_);
    const size_t r_row = size_t(e1->streams()) * e_row;
    const size_t r_bytes = size_t(tot_rows) * r_row * sizeof(float);
    long long* h_at = gm::sym_pp_host_at(1, mb_slot, size_t(tot_rows) * 2u);
    if (!h_at) return false;

    gm::sym_pp_wait_h2d_done(1, mb_slot);
    for (int r = 0; r < tot_rows; ++r) {
        h_at[2 * r] = rows[size_t(r)].pos;
        h_at[2 * r + 1] = e1->turn(rows[size_t(r)].pos);
    }

    e1->picks_ = true;
    e1->step_picks_ = false;
    e1->moe_left_ = false;
    e1->moe_left_scale_ = nullptr;
    e1->bell_ = false;
    e1->bell_defer_ = false;
    e1->windowed_ = false;
    e1->snap_bits_ = 0;
    e1->tok_ = flat_toks.data();
    e1->reset_call();

    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    if (cudaMemcpyAsync(e1->at_, h_at, size_t(tot_rows) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const uint8_t* d_parity = nullptr;
    if (slot_parity != nullptr &&
        !gm::sym_pp_stage_gdn_parity(1, mb_slot, slot_parity, m, e1->st_, &d_parity)) {
        return false;
    }
    gm::sym_pp_mark_h2d_done(1, mb_slot, e1->st_);

    if (!gm::sym_pp_recv_r_async(mb_slot, e1->r_, r_bytes, e1->st_)) return false;

    e1->rows_of_ = rows.data();
    e1->n_rows_of_ = tot_rows;
    e1->begin_step(flat_toks.data(), tot_rows);
    e1->rows_of_ = nullptr;
    e1->n_rows_of_ = 0;

    bool whole_ok = e1->opt_.graphs && !e1->prompt_scratch_;
    for (int il = e1->lo_; il < e1->hi_ && whole_ok; ++il) {
        const Layer& L = e1->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e1->batched(L, tot_rows)));
    }
    thread_local std::vector<int> wkey;
    wkey.clear();
    if (whole_ok) packed_graph_key(wkey, 0x53594D70, *e1, rows.data(), tot_rows, wlens, m);

    auto* q4_1 = dynamic_cast<Qwen4*>(e1);
    const size_t dh = q4_1 ? size_t(q4_1->hc_dim_) : size_t(e1->n_embd_);

    sym_pp_exec_graph(e1, wkey, whole_ok, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e1->whole_rec_, e1->whole_rec_};
        struct RowsOfResetGuard {
            Engine* ep;
            ~RowsOfResetGuard() {
                ep->rows_of_ = nullptr;
                ep->n_rows_of_ = 0;
            }
        } rorg{e1};
        DeferMoeCombineGuard dmcg{};
        PackedDParityGuard dpg{e1, d_parity};
        e1->whole_rec_ = true;
        e1->moe_left_ = false;
        e1->moe_left_scale_ = nullptr;
        const bool defer_ok = (!q4_1 || (!q4_1->df2_ && !e1->opt_.dump));
        for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
            Layer& L = e1->layers_[size_t(il)];
            e1->rows_of_ = rows.data();
            e1->n_rows_of_ = tot_rows;
            e1->layer_head(L, il, tot_rows);
            if (!q4_1 || !q4_1->df2_) {
                e1->rows_of_ = nullptr;
                e1->n_rows_of_ = 0;
            }
            if (!L.moe) {
                e1->rows_of_ = nullptr;
                e1->n_rows_of_ = 0;
                continue;
            }
            const int nxt = e1->next_layer(il);
            g_allow_defer_moe_combine =
                defer_ok && (nxt >= e1->hi_ || !q4_1 || !q4_1->blocks_[size_t(nxt)].has_ple);
            e1->moe_shared(L, il, tot_rows);
            e1->moe_card(L, il, tot_rows, false, -1, 0, false);
            e1->layer_tail(L, il, tot_rows);
            g_allow_defer_moe_combine = false;
            e1->rows_of_ = nullptr;
            e1->n_rows_of_ = 0;
        }
        e1->output_rows(0, tot_rows, e1->xn_);
        flush_pending_moe_combine();
        // Copy each slot's wlen_k hidden-state rows into its sequence-local hn_ + dh (Qwen4 raw_h = r_ [hc_dim_])
        // so subsequent draft_rows(toks, first, kept) is 100% bit-identical to single-slot window_stage1!
        if (e1->draft_ && e1->hn_) {
            int row_off = 0;
            for (int k = 0; k < m; ++k) {
                const int wlen = wlens[k];
                const float* src = q4_1 ? e1->r_ : e1->xn_;
                if (cudaMemcpyAsync(e1->seq_state(seqs[k], e1->hn_) + dh,
                                    src + size_t(row_off) * dh, size_t(wlen) * dh * sizeof(float),
                                    cudaMemcpyDeviceToDevice, st1) != cudaSuccess)
                    throw std::runtime_error("packed GPU1 failed to save hidden rows");
                row_off += wlen;
            }
        }
        sym_pp_gpu1_tail_logits(e1, tot_rows, /*picks=*/true, /*eval_logits_dst=*/false, st1, 0, false);
    });

    for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
        if (e1->layers_[size_t(il)].moe) e1->stats_.gpu_experts += int64_t(tot_rows) * int64_t(e1->n_used_);
    }
    return true;
}

// Wave X18-B: Fail-closed toggle for true 16-row (2 groups x 8 slots) packed Tik-Tok at N=9..16.
// unset/""/"1" -> true, "0" -> false, any other value aborts (refuse to guess).
inline bool musa_b16_true_r16_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_B16_TRUE_R16");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-sym-pp] invalid HERD_MUSA_B16_TRUE_R16='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

bool musa_sym_pp_bgen_mtp_packed_tiktok(strata::poly::Engine& e0, void* session,
                                        SymSlotLayout* slots, const std::vector<int>& active_b,
                                        bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    static const bool packed_on = [] {
        const char* v = std::getenv("HERD_MUSA_BGEN_MTP_PACKED");
        return !(v && v[0] == '0');
    }();
    const int N = int(active_b.size());
    const int burst = sym_tiktok_burst();
    const bool true_r16 = (N > 8) && musa_b16_true_r16_enabled();
    const int n_groups = (N <= 8 || true_r16) ? 2 : ((N + 3) / 4); // N=4..8 -> 2, N=9..16 true_r16 -> 2 (<=8 slots/16 rows), else 3..4 (<=4 slots/8 rows)
    const int max_g = (N + n_groups - 1) / n_groups;
    const int max_g_cap = true_r16 ? 8 : 4;
    const int max_rows = 2 * max_g;
    if (!packed_on || !musa_batch_mtp_enabled() || N < 4 || N > 16 || n_groups < 2 || n_groups > 4 ||
        sym_ep2_is_ready() || burst <= 0 || !sym_pp_can_take_pair(&e0, max_rows)) {
        return false;
    }
    strata::poly::Engine* e1 = e0.next_.get();
    if (max_g > max_g_cap || !e1 || e0.draft_ || !e1->draft_ || !e1->hn_ || !e1->d_picks_ || !e1->h_picks_ ||
        !e0.batch_heads() || !e1->batch_heads() || !e0.rows_snaps() || !e1->rows_snaps() ||
        e0.opt_.window < 2 || e1->opt_.window < 2 ||
        e0.rows_ < max_rows || e1->rows_ < max_rows ||
        e0.buf_rows_ < max_rows || e1->buf_rows_ < max_rows ||
        e1->wlogits_rows_ < max_rows ||
        e0.card_rows() < max_rows * std::max(1, e0.n_used_) ||
        e1->card_rows() < max_rows * std::max(1, e1->n_used_)) {
        return false;
    }
    if ((e0.rec_n_ > 0 && !e0.step_snap_) || (e1->rec_n_ > 0 && !e1->step_snap_)) return false;
    auto* q4_1 = dynamic_cast<strata::poly::Qwen4*>(e1);
    if (!q4_1) return false;
    const auto* q4_0 = dynamic_cast<const strata::poly::Qwen4*>(&e0);
    const bool fast_keep0 = (q4_0 != nullptr) && !q4_0->basinkv_on() && !q4_0->df2_;
    const bool fast_keep1 = !q4_1->basinkv_on() && !q4_1->df2_;
    // Wave X20-A/B: GDN seqs8_dparity + conv_seqs8_dparity + PLE seqs8_dparity extend 2-bank d_parity
    // up to 8 sequences per group (true 16-row B=16), eliminating ~440 MiB/beat snap writes + D2D restores.
    const bool use_dparity_pp =
        (max_g <= 8) && musa_gdn_dparity_pp_enabled() && e0.rec_n_ > 0 && e1->rec_n_ > 0 &&
        q4_0 != nullptr && q4_1 != nullptr && fast_keep0 && fast_keep1 &&
        musa_leapquant_dparity_ready();
    {
        std::lock_guard<std::mutex> lk(sym_batch_mtp_mu());
        if (sym_batch_mtp_map().count(&e0) != 0) return false;
    }

    struct PackedSlot {
        int b = 0;
        int seq = 0;
        int32_t toks[2] = {0, 0};
        int wlen = 1;
        int hn_off = 0; // Wave N4-A: 0=hn_[0], 1=hn_[dh] (miss deferred), 2=hn_[2*dh] (DRWB deferred)
        uint8_t parity0 = 0; // Wave X11-A: GPU0 GDN/PLE 2-bank parity (0=state_, 1=snap0)
        uint8_t parity1 = 0; // Wave X11-A: GPU1 GDN 2-bank parity (0=state_, 1=snap1)
        float* snap0 = nullptr;
        float* snap1 = nullptr;
    };
    auto seq_has_image = [&](int s, int64_t row) noexcept -> bool {
        if (s == e0.bound_) return e0.image_at(row) != nullptr;
        for (const auto& im : e0.seqs_[size_t(s)].images) {
            if (row >= im.at && row < im.at + im.n) return true;
        }
        return false;
    };

    std::vector<PackedSlot> S(static_cast<size_t>(N));
    std::vector<int> all_seqs(static_cast<size_t>(N));
    for (int idx = 0; idx < N; ++idx) {
        const int b = active_b[size_t(idx)];
        const int s = b + 1;
        if (s < 0 || s >= e0.sequences() || s >= e1->sequences()) return false;
        const int64_t p0 = (s == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(s)].pos;
        const int64_t p1 = (s == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(s)].pos;
        if (p0 != p1 || p0 + 2 > e0.opt_.max_context || p1 + 2 > e1->opt_.max_context ||
            seq_has_image(s, p0) || seq_has_image(s, p0 + 1)) {
            return false;
        }
        S[size_t(idx)].b = b;
        S[size_t(idx)].seq = s;
        S[size_t(idx)].snap0 = (e0.rec_n_ > 0) ? (e0.step_snap_ + size_t(s) * size_t(e0.rec_n_)) : nullptr;
        S[size_t(idx)].snap1 = (e1->rec_n_ > 0) ? (e1->step_snap_ + size_t(s) * size_t(e1->rec_n_)) : nullptr;
        all_seqs[size_t(idx)] = s;
    }

    auto packed_check_cuda = [](cudaError_t rc, const char* op) noexcept {
        if (rc == cudaSuccess) return;
        // Both cards may already have changed state. Do not retry with the non-packed path.
        std::fprintf(stderr, "[herd-sym-pp] packed BGEN cannot continue (%s): %s (rc=%d)\n",
                     op, cudaGetErrorString(rc), int(rc));
        std::abort();
    };

    // SAW4 hot_tail coherence: Packed Tik-Tok uses q4rows across BOTH GPUs -> flush HOT_AHEAD -> COLD_AHEAD!
    // The root hook walks the complete PP chain.
    if (herd_q4_hot_tail_prepare_batch) herd_q4_hot_tail_prepare_batch(&e0, all_seqs.data(), N);

    std::vector<int> grp[4];
    {
        const int base_sz = N / n_groups;
        const int rem_sz = N % n_groups;
        int off = 0;
        for (int g = 0; g < n_groups; ++g) {
            const int sz = base_sz + (g < rem_sz ? 1 : 0);
            for (int k = 0; k < sz; ++k) grp[g].push_back(off++);
        }
    }

    const bool prev_rec0 = std::exchange(e0.recorded_, false);
    const bool prev_rec1 = std::exchange(e1->recorded_, false);
    const int home0 = e0.bound_;
    const int home1 = e1->bound_;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaStream_t st0 = static_cast<cudaStream_t>(e0.st_);
    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    static const bool packed_copy_overlap_on = [] {
        const char* v = std::getenv("HERD_MUSA_CDM_PACKED_COPY_OVERLAP");
        return v && v[0] == '1';
    }();
    cudaEvent_t ev_dr = nullptr;
    cudaStream_t st1_copy = nullptr;
    cudaEvent_t ev_pre_copy1 = nullptr;
    cudaEvent_t ev_post_copy1 = nullptr;
    cudaSetDevice(1);
    if (cudaEventCreateWithFlags(&ev_dr, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        e0.recorded_ = e0.recorded_ || prev_rec0;
        e1->recorded_ = e1->recorded_ || prev_rec1;
        cudaSetDevice(prev_dev);
        return false;
    }
    if (packed_copy_overlap_on) {
        if (cudaStreamCreateWithFlags(&st1_copy, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_pre_copy1, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_post_copy1, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            if (ev_post_copy1) (void)cudaEventDestroy(ev_post_copy1);
            if (ev_pre_copy1) (void)cudaEventDestroy(ev_pre_copy1);
            if (st1_copy) (void)cudaStreamDestroy(st1_copy);
            st1_copy = nullptr; ev_pre_copy1 = nullptr; ev_post_copy1 = nullptr;
        }
    }

    struct PackedCleanupGuard {
        strata::poly::Engine* e0p;
        strata::poly::Engine* e1p;
        int h0, h1, pdev;
        bool pr0, pr1;
        cudaEvent_t ev;
        cudaStream_t st1c;
        cudaEvent_t ev_pre_c;
        cudaEvent_t ev_post_c;
        std::vector<PackedSlot>* slots_p;
        bool dparity_on;
        ~PackedCleanupGuard() {
            cudaSetDevice(1);
            if (st1c) { (void)cudaStreamSynchronize(st1c); (void)cudaStreamDestroy(st1c); }
            if (ev_post_c) (void)cudaEventDestroy(ev_post_c);
            if (ev_pre_c) (void)cudaEventDestroy(ev_pre_c);
            if (ev) (void)cudaEventDestroy(ev);
            if (dparity_on && slots_p && e1p->rec_n_ > 0) {
                cudaStream_t s1 = static_cast<cudaStream_t>(e1p->st_);
                bool copied1 = false;
                for (auto& ps : *slots_p) {
                    if (ps.parity1 != 0 && ps.snap1) {
                        (void)cudaMemcpyAsync(seq_state_ptr(e1p, ps.seq), ps.snap1,
                                              size_t(e1p->rec_n_) * sizeof(float),
                                              cudaMemcpyDeviceToDevice, s1);
                        ps.parity1 = 0;
                        copied1 = true;
                    }
                }
                if (copied1) (void)cudaStreamSynchronize(s1);
            }
            try { e1p->hold(h1); } catch (...) {}
            cudaSetDevice(0);
            if (dparity_on && slots_p && e0p->rec_n_ > 0) {
                cudaStream_t s0 = static_cast<cudaStream_t>(e0p->st_);
                bool copied0 = false;
                for (auto& ps : *slots_p) {
                    if (ps.parity0 != 0 && ps.snap0) {
                        (void)cudaMemcpyAsync(seq_state_ptr(e0p, ps.seq), ps.snap0,
                                              size_t(e0p->rec_n_) * sizeof(float),
                                              cudaMemcpyDeviceToDevice, s0);
                        ps.parity0 = 0;
                        copied0 = true;
                    }
                }
                if (copied0) (void)cudaStreamSynchronize(s0);
            }
            try { e0p->hold(h0); } catch (...) {}
            e0p->recorded_ = e0p->recorded_ || pr0;
            e1p->recorded_ = e1p->recorded_ || pr1;
            cudaSetDevice(pdev);
        }
    } cg{&e0, e1, home0, home1, prev_dev, prev_rec0, prev_rec1, ev_dr, st1_copy, ev_pre_copy1, ev_post_copy1, &S, use_dparity_pp};

    namespace bp = gm::bgen_prof;
    bp::BgenBurstProfile prof("packed", N, bp::level(), bp::trace_enabled());
    prof.init_gpu(st0, st1, 1);
    auto verify_group = [&](int group, const char* operation) {
        const auto rc = prof.host(bp::Host::wait_st1, [&] { return cudaStreamSynchronize(st1); });
        packed_check_cuda(rc, operation);
        prof.verification_complete(true, group);
    };
    auto wait_draft = [&](const char* operation) {
        const auto rc = prof.host(bp::Host::wait_dr, [&] { return cudaEventSynchronize(ev_dr); });
        packed_check_cuda(rc, operation);
    };
    auto finish_profile = [&] {
        prof.trace_event("final_drain_completed");
        prof.emit_summary();
    };

    size_t lds_b = 0;
    void* lds = imma_lookup_decode_scratch(e1, &lds_b);
    const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));
    const bool disjoint_dr_picks = (e1->wlogits_rows_ >= max_rows + 2);

    auto can_guess_next = [&](const SymSlotLayout& sl, int seq, int64_t pos) noexcept -> bool {
        return sl.active && !sl.stop &&
               (sl.produced + 1 < sl.max_new) &&
               (static_cast<long long>(sl.held.size()) + 3 <= e0.max_context()) &&
               (pos + 2 <= e0.opt_.max_context) &&
               !seq_image_at(e1, seq, pos) && !seq_image_at(e1, seq, pos + 1);
    };

    auto launch_draft_one = [&](int idx, int dst_off, int host_slot) -> bool {
        const SymSlotLayout& sl = slots[S[size_t(idx)].b];
        cudaSetDevice(1);
        const int seq = S[size_t(idx)].seq;
        e1->hold(seq);
        if (!can_guess_next(sl, seq, e1->pos_)) return false;
        e1->cover(e1->pos_ + 1);
        // Never enable split_blocks in multi-stream draft (GPU0 is busy with stage0!).
        if (!sym_pp_draft_step_fused_argmax(q4_1, sl.next, 0,
                                            e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,
                                            dst_off, host_slot, /*split_blocks=*/0,
                                            /*need_own=*/false)) {
            e1->draft_step(sl.next, 0);
            if (!(lds && likeliest_rows_musa(e1->logits_, dr, 1, e1->d_picks_ + dst_off,
                                             lds, imma_work_scratch_bytes(lds_b), e1->st_))) {
                strata::poly::likeliest(e1->logits_, dr, e1->d_picks_ + dst_off, e1->st_);
            }
            packed_check_cuda(cudaMemcpyAsync(e1->h_picks_ + dst_off, e1->d_picks_ + dst_off,
                                              sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1), "copy draft pick");
        }
        e1->ahead_pos_ = e1->pos_;
        e1->ahead_tok_ = sl.next;
        return true;
    };

    // Wave M10-C (P0 Bugfix): Take explicit prev_wlen snapshot instead of mutable S[idx].wlen!
    // Previously draft_group_and_maybe_launch_nxt overwrote S[idx].wlen for the NEXT beat BEFORE
    // keep_slot_gpu0 ran, causing missed rollbacks (2->1) or stale-snap0 corruption (1->2)!
    auto keep_slot_gpu0 = [&](int idx, int kept, int prev_wlen) {
        const auto timing = prof.time(bp::Host::emit_keep);
        const int s = S[size_t(idx)].seq;
        if (fast_keep0) {
            if (kept < prev_wlen && e0.rec_n_ > 0 && S[size_t(idx)].snap0) {
                if (use_dparity_pp) {
                    S[size_t(idx)].parity0 ^= 1;
                } else {
                    packed_check_cuda(cudaMemcpyAsync(seq_state_ptr(&e0, s), S[size_t(idx)].snap0,
                                                      size_t(e0.rec_n_) * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, st0), "restore GPU0 commit");
                }
            }
            seq_pos_ref(&e0, s) += kept;
            seq_ahead_pos_ref(&e0, s) = -1;
            e0.stats_.tokens += kept;
            e0.win_ = 0;
            return;
        }
        e0.hold(s);
        if (kept < prev_wlen) {
            if (e0.rec_n_ > 0 && S[size_t(idx)].snap0) {
                packed_check_cuda(cudaMemcpyAsync(e0.state_, S[size_t(idx)].snap0, size_t(e0.rec_n_) * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, st0), "restore GPU0 commit");
            }
            e0.on_keep_truncate(e0.pos_ + 1, kept, prev_wlen);
        }
        e0.on_keep(e0.pos_, kept);
        e0.on_after_keep(e0.pos_ + kept);
        e0.pos_ += kept;
        e0.ahead_pos_ = -1;
        e0.stats_.tokens += kept;
        e0.win_ = 0;
    };

    auto keep_slot_gpu1 = [&](int idx, int kept) {
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (kept < S[size_t(idx)].wlen) {
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                packed_check_cuda(cudaMemcpyAsync(e1->state_, S[size_t(idx)].snap1, size_t(e1->rec_n_) * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, st1), "restore GPU1 commit");
            }
            e1->on_keep_truncate(e1->pos_ + 1, kept, S[size_t(idx)].wlen);
        }
        if (e1->draft_) {
            const int first = (e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_) ? 1 : 0;
            e1->draft_rows(S[size_t(idx)].toks, first, kept);
        }
        e1->on_keep(e1->pos_, kept);
        e1->on_after_keep(e1->pos_ + kept);
        e1->pos_ += kept;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += kept;
        e1->win_ = 0;
    };

    // Wave M10-U1-a: Mirror B=2 R3a deferred GPU1 13-layer GDN state_ D2D restore for Packed B=4/8.
    // Defers miss-slot e1->state_ rollback strictly AFTER ev_dr (DRBT blk.40 never reads main GDN state_)
    // and strictly BEFORE stage1(g_nxt), eliminating ~80-250 us/beat GPU0 ev_dr stall (0-ULP, 0 race).
    struct DeferredGroupStateRestore {
        struct Entry {
            float* dst = nullptr;
            const float* src = nullptr;
            size_t bytes = 0;
        };
        Entry items[8]{};
        int n = 0;
    };

    // Wave N4-A: Restore external hn_[0] invariant whenever a deferred slot leaves DRBT or exits packed burst.
    const size_t dh_packed = size_t(e1->draft_h_floats());
    auto flush_slot_hn_off = [&](int idx) {
        if (S[size_t(idx)].hn_off == 0) return;
        cudaSetDevice(1);
        float* hn_k = e1->seq_state(S[size_t(idx)].seq, e1->hn_);
        if (hn_k && dh_packed > 0) {
            packed_check_cuda(cudaMemcpyAsync(hn_k, hn_k + size_t(S[size_t(idx)].hn_off) * dh_packed,
                                              dh_packed * sizeof(float), cudaMemcpyDeviceToDevice, st1), "commit hidden state");
        }
        S[size_t(idx)].hn_off = 0;
    };
    auto flush_all_hn_offs = [&]() {
        for (int idx = 0; idx < N; ++idx) flush_slot_hn_off(idx);
    };

    // Wave X9-B: Deferred DRWB hit descriptor for merging DRWB + DRBT into 1 DRW2B GPU1 graph!
    struct PendingDrwbMerge {
        int hit_n = 0;
        int hit_seqs[8]{};
        int32_t hit_tok1[8]{};
        int64_t hit_pos[8]{};
        int hit_k[8]{};
        bool deferred = false;
    };

    // Wave M10-N3 (DRWB) + Wave N4-A + Wave X9-B + Wave X18-B: Batch-commit k_hit >= 1 (kept==2, first==1) hit slots
    // in <=4-slot GPU1 graphs (or hand off to DRW2B when m<=4 && hit_n<=4!) and eliminate eager copy2 for miss slots.
    auto keep_group_gpu1 = [&](int g, const std::vector<int>& kept_vec,
                               DeferredGroupStateRestore* defer_st1 = nullptr,
                               bool defer_hn_copy = false,
                               PendingDrwbMerge* pending_drwb = nullptr) {
        const auto timing = prof.time(bp::Host::emit_keep);
        cudaSetDevice(1);
        const auto& idxs = grp[g];
        const int m = int(idxs.size());
        int first_arr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int hit_k[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int hit_seqs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t hit_tok1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int64_t hit_pos[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        bool batched_hit[8] = {false, false, false, false, false, false, false, false};
        int hit_n = 0;
        for (int k = 0; k < m; ++k) {
            const int idx = idxs[size_t(k)];
            const int s = S[size_t(idx)].seq;
            const int kept = kept_vec[size_t(k)];
            if (!fast_keep1) e1->hold(s);
            if (kept < S[size_t(idx)].wlen) {
                if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                    if (use_dparity_pp) {
                        S[size_t(idx)].parity1 ^= 1;
                    } else {
                        const size_t st_bytes = size_t(e1->rec_n_) * sizeof(float);
                        float* st_dst = fast_keep1 ? seq_state_ptr(e1, s) : e1->state_;
                        if (defer_st1 && defer_st1->n < 8) {
                            defer_st1->items[defer_st1->n++] = {st_dst, S[size_t(idx)].snap1, st_bytes};
                        } else {
                            packed_check_cuda(cudaMemcpyAsync(st_dst, S[size_t(idx)].snap1, st_bytes,
                                                              cudaMemcpyDeviceToDevice, st1), "commit GPU1 state");
                        }
                    }
                }
                if (!fast_keep1) e1->on_keep_truncate(e1->pos_ + 1, kept, S[size_t(idx)].wlen);
            }
            if (e1->draft_) {
                const int64_t pos_k = fast_keep1 ? seq_pos_ref(e1, s) : e1->pos_;
                const int64_t apos_k = fast_keep1 ? seq_ahead_pos_ref(e1, s) : e1->ahead_pos_;
                const int32_t atok_k = fast_keep1 ? seq_ahead_tok_ref(e1, s) : e1->ahead_tok_;
                first_arr[k] = (apos_k == pos_k && S[size_t(idx)].toks[0] == atok_k) ? 1 : 0;
                if (kept == 2 && first_arr[k] == 1 && hit_n < 8) {
                    hit_k[hit_n] = k;
                    hit_seqs[hit_n] = s;
                    hit_tok1[hit_n] = S[size_t(idx)].toks[1];
                    hit_pos[hit_n] = pos_k + 1;
                    ++hit_n;
                }
            }
        }
        const bool defer_drwb =
            pending_drwb && defer_hn_copy && musa_drw2b_enabled() &&
            herd_q4_drw2b_prep_all && herd_q4_drw2b_attend_sub &&
            hit_n >= 1 && hit_n <= 8 && m >= 2 && m <= 8 &&
            (m <= 4 ? (hit_n <= 4 && (hit_n + m <= 8)) : true);
        if (hit_n >= 1 && !defer_drwb) {
            for (int c = 0; c < hit_n; c += 4) {
                const int cn = std::min(4, hit_n - c);
                const bool drwb_ok = prof.gpu(bp::Gpu::dr, [&] {
                    return sym_pp_draft_rows_batch(q4_1, hit_seqs + c, hit_tok1 + c, cn, defer_hn_copy);
                });
                if (drwb_ok) {
                    prof.record_draft(bp::Draft::drwb);
                    for (int j = 0; j < cn; ++j) {
                        batched_hit[hit_k[c + j]] = true;
                        S[size_t(idxs[size_t(hit_k[c + j])])].hn_off = defer_hn_copy ? 2 : 0;
                    }
                }
            }
        } else if (defer_drwb) {
            pending_drwb->hit_n = hit_n;
            pending_drwb->deferred = true;
            for (int j = 0; j < hit_n; ++j) {
                pending_drwb->hit_seqs[j] = hit_seqs[j];
                pending_drwb->hit_tok1[j] = hit_tok1[j];
                pending_drwb->hit_pos[j] = hit_pos[j];
                pending_drwb->hit_k[j] = hit_k[j];
                batched_hit[hit_k[j]] = true;
                S[size_t(idxs[size_t(hit_k[j])])].hn_off = 2;
            }
        }
        for (int k = 0; k < m; ++k) {
            const int idx = idxs[size_t(k)];
            const int s = S[size_t(idx)].seq;
            const int kept = kept_vec[size_t(k)];
            const bool need_draft_rows_call = e1->draft_ && !batched_hit[k] &&
                                              !(defer_hn_copy && first_arr[k] >= kept && kept >= 1 && kept <= 2);
            if (!fast_keep1 || need_draft_rows_call) e1->hold(s);
            if (e1->draft_ && !batched_hit[k]) {
                if (defer_hn_copy && first_arr[k] >= kept && kept >= 1 && kept <= 2) {
                    // Wave N4-A: Miss slot (kept==1, first==1) skips eager copy2 entirely; DRBT reads hn_ + kept*dh!
                    S[size_t(idx)].hn_off = kept;
                } else {
                    if (first_arr[k] == 0) flush_slot_hn_off(idx);
                    e1->draft_rows(S[size_t(idx)].toks, first_arr[k], kept);
                    S[size_t(idx)].hn_off = 0;
                }
            }
            if (fast_keep1) {
                seq_pos_ref(e1, s) += kept;
                seq_ahead_pos_ref(e1, s) = -1;
            } else {
                e1->on_keep(e1->pos_, kept);
                e1->on_after_keep(e1->pos_ + kept);
                e1->pos_ += kept;
                e1->ahead_pos_ = -1;
            }
            e1->stats_.tokens += kept;
            e1->win_ = 0;
        }
    };
    (void)keep_slot_gpu1;

    // Wave M10-C (P0-2): Buffer per-group BT/BDONE lines in exact emission order so stdout
    // printf+fflush runs hidden behind GPU1 keep1+DRBT+stage1(nxt) instead of stalling GPU1!
    struct PendingGroupEmit {
        struct Entry {
            bool is_done = false;
            int b = 0;
            int32_t tok = 0;
            long long produced = 0;
            const char* fin = nullptr;
            double ms = 0.0;
        };
        Entry entries[24]{}; // up to 8 slots x (2 BT + 1 BDONE)
        int count = 0;
        bool flushed = true;
    };

    auto flush_emitted_group = [&](PendingGroupEmit& pge) {
        if (pge.flushed) return;
        for (int i = 0; i < pge.count; ++i) {
            const auto& e = pge.entries[i];
            if (!e.is_done) {
                std::printf("BT %d %d\n", e.b, int(e.tok));
            } else {
                std::printf("BDONE %d %lld %s %.1f\n", e.b, e.produced, e.fin, e.ms);
            }
        }
        std::fflush(stdout);
        pge.flushed = true;
        prof.trace_event("stdout_flushed");
    };

    auto emit_group = [&](int g, std::vector<int>& out_kept, PendingGroupEmit* deferred = nullptr) -> bool {
        const auto timing = prof.time(bp::Host::emit_keep);
        PendingGroupEmit local_pge{};
        PendingGroupEmit& pge = deferred ? *deferred : local_pge;
        pge = PendingGroupEmit{};
        pge.flushed = false;
        const auto& idxs = grp[g];
        out_kept.assign(idxs.size(), 1);
        bool all_alive = true;
        int row_off = 0;
        for (size_t k = 0; k < idxs.size(); ++k) {
            const int idx = idxs[k];
            SymSlotLayout& sl = slots[S[size_t(idx)].b];
            auto emit_one = [&](int32_t tok) -> bool {
                ++sl.produced;
                if (pge.count < 24) {
                    pge.entries[pge.count++] = {false, S[size_t(idx)].b, tok, 0, nullptr, 0.0};
                }
                const char* fin = is_eos_fn(session, tok) ? "stop"
                                  : sl.stop ? "cancel"
                                  : sl.produced >= sl.max_new ? "length"
                                  : static_cast<long long>(sl.held.size()) + 2 > e0.max_context() ? "length"
                                  : nullptr;
                if (fin) {
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - sl.t0)
                                          .count();
                    if (pge.count < 24) {
                        pge.entries[pge.count++] = {true, S[size_t(idx)].b, 0, sl.produced, fin, ms};
                    }
                    sl.active = false;
                    return false;
                }
                return true;
            };
            sl.held.push_back(S[size_t(idx)].toks[0]);
            int kept = 1;
            int32_t t = e1->h_picks_[row_off].token;
            const bool alive0 = emit_one(t);
            if (alive0 && S[size_t(idx)].wlen == 2 && t == S[size_t(idx)].toks[1]) {
                sl.held.push_back(t);
                kept = 2;
                t = e1->h_picks_[row_off + 1].token;
                if (!emit_one(t)) all_alive = false;
            } else if (!alive0) {
                all_alive = false;
            }
            sl.next = t;
            out_kept[k] = kept;
            const int wlen = S[size_t(idx)].wlen;
            row_off += wlen;
            prof.record_window(wlen, kept);
        }
        prof.record_beat();
        if (!deferred) flush_emitted_group(pge);
        return all_alive;
    };

    std::vector<float> preload_emb_buf(8u * size_t(e0.n_embd_));
    auto preload_group_row0 = [&](int g, PackedRow0Preload& out) {
        out.valid = false;
        out.m = 0;
        if (!out.buf || out.e_row != size_t(e0.n_embd_)) return;
        const auto& idxs = grp[g];
        const int m = int(idxs.size());
        if (m <= 0 || m > 8) return;
        const int home = e0.bound_;
        struct RestoreBound {
            Engine& e;
            int h;
            ~RestoreBound() {
                if (e.bound_ != h) {
                    try { e.hold(h); } catch (...) {}
                }
            }
        } rb{e0, home};
        e0.end_read();
        const float scale = e0.embed_scale();
        const bool fast_no_hold = e0.images_.empty();
        for (int k = 0; k < m; ++k) {
            const int idx = idxs[size_t(k)];
            const int s = S[size_t(idx)].seq;
            const int32_t tok = slots[S[size_t(idx)].b].next;
            float* dst = out.buf + size_t(k) * out.e_row;
            int64_t pos_k = 0;
            if (fast_no_hold && seq_images_ref(&e0, s).empty()) {
                pos_k = seq_pos_ref(&e0, s);
                if (tok < 0 || tok >= e0.n_vocab_) return;
                e0.embed(tok, dst);
                if (scale != 1.f) {
                    for (size_t c = 0; c < out.e_row; ++c) dst[c] *= scale;
                }
            } else {
                e0.hold(s);
                pos_k = e0.pos_;
                if (tok < 0 || tok >= e0.n_vocab_ || e0.image_at(pos_k)) {
                    return;
                }
                if (!e0.input(tok, pos_k, dst) && scale != 1.f) {
                    for (size_t c = 0; c < out.e_row; ++c) dst[c] *= scale;
                }
            }
            out.toks[k] = tok;
            out.pos[k] = pos_k;
        }
        out.m = m;
        out.valid = true;
    };

    auto launch_grp_stage0 = [&](int g, int mb_slot, int prev_mb,
                                 const PackedRow0Preload* preload = nullptr) -> bool {
        const auto& idxs = grp[g];
        const int m = int(idxs.size());
        int seqs[8];
        const int32_t* toks[8];
        int wlens[8];
        float* snaps[8];
        uint8_t slot_parity[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < m; ++k) {
            const auto& ps = S[size_t(idxs[size_t(k)])];
            seqs[k] = ps.seq;
            toks[k] = ps.toks;
            wlens[k] = ps.wlen;
            snaps[k] = ps.snap0;
            slot_parity[k] = ps.parity0;
        }
        const auto timing = prof.time(bp::Host::st0_enq);
        return prof.gpu(bp::Gpu::st0, [&] {
            return sym_pp_packed_mtp_stage0(&e0, seqs, toks, wlens, snaps, m, mb_slot, prev_mb, preload,
                                            use_dparity_pp ? slot_parity : nullptr);
        });
    };

    auto launch_grp_stage1 = [&](int g, int mb_slot) {
        const auto& idxs = grp[g];
        const int m = int(idxs.size());
        int seqs[8];
        const int32_t* toks[8];
        int wlens[8];
        float* snaps[8];
        uint8_t slot_parity[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < m; ++k) {
            const auto& ps = S[size_t(idxs[size_t(k)])];
            seqs[k] = ps.seq;
            toks[k] = ps.toks;
            wlens[k] = ps.wlen;
            snaps[k] = ps.snap1;
            slot_parity[k] = ps.parity1;
        }
        const auto* hits = prof.tracing() ? &sym_pp_tel().graph_hit[1] : nullptr;
        const auto before = hits ? hits->load(std::memory_order_relaxed) : 0;
        const bool ok = prof.gpu(bp::Gpu::st1, [&] {
            return sym_pp_packed_mtp_stage1(e1, seqs, toks, wlens, snaps, m, mb_slot,
                                            use_dparity_pp ? slot_parity : nullptr);
        });
        // Stage 0 already advanced the recurrent state and sent a DMA frame.
        // The snapshot is after row 0, not before this window. Never retry it.
        if (!ok) {
            std::fprintf(stderr, "[herd-sym-pp] packed verify failed after GPU0 submission (group %d)\n", g);
            std::abort();
        }
        if (hits) prof.trace_stage1(g, mb_slot, wlens, m, hits->load(std::memory_order_relaxed) - before);
    };

    // Helper: batch-draft a group.
    // Wave M4-E1 + M10-C: Execute ONE Batched Multi-Row blk.40 Whole-Draft Graph ('DRBT') with
    // isolated at_slot [4..5] & h_r_ [12..19], enqueue stage1(g_nxt) immediately behind ev_dr (0 stall!),
    // run on_gpu1_queued (GPU0 keep0 + deferred stdout flush) overlapped with GPU1 compute BEFORE
    // cudaEventSynchronize(ev_dr), and collect all guesses in ONE lightweight sync.
    void* dr_picks_d_raw = nullptr;
    void* dr_picks_h_raw = nullptr;
    int dr_picks_cap = 0;
    const bool have_ded_dr_picks = gm::sym_pp_draft_picks_buf(&dr_picks_d_raw, &dr_picks_h_raw, &dr_picks_cap);
    auto* ded_d_picks = static_cast<strata::poly::Likeliest*>(dr_picks_d_raw);
    auto* ded_h_picks = static_cast<strata::poly::Likeliest*>(dr_picks_h_raw);

    auto flush_pending_drwb = [&](int g, PendingDrwbMerge* p, bool defer_hn_copy) {
        if (!p || !p->deferred || p->hit_n <= 0) return;
        cudaSetDevice(1);
        const auto& idxs = grp[g];
        // Rewind seq_pos_ref to pos_old (= hit_pos - 1) so sym_pp_draft_rows_batch / draft_rows commits
        // at exact pos_old + 1 == p->hit_pos[j], then restore to pos_old + 2!
        int64_t saved_pos[8]{};
        for (int j = 0; j < p->hit_n; ++j) {
            const int s = p->hit_seqs[j];
            saved_pos[j] = seq_pos_ref(e1, s);
            seq_pos_ref(e1, s) = p->hit_pos[j] - 1;
        }
        for (int c = 0; c < p->hit_n; c += 4) {
            const int cn = std::min(4, p->hit_n - c);
            const bool ok = prof.gpu(bp::Gpu::dr, [&] {
                return sym_pp_draft_rows_batch(q4_1, p->hit_seqs + c, p->hit_tok1 + c, cn, defer_hn_copy);
            });
            if (ok) {
                prof.record_draft(bp::Draft::drwb);
                for (int j = 0; j < cn; ++j) {
                    S[size_t(idxs[size_t(p->hit_k[c + j])])].hn_off = defer_hn_copy ? 2 : 0;
                }
            } else {
                for (int j = 0; j < cn; ++j) {
                    const int idx = idxs[size_t(p->hit_k[c + j])];
                    const int s = p->hit_seqs[c + j];
                    e1->hold(s);
                    e1->draft_rows(S[size_t(idx)].toks, 1, 2);
                    S[size_t(idx)].hn_off = 0;
                }
            }
        }
        for (int j = 0; j < p->hit_n; ++j) {
            seq_pos_ref(e1, p->hit_seqs[j]) = saved_pos[j];
        }
        p->deferred = false;
        p->hit_n = 0;
    };

    auto draft_group_and_maybe_launch_nxt = [&](int g_dr, int g_nxt, int mb_nxt, int drbt_slot,
                                                bool do_draft, bool do_nxt,
                                                DeferredGroupStateRestore* defer_st1,
                                                PendingDrwbMerge* pending_drwb,
                                                auto&& on_gpu1_queued) {
        bool ran_hook = false;
        auto run_hook_once = [&]() {
            if (!ran_hook) {
                ran_hook = true;
                on_gpu1_queued();
            }
        };
        auto flush_defer_st1 = [&]() {
            if (!defer_st1 || defer_st1->n <= 0) return;
            cudaSetDevice(1);
            for (int di = 0; di < defer_st1->n; ++di) {
                const auto& it = defer_st1->items[di];
                if (it.bytes > 0 && it.dst && it.src) {
                    packed_check_cuda(cudaMemcpyAsync(it.dst, it.src, it.bytes, cudaMemcpyDeviceToDevice, st1),
                                      "commit deferred GPU1 state");
                }
            }
            defer_st1->n = 0;
        };
        const auto& idxs = grp[g_dr];
        const int m = int(idxs.size());
        const int dr_base = disjoint_dr_picks ? max_rows : 0;
        const int draft_chunk = std::min(2, m); // strictly <= 2 so host_slot & 1 never collides!
        if (!do_draft) {
            flush_pending_drwb(g_dr, pending_drwb, /*defer_hn_copy=*/false);
            for (int k = 0; k < m; ++k) flush_slot_hn_off(idxs[size_t(k)]);
            flush_defer_st1();
            if (do_nxt) launch_grp_stage1(g_nxt, mb_nxt);
            run_hook_once();
            return;
        }

        // Fast path (Wave M4-E1 + M10-C + Wave N4-A + Wave X9-B + Wave X18-B): collect all guessable slots in group
        // and run ONE merged DRW2B (DRWB+DRBT, sub_m<=4), ONE batched DRBT (sub_m<=4), or 2-bank ping-pong DRBT (sub_m=5..8)!
        if (m >= 2 && have_ded_dr_picks && dr_picks_cap >= m) {
            int sub_idxs[8];
            int sub_seqs[8];
            int32_t sub_toks[8];
            int sub_hn_offs[8];
            int non_sub_idxs[8];
            int sub_m = 0;
            int non_sub_m = 0;
            bool any_deferred_hn = false;
            cudaSetDevice(1);
            for (int k = 0; k < m; ++k) {
                const int idx = idxs[size_t(k)];
                const int s = S[size_t(idx)].seq;
                const SymSlotLayout& sl = slots[S[size_t(idx)].b];
                const int64_t pos_k = seq_pos_ref(e1, s);
                if (can_guess_next(sl, s, pos_k)) {
                    sub_idxs[sub_m] = idx;
                    sub_seqs[sub_m] = s;
                    sub_toks[sub_m] = sl.next;
                    sub_hn_offs[sub_m] = S[size_t(idx)].hn_off;
                    if (sub_hn_offs[sub_m] != 0) any_deferred_hn = true;
                    ++sub_m;
                } else {
                    non_sub_idxs[non_sub_m++] = idx;
                }
            }
            const bool overlap_packed_st1 = (sub_m >= 2 && defer_st1 && defer_st1->n > 0 &&
                                             st1_copy && ev_pre_copy1 && ev_post_copy1);
            if (overlap_packed_st1) {
                // Wave CDM-2 (O-16): Fire multi-slot 13-layer GDN state_ D2D restores onto st1_copy
                // IN PARALLEL with batched blk.40 DRW2B/DRBT compute (~66 MiB + 105 MiB draft lm_head)!
                packed_check_cuda(cudaEventRecord(ev_pre_copy1, st1), "record pre-copy1 packed");
                packed_check_cuda(cudaStreamWaitEvent(st1_copy, ev_pre_copy1, 0), "wait pre-copy1 packed");
                for (int di = 0; di < defer_st1->n; ++di) {
                    const auto& it = defer_st1->items[di];
                    if (it.bytes > 0 && it.dst && it.src) {
                        packed_check_cuda(cudaMemcpyAsync(it.dst, it.src, it.bytes,
                                                          cudaMemcpyDeviceToDevice, st1_copy),
                                          "async packed GPU1 state restore");
                    }
                }
                packed_check_cuda(cudaEventRecord(ev_post_copy1, st1_copy), "record post-copy1 packed");
                defer_st1->n = 0;
            }
            // Wave X9-B: Try merged DRW2B (DRWB + DRBT in ONE graph) first when hit_n in [1..4] && sub_m in [2..4]!
            if (sub_m >= 2 && sub_m <= 4 && pending_drwb && pending_drwb->deferred && pending_drwb->hit_n <= 4 &&
                prof.gpu(bp::Gpu::dr, [&] {
                    return sym_pp_draft_rows_and_batch_fused_argmax(
                        q4_1, pending_drwb->hit_seqs, pending_drwb->hit_tok1, pending_drwb->hit_pos,
                        pending_drwb->hit_n, sub_seqs, sub_toks, sub_hn_offs, sub_m,
                        ded_d_picks, ded_h_picks, drbt_slot);
                })) {
                pending_drwb->deferred = false;
                pending_drwb->hit_n = 0;
                prof.record_draft(bp::Draft::drw2);
                for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
                for (int j = 0; j < sub_m; ++j) {
                    const int s = sub_seqs[j];
                    seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                    seq_ahead_tok_ref(e1, s) = sub_toks[j];
                }
                packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2B completion");
                if (overlap_packed_st1) {
                    packed_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0), "join post-copy1 packed");
                } else {
                    flush_defer_st1();
                }
                if (do_nxt) launch_grp_stage1(g_nxt, mb_nxt);
                run_hook_once();
                cudaSetDevice(1);
                wait_draft("wait DRW2B completion");
                if (!gm::sym_pp_drw2b_d2h_wait(drbt_slot)) packed_check_cuda(cudaErrorUnknown, "wait DRW2B d2h");
                for (int k = 0; k < m; ++k) {
                    const int idx = idxs[size_t(k)];
                    S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                    S[size_t(idx)].toks[1] = 0;
                    S[size_t(idx)].wlen = 1;
                }
                for (int j = 0; j < sub_m; ++j) {
                    const int idx = sub_idxs[j];
                    const int32_t gtok = ded_h_picks[j].token;
                    if (gtok >= 0) {
                        S[size_t(idx)].toks[1] = gtok;
                        S[size_t(idx)].wlen = 2;
                    }
                }
                return;
            }
            // Wave X21-C + Wave X20-A: For sub_m in [5..8] at B=16, FIRST try true single-pass DRW2B_R16
            // (all hit[0..hit_n-1] KV stored in Step 2 BEFORE any sub[0..sub_m-1] attend in Step 3 ->
            // single read of 198.7 MB lm_head + ~220 MB blk.40 MoE!). Seamlessly falls back to X20-A 2-bank
            // Poka-Yoke 2xDRW2B when disabled or rejected.
            if (sub_m > 4 && sub_m <= 8 && pending_drwb && pending_drwb->deferred &&
                pending_drwb->hit_n >= 1 && pending_drwb->hit_n <= 8) {
                // Wave X20-A S80 empirical fix: B=16 DRW2B creates up to 128+ distinct random hit-subset
                // graph keys, paying ~3.64 ms/beat in cold MUSA Graph capture + LRU evictions of the hot
                // 40-layer main-model graph! Launch single-layer blk.40 eagerly unless explicitly opted in.
                static const bool drw2b_r16_graph = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_MUSA_DRW2B_R16_GRAPH");
                    return v && v[0] == '1' && v[1] == '\0';
                }();
                if (musa_drw2b_singlepass_r16_enabled() &&
                    prof.gpu(bp::Gpu::dr, [&] {
                        return sym_pp_draft_rows_and_batch_fused_argmax(
                            q4_1, pending_drwb->hit_seqs, pending_drwb->hit_tok1, pending_drwb->hit_pos,
                            pending_drwb->hit_n, sub_seqs, sub_toks, sub_hn_offs, sub_m,
                            ded_d_picks, ded_h_picks, drbt_slot, drw2b_r16_graph);
                    })) {
                    pending_drwb->deferred = false;
                    pending_drwb->hit_n = 0;
                    prof.record_draft(bp::Draft::drw2);
                    for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
                    for (int j = 0; j < sub_m; ++j) {
                        const int s = sub_seqs[j];
                        seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                        seq_ahead_tok_ref(e1, s) = sub_toks[j];
                    }
                    packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2B_R16 completion");
                    if (overlap_packed_st1) {
                        packed_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0), "join post-copy1 packed");
                    } else {
                        flush_defer_st1();
                    }
                    if (do_nxt) launch_grp_stage1(g_nxt, mb_nxt);
                    run_hook_once();
                    cudaSetDevice(1);
                    wait_draft("wait DRW2B_R16 completion");
                    if (!gm::sym_pp_drw2b_d2h_wait(drbt_slot)) packed_check_cuda(cudaErrorUnknown, "wait DRW2B_R16 d2h");
                    for (int k = 0; k < m; ++k) {
                        const int idx = idxs[size_t(k)];
                        S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                        S[size_t(idx)].toks[1] = 0;
                        S[size_t(idx)].wlen = 1;
                    }
                    for (int j = 0; j < sub_m; ++j) {
                        const int idx = sub_idxs[j];
                        const int32_t gtok = ded_h_picks[j].token;
                        if (gtok >= 0) {
                            S[size_t(idx)].toks[1] = gtok;
                            S[size_t(idx)].wlen = 2;
                        }
                    }
                    return;
                }
                struct HitChunk {
                    int n = 0;
                    int seqs[4]{};
                    int32_t tok1[4]{};
                    int64_t pos[4]{};
                    int k[4]{};
                };
                HitChunk hc0{}, hc1{};
                int orphan_idx[8]{};
                int orphan_n = 0;
                for (int j = 0; j < pending_drwb->hit_n; ++j) {
                    const int hs = pending_drwb->hit_seqs[j];
                    int bucket = -1;
                    for (int u = 0; u < 4; ++u) {
                        if (sub_seqs[u] == hs) { bucket = 0; break; }
                    }
                    if (bucket < 0) {
                        for (int u = 4; u < sub_m; ++u) {
                            if (sub_seqs[u] == hs) { bucket = 1; break; }
                        }
                    }
                    if (bucket == 0 && hc0.n < 4) {
                        hc0.seqs[hc0.n] = hs;
                        hc0.tok1[hc0.n] = pending_drwb->hit_tok1[j];
                        hc0.pos[hc0.n]  = pending_drwb->hit_pos[j];
                        hc0.k[hc0.n]    = pending_drwb->hit_k[j];
                        ++hc0.n;
                    } else if (bucket == 1 && hc1.n < 4) {
                        hc1.seqs[hc1.n] = hs;
                        hc1.tok1[hc1.n] = pending_drwb->hit_tok1[j];
                        hc1.pos[hc1.n]  = pending_drwb->hit_pos[j];
                        hc1.k[hc1.n]    = pending_drwb->hit_k[j];
                        ++hc1.n;
                    } else {
                        orphan_idx[orphan_n++] = j;
                    }
                }
                for (int oi = 0; oi < orphan_n; ++oi) {
                    const int j = orphan_idx[oi];
                    HitChunk& dst = (hc0.n < 4) ? hc0 : hc1;
                    if (dst.n < 4) {
                        dst.seqs[dst.n] = pending_drwb->hit_seqs[j];
                        dst.tok1[dst.n] = pending_drwb->hit_tok1[j];
                        dst.pos[dst.n]  = pending_drwb->hit_pos[j];
                        dst.k[dst.n]    = pending_drwb->hit_k[j];
                        ++dst.n;
                    }
                }
                if (hc0.n + hc1.n == pending_drwb->hit_n) {
                    bool any_def0 = false;
                    for (int j = 0; j < 4; ++j) {
                        if (sub_hn_offs[j] != 0) any_def0 = true;
                    }
                    const bool c0_ok = prof.gpu(bp::Gpu::dr, [&] {
                        if (hc0.n >= 1) {
                            return sym_pp_draft_rows_and_batch_fused_argmax(
                                q4_1, hc0.seqs, hc0.tok1, hc0.pos, hc0.n,
                                sub_seqs, sub_toks, sub_hn_offs, 4,
                                ded_d_picks, ded_h_picks, drbt_slot, drw2b_r16_graph);
                        }
                        return sym_pp_draft_batch_fused_argmax(
                            q4_1, sub_seqs, sub_toks, 4,
                            ded_d_picks, ded_h_picks, drbt_slot,
                            /*need_own=*/false, any_def0 ? sub_hn_offs : nullptr);
                    });
                    if (c0_ok) {
                        prof.record_draft(hc0.n >= 1 ? bp::Draft::drw2 : bp::Draft::drbt);
                        for (int j = 0; j < 4; ++j) {
                            const int s = sub_seqs[j];
                            seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                            seq_ahead_tok_ref(e1, s) = sub_toks[j];
                        }
                        const int c1 = sub_m - 4;
                        bool c1_ok = false;
                        if (c1 >= 2) {
                            bool any_def1 = false;
                            for (int j = 4; j < sub_m; ++j) {
                                if (sub_hn_offs[j] != 0) any_def1 = true;
                            }
                            c1_ok = prof.gpu(bp::Gpu::dr, [&] {
                                if (hc1.n >= 1) {
                                    return sym_pp_draft_rows_and_batch_fused_argmax(
                                        q4_1, hc1.seqs, hc1.tok1, hc1.pos, hc1.n,
                                        sub_seqs + 4, sub_toks + 4, sub_hn_offs + 4, c1,
                                        ded_d_picks + 4, ded_h_picks + 4, drbt_slot ^ 1, drw2b_r16_graph);
                                }
                                return sym_pp_draft_batch_fused_argmax(
                                    q4_1, sub_seqs + 4, sub_toks + 4, c1,
                                    ded_d_picks + 4, ded_h_picks + 4, drbt_slot ^ 1,
                                    /*need_own=*/false, any_def1 ? (sub_hn_offs + 4) : nullptr);
                            });
                            if (c1_ok) {
                                prof.record_draft(hc1.n >= 1 ? bp::Draft::drw2 : bp::Draft::drbt);
                                pending_drwb->deferred = false;
                                pending_drwb->hit_n = 0;
                                for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
                                for (int j = 4; j < sub_m; ++j) {
                                    const int s = sub_seqs[j];
                                    seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                                    seq_ahead_tok_ref(e1, s) = sub_toks[j];
                                }
                                packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2Bx2 completion");
                                if (overlap_packed_st1) {
                                    packed_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0), "join post-copy1 packed");
                                } else {
                                    flush_defer_st1();
                                }
                                if (do_nxt) launch_grp_stage1(g_nxt, mb_nxt);
                                run_hook_once();
                                cudaSetDevice(1);
                                wait_draft("wait DRW2Bx2 completion");
                                if (!gm::sym_pp_drw2b_d2h_wait(drbt_slot) || !gm::sym_pp_drw2b_d2h_wait(drbt_slot ^ 1))
                                    packed_check_cuda(cudaErrorUnknown, "wait DRW2Bx2 d2h");
                                for (int k = 0; k < m; ++k) {
                                    const int idx = idxs[size_t(k)];
                                    S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                                    S[size_t(idx)].toks[1] = 0;
                                    S[size_t(idx)].wlen = 1;
                                }
                                for (int j = 0; j < sub_m; ++j) {
                                    const int idx = sub_idxs[j];
                                    const int32_t gtok = ded_h_picks[j].token;
                                    if (gtok >= 0) {
                                        S[size_t(idx)].toks[1] = gtok;
                                        S[size_t(idx)].wlen = 2;
                                    }
                                }
                                return;
                            }
                        }
                        // Partial fallback / c1 == 1 (sub_m == 5): Chunk 0 already queued on st1.
                        // Commit any remaining hc1 hits losslessly, then finish sub[4..sub_m-1] single-slot!
                        if (hc1.n >= 1) {
                            int64_t saved_pos1[4]{};
                            for (int j = 0; j < hc1.n; ++j) {
                                const int s = hc1.seqs[j];
                                saved_pos1[j] = seq_pos_ref(e1, s);
                                seq_pos_ref(e1, s) = hc1.pos[j] - 1;
                            }
                            const bool ok_h1 = prof.gpu(bp::Gpu::dr, [&] {
                                return sym_pp_draft_rows_batch(q4_1, hc1.seqs, hc1.tok1, hc1.n,
                                                               /*defer_hn_copy=*/false);
                            });
                            if (ok_h1) {
                                prof.record_draft(bp::Draft::drwb);
                                for (int j = 0; j < hc1.n; ++j) {
                                    S[size_t(idxs[size_t(hc1.k[j])])].hn_off = 0;
                                }
                            } else {
                                for (int j = 0; j < hc1.n; ++j) {
                                    const int idx = idxs[size_t(hc1.k[j])];
                                    e1->hold(hc1.seqs[j]);
                                    e1->draft_rows(S[size_t(idx)].toks, 1, 2);
                                    S[size_t(idx)].hn_off = 0;
                                }
                            }
                            for (int j = 0; j < hc1.n; ++j) {
                                seq_pos_ref(e1, hc1.seqs[j]) = saved_pos1[j];
                            }
                        }
                        pending_drwb->deferred = false;
                        pending_drwb->hit_n = 0;
                        for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
                        for (int j = 4; j < sub_m; ++j) flush_slot_hn_off(sub_idxs[j]);
                        int32_t tail_toks[4] = {-1, -1, -1, -1};
                        for (int base = 4; base < sub_m; base += draft_chunk) {
                            const int end = std::min(sub_m, base + draft_chunk);
                            const bool is_last = (end >= sub_m);
                            uint8_t ok_flags[2] = {0, 0};
                            for (int j = base; j < end; ++j) {
                                const int off = j - base;
                                const bool ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return launch_draft_one(sub_idxs[j], dr_base + off, off & 1);
                                });
                                ok_flags[off] = ok ? 1u : 0u;
                                if (ok) prof.record_draft(bp::Draft::fallback);
                            }
                            cudaSetDevice(1);
                            packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2B+tail completion");
                            if (is_last) {
                                if (overlap_packed_st1) {
                                    packed_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0), "join post-copy1 packed");
                                } else {
                                    flush_defer_st1();
                                }
                                if (do_nxt && disjoint_dr_picks) launch_grp_stage1(g_nxt, mb_nxt);
                            }
                            run_hook_once();
                            cudaSetDevice(1);
                            wait_draft("wait DRW2B+tail completion");
                            for (int j = base; j < end; ++j) {
                                const int off = j - base;
                                tail_toks[j - 4] = ok_flags[off] ? e1->h_picks_[dr_base + off].token : -1;
                            }
                            if (is_last && do_nxt && !disjoint_dr_picks) {
                                launch_grp_stage1(g_nxt, mb_nxt);
                            }
                        }
                        if (!gm::sym_pp_drw2b_d2h_wait(drbt_slot)) packed_check_cuda(cudaErrorUnknown, "wait DRW2B+tail d2h");
                        for (int k = 0; k < m; ++k) {
                            const int idx = idxs[size_t(k)];
                            S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                            S[size_t(idx)].toks[1] = 0;
                            S[size_t(idx)].wlen = 1;
                        }
                        for (int j = 0; j < 4; ++j) {
                            const int idx = sub_idxs[j];
                            const int32_t gtok = ded_h_picks[j].token;
                            if (gtok >= 0) {
                                S[size_t(idx)].toks[1] = gtok;
                                S[size_t(idx)].wlen = 2;
                            }
                        }
                        for (int j = 4; j < sub_m; ++j) {
                            const int idx = sub_idxs[j];
                            const int32_t gtok = tail_toks[j - 4];
                            if (gtok >= 0) {
                                S[size_t(idx)].toks[1] = gtok;
                                S[size_t(idx)].wlen = 2;
                            }
                        }
                        return;
                    }
                }
            }
            // Lossless fallback: commit any deferred DRWB hits BEFORE DRBT / single-slot draft!
            if (pending_drwb && pending_drwb->deferred) {
                flush_pending_drwb(g_dr, pending_drwb, /*defer_hn_copy=*/(sub_m >= 2));
                any_deferred_hn = false;
                for (int j = 0; j < sub_m; ++j) {
                    sub_hn_offs[j] = S[size_t(sub_idxs[j])].hn_off;
                    if (sub_hn_offs[j] != 0) any_deferred_hn = true;
                }
            }
            // Poka-yoke: slots NOT entering DRBT must restore hn_[0] before next stage1/draft_rows(0,1)!
            for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
            if (sub_m >= 2 && sub_m <= 4 && prof.gpu(bp::Gpu::dr, [&] {
                    return sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, sub_m,
                                                          ded_d_picks, ded_h_picks, drbt_slot,
                                                          /*need_own=*/false,
                                                          any_deferred_hn ? sub_hn_offs : nullptr);
                })) {
                prof.record_draft(bp::Draft::drbt);
                // Record ahead_pos_/ahead_tok_ per drafted seq so keep_slot_gpu1 hits first=1 (0 duplicate draft_rows!).
                for (int j = 0; j < sub_m; ++j) {
                    const int s = sub_seqs[j];
                    seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                    seq_ahead_tok_ref(e1, s) = sub_toks[j];
                }
                packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRBT completion");
                if (overlap_packed_st1) {
                    packed_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0), "join post-copy1 packed");
                } else {
                    flush_defer_st1();
                }
                // ded_d_picks / ded_h_picks are 100% disjoint from e1->d_picks_/h_picks_ -> launch stage1(g_nxt) immediately!
                if (do_nxt) launch_grp_stage1(g_nxt, mb_nxt);
                // Hide GPU0 keep_slot_gpu0 + deferred stdout flush + row0 preload inside GPU1 DRBT+stage1 compute window!
                run_hook_once();
                cudaSetDevice(1);
                wait_draft("wait DRBT completion");
                for (int k = 0; k < m; ++k) {
                    const int idx = idxs[size_t(k)];
                    S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                    S[size_t(idx)].toks[1] = 0;
                    S[size_t(idx)].wlen = 1;
                }
                for (int j = 0; j < sub_m; ++j) {
                    const int idx = sub_idxs[j];
                    const int32_t gtok = ded_h_picks[j].token;
                    if (gtok >= 0) {
                        S[size_t(idx)].toks[1] = gtok;
                        S[size_t(idx)].wlen = 2;
                    }
                }
                return;
            }
            // Wave X18-B: 2-bank ping-pong DRBT for sub_m in [5..8] (drbt_slot for [0..3], drbt_slot^1 for [4..sub_m-1])!
            // Both banks use disjoint h_r_[12..15]/[16..19], host_at[4]/[5], d_drbt_hptrs[0]/[1], and ded_d_picks[0..3]/[4..7].
            if (sub_m > 4) {
                bool any_def0 = false;
                for (int j = 0; j < 4; ++j) {
                    if (sub_hn_offs[j] != 0) any_def0 = true;
                }
                const bool drbt0_ok = prof.gpu(bp::Gpu::dr, [&] {
                    return sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, 4,
                                                          ded_d_picks, ded_h_picks, drbt_slot,
                                                          /*need_own=*/false,
                                                          any_def0 ? sub_hn_offs : nullptr);
                });
                if (drbt0_ok) {
                    prof.record_draft(bp::Draft::drbt);
                    for (int j = 0; j < 4; ++j) {
                        const int s = sub_seqs[j];
                        seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                        seq_ahead_tok_ref(e1, s) = sub_toks[j];
                    }
                    const int c1 = sub_m - 4;
                    if (c1 >= 2) {
                        bool any_def1 = false;
                        for (int j = 4; j < sub_m; ++j) {
                            if (sub_hn_offs[j] != 0) any_def1 = true;
                        }
                        const bool drbt1_ok = prof.gpu(bp::Gpu::dr, [&] {
                            return sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs + 4, sub_toks + 4, c1,
                                                                  ded_d_picks + 4, ded_h_picks + 4, drbt_slot ^ 1,
                                                                  /*need_own=*/false,
                                                                  any_def1 ? (sub_hn_offs + 4) : nullptr);
                        });
                        if (drbt1_ok) {
                            prof.record_draft(bp::Draft::drbt);
                            for (int j = 4; j < sub_m; ++j) {
                                const int s = sub_seqs[j];
                                seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                                seq_ahead_tok_ref(e1, s) = sub_toks[j];
                            }
                            packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRBTx2 completion");
                            if (overlap_packed_st1) {
                                packed_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0), "join post-copy1 packed");
                            } else {
                                flush_defer_st1();
                            }
                            if (do_nxt) launch_grp_stage1(g_nxt, mb_nxt);
                            run_hook_once();
                            cudaSetDevice(1);
                            wait_draft("wait DRBTx2 completion");
                            for (int k = 0; k < m; ++k) {
                                const int idx = idxs[size_t(k)];
                                S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                                S[size_t(idx)].toks[1] = 0;
                                S[size_t(idx)].wlen = 1;
                            }
                            for (int j = 0; j < sub_m; ++j) {
                                const int idx = sub_idxs[j];
                                const int32_t gtok = ded_h_picks[j].token;
                                if (gtok >= 0) {
                                    S[size_t(idx)].toks[1] = gtok;
                                    S[size_t(idx)].wlen = 2;
                                }
                            }
                            return;
                        }
                        // Partial fallback: chunk 0 already queued on st1; run remaining sub[4..sub_m-1] single-slot!
                        for (int j = 4; j < sub_m; ++j) flush_slot_hn_off(sub_idxs[j]);
                        int32_t tail_toks[4] = {-1, -1, -1, -1};
                        for (int base = 4; base < sub_m; base += draft_chunk) {
                            const int end = std::min(sub_m, base + draft_chunk);
                            const bool is_last = (end >= sub_m);
                            uint8_t ok_flags[2] = {0, 0};
                            for (int j = base; j < end; ++j) {
                                const int off = j - base;
                                const bool ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return launch_draft_one(sub_idxs[j], dr_base + off, off & 1);
                                });
                                ok_flags[off] = ok ? 1u : 0u;
                                if (ok) prof.record_draft(bp::Draft::fallback);
                            }
                            cudaSetDevice(1);
                            packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRBT+tail completion");
                            if (is_last) {
                                if (overlap_packed_st1) {
                                    packed_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0), "join post-copy1 packed");
                                } else {
                                    flush_defer_st1();
                                }
                                if (do_nxt && disjoint_dr_picks) launch_grp_stage1(g_nxt, mb_nxt);
                            }
                            run_hook_once();
                            cudaSetDevice(1);
                            wait_draft("wait DRBT+tail completion");
                            for (int j = base; j < end; ++j) {
                                const int off = j - base;
                                tail_toks[j - 4] = ok_flags[off] ? e1->h_picks_[dr_base + off].token : -1;
                            }
                            if (is_last && do_nxt && !disjoint_dr_picks) {
                                launch_grp_stage1(g_nxt, mb_nxt);
                            }
                        }
                        if (!gm::sym_pp_drw2b_d2h_wait(drbt_slot)) packed_check_cuda(cudaErrorUnknown, "wait DRW2B+tail d2h");
                        for (int k = 0; k < m; ++k) {
                            const int idx = idxs[size_t(k)];
                            S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                            S[size_t(idx)].toks[1] = 0;
                            S[size_t(idx)].wlen = 1;
                        }
                        for (int j = 0; j < 4; ++j) {
                            const int idx = sub_idxs[j];
                            const int32_t gtok = ded_h_picks[j].token;
                            if (gtok >= 0) {
                                S[size_t(idx)].toks[1] = gtok;
                                S[size_t(idx)].wlen = 2;
                            }
                        }
                        for (int j = 4; j < sub_m; ++j) {
                            const int idx = sub_idxs[j];
                            const int32_t gtok = tail_toks[j - 4];
                            if (gtok >= 0) {
                                S[size_t(idx)].toks[1] = gtok;
                                S[size_t(idx)].wlen = 2;
                            }
                        }
                        return;
                    } else {
                        // c1 == 1 (sub_m == 5): 4-slot DRBT + 1 single-slot tail in one ev_dr sync!
                        flush_slot_hn_off(sub_idxs[4]);
                        const bool tail_ok = prof.gpu(bp::Gpu::dr, [&] {
                            return launch_draft_one(sub_idxs[4], dr_base, 0);
                        });
                        if (tail_ok) prof.record_draft(bp::Draft::fallback);
                        cudaSetDevice(1);
                        packed_check_cuda(cudaEventRecord(ev_dr, st1), "record DRBT+1 completion");
                        if (overlap_packed_st1) {
                            packed_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0), "join post-copy1 packed");
                        } else {
                            flush_defer_st1();
                        }
                        if (do_nxt && disjoint_dr_picks) launch_grp_stage1(g_nxt, mb_nxt);
                        run_hook_once();
                        cudaSetDevice(1);
                        wait_draft("wait DRBT+1 completion");
                        for (int k = 0; k < m; ++k) {
                            const int idx = idxs[size_t(k)];
                            S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                            S[size_t(idx)].toks[1] = 0;
                            S[size_t(idx)].wlen = 1;
                        }
                        for (int j = 0; j < 4; ++j) {
                            const int idx = sub_idxs[j];
                            const int32_t gtok = ded_h_picks[j].token;
                            if (gtok >= 0) {
                                S[size_t(idx)].toks[1] = gtok;
                                S[size_t(idx)].wlen = 2;
                            }
                        }
                        if (tail_ok) {
                            const int32_t gtok = e1->h_picks_[dr_base].token;
                            if (gtok >= 0) {
                                S[size_t(sub_idxs[4])].toks[1] = gtok;
                                S[size_t(sub_idxs[4])].wlen = 2;
                            }
                        }
                        if (do_nxt && !disjoint_dr_picks) launch_grp_stage1(g_nxt, mb_nxt);
                        return;
                    }
                }
            }
        }

        if (st1_copy && ev_post_copy1) {
            cudaSetDevice(1);
            packed_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0), "join post-copy1 fallback");
        }
        flush_pending_drwb(g_dr, pending_drwb, /*defer_hn_copy=*/false);
        // Non-DRBT fallback: restore hn_[0] on every slot in group before single-slot launch_draft_one!
        for (int k = 0; k < m; ++k) flush_slot_hn_off(idxs[size_t(k)]);
        for (int base = 0; base < m; base += draft_chunk) {
            const int end = std::min(m, base + draft_chunk);
            const bool is_last = (end >= m);
            uint8_t ok_flags[2] = {0, 0};
            bool any_ok = false;
            for (int k = base; k < end; ++k) {
                const int off = k - base;
                const bool ok = prof.gpu(bp::Gpu::dr, [&] {
                    return launch_draft_one(idxs[size_t(k)], dr_base + off, off & 1);
                });
                ok_flags[off] = ok ? 1u : 0u;
                if (ok) prof.record_draft(bp::Draft::fallback);
                any_ok = any_ok || ok;
            }
            if (any_ok) {
                cudaSetDevice(1);
                packed_check_cuda(cudaEventRecord(ev_dr, st1), "record draft chunk completion");
            }
            if (is_last) {
                flush_defer_st1();
            }
            // On the final chunk, if draft uses disjoint pick slots [max_rows..max_rows+1],
            // immediately enqueue stage1(g_nxt) behind ev_dr so GPU1 NEVER waits for host sync!
            if (is_last && do_nxt && disjoint_dr_picks) {
                launch_grp_stage1(g_nxt, mb_nxt);
            }
            // Run GPU0 keep0 + stdout flush + row0 preload BEFORE ev_dr sync and BEFORE S[idx].wlen is overwritten!
            run_hook_once();
            if (any_ok) {
                cudaSetDevice(1);
                wait_draft("wait draft chunk completion");
            }
            for (int k = base; k < end; ++k) {
                const int off = k - base;
                const int idx = idxs[size_t(k)];
                const int32_t gtok = ok_flags[off] ? e1->h_picks_[dr_base + off].token : -1;
                S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                S[size_t(idx)].toks[1] = (gtok >= 0) ? gtok : 0;
                S[size_t(idx)].wlen = (gtok >= 0) ? 2 : 1;
            }
            if (is_last && do_nxt && !disjoint_dr_picks) {
                launch_grp_stage1(g_nxt, mb_nxt);
            }
        }
        flush_defer_st1();
        run_hook_once();
    };

    try {
        // Prime: draft initial guesses for all n_groups (2..4) groups covering all N slots!
        cudaSetDevice(1);
        e1->end_read();
        auto noop_hook = []() {};
        for (int g = 0; g < n_groups; ++g) {
            const int g_dummy_nxt = (g + 1) % n_groups;
            draft_group_and_maybe_launch_nxt(g, g_dummy_nxt, g_dummy_nxt & 1, /*drbt_slot=*/g & 1,
                                             /*do_draft=*/true, /*do_nxt=*/false, nullptr, nullptr, noop_hook);
        }

        // Prime Beat 0: GPU0 runs Grp[0](mb=0) -> GPU1 runs Grp[0](mb=0) CONCURRENTLY with GPU0 running Grp[1](mb=1)!
        if (!launch_grp_stage0(0, 0, -1)) return false;
        launch_grp_stage1(0, 0);
        prof.trace_event("prime_submitted", 0);
        if (!launch_grp_stage0(1, 1, 0)) {
            cudaSetDevice(1);
            verify_group(0, "wait prime group 0 verification");
            std::vector<int> k0;
            (void)emit_group(0, k0);
            keep_group_gpu1(0, k0);
            flush_all_hn_offs();
            cudaSetDevice(0);
            for (size_t k = 0; k < grp[0].size(); ++k) {
                const int idx = grp[0][k];
                const int prev_wl = S[size_t(idx)].wlen;
                keep_slot_gpu0(idx, k0[k], prev_wl);
            }
            cudaSetDevice(1);
            packed_check_cuda(cudaStreamSynchronize(st1), "finish prime group 0 GPU1 keep");
            cudaSetDevice(0);
            packed_check_cuda(cudaStreamSynchronize(st0), "finish prime group 0 GPU0 keep");
            finish_profile();
            return true;
        }

        int cur = 0;
        int nxt = 1;
        int mb_cur = 0;
        int mb_nxt = 1;
        const int max_beats = std::max(1, burst * n_groups - 1);

        // Steady Multi-Group (2..4 groups, N=4..16) Packed Tik-Tok Beats:
        // GPU1 runs [keep1(cur) + draft(cur) -> stage1(nxt, mb_nxt)] CONCURRENTLY with
        // GPU0 [keep0(cur) + preload(enq) + stage0(enq, mb_cur)], where enq = (nxt + 1) % n_groups!
        for (int beat = 0; beat < max_beats; ++beat) {
            const auto timing = prof.steady_beat();
            cudaSetDevice(1);
            verify_group(cur, "wait steady beat verification");

            PendingGroupEmit pending_emit{};
            struct PendingGroupEmitFlushGuard {
                PendingGroupEmit& pge;
                decltype(flush_emitted_group)& fn;
                ~PendingGroupEmitFlushGuard() {
                    // A failed hand-off may have advanced only one card.
                    if (std::uncaught_exceptions() == 0) fn(pge);
                }
            } pge_guard{pending_emit, flush_emitted_group};

            int prev_wlens[8] = {1, 1, 1, 1, 1, 1, 1, 1};
            for (size_t k = 0; k < grp[cur].size(); ++k) {
                prev_wlens[k] = S[size_t(grp[cur][k])].wlen;
            }

            std::vector<int> kept_cur;
            const bool cur_all_alive = emit_group(cur, kept_cur, &pending_emit);

            const int enq = (nxt + 1) % n_groups;
            bool cur_can_continue = cur_all_alive && (beat + 1 < max_beats);
            DeferredGroupStateRestore defer_st1{};
            PendingDrwbMerge pending_drwb{};
            // Wave N4-A + Wave X9-B: Defer hn_ copy2 & DRWB hits strictly when cur_can_continue
            // (immediately consumed by merged DRW2B / DRBT below; flushed losslessly on any fallback!).
            keep_group_gpu1(cur, kept_cur, &defer_st1, /*defer_hn_copy=*/cur_can_continue,
                            cur_can_continue ? &pending_drwb : nullptr);
            for (size_t k = 0; k < grp[cur].size(); ++k) {
                const int idx = grp[cur][k];
                const int s = S[size_t(idx)].seq;
                const int64_t pos_k = seq_pos_ref(e1, s);
                const SymSlotLayout& sl = slots[S[size_t(idx)].b];
                if (!sl.active || sl.stop || pos_k + 1 > e1->opt_.max_context || seq_image_at(e1, s, pos_k)) {
                    cur_can_continue = false;
                }
            }
            if (cur_can_continue && enq != cur) {
                for (size_t k = 0; k < grp[enq].size(); ++k) {
                    const int idx = grp[enq][k];
                    const int s = S[size_t(idx)].seq;
                    const int64_t pos_k = seq_pos_ref(e1, s);
                    const SymSlotLayout& sl = slots[S[size_t(idx)].b];
                    if (!sl.active || sl.stop || pos_k + 1 > e1->opt_.max_context || seq_image_at(e1, s, pos_k)) {
                        cur_can_continue = false;
                    }
                }
            }
            if (!cur_can_continue) {
                flush_pending_drwb(cur, &pending_drwb, /*defer_hn_copy=*/false);
                for (int idx : grp[cur]) flush_slot_hn_off(idx);
            }

            PackedRow0Preload preload_enq{};
            preload_enq.buf = preload_emb_buf.data();
            preload_enq.e_row = size_t(e0.n_embd_);
            draft_group_and_maybe_launch_nxt(
                cur, nxt, mb_nxt, mb_cur & 1, cur_can_continue, /*do_nxt=*/true, &defer_st1, &pending_drwb, [&]() {
                    cudaSetDevice(0);
                    for (size_t k = 0; k < grp[cur].size(); ++k) {
                        keep_slot_gpu0(grp[cur][k], kept_cur[k], prev_wlens[k]);
                    }
                    flush_emitted_group(pending_emit);
                    if (cur_can_continue) {
                        preload_group_row0(enq, preload_enq);
                    }
                });
            if (pending_drwb.deferred) {
                flush_pending_drwb(cur, &pending_drwb, /*defer_hn_copy=*/false);
            }
            if (defer_st1.n > 0) {
                cudaSetDevice(1);
                for (int di = 0; di < defer_st1.n; ++di) {
                    const auto& it = defer_st1.items[di];
                    if (it.bytes > 0 && it.dst && it.src) {
                        packed_check_cuda(cudaMemcpyAsync(it.dst, it.src, it.bytes, cudaMemcpyDeviceToDevice, st1),
                                      "commit deferred GPU1 state");
                    }
                }
                defer_st1.n = 0;
            }

            if (!cur_can_continue) {
                // Drain in-flight Grp[nxt] cleanly below!
                cur = nxt;
                break;
            }

            if (!launch_grp_stage0(enq, mb_cur, mb_nxt, &preload_enq)) {
                cur = nxt;
                break;
            }
            cur = nxt;
            nxt = enq;
            std::swap(mb_cur, mb_nxt);
        }

        // Final Drain: settle in-flight Grp[cur] on both GPUs so e0 & e1 are 100% position/state synchronized!
        cudaSetDevice(1);
        verify_group(cur, "wait final drain verification");
        std::vector<int> kept_fin;
        (void)emit_group(cur, kept_fin);
        keep_group_gpu1(cur, kept_fin, nullptr, /*defer_hn_copy=*/false);
        flush_all_hn_offs();
        cudaSetDevice(0);
        for (size_t k = 0; k < grp[cur].size(); ++k) {
            const int idx = grp[cur][k];
            const int prev_wl = S[size_t(idx)].wlen;
            keep_slot_gpu0(idx, kept_fin[k], prev_wl);
        }
        if (use_dparity_pp) {
            // Wave X11-A: Idempotent bank-0 re-homing so external state_ holds latest committed state on exit.
            cudaSetDevice(1);
            for (int idx = 0; idx < N; ++idx) {
                auto& ps = S[size_t(idx)];
                if (ps.parity1 != 0 && e1->rec_n_ > 0 && ps.snap1) {
                    packed_check_cuda(cudaMemcpyAsync(seq_state_ptr(e1, ps.seq), ps.snap1,
                                                      size_t(e1->rec_n_) * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, st1), "rehome GPU1 parity");
                    ps.parity1 = 0;
                }
            }
            cudaSetDevice(0);
            for (int idx = 0; idx < N; ++idx) {
                auto& ps = S[size_t(idx)];
                if (ps.parity0 != 0 && e0.rec_n_ > 0 && ps.snap0) {
                    packed_check_cuda(cudaMemcpyAsync(seq_state_ptr(&e0, ps.seq), ps.snap0,
                                                      size_t(e0.rec_n_) * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, st0), "rehome GPU0 parity");
                    ps.parity0 = 0;
                }
            }
        }
        cudaSetDevice(1);
        packed_check_cuda(cudaStreamSynchronize(st1), "finish final drain GPU1 keep");
        cudaSetDevice(0);
        packed_check_cuda(cudaStreamSynchronize(st0), "finish final drain GPU0 keep");
        finish_profile();
        return true;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[herd-sym-pp] packed verify/commit failed: %s\n", ex.what());
        std::abort();
    } catch (...) {
        std::fprintf(stderr, "[herd-sym-pp] packed verify/commit failed\n");
        std::abort();
    }
}

// Wave CDM-13A: Read CLI `--lookup N` (default 3, matching upstream strata-poly main.cpp).
// Strictly noexcept, heap-free, cached once per process; returns 0 when `--lookup 0` is passed.
int musa_b2_cli_lookup_value() noexcept {
    static const int cached = []() noexcept -> int {
        int lookup = 3;
        FILE* f = std::fopen("/proc/self/cmdline", "rb");
        if (!f) return lookup;
        size_t arg_idx = 0;
        bool next_is_lookup = false;
        char tok[64];
        size_t len = 0;
        bool overflow = false;
        auto finish_tok = [&](bool is_eof) noexcept {
            if (is_eof && len == 0 && !overflow) return;
            if (arg_idx > 0) {
                if (!overflow) {
                    tok[len] = '\0';
                    if (next_is_lookup) {
                        lookup = std::atoi(tok);
                        next_is_lookup = false;
                    } else if (std::strcmp(tok, "--lookup") == 0) {
                        next_is_lookup = true;
                    } else if (std::strncmp(tok, "--lookup=", 9) == 0) {
                        lookup = std::atoi(tok + 9);
                    }
                } else {
                    next_is_lookup = false;
                }
            }
            ++arg_idx;
            len = 0;
            overflow = false;
        };
        int ch = 0;
        while ((ch = std::fgetc(f)) != EOF) {
            if (ch == '\0') {
                finish_tok(false);
            } else if (!overflow) {
                if (len + 1 < sizeof(tok)) {
                    tok[len++] = static_cast<char>(ch);
                } else {
                    overflow = true;
                }
            }
        }
        finish_tok(true);
        std::fclose(f);
        return std::max(0, lookup);
    }();
    return cached;
}

bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    // Wave M3 (O-13b): For N >= 4, dispatch 2-Group Packed Batch-MTP Tik-Tok first (before single-stream
    // SAW4 prepare_single!) so B=4 (2x2) and B=8 (2x4) amortize weights + 199 MiB lm_head across the group!
    if (active_b.size() >= 4 && musa_sym_pp_bgen_mtp_packed_tiktok(e0, session, slots, active_b, is_eos_fn)) {
        return true;
    }
    static const bool bgen_mtp_tiktok_on = [] {
        const char* v = std::getenv("HERD_MUSA_BGEN_MTP_TIKTOK");
        return !(v && v[0] == '0');
    }();
    const int burst = sym_tiktok_burst();
    const int N = int(active_b.size());
    if (!bgen_mtp_tiktok_on || !musa_batch_mtp_enabled() || N < 2 ||
        sym_ep2_is_ready() || burst <= 0 || !sym_pp_can_take_pair(&e0, 2)) {
        return false;
    }
    strata::poly::Engine* e1 = e0.next_.get();
    if (!e1 || e0.draft_ || !e1->draft_ || !e1->hn_ || !e1->d_picks_ || !e1->h_picks_ ||
        e0.opt_.window < 2 || e1->opt_.window < 2 ||
        e0.card_rows() < 2 * e0.n_used_ || e1->card_rows() < 2 * e1->n_used_ ||
        e0.wlogits_rows_ < 2 || e1->wlogits_rows_ < 3) {
        return false;
    }
    if ((e0.rec_n_ > 0 && !e0.step_snap_) || (e1->rec_n_ > 0 && !e1->step_snap_)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(sym_batch_mtp_mu());
        if (sym_batch_mtp_map().count(&e0) != 0) return false;
    }

    struct TikMtpSlot {
        int b = 0;
        int seq = 0;
        int32_t toks[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int wlen = 1;
        int mtp_wlen = 1;
        float* snap0 = nullptr;
        float* snap1 = nullptr;
        int snap_key = 0;
        uint8_t parity0 = 0;
        uint8_t parity1 = 0;
        float ema_acc = 0.65f;
        bool use_wlen3 = false;
        float suffix_ema = 0.50f;
        int suffix_miss_streak = 0;
        int suffix_cooldown = 0;
    };
    auto seq_has_image = [&](int s, int64_t row) noexcept -> bool {
        if (s == e0.bound_) return e0.image_at(row) != nullptr;
        for (const auto& im : e0.seqs_[size_t(s)].images) {
            if (row >= im.at && row < im.at + im.n) return true;
        }
        return false;
    };

    // Wave M10-F: Optional B=2 2-Step Speculative MTP (wlen in {2, 3}, 0 extra VRAM):
    //   HERD_MUSA_B2_WLEN3=0 (default OFF until S80 A/B confirms net win)
    //   HERD_MUSA_B2_WLEN3=1 (Per-Slot Adaptive EMA with hysteresis [0.52, 0.62])
    //   HERD_MUSA_B2_WLEN3=2 (Forced wlen=3 for direct A/B roofline measurement)
    // Reuses upstream contiguous snapshot arenas with ZERO extra cudaMalloc:
    //   S[0] -> e.snap_[0..w-2] (requires snap_places_ >= w-1), S[1] -> e.step_snap_[0..w-2] (opt_.batch + 1 >= w-1).
    static const int b2_wlen3_mode = [] {
        const char* v = std::getenv("HERD_MUSA_B2_WLEN3");
        if (!v || v[0] == '\0' || v[0] == '0') return 0;
        if (v[0] == '2') return 2;
        return 1;
    }();
    static const bool b2_split_draft_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SPLIT_DRAFT");
        return v && v[0] == '1';
    }();

    const bool b2_wlen3_ready =
        (b2_wlen3_mode > 0) && (N == 2) && !b2_split_draft_env &&
        (e0.opt_.window >= 3) && (e1->opt_.window >= 3) &&
        (e0.rec_n_ == 0 || (e0.snap_ && e0.snap_places_ >= 2 && e0.step_snap_ && e0.opt_.batch >= 1)) &&
        (e1->rec_n_ == 0 || (e1->snap_ && e1->snap_places_ >= 2 && e1->step_snap_ && e1->opt_.batch >= 1)) &&
        (e1->wlogits_rows_ >= 5) &&
        (e0.card_rows() >= 3 * e0.n_used_) && (e1->card_rows() >= 3 * e1->n_used_) &&
        sym_pp_can_take_pair(&e0, 3);

    // Wave CDM-13A: B=2 0-VRAM Hybrid Multi-Step Speculative Decode (GPU MTP 1-step + CPU SuffixDrafter, wlen=2..4).
    // Default ON whenever CLI --lookup > 0 and HERD_MUSA_B2_SUFFIX_MTP != "0"; strictly 0-overhead when --lookup 0.
    static const bool b2_suffix_mtp_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MTP");
        return !(v && v[0] == '0');
    }();
    static const int b2_suffix_max_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MAX");
        if (!v || v[0] == '\0') return 2;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v) return 2;
        return int(std::clamp<long>(parsed, 0, 2));
    }();
    static const int b2_suffix_min_match_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MIN_MATCH");
        if (!v || v[0] == '\0') return 6;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0') return 6;
        return int(std::clamp<long>(parsed, 3, 16));
    }();
    static const bool b2_suffix_gate_env = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_GATE");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_B2_SUFFIX_GATE='%s' "
                     "(expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    const int b2_lookup_val = musa_b2_cli_lookup_value();
    auto b2_window_capacity_ok = [&](int w) noexcept -> bool {
        if (w <= 2) return true;
        const int need_snaps = w - 1;
        return (e0.opt_.window >= w) && (e1->opt_.window >= w) &&
               (e0.rec_n_ == 0 || (e0.snap_ && e0.snap_places_ >= need_snaps &&
                                   e0.step_snap_ && (e0.opt_.batch + 1) >= need_snaps)) &&
               (e1->rec_n_ == 0 || (e1->snap_ && e1->snap_places_ >= need_snaps &&
                                    e1->step_snap_ && (e1->opt_.batch + 1) >= need_snaps)) &&
               (e0.wlogits_rows_ >= w) && (e1->wlogits_rows_ > w) &&
               (e0.card_rows() >= w * e0.n_used_) && (e1->card_rows() >= w * e1->n_used_) &&
               sym_pp_can_take_pair(&e0, w);
    };
    const int max_wlen = std::min(2 + b2_suffix_max_env, 4);
    int b2_suffix_max_extra = 0;
    if (b2_suffix_mtp_env && b2_suffix_max_env > 0 && b2_lookup_val > 0 &&
        (N == 2) && !b2_wlen3_ready && !b2_split_draft_env && !gm::sym_pp_gpu0_draft_enabled_by_env()) {
        for (int w = max_wlen; w >= 3; --w) {
            if (b2_window_capacity_ok(w)) {
                b2_suffix_max_extra = w - 2;
                break;
            }
        }
    }
    const bool b2_suffix_mtp_ready = (b2_suffix_max_extra > 0);

    // Wave X13-A: B=2 0-VRAM Hybrid Multi-Step Speculative Decode (wlen=4..8, MTP K=1..3 + Suffix continuation).
    // Strictly opt-in via HERD_MUSA_B2_HYBRID_MAX_WLEN=4..8 + HERD_MUSA_B2_MTP_STEPS=1|2|3 (0 impact when unset/0).
    // Zero extra cudaMalloc: automatically clamps max_wlen to engine snap_places_, step_snap_ (opt_.batch+1),
    // and wlogits_rows_ >= w + mtp_steps (--batch 2 clamps <= 4; --batch 8 --window 8 unlocks full wlen = 8).
    const int b2_hybrid_req_wlen = musa_b2_hybrid_max_wlen();
    const int b2_hybrid_mtp_steps = musa_b2_mtp_steps();
    int b2_hybrid_max_wlen = 0;
    if (b2_hybrid_req_wlen >= 4 && (N == 2) && !b2_split_draft_env && !gm::sym_pp_gpu0_draft_enabled_by_env()) {
        for (int w = b2_hybrid_req_wlen; w >= 3; --w) {
            if (b2_window_capacity_ok(w) && e1->wlogits_rows_ >= w + b2_hybrid_mtp_steps) {
                b2_hybrid_max_wlen = w;
                break;
            }
        }
    }
    const bool b2_hybrid_ready = (b2_hybrid_max_wlen >= 3);
    const int dr0_dst = b2_wlen3_ready
                            ? 3
                            : (b2_hybrid_ready
                                   ? b2_hybrid_max_wlen
                                   : (b2_suffix_mtp_ready ? (2 + b2_suffix_max_extra) : 2));
    constexpr int kDr1Dst = 4;
    const bool use_multi_snap = b2_wlen3_ready || b2_suffix_mtp_ready || b2_hybrid_ready;

    std::vector<TikMtpSlot> S(static_cast<size_t>(N));
    for (int idx = 0; idx < N; ++idx) {
        const int b = active_b[size_t(idx)];
        const int s = b + 1;
        if (s < 0 || s >= e0.sequences() || s >= e1->sequences()) return false;
        const int64_t p0 = (s == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(s)].pos;
        const int64_t p1 = (s == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(s)].pos;
        if (p0 != p1 || p0 + 2 > e0.opt_.max_context || p1 + 2 > e1->opt_.max_context ||
            seq_has_image(s, p0) || seq_has_image(s, p0 + 1)) {
            return false;
        }
        S[size_t(idx)].b = b;
        S[size_t(idx)].seq = s;
        if (b2_wlen3_ready || b2_suffix_mtp_ready || b2_hybrid_ready) {
            S[size_t(idx)].snap0 = (e0.rec_n_ > 0) ? ((idx == 0) ? e0.snap_ : e0.step_snap_) : nullptr;
            S[size_t(idx)].snap1 = (e1->rec_n_ > 0) ? ((idx == 0) ? e1->snap_ : e1->step_snap_) : nullptr;
            S[size_t(idx)].snap_key = 0x200 + idx;
            if (b2_wlen3_ready) {
                S[size_t(idx)].use_wlen3 = (b2_wlen3_mode >= 2) || (S[size_t(idx)].ema_acc >= 0.62f);
            }
        } else {
            S[size_t(idx)].snap0 = (e0.rec_n_ > 0) ? (e0.step_snap_ + size_t(s) * size_t(e0.rec_n_)) : nullptr;
            S[size_t(idx)].snap1 = (e1->rec_n_ > 0) ? (e1->step_snap_ + size_t(s) * size_t(e1->rec_n_)) : nullptr;
            S[size_t(idx)].snap_key = 0x100 + s;
        }
    }

    // Wave M2 (SAW4 hot_tail coherence Defect B): Before entering single-stream Graph capture/replay,
    // restore [pos & ~63, pos) from Cold SAW4 into hot_k/hot_v on both GPUs for any slot last updated by q4rows.
    if (herd_q4_hot_tail_prepare_single) {
        for (int idx = 0; idx < N; ++idx) {
            const int s = S[size_t(idx)].seq;
            const int64_t p0 = (s == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(s)].pos;
            const int64_t p1 = (s == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(s)].pos;
            herd_q4_hot_tail_prepare_single(&e0, s, p0);
            herd_q4_hot_tail_prepare_single(e1, s, p1);
        }
    }

    const bool prev_rec0 = std::exchange(e0.recorded_, false);
    const bool prev_rec1 = std::exchange(e1->recorded_, false);
    const int home0 = e0.bound_;
    const int home1 = e1->bound_;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaStream_t st0 = static_cast<cudaStream_t>(e0.st_);
    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    static const bool cdm_copy_overlap = [] {
        const char* v = std::getenv("HERD_MUSA_CDM_COPY_OVERLAP");
        return v && v[0] == '1';
    }();
    cudaEvent_t ev_dr = nullptr;
    cudaStream_t st1_copy = nullptr;
    cudaEvent_t ev_pre_copy1 = nullptr;
    cudaEvent_t ev_post_copy1 = nullptr;
    if (N == 2) {
        cudaSetDevice(1);
        if (cudaEventCreateWithFlags(&ev_dr, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            e0.recorded_ = e0.recorded_ || prev_rec0;
            e1->recorded_ = e1->recorded_ || prev_rec1;
            cudaSetDevice(prev_dev);
            return false;
        }
        if (cdm_copy_overlap) {
            if (cudaStreamCreateWithFlags(&st1_copy, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_pre_copy1, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_post_copy1, cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                if (ev_post_copy1) (void)cudaEventDestroy(ev_post_copy1);
                if (ev_pre_copy1) (void)cudaEventDestroy(ev_pre_copy1);
                if (st1_copy) (void)cudaStreamDestroy(st1_copy);
                st1_copy = nullptr; ev_pre_copy1 = nullptr; ev_post_copy1 = nullptr;
            }
        }
    }

    auto* q4_0_pp = dynamic_cast<strata::poly::Qwen4*>(&e0);
    auto* q4_1 = dynamic_cast<strata::poly::Qwen4*>(e1);
    const bool use_pingpong =
        musa_gdn_pingpong_enabled() && !use_multi_snap &&
        e0.rec_n_ > 0 && e1->rec_n_ > 0 &&
        q4_0_pp != nullptr && q4_1 != nullptr &&
        musa_leapquant_rec_pingpong_ready();

    struct CleanupGuard {
        strata::poly::Engine* e0p;
        strata::poly::Engine* e1p;
        int h0, h1, pdev;
        bool pr0, pr1;
        cudaEvent_t ev;
        cudaStream_t st1_cp;
        cudaEvent_t ev_pre_cp;
        cudaEvent_t ev_post_cp;
        std::vector<TikMtpSlot>* pp_slots;
        cudaStream_t st0_g;
        cudaStream_t st1_g;
        bool use_pp;
        ~CleanupGuard() {
            g_rec_state_banks = {};
            cudaSetDevice(1);
            if (use_pp && pp_slots && e1p->rec_n_ > 0) {
                bool did1 = false;
                for (auto& sl_p : *pp_slots) {
                    if (sl_p.parity1 && sl_p.snap1) {
                        (void)cudaMemcpyAsync(seq_state_ptr(e1p, sl_p.seq), sl_p.snap1,
                                              size_t(e1p->rec_n_) * sizeof(float),
                                              cudaMemcpyDeviceToDevice, st1_g);
                        sl_p.parity1 = 0;
                        did1 = true;
                    }
                }
                if (did1) (void)cudaStreamSynchronize(st1_g);
            }
            if (ev_post_cp) (void)cudaEventDestroy(ev_post_cp);
            if (ev_pre_cp) (void)cudaEventDestroy(ev_pre_cp);
            if (st1_cp) (void)cudaStreamDestroy(st1_cp);
            if (ev) (void)cudaEventDestroy(ev);
            try { e1p->hold(h1); } catch (...) {}
            cudaSetDevice(0);
            if (use_pp && pp_slots && e0p->rec_n_ > 0) {
                bool did0 = false;
                for (auto& sl_p : *pp_slots) {
                    if (sl_p.parity0 && sl_p.snap0) {
                        (void)cudaMemcpyAsync(seq_state_ptr(e0p, sl_p.seq), sl_p.snap0,
                                              size_t(e0p->rec_n_) * sizeof(float),
                                              cudaMemcpyDeviceToDevice, st0_g);
                        sl_p.parity0 = 0;
                        did0 = true;
                    }
                }
                if (did0) (void)cudaStreamSynchronize(st0_g);
            }
            try { e0p->hold(h0); } catch (...) {}
            e0p->recorded_ = e0p->recorded_ || pr0;
            e1p->recorded_ = e1p->recorded_ || pr1;
            cudaSetDevice(pdev);
        }
    } cg{&e0, e1, home0, home1, prev_dev, prev_rec0, prev_rec1, ev_dr, st1_copy, ev_pre_copy1, ev_post_copy1,
         &S, st0, st1, use_pingpong};
    size_t lds_b = 0;
    void* lds = imma_lookup_decode_scratch(e1, &lds_b);
    const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));

    // Wave CDM-11: Optional GPU0 blk.40 mini-engine (HERD_MUSA_B2_GPU0_DRAFT=1) overlapping wait_dr=1.64ms.
    // Strictly gated to N==2, non-wlen3, non-suffix_mtp, non-split_draft so GPU1 launches stage1(nxt) with 0 ms draft bubble
    // while GPU0 serializes keep_gpu0(cur) -> recv_hn -> e_dr0 DRW2/DRFT -> stage0(cur) via same-card events.
    Qwen4* q4_dr0 = (N == 2 && !b2_wlen3_ready && !b2_split_draft_env && !b2_suffix_mtp_ready && q4_1)
                        ? musa_gpu0_draft_lookup(&e0)
                        : nullptr;
    bool use_gpu0_draft = (q4_dr0 != nullptr && q4_dr0->st_ != nullptr &&
                           q4_dr0->d_picks_ != nullptr && q4_dr0->h_picks_ != nullptr &&
                           q4_dr0->wlogits_rows_ > dr0_dst);
    cudaStream_t st_dr0 = use_gpu0_draft ? static_cast<cudaStream_t>(q4_dr0->st_) : nullptr;
    cudaEvent_t ev_st0_done = nullptr;
    cudaEvent_t ev_dr0 = nullptr;
    int home_dr0 = use_gpu0_draft ? q4_dr0->bound_ : 0;
    int64_t dr0_pos_enter[2] = {0, 0};
    bool dr0_drw2_dirty[2] = {false, false};
    if (use_gpu0_draft) {
        cudaSetDevice(0);
        if (cudaEventCreateWithFlags(&ev_st0_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_dr0, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            if (ev_dr0) { (void)cudaEventDestroy(ev_dr0); ev_dr0 = nullptr; }
            if (ev_st0_done) { (void)cudaEventDestroy(ev_st0_done); ev_st0_done = nullptr; }
            use_gpu0_draft = false;
            q4_dr0 = nullptr;
            st_dr0 = nullptr;
        }
    }
    struct Dr0CleanupGuard {
        Qwen4* dr0p;
        int hdr0;
        cudaEvent_t ev0;
        cudaEvent_t evd;
        ~Dr0CleanupGuard() {
            cudaSetDevice(0);
            if (evd) (void)cudaEventDestroy(evd);
            if (ev0) (void)cudaEventDestroy(ev0);
            if (dr0p) {
                try { dr0p->hold(hdr0); } catch (...) {}
            }
        }
    } dr0_cg{q4_dr0, home_dr0, ev_st0_done, ev_dr0};

    // Wave M4-C / M6-D: Optional cooperative GPU0 O-22b split_lmhead during B=2 draft(cur).
    // Real 2x MTT S80 11-arm A/B proved split_draft loses -2.77..-6.51 tok/s (cross-GPU BAR2 sync
    // overhead > 0.23 ms saved) and lowers MTP accept rate; keep opt-in via HERD_MUSA_B2_SPLIT_DRAFT=1.
    int b2_split_b = 0;
    if (N == 2 && b2_split_draft_env && q4_1 &&
        gm::sym_split_lmhead_enabled_by_env() && !gm::sym_ep2_is_ready()) {
        const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
        const int total_dr_blocks = (dr + 63) / 64;
        const int split_b = total_dr_blocks / 2;
        if (out_u4 && out_u4->is_u3 && split_b >= 1 && total_dr_blocks > split_b &&
            gm::sym_lmhead_split_ensure(*out_u4)) {
            b2_split_b = split_b;
        }
    }

    auto can_guess_next = [&](const SymSlotLayout& sl, int64_t pos) noexcept -> bool {
        return sl.active && !sl.stop &&
               (sl.produced + 1 < sl.max_new) &&
               (static_cast<long long>(sl.held.size()) + 3 <= e0.max_context()) &&
               (pos + 2 <= e0.opt_.max_context) &&
               !e1->image_at(pos) && !e1->image_at(pos + 1);
    };

    auto pp0_snap = [&](int idx) noexcept -> float* {
        const auto& sl_p = S[size_t(idx)];
        return (use_pingpong && sl_p.parity0) ? e0.state_ : sl_p.snap0;
    };
    auto pp0_key = [&](int idx) noexcept -> int {
        const auto& sl_p = S[size_t(idx)];
        return (use_pingpong && sl_p.parity0) ? (sl_p.snap_key | 0x1000) : sl_p.snap_key;
    };
    auto arm_pp0 = [&](int idx) noexcept -> RecStateBanksGuard {
        const auto& sl_p = S[size_t(idx)];
        return RecStateBanksGuard(&e0, sl_p.snap0, e0.state_, use_pingpong && sl_p.parity0 != 0);
    };
    auto pp1_snap = [&](int idx) noexcept -> float* {
        const auto& sl_p = S[size_t(idx)];
        return (use_pingpong && sl_p.parity1) ? e1->state_ : sl_p.snap1;
    };
    auto pp1_key = [&](int idx) noexcept -> int {
        const auto& sl_p = S[size_t(idx)];
        return (use_pingpong && sl_p.parity1) ? (sl_p.snap_key | 0x1000) : sl_p.snap_key;
    };
    auto arm_pp1 = [&](int idx) noexcept -> RecStateBanksGuard {
        const auto& sl_p = S[size_t(idx)];
        return RecStateBanksGuard(e1, sl_p.snap1, e1->state_, use_pingpong && sl_p.parity1 != 0);
    };
    auto reconcile_pingpong_to_bank0 = [&] {
        if (!use_pingpong) return;
        bool any1 = false;
        for (int idx = 0; idx < N; ++idx) {
            auto& sl_p = S[size_t(idx)];
            if (sl_p.parity1 && e1->rec_n_ > 0 && sl_p.snap1) {
                if (!any1) {
                    bgen_check_cuda(cudaSetDevice(1), "select GPU1 for ping-pong reconcile");
                    any1 = true;
                }
                bgen_check_cuda(cudaMemcpyAsync(seq_state_ptr(e1, sl_p.seq), sl_p.snap1,
                                                size_t(e1->rec_n_) * sizeof(float),
                                                cudaMemcpyDeviceToDevice, st1),
                                "reconcile GPU1 ping-pong state to bank0");
                sl_p.parity1 = 0;
            }
        }
        bool any0 = false;
        for (int idx = 0; idx < N; ++idx) {
            auto& sl_p = S[size_t(idx)];
            if (sl_p.parity0 && e0.rec_n_ > 0 && sl_p.snap0) {
                if (!any0) {
                    bgen_check_cuda(cudaSetDevice(0), "select GPU0 for ping-pong reconcile");
                    any0 = true;
                }
                bgen_check_cuda(cudaMemcpyAsync(seq_state_ptr(&e0, sl_p.seq), sl_p.snap0,
                                                size_t(e0.rec_n_) * sizeof(float),
                                                cudaMemcpyDeviceToDevice, st0),
                                "reconcile GPU0 ping-pong state to bank0");
                sl_p.parity0 = 0;
            }
        }
    };

    namespace bp = gm::bgen_prof;
    bp::BgenBurstProfile prof(N == 2 ? "b2_g1" : "ring", N, bp::level(), bp::trace_enabled());
    auto stage0_with_profile = [&](auto&& launch) {
        const auto timing = prof.time(bp::Host::st0_enq);
        return prof.gpu(bp::Gpu::st0, launch);
    };
    auto stage1_with_profile = [&](int idx, int mailbox, auto&& launch) {
        auto pp1 = arm_pp1(idx);
        const auto* hits = prof.tracing() ? &sym_pp_tel().graph_hit[1] : nullptr;
        const auto before = hits ? hits->load(std::memory_order_relaxed) : 0;
        const bool ok = prof.gpu(bp::Gpu::st1, launch);
        if (ok && hits) {
            prof.trace_stage1(idx, mailbox, &S[size_t(idx)].wlen, 1,
                              hits->load(std::memory_order_relaxed) - before);
        }
        return ok;
    };
    auto wait_native_draft = [&] {
        const auto rc = prof.host(bp::Host::wait_dr, [&] { return cudaEventSynchronize(ev_dr); });
        bgen_check_cuda(rc, "wait for native draft pick");
    };
    auto finish_profile = [&] {
        reconcile_pingpong_to_bank0();
        bgen_check_cuda(cudaSetDevice(1), "select GPU1 for final commit");
        bgen_check_cuda(cudaStreamSynchronize(st1), "finish final GPU1 commit");
        bgen_check_cuda(cudaSetDevice(0), "select GPU0 for final commit");
        bgen_check_cuda(cudaStreamSynchronize(st0), "finish final GPU0 commit");
        prof.trace_event("final_drain_completed");
        prof.emit_summary();
    };

    auto can_guess_step2 = [&](const SymSlotLayout& sl, int64_t pos) noexcept -> bool {
        return can_guess_next(sl, pos) &&
               (sl.produced + 2 < sl.max_new) &&
               (static_cast<long long>(sl.held.size()) + 4 <= e0.max_context()) &&
               (pos + 3 <= e0.opt_.max_context) &&
               !e1->image_at(pos + 2);
    };

    auto launch_draft_slot_step = [&](int idx, int32_t tok, int step_i, int dst_off, int host_slot,
                                      cudaEvent_t ev_mark, int split_blocks = 0,
                                      bool* gpu0_armed = nullptr,
                                      bool need_own = false) -> bool {
        const SymSlotLayout& sl = slots[S[size_t(idx)].b];
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (step_i == 0) {
            if (!can_guess_next(sl, e1->pos_)) return false;
        } else {
            if (tok < 0 || !can_guess_step2(sl, e1->pos_)) return false;
        }
        e1->cover(e1->pos_ + step_i + 1);
        const bool submitted = prof.gpu(bp::Gpu::dr, [&] {
            const bool fused_ok = (q4_1 && sym_pp_draft_step_fused_argmax(
                q4_1, tok, step_i, e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,
                dst_off, host_slot, split_blocks, need_own));
            if (fused_ok) {
                if (gpu0_armed) *gpu0_armed = false;
            } else {
                if (gpu0_armed && *gpu0_armed) {
                    gm::sym_lmhead_abort_gpu0_wait(st1);
                    *gpu0_armed = false;
                }
                e1->draft_step(tok, step_i);
                if (!(lds && likeliest_rows_musa(e1->logits_, dr, 1, e1->d_picks_ + dst_off,
                                                 lds, imma_work_scratch_bytes(lds_b), e1->st_))) {
                    strata::poly::likeliest(e1->logits_, dr, e1->d_picks_ + dst_off, e1->st_);
                }
                bgen_check_cuda(cudaMemcpyAsync(e1->h_picks_ + dst_off, e1->d_picks_ + dst_off,
                                                sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1), "copy native draft pick");
            }
            return true;
        });
        if (submitted) prof.record_draft(bp::Draft::fallback);
        // Critical invariant (Wave M10-F): ONLY step_i == 0 commits exact hn_[0] at pos_;
        // step_i >= 1 uses approximate `own` residual, so NEVER clobber ahead_pos_/ahead_tok_!
        if (step_i == 0) {
            e1->ahead_pos_ = e1->pos_;
            e1->ahead_tok_ = tok;
        }
        if (ev_mark) bgen_check_cuda(cudaEventRecord(ev_mark, st1), "record native draft completion");
        return true;
    };

    auto launch_draft_slot = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark,
                                 int split_blocks = 0, bool* gpu0_armed = nullptr) -> bool {
        const SymSlotLayout& sl = slots[S[size_t(idx)].b];
        return launch_draft_slot_step(idx, sl.next, 0, dst_off, host_slot, ev_mark, split_blocks, gpu0_armed,
                                      /*need_own=*/false);
    };

    // Wave CDM-11 helpers for GPU0 blk.40 mini-engine e_dr0 (all GPU0 work serialized via same-card events).
    size_t lds_dr0_b = 0;
    void* lds_dr0 = use_gpu0_draft ? imma_lookup_decode_scratch(q4_dr0, &lds_dr0_b) : nullptr;
    auto launch_dr0_slot_step0 = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark) -> bool {
        const SymSlotLayout& sl = slots[S[size_t(idx)].b];
        cudaSetDevice(0);
        q4_dr0->hold(S[size_t(idx)].seq);
        if (!can_guess_next(sl, q4_dr0->pos_)) return false;
        q4_dr0->cover(q4_dr0->pos_ + 1);
        const bool fused_ok = sym_pp_draft_step_fused_argmax(
            q4_dr0, sl.next, /*i=*/0, q4_dr0->d_picks_ + dst_off, q4_dr0->h_picks_ + dst_off,
            dst_off, host_slot, /*split_blocks=*/0, /*need_own=*/false, /*at_slot_base=*/4);
        if (!fused_ok) {
            q4_dr0->draft_step(sl.next, 0);
            if (!(lds_dr0 && likeliest_rows_musa(q4_dr0->logits_, dr, 1, q4_dr0->d_picks_ + dst_off,
                                                 lds_dr0, imma_work_scratch_bytes(lds_dr0_b), q4_dr0->st_))) {
                strata::poly::likeliest(q4_dr0->logits_, dr, q4_dr0->d_picks_ + dst_off, q4_dr0->st_);
            }
            bgen_check_cuda(cudaMemcpyAsync(q4_dr0->h_picks_ + dst_off, q4_dr0->d_picks_ + dst_off,
                                            sizeof(*q4_dr0->h_picks_), cudaMemcpyDeviceToHost, st_dr0),
                            "copy GPU0 draft pick");
        }
        prof.record_draft(bp::Draft::fallback);
        q4_dr0->ahead_pos_ = q4_dr0->pos_;
        q4_dr0->ahead_tok_ = sl.next;
        if (ev_mark) bgen_check_cuda(cudaEventRecord(ev_mark, st_dr0), "record GPU0 draft completion");
        return true;
    };

    auto keep_dr0 = [&](int idx, int kept) {
        cudaSetDevice(0);
        q4_dr0->hold(S[size_t(idx)].seq);
        const int first = (q4_dr0->ahead_pos_ == q4_dr0->pos_ && S[size_t(idx)].toks[0] == q4_dr0->ahead_tok_) ? 1 : 0;
        q4_dr0->draft_rows(S[size_t(idx)].toks, first, kept);
        q4_dr0->pos_ += kept;
        q4_dr0->ahead_pos_ = -1;
        q4_dr0->win_ = 0;
        dr0_drw2_dirty[idx] = false;
    };

    auto keep_gpu1_main_only = [&](int idx, int kept) {
        const auto timing = prof.time(bp::Host::emit_keep);
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (kept < S[size_t(idx)].wlen) {
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                if (use_pingpong) {
                    S[size_t(idx)].parity1 ^= 1u;
                } else {
                    const float* snap_src = S[size_t(idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                    bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, st1), "restore GPU1 main snapshot");
                }
            }
            e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        e1->on_keep(e1->pos_, kept);
        e1->on_after_keep(e1->pos_ + kept);
        e1->pos_ += kept;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += kept;
        e1->win_ = 0;
    };

    auto keep_gpu0 = [&](int idx, int kept) {
        const auto timing = prof.time(bp::Host::emit_keep);
        cudaSetDevice(0);
        e0.hold(S[size_t(idx)].seq);
        if (kept < S[size_t(idx)].wlen) {
            if (e0.rec_n_ > 0 && S[size_t(idx)].snap0) {
                if (use_pingpong) {
                    S[size_t(idx)].parity0 ^= 1u;
                } else {
                    const float* snap_src = S[size_t(idx)].snap0 + size_t(kept - 1) * size_t(e0.rec_n_);
                    bgen_check_cuda(cudaMemcpyAsync(e0.state_, snap_src, size_t(e0.rec_n_) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, st0), "restore GPU0 snapshot");
                }
            }
            e0.on_keep_truncate(e0.pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        e0.on_keep(e0.pos_, kept);
        e0.on_after_keep(e0.pos_ + kept);
        e0.pos_ += kept;
        e0.ahead_pos_ = -1;
        e0.stats_.tokens += kept;
        e0.win_ = 0;
    };

    // Wave M10-R3a: Defer 13-layer main GDN state_ D2D restore past ev_dr on B=2 miss beats
    // (blk.40 draft never reads main 13-layer e1->state_; frees GPU0 ~80-120 us earlier, strict 0-ULP!).
    struct DeferredStateRestore {
        void* dst = nullptr;
        const void* src = nullptr;
        size_t bytes = 0;
    };

    auto keep_gpu1 = [&](int idx, int kept, DeferredStateRestore* defer_state = nullptr) {
        const auto timing = prof.time(bp::Host::emit_keep);
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (kept < S[size_t(idx)].wlen) {
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                const float* snap_src = S[size_t(idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                if (use_pingpong) {
                    S[size_t(idx)].parity1 ^= 1u;
                } else if (defer_state) {
                    defer_state->dst = e1->state_;
                    defer_state->src = snap_src;
                    defer_state->bytes = size_t(e1->rec_n_) * sizeof(float);
                } else {
                    bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, st1), "restore GPU1 snapshot");
                }
            }
            e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        if (e1->draft_) {
            const int first = (e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_) ? 1 : 0;
            e1->draft_rows(S[size_t(idx)].toks, first, kept);
        }
        e1->on_keep(e1->pos_, kept);
        e1->on_after_keep(e1->pos_ + kept);
        e1->pos_ += kept;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += kept;
        e1->win_ = 0;
    };

    // Wave CDM-13A + X13-A: Per-slot CPU SuffixDrafter history (strictly zero allocation/cost when disabled or --lookup 0).
    const bool b2_hybrid_suffix_on = b2_hybrid_ready && b2_suffix_mtp_env && (b2_lookup_val > 0);
    const bool b2_hist_on = b2_suffix_mtp_ready || b2_hybrid_suffix_on;
    std::array<std::optional<herd::batch_copy::History>, 2> b2_hist{};
    if (b2_hist_on) {
        const int min_match = std::max(b2_lookup_val, b2_suffix_min_match_env);
        const size_t ctx_lim = size_t(std::max<int64_t>(e0.max_context(), 64));
        for (int idx = 0; idx < 2; ++idx) {
            b2_hist[size_t(idx)].emplace(min_match, 64, ctx_lim);
            const auto& held = slots[S[size_t(idx)].b].held;
            if (!held.empty()) {
                b2_hist[size_t(idx)]->append(held.data(), held.size());
            }
        }
    }
    auto sync_suffix_hist = [&](int idx) {
        if (!b2_hist_on || idx < 0 || idx >= 2 || !b2_hist[size_t(idx)]) return;
        const auto& held = slots[S[size_t(idx)].b].held;
        auto& h = *b2_hist[size_t(idx)];
        if (h.size() > held.size()) h.reset();
        if (h.size() < held.size()) {
            h.append(held.data() + h.size(), held.size() - h.size());
        }
    };
    auto can_guess_k = [&](const SymSlotLayout& sl, int seq, int64_t pos, int k) noexcept -> bool {
        return sl.active && !sl.stop &&
               (sl.produced + k < sl.max_new) &&
               (static_cast<long long>(sl.held.size()) + k + 2 <= e0.max_context()) &&
               (pos + k + 1 <= e0.opt_.max_context) &&
               (pos + k + 1 <= e1->opt_.max_context) &&
               !seq_has_image(seq, pos + k);
    };
    auto extend_with_suffix = [&](int idx, int64_t pos_base, int32_t g_next) -> int {
        if (!b2_suffix_mtp_ready || idx < 0 || idx >= 2 || !b2_hist[size_t(idx)]) return 0;
        if (b2_suffix_gate_env && S[size_t(idx)].suffix_cooldown > 0) {
            --S[size_t(idx)].suffix_cooldown;
            return 0;
        }
        if (g_next < 0 || g_next >= e0.n_vocab_ || is_eos_fn(session, g_next)) return 0;
        const SymSlotLayout& sl_cur = slots[S[size_t(idx)].b];
        if (sl_cur.next < 0 || sl_cur.next >= e0.n_vocab_ || is_eos_fn(session, sl_cur.next)) return 0;
        const int seq = S[size_t(idx)].seq;
        int allow_extra = 0;
        for (int extra_i = 1; extra_i <= b2_suffix_max_extra; ++extra_i) {
            if (!can_guess_k(sl_cur, seq, pos_base, 1 + extra_i)) break;
            allow_extra = extra_i;
        }
        if (allow_extra <= 0) return 0;
        sync_suffix_hist(idx);
        const int32_t anchor[2] = {sl_cur.next, g_next};
        int32_t extra[2] = {0, 0};
        const int n_ext = b2_hist[size_t(idx)]->propose_after(anchor, 2, allow_extra, extra);
        int valid = 0;
        for (int j = 0; j < n_ext && j < allow_extra; ++j) {
            if (extra[j] < 0 || extra[j] >= e0.n_vocab_ || is_eos_fn(session, extra[j])) break;
            S[size_t(idx)].toks[2 + valid] = extra[j];
            ++valid;
        }
        return valid;
    };
    // Wave X13-A: Hybrid multi-step suffix continuation using the FULL uncommitted MTP tail toks[0..base_len-1].
    auto extend_with_suffix_hybrid = [&](int idx, int64_t pos_base, int base_len, int target_max_wlen) -> int {
        if (!b2_hybrid_suffix_on || idx < 0 || idx >= 2 || !b2_hist[size_t(idx)]) return 0;
        if (base_len < 2 || base_len >= target_max_wlen || target_max_wlen > 8) return 0;
        if (b2_suffix_gate_env && S[size_t(idx)].suffix_cooldown > 0) {
            --S[size_t(idx)].suffix_cooldown;
            return 0;
        }
        for (int i = 0; i < base_len; ++i) {
            const int32_t tk = S[size_t(idx)].toks[i];
            if (tk < 0 || tk >= e0.n_vocab_ || is_eos_fn(session, tk)) return 0;
        }
        const SymSlotLayout& sl_cur = slots[S[size_t(idx)].b];
        const int seq = S[size_t(idx)].seq;
        const int max_extra = std::min(6, target_max_wlen - base_len);
        int allow_extra = 0;
        for (int extra_i = 1; extra_i <= max_extra; ++extra_i) {
            if (!can_guess_k(sl_cur, seq, pos_base, (base_len - 1) + extra_i)) break;
            allow_extra = extra_i;
        }
        if (allow_extra <= 0) return 0;
        sync_suffix_hist(idx);
        int32_t extra[6] = {0, 0, 0, 0, 0, 0};
        const int n_ext = b2_hist[size_t(idx)]->propose_after(S[size_t(idx)].toks, base_len, allow_extra, extra);
        int valid = 0;
        for (int j = 0; j < n_ext && j < allow_extra; ++j) {
            if (extra[j] < 0 || extra[j] >= e0.n_vocab_ || is_eos_fn(session, extra[j])) break;
            S[size_t(idx)].toks[base_len + valid] = extra[j];
            ++valid;
        }
        return valid;
    };

    // Wave M5-A1 + M10-F + CDM-13A + X13-A: Split pure-memory token bookkeeping from stdout printf/fflush (up to wlen=8 tokens).
    struct PendingEmit {
        int b = 0;
        int n_toks = 0;
        int32_t toks[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const char* fin = nullptr;
        long long fin_produced = 0;
        double fin_ms = 0.0;
        bool flushed = true;
    };

    auto flush_emitted_tokens = [&](PendingEmit& pe) {
        if (pe.flushed) return;
        for (int i = 0; i < pe.n_toks; ++i) {
            std::printf("BT %d %d\n", pe.b, int(pe.toks[i]));
        }
        if (pe.fin) {
            std::printf("BDONE %d %lld %s %.1f\n", pe.b, pe.fin_produced, pe.fin, pe.fin_ms);
        }
        std::fflush(stdout);
        pe.flushed = true;
        prof.trace_event("stdout_flushed");
    };

    auto emit_mtp_slot = [&](int idx, int& out_kept, PendingEmit* deferred = nullptr) {
        const auto timing = prof.time(bp::Host::emit_keep);
        PendingEmit local_pe{};
        PendingEmit& pe = deferred ? *deferred : local_pe;
        auto& slot_st = S[size_t(idx)];
        SymSlotLayout& sl = slots[slot_st.b];
        pe = PendingEmit{};
        pe.b = slot_st.b;
        pe.flushed = false;
        auto record_one = [&](int32_t tok) -> bool {
            ++sl.produced;
            if (pe.n_toks < 8) pe.toks[pe.n_toks++] = tok;
            const char* fin = is_eos_fn(session, tok) ? "stop"
                              : sl.stop ? "cancel"
                              : sl.produced >= sl.max_new ? "length"
                              : static_cast<long long>(sl.held.size()) + 2 > e0.max_context() ? "length"
                              : nullptr;
            if (fin) {
                pe.fin = fin;
                pe.fin_produced = sl.produced;
                pe.fin_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - sl.t0)
                                .count();
                sl.active = false;
                return false;
            }
            return true;
        };

        sl.held.push_back(slot_st.toks[0]);
        out_kept = 1;
        int32_t t = e1->h_picks_[0].token;
        bool alive = record_one(t);
        for (int wi = 1; wi < slot_st.wlen; ++wi) {
            if (!alive || t != slot_st.toks[wi]) break;
            sl.held.push_back(t);
            out_kept = wi + 1;
            t = e1->h_picks_[wi].token;
            alive = record_one(t);
        }
        sl.next = t;
        sync_suffix_hist(idx);
        prof.record_window(slot_st.wlen, out_kept);
        prof.record_beat();
        // Wave CDM-13A + X13-A: Per-slot conditional suffix acceptance EMA + bounded cooldown gate.
        const int suf_base = b2_hybrid_ready ? std::max(2, slot_st.mtp_wlen) : 2;
        if ((b2_suffix_mtp_ready || b2_hybrid_suffix_on) && b2_suffix_gate_env && slot_st.wlen > suf_base) {
            const int suf_off = slot_st.wlen - suf_base;
            const int suf_acc = std::max(0, out_kept - suf_base);
            if (suf_acc > 0) {
                const float obs = float(suf_acc) / float(suf_off);
                slot_st.suffix_ema = std::max(0.70f, 0.65f * slot_st.suffix_ema + 0.35f * obs);
                slot_st.suffix_miss_streak = 0;
                slot_st.suffix_cooldown = 0;
            } else {
                slot_st.suffix_ema = 0.65f * slot_st.suffix_ema;
                ++slot_st.suffix_miss_streak;
                if (slot_st.suffix_miss_streak >= 2 || slot_st.suffix_ema < 0.35f) {
                    slot_st.suffix_cooldown = std::min(4 * slot_st.suffix_miss_streak, 8);
                }
            }
        }
        // Wave M10-F: Update per-slot single-step accept rate EMA with hysteresis [0.52, 0.62].
        if (b2_wlen3_ready && slot_st.wlen >= 2) {
            slot_st.ema_acc = 0.75f * slot_st.ema_acc + 0.25f * ((out_kept >= 2) ? 1.0f : 0.0f);
            if (slot_st.wlen >= 3 && out_kept >= 2) {
                slot_st.ema_acc = 0.75f * slot_st.ema_acc + 0.25f * ((out_kept >= 3) ? 1.0f : 0.0f);
            }
            if (b2_wlen3_mode >= 2) {
                slot_st.use_wlen3 = true;
            } else if (!slot_st.use_wlen3 && slot_st.ema_acc >= 0.62f) {
                slot_st.use_wlen3 = true;
            } else if (slot_st.use_wlen3 && slot_st.ema_acc < 0.52f) {
                slot_st.use_wlen3 = false;
            }
        }
        if (!deferred) flush_emitted_tokens(pe);
    };

    try {
        prof.init_gpu(st0, st1, 1);

        // Wave CDM-11: Entry sync e1 -> GPU0 e_dr0 for both active slots (blk.40 KV [0..pos) + hn_[0]).
        if (use_gpu0_draft) {
            bool sync_ok = true;
            for (int idx = 0; idx < N; ++idx) {
                cudaSetDevice(1);
                e1->hold(S[size_t(idx)].seq);
                dr0_pos_enter[idx] = e1->pos_;
                if (!sync_blk40_kv_and_hn(q4_1, q4_dr0, S[size_t(idx)].seq, 0, dr0_pos_enter[idx])) {
                    sync_ok = false;
                    break;
                }
            }
            if (!sync_ok) {
                use_gpu0_draft = false;
            }
        }

        // Prime: draft initial guesses for all N slots (on GPU0 e_dr0 when use_gpu0_draft, else GPU1).
        std::vector<uint8_t> dr_ok(size_t(N), 0);
        if (use_gpu0_draft) {
            try {
                cudaSetDevice(0);
                q4_dr0->end_read();
                bool any_dr = false;
                for (int idx = 0; idx < N; ++idx) {
                    dr_ok[size_t(idx)] = launch_dr0_slot_step0(idx, idx, idx & 1, nullptr) ? 1u : 0u;
                    any_dr = any_dr || (dr_ok[size_t(idx)] != 0u);
                }
                if (any_dr) bgen_check_cuda(cudaStreamSynchronize(st_dr0), "finish GPU0 draft prime");
                for (int idx = 0; idx < N; ++idx) {
                    const int32_t g = dr_ok[size_t(idx)] ? q4_dr0->h_picks_[idx].token : -1;
                    S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                    S[size_t(idx)].toks[1] = (g >= 0) ? g : 0;
                    S[size_t(idx)].wlen = (g >= 0) ? 2 : 1;
                }
            } catch (const std::exception& err) {
                std::fprintf(stderr,
                             "[herd-sym-pp] GPU0 draft prime failed (%s); falling back to GPU1 draft safely\n",
                             err.what());
                (void)cudaSetDevice(0);
                (void)cudaStreamSynchronize(st_dr0);
                (void)cudaGetLastError();
                use_gpu0_draft = false;
            }
        }
        if (!use_gpu0_draft) {
            cudaSetDevice(1);
            e1->end_read();
            const int prime_chunk = std::max(1, std::min(2, e1->wlogits_rows_));
            for (int base = 0; base < N; base += prime_chunk) {
                const int end = std::min(N, base + prime_chunk);
                bool any_dr = false;
                for (int idx = base; idx < end; ++idx) {
                    const int off = idx - base;
                    dr_ok[size_t(idx)] = launch_draft_slot(idx, off, off & 1, nullptr) ? 1u : 0u;
                    any_dr = any_dr || (dr_ok[size_t(idx)] != 0u);
                }
                if (any_dr) bgen_check_cuda(cudaStreamSynchronize(st1), "finish native draft prime");
                for (int idx = base; idx < end; ++idx) {
                    const int off = idx - base;
                    const int32_t g = dr_ok[size_t(idx)] ? e1->h_picks_[off].token : -1;
                    S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                    S[size_t(idx)].toks[1] = (g >= 0) ? g : 0;
                    S[size_t(idx)].toks[2] = 0;
                    S[size_t(idx)].toks[3] = 0;
                    int wlen = (g >= 0) ? 2 : 1;
                    S[size_t(idx)].mtp_wlen = wlen;
                    for (int wi = 2; wi < 8; ++wi) S[size_t(idx)].toks[wi] = 0;
                    if (g >= 0) {
                        const int s = S[size_t(idx)].seq;
                        const int64_t pos_base = (s == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(s)].pos;
                        if (b2_hybrid_suffix_on) {
                            wlen += extend_with_suffix_hybrid(idx, pos_base, 2, b2_hybrid_max_wlen);
                        } else if (b2_suffix_mtp_ready) {
                            wlen += extend_with_suffix(idx, pos_base, g);
                        }
                    }
                    S[size_t(idx)].wlen = wlen;
                }
            }
        }

        // Prime Beat 0: GPU0 runs S[0](mb=0) -> GPU1 runs S[0](mb=0) CONCURRENTLY with GPU0 running S[1](mb=1)!
        cudaSetDevice(0);
        e0.hold(S[0].seq);
        {
            auto pp0 = arm_pp0(0);
            if (!stage0_with_profile([&] {
                    return sym_pp_window_stage0(&e0, S[0].toks, S[0].wlen, nullptr, 0, -1, pp0_snap(0), pp0_key(0));
                })) {
                return false;
            }
        }
        cudaSetDevice(1);
        e1->hold(S[0].seq);
        if (!stage1_with_profile(0, 0, [&] {
                return sym_pp_window_stage1(e1, S[0].toks, S[0].wlen, /*picks=*/true, 0, 0, pp1_snap(0), pp1_key(0),
                                            /*split_lmhead=*/false,
                                            /*push_hn_slot=*/use_gpu0_draft ? 0 : -1,
                                            /*prev_hn_slot=*/-1);
            })) {
            // The first snapshot is after row 0. GPU0 cannot repeat this window.
            throw std::runtime_error("submit initial GPU1 verification after GPU0 window");
        }
        prof.trace_event("prime_submitted", 0);
        cudaSetDevice(0);
        e0.hold(S[1].seq);
        auto pp0_s1 = arm_pp0(1);
        const bool prime_s1_ok = stage0_with_profile([&] {
            return sym_pp_window_stage0(&e0, S[1].toks, S[1].wlen, nullptr, 1, 0, pp0_snap(1), pp0_key(1));
        });
        pp0_s1.disarm();
        if (!prime_s1_ok) {
            bgen_check_cuda(cudaSetDevice(1), "select first verification device");
            bgen_check_cuda(cudaStreamSynchronize(st1), "finish first GPU1 verification");
            prof.verification_complete(true, 0);
            int k0 = 1;
            emit_mtp_slot(0, k0);
            if (use_gpu0_draft) {
                keep_gpu1_main_only(0, k0);
                keep_gpu0(0, k0);
                bgen_check_cuda(cudaEventRecord(ev_st0_done, st0), "record prime early st0 done");
                gm::sym_pp_wait_hn_dma_done(0);
                cudaSetDevice(0);
                q4_dr0->hold(S[0].seq);
                bgen_check_cuda(cudaStreamWaitEvent(st_dr0, ev_st0_done, 0), "serialize prime early dr0");
                const size_t dh = size_t(q4_dr0->hc_dim_);
                if (!gm::sym_pp_recv_hn_on_gpu0_async(0, q4_dr0->hn_ + dh,
                                                      size_t(S[0].wlen) * dh * sizeof(float), st_dr0)) {
                    throw std::runtime_error("prime early recv_hn_on_gpu0 failed");
                }
                keep_dr0(0, k0);
                bgen_check_cuda(cudaStreamSynchronize(st_dr0), "drain prime early dr0");
                for (int idx = 0; idx < N; ++idx) {
                    cudaSetDevice(0);
                    q4_dr0->hold(S[size_t(idx)].seq);
                    const int64_t p_end = q4_dr0->pos_;
                    if (!sync_blk40_kv_and_hn(q4_dr0, q4_1, S[size_t(idx)].seq, dr0_pos_enter[idx], p_end)) {
                        throw std::runtime_error("prime early sync_blk40_kv_and_hn back to e1 failed");
                    }
                }
            } else {
                keep_gpu1(0, k0);
                keep_gpu0(0, k0);
            }
            finish_profile();
            return true;
        }

        int cur = 0;
        int nxt = 1;
        int mb_cur = 0;
        int mb_nxt = 1;
        int prev_draft_idx = -1; // For N >= 3: slot whose draft(h_picks_[2]) completes with st1 on the next beat
        int rounds_done = 0;
        const int max_beats = std::max(1, burst * N - 1);

        // Steady Cross-Step N-Slot Ring Tik-Tok + MTP Beats:
        // GPU1 runs [keep1(cur) + draft(cur) -> stage1(nxt, mb_nxt)] while GPU0 runs [keep0(cur) + stage0(nxt2, mb_cur)]!
        for (int beat = 0; beat < max_beats; ++beat) {
            const auto timing = prof.steady_beat();
            bgen_check_cuda(cudaSetDevice(1), "select verification device");
            const auto verified = prof.host(bp::Host::wait_st1, [&] { return cudaStreamSynchronize(st1); });
            bgen_check_cuda(verified, "finish GPU1 verification");
            prof.verification_complete(true, cur);

            // For N >= 3: draft(prev_draft_idx) ran on st1 BEFORE stage1(cur), so h_picks_[2] is 100% ready with 0 wait!
            if (N >= 3 && prev_draft_idx >= 0) {
                const int32_t g_prev = e1->h_picks_[2].token;
                S[size_t(prev_draft_idx)].toks[0] = slots[S[size_t(prev_draft_idx)].b].next;
                S[size_t(prev_draft_idx)].toks[1] = (g_prev >= 0) ? g_prev : 0;
                S[size_t(prev_draft_idx)].wlen = (g_prev >= 0) ? 2 : 1;
                prev_draft_idx = -1;
            }

            int kept_cur = 1;
            PendingEmit pending_emit{};
            emit_mtp_slot(cur, kept_cur, &pending_emit);
            struct PendingEmitFlushGuard {
                PendingEmit& pe;
                decltype(flush_emitted_tokens)& fn;
                ~PendingEmitFlushGuard() {
                    if (std::uncaught_exceptions() == 0) fn(pe);
                }
            } emit_guard{pending_emit, flush_emitted_tokens};

            const SymSlotLayout& sl_cur = slots[S[size_t(cur)].b];
            const int nxt2 = (nxt + 1) % N;

            if (N == 2 && use_gpu0_draft) {
                e1->hold(S[size_t(cur)].seq);
                const int64_t pos_old = e1->pos_;
                const int64_t pos_after = pos_old + kept_cur;
                const bool cur_alive = sl_cur.active && !sl_cur.stop &&
                                       (pos_after + 1 <= e1->opt_.max_context) && !e1->image_at(pos_after);
                const bool want_next_cur = (beat + 1 < max_beats) && cur_alive;

                // 1) GPU1 ZERO-BUBBLE FAST PATH: main-only keep(cur) + IMMEDIATELY launch stage1(nxt)!
                //    Zero blk.40 work on GPU1 -> GPU1 stays 100% saturated on trunk layers!
                keep_gpu1_main_only(cur, kept_cur);
                cudaSetDevice(1);
                e1->hold(S[size_t(nxt)].seq);
                const bool st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                    return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                /*picks=*/true, mb_nxt, 0, pp1_snap(nxt),
                                                pp1_key(nxt), /*split_lmhead=*/false,
                                                /*push_hn_slot=*/mb_nxt, /*prev_hn_slot=*/mb_cur);
                });

                // 2) GPU0 SAME-CARD SERIALIZED PIPELINE (overlapped 100% behind GPU1 stage1(nxt)!):
                //    keep_gpu0(cur) --ev_st0_done--> recv_hn(mb_cur) + e_dr0 DRW2/DRFT --ev_dr0--> stage0(cur)!
                keep_gpu0(cur, kept_cur);
                cudaSetDevice(0);
                bgen_check_cuda(cudaEventRecord(ev_st0_done, st0), "record GPU0 keep0 done");

                // Flush stdout & CPU-preload stage0 row0 while GPU1 stage1(nxt) and GPU0 keep0 are running.
                flush_emitted_tokens(pending_emit);
                const bool row0_preloaded =
                    want_next_cur ? sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur) : false;

                q4_dr0->hold(S[size_t(cur)].seq);
                bgen_check_cuda(cudaStreamWaitEvent(st_dr0, ev_st0_done, 0), "serialize GPU0 e_dr0 after keep0");
                const size_t dh = size_t(q4_dr0->hc_dim_);
                if (!gm::sym_pp_recv_hn_on_gpu0_async(mb_cur, q4_dr0->hn_ + dh,
                                                      size_t(S[size_t(cur)].wlen) * dh * sizeof(float), st_dr0)) {
                    throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: recv_hn_on_gpu0 failed");
                }
                dr0_drw2_dirty[cur] = false;

                bool drw2_ok = false;
                bool has_dr = false;
                int32_t g_next = -1;
                const bool try_drw2 = want_next_cur && kept_cur == 2 && S[size_t(cur)].wlen == 2 &&
                                      (q4_dr0->ahead_pos_ == pos_old) &&
                                      (S[size_t(cur)].toks[0] == q4_dr0->ahead_tok_) &&
                                      can_guess_next(sl_cur, pos_old + 2);
                if (try_drw2) {
                    drw2_ok = sym_pp_draft_rows1_step0_fused_argmax(
                        q4_dr0, S[size_t(cur)].toks[1], sl_cur.next,
                        q4_dr0->d_picks_ + dr0_dst, q4_dr0->h_picks_ + dr0_dst, dr0_dst, mb_cur,
                        /*split_blocks=*/0, /*need_own=*/false);
                    if (drw2_ok) {
                        prof.record_draft(bp::Draft::drw2);
                        q4_dr0->pos_ = pos_old + 2;
                        q4_dr0->ahead_pos_ = pos_old + 2;
                        q4_dr0->ahead_tok_ = sl_cur.next;
                        q4_dr0->win_ = 0;
                        dr0_drw2_dirty[cur] = true;
                        bgen_check_cuda(cudaEventRecord(ev_dr0, st_dr0), "record GPU0 DRW2 completion");
                        has_dr = true;
                    }
                }
                if (!drw2_ok) {
                    keep_dr0(cur, kept_cur);
                    if (want_next_cur) {
                        has_dr = launch_dr0_slot_step0(cur, dr0_dst, mb_cur, ev_dr0);
                    }
                    if (!has_dr) {
                        bgen_check_cuda(cudaEventRecord(ev_dr0, st_dr0), "record GPU0 keep_dr0 completion");
                    }
                }

                if (has_dr || want_next_cur) {
                    cudaSetDevice(0);
                    const auto rc = prof.host(bp::Host::wait_dr, [&] { return cudaEventSynchronize(ev_dr0); });
                    bgen_check_cuda(rc, "wait for GPU0 draft pick");
                    if (has_dr) {
                        g_next = q4_dr0->h_picks_[dr0_dst].token;
                    }
                }

                ++rounds_done;

                if (!st1_nxt_ok) {
                    cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
                    cudaSetDevice(0); (void)cudaStreamSynchronize(st_dr0);
                    cudaSetDevice(0); (void)cudaStreamSynchronize(st0);
                    throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: GPU1 stage1 failed (gpu0_draft)");
                }
                if (!want_next_cur) break;

                S[size_t(cur)].toks[0] = sl_cur.next;
                S[size_t(cur)].toks[1] = (g_next >= 0) ? g_next : 0;
                S[size_t(cur)].wlen = (g_next >= 0) ? 2 : 1;

                cudaSetDevice(0);
                e0.hold(S[size_t(cur)].seq);
                bgen_check_cuda(cudaStreamWaitEvent(st0, ev_dr0, 0), "serialize GPU0 stage0 after e_dr0");
                {
                    auto pp0 = arm_pp0(cur);
                    if (!stage0_with_profile([&] {
                            return sym_pp_window_stage0(&e0, S[size_t(cur)].toks, S[size_t(cur)].wlen, nullptr,
                                                        mb_cur, mb_nxt, pp0_snap(cur), pp0_key(cur),
                                                        row0_preloaded);
                        })) {
                        break; // Drain in-flight nxt cleanly below!
                    }
                }
                cur = nxt;
                nxt = nxt2;
                std::swap(mb_cur, mb_nxt);
            } else if (N == 2) {
                e1->hold(S[size_t(cur)].seq);
                const int64_t pos_old = e1->pos_;
                const int64_t pos_after = pos_old + kept_cur;
                const bool cur_alive = sl_cur.active && !sl_cur.stop &&
                                       (pos_after + 1 <= e1->opt_.max_context) && !e1->image_at(pos_after);
                const bool want_next_cur = (beat + 1 < max_beats) && cur_alive;

                // Wave M4-C + Wave M10-A (M10-P2P-1): When opt-in split-draft is armed (b2_split_b > 0),
                // keep_gpu0(cur) runs before GPU0 split-lmhead; in the default path (b2_split_b == 0),
                // enqueue GPU1 DRW2/draft + stage1(nxt) FIRST (zero host cudaSetDevice bubble on GPU1!),
                // then immediately enqueue keep_gpu0(cur) BEFORE ev_dr sync so it still overlaps st1!
                bool keep0_done = false;
                if (b2_split_b > 0) {
                    keep_gpu0(cur, kept_cur);
                    keep0_done = true;
                }

                struct B2LmHeadWaitGuard {
                    bool armed = false;
                    void* st1 = nullptr;
                    ~B2LmHeadWaitGuard() {
                        if (armed) gm::sym_lmhead_abort_gpu0_wait(st1);
                    }
                } wait_guard{false, st1};

                if (want_next_cur && b2_split_b > 0 && can_guess_next(sl_cur, pos_after)) {
                    wait_guard.armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, b2_split_b);
                }

                // Wave M6-B + Wave M10-F:
                //   - When want_wlen3_cur: run 2-step speculative draft (i=0 -> ev_dr -> g1 -> i=1 -> stage1(nxt) -> ev_dr -> g2)
                //     using disjoint pick slots dr0_dst=3, kDr1Dst=4 (stage1(nxt) owns [0..2]) and host_slot=mb_cur (stage1 owns mb_nxt).
                //   - Otherwise: keep the exact 0-overhead DRW2 / 1-step path (using dr0_dst = b2_wlen3_ready ? 3 : 2).
                bool drw2_ok = false;
                int drw2_kept = 0;
                bool st1_nxt_ok = true;
                bool row0_preloaded = false;
                int32_t g_next = -1;
                int32_t g_next2 = -1;
                int32_t g_next3 = -1;
                const bool want_hybrid_cur = b2_hybrid_ready && want_next_cur;
                const bool want_wlen3_cur = b2_wlen3_ready && want_next_cur &&
                                            S[size_t(cur)].use_wlen3 && can_guess_step2(sl_cur, pos_after);

                // Wave X41-D: Partial-truncation guard for DRW2* when kept_cur < S[cur].wlen (!use_pingpong).
                // blk.40 draft never reads main 13-layer GDN `e1->state_`, so we overlap `state_` D2D restore
                // on `st1_copy` with DRW2* and join before `stage1(nxt)`, plus call `on_keep_truncate` on commit.
                auto prepare_drw2_truncate = [&](int cur_idx, int kept,
                                                 DeferredStateRestore& defer_st1, bool& overlap_st1) {
                    defer_st1 = {};
                    overlap_st1 = false;
                    if (kept >= S[size_t(cur_idx)].wlen) return;
                    if (e1->rec_n_ > 0 && S[size_t(cur_idx)].snap1) {
                        defer_st1.dst = e1->state_;
                        defer_st1.src = S[size_t(cur_idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                        defer_st1.bytes = size_t(e1->rec_n_) * sizeof(float);
                        overlap_st1 = (st1_copy && ev_pre_copy1 && ev_post_copy1);
                        if (overlap_st1) {
                            cudaSetDevice(1);
                            bgen_check_cuda(cudaEventRecord(ev_pre_copy1, st1), "record pre-copy1 (DRW2 truncate)");
                        }
                    }
                };
                auto launch_drw2_truncate_async = [&](int cur_idx, int kept,
                                                      const DeferredStateRestore& defer_st1, bool overlap_st1) {
                    if (kept >= S[size_t(cur_idx)].wlen) return;
                    cudaSetDevice(1);
                    e1->on_keep_truncate(pos_old + kept, kept, S[size_t(cur_idx)].wlen);
                    if (overlap_st1 && defer_st1.bytes > 0) {
                        bgen_check_cuda(cudaStreamWaitEvent(st1_copy, ev_pre_copy1, 0), "wait pre-copy1 (DRW2 truncate)");
                        bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                        cudaMemcpyDeviceToDevice, st1_copy),
                                        "async GPU1 state restore (DRW2 truncate)");
                        bgen_check_cuda(cudaEventRecord(ev_post_copy1, st1_copy), "record post-copy1 (DRW2 truncate)");
                    }
                };
                auto join_drw2_truncate = [&](const DeferredStateRestore& defer_st1, bool overlap_st1) {
                    if (defer_st1.bytes == 0) return;
                    cudaSetDevice(1);
                    if (overlap_st1) {
                        bgen_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0),
                                        "join async GPU1 state restore (DRW2 truncate)");
                    } else {
                        bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                        cudaMemcpyDeviceToDevice, st1),
                                        "commit deferred GPU1 state (DRW2 truncate)");
                    }
                };

                if (want_hybrid_cur) {
                    // Wave X13-A: Dedicated B=2 Hybrid Multi-Step path (MTP K=1..3 + Suffix up to wlen=4..8).
                    // Strictly orthogonal to legacy !want_wlen3_cur and want_wlen3_cur paths.
                    if (wait_guard.armed) {
                        gm::sym_lmhead_abort_gpu0_wait(st1);
                        wait_guard.armed = false;
                    }
                    const int want_k =
                        (b2_hybrid_mtp_steps >= 3 && b2_hybrid_max_wlen >= 4 &&
                         can_guess_k(sl_cur, S[size_t(cur)].seq, pos_after, 3))
                            ? 3
                            : ((b2_hybrid_mtp_steps >= 2 && can_guess_step2(sl_cur, pos_after))
                                   ? 2
                                   : (can_guess_next(sl_cur, pos_after) ? 1 : 0));
                    const int hyb_dst_slot = b2_hybrid_max_wlen;
                    Likeliest* hyb_d0 = e1->d_picks_ + hyb_dst_slot;
                    Likeliest* hyb_h0 = e1->h_picks_ + hyb_dst_slot;

                    int fused_steps_ok = 0;
                    const bool try_hyb_drw2 =
                        (want_k >= 1) &&
                        ((kept_cur == 2 && (S[size_t(cur)].wlen == 2 || (!use_pingpong && S[size_t(cur)].wlen > 2))) ||
                         (kept_cur == 3 && want_k <= 2 &&
                          (S[size_t(cur)].wlen == 3 || (!use_pingpong && S[size_t(cur)].wlen > 3)))) &&
                        q4_1 && e1->draft_ && (e1->ahead_pos_ == pos_old) &&
                        (S[size_t(cur)].toks[0] == e1->ahead_tok_);
                    if (try_hyb_drw2) {
                        cudaSetDevice(1);
                        e1->hold(S[size_t(cur)].seq);
                        DeferredStateRestore drw2_defer_st1{};
                        bool drw2_overlap_st1 = false;
                        prepare_drw2_truncate(cur, kept_cur, drw2_defer_st1, drw2_overlap_st1);
                        if (kept_cur == 2) {
                            if (want_k == 3) {
                                drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_rows1_3step_dev_embed_argmax(
                                        q4_1, S[size_t(cur)].toks[1], sl_cur.next,
                                        hyb_d0, hyb_h0, hyb_dst_slot, mb_cur);
                                });
                                if (drw2_ok) fused_steps_ok = 3;
                            }
                            if (!drw2_ok && want_k >= 2) {
                                drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_rows1_2step_dev_embed_argmax(
                                        q4_1, S[size_t(cur)].toks[1], sl_cur.next,
                                        hyb_d0, hyb_h0, hyb_dst_slot, mb_cur);
                                });
                                if (drw2_ok) fused_steps_ok = 2;
                            }
                            if (!drw2_ok) {
                                drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_rows1_step0_fused_argmax(
                                        q4_1, S[size_t(cur)].toks[1], sl_cur.next,
                                        hyb_d0, hyb_h0, hyb_dst_slot, mb_cur, 0, /*need_own=*/false);
                                });
                                if (drw2_ok) fused_steps_ok = 1;
                            }
                        } else {
                            if (want_k >= 2) {
                                drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_rows2_2step_dev_embed_argmax(
                                        q4_1, S[size_t(cur)].toks[1], S[size_t(cur)].toks[2], sl_cur.next,
                                        hyb_d0, hyb_h0, hyb_dst_slot, mb_cur);
                                });
                                if (drw2_ok) fused_steps_ok = 2;
                            }
                            if (!drw2_ok) {
                                drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_rows2_step0_fused_argmax(
                                        q4_1, S[size_t(cur)].toks[1], S[size_t(cur)].toks[2], sl_cur.next,
                                        hyb_d0, hyb_h0, hyb_dst_slot, mb_cur, 0, /*need_own=*/false);
                                });
                                if (drw2_ok) fused_steps_ok = 1;
                            }
                        }
                        if (drw2_ok) {
                            drw2_kept = kept_cur;
                            prof.record_draft(bp::Draft::drw2);
                            launch_drw2_truncate_async(cur, kept_cur, drw2_defer_st1, drw2_overlap_st1);
                            e1->on_keep(pos_old, kept_cur);
                            e1->on_after_keep(pos_old + kept_cur);
                            e1->pos_ = pos_old + kept_cur;
                            // Critical invariant: ONLY step0 commits exact hn_[kept_cur] at pos_old+kept_cur; NEVER step1/2!
                            if (kept_cur == 2) {
                                e1->ahead_pos_ = pos_old + 2;
                            } else {
                                e1->ahead_pos_ = e1->pos_;
                            }
                            e1->ahead_tok_ = sl_cur.next;
                            e1->stats_.tokens += kept_cur;
                            e1->win_ = 0;
                            bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record hybrid DRW2/S2/S3 completion");
                            join_drw2_truncate(drw2_defer_st1, drw2_overlap_st1);
                        }
                    }

                    if (fused_steps_ok == 0) {
                        DeferredStateRestore defer_st1{};
                        keep_gpu1(cur, kept_cur, &defer_st1);
                        const bool overlap_st1 = (defer_st1.bytes > 0 && st1_copy && ev_pre_copy1 && ev_post_copy1);
                        if (overlap_st1) {
                            cudaSetDevice(1);
                            bgen_check_cuda(cudaEventRecord(ev_pre_copy1, st1), "record pre-copy1 (hybrid)");
                            bgen_check_cuda(cudaStreamWaitEvent(st1_copy, ev_pre_copy1, 0), "wait pre-copy1 (hybrid)");
                            bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                            cudaMemcpyDeviceToDevice, st1_copy),
                                            "async GPU1 state restore (hybrid)");
                            bgen_check_cuda(cudaEventRecord(ev_post_copy1, st1_copy), "record post-copy1 (hybrid)");
                        }
                        if (want_k >= 1 && q4_1) {
                            cudaSetDevice(1);
                            e1->hold(S[size_t(cur)].seq);
                            if (want_k == 3) {
                                const bool ok3 = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_3step_dev_embed_argmax(
                                        q4_1, sl_cur.next, hyb_d0, hyb_h0, hyb_dst_slot, mb_cur);
                                });
                                if (ok3) fused_steps_ok = 3;
                            }
                            if (fused_steps_ok == 0 && want_k >= 2) {
                                const bool ok2 = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_2step_dev_embed_argmax(
                                        q4_1, sl_cur.next, hyb_d0, hyb_h0, hyb_dst_slot, mb_cur);
                                });
                                if (ok2) fused_steps_ok = 2;
                            }
                            if (fused_steps_ok == 0) {
                                const bool ok1 = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_step_fused_argmax(
                                        q4_1, sl_cur.next, /*i=*/0, hyb_d0, hyb_h0, hyb_dst_slot, mb_cur,
                                        /*split_blocks=*/0, /*need_own=*/false);
                                });
                                if (ok1) fused_steps_ok = 1;
                            }
                            if (fused_steps_ok > 0) {
                                prof.record_draft(bp::Draft::fallback);
                                // Critical invariant: ONLY step0 commits exact hn_[0] at pos_after; NEVER set pos_after+1/2!
                                e1->ahead_pos_ = e1->pos_;
                                e1->ahead_tok_ = sl_cur.next;
                                bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record hybrid DRFT1/2/3 completion");
                            }
                        }
                        if (defer_st1.bytes > 0) {
                            cudaSetDevice(1);
                            if (overlap_st1) {
                                bgen_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0),
                                                "join async GPU1 state restore (hybrid)");
                            } else {
                                bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                                cudaMemcpyDeviceToDevice, st1),
                                                "commit deferred GPU1 state (hybrid)");
                            }
                        }
                    }

                    // Immediately enqueue stage1(nxt) behind ev_dr on GPU1 (zero GPU1 bubble!).
                    cudaSetDevice(1);
                    e1->hold(S[size_t(nxt)].seq);
                    st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                        return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                    /*picks=*/true, mb_nxt, 0, pp1_snap(nxt),
                                                    pp1_key(nxt));
                    });
                    if (!keep0_done) {
                        keep_gpu0(cur, kept_cur);
                        keep0_done = true;
                    }
                    flush_emitted_tokens(pending_emit);
                    if (fused_steps_ok > 0) {
                        row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
                        cudaSetDevice(1);
                        wait_native_draft();
                        g_next = hyb_h0[0].token;
                        if (fused_steps_ok >= 2) g_next2 = hyb_h0[1].token;
                        if (fused_steps_ok >= 3) g_next3 = hyb_h0[2].token;
                    }
                } else if (!want_wlen3_cur) {
                    bool has_dr = false;
                    const bool try_drw2 = want_next_cur && kept_cur == 2 &&
                                          (S[size_t(cur)].wlen == 2 || (!use_pingpong && S[size_t(cur)].wlen > 2)) &&
                                          q4_1 && e1->draft_ && (e1->ahead_pos_ == pos_old) &&
                                          (S[size_t(cur)].toks[0] == e1->ahead_tok_) &&
                                          can_guess_next(sl_cur, pos_old + 2);
                    const bool try_drw2_m2 = want_next_cur && kept_cur == 3 &&
                                             (S[size_t(cur)].wlen == 3 || (!use_pingpong && S[size_t(cur)].wlen > 3)) &&
                                             q4_1 && e1->draft_ && (e1->ahead_pos_ == pos_old) &&
                                             (S[size_t(cur)].toks[0] == e1->ahead_tok_) &&
                                             can_guess_next(sl_cur, pos_old + 3);
                    if (try_drw2) {
                        DeferredStateRestore drw2_defer_st1{};
                        bool drw2_overlap_st1 = false;
                        prepare_drw2_truncate(cur, 2, drw2_defer_st1, drw2_overlap_st1);
                        drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                            return sym_pp_draft_rows1_step0_fused_argmax(
                                q4_1, S[size_t(cur)].toks[1], sl_cur.next,
                                e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur,
                                wait_guard.armed ? b2_split_b : 0, /*need_own=*/false);
                        });
                        if (drw2_ok) {
                            drw2_kept = 2;
                            prof.record_draft(bp::Draft::drw2);
                            wait_guard.armed = false;
                            launch_drw2_truncate_async(cur, 2, drw2_defer_st1, drw2_overlap_st1);
                            e1->on_keep(pos_old, 2);
                            e1->on_after_keep(pos_old + 2);
                            e1->pos_ = pos_old + 2;
                            e1->ahead_pos_ = pos_old + 2;
                            e1->ahead_tok_ = sl_cur.next;
                            e1->stats_.tokens += 2;
                            e1->win_ = 0;
                            bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2 draft completion");
                            join_drw2_truncate(drw2_defer_st1, drw2_overlap_st1);
                            has_dr = true;
                        }
                    } else if (try_drw2_m2) {
                        DeferredStateRestore drw2_defer_st1{};
                        bool drw2_overlap_st1 = false;
                        prepare_drw2_truncate(cur, 3, drw2_defer_st1, drw2_overlap_st1);
                        drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                            return sym_pp_draft_rows2_step0_fused_argmax(
                                q4_1, S[size_t(cur)].toks[1], S[size_t(cur)].toks[2], sl_cur.next,
                                e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur,
                                wait_guard.armed ? b2_split_b : 0, /*need_own=*/false);
                        });
                        if (drw2_ok) {
                            drw2_kept = 3;
                            prof.record_draft(bp::Draft::drw2);
                            wait_guard.armed = false;
                            launch_drw2_truncate_async(cur, 3, drw2_defer_st1, drw2_overlap_st1);
                            e1->on_keep(pos_old, 3);
                            e1->on_after_keep(pos_old + 3);
                            e1->pos_ = pos_old + 3;
                            e1->ahead_pos_ = e1->pos_;
                            e1->ahead_tok_ = sl_cur.next;
                            e1->stats_.tokens += 3;
                            e1->win_ = 0;
                            bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2_M2_S1 draft completion");
                            join_drw2_truncate(drw2_defer_st1, drw2_overlap_st1);
                            has_dr = true;
                        }
                    }
                    if (!drw2_ok) {
                        DeferredStateRestore defer_st1{};
                        keep_gpu1(cur, kept_cur, &defer_st1);
                        const bool overlap_st1 = (defer_st1.bytes > 0 && st1_copy && ev_pre_copy1 && ev_post_copy1);
                        if (overlap_st1) {
                            // O-16 CDM Copy Engine || Compute heterogeneous overlap:
                            // Enqueue 13-layer GDN state_ D2D restore onto st1_copy in parallel with blk.40 draft!
                            cudaSetDevice(1);
                            bgen_check_cuda(cudaEventRecord(ev_pre_copy1, st1), "record pre-copy1");
                            bgen_check_cuda(cudaStreamWaitEvent(st1_copy, ev_pre_copy1, 0), "wait pre-copy1");
                            bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                            cudaMemcpyDeviceToDevice, st1_copy), "async GPU1 state restore");
                            bgen_check_cuda(cudaEventRecord(ev_post_copy1, st1_copy), "record post-copy1");
                        }
                        // Write draft(cur) into disjoint pick slot dr0_dst (stage1(nxt) writes [0..1] or [0..2])!
                        has_dr = want_next_cur
                                     ? launch_draft_slot(cur, dr0_dst, mb_cur, ev_dr,
                                                         wait_guard.armed ? b2_split_b : 0,
                                                         &wait_guard.armed)
                                     : false;
                        // Unconditionally join deferred 13-layer GDN state_ restore on st1 AFTER ev_dr
                        // (before stage1(nxt) and even if want_next_cur == false -> 0 race, 0 lost rollback!).
                        if (defer_st1.bytes > 0) {
                            cudaSetDevice(1);
                            if (overlap_st1) {
                                bgen_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0), "join async GPU1 state restore");
                            } else {
                                bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                                cudaMemcpyDeviceToDevice, st1), "commit deferred GPU1 state");
                            }
                        }
                    }
                    if (wait_guard.armed) {
                        gm::sym_lmhead_abort_gpu0_wait(st1);
                        wait_guard.armed = false;
                    }

                    // Immediately enqueue stage1(nxt) onto GPU1 behind ev_dr (0 wait for GPU1!)
                    cudaSetDevice(1);
                    e1->hold(S[size_t(nxt)].seq);
                    st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                        return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                    /*picks=*/true, mb_nxt, 0, pp1_snap(nxt),
                                                    pp1_key(nxt));
                    });

                    // Default path (b2_split_b == 0): enqueue keep_gpu0(cur) now while GPU1 runs DRW2+stage1(nxt),
                    // strictly BEFORE ev_dr sync and next stage0(cur)!
                    if (!keep0_done) {
                        keep_gpu0(cur, kept_cur);
                        keep0_done = true;
                    }

                    // Wave M5-A1: Flush stdout BT/BDONE lines AFTER GPU1 keep1+draft+stage1(nxt) are in-flight!
                    flush_emitted_tokens(pending_emit);

                    // Wave M6-B: Preload cur's row-0 CPU embedding into pinned h_r0[mb_cur] + h_at[0][mb_cur][0..1]
                    // while waiting for ev_dr (pure CPU, NO H2D, NO e0.cover, 0 race with st0/dma_st[0]!).
                    if (want_next_cur && has_dr) {
                        row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
                    }

                    // Only wait on ev_dr (~0.6-0.8 ms keep1 + split draft), NEVER on stage1(nxt) (~10 ms)!
                    if (has_dr) {
                        cudaSetDevice(1);
                        wait_native_draft();
                        g_next = e1->h_picks_[dr0_dst].token;
                    }
                } else {
                    if (wait_guard.armed) {
                        gm::sym_lmhead_abort_gpu0_wait(st1);
                        wait_guard.armed = false;
                    }
                    // Wave X3-C + Wave X41-D: Zero-host-sync 2-step single Graph (DRW2S2 / DRW2_M2 / DRFT2).
                    // Enqueues stage1(nxt) BEFORE ev_dr sync (0 GPU1 bubble, 1x 16 B D2H, 1x wait_native_draft)!
                    bool fused_2step_ok = false;
                    const bool try_drw2s2 =
                        (dr0_dst + 1 == kDr1Dst) &&
                        ((kept_cur == 2 && (S[size_t(cur)].wlen == 2 || (!use_pingpong && S[size_t(cur)].wlen > 2))) ||
                         (kept_cur == 3 && (S[size_t(cur)].wlen == 3 || (!use_pingpong && S[size_t(cur)].wlen > 3)))) &&
                        q4_1 && e1->draft_ && (e1->ahead_pos_ == pos_old) &&
                        (S[size_t(cur)].toks[0] == e1->ahead_tok_);
                    if (try_drw2s2) {
                        cudaSetDevice(1);
                        e1->hold(S[size_t(cur)].seq);
                        DeferredStateRestore drw2_defer_st1{};
                        bool drw2_overlap_st1 = false;
                        prepare_drw2_truncate(cur, kept_cur, drw2_defer_st1, drw2_overlap_st1);
                        if (kept_cur == 2) {
                            drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                return sym_pp_draft_rows1_2step_dev_embed_argmax(
                                    q4_1, S[size_t(cur)].toks[1], sl_cur.next,
                                    e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur);
                            });
                        } else {
                            drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                return sym_pp_draft_rows2_2step_dev_embed_argmax(
                                    q4_1, S[size_t(cur)].toks[1], S[size_t(cur)].toks[2], sl_cur.next,
                                    e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur);
                            });
                        }
                        if (drw2_ok) {
                            drw2_kept = kept_cur;
                            prof.record_draft(bp::Draft::drw2);
                            launch_drw2_truncate_async(cur, kept_cur, drw2_defer_st1, drw2_overlap_st1);
                            e1->on_keep(pos_old, kept_cur);
                            e1->on_after_keep(pos_old + kept_cur);
                            e1->pos_ = pos_old + kept_cur;
                            // Critical invariant: ONLY step0 commits exact hn_[kept_cur] at pos_old+kept_cur; NEVER step1!
                            if (kept_cur == 2) {
                                e1->ahead_pos_ = pos_old + 2;
                            } else {
                                e1->ahead_pos_ = e1->pos_;
                            }
                            e1->ahead_tok_ = sl_cur.next;
                            e1->stats_.tokens += kept_cur;
                            e1->win_ = 0;
                            bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2S2 draft completion");
                            join_drw2_truncate(drw2_defer_st1, drw2_overlap_st1);
                            fused_2step_ok = true;
                        }
                    }

                    if (!fused_2step_ok) {
                        DeferredStateRestore defer_st1{};
                        keep_gpu1(cur, kept_cur, &defer_st1);
                        const bool overlap_st1 = (defer_st1.bytes > 0 && st1_copy && ev_pre_copy1 && ev_post_copy1);
                        if (overlap_st1) {
                            cudaSetDevice(1);
                            bgen_check_cuda(cudaEventRecord(ev_pre_copy1, st1), "record pre-copy1 (DRFT2)");
                            bgen_check_cuda(cudaStreamWaitEvent(st1_copy, ev_pre_copy1, 0), "wait pre-copy1 (DRFT2)");
                            bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                            cudaMemcpyDeviceToDevice, st1_copy),
                                            "async GPU1 state restore (DRFT2)");
                            bgen_check_cuda(cudaEventRecord(ev_post_copy1, st1_copy), "record post-copy1 (DRFT2)");
                        }
                        if (dr0_dst + 1 == kDr1Dst && q4_1) {
                            cudaSetDevice(1);
                            e1->hold(S[size_t(cur)].seq);
                            fused_2step_ok = prof.gpu(bp::Gpu::dr, [&] {
                                return sym_pp_draft_2step_dev_embed_argmax(
                                    q4_1, sl_cur.next, e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst,
                                    dr0_dst, mb_cur);
                            });
                            if (fused_2step_ok) {
                                prof.record_draft(bp::Draft::fallback);
                                // Critical invariant: ONLY step0 commits exact hn_[0] at pos_after; NEVER set pos_after+1!
                                e1->ahead_pos_ = e1->pos_;
                                e1->ahead_tok_ = sl_cur.next;
                                bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record DRFT2 draft completion");
                            }
                        }
                        if (defer_st1.bytes > 0) {
                            cudaSetDevice(1);
                            if (overlap_st1) {
                                bgen_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0),
                                                "join async GPU1 state restore (DRFT2)");
                            } else {
                                bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                                cudaMemcpyDeviceToDevice, st1),
                                                "commit deferred GPU1 state (DRFT2)");
                            }
                        }
                    }

                    if (fused_2step_ok) {
                        // Immediately enqueue stage1(nxt) behind ev_dr on GPU1 (zero GPU1 bubble!).
                        cudaSetDevice(1);
                        e1->hold(S[size_t(nxt)].seq);
                        st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                            return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                        /*picks=*/true, mb_nxt, 0, pp1_snap(nxt),
                                                        pp1_key(nxt));
                        });
                        if (!keep0_done) {
                            keep_gpu0(cur, kept_cur);
                            keep0_done = true;
                        }
                        flush_emitted_tokens(pending_emit);
                        row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
                        cudaSetDevice(1);
                        wait_native_draft();
                        g_next = e1->h_picks_[dr0_dst].token;
                        g_next2 = e1->h_picks_[kDr1Dst].token;
                    } else {
                        // Fail-closed fallback: original 2-sync host-staged 2-step path.
                        const bool has_dr0 = launch_draft_slot_step(
                            cur, sl_cur.next, /*step_i=*/0, dr0_dst, mb_cur, ev_dr,
                            /*split_blocks=*/0, /*gpu0_armed=*/nullptr, /*need_own=*/true);
                        if (!keep0_done) {
                            keep_gpu0(cur, kept_cur);
                            keep0_done = true;
                        }
                        flush_emitted_tokens(pending_emit);
                        if (has_dr0) {
                            row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
                            cudaSetDevice(1);
                            wait_native_draft();
                            g_next = e1->h_picks_[dr0_dst].token;
                        }
                        const bool has_dr1 = (g_next >= 0) && launch_draft_slot_step(
                            cur, g_next, /*step_i=*/1, kDr1Dst, mb_cur, ev_dr,
                            /*split_blocks=*/0, /*gpu0_armed=*/nullptr, /*need_own=*/false);
                        cudaSetDevice(1);
                        e1->hold(S[size_t(nxt)].seq);
                        st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                            return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                        /*picks=*/true, mb_nxt, 0, pp1_snap(nxt),
                                                        pp1_key(nxt));
                        });
                        if (has_dr1) {
                            cudaSetDevice(1);
                            wait_native_draft();
                            g_next2 = e1->h_picks_[kDr1Dst].token;
                        }
                    }
                }

                ++rounds_done;

                if (!st1_nxt_ok) {
                    if (drw2_ok && drw2_kept > 0 && q4_1) {
                        // Restore external hn_[0] invariant before synchronizing/throwing after DRW2.
                        cudaSetDevice(1);
                        e1->hold(S[size_t(cur)].seq);
                        if (drw2_kept == 2) {
                            copy2(e1->hn_ + 2u * size_t(q4_1->hc_dim_), e1->hn_, q4_1->hc_dim_,
                                  nullptr, nullptr, 0, st1);
                        } else {
                            copy2(e1->hn_ + size_t(drw2_kept) * size_t(q4_1->hc_dim_), e1->hn_, q4_1->hc_dim_,
                                  nullptr, nullptr, 0, st1);
                        }
                    }
                    cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
                    cudaSetDevice(0); (void)cudaStreamSynchronize(st0);
                    throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: GPU1 stage1 failed");
                }
                if (!want_next_cur) break;

                for (int wi = 0; wi < 8; ++wi) S[size_t(cur)].toks[wi] = 0;
                S[size_t(cur)].toks[0] = sl_cur.next;
                S[size_t(cur)].toks[1] = (g_next >= 0) ? g_next : 0;
                S[size_t(cur)].toks[2] = (g_next >= 0 && g_next2 >= 0) ? g_next2 : 0;
                S[size_t(cur)].toks[3] = (g_next >= 0 && g_next2 >= 0 && g_next3 >= 0) ? g_next3 : 0;
                int next_wlen = 1;
                if (g_next >= 0) {
                    next_wlen = 2;
                    if (g_next2 >= 0) {
                        next_wlen = 3;
                        if (g_next3 >= 0) next_wlen = 4;
                    }
                }
                S[size_t(cur)].mtp_wlen = next_wlen;
                if (b2_hybrid_suffix_on && next_wlen >= 2 && next_wlen < b2_hybrid_max_wlen) {
                    next_wlen += extend_with_suffix_hybrid(cur, pos_after, next_wlen, b2_hybrid_max_wlen);
                } else if (b2_suffix_mtp_ready && g_next >= 0 && g_next2 < 0) {
                    next_wlen += extend_with_suffix(cur, pos_after, g_next);
                }
                S[size_t(cur)].wlen = next_wlen;

                cudaSetDevice(0);
                e0.hold(S[size_t(cur)].seq);
                {
                    auto pp0 = arm_pp0(cur);
                    if (!stage0_with_profile([&] {
                            return sym_pp_window_stage0(&e0, S[size_t(cur)].toks, S[size_t(cur)].wlen, nullptr,
                                                        mb_cur, mb_nxt, pp0_snap(cur), pp0_key(cur),
                                                        row0_preloaded);
                        })) {
                        pp0.disarm();
                        if (drw2_ok && drw2_kept > 0 && q4_1) {
                            // Restore external hn_[0] invariant if exiting early after DRW2 skipped copy2(hn_+kept*dh -> hn_).
                            cudaSetDevice(1);
                            e1->hold(S[size_t(cur)].seq);
                            if (drw2_kept == 2) {
                                copy2(e1->hn_ + 2u * size_t(q4_1->hc_dim_), e1->hn_, q4_1->hc_dim_,
                                      nullptr, nullptr, 0, st1);
                            } else {
                                copy2(e1->hn_ + size_t(drw2_kept) * size_t(q4_1->hc_dim_), e1->hn_, q4_1->hc_dim_,
                                      nullptr, nullptr, 0, st1);
                            }
                        }
                        break; // Drain in-flight nxt cleanly below!
                    }
                }
                cur = nxt;
                nxt = nxt2;
                std::swap(mb_cur, mb_nxt);
            } else {
                // N >= 3 Ring: launch draft(cur) without ev_dr (collected at top of next beat after st1 sync!),
                // enqueue stage1(nxt, mb_nxt), and immediately launch stage0(nxt2, mb_cur) on GPU0 with ZERO draft stall!
                keep_gpu1(cur, kept_cur);
                const bool cur_alive = sl_cur.active && !sl_cur.stop &&
                                       (e1->pos_ + 1 <= e1->opt_.max_context) && !e1->image_at(e1->pos_);
                const bool want_continue = (beat + 1 < max_beats) && cur_alive;
                if (want_continue) {
                    if (launch_draft_slot(cur, 2, mb_cur, nullptr)) {
                        prev_draft_idx = cur;
                    } else {
                        S[size_t(cur)].toks[0] = sl_cur.next;
                        S[size_t(cur)].toks[1] = 0;
                        S[size_t(cur)].wlen = 1;
                    }
                }

                cudaSetDevice(1);
                e1->hold(S[size_t(nxt)].seq);
                const bool st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                    return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                /*picks=*/true, mb_nxt, 0, pp1_snap(nxt),
                                                pp1_key(nxt));
                });

                keep_gpu0(cur, kept_cur);
                ++rounds_done;

                if (!st1_nxt_ok) {
                    cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
                    cudaSetDevice(0); (void)cudaStreamSynchronize(st0);
                    throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: GPU1 stage1 failed");
                }
                const SymSlotLayout& sl_nxt2 = slots[S[size_t(nxt2)].b];
                if (!want_continue || !sl_nxt2.active || sl_nxt2.stop) break;

                cudaSetDevice(0);
                e0.hold(S[size_t(nxt2)].seq);
                {
                    auto pp0 = arm_pp0(nxt2);
                    if (e0.pos_ + S[size_t(nxt2)].wlen > e0.opt_.max_context || !stage0_with_profile([&] {
                            return sym_pp_window_stage0(&e0, S[size_t(nxt2)].toks, S[size_t(nxt2)].wlen, nullptr,
                                                        mb_cur, mb_nxt, pp0_snap(nxt2), pp0_key(nxt2));
                        })) {
                        break; // Drain in-flight nxt cleanly below!
                    }
                }
                cur = nxt;
                nxt = nxt2;
                std::swap(mb_cur, mb_nxt);
            }
        }

        // Finish the in-flight validation before the final keep on both GPUs.
        bgen_check_cuda(cudaSetDevice(1), "select final verification device");
        bgen_check_cuda(cudaStreamSynchronize(st1), "finish final GPU1 verification");
        prof.verification_complete(true, nxt);
        int kept_nxt = 1;
        emit_mtp_slot(nxt, kept_nxt);
        if (use_gpu0_draft) {
            keep_gpu1_main_only(nxt, kept_nxt);
            cudaSetDevice(0);
            bgen_check_cuda(cudaStreamWaitEvent(st0, ev_dr0, 0), "serialize final GPU0 keep0 after e_dr0");
            keep_gpu0(nxt, kept_nxt);
            cudaSetDevice(0);
            bgen_check_cuda(cudaEventRecord(ev_st0_done, st0), "record final GPU0 keep0 done");
            // Strictly consume the final in-flight GPU1->GPU0 hn DMA on mb_nxt so tx/rx seq stay conserved!
            gm::sym_pp_wait_hn_dma_done(mb_nxt);
            cudaSetDevice(0);
            q4_dr0->hold(S[size_t(nxt)].seq);
            bgen_check_cuda(cudaStreamWaitEvent(st_dr0, ev_st0_done, 0), "serialize final GPU0 dr0");
            const size_t dh = size_t(q4_dr0->hc_dim_);
            if (!gm::sym_pp_recv_hn_on_gpu0_async(mb_nxt, q4_dr0->hn_ + dh,
                                                  size_t(S[size_t(nxt)].wlen) * dh * sizeof(float), st_dr0)) {
                throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: final recv_hn_on_gpu0 failed");
            }
            keep_dr0(nxt, kept_nxt);
            // Restore external hn_[0] invariant for any slot whose last beat ran DRW2 (skipped copy2).
            for (int idx = 0; idx < N; ++idx) {
                if (dr0_drw2_dirty[idx]) {
                    q4_dr0->hold(S[size_t(idx)].seq);
                    copy2(q4_dr0->hn_ + 2u * dh, q4_dr0->hn_, int(dh), nullptr, nullptr, 0, st_dr0);
                    dr0_drw2_dirty[idx] = false;
                }
            }
            bgen_check_cuda(cudaStreamSynchronize(st_dr0), "finish final GPU0 e_dr0 drain");
            // Sync blk.40 KV delta [dr0_pos_enter[idx], pos_after) + hn_[0] + ahead_pos/tok back to e1.
            for (int idx = 0; idx < N; ++idx) {
                cudaSetDevice(0);
                q4_dr0->hold(S[size_t(idx)].seq);
                const int64_t p_end = q4_dr0->pos_;
                if (!sync_blk40_kv_and_hn(q4_dr0, q4_1, S[size_t(idx)].seq, dr0_pos_enter[idx], p_end)) {
                    throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: final sync_blk40_kv_and_hn to e1 failed");
                }
            }
        } else {
            keep_gpu1(nxt, kept_nxt);
            keep_gpu0(nxt, kept_nxt);
        }
        finish_profile();
        sym_pp_tel().bgen_beats.fetch_add(uint64_t(rounds_done + 1), std::memory_order_relaxed);
        return true;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "[herd-sym-pp] native MTP cannot continue: %s\n", err.what());
        std::abort();
    } catch (...) {
        std::fprintf(stderr, "[herd-sym-pp] native MTP cannot continue after unknown exception\n");
        std::abort();
    }
}
} // namespace

// Continuous Cross-Token Interleaved Tik-Tok Pipeline for BGEN (2+ concurrent streams):
//   - Under Plan A (PP=20/20, sym_ep2 OFF): splits active slots into Group 0 and Group 1.
//     Every steady beat runs GPU1 on Group[inflight] L20..39 + 8B likeliest_rows CONCURRENTLY
//     with GPU0 on Group[1-inflight] L0..19 + 2-Engine Direct DMA D2D -> ~97% dual-S80 utilization!
//   - Under Plan B (PP-Dense 20/20 + Sym 128+128 EP=2): runs full-batch stage0 -> DMA -> stage1
//     with 8B likeliest_rows picks (both GPUs already cooperate 4+4 on every MoE layer with zero
//     same-card dual-compute-stream contention).
//   - Always drains cleanly so e0 & e1 remain 100% position-synchronized upon return.
// Wave CDM-10B: Symmetric TP+EP=2 BGEN driver (NoDraft full-batch & --batch-mtp full-M=4 verify + m=2 parallel draft).
bool sym_tp2_bgen_step_pair(strata::poly::Engine& e0, void* session,
                            SymSlotLayout* slots, const std::vector<int>& active_b,
                            bool (*is_eos_fn)(const void*, int32_t)) {
    strata::poly::Engine* e1 = e0.next_.get();
    if (!e1 || active_b.empty()) return false;

    const bool prof_on = [] {
        const char* v = std::getenv("HERD_MUSA_BGEN_PROF");
        return v && v[0] == '1';
    }();
    const bool use_mtp = e0.opt_.batch_mtp && e0.draft_ && e1->draft_ &&
                         e0.step_snap_ && e1->step_snap_ &&
                         (active_b.size() >= 1 && active_b.size() <= 4);

    const int home0 = e0.bound_, home1 = e1->bound_;
    struct RestoreBoth {
        Engine* a; Engine* b; int ha; int hb;
        ~RestoreBoth() {
            if (a && a->bound_ != ha) { cudaSetDevice(0); try { a->hold(ha); } catch (...) {} }
            if (b && b->bound_ != hb) { cudaSetDevice(1); try { b->hold(hb); } catch (...) {} }
            cudaSetDevice(0);
        }
    } rb{&e0, e1, home0, home1};

    if (!use_mtp) {
        // Full-batch symmetric NoDraft (e.g., B=2 runs m=2 in ONE dual-GPU 40L Graph pass!).
        int beats = 0;
        double sum_us = 0.0;
        std::vector<int> cur_b = active_b;
        while (!cur_b.empty()) {
            const int m = int(cur_b.size());
            if (m > 8) return false;
            int seqs[8]{};
            int32_t toks[8]{};
            for (int i = 0; i < m; ++i) {
                seqs[i] = cur_b[size_t(i)] + 1;
                toks[i] = slots[cur_b[size_t(i)]].next;
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (!sym_tp2_run_rows_pair(&e0, e1, seqs, toks, m, nullptr,
                                       /*want_picks=*/true, /*want_logits=*/true,
                                       /*save_hn_eval=*/false, /*allow_graph=*/true)) {
                return false;
            }
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            const auto t1 = std::chrono::steady_clock::now();
            if (beats > 0) {
                sum_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            }
            ++beats;

            std::vector<int> next_b;
            next_b.reserve(cur_b.size());
            for (int i = 0; i < m; ++i) {
                const int b = cur_b[size_t(i)];
                SymSlotLayout& sl = slots[b];
                sl.held.push_back(sl.next);
                const int32_t tok = e1->h_picks_[i].token;
                ++sl.produced;
                sl.next = tok;
                std::printf("BT %d %d\n", b, int(tok));
                const char* fin = is_eos_fn(session, tok) ? "stop"
                                  : sl.stop ? "cancel"
                                  : sl.produced >= sl.max_new ? "length"
                                  : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                                  : nullptr;
                if (fin) {
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - sl.t0)
                                          .count();
                    std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                    sl.active = false;
                } else {
                    next_b.push_back(b);
                }
            }
            std::fflush(stdout);
            if (next_b.size() != cur_b.size()) break;
            cur_b = std::move(next_b);
        }
        if (prof_on && beats > 1) {
            std::fprintf(stderr,
                         "[herd-bgen-prof] mode=sym_tp2_nodraft slots=%zu beats=%d host_us(beat=%.3f)\n",
                         active_b.size(), beats, sum_us / double(beats - 1));
        }
        return true;
    }

    // Symmetric TP+EP=2 --batch-mtp: m-batched parallel blk.40 draft + full M=2*m parallel 40L verify!
    int beats = 0;
    int offered = 0, accepted = 0;
    double us_draft = 0.0, us_verify = 0.0, us_commit = 0.0;
    std::vector<int> cur_b = active_b;
    const size_t dh = size_t(e0.draft_h_floats());

    while (!cur_b.empty()) {
        const int m = int(cur_b.size());
        int seqs[4]{};
        int32_t anchors[4]{};
        bool all_room = true;
        for (int i = 0; i < m; ++i) {
            const int b = cur_b[size_t(i)];
            const SymSlotLayout& sl = slots[b];
            seqs[i] = b + 1;
            anchors[i] = sl.next;
            if ((long long)sl.held.size() + 3 > e0.max_context() || sl.produced + 1 >= sl.max_new) {
                all_room = false;
            }
        }
        if (!all_room) {
            // Single non-speculative tail beat when near length/context cap.
            if (!sym_tp2_run_rows_pair(&e0, e1, seqs, anchors, m, nullptr,
                                       true, true, false, true)) {
                return false;
            }
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            for (int i = 0; i < m; ++i) {
                const int b = cur_b[size_t(i)];
                SymSlotLayout& sl = slots[b];
                sl.held.push_back(sl.next);
                const int32_t tok = e1->h_picks_[i].token;
                ++sl.produced;
                sl.next = tok;
                std::printf("BT %d %d\n", b, int(tok));
                const char* fin = is_eos_fn(session, tok) ? "stop"
                                  : sl.stop ? "cancel"
                                  : sl.produced >= sl.max_new ? "length"
                                  : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                                  : nullptr;
                if (fin) {
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - sl.t0)
                                          .count();
                    std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                    sl.active = false;
                }
            }
            std::fflush(stdout);
            break;
        }

        const auto t_d0 = std::chrono::steady_clock::now();
        int32_t guesses[4] = {-1, -1, -1, -1};
        if (!sym_tp2_draft_batch_pair(&e0, e1, seqs, anchors, m, guesses, true)) {
            return false;
        }
        const auto t_d1 = std::chrono::steady_clock::now();

        int v_seqs[8]{};
        int32_t v_toks[8]{};
        int v_snap[8]{};
        int64_t v_at[8]{};
        for (int i = 0; i < m; ++i) {
            v_seqs[2 * i] = seqs[i];
            v_seqs[2 * i + 1] = seqs[i];
            v_toks[2 * i] = anchors[i];
            v_toks[2 * i + 1] = guesses[i];
            v_snap[2 * i] = i;
            v_snap[2 * i + 1] = -1;
        }
        if (!sym_tp2_run_rows_pair(&e0, e1, v_seqs, v_toks, 2 * m, v_snap,
                                   /*want_picks=*/true, /*want_logits=*/true,
                                   /*save_hn_eval=*/false, /*allow_graph=*/true, v_at)) {
            return false;
        }
        cudaSetDevice(1);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
        const auto t_v1 = std::chrono::steady_clock::now();

        std::vector<int> next_b;
        next_b.reserve(cur_b.size());
        for (int i = 0; i < m; ++i) {
            const int b = cur_b[size_t(i)];
            SymSlotLayout& sl = slots[b];
            const int32_t p0 = e1->h_picks_[2 * i].token;
            const int32_t p1 = e1->h_picks_[2 * i + 1].token;
            ++offered;
            const bool p0_ends = is_eos_fn(session, p0) || sl.stop || (sl.produced + 1 >= sl.max_new) ||
                                 ((long long)sl.held.size() + 3 > e0.max_context());
            const bool hit = (!p0_ends && p0 == guesses[i]);
            const int kept = hit ? 2 : 1;
            if (hit) ++accepted;

            // Emit p0 (and p1 on hit)
            sl.held.push_back(anchors[i]);
            ++sl.produced;
            std::printf("BT %d %d\n", b, int(p0));
            const char* fin = is_eos_fn(session, p0) ? "stop"
                              : sl.stop ? "cancel"
                              : sl.produced >= sl.max_new ? "length"
                              : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                              : nullptr;
            if (hit) {
                sl.held.push_back(guesses[i]);
                ++sl.produced;
                sl.next = p1;
                std::printf("BT %d %d\n", b, int(p1));
                fin = is_eos_fn(session, p1) ? "stop"
                      : sl.stop ? "cancel"
                      : sl.produced >= sl.max_new ? "length"
                      : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                      : nullptr;
            } else {
                sl.next = p0;
            }
            if (fin) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - sl.t0)
                                      .count();
                std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                sl.active = false;
            } else {
                next_b.push_back(b);
            }

            // Commit/rollback recurrent state, hn_, QSA hot_tail, and blk.40 KV symmetrically on BOTH GPUs.
            const int64_t p_start = v_at[2 * i];
            const int32_t pair_toks[2] = {anchors[i], guesses[i]};
            auto commit_one = [&](Engine* eng) {
                cudaSetDevice(eng->device_);
                cudaStream_t st = static_cast<cudaStream_t>(eng->st_);
                eng->hold(seqs[i]);
                if (kept == 1) {
                    if (eng->rec_n_ > 0 && eng->step_snap_) {
                        (void)cudaMemcpyAsync(eng->state_, eng->step_snap_ + size_t(i) * eng->rec_n_,
                                              eng->rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    }
                    (void)cudaMemcpyAsync(eng->hn_, eng->r_ + size_t(2 * i) * dh,
                                          dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    eng->on_keep_truncate(p_start + 1, 1, 2);
                    eng->pos_ = p_start;
                    eng->on_keep(p_start, 1);
                    eng->on_after_keep(p_start + 1);
                    eng->pos_ = p_start + 1;
                    eng->ahead_pos_ = -1;
                } else {
                    // Stage both window residual rows [2*i, 2*i+1] to hn_ + dh so draft_rows(first=1, n=2)
                    // appends guesses[i] into blk.40 KV at (p_start + 1) and promotes row 1 residual to hn_!
                    (void)cudaMemcpyAsync(eng->hn_ + dh, eng->r_ + size_t(2 * i) * dh,
                                          2u * dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    eng->pos_ = p_start;
                    eng->draft_rows(pair_toks, /*first=*/1, /*n=*/2);
                    eng->on_keep(p_start, 2);
                    eng->on_after_keep(p_start + 2);
                    eng->pos_ = p_start + 2;
                    eng->ahead_pos_ = -1;
                }
            };
            if (kept == 2) {
                // Parallel blk.40 KV append across both GPUs (0 BAR2 sync needed, purely local QSA K/V!).
                gm::sym_tp2_run_parallel_with_gpu1([&]() { commit_one(&e0); },
                                                   [&]() { commit_one(e1); });
            } else {
                commit_one(&e0);
                commit_one(e1);
            }
        }
        std::fflush(stdout);

        const auto t_c1 = std::chrono::steady_clock::now();
        if (beats > 0) {
            us_draft += std::chrono::duration<double, std::micro>(t_d1 - t_d0).count();
            us_verify += std::chrono::duration<double, std::micro>(t_v1 - t_d1).count();
            us_commit += std::chrono::duration<double, std::micro>(t_c1 - t_v1).count();
        }
        ++beats;
        if (next_b.size() != cur_b.size()) break;
        cur_b = std::move(next_b);
    }

    if (prof_on && beats > 1) {
        const double denom = double(beats - 1);
        const double acc_pct = offered > 0 ? (100.0 * double(accepted) / double(offered)) : 0.0;
        std::fprintf(stderr,
                     "[herd-bgen-prof] mode=sym_tp2_mtp slots=%zu beats=%d offered=%d accepted=%d acc_pct=%.3f "
                     "host_us(draft=%.3f verify=%.3f commit=%.3f beat=%.3f)\n",
                     active_b.size(), beats, offered, accepted, acc_pct,
                     us_draft / denom, us_verify / denom, us_commit / denom,
                     (us_draft + us_verify + us_commit) / denom);
    }
    return true;
}

bool musa_sym_pp_bgen_step(strata::poly::Engine& e0, void* session,
                           const void* slots_vec, int slot_count,
                           bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    if (const char* dbg = std::getenv("HERD_DEBUG"); dbg && std::strcmp(dbg, "1") == 0) {
        static std::atomic<int> seen{0};
        if (seen.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "[herd-sym-pp] ENTER musa_sym_pp_bgen_step(slots=%d, e0=%p)\n", slot_count, (void*)&e0);
        }
    }
    const bool is_sym_tp2 = sym_tp2_can_take_pair(&e0, slot_count);
    if (!slots_vec || !is_eos_fn || slot_count < 1 || (!is_sym_tp2 && !sym_pp_can_take_pair(&e0, slot_count))) {
        return false;
    }

    const auto* vec_ptrs = static_cast<const std::byte* const*>(slots_vec);
    auto* begin = const_cast<std::byte*>(vec_ptrs[0]);
    auto* end = const_cast<std::byte*>(vec_ptrs[1]);
    if (reinterpret_cast<std::uintptr_t>(end) - reinterpret_cast<std::uintptr_t>(begin) !=
        size_t(slot_count) * sizeof(SymSlotLayout)) {
        return false;
    }
    auto* slots = reinterpret_cast<SymSlotLayout*>(begin);

    std::vector<int> active_b;
    active_b.reserve(size_t(slot_count));
    for (int b = 0; b < slot_count; ++b) {
        if (!slots[b].active) continue;
        if (!sym_slot_greedy(slots[b])) return false; // non-greedy falls back cleanly to upstream sampler
        active_b.push_back(b);
    }
    if (active_b.empty()) return false;
    if (is_sym_tp2) {
        try {
            return sym_tp2_bgen_step_pair(e0, session, slots, active_b, is_eos_fn);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[herd-sym-tp2] bgen_step exception: %s\n", ex.what());
            return false;
        }
    }
    if (e0.steps_guesses()) {
        return musa_sym_pp_bgen_mtp_tiktok(e0, session, slots, active_b, is_eos_fn);
    }

    strata::poly::Engine* e1 = e0.next_.get();
    const auto emit_group = [&](const std::vector<int>& group_b) -> bool {
        bool all_alive = true;
        for (size_t i = 0; i < group_b.size(); ++i) {
            const int b = group_b[i];
            SymSlotLayout& sl = slots[b];
            sl.held.push_back(sl.next);
            const int32_t tok = e1->h_picks_[i].token;
            ++sl.produced;
            sl.next = tok;
            std::printf("BT %d %d\n", b, int(tok));
            const char* fin = is_eos_fn(session, tok) ? "stop"
                              : sl.stop ? "cancel"
                              : sl.produced >= sl.max_new ? "length"
                              : (long long)sl.held.size() + 2 > e0.max_context() ? "length"
                              : nullptr;
            if (fin) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - sl.t0)
                                      .count();
                std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                sl.active = false;
                all_alive = false;
            }
        }
        std::fflush(stdout);
        return all_alive;
    };

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    try {
        // Plan B (sym_ep2 ON) or single active slot or burst == 0:
        // Run single full-batch beat with Whole-Pass Graphs + Direct DMA D2D + 8B GPU picks!
        const int burst = sym_tiktok_burst();
        if (active_b.size() < 2 || sym_ep2_is_ready() || burst <= 0) {
            const int n = int(active_b.size());
            std::vector<int> seqs(static_cast<size_t>(n));
            std::vector<int32_t> feed(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                seqs[size_t(i)] = active_b[size_t(i)] + 1;
                feed[size_t(i)] = slots[active_b[size_t(i)]].next;
            }
            if (n == 1) {
                if (herd_q4_hot_tail_prepare_single) {
                    herd_q4_hot_tail_prepare_single(&e0, seqs[0], -1);
                    herd_q4_hot_tail_prepare_single(e1, seqs[0], -1);
                }
            } else if (herd_q4_hot_tail_prepare_batch) {
                herd_q4_hot_tail_prepare_batch(&e0, seqs.data(), n);
            }
            if (!sym_pp_launch_stage0(&e0, seqs.data(), feed.data(), n, 0, -1, true)) {
                cudaSetDevice(prev_dev);
                return false;
            }
            if (sym_ep2_is_ready()) {
                cudaSetDevice(0);
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0.st_));
                sym_ep2_sync_peer(1);
            }
            if (!sym_pp_launch_stage1(e1, seqs.data(), feed.data(), n, 0, /*picks=*/true, false, true)) {
                cudaSetDevice(prev_dev);
                return false;
            }
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            if (sym_ep2_is_ready()) sym_ep2_sync_peer(0);
            cudaSetDevice(0);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0.st_));
            cudaSetDevice(prev_dev);
            (void)emit_group(active_b);
            return true;
        }

        // Plan A Continuous Cross-Token Interleaved Tik-Tok Pipeline (B >= 2):
        // Partition active slots into Group 0 (Tik) and Group 1 (Tok).
        const size_t mid = active_b.size() / 2;
        std::vector<int> grp[2];
        grp[0].assign(active_b.begin(), active_b.begin() + ptrdiff_t(mid));
        grp[1].assign(active_b.begin() + ptrdiff_t(mid), active_b.end());

        auto fill_batch = [&](int g, std::vector<int>& seqs, std::vector<int32_t>& feed) {
            const size_t m = grp[g].size();
            seqs.resize(m);
            feed.resize(m);
            for (size_t i = 0; i < m; ++i) {
                seqs[i] = grp[g][i] + 1;
                feed[i] = slots[grp[g][i]].next;
            }
        };

        std::vector<int> seqs0, seqs1;
        std::vector<int32_t> feed0, feed1;

        // Wave M8-D (Bug A2): Sync QSA hot-tail per Tik-Tok group before launching beats
        // (1-seq groups use q4attn hot-tail -> prepare_single; >=2-seq groups use q4rows cold -> prepare_batch).
        for (int g = 0; g < 2; ++g) {
            fill_batch(g, seqs0, feed0);
            if (seqs0.size() == 1) {
                if (herd_q4_hot_tail_prepare_single) {
                    herd_q4_hot_tail_prepare_single(&e0, seqs0[0], -1);
                    herd_q4_hot_tail_prepare_single(e1, seqs0[0], -1);
                }
            } else if (!seqs0.empty() && herd_q4_hot_tail_prepare_batch) {
                herd_q4_hot_tail_prepare_batch(&e0, seqs0.data(), int(seqs0.size()));
            }
        }

        // Prime Beat 0: launch Group 0 on GPU0 -> Direct DMA D2D to GPU1 inbox1[0]
        fill_batch(0, seqs0, feed0);
        if (!sym_pp_launch_stage0(&e0, seqs0.data(), feed0.data(), int(seqs0.size()), 0, -1, true)) {
            cudaSetDevice(prev_dev);
            return false;
        }

        int inflight = 0; // Group currently landed/in-flight to GPU1 inbox1[inflight]
        int prev_dma_slot = 0;
        int rounds_done = 0;
        const int max_beats = std::max(1, burst * 2 - 1);

        // Steady-state Tik-Tok beats:
        // GPU1 runs Group[inflight] L20..39 + 8B picks CONCURRENTLY with GPU0 running Group[other] L0..19 + DMA!
        for (int beat = 0; beat < max_beats; ++beat) {
            const int cur_g1 = inflight;
            const int cur_g0 = 1 - inflight;
            fill_batch(cur_g1, seqs1, feed1);
            fill_batch(cur_g0, seqs0, feed0);

            // Launch GPU1 first, then immediately launch GPU0 (single host thread, 0 sync between them -> 100% parallel!)
            if (!sym_pp_launch_stage1(e1, seqs1.data(), feed1.data(), int(seqs1.size()), cur_g1, /*picks=*/true, false, true)) {
                cudaSetDevice(prev_dev);
                return false;
            }
            if (!sym_pp_launch_stage0(&e0, seqs0.data(), feed0.data(), int(seqs0.size()), cur_g0, prev_dma_slot, true)) {
                cudaSetDevice(1);
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
                cudaSetDevice(prev_dev);
                return false;
            }
            prev_dma_slot = cur_g0;

            // Harvest GPU1's 8B picks for Group[cur_g1] while GPU0 finishes Group[cur_g0] in parallel!
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            const bool g1_all_alive = emit_group(grp[cur_g1]);
            inflight = cur_g0;
            ++rounds_done;

            if (!g1_all_alive) break; // Any slot finished -> drain final in-flight group cleanly!
            // Also check if next beat's Group[cur_g1] (which just produced) still has all slots active
            bool next_g0_ok = true;
            for (int b : grp[cur_g1]) {
                if (!slots[b].active || slots[b].stop) next_g0_ok = false;
            }
            if (!next_g0_ok) break;
        }

        // Drain Beat: finish the single in-flight group on GPU1 so e0 & e1 end 100% synchronized!
        fill_batch(inflight, seqs1, feed1);
        if (sym_pp_launch_stage1(e1, seqs1.data(), feed1.data(), int(seqs1.size()), inflight, /*picks=*/true, false, true)) {
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            (void)emit_group(grp[inflight]);
        }
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0.st_));
        cudaSetDevice(prev_dev);
        sym_pp_tel().bgen_beats.fetch_add(uint64_t(rounds_done + 1), std::memory_order_relaxed);
        return true;
    } catch (const std::exception& err) {
        cudaSetDevice(prev_dev);
        std::fprintf(stderr, "[herd-sym-pp] bgen Tik-Tok fallback after error: %s\n", err.what());
        return false;
    }
}

} // namespace herd::grouped_moe

// Wave L2A (#4): Zero-coupling C export queried via dlsym(RTLD_DEFAULT, ...) by leapquant-v3
// so GDN raw-FP16 kernels skip dead wo_q8 quantization ONLY when b.wo is actually repacked as U4!
extern "C" __attribute__((visibility("default"))) bool herd_imma_has_u4_dense(const void* ptr) noexcept {
    const auto* u4 = ptr ? herd::grouped_moe::imma_lookup_u4_dense(ptr) : nullptr;
    return u4 != nullptr && !u4->is_u3;
}

extern "C" void herd_musa_sym_cleanup_all() noexcept __attribute__((weak));
extern "C" void herd_musa_free_prefill_scratches(int dev) noexcept __attribute__((weak));

// Wave L5 (Mystery 2 fix): Safe MUSA Engine pre-destructor sequence invoked before ~Engine():
//   1. Tear down sym_pp P2P allocations while both Engines are still alive (before next_.reset());
//   2. Synchronize streams and destroy ALL GraphExecs BEFORE ~Engine() calls cudaFree(dev_allocs_),
//      eliminating mtgpu 5.2.0 BO reference retention on GPU1 e1->dense_ (720 / 772 MiB leak!);
//   3. Reclaim grouped-moe per-Engine static GPU allocations (g_draft_slots);
//   4. Optionally suppress ~Engine() cudaStreamDestroy(st_) on P2P-touched streams to avoid
//      mtgpu 5.2.0 / libmusart glibc `corrupted double-linked list` SIGABRT on process exit.
extern "C" __attribute__((visibility("default"))) void herd_musa_sym_tp2_on_q4_geometry(void* qwen4_ptr) noexcept {
    auto* q4 = static_cast<strata::poly::Qwen4*>(qwen4_ptr);
    if (!q4) return;
    const auto* existing = herd::grouped_moe::sym_tp2_lookup_engine(q4);
    if (!existing) return;

    const bool ok_geom =
        (q4->k_heads_ > 0 && (q4->k_heads_ % 2 == 0)) &&
        (q4->v_heads_ > 0 && (q4->v_heads_ % 2 == 0)) &&
        (q4->d_inner_ > 0 && (q4->d_inner_ % 2 == 0)) &&
        (q4->conv_dim_ > 0 && (q4->conv_dim_ % 2 == 0)) &&
        (q4->n_head_ == 16 && q4->n_kv_ == 2) &&
        (q4->n_ff_shexp_ == 512) &&
        (q4->n_expert_ > 0 && (q4->n_expert_ % 2 == 0)) &&
        (q4->n_used_ == 8) &&
        (q4->n_vocab_ >= 256);
    if (!ok_geom) {
        std::fprintf(stderr,
                     "[herd-sym-tp2] incompatible Qwen4 geometry (k=%d v=%d h=%d kv=%d sh=%d exp=%d used=%d); disabling\n",
                     q4->k_heads_, q4->v_heads_, q4->n_head_, q4->n_kv_,
                     q4->n_ff_shexp_, q4->n_expert_, q4->n_used_);
        herd::grouped_moe::sym_tp2_unregister_engine(q4);
        return;
    }

    herd::grouped_moe::SymTp2EngineInfo info = *existing;
    info.orig_k_heads = q4->k_heads_;
    info.orig_v_heads = q4->v_heads_;
    info.orig_d_inner = q4->d_inner_;
    info.orig_conv_dim = q4->conv_dim_;
    info.orig_n_head = q4->n_head_;
    info.orig_n_kv = q4->n_kv_;
    info.orig_n_ff_shexp = q4->n_ff_shexp_;
    info.orig_n_expert = q4->n_expert_;
    info.orig_n_used = q4->n_used_;
    const int dv = q4->opt_.draft_vocab > 0 ? q4->opt_.draft_vocab : q4->draft_rows();
    info.vocab = herd::grouped_moe::sym_tp2_make_vocab_layout(q4->n_vocab_, dv);
    (void)herd::grouped_moe::sym_tp2_register_engine(info);

    // Apply exact half-width geometry before Engine::load() allocates dense arena, caches & scratch!
    q4->k_heads_ /= 2;
    q4->v_heads_ /= 2;
    q4->d_inner_ /= 2;
    q4->conv_dim_ /= 2;
    q4->n_head_ /= 2;
    q4->n_kv_ /= 2;
    q4->n_ff_shexp_ /= 2;

    std::fprintf(stderr,
                 "[herd-sym-tp2] rank=%d half-width geometry active: GDN(k=%d,v=%d,conv=%d,inner=%d) "
                 "QSA(h=%d,kv=%d) Shared(ff=%d) Vocab(local=%d, draft_half=%d)\n",
                 info.rank, q4->k_heads_, q4->v_heads_, q4->conv_dim_, q4->d_inner_,
                 q4->n_head_, q4->n_kv_, q4->n_ff_shexp_,
                 info.vocab.local_rows(info.rank), info.vocab.half_draft);
}

extern "C" __attribute__((visibility("default"))) void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept {
    auto* e = static_cast<strata::poly::Engine*>(engine_ptr);
    if (!e) return;

    static std::atomic<bool> s_sym_pp_ever_active{false};
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);

    // Step 0 (Wave X14-B): Tear down dual-card DFlash-2 drafter + head buffer BEFORE any stream/P2P cleanup.
    musa_dflash2_split_destroy(e);

    // Step 0 (Wave CDM-11): Tear down GPU0 blk.40 mini-engine e_dr0 BEFORE sym_cleanup_all() & e0/e1 destroy
    // so all GPU0 draft graphs/BOs release cleanly with zero Mystery 2 VRAM leaks.
    musa_gpu0_draft_destroy(e);

    // Step 1: When tearing down the head engine (e->next_ != nullptr), drain both devices and release
    // cross-card P2P inbox/flag allocations BEFORE next_.reset() tears down GPU1 Engine.
    if (e->next_ && herd::grouped_moe::sym_pp_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
        (void)cudaSetDevice(e->device_);
        if (e->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
        (void)cudaSetDevice(e->next_->device_);
        if (e->next_->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->next_->st_));
        if (herd_musa_sym_cleanup_all) herd_musa_sym_cleanup_all();
    } else if (herd::grouped_moe::sym_pp_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
    }
    if (e->next_ && herd::grouped_moe::sym_tp2_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
        (void)cudaSetDevice(e->device_);
        if (e->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
        (void)cudaSetDevice(e->next_->device_);
        if (e->next_->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->next_->st_));
        herd::grouped_moe::sym_tp2_cleanup_all();
    } else if (herd::grouped_moe::sym_tp2_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
    }
    herd::grouped_moe::sym_tp2_unregister_engine(e);

    // Step 2: Synchronize streams and destroy every captured GraphExec BEFORE ~Engine() calls cudaFree(dev_allocs_)!
    (void)cudaSetDevice(e->device_);
    if (e->swap_st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->swap_st_));
    if (e->up_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->up_));
    if (e->rs_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->rs_));
    if (e->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    auto& lru = sym_graph_lru(dev_idx);
    lru.erase(std::remove_if(lru.begin(), lru.end(),
                             [e](const SymGraphLruSlot& s) { return s.eng == e; }),
              lru.end());

    try {
        ++e->rec_call_;
        e->drop_recordings();
        e->trim_step_graphs(0, true);
    } catch (...) {
    }
    for (void* g : e->graphs_) {
        if (g) (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g));
    }
    e->graphs_.clear();
    e->step_passes_.clear();
    e->rec_made_.clear();
    (void)cudaGetLastError();

    // Step 3: Free per-Engine resident device slot tables allocated by grouped-moe.
    while (g_draft_slots_lock.exchange(true, std::memory_order_acquire)) {}
    for (int i = 0; i < 8; ++i) {
        if (g_draft_slots[i].eng == e) {
            if (g_draft_slots[i].dev_slots) {
                (void)cudaFree(g_draft_slots[i].dev_slots);
                g_draft_slots[i].dev_slots = nullptr;
            }
            g_draft_slots[i].eng = nullptr;
            g_draft_slots[i].n_expert = 0;
            break;
        }
    }
    g_draft_slots_lock.store(false, std::memory_order_release);
    if (herd_musa_free_prefill_scratches) herd_musa_free_prefill_scratches(e->device_);
    gm::imma_release_u4_scratch(e->device_);
    gm::imma_release_repack_scratch(e->device_);
    gm::sym_pp_dev_embed_cleanup();

    // Step 4: Guard against mtgpu 5.2.0 / libmusart heap corruption (`corrupted double-linked list`)
    // when ~Engine() calls cudaStreamDestroy on P2P-touched e->st_ during process shutdown.
    static const bool skip_p2p_st_destroy = [] {
        const char* v = std::getenv("HERD_MUSA_SKIP_P2P_STREAM_DESTROY");
        return !(v && v[0] == '0');
    }();
    if (skip_p2p_st_destroy && s_sym_pp_ever_active.load(std::memory_order_relaxed)) {
        e->st_ = nullptr;
    }
    (void)cudaSetDevice(prev_dev);
}

// Wave M1 (O-07 / P0-1): Zero-coupling weak-linkable C ABI for leapquant-v3 to fuse 30-layer GDN
// wqkv_gate(U4) + beta_alpha(U8) with inline conv4 + SiLU + past/snap_past + alpha/beta epilogue (0 barriers!).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r1(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
        return !v || v[0] != '0';
    }();
    if (!enabled || !wqkv_gate_p || !ba_p || !x) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    if (gm::tp2_lookup_dense(wqkv_gate_p) || gm::tp2_lookup_dense(ba_p)) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    return gm::imma_mixed2_gdn_conv_gates_r1(
        d_wqkv, d_ba, x, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r2(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
        return !v || v[0] != '0';
    }();
    if (!enabled || !wqkv_gate_p || !ba_p || !x) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    if (gm::tp2_lookup_dense(wqkv_gate_p) || gm::tp2_lookup_dense(ba_p)) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    return gm::imma_mixed2_gdn_conv_gates_r2(
        d_wqkv, d_ba, x, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}

// Wave M10-D: Zero-coupling weak-linkable C ABI for single-seq GDN causal windows (rows in {1..4}).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_rN(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
        return !v || v[0] != '0';
    }();
    if (!enabled || !wqkv_gate_p || !ba_p || !x || rows < 1 || rows > 4) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    if (gm::tp2_lookup_dense(wqkv_gate_p) || gm::tp2_lookup_dense(ba_p)) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    return gm::imma_mixed2_gdn_conv_gates_rN(
        d_wqkv, d_ba, x, rows, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}

// Wave X40-2a: Zero-coupling weak-linkable C ABI for single-seq GDN causal windows (rows in [5..8]).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r8(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
        return !v || v[0] != '0';
    }();
    if (!enabled || !wqkv_gate_p || !ba_p || !x || rows < 5 || rows > 8) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    if (gm::tp2_lookup_dense(wqkv_gate_p) || gm::tp2_lookup_dense(ba_p)) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    return gm::imma_mixed2_gdn_conv_gates_r8(
        d_wqkv, d_ba, x, rows, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}

// Wave CDM-9C2: Strict config switch for prequantized multi-seq GDN O-07 fusion (rows in 2..8, n_seq in 1..4).
static inline bool musa_gdn_fuse_conv_seqs4_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_SEQS4");
        if (!v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_FUSE_CONV_SEQS4='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave M10-S4B + Wave CDM-9C2: Zero-coupling weak-linkable C ABI for multi-seq GDN O-07 fusion (rows in 2..8, n_seq in 1..4).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_seqs4(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w,
    int n_seq, const int* seq_first, const int* seq_rows,
    float* const* seq_past, float* const* seq_snap,
    float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    void* stream) noexcept {
    const bool enabled = musa_gdn_fuse_conv_seqs4_enabled();
    static const bool epilogue_enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
        return !v || v[0] != '0';
    }();
    if (!enabled || !epilogue_enabled || !wqkv_gate_p || !ba_p || !x) return false;
    if (rows < 2 || rows > 8 || n_seq < 1 || n_seq > 4) return false;
    if (!seq_first || !seq_rows || !seq_past || !seq_snap) return false;
    // Per-sequence value gate (fail-closed -> upstream fallback, never abort:
    // these are runtime slice data, not operator config). The callee also
    // re-validates the exact disjoint partition; this early exit keeps absurd
    // slices out of descriptor packing on the weak-link boundary.
    for (int i = 0; i < n_seq; ++i) {
        if (seq_first[i] < 0 || seq_rows[i] < 1 || seq_rows[i] > 2 || seq_first[i] + seq_rows[i] > rows) return false;
    }
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    if (gm::tp2_lookup_dense(wqkv_gate_p) || gm::tp2_lookup_dense(ba_p)) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    gm::ImmaGdnSeqConv4 sc{};
    sc.n_seq = n_seq;
    if (n_seq > 0) { sc.first0 = seq_first[0]; sc.rows0 = seq_rows[0]; sc.past0 = seq_past[0]; sc.snap0 = seq_snap[0]; }
    if (n_seq > 1) { sc.first1 = seq_first[1]; sc.rows1 = seq_rows[1]; sc.past1 = seq_past[1]; sc.snap1 = seq_snap[1]; }
    if (n_seq > 2) { sc.first2 = seq_first[2]; sc.rows2 = seq_rows[2]; sc.past2 = seq_past[2]; sc.snap2 = seq_snap[2]; }
    if (n_seq > 3) { sc.first3 = seq_first[3]; sc.rows3 = seq_rows[3]; sc.past3 = seq_past[3]; sc.snap3 = seq_snap[3]; }
    if (g_packed_dparity.active && g_packed_dparity.d_parity) {
        sc.d_parity = g_packed_dparity.d_parity;
    }
    if (rows <= 4 && gm::imma_mixed2_u4u8_inline_gdn_conv_seqs4(
            d_wqkv, d_ba, x, rows, qkv_gate_out, conv_w, sc,
            qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream)) {
        return true;
    }
    gm::ImmaCompactX cx{};
    if (!gm::imma_quant_compact_u8_gdn_scratch(x, 2048, rows, stream, &cx)) return false;
    return gm::imma_mixed2_u4u8_prequant_gdn_conv_seqs4(
        d_wqkv, d_ba, cx, qkv_gate_out, conv_w, sc,
        qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream);
}

// Wave M6-C: Zero-coupling weak-linkable C ABI for turboquant-kv to fuse 10+1 QSA layers
// (imma_mixed3/4 projection + q4_prep_5in1 into 1x 87/86-CTA U8-first kernel, rows in {1, 2}).
extern "C" __attribute__((visibility("default"))) bool herd_imma_qsa_mixed_prep_rN(
    const void* wq_p, float wq_scale, int wq_n_in, int wq_n_out,
    const void* wk_p, float wk_scale, int wk_n_in, int wk_n_out,
    const void* wv_p, float wv_scale, int wv_n_in, int wv_n_out,
    const void* widx_p, float widx_scale, int widx_n_in, int widx_n_out,
    const float* x, float* qg_out, float* q_out,
    const float* q_norm, const float* k_norm,
    void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
    const float* idx_k_norm, float* idx_raw_ring, float* idx_pool,
    int idx_block, int n_rot, float theta_scale,
    long long pos, long long turn0, int rows, float eps,
    const long long* at, uint16_t* hot_k, uint16_t* hot_v,
    void* stream) noexcept {
    // Wave M8 S80真机证伪: 87-CTA (91-93 VGPR + 4x-6x straggler) 默认开启反亏 -6.3..-9.3 tok/s
    // (M8_sp21_all 97.60 vs M8_sp21_qsa_off 106.91; g1_math 50.41 vs 56.71)，改为 opt-in (`=1` 开启)。
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MIXED4_PREP");
        return v && v[0] == '1';
    }();
    if (!enabled || !wq_p || !wk_p || !wv_p || !x || !qg_out || !q_out ||
        !k_codes || !k_scales || !v_codes || !v_scales || !stream) {
        return false;
    }
    if ((rows != 1 && rows != 2) || wq_n_in != 2048 || wk_n_in != 2048 || wv_n_in != 2048) return false;
    if (wq_n_out != 8192 || wk_n_out != 512 || wv_n_out != 512) return false;
    const bool has_idx = (idx_block > 0 && widx_p != nullptr);
    if (idx_block > 0) {
        if (!has_idx || widx_n_in != 2048 || widx_n_out != 128 || idx_block > 31) return false;
        if (!idx_k_norm || !idx_raw_ring || !idx_pool) return false;
    }

    auto resolve_mat = [](const void* p, float scale, int n_in, int n_out, gm::ImmaGrMatDesc& out) -> bool {
        if (!p || gm::tp2_lookup_dense(p)) return false;
        if (const gm::ImmaU4DenseMeta* u4 = gm::imma_lookup_u4_dense(p)) {
            if (u4->is_u3 || u4->smooth_off != 0 || u4->n_in != n_in || u4->n_out != n_out) return false;
            out = {u4->base, u4->scales_off, u4->wsums_off, u4->n_in, u4->n_out,
                   (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out, true, scale, false};
            return true;
        }
        if (const gm::ImmaU8Meta* u8 = gm::imma_lookup_u8(p)) {
            if (u8->n_in != n_in || u8->n_out != n_out) return false;
            out = {u8->base, u8->scales_off, u8->wsums_off, u8->n_in, u8->n_out,
                   (u8->n_out_padded > 0) ? u8->n_out_padded : u8->n_out, false, scale, false};
            return true;
        }
        return false;
    };

    gm::ImmaQsaMixedPrepDesc desc{};
    if (!resolve_mat(wq_p, wq_scale, wq_n_in, wq_n_out, desc.wq)) return false;
    if (!resolve_mat(wk_p, wk_scale, wk_n_in, wk_n_out, desc.wk)) return false;
    if (!resolve_mat(wv_p, wv_scale, wv_n_in, wv_n_out, desc.wv)) return false;
    if (has_idx) {
        if (!resolve_mat(widx_p, widx_scale, widx_n_in, widx_n_out, desc.widx)) return false;
    }
    desc.has_idx = has_idx;
    desc.x = x;
    desc.qg_out = qg_out;
    desc.q_out = q_out;
    desc.q_norm = q_norm;
    desc.k_norm = k_norm;
    desc.k_codes = static_cast<uint8_t*>(k_codes);
    desc.k_scales = k_scales;
    desc.v_codes = static_cast<uint8_t*>(v_codes);
    desc.v_scales = v_scales;
    desc.idx_k_norm = idx_k_norm;
    desc.idx_raw_ring = idx_raw_ring;
    desc.idx_pool = idx_pool;
    desc.idx_block = idx_block;
    desc.n_rot = n_rot;
    desc.theta_scale = theta_scale;
    desc.pos = pos;
    desc.turn0 = turn0;
    desc.rows = rows;
    desc.eps = eps;
    desc.at = at;
    desc.hot_k = hot_k;
    desc.hot_v = hot_v;
    return gm::imma_qsa_mixed_prep_rN(desc, stream);
}

// Wave M10-Q3: Zero-coupling Poka-Yoke C ABI for leapquant-v3 Split-V GDN + wo scalar inv_rms fusion.
// Both probe and decode share resolve_u4_gdn_scale_wo so an eligible probe guarantees decode acceptance.
static const gm::ImmaU4DenseMeta* resolve_u4_gdn_scale_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
    if (!wo_p || rows < 1 || rows > 4 || (n_in != 4096 && n_in != 2048) || n_out < 1024) return nullptr;
    if (gm::tp2_lookup_dense(wo_p)) return nullptr;
    const gm::ImmaU4DenseMeta* u4 = gm::imma_lookup_u4_dense(wo_p);
    if (!u4 || !u4->base || u4->is_u3 || u4->smooth_off != 0u || u4->asym_group != 0) return nullptr;
    if (u4->n_in != n_in || u4->n_out != n_out) return nullptr;
    const int n_pad = (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out;
    if (n_pad < 1024 || !gm::imma_u4_eligible_shape(n_in, n_pad)) return nullptr;
    return u4;
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_has_u4_gdn_scale_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
    return resolve_u4_gdn_scale_wo(wo_p, n_in, n_out, rows) != nullptr;
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_u4_dense_gdn_scale_decode(
    const void* wo_p, float out_scale, int n_in, int n_out,
    const float* x_scaled, const float* ss, float* y,
    int rows, float eps, void* stream) noexcept {
    const gm::ImmaU4DenseMeta* u4 = resolve_u4_gdn_scale_wo(wo_p, n_in, n_out, rows);
    if (!u4 || !x_scaled || !ss || !y || !stream) return false;
    return gm::imma_u4_dense_decode_gdn_scale(*u4, x_scaled, ss, y, rows, eps, stream, out_scale);
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_u4_dense_gdn_scale_gate_decode(
    const void* wo_p, float out_scale, int n_in, int n_out,
    const float* x_raw, const float* ss, const float* o_norm,
    const float* z_base, size_t z_row_stride, bool output_sigmoid,
    float* y, int rows, float eps, void* stream) noexcept {
    const gm::ImmaU4DenseMeta* u4 = resolve_u4_gdn_scale_wo(wo_p, n_in, n_out, rows);
    if (!u4 || !x_raw || !ss || !o_norm || !z_base || !y || !stream) return false;
    return gm::imma_u4_dense_decode_gdn_scale(
        *u4, x_raw, ss, y, rows, eps, stream, out_scale,
        o_norm, z_base, z_row_stride, output_sigmoid);
}

// Wave M10-R4B (Bug #1): Report whether grouped-moe's musa_sym_pp_step4 hook is actively installed
// so outer turboquant-kv::batch_step_cuda yields hot_tail prepare_single/batch routing to step4/step3
// (and still runs prepare_batch when grouped-moe is disabled or unhooked).
extern "C" __attribute__((visibility("default"))) bool herd_imma_can_perhead128_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
    if (!wo_p || rows < 1 || rows > 16 || (n_in != 2048 && n_in != 4096)) return false;
    const gm::ImmaU4DenseMeta* u4 = gm::imma_lookup_u4_dense(wo_p);
    if (!u4 || u4->is_u3 || u4->smooth_off != 0u || u4->asym_group != 0) return false;
    if (u4->n_in != n_in || u4->n_out != n_out) return false;
    const int n_pad = (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out;
    return n_pad >= 1024 && n_pad <= 4096 && gm::imma_u4_eligible_shape(n_in, n_pad);
}

extern "C" __attribute__((visibility("default"))) void herd_imma_arm_pending_perhead128(
    const void* expected_x, void* q8_buf, int n_in, int rows, void* stream) noexcept {
    if (!expected_x || !q8_buf || (n_in != 2048 && n_in != 4096) || rows < 1 || rows > 16 || !stream) {
        clear_pending_ph128();
        return;
    }
    g_pending_ph128 = {expected_x, q8_buf, n_in, rows, stream, true};
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_rec_state_banks(
    const void* engine, float** out_cur_base, float** out_alt_base) noexcept {
    if (!g_rec_state_banks.active || engine == nullptr || engine != g_rec_state_banks.engine ||
        g_rec_state_banks.cur == nullptr || g_rec_state_banks.alt == nullptr) {
        return false;
    }
    if (out_cur_base) *out_cur_base = g_rec_state_banks.cur;
    if (out_alt_base) *out_alt_base = g_rec_state_banks.alt;
    return true;
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_packed_dparity_ptr(
    const void* engine, const uint8_t** out_d_parity) noexcept {
    if (!g_packed_dparity.active || engine == nullptr || engine != g_packed_dparity.engine ||
        g_packed_dparity.d_parity == nullptr) {
        return false;
    }
    if (out_d_parity) *out_d_parity = g_packed_dparity.d_parity;
    return true;
}

extern "C" __attribute__((visibility("default"))) bool herd_grouped_moe_owns_step4_hot_tail() noexcept {
    return original_sym_step4 != nullptr;
}
#endif

HERD_MODULE(grouped_moe, "grouped-moe", "Grouped experts, fused routing and batched products on HIP and CUDA", nullptr,
            false, nullptr, register_seams, nullptr)
