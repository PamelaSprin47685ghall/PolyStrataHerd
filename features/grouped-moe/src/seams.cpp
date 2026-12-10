#include "grouped.hpp"
#include "decode.hpp"
#include "hook_pad.hpp"
#include "prefill.hpp"
#if defined(__MUSA_BUILD__)
#include "gguf_types.hpp"
#include "imma_repack.hpp"
#include "imma_u4_experts.hpp"
#include "musa_sym_pp.hpp"
#include "musa_tp2.hpp"
#include "runtime.hpp"
#include <cuda_runtime.h>
#include <strata/artifact/gguf_reader.hpp>
#include <strata/quant/dequant.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <numeric>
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
void (*original_q4_moe_combine_gr_write)(float*, const float*, const float*, const float*, const float*,
                                         const float*, const int32_t*, const float*, float*, int64_t,
                                         int, int, int, int, void*);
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
                    moe_sum(e->d_, wts_chunk, fo_chunk, e->n_embd_, e->n_used_, m, e->st_);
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
                    moe_sum(e->dx_, e->d_wts_, e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
                    return;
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
    // Wave K (MTP accuracy guard): Keep MTP draft block (blk.40 / nextn.*) dense weights in lossless IMMA U8
    // (+18.5 MiB total on GPU1). Crushing Q4_K nextn.eh_proj [4096,2048] (concatenating enorm+hnorm) to per-row
    // U4 collapsed MTP acceptance from 87-97% down to 0-20% on 2x MTT S80!
    static const bool draft_dense_u8_on = [] {
        const char* v = std::getenv("HERD_MUSA_DRAFT_DENSE_U8");
        return !(v && v[0] == '0');
    }();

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
        else if (is_draft_block && draft_dense_u8_on) use_u4 = false;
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
    // Wave K (Black Magic 5B): Lossless SmoothQuant U4 for Hyper-Connection hc_*_down[_inject]
    // (stores invertible FP16 per-channel scales at smooth_off, keeping w_norm & gr_xn 100% untouched!).
    static const bool gr_smooth_u4_on = [] {
        const char* v = std::getenv("HERD_MUSA_GR_SMOOTH_U4");
        return !(v && v[0] == '0');
    }();
    const bool is_hc_down = is_hc && (name.find("_down") != std::string::npos);
    const bool is_hc_up = is_hc && (name.find("_up") != std::string::npos);
    const bool use_u3 = u3_candidate && !use_tp2;
    const bool use_smooth_u4 = use_u4 && !use_u3 && !use_tp2 && gr_smooth_u4_on && is_hc_down && int(n_in) == 8192;
    const int local_rows = use_tp2 ? int(n_out / 2) : n_out_pad;
    const size_t out = use_u3 ? gm::imma_u3_bytes(int(n_in), local_rows)
                              : (use_smooth_u4 ? gm::imma_u4_smooth_bytes(int(n_in), local_rows)
                                               : (use_u4 ? gm::imma_u4_bytes(int(n_in), local_rows)
                                                         : gm::imma_u8_bytes(int(n_in), local_rows)));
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
    // (1-cycle unsigned __dp4a with zero 3-bit shift unpack). Opt into U3_g256 via HERD_MUSA_U3_EXPERTS=1.
    static const bool u3_experts_on = [] {
        const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
        return v && v[0] == '1';
    }();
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
    const bool use_u3_exp = u3_experts_on && (n_embd == 2048) && (n_ff == 512) &&
                            gm::imma_u3_eligible_shape(n_embd, n_ff) &&
                            gm::imma_u3_eligible_shape(n_ff, n_embd);
    const size_t exp_gate_bytes = use_u3_exp ? gm::imma_u4_align256(gm::imma_u3_bytes(n_embd, n_ff)) : gate_bytes;
    const size_t exp_up_bytes = exp_gate_bytes;
    const size_t exp_down_bytes = use_u3_exp ? gm::imma_u4_align256(gm::imma_u3_bytes(n_ff, n_embd)) : down_bytes;
    const size_t exp_slot_bytes = use_u3_exp
        ? (gm::imma_u4_align256(exp_gate_bytes + exp_up_bytes + exp_down_bytes) + 256u)
        : u4_slot_bytes;
    const size_t exp_layer_bytes = size_t(n_exp) * exp_slot_bytes;

    struct LayerPlan {
        int il;
        bool use_u4;
        bool raw_ok;
        size_t raw_slot_bytes;
        size_t slot_bytes;
    };
    std::vector<LayerPlan> plans;
    plans.reserve(size_t(moe_layers));
    size_t need_total = 0;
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
        plans.push_back({il, true, raw_ok, raw_slot, exp_slot_bytes});
        need_total += exp_layer_bytes;
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        original_fill_expert_cache(e);
        return;
    }
    // Keep ample VRAM headroom for cover(4096), full-prompt ensure_prompt() scratch (~2.2 GiB),
    // GDN prefill workspace, and 0-LMEM MUSA Graphs on both GPUs without unnecessarily evicting
    // trailing U4 expert layers to slow 6-kernel tiled_experts under --batch 2/4!
    int default_res = 2400;
    if (const char* rv = std::getenv("HERD_MUSA_U4_RESERVE_MIB")) {
        const int parsed = std::atoi(rv);
        if (parsed >= 512) default_res = parsed;
    }
    const int res_mib = std::max(e->opt_.vram_reserve_mib >= 0 ? e->opt_.vram_reserve_mib : 512, default_res);
    const size_t reserve = size_t(res_mib) << 20;
    if (free_b <= reserve + own_scratch_bytes + 256u) {
        std::fprintf(stderr, "[herd-imma-u4] VRAM headroom too tight on dev=%d (%zu MiB free, %d MiB reserve); falling back\n",
                     e->device_, free_b >> 20, res_mib);
        original_fill_expert_cache(e);
        return;
    }
    const size_t budget = free_b - reserve - own_scratch_bytes - 256u;

    // Adaptive per-layer U4 budget: if full U4 exceeds safe headroom on this GPU, downgrade the minimum
    // number of trailing layers to compact in-place native GGUF slots inside the SAME e->exp_ buffer
    // (zero duplicate weights, 100% all_cached, zero OOM / zero MUSA Graph drops).
    int u4_layers = moe_layers;
    int native_layers = 0;
    if (need_total > budget) {
        for (int idx = int(plans.size()) - 1; idx >= 0 && need_total > budget; --idx) {
            auto& p = plans[size_t(idx)];
            const size_t raw_layer_bytes = size_t(n_exp) * p.raw_slot_bytes;
            if (!p.raw_ok || raw_layer_bytes >= exp_layer_bytes) continue;
            p.use_u4 = false;
            p.slot_bytes = p.raw_slot_bytes;
            need_total -= (exp_layer_bytes - raw_layer_bytes);
            --u4_layers;
            ++native_layers;
        }
    }
    if (u4_layers <= 0 || need_total > budget) {
        std::fprintf(stderr, "[herd-imma-u4] VRAM headroom too tight even after adaptive trim on dev=%d "
                             "(%zu MiB need, %zu MiB budget, %d MiB reserve); falling back\n",
                     e->device_, need_total >> 20, budget >> 20, res_mib);
        original_fill_expert_cache(e);
        return;
    }

    layer_mask = 0;
    std::vector<size_t> trade_sizes;
    size_t max_slot_bytes = 0;
    for (const auto& p : plans) {
        if (p.use_u4) layer_mask |= (uint64_t(1) << unsigned(p.il));
        if (std::find(trade_sizes.begin(), trade_sizes.end(), p.slot_bytes) == trade_sizes.end()) {
            trade_sizes.push_back(p.slot_bytes);
        }
        max_slot_bytes = std::max(max_slot_bytes, p.slot_bytes);
    }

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

        if (plan.use_u4) {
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
                        if (use_u3_exp) gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                        else gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                        // up [n_ff x n_embd]
                        dequant_matrix(L.u_type, L.exp_up + ei * L.u_stride, u_row_b, tmp.data(), n_embd, n_ff);
                        if (use_u3_exp) gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst + exp_gate_bytes, n_embd, n_ff, 0, n_ff);
                        else gm::imma_pack_u4_rows(tmp.data(), dst + exp_gate_bytes, n_embd, n_ff, 0, n_ff);
                        // down [n_embd x n_ff]
                        dequant_matrix(L.d_type, L.exp_down + ei * L.d_bytes, d_row_b, tmp.data(), n_ff, n_embd);
                        if (use_u3_exp) gm::imma_pack_u3_moe_down_rows(tmp.data(), dst + exp_gate_bytes + exp_up_bytes, n_ff, n_embd, 0, n_embd);
                        else gm::imma_pack_u4_rows(tmp.data(), dst + exp_gate_bytes + exp_up_bytes, n_ff, n_embd, 0, n_embd);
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
        if (plan.use_u4 ||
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

    gm::ImmaU4ExpertLayer info{};
    info.engine_key = e;
    info.n_embd = n_embd;
    info.n_ff = n_ff;
    info.n_expert = n_exp;
    info.gate_off = 0;
    info.up_off = exp_gate_bytes;
    info.down_off = exp_gate_bytes + exp_up_bytes;
    info.gu_scales_off = use_u3_exp ? gm::imma_u3_meta_off(n_embd, n_ff) : gm::imma_u4_scales_off(n_embd, n_ff);
    info.gu_wsums_off = use_u3_exp ? 0u : gm::imma_u4_wsums_off(n_embd, n_ff);
    info.d_scales_off = use_u3_exp ? gm::imma_u3_meta_off(n_ff, n_embd) : gm::imma_u4_scales_off(n_ff, n_embd);
    info.d_wsums_off = use_u3_exp ? 0u : gm::imma_u4_wsums_off(n_ff, n_embd);
    info.slot_bytes = exp_slot_bytes;
    info.layer_mask = layer_mask;
    info.is_u3 = use_u3_exp;
    gm::imma_register_u4_experts(info);

    if (e->split_ && e->device_ == 1 && gm::sym_pp_enabled_by_env()) {
        (void)gm::sym_pp_init_runtime(/*with_ep2=*/false);
    }
    size_t free_after = 0, tot_after = 0;
    const bool ok_after = (cudaMemGetInfo(&free_after, &tot_after) == cudaSuccess);
    std::fprintf(stderr,
                 "[herd-imma-%s] packed %d/%d %s layers (+%d native in-place) x %d experts "
                 "(%zu MiB exp_, zero duplicate; dev=%d, real free=%zu MiB)\n",
                 use_u3_exp ? "u3" : "u4", u4_layers, moe_layers, use_u3_exp ? "U3_g256" : "U4",
                 native_layers, n_exp, need_total >> 20, e->device_,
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
constexpr size_t kMoeSlotBarBytes = 512u; // 8 x 16 uint32 cache-line-aligned slots carved from tail of decode scratch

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
    if (!gm::imma_quant_compact_u8(x, nullptr, n_in, rows, xn_slot, kMoeXnCacheBytes, e->st_, &cx)) {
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

thread_local PendingMoeCombine g_pending_moe_combine{};
thread_local bool g_allow_defer_moe_combine = false;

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

inline void flush_pending_mulsig() {
    if (!g_pending_mulsig.valid) return;
    const auto p = g_pending_mulsig;
    g_pending_mulsig = {};
    if (!gm::q4_mul_sigmoid_q8_1_musa(p.att, p.qg, p.q8, p.head_dim, p.n_head, p.rows, p.stream)) {
        original_q4_mul_sigmoid_q8_1(p.att, p.qg, p.q8, p.head_dim, p.n_head, p.rows, p.stream);
    }
}

inline void flush_pending_moe_combine() {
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
            const bool can_inline_route =
                ds && ds_bytes >= (size_t(1) << 20) && is_qwen4 &&
                e->n_used_ == 8 && e->n_expert_ >= 8 && e->n_expert_ <= 256 &&
                u4e->n_embd == 2048 && u4e->n_ff == 512 && e->rl_ != nullptr;
            bool routed_ok = can_inline_route;
            if (!routed_ok && ds && ds_bytes >= (size_t(1) << 20)) {
                if (e->n_used_ == 8 && e->n_expert_ >= 8 && e->n_expert_ <= 256 && is_qwen4) {
                    routed_ok = gm::musa_route_top8(e->rl_, e->n_expert_, rows, e->d_ids_, e->d_wts_, e->st_);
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
                const void* const* layer_slots = musa_layer_slots(e, index);
                bool ok = layer_slots != nullptr && gm::imma_u4_moe_decode(
                    *u4e, layer_slots, e->d_ids_, e->xn_, e->h_, e->d_,
                    x_sc, half, h_sc, work_bytes - half,
                    rows, e->n_used_, e->clamp_exp_[size_t(index)], e->st_, pq, sh_app,
                    can_inline_route ? &inl_rt : nullptr);
                if (!ok && layer_slots && can_inline_route) {
                    // Fail-closed fallback: run standalone route before retry or upstream fallback.
                    const bool rt_fb = gm::musa_route_top8(e->rl_, e->n_expert_, rows, e->d_ids_, e->d_wts_, e->st_) ||
                                       e->route_card(index, rows, e->d_ids_, e->d_wts_);
                    if (rt_fb) {
                        ok = gm::imma_u4_moe_decode(
                            *u4e, layer_slots, e->d_ids_, e->xn_, e->h_, e->d_,
                            x_sc, half, h_sc, work_bytes - half,
                            rows, e->n_used_, e->clamp_exp_[size_t(index)], e->st_, pq, sh_app, nullptr);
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
                    if (e->moe_sum_later(rows)) e->moe_left_ = true;
                    else moe_sum(e->d_, e->d_wts_, e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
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
            return true;
        }
#endif
        return original_q4_route_card(e, il, rows, ids, weights);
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
    if (gm::quantize_q8_1_musa(x, q, width, cols, stream)) return;
#endif
    original_quantize(x, q, width, cols, stream);
}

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
    if (gm::imma_lookup_u8(down.p) || gm::imma_lookup_u8(sh_gate.p) || gm::imma_lookup_u8(sh_up.p) ||
        d_u4 || g_u4 || u_u4) {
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
        }
        if (!fused_gu) {
            e->lin_pair(sh_gate, sh_up, e->xn_, e->g_, e->u_, rows, nullptr);
            swiglu_clamp(e->g_, e->u_, e->h_, rows * down.n_in, limit, e->st_);
        }
        e->lin(down, down_in_h, e->fo_, rows, nullptr);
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
    if (original_q4_moe_sum_later(e, n)) return true;
    // On MUSA --no-graphs (!opt_.graphs && !recording_), each layer runs moe_shared ->
    // moe_card -> layer_tail strictly sequentially on e->st_, so deferring expert sum into
    // upstream's 3-in-1 q4_moe_combine_gr_write eliminates 40x moe_sum launches/step safely.
    return e && !e->opt_.graphs && !e->recording_ && e->all_cached() && !e->card_far_ &&
           !e->bell_ && !e->opt_.dump && !e->block_pass_ &&
           n >= 1 && n <= 8 && e->n_ff_shexp_ == 512;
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
    gm::ImmaGrMatDesc wd{}, wu{};
    const bool fused_inj = (w.down_inject.p != nullptr);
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
    if (gm::imma_align16(size_t(n) * 4u * size_t(n_pad) * sizeof(float)) > part_bytes) {
        return false;
    }
    const bool fuse_pending_combine =
        !write_prev && g_pending_moe_combine.valid &&
        g_pending_moe_combine.r == r_io && g_pending_moe_combine.rows == n &&
        g_pending_moe_combine.n_embd == e->n_embd_ && g_pending_moe_combine.hc == e->hc_ &&
        g_pending_moe_combine.stream == e->st_;

    // Wave H1b/c/d/J3: Full-fused 2-launch GR for rows in 1..8 (eliminates ALL 80x standalone 4-CTA
    // q4_gr_norm_compact / q4_moe_combine_gr_norm_compact launches; defers coalesced 256T r update into GR_UP!).
    if (ds && n >= 1 && n <= 8 && e->n_embd_ == 2048 && e->hc_ == 4) {
        if (fuse_pending_combine) {
            const auto pm = g_pending_moe_combine;
            g_pending_moe_combine = {};
            const gm::ImmaGrFusedMoeCombine mc{pm.fo, pm.sg, pm.d, pm.w, pm.inject, pm.n_used};
            if (gm::imma_gr_fused_norm_down_and_up_gate_mean(
                    wd, wu, r_io, nullptr, nullptr, static_cast<const float*>(w.norm.p),
                    e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                    e->hc_lr_, e->n_embd_, e->hc_, n, e->rms_eps_, false, fused_inj,
                    &mc, ds, work_bytes, e->st_)) {
                if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                    if (!gm::quantize_q8_1_musa(out_mixed, out_xq, e->n_embd_, n, e->st_))
                        original_quantize(out_mixed, out_xq, e->n_embd_, n, e->st_);
                }
                return true;
            }
            g_pending_moe_combine = pm;
        } else {
            flush_pending_moe_combine();
            if (gm::imma_gr_fused_norm_down_and_up_gate_mean(
                    wd, wu, r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
                    e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                    e->hc_lr_, e->n_embd_, e->hc_, n, e->rms_eps_, write_prev, fused_inj,
                    nullptr, ds, work_bytes, e->st_)) {
                if (out_xq && (e->n_embd_ % 32) == 0 && !q4_gr_should_skip_out_xq(e, w, out_mixed, out_xq, n)) {
                    if (!gm::quantize_q8_1_musa(out_mixed, out_xq, e->n_embd_, n, e->st_))
                        original_quantize(out_mixed, out_xq, e->n_embd_, n, e->st_);
                }
                return true;
            }
        }
    }

    if (fuse_pending_combine) {
        const auto pm = g_pending_moe_combine;
        g_pending_moe_combine = {};
        if (!gm::q4_moe_combine_gr_norm_compact_musa(
                r_io, pm.fo, pm.sg, pm.d, pm.w, pm.inject, static_cast<const float*>(w.norm.p),
                e->gr_xn_, seg_cx.seg_u32, seg_cx.seg_scales, seg_cx.seg_sums,
                e->n_embd_, pm.n_used, e->hc_, n, e->rms_eps_, e->st_)) {
            g_pending_moe_combine = pm;
            flush_pending_moe_combine();
            return false;
        }
    } else {
        flush_pending_moe_combine();
        if (!gm::q4_gr_norm_compact_musa(r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
                                         e->gr_xn_, seg_cx.seg_u32, seg_cx.seg_scales, seg_cx.seg_sums,
                                         e->n_embd_, e->hc_, n, e->rms_eps_, write_prev, e->st_)) {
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
    g_moe_xn_cache = {};
    invalidate_attn_xn_cache();
    g_deferred_shared = {};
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
    g_moe_xn_cache = {};
    invalidate_attn_xn_cache();
    g_deferred_shared = {};
    flush_pending_moe_combine();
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
    if (g_allow_defer_mulsig && head_dim == 256 && n_head == 16 &&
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

void q4_moe_combine_gr_write_seam(float* r, const float* fo, const float* sg, const float* d,
                                  const float* w, const float* down_scale, const int32_t* ids,
                                  const float* inject, float* tap_out, int64_t tap_stride,
                                  int n_embd, int n_used, int hc, int rows, void* stream) {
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
                for (int i = 0; i < count && ok_m; ++i) {
                    if (!ys[i] || ws[i]->n_in != n_in) ok_m = false;
                }
                if (ok_m && n >= 1 && n <= 2 && n_in == 2048 && count >= 2 && count <= 5 && e->xn_) {
                    // Wave F3/F5.1/J2: 1-launch heterogeneous U4+U8 mixed decode with inline 8 KiB/row FP32 quant (0 LMEM!).
                    // (rows >= 3 uses 1x fast_quant + Native IMMA Tensor Core m16n8k16 to protect B=8 & window throughput!)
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
                    bool any_smooth = false;
                    for (int i = 0; i < count; ++i) {
                        if (u4s[i] && u4s[i]->smooth_off != 0u) any_smooth = true;
                    }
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
    // Wave G3: Consume deferred QSA q4_mul_sigmoid_q8_1 directly inside 32x512T Split-K=2 U4 attn_output!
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
                if (ds && u4_view.smooth_off == 0u && !u4_view.is_u3 && x && x == e->xn_) {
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
                                                                      x, y, q4->sg_, rows,
                                                                      xn_slot, kMoeXnCacheBytes, e->st_, w.scale, &cx)) {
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
                const size_t q_bytes = cache_xn ? kMoeXnCacheBytes : imma_work_scratch_bytes(ds_bytes);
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

// Wave K (Road 1): DRY GPU1 tail logits & fused U3 argmax helper shared by sym_pp_launch_stage1 and sym_pp_window_stage1.
// Caller MUST run output_rows() + flush_pending_moe_combine() (+ optional MTP r_ -> hn_+dh copy) BEFORE calling this!
void sym_pp_gpu1_tail_logits(Engine* e1, int n, bool picks, bool eval_logits_dst, cudaStream_t st1, int out_row_off = 0) {
    const bool use_eval_buf = eval_logits_dst && n == 1 && out_row_off == 0;
    float* lg = use_eval_buf ? e1->logits_ : (e1->wlogits_ + size_t(out_row_off) * size_t(e1->n_vocab_));
    if (picks && e1->d_picks_ && e1->h_picks_) {
        size_t lds_b = 0;
        void* lds = gm::imma_lookup_decode_scratch(e1, &lds_b);
        const bool is_qwen4 = (dynamic_cast<Qwen4*>(e1) != nullptr); // Qwen4::finish_logits is a pure no-op
        const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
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
        // With 0 B/thread LMEM across all graphs, each Whole-Pass / Whole-Draft MUSA Graph takes ~1 MiB VRAM.
        // cap=16 keeps eval(n=1) + window(2..8) + BGEN + multi-seq Whole-Draft Graphs hot with zero evictions!
        if (const char* v = std::getenv("HERD_MUSA_SYM_GRAPH_CAP")) {
            const int n = std::atoi(v);
            if (n >= 0 && n <= 32) return n;
        }
        return 16;
    }();
    return cap;
}

std::vector<SymGraphLruSlot>& sym_graph_lru(int dev) noexcept {
    static std::vector<SymGraphLruSlot> lru[2];
    return lru[(dev != 0) ? 1 : 0];
}

void sym_graph_evict_one(Engine* e, int dev) noexcept {
    auto& lru = sym_graph_lru(dev);
    // Drop stale entries belonging to other/destroyed engines or already cleared by drop_recordings()
    while (!lru.empty()) {
        SymGraphLruSlot front = std::move(lru.front());
        lru.erase(lru.begin());
        if (front.eng != e || !front.exec) continue;
        auto it_map = e->step_passes_.find(front.key);
        const bool in_map = (it_map != e->step_passes_.end() && it_map->second == front.exec);
        auto it_vec = std::find(e->graphs_.begin(), e->graphs_.end(), front.exec);
        if (!in_map && it_vec == e->graphs_.end()) continue;
        // Synchronize stream before destroying an in-flight GraphExec on MUSA 4.3
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
        if (in_map) it_map->second = nullptr;
        if (it_vec != e->graphs_.end()) e->graphs_.erase(it_vec);
        e->rec_made_.erase(front.exec);
        (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(front.exec));
        (void)cudaGetLastError();
        sym_pp_tel().graph_evict[dev].fetch_add(1, std::memory_order_relaxed);
        return;
    }
}

// Helper: capture or replay a whole-pass MUSA Graph on `e->st_` with per-card 2-slot LRU eviction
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
    if (cached) {
        const auto lerr = cudaGraphLaunch(static_cast<cudaGraphExec_t>(cached), static_cast<cudaStream_t>(e->st_));
        if (lerr == cudaSuccess) {
            sym_pp_tel().graph_hit[dev].fetch_add(1, std::memory_order_relaxed);
            // Promote to MRU
            for (size_t i = 0; i < lru.size(); ++i) {
                if (lru[i].eng == e && lru[i].exec == cached) {
                    if (i + 1 < lru.size()) {
                        auto item = std::move(lru[i]);
                        lru.erase(lru.begin() + ptrdiff_t(i));
                        lru.push_back(std::move(item));
                    }
                    break;
                }
            }
            return;
        }
        (void)cudaGetLastError();
    }

    // Reclaim any stray upstream per-layer recordings before allocating a Whole-Pass Graph.
    // Synchronize stream first so MUSA 4.3 never destroys an in-flight GraphExec queued by async draft_many!
    if (e->graphs_.size() > lru.size()) {
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
        ++e->rec_call_;
        e->drop_recordings();
        lru.clear();
    }
    // Enforce per-card 2-slot Whole-Pass Graph LRU budget before instantiating a new graph.
    auto active_for_e = [&]() -> size_t {
        size_t cnt = 0;
        for (const auto& s : lru) {
            if (s.eng == e && s.exec) ++cnt;
        }
        return cnt;
    };
    while (active_for_e() >= size_t(cap)) {
        sym_graph_evict_one(e, dev);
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
    if ((ierr != cudaSuccess || !exec) && active_for_e() > 0) {
        (void)cudaGetLastError();
        // Evict remaining older graph(s) to free driver graph pool and retry once.
        while (active_for_e() > 0) sym_graph_evict_one(e, dev);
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
    lru.push_back(SymGraphLruSlot{e, wkey, exec});
    sym_pp_tel().graph_rec[dev].fetch_add(1, std::memory_order_relaxed);
    const auto lerr = cudaGraphLaunch(exec, st);
    if (lerr != cudaSuccess) {
        (void)cudaGetLastError();
        work();
    }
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

    bool whole_ok = allow_graph && e0->opt_.graphs && !e0->prompt_scratch_;
    for (int il = e0->lo_; il < e0->hi_ && whole_ok; ++il) {
        const Layer& L = e0->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e0->batched(L, n)));
    }
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(3 + n * (2 + (e0->hi_ - e0->lo_))));
        wkey.push_back(0x53594D00); // 'SYM\0' namespace avoids colliding with upstream step_passes_ keys
        wkey.push_back(n);
        const int64_t keep_pos = e0->pos_;
        for (int i = 0; i < n; ++i) {
            e0->pos_ = at[size_t(i)];
            wkey.push_back(seqs[i]);
            for (int il = e0->lo_; il < e0->hi_; ++il) wkey.push_back(e0->head_key(il, 1));
        }
        e0->pos_ = keep_pos;
    }

    const bool prof = (std::getenv("HERD_MUSA_PROFILE_STAGE") && std::strcmp(std::getenv("HERD_MUSA_PROFILE_STAGE"), "1") == 0);
    static std::atomic<int> prof_cnt0{0};
    const bool do_prof = prof && (prof_cnt0.fetch_add(1, std::memory_order_relaxed) == 5);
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
            cudaEventRecord(ev[1], st0);
            if (!L.moe) {
                e0->rows_of_ = nullptr;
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
            e0->rows_of_ = nullptr;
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
            e0->moe_card(L, il, n, false, -1, 0, false);
            const int nxt = e0->next_layer(il);
            g_allow_defer_moe_combine =
                (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                 !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !q4_0->opt_.dump);
            e0->layer_tail(L, il, n);
            g_allow_defer_moe_combine = false;
        }
        flush_pending_moe_combine();
    });

    // Tell-Not-Ask 2-Engine Direct DMA D2D: GPU0 dma_st[0] pushes e0->r_ + 4B flag to GPU1 inbox1[slot]!
    if (!gm::sym_pp_send_r_async(slot, e0->r_, r_bytes, e0->st_)) return false;

    for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
        if (e0->layers_[size_t(il)].moe) e0->stats_.gpu_experts += int64_t(n) * int64_t(e0->n_used_);
    }
    for (int i = 0; i < n; ++i) {
        e0->hold(seqs[i]);
        e0->pos_ = at[size_t(i)] + 1;
        e0->ahead_pos_ = -1;
    }
    e0->stats_.tokens += n;
    return true;
}

// Launch GPU1 stage (Late-WaitFlag + layers [lo1, hi1) + logits/likeliest_rows) asynchronously on e1->st_!
bool sym_pp_launch_stage1(Engine* e1, const int* seqs, const int32_t* tokens, int n,
                          int slot, bool picks, bool eval_logits_dst, bool allow_graph) {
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
        wkey.push_back(0x53594D10 | (eval_logits_dst ? 2 : 0) | (picks ? 1 : 0) | (e1->draft_ ? 4 : 0));
        wkey.push_back(n);
        const int64_t keep_pos = e1->pos_;
        for (int i = 0; i < n; ++i) {
            e1->pos_ = at[size_t(i)];
            wkey.push_back(seqs[i]);
            for (int il = e1->lo_; il < e1->hi_; ++il) wkey.push_back(e1->head_key(il, 1));
        }
        e1->pos_ = keep_pos;
    }

    const bool prof1 = (std::getenv("HERD_MUSA_PROFILE_STAGE") && std::strcmp(std::getenv("HERD_MUSA_PROFILE_STAGE"), "1") == 0);
    static std::atomic<int> prof_cnt1{0};
    const bool do_prof1 = prof1 && (prof_cnt1.fetch_add(1, std::memory_order_relaxed) == 5);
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
            cudaEventRecord(ev[1], st1);
            if (!L.moe) {
                e1->rows_of_ = nullptr;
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
            e1->rows_of_ = nullptr;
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
        float* lg = (eval_logits_dst && n == 1) ? e1->logits_ : e1->wlogits_;
        e1->output_rows(0, n, e1->xn_);
        e1->lin(e1->output_, e1->xn_, lg, n);
        e1->finish_logits(lg, n);
        if (picks && e1->d_picks_ && e1->h_picks_) {
            size_t lds_b = 0;
            void* lds = gm::imma_lookup_decode_scratch(e1, &lds_b);
            if (!(lds && gm::likeliest_rows_musa(lg, e1->n_vocab_, n, e1->d_picks_,
                                                 lds, imma_work_scratch_bytes(lds_b), e1->st_))) {
                likeliest_rows(lg, e1->n_vocab_, n, e1->d_picks_, e1->st_);
            }
            (void)cudaMemcpyAsync(e1->h_picks_, e1->d_picks_, size_t(n) * sizeof(*e1->h_picks_),
                                  cudaMemcpyDeviceToHost, st1);
        } else {
            float* h_dst = (eval_logits_dst && n == 1) ? e1->h_logits_ : e1->h_wlogits_;
            (void)cudaMemcpyAsync(h_dst, lg, size_t(n) * size_t(e1->n_vocab_) * sizeof(float),
                                  cudaMemcpyDeviceToHost, st1);
        }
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
            e1->moe_card(L, il, n, false, -1, 0, false);
            const int nxt = e1->next_layer(il);
            g_allow_defer_moe_combine =
                (q4_1 != nullptr && !q4_1->df2_ && !q4_1->opt_.dump &&
                 (nxt < e1->hi_ ? (nxt < int(q4_1->blocks_.size()) && !q4_1->blocks_[size_t(nxt)].has_ple) : true));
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
        sym_pp_gpu1_tail_logits(e1, n, picks, eval_logits_dst, st1);
    });

    for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
        if (e1->layers_[size_t(il)].moe) e1->stats_.gpu_experts += int64_t(n) * int64_t(e1->n_used_);
    }
    for (int i = 0; i < n; ++i) {
        e1->hold(seqs[i]);
        e1->pos_ = at[size_t(i)] + 1;
        e1->ahead_pos_ = -1;
    }
    e1->stats_.tokens += n;
    return true;
}

// Seam for 3-arg Engine::step(seqs, tokens, n):
//   - Fixes GPU0 missing Whole-Pass Graph + uses 2-Engine Direct DMA D2D handoff!
//   - For n >= 2 under Plan A (non-EP2), overlaps G0 stage1 on GPU1 with G1 stage0 on GPU0!
void musa_sym_pp_step3(Engine* e0, const int* seqs, const int32_t* tokens, int n) {
    if (!sym_pp_can_take_pair(e0, n)) {
        original_sym_step3(e0, seqs, tokens, n);
        return;
    }
    sym_pp_tel().step3_hits.fetch_add(1, std::memory_order_relaxed);
    Engine* e1 = e0->next_.get();
    // Propagate step_picks_ when set on e0 or e1 (note: upstream Engine::step_picks() sets step_picks_ = !next_).
    const bool picks = (std::exchange(e0->step_picks_, false) || std::exchange(e1->step_picks_, false)) &&
                       (e1->d_picks_ != nullptr);
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    // For n == 1 or under symmetric EP=2 (where both GPUs cooperate inside every layer), run single beat.
    if (n == 1 || gm::sym_ep2_is_ready()) {
        if (!sym_pp_launch_stage0(e0, seqs, tokens, n, /*slot=*/0, /*prev_slot=*/-1, /*allow_graph=*/true)) {
            cudaSetDevice(prev_dev);
            original_sym_step3(e0, seqs, tokens, n);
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
            original_sym_step3(e0, seqs, tokens, n);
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

    if (!sym_pp_launch_stage0(e0, seqs, tokens, m0, /*slot=*/0, /*prev_slot=*/-1, true) ||
        !sym_pp_launch_stage1(e1, seqs, tokens, m0, /*slot=*/0, picks, false, true) ||
        !sym_pp_launch_stage0(e0, seqs + m0, tokens + m0, m1, /*slot=*/1, /*prev_slot=*/0, true)) {
        cudaSetDevice(prev_dev);
        original_sym_step3(e0, seqs, tokens, n);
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
        original_sym_step3(e0, seqs, tokens, n);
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
void musa_sym_pp_eval(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    sym_fast_picks_clear_window();
    if (const char* dbg = std::getenv("HERD_DEBUG"); dbg && std::strcmp(dbg, "1") == 0) {
        static std::atomic<int> seen{0};
        if (n == 1 && seen.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "[herd-sym-pp] ENTER musa_sym_pp_eval(n=%d, want=%d, e0=%p)\n", n, int(want_logits), (void*)e0);
        }
    }
    if (n != 1 || !want_logits || !sym_pp_can_take_pair(e0, 1) ||
        e0->draft_ || (e0->next_->draft_ && !musa_sym_pp_draft_enabled()) || e0->image_at(e0->pos_)) {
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

    if (!sym_pp_launch_stage0(e0, &seq, tokens, 1, /*slot=*/0, /*prev_slot=*/-1, /*allow_graph=*/true)) {
        cudaSetDevice(prev_dev);
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
    const bool ep2_on = gm::sym_ep2_is_ready();
    if (ep2_on) {
        // MTT S80 hardware invariant: drain GPU1 ep_peer_st[1] before starting GPU1 e1->st_ wait_flag!
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        gm::sym_ep2_sync_peer(1);
    }
    if (!sym_pp_launch_stage1(e1, &seq, tokens, 1, /*slot=*/0, eff_picks, /*eval_dst=*/true, /*allow_graph=*/true)) {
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
        e->moe_card(L, il, t, false, -1, 0, false);
        g_allow_defer_moe_combine = allow_defer;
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
//     fused argmax / likeliest_rows_musa + 8B*t D2H ALL inside the graph (with per-slot out_row_off!)
bool sym_pp_window_stage0(Engine* e0, const int32_t* tokens, int t, float* host_pass_dst,
                          int slot = 0, int prev_slot = -1, float* snap_dst = nullptr, int snap_key = 0) {
    cudaSetDevice(0);
    e0->end_read();
    e0->cover(e0->pos_ + t);

    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    const size_t r_bytes = size_t(t) * r_row * sizeof(float);
    float* h_r = gm::sym_pp_host_r(slot, size_t(t) * r_row);
    long long* h_at = gm::sym_pp_host_at(0, slot, size_t(t) * 2u);
    if (!h_r || !h_at) return false;

    gm::sym_pp_wait_h2d_done(0, slot);
    const float scale = e0->embed_scale();
    for (int i = 0; i < t; ++i) {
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
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(5 + (e0->hi_ - e0->lo_)));
        wkey.push_back(0x53594D20); // 'SYM ' window GPU0 namespace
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
            const bool allow_defer =
                (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                 !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !q4_0->opt_.dump);
            sym_pp_window_moe_layer(e0, L, il, t, allow_defer);
        }
        flush_pending_moe_combine();
    });

    if (!gm::sym_pp_send_r_async(slot, e0->r_, r_bytes, e0->st_, host_pass_dst)) return false;

    for (int il = e0->lo_; il < e0->hi_; il = e0->next_layer(il)) {
        if (e0->layers_[size_t(il)].moe) e0->stats_.gpu_experts += int64_t(t) * int64_t(e0->n_used_);
    }
    std::copy(tokens, tokens + t, e0->win_tok_);
    e0->win_ = t;
    return true;
}

bool sym_pp_window_stage1(Engine* e1, const int32_t* tokens, int t, bool picks,
                          int slot = 0, int out_row_off = 0, float* snap_dst = nullptr, int snap_key = 0) {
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

    e1->begin_step(tokens, t);

    bool whole_ok = e1->opt_.graphs && !e1->prompt_scratch_ && e1->can_record(t);
    for (int il = e1->lo_; il < e1->hi_ && whole_ok; ++il) {
        const Layer& L = e1->layers_[size_t(il)];
        whole_ok = L.fixed && (!L.moe || (L.card == 1 && !e1->batched(L, t)));
    }
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.reserve(size_t(6 + (e1->hi_ - e1->lo_)));
        wkey.push_back(0x53594D30 | (picks ? 1 : 0) | (e1->draft_ ? 4 : 0)); // 'SYM0' window GPU1 namespace
        wkey.push_back(t);
        wkey.push_back(int(snap_bits));
        wkey.push_back(e1->bound_);
        wkey.push_back((out_row_off << 8) | (snap_key & 0xFF));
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
            const bool allow_defer =
                (q4_1 != nullptr && !q4_1->df2_ && !q4_1->opt_.dump &&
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
        sym_pp_gpu1_tail_logits(e1, t, picks, /*eval_logits_dst=*/false, st1, out_row_off);
    });

    for (int il = e1->lo_; il < e1->hi_; il = e1->next_layer(il)) {
        if (e1->layers_[size_t(il)].moe) e1->stats_.gpu_experts += int64_t(t) * int64_t(e1->n_used_);
    }
    std::copy(tokens, tokens + t, e1->win_tok_);
    e1->win_ = t;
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
                                    int dst_slot, int host_slot) {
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

    // Protect pinned host staging buffer e->h_r_ across multi-slot async draft_many launches.
    const int hr_cap = std::max(1, e->rows_);
    const int hr_slot = (host_slot >= 0) ? (host_slot % hr_cap) : 0;
    if (!e->ev_hr_) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) e->ev_hr_ = ev;
    } else if (host_slot <= 0 || host_slot >= hr_cap) {
        (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
    }
    float* h_r_ptr = e->h_r_ + size_t(hr_slot) * e_row;
    e->input(token, pos, h_r_ptr);
    if (cudaMemcpyAsync(e->cur_, h_r_ptr, e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (e->ev_hr_) (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);

    // Update device-side (pos, turn) in e->at_ OUTSIDE the graph via 2-slot pinned staging.
    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = (host_slot >= 0) ? (host_slot & 1) : 0;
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
    const bool allow_graph = musa_draft_graph_enabled() && e->opt_.graphs && !e->prompt_scratch_ &&
                             e->can_record(1) && (pos < e->room(1)) && (h_at != nullptr);
    std::vector<int> wkey;
    if (allow_graph) {
        wkey.reserve(7);
        wkey.push_back(0x44524654); // 'DRFT' Whole-Draft Graph namespace
        wkey.push_back(e->bound_);
        wkey.push_back((i == 0) ? 0 : 1);
        wkey.push_back(e->head_key(il, 1));
        wkey.push_back(dr);
        wkey.push_back(dst_slot);
        wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    }

    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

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
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();
        (void)cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);

        if (!gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst,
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
        (void)cudaMemcpyAsync(h_dst, d_dst, sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
    });
    return true;
}

// Wave L5: Whole-Draft-Rows MUSA Graph for Qwen4::draft_rows + 2-slot ping-pong h_r_ staging!
// Captures keep(2) hit commit path (eh_concat + d_proj + gr_read + block_rows + hn copy) into 1 cached
// GPU1 MUSA Graph, while alternating 2 h_r_ slots so CPU embedding staging never stalls on ev_hr_!
struct MusaDraftRowsHrRing {
    cudaEvent_t ev[2] = {nullptr, nullptr};
    int next_slot = 0;
};

MusaDraftRowsHrRing& draft_rows_hr_ring(int dev) noexcept {
    static MusaDraftRowsHrRing ring[2];
    return ring[(dev != 0) ? 1 : 0];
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
        if (tok < 0 || tok >= e->n_vocab_ || e->image_at(e->pos_ + first + j)) {
            original_q4_draft_rows(e, tokens, first, n);
            return;
        }
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    auto& ring = draft_rows_hr_ring(dev_idx);
    const bool two_slot_ok = (e->rows_ >= kDraftRowsHrBase + 2 * kDraftRowsMaxM);
    const int hr_slot = two_slot_ok ? (ring.next_slot & 1) : 0;
    long long* h_at = gm::sym_pp_host_at(dev_idx, hr_slot, size_t(m) * 2u);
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
    if (!ring.ev[hr_slot]) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) ring.ev[hr_slot] = ev;
    } else {
        (void)cudaEventSynchronize(ring.ev[hr_slot]);
    }
    // When falling back to shared low slot 0 (rows_ < 12), sync e->ev_hr_ against draft_step / draft_input_q4.
    if (!two_slot_ok && e->ev_hr_) {
        (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
    }
    const size_t hr_row_off = two_slot_ok ? size_t(kDraftRowsHrBase + hr_slot * kDraftRowsMaxM) : 0u;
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
    if (ring.ev[hr_slot]) (void)cudaEventRecord(ring.ev[hr_slot], st);
    if (!two_slot_ok && e->ev_hr_) (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);
    if (two_slot_ok) ring.next_slot ^= 1;

    // Stage device-side (pos, turn) OUTSIDE the graph using the matching ping-pong slot hr_slot!
    gm::sym_pp_wait_h2d_done(dev_idx, hr_slot);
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
    gm::sym_pp_mark_h2d_done(dev_idx, hr_slot, e->st_);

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

int32_t musa_sym_pp_draft(Engine* e, int32_t token, int i, float* prob) {
    if (!e) return original_sym_draft(e, token, i, prob);
    if (e->next_) return e->next_->draft(token, i, prob);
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
    if (!sym_pp_draft_step_fused_argmax(q4, token, i, e->d_picks_, e->h_picks_, /*dst_slot=*/0, /*host_slot=*/0)) {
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

void musa_sym_pp_draft_many(Engine* e0, const int* seqs, const int32_t* tokens, int n, int32_t* guesses) {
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
                                                     slot_off, slot_off))) {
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
        original_sym_step4(e0, seqs, tokens, n, guesses);
        return;
    }
    Engine* e1 = e0->next_.get();
    if (!e1 || e0->draft_ || !e1->draft_ || e0->opt_.window < 2 || e1->opt_.window < 2 ||
        e0->card_rows() < 2 * e0->n_used_ || e1->card_rows() < 2 * e1->n_used_) {
        original_sym_step4(e0, seqs, tokens, n, guesses);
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
            original_sym_step4(e0, seqs, tokens, n, guesses);
            return;
        }
        const int64_t p0 = (s == e0->bound_) ? e0->pos_ : e0->seqs_[size_t(s)].pos;
        const int64_t p1 = (s == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(s)].pos;
        const int wlen = (guesses[i] >= 0) ? 2 : 1;
        if (p0 != p1 || p0 + wlen > e0->opt_.max_context || p1 + wlen > e1->opt_.max_context) {
            original_sym_step4(e0, seqs, tokens, n, guesses);
            return;
        }
        for (int j = 0; j < wlen; ++j) {
            if (e0->image_at(p0 + j)) {
                original_sym_step4(e0, seqs, tokens, n, guesses);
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
                    original_sym_step4(e0, seqs, tokens, n, guesses);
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
                    original_sym_step4(e0, seqs, tokens, n, guesses);
                    return;
                }
            }
            ++snap_used;
        }
        total_rows += wlen;
        pend.entries.push_back(ent);
    }
    if (total_rows > e1->wlogits_rows_) {
        original_sym_step4(e0, seqs, tokens, n, guesses);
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

    for (int i = 0; i < n; ++i) {
        const auto& ent = pend.entries[size_t(i)];
        const int slot = i & 1;
        const int prev_slot = (i > 0) ? ((i - 1) & 1) : -1;
        // For n >= 3, wait until GPU1 finished consuming inbox1[slot] from two beats ago before overwriting it.
        if (i >= 2) {
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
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
                original_sym_step4(e0, seqs, tokens, n, guesses);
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

void musa_sym_pp_window(Engine* e0, const int32_t* tokens, int t) {
    sym_fast_picks_clear_window();
    if (!e0 || !tokens || t < 2 || t > e0->opt_.window || !sym_pp_can_take_pair(e0, t)) {
        original_sym_window(e0, tokens, t);
        return;
    }
    Engine* e1 = e0->next_.get();
    if (!e1 || e0->draft_ || (e1->draft_ && !musa_sym_pp_draft_enabled()) || e0->fuse_draft_ || e1->fuse_draft_ ||
        e0->carry_rows() != 0 || e1->carry_rows() != 0 ||
        e0->bound_ != e1->bound_ || e0->pos_ != e1->pos_ ||
        e0->pos_ + t > e0->opt_.max_context || e1->pos_ + t > e1->opt_.max_context ||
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

    if (!sym_pp_window_stage0(e0, tokens, t, pass_dst)) {
        e0->recorded_ = e0->recorded_ || prev_rec0;
        e1->recorded_ = e1->recorded_ || prev_rec1;
        if (picks) { e0->eval_picks_ = true; e1->eval_picks_ = true; }
        cudaSetDevice(prev_dev);
        original_sym_window(e0, tokens, t);
        return;
    }
    if (pass_dst) {
        e1->pass_ = pass_dst;
        e1->pass_at_ = e0->pos_;
        e1->pass_n_ = t;
    }
    const bool ep2_on = gm::sym_ep2_is_ready();
    if (ep2_on) {
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        gm::sym_ep2_sync_peer(1);
    }
    if (!sym_pp_window_stage1(e1, tokens, t, eff_picks)) {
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
        {"_ZN6strata4poly6Engine6windowEPKii", "grouped-moe.musa-sym-pp-window", herd::raw(&musa_sym_pp_window), reinterpret_cast<void**>(&original_sym_window), Pad::compiler},
        {"_ZN6strata4poly6Engine5draftEiiPf", "grouped-moe.musa-sym-pp-draft", herd::raw(&musa_sym_pp_draft), reinterpret_cast<void**>(&original_sym_draft), Pad::compiler},
        {"_ZN6strata4poly5Qwen410draft_stepEii", "grouped-moe.qwen4-draft-step", herd::raw(&musa_q4_draft_step), reinterpret_cast<void**>(&original_q4_draft_step), Pad::compiler},
        {"_ZN6strata4poly5Qwen410draft_rowsEPKiii", "grouped-moe.qwen4-draft-rows", herd::raw(&musa_q4_draft_rows), reinterpret_cast<void**>(&original_q4_draft_rows), Pad::compiler},
        {"_ZN6strata4poly11most_likelyEPKfi", "grouped-moe.musa-most-likely", herd::raw(&musa_most_likely), reinterpret_cast<void**>(&original_most_likely), Pad::compiler},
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

// Wave L3B: 2-Stream Cross-Step Continuous Tik-Tok + MTP Pipeline for BGEN --batch-mtp!
// Overlaps GPU1 [stage1(cur, picks=true) -> keep1(cur) + Whole-Draft Graph(cur)] with GPU0 [stage0(other) -> keep0(cur) + stage0(cur)],
// using a lightweight GPU1 ev_dr event (~0.8 ms) so host never stalls on stage1(other) (~10 ms) -> ~95% dual-S80 utilization!
bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    static const bool bgen_mtp_tiktok_on = [] {
        const char* v = std::getenv("HERD_MUSA_BGEN_MTP_TIKTOK");
        return !(v && v[0] == '0');
    }();
    const int burst = sym_tiktok_burst();
    if (!bgen_mtp_tiktok_on || !musa_batch_mtp_enabled() || active_b.size() != 2 ||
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
        int32_t toks[2] = {0, 0};
        int wlen = 1;
        float* snap0 = nullptr;
        float* snap1 = nullptr;
        int snap_key = 0;
    };
    auto seq_has_image = [&](int s, int64_t row) noexcept -> bool {
        if (s == e0.bound_) return e0.image_at(row) != nullptr;
        for (const auto& im : e0.seqs_[size_t(s)].images) {
            if (row >= im.at && row < im.at + im.n) return true;
        }
        return false;
    };

    TikMtpSlot S[2]{};
    for (int idx = 0; idx < 2; ++idx) {
        const int b = active_b[size_t(idx)];
        const int s = b + 1;
        if (s < 0 || s >= e0.sequences() || s >= e1->sequences()) return false;
        const int64_t p0 = (s == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(s)].pos;
        const int64_t p1 = (s == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(s)].pos;
        if (p0 != p1 || p0 + 2 > e0.opt_.max_context || p1 + 2 > e1->opt_.max_context ||
            seq_has_image(s, p0) || seq_has_image(s, p0 + 1)) {
            return false;
        }
        S[idx].b = b;
        S[idx].seq = s;
        S[idx].snap0 = (e0.rec_n_ > 0) ? (e0.step_snap_ + size_t(s) * size_t(e0.rec_n_)) : nullptr;
        S[idx].snap1 = (e1->rec_n_ > 0) ? (e1->step_snap_ + size_t(s) * size_t(e1->rec_n_)) : nullptr;
        S[idx].snap_key = 0x100 + s;
    }

    const bool prev_rec0 = std::exchange(e0.recorded_, false);
    const bool prev_rec1 = std::exchange(e1->recorded_, false);
    const int home0 = e0.bound_;
    const int home1 = e1->bound_;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaStream_t st0 = static_cast<cudaStream_t>(e0.st_);
    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    cudaEvent_t ev_dr = nullptr;
    cudaSetDevice(1);
    if (cudaEventCreateWithFlags(&ev_dr, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        e0.recorded_ = e0.recorded_ || prev_rec0;
        e1->recorded_ = e1->recorded_ || prev_rec1;
        cudaSetDevice(prev_dev);
        return false;
    }

    struct CleanupGuard {
        strata::poly::Engine* e0p;
        strata::poly::Engine* e1p;
        int h0, h1, pdev;
        bool pr0, pr1;
        cudaEvent_t ev;
        ~CleanupGuard() {
            cudaSetDevice(1);
            if (ev) (void)cudaEventDestroy(ev);
            try { e1p->hold(h1); } catch (...) {}
            cudaSetDevice(0);
            try { e0p->hold(h0); } catch (...) {}
            e0p->recorded_ = e0p->recorded_ || pr0;
            e1p->recorded_ = e1p->recorded_ || pr1;
            cudaSetDevice(pdev);
        }
    } cg{&e0, e1, home0, home1, prev_dev, prev_rec0, prev_rec1, ev_dr};

    auto* q4_1 = dynamic_cast<strata::poly::Qwen4*>(e1);
    size_t lds_b = 0;
    void* lds = imma_lookup_decode_scratch(e1, &lds_b);
    const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));

    auto can_guess_next = [&](const SymSlotLayout& sl, int64_t pos) noexcept -> bool {
        return sl.active && !sl.stop &&
               (sl.produced + 1 < sl.max_new) &&
               (static_cast<long long>(sl.held.size()) + 3 <= e0.max_context()) &&
               (pos + 2 <= e0.opt_.max_context) &&
               !e1->image_at(pos) && !e1->image_at(pos + 1);
    };

    auto launch_draft_slot = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark) -> bool {
        const SymSlotLayout& sl = slots[S[idx].b];
        cudaSetDevice(1);
        e1->hold(S[idx].seq);
        if (!can_guess_next(sl, e1->pos_)) return false;
        e1->cover(e1->pos_ + 1);
        if (!(q4_1 && sym_pp_draft_step_fused_argmax(q4_1, sl.next, 0,
                                                     e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,
                                                     dst_off, host_slot))) {
            e1->draft_step(sl.next, 0);
            if (!(lds && likeliest_rows_musa(e1->logits_, dr, 1, e1->d_picks_ + dst_off,
                                             lds, imma_work_scratch_bytes(lds_b), e1->st_))) {
                strata::poly::likeliest(e1->logits_, dr, e1->d_picks_ + dst_off, e1->st_);
            }
            (void)cudaMemcpyAsync(e1->h_picks_ + dst_off, e1->d_picks_ + dst_off,
                                  sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1);
        }
        e1->ahead_pos_ = e1->pos_;
        e1->ahead_tok_ = sl.next;
        if (ev_mark) (void)cudaEventRecord(ev_mark, st1);
        return true;
    };

    auto keep_gpu0 = [&](int idx, int kept) {
        cudaSetDevice(0);
        e0.hold(S[idx].seq);
        if (kept < S[idx].wlen) {
            if (e0.rec_n_ > 0 && S[idx].snap0) {
                (void)cudaMemcpyAsync(e0.state_, S[idx].snap0, size_t(e0.rec_n_) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, st0);
            }
            e0.on_keep_truncate(e0.pos_ + 1, kept, S[idx].wlen);
        }
        e0.on_keep(e0.pos_, kept);
        e0.on_after_keep(e0.pos_ + kept);
        e0.pos_ += kept;
        e0.ahead_pos_ = -1;
        e0.stats_.tokens += kept;
        e0.win_ = 0;
    };

    auto keep_gpu1 = [&](int idx, int kept) {
        cudaSetDevice(1);
        e1->hold(S[idx].seq);
        if (kept < S[idx].wlen) {
            if (e1->rec_n_ > 0 && S[idx].snap1) {
                (void)cudaMemcpyAsync(e1->state_, S[idx].snap1, size_t(e1->rec_n_) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, st1);
            }
            e1->on_keep_truncate(e1->pos_ + 1, kept, S[idx].wlen);
        }
        if (e1->draft_) {
            const int first = (e1->ahead_pos_ == e1->pos_ && S[idx].toks[0] == e1->ahead_tok_) ? 1 : 0;
            e1->draft_rows(S[idx].toks, first, kept);
        }
        e1->on_keep(e1->pos_, kept);
        e1->on_after_keep(e1->pos_ + kept);
        e1->pos_ += kept;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += kept;
        e1->win_ = 0;
    };

    auto emit_mtp_slot = [&](int idx, int& out_kept) {
        SymSlotLayout& sl = slots[S[idx].b];
        auto emit_one = [&](int32_t tok) -> bool {
            ++sl.produced;
            std::printf("BT %d %d\n", S[idx].b, int(tok));
            const char* fin = is_eos_fn(session, tok) ? "stop"
                              : sl.stop ? "cancel"
                              : sl.produced >= sl.max_new ? "length"
                              : static_cast<long long>(sl.held.size()) + 2 > e0.max_context() ? "length"
                              : nullptr;
            if (fin) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - sl.t0)
                                      .count();
                std::printf("BDONE %d %lld %s %.1f\n", S[idx].b, sl.produced, fin, ms);
                sl.active = false;
                return false;
            }
            return true;
        };

        sl.held.push_back(S[idx].toks[0]);
        out_kept = 1;
        int32_t t = e1->h_picks_[0].token;
        const bool alive0 = emit_one(t);
        if (alive0 && S[idx].wlen == 2 && t == S[idx].toks[1]) {
            sl.held.push_back(t);
            out_kept = 2;
            t = e1->h_picks_[1].token;
            (void)emit_one(t);
        }
        sl.next = t;
        std::fflush(stdout);
    };

    try {
        // Prime: batch-draft initial guesses for both slots on GPU1 with a single sync.
        cudaSetDevice(1);
        e1->end_read();
        const bool dr0 = launch_draft_slot(0, 0, 0, nullptr);
        const bool dr1 = launch_draft_slot(1, 1, 1, nullptr);
        if (dr0 || dr1) (void)cudaStreamSynchronize(st1);
        const int32_t g0 = dr0 ? e1->h_picks_[0].token : -1;
        const int32_t g1 = dr1 ? e1->h_picks_[1].token : -1;
        S[0].toks[0] = slots[S[0].b].next; S[0].toks[1] = (g0 >= 0) ? g0 : 0; S[0].wlen = (g0 >= 0) ? 2 : 1;
        S[1].toks[0] = slots[S[1].b].next; S[1].toks[1] = (g1 >= 0) ? g1 : 0; S[1].wlen = (g1 >= 0) ? 2 : 1;

        // Prime Beat 0: GPU0 runs S[0] -> GPU1 runs S[0] CONCURRENTLY with GPU0 running S[1]!
        cudaSetDevice(0);
        e0.hold(S[0].seq);
        if (!sym_pp_window_stage0(&e0, S[0].toks, S[0].wlen, nullptr, 0, -1, S[0].snap0, S[0].snap_key)) {
            return false;
        }
        cudaSetDevice(1);
        e1->hold(S[0].seq);
        if (!sym_pp_window_stage1(e1, S[0].toks, S[0].wlen, /*picks=*/true, 0, 0, S[0].snap1, S[0].snap_key)) {
            cudaSetDevice(0);
            e0.hold(S[0].seq);
            if (S[0].wlen > 1 && e0.rec_n_ > 0 && S[0].snap0) {
                (void)cudaMemcpyAsync(e0.state_, S[0].snap0, size_t(e0.rec_n_) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, st0);
            }
            e0.win_ = 0;
            (void)cudaStreamSynchronize(st0);
            return false;
        }
        cudaSetDevice(0);
        e0.hold(S[1].seq);
        if (!sym_pp_window_stage0(&e0, S[1].toks, S[1].wlen, nullptr, 1, 0, S[1].snap0, S[1].snap_key)) {
            cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
            int k0 = 1;
            emit_mtp_slot(0, k0);
            keep_gpu1(0, k0);
            keep_gpu0(0, k0);
            cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
            cudaSetDevice(0); (void)cudaStreamSynchronize(st0);
            return true;
        }

        int cur = 0;
        int other = 1;
        int rounds_done = 0;
        const int max_beats = std::max(1, burst * 2 - 1);

        // Steady Cross-Step Tik-Tok + MTP Beats:
        // GPU1 runs [keep1(cur) + draft_graph(cur) -> stage1(other)] while GPU0 runs [stage0(other) -> keep0(cur) + stage0(cur)]!
        for (int beat = 0; beat < max_beats; ++beat) {
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(st1);
            int kept_cur = 1;
            emit_mtp_slot(cur, kept_cur);

            keep_gpu1(cur, kept_cur);
            const SymSlotLayout& sl_cur = slots[S[cur].b];
            const bool want_next_cur = (beat + 1 < max_beats) && sl_cur.active && !sl_cur.stop &&
                                       (e1->pos_ + 1 <= e1->opt_.max_context) && !e1->image_at(e1->pos_);
            // Write draft(cur) into disjoint pick slot 2 (stage1(other) writes [0..1]) and host_slot=cur (stage1 uses other)!
            const bool has_dr = want_next_cur ? launch_draft_slot(cur, 2, cur, ev_dr) : false;

            // Immediately enqueue stage1(other) onto GPU1 behind ev_dr (0 wait for GPU1!)
            cudaSetDevice(1);
            e1->hold(S[other].seq);
            const bool st1_other_ok = sym_pp_window_stage1(
                e1, S[other].toks, S[other].wlen, /*picks=*/true, other, 0, S[other].snap1, S[other].snap_key);

            // Only wait on ev_dr (~0.8 ms keep1+draft), NEVER on stage1(other) (~10 ms)!
            int32_t g_next = -1;
            if (has_dr) {
                cudaSetDevice(1);
                (void)cudaEventSynchronize(ev_dr);
                g_next = e1->h_picks_[2].token;
            }

            keep_gpu0(cur, kept_cur);
            ++rounds_done;

            if (!st1_other_ok) {
                cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
                cudaSetDevice(0); (void)cudaStreamSynchronize(st0);
                throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: GPU1 stage1 failed");
            }
            if (!want_next_cur) break;

            S[cur].toks[0] = sl_cur.next;
            S[cur].toks[1] = (g_next >= 0) ? g_next : 0;
            S[cur].wlen = (g_next >= 0) ? 2 : 1;

            cudaSetDevice(0);
            e0.hold(S[cur].seq);
            if (!sym_pp_window_stage0(&e0, S[cur].toks, S[cur].wlen, nullptr, cur, other, S[cur].snap0, S[cur].snap_key)) {
                break; // Drain in-flight other cleanly below!
            }
            std::swap(cur, other);
        }

        // Clean Drain: finish the single in-flight other slot on GPU1 + commit keep on both GPUs!
        cudaSetDevice(1);
        (void)cudaStreamSynchronize(st1);
        int kept_other = 1;
        emit_mtp_slot(other, kept_other);
        keep_gpu1(other, kept_other);
        keep_gpu0(other, kept_other);
        cudaSetDevice(1);
        (void)cudaStreamSynchronize(st1);
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(st0);
        sym_pp_tel().bgen_beats.fetch_add(uint64_t(rounds_done + 1), std::memory_order_relaxed);
        return true;
    } catch (const std::exception& err) {
        cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
        cudaSetDevice(0); (void)cudaStreamSynchronize(st0);
        std::fprintf(stderr, "[herd-sym-pp] bgen MTP Tik-Tok fallback after error: %s\n", err.what());
        return false;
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
bool musa_sym_pp_bgen_step(strata::poly::Engine& e0, void* session,
                           const void* slots_vec, int slot_count,
                           bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    if (const char* dbg = std::getenv("HERD_DEBUG"); dbg && std::strcmp(dbg, "1") == 0) {
        static std::atomic<int> seen{0};
        if (seen.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::fprintf(stderr, "[herd-sym-pp] ENTER musa_sym_pp_bgen_step(slots=%d, e0=%p)\n", slot_count, (void*)&e0);
        }
    }
    if (!slots_vec || !is_eos_fn || slot_count < 1 || !sym_pp_can_take_pair(&e0, slot_count)) return false;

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
extern "C" __attribute__((visibility("default"))) void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept {
    auto* e = static_cast<strata::poly::Engine*>(engine_ptr);
    if (!e) return;

    static std::atomic<bool> s_sym_pp_ever_active{false};
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);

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
#endif

HERD_MODULE(grouped_moe, "grouped-moe", "Grouped experts, fused routing and batched products on HIP and CUDA", nullptr,
            false, nullptr, register_seams, nullptr)
