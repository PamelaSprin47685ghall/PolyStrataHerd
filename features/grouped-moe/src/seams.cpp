#include "grouped.hpp"
#include "decode.hpp"
#include "hook_pad.hpp"
#include "prefill.hpp"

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

void moe_rows(Engine* e, Layer& layer, int index, int rows) {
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

bool moe_card(Engine* e, Layer& layer, int index, int rows,
              bool defer_active, int prev_il, int prev_pass, bool defer_cur) {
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
        e->n_used_ != 8 || e->n_expert_ < 128 || e->n_expert_ > 256)
        return original_q4_route_card(e, il, rows, ids, weights);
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
    const bool q5_down = down.type == ggml_q5_K;
    const bool q8_down = down.type == ggml_q8_0;
    const bool gate_f32 = gate.type == ggml_f32;
    const bool gate_bf16 = gate.type == ggml_bf16;
    if (rows < 1 || rows > gm::max_rows || (!q8_down && !q5_down) || (q8_down && defer_sum) ||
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

void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in,
                     float* out_mixed, void* out_xq, float* out_inj, int n) {
    constexpr int kMmqStageRows = 32;
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != ggml_f32 && d.type != ggml_bf16 &&
               !(e->mmq_ && n >= kMmqStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (e->n_embd_ % 32 == 0);
    if (!gm::q4_gr_norm_musa(const_cast<float*>(r_in), nullptr, nullptr, static_cast<const float*>(w.norm.p),
                             e->gr_xn_, q_first ? e->q8_ : nullptr, e->n_embd_, e->hc_, n, e->rms_eps_, false, e->st_)) {
        original_q4_gr_read(e, w, r_in, out_mixed, out_xq, out_inj, n);
        return;
    }
    q4_gr_finish(e, w, q_first, out_mixed, out_xq, out_inj, n);
}

void q4_gr_read_after_write_musa(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,
                                 const float* block_out, const float* prev_inj,
                                 float* out_mixed, void* out_xq, float* out_inj, int n) {
    constexpr int kMmqStageRows = 32;
    auto needs_q8 = [&](const Dev& d) {
        return d.p && d.type != ggml_f32 && d.type != ggml_bf16 &&
               !(e->mmq_ && n >= kMmqStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (e->n_embd_ % 32 == 0);
    if (!gm::q4_gr_norm_musa(r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p), e->gr_xn_,
                             q_first ? e->q8_ : nullptr, e->n_embd_, e->hc_, n, e->rms_eps_, true, e->st_)) {
        original_q4_gr_read_after_write(e, w, r_io, block_out, prev_inj, out_mixed, out_xq, out_inj, n);
        return;
    }
    q4_gr_finish(e, w, q_first, out_mixed, out_xq, out_inj, n);
}

void q4_mul_sigmoid_q8_1_seam(const float* att, const float* qg, void* q8,
                              int head_dim, int n_head, int rows, void* stream) {
    if (gm::q4_mul_sigmoid_q8_1_musa(att, qg, q8, head_dim, n_head, rows, stream)) return;
    original_q4_mul_sigmoid_q8_1(att, qg, q8, head_dim, n_head, rows, stream);
}

void q4_moe_combine_gr_write_seam(float* r, const float* fo, const float* sg, const float* d,
                                  const float* w, const float* down_scale, const int32_t* ids,
                                  const float* inject, float* tap_out, int64_t tap_stride,
                                  int n_embd, int n_used, int hc, int rows, void* stream) {
    if (gm::q4_moe_combine_gr_write_musa(r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride,
                                         n_embd, n_used, hc, rows, stream)) return;
    original_q4_moe_combine_gr_write(r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride,
                                     n_embd, n_used, hc, rows, stream);
}

bool q4_lin_mixed(Qwen4* e, const Dev* const* ws, float* const* ys, int count, int n) {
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
    if (xq_is_half) {
        original_lin(e, w, x, y, rows, xq, rows_per_x, xq_is_half);
        return;
    }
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
    return registered;
}
} // namespace

HERD_MODULE(grouped_moe, "grouped-moe", "Grouped experts, fused routing and batched products on HIP and CUDA", nullptr,
            false, nullptr, register_seams, nullptr)
