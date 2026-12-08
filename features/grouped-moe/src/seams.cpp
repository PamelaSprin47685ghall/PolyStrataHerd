#include "grouped.hpp"
#include "decode.hpp"
#include "hook_pad.hpp"
#include "prefill.hpp"

#include <herd/patch.hpp>
#include "qwen35.hpp"
#include "qwen4.hpp"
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
constexpr int ggml_f32 = 0, ggml_q8_0 = 8, ggml_q4_K = 12, ggml_q5_K = 13, ggml_q6_K = 14;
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
    if (model != Family::none && gm::cuda_prefill_i8(type, w, stride, n, k, x, rows, bounds, experts, max_rows, ids, y, ld,
                                              stream, from, offsets)) {
        trace_launch(model, 2, type, 0);
        return true;
    }
    return original_i8_prefill(type, w, stride, n, k, x, rows, bounds, experts, max_rows, ids, y, ld, stream, from, offsets);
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
#if defined(STRATA_USE_HIP)
    const Layer* fused_layer = nullptr;
    int layer_index = 0;
    int assignments = 0;
    bool gate_up_fused = false;
#else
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
#if defined(STRATA_USE_HIP)
    const bool native_scalar = rows == 1;
#else
    const bool native_scalar = rows == 1;
#endif
    if (native_scalar || rows < 1 || rows > gm::max_rows || count > gm::max_assignments)
        return original_moe(e, layer, index, rows, defer_active, prev_il, prev_pass, defer_cur);
    // A one-row route cannot reuse weights between token rows. Keep its
    // native reduction and avoid building an empty-reuse expert grouping.
    void* buffer = rows >= 2 && count >= 2 ? e->d_grp_ : nullptr;
    const bool group_consumer = buffer &&
        (gm::routed_supported(layer.gu_type, e->n_embd_, (layer.mixed() ? 1 : 2) * e->n_ff_exp_, e->n_used_, count) ||
         (layer.mixed() && gm::routed_supported(layer.u_type, e->n_embd_, e->n_ff_exp_, e->n_used_, count)) ||
         gm::routed_supported(layer.d_type, e->n_ff_exp_, e->n_embd_, 1, count));
    RouteCohort current{e, buffer, e->d_ids_, group_consumer};
#if defined(STRATA_USE_HIP)
    const bool allow_fused = !e->lane_slots_ || dynamic_cast<Qwen4*>(e) != nullptr;
    if (e->n_used_ == 8 && allow_fused && !(e->situ_beta_ > 0) && !e->gelu_ &&
        (layer.mixed() ? gm::mixed_gate_up_supported(layer.gu_type, layer.u_type, e->n_embd_, e->n_ff_exp_, count) :
                        gm::routed_gate_up_supported(layer.gu_type, e->n_embd_, e->n_ff_exp_, count))) {
        current.fused_layer = &layer;
        current.layer_index = index;
        current.assignments = count;
    }
#else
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
        e->n_used_ != 8 || e->n_expert_ <= 128 || e->n_expert_ > 256)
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
#if defined(STRATA_USE_HIP)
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
#if defined(STRATA_USE_HIP)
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
#if defined(STRATA_USE_HIP)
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
#if defined(STRATA_USE_HIP)
    if (fused) {
        const auto scales = e->expert_scales(*layer, a.ids);
        const float limit = e->clamp_exp_[cohort->layer_index];
        if (layer->mixed())
            gm::mixed_gate_up_q8(type, layer->u_type, grouped, count, e->n_ff_exp_, layer->gu_bytes,
                                  e->q8_, limit, scales.gate, scales.up, stream);
        else
            gm::routed_gate_up_q8(type, grouped, count, e->n_ff_exp_, e->q8_, limit, scales.gate, scales.up, stream);
        cohort->gate_up_fused = true;
        trace_launch_hip(family(e), 1, type, count);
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
    return w && n > 0 && k > 0 && k % 32 == 0 && rows >= 2 && rows <= gm::max_rows &&
           native_mmvq_multi_exact() && !native_q8_0_packed_lookup(w, nullptr, nullptr, nullptr, nullptr);
}

void dense(const void* w, const void* x, float* y, int k, int n, int rows, void* stream) {
    if (x && y && stream && dense_ok(w, k, n, rows)) gm::dense(w, x, y, k, n, rows, stream);
    else original_dense(w, x, y, k, n, rows, stream);
}

bool pair(int type, const void* a, const void* b, const void* x, float* ya, float* yb,
          int k, int n, int rows, void* stream, int n2) {
    const int n_second = n2 > 0 ? n2 : n;
    if ((type == ggml_q4_K || type == ggml_q5_K || type == ggml_q6_K) &&
        a && b && x && ya && yb && stream && rows >= 2 && rows <= gm::max_rows &&
        native_mmvq_multi_exact() &&
        gm::kquant_supported(type, k, n, rows) && gm::kquant_supported(type, k, n_second, rows)) {
        gm::dense_typed(type, a, x, ya, k, n, rows, stream, b, yb, n_second);
        return true;
    }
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
    if (rows < 1 || rows > gm::max_rows || (!q8_down && !q5_down) || (q8_down && defer_sum) ||
        down.n_in != 512 || down.scale != 1.0f || gate.type != ggml_f32 || gate.n_in != gm::fp32_k ||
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
    const auto* gate_weight = static_cast<const float*>(gate.p);
    if (pair_q5) {
        gm::shared_gate_up_typed(ggml_q5_K, sh_gate.p, sh_up.p, e->xq_, e->q8_, rows, limit, e->st_,
                                 gate_weight, e->xn_, e->sg_, defer_sum);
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
    if (pair_q8) {
        gm::shared_gate_up_typed(ggml_q8_0, sh_gate.p, sh_up.p, e->xq_, e->q8_, rows, limit, e->st_,
                                 gate_weight, e->xn_, e->sg_, false);
    } else {
        e->lin_pair(sh_gate, sh_up, e->xn_, e->g_, e->u_, rows, e->xq_);
        gm::shared_swiglu_q8(e->g_, e->u_, e->q8_, down.n_in, rows, limit, e->st_, gate_weight, e->xn_, e->sg_);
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

void q4_shared(Qwen4* e, const Layer& layer, int index, int rows) {
    shared_impl(e, layer, index, rows, original_q4_shared, e->moe_sum_later(rows));
}

#if defined(STRATA_USE_HIP)
bool routed_prefill(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                    const int32_t* bounds, int matrices, int max_rows, const int32_t* ids, float* y, int64_t ld,
                    void* stream, const int32_t* from, const int64_t* offsets) {
    const bool gate_up = k == 2048 && (n == 1024 || n == 512);
    const bool down = k == 512 && n == 2048;
    const bool iq3 = (type == 18 || type == 21) && (gate_up || down);
    const bool iq2 = (type == 17 || type == 22) && (gate_up || down);
    // These tiles keep the stock accumulation order without its LDS/VGPR pressure.
    if ((iq3 || iq2) && bounds && max_rows > 16 &&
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
    const bool kquant = (w.type == ggml_q4_K || w.type == ggml_q5_K || w.type == ggml_q6_K) &&
                        w.scale == 1.0f && (rows_per_x == 0 || rows_per_x == w.n_out) &&
                        rows >= 2 && rows <= gm::max_rows &&
                        native_mmvq_multi_exact() &&
                        gm::kquant_supported(w.type, w.n_in, w.n_out, rows);
    if (!kquant && (w.type != ggml_q8_0 || rows <= 8 || !dense_ok(w.p, w.n_in, w.n_out, rows))) {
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
    const bool same_q8 = a.type == ggml_q8_0 && b.type == ggml_q8_0 && rows > 8 &&
        dense_ok(a.p, a.n_in, a.n_out, rows) && dense_ok(b.p, b.n_in, b.n_out, rows);
    const bool same_kq = (a.type == ggml_q4_K || a.type == ggml_q5_K || a.type == ggml_q6_K) &&
        a.type == b.type && rows >= 2 && native_mmvq_multi_exact() &&
        gm::kquant_supported(a.type, a.n_in, a.n_out, rows) &&
        gm::kquant_supported(b.type, b.n_in, b.n_out, rows);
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
        {"_ZN6strata4poly6Qwen3510route_cardEiiPiPf", "grouped-moe.route-group", herd::raw(&route_card), reinterpret_cast<void**>(&original_route_card)},
        {"_ZN6strata4poly5Qwen410route_cardEiiPiPf", "grouped-moe.qwen4-route-group", herd::raw(&q4_route_card), reinterpret_cast<void**>(&original_q4_route_card)},
        {"_ZN6strata4poly8Inkling210route_cardEiiPiPf", "grouped-moe.inkling-route-group", herd::raw(&ink_route_card), reinterpret_cast<void**>(&original_ink_route_card)},
        {"_ZN6strata4poly6Engine8moe_rowsERNS0_5LayerEii", "grouped-moe.prompt", herd::raw(&moe_rows), reinterpret_cast<void**>(&original_moe_rows), Pad::compiler, true},
#if !defined(STRATA_USE_HIP)
        {"_ZN6strata7kernels17native_mmvq_slotsEiRKNS0_9MmvqSlotsEiiiPv", "grouped-moe.inkling-slots", herd::raw(&slots), reinterpret_cast<void**>(&original_slots), Pad::compiler},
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
