#pragma once

#include <strata/kernels/native_mmvq.hpp>

namespace herd::grouped_moe {

constexpr int max_rows = 16;
constexpr int max_assignments = 8 * max_rows;

// A launch record lives in the engine's graph-owned group buffer. Offsets
// index the compact list of original assignment slots (route output order).
struct Groups {
    int count;
    int expert[max_assignments];
    unsigned char start[max_assignments];
    unsigned char slots[max_assignments];
    unsigned char size[max_assignments];
};
static_assert(sizeof(Groups) <= strata::kernels::kMmvqIdsGroupBytes);

void group(const int32_t* ids, int count, void* scratch, void* stream);
bool routed_supported(int type, int k, int n, int every, int count);
bool routed(int type, const strata::kernels::MmvqIds& ids, int count, int k, int n, void* stream);
bool cuda_direct(int type, const strata::kernels::MmvqSlots& args, int count, int k, int n, void* stream);
void dense(const void* w, const void* x, float* y, int k, int n, int rows, void* stream,
           const void* w2 = nullptr, float* y2 = nullptr, int n2 = 0);
bool kquant_supported(int type, int k, int n, int rows);
void dense_typed(int type, const void* w, const void* x, float* y, int k, int n, int rows, void* stream,
                 const void* w2 = nullptr, float* y2 = nullptr, int n2 = 0);
void shared_gate_up_typed(int type, const void* gate, const void* up, const void* xq, void* q, int rows,
                          float limit, void* stream, const void* gate_weights, const float* x,
                          float* sigmoid_gate, bool defer_sum, bool gate_bf16 = false);
void gated_down_typed(int type, const void* w, const void* x, float* y, int k, int n, int rows,
                      const float* gate, void* stream);
struct MixedSpec {
    int count = 0;
    int types[8] = {};
    const void* w[8] = {};
    float* y[8] = {};
    int n_out[8] = {};
};

bool mixed_typed(const MixedSpec& spec, const void* xq, int k, int rows, void* stream);

bool q4_gr_down_nofence(int w_type, const void* w_down, const void* xn_xq,
                        float* lo, void* lo_xq, float* inject,
                        int hc_dim, int hc_lr, int hc, bool fused_inj, int rows, void* stream);
bool q4_gr_up_nofence(int w_type, const void* w_up, const void* lo_xq,
                      const float* xn, float* mixed, void* mixed_xq,
                      int n_embd, int hc, int hc_lr, int rows, void* stream,
                      const float* lo_f32 = nullptr);

#if defined(__MUSA_BUILD__)
bool quantize_q8_1_musa(const float* x, void* q, int width, int cols, void* stream);
bool musa_gemv_pair(int type, const void* w1, const void* w2, const float* x,
                    float* y1, float* y2, int n_in, int n_out1, int n_out2, int rows, void* stream);
bool musa_gemv_f32(const float* w, const float* x, float* y,
                   int n_in, int n_out, int rows_per_x, int rows, void* stream);
#endif

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool q4_gr_norm_musa(float* r, const float* block_out, const float* prev_inject,
                     const float* w_norm, float* xn, void* xq,
                     int n_embd, int hc, int rows, float eps, bool write_prev, void* stream);
// Wave F3: Fused GR RMSNorm + per-stream CompactX U8 quantization (eliminates 81x fast_quant_compact_u8(8192)!).
bool q4_gr_norm_compact_musa(float* r, const float* block_out, const float* prev_inject,
                             const float* w_norm, float* xn,
                             uint32_t* seg_u32, float* seg_scales, uint32_t* seg_sums,
                             int n_embd, int hc, int rows, float eps, bool write_prev, void* stream,
                             const uint16_t* w_smooth = nullptr);
// Wave F4: Deferred previous-layer MoE combine + GR write fused directly into next-layer GR RMSNorm +
// per-stream CompactX U8 quantization (eliminates 37x q4_moe_combine_gr_write + 37x 64 KiB r_ round-trips!).
bool q4_moe_combine_gr_norm_compact_musa(float* r, const float* fo, const float* sg,
                                         const float* d, const float* w, const float* prev_inject,
                                         const float* w_norm, float* xn,
                                         uint32_t* seg_u32, float* seg_scales, uint32_t* seg_sums,
                                         int n_embd, int n_used, int hc, int rows, float eps, void* stream,
                                         const uint16_t* w_smooth = nullptr);
bool q4_mul_sigmoid_q8_1_musa(const float* att, const float* qg, void* q8,
                              int head_dim, int n_head, int rows, void* stream);
bool q4_moe_combine_gr_write_musa(float* r, const float* fo, const float* sg, const float* d,
                                  const float* w, const float* down_scale, const int32_t* ids,
                                  const float* inject, float* tap_out, int64_t tap_stride,
                                  int n_embd, int n_used, int hc, int rows, void* stream);
bool musa_route_top8(const float* logits, int n_expert, int rows,
                     int32_t* ids, float* w, void* stream, int parity_rank = -1);
// Wave H4: 64-CTA 2-pass-local + 1x64T merge likeliest_rows (162.5 us -> 46.8 us on 248,320 vocab!).
// Scratch needs rows * 64 * (sizeof(float)*2 + sizeof(int32_t)) = 768 B/row (16B aligned).
bool likeliest_rows_musa(const float* logits, int n, int rows, void* out_likeliest,
                         void* scratch, size_t scratch_bytes, void* stream);
#endif

} // namespace herd::grouped_moe
