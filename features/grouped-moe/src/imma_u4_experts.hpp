#pragma once

#include "imma_repack.hpp"
#include "rocm_tp3_route_plan.hpp"

#include <cstddef>
#include <cstdint>

namespace herd::grouped_moe {

// ============================================================================
// Wave C: MTT S80 (mp_21) In-Place Offline Per-Row LS-Optimal U4 Contig64 IMMA
//         (serves both all routed MoE experts in Engine::exp_ and Q4_K dense!)
//
// Single-copy in-place layout (ZERO duplicate weights!):
//   For each matrix [n_out x n_in] with n_in >= 256 (multiple of 256, <= 32768), n_out % 64 == 0:
//   [0 .. scales_off)           : uint4 codes[n_out/64][n_in/128][4][64]  (exact n_out*n_in/2 bytes!)
//       Each 64-row x 128-K tile is 4096 contiguous bytes = 256 uint4s (4 x 16-row sub-tiles x 64 lanes).
//       Each uint32 word inside a lane's uint4 packs TWO consecutive 16-K steps:
//         low nibble  (word & 0x0F0F0F0Fu)       -> 4 uint8s [0..15] for even 16-K step (2*p)
//         high nibble ((word >> 4) & 0x0F0F0F0Fu)-> 4 uint8s [0..15] for odd  16-K step (2*p + 1)
//       Quantization: per-row offline LS-optimal MSE-clipped UINT4 with +8 offset:
//         q in [-8, +7], u = q + 8 in [0, 15], scale = dot(w, q) / dot(q, q).
//   [scales_off .. wsums_off)   : float    scales[n_out]
//   [wsums_off  .. total_bytes) : uint32_t wsums[n_out]  (exact sum of all n_in u4 codes per row)
//
// Exact full-K IMMA bias cancellation identity (w midpoint = 8, x midpoint = 128, zero inner-loop stalls):
//   sum((w - 8) * (x - 128)) = imma_u8(w, x) - (wsum << 7) - (xsum << 3) + (n_in << 10)
//   Safe in 32-bit unsigned modular arithmetic for all n_in <= 32768 (|dot| <= 32768*8*127 < 2^31).
// ============================================================================

constexpr int kImmaU4GroupK = 256;
constexpr int kImmaU4MaxK = 32768;

inline size_t imma_u4_align16(size_t n) noexcept {
    return (n + 15u) & ~size_t(15u);
}

inline size_t imma_u4_align256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

inline bool imma_u4_eligible_shape(int n_in, int n_out) noexcept {
    return n_in >= kImmaU4GroupK && n_in <= kImmaU4MaxK && (n_in % kImmaU4GroupK) == 0 &&
           n_out >= 64 && (n_out % 64) == 0;
}

inline bool imma_u4_eligible_shape_pad(int n_in, int n_out) noexcept {
    return n_in >= kImmaU4GroupK && n_in <= kImmaU4MaxK && (n_in % kImmaU4GroupK) == 0 &&
           n_out >= 1;
}

inline size_t imma_u4_scales_off(int n_in, int n_out) noexcept {
    return imma_u4_align16((size_t(n_out) * size_t(n_in)) >> 1);
}

inline size_t imma_u4_wsums_off(int n_in, int n_out) noexcept {
    return imma_u4_align16(imma_u4_scales_off(n_in, n_out) + size_t(n_out) * sizeof(float));
}

inline size_t imma_u4_bytes(int n_in, int n_out) noexcept {
    if (!imma_u4_eligible_shape(n_in, n_out)) return 0;
    return imma_u4_align16(imma_u4_wsums_off(n_in, n_out) + size_t(n_out) * sizeof(uint32_t));
}

// Wave K (Black Magic 5B): Lossless SmoothQuant U4 tail table (uint16_t[n_in] FP16 per-input-channel
// smoothing factors appended after wsums so gr_xn / w_norm stay 100% untouched!).
inline size_t imma_u4_smooth_off(int n_in, int n_out) noexcept {
    return imma_u4_bytes(n_in, n_out);
}

inline size_t imma_u4_smooth_bytes(int n_in, int n_out) noexcept {
    const size_t base_b = imma_u4_bytes(n_in, n_out);
    if (base_b == 0) return 0;
    return imma_u4_align16(base_b + size_t(n_in) * sizeof(uint16_t));
}

// Wave I: Zero-LUT 3-Bit Symmetric Odd (2*u - 7) Per-256 Group U3_g256 (0.391 B/param, 1-cycle unsigned __dp4a!).
// Each 256-element K-group stores 96 bytes of 3-bit codes (6 x uint4) + 4 bytes packed metadata:
//   meta_u32 = uint32_t(fp16_scale_bits) | (uint32_t(wsum_u3) << 16)   [0 <= wsum_u3 <= 1792 < 65536]
// Exact unsigned bias-cancellation identity (w = (2u - 7)*sc, x = (x_u8 - 128)*xsc):
//   sum((2u - 7)*(x_u8 - 128)) = 2*dp4a_u8(u, x_u8) - 256*wsum_u3 - 7*xsum256 + 256*896
inline bool imma_u3_eligible_shape(int n_in, int n_out) noexcept {
    return n_in >= 256 && n_in <= kImmaU4MaxK && (n_in % 256) == 0 &&
           n_out >= 64 && (n_out % 64) == 0;
}

inline size_t imma_u3_meta_off(int n_in, int n_out) noexcept {
    return imma_u4_align16((size_t(n_out) * size_t(n_in) * 3u) >> 3);
}

inline size_t imma_u3_bytes(int n_in, int n_out) noexcept {
    if (!imma_u3_eligible_shape(n_in, n_out)) return 0;
    const size_t n_groups = size_t(n_out) * size_t(n_in / 256);
    return imma_u4_align16(imma_u3_meta_off(n_in, n_out) + n_groups * sizeof(uint32_t));
}

// Per-Engine U4/U3 routed expert metadata (all MoE layers on this Engine share identical expert geometry).
struct ImmaU4ExpertLayer {
    const void* engine_key = nullptr;
    int n_embd = 0;
    int n_ff = 0;
    int n_expert = 0;
    size_t gate_off = 0;
    size_t up_off = 0;
    size_t down_off = 0;
    size_t gu_scales_off = 0; // for U3: gu_meta_off
    size_t gu_wsums_off = 0;
    size_t d_scales_off = 0;  // for U3: d_meta_off
    size_t d_wsums_off = 0;
    size_t slot_bytes = 0;
    uint64_t layer_mask = 0; // bit il set iff layer il is repacked to U4/U3 in Engine::exp_
    bool is_u3 = false;      // Wave I: true iff routed experts use U3_g256 (0.391 B/param)
};

// Also support U4/U3 dense matrix (e.g., Q4_K attn_qkv_gate, Q5_K/Q6_K/Q8_0 dense & output.weight!)
struct ImmaU4DenseMeta {
    const void* base = nullptr;
    int n_in = 0;
    int n_out = 0;
    size_t scales_off = 0; // for U3: meta_off
    size_t wsums_off = 0;
    size_t total_bytes = 0;
    uint32_t orig_type = 0;
    int n_out_padded = 0; // >= n_out, multiple of 64 (0 means == n_out)
    bool is_u3 = false;   // Wave I: true iff matrix uses U3_g256 dense layout
    size_t smooth_off = 0; // Wave K (Black Magic 5B): non-zero iff FP16 SmoothQuant table sits at base+smooth_off
    int asym_group = 0;         // Wave CDM-12: 64 or 128 iff asymmetric grouped U4 + S8 tail layout
    int u8_tail_rows = 0;       // Wave CDM-12: trailing S8 rows (e.g. 4 inject rows for n_out=260)
    size_t tail_off = 0;        // Wave CDM-12: byte offset of packed S8 tail weights
    size_t tail_scales_off = 0; // Wave CDM-12: byte offset of FP32 per-row tail scales
};

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

// Offline CPU multi-threaded per-row LS-optimal UINT4 packing directly into U4 Contig64 nibble layout.
void imma_pack_u4_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                       int row_begin, int row_end);

// Wave K (Black Magic 5B): 5-grid RMS/amax-clipped LS-optimal U4 packing (used for hc_*_up & smooth hc_*_down).
void imma_pack_u4_rows_fine(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                            int row_begin, int row_end);

// Wave K (Black Magic 5B): Offline SmoothQuant U4 matrix packer.
// Computes invertible FP16 column scales s_c = half(clamp(sqrt(w_max[c]/mean), 0.25, 4.0)), stores them at
// dst_buf + imma_u4_smooth_off(n_in, n_out), rescales W[:, c] /= float(s_c), and packs rows via fine-grid LS U4.
void imma_pack_u4_smooth_matrix(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out);

// Wave I: Offline CPU multi-threaded 1-step LS-optimal U3_g256 packing (dense, MoE GU, MoE Down).
void imma_pack_u3_dense_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                             int row_begin, int row_end);
void imma_pack_u3_moe_gu_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                              int row_begin, int row_end);
void imma_pack_u3_moe_down_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                                int row_begin, int row_end);

// Registry for U4 routed expert engines & U4 dense matrices.
void imma_register_u4_experts(const ImmaU4ExpertLayer& info);
const ImmaU4ExpertLayer* imma_lookup_u4_experts(const void* engine_key, int il) noexcept;
void imma_clear_u4_experts(const void* engine_key);

void imma_register_u4_dense(const ImmaU4DenseMeta& meta);
const ImmaU4DenseMeta* imma_lookup_u4_dense(const void* ptr) noexcept;
void imma_clear_u4_dense_range(const void* base, size_t bytes);

// Scratch sizing for per-row U8 X packing (used by both U4 dense and U4 MoE Decode/Prefill).
size_t imma_u4_x_per256_bytes(int n_in, int rows) noexcept;

// U4 Dense Decode (rows 1..32) & Prefill (rows >= 1):
//   Wave F Direct-Reg Contig64 Decode (hits 366 GB/s = 98.2% S80 peak!) + prequant shared-X path.
// Wave X4-A: Zero-alloc Per-Head 128-element compact U8 activation view reusing existing e->q8_
// (n_in=4096 -> 4,096 + 128 + 128 = 4,352 B <= 4,608 B Q8_1;
//  n_in=2048 -> 2,048 + 64 + 64 = 2,176 B <= 2,304 B Q8_1).
constexpr size_t kPerHead128RowBytes = 4352u;
inline constexpr size_t imma_ph128_row_bytes(int n_in) noexcept {
    return size_t(n_in) + size_t(n_in >> 7) * (sizeof(float) + sizeof(int32_t));
}
static_assert(imma_ph128_row_bytes(4096) == 4352u && imma_ph128_row_bytes(4096) <= 4608u,
              "PerHead128 row layout (n_in=4096) must fit inside existing Q8_1 row buffer (4,608 B)");
static_assert(imma_ph128_row_bytes(2048) == 2176u && imma_ph128_row_bytes(2048) <= 2304u,
              "PerHead128 row layout (n_in=2048) must fit inside existing Q8_1 row buffer (2,304 B)");

struct ImmaPerHead128X {
    const uint32_t* x_u32 = nullptr;   // [rows, n_in / 4] packed u8 codes (+128 offset)
    const float*    h_scale = nullptr; // [rows, n_in / 128] per-128-dim block scale
    const int32_t*  h_bias = nullptr;  // [rows, n_in / 128] = 131072 - (h_sum << 3)
    int n_in = 0;
    int rows = 0;
};

inline ImmaPerHead128X imma_ph128_view_from_q8(const void* q8_buf, int n_in, int rows) noexcept {
    const auto* base = static_cast<const uint8_t*>(q8_buf);
    const size_t u8_bytes = size_t(rows) * size_t(n_in);
    const size_t sc_bytes = size_t(rows) * size_t(n_in >> 7) * sizeof(float);
    ImmaPerHead128X v{};
    v.x_u32   = reinterpret_cast<const uint32_t*>(base);
    v.h_scale = reinterpret_cast<const float*>(base + u8_bytes);
    v.h_bias  = reinterpret_cast<const int32_t*>(base + u8_bytes + sc_bytes);
    v.n_in = n_in;
    v.rows = rows;
    return v;
}

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float out_scale = 1.0f);
bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X& px, float* y,
                                     void* stream, float out_scale = 1.0f);
// Wave X99 (O-24): opt-in standalone FP32(4096) -> PerHead128 quantize + exact-R2 decode
// (HERD_MUSA_GDN_WO_PH128_R2, default OFF). Defined only under __MUSA_BUILD__; callers must
// gate on that macro. Returns false (caller keeps the legacy path) when ineligible.
bool imma_u4_dense_decode_from_ph128_r2(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                                        void* stream, void* x_scratch, size_t x_scratch_bytes,
                                        float out_scale = 1.0f);
// Wave X138 (O-24): opt-in standalone FP32(4096) -> PerHead128 quantize + exact-R3 decode
// (HERD_MUSA_GDN_WO_PH128_R3, default OFF). Defined only under __MUSA_BUILD__; callers must
// gate on that macro. Returns false (caller keeps the legacy path) when ineligible.
bool imma_u4_dense_decode_from_ph128_r3(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                                        void* stream, void* x_scratch, size_t x_scratch_bytes,
                                        float out_scale = 1.0f);
bool imma_u4_dense_decode(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void* stream,
                          void* x_scratch, size_t x_scratch_bytes, const void* xq = nullptr, float out_scale = 1.0f);
bool imma_u4_dense_decode_mulsig(const ImmaU4DenseMeta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale = 1.0f,
                                 void* x_scratch = nullptr, size_t x_scratch_bytes = 0);
bool imma_u4_dense_decode_gdn_scale(const ImmaU4DenseMeta& w, const float* x_scaled, const float* ss,
                                    float* y, int rows, float eps, void* stream, float out_scale = 1.0f,
                                    const float* o_norm = nullptr, const float* z_base = nullptr,
                                    size_t z_row_stride = 0, bool output_sigmoid = false);
bool imma_u4_dense_decode_from_hamax_r2(const ImmaU4DenseMeta& w, const float* x, const float* head_amax,
                                        float* y, int rows, void* stream, float out_scale = 1.0f);
bool imma_u4_dense_prefill(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale = 1.0f);

// Wave K (Road 1) + Wave L1B: Fused U3_g256 lm_head + per-CTA 64-row online softmax argmax + 1-CTA final Likeliest
// (eliminates 1 MiB logits DRAM write + 1 MiB likeliest DRAM read + 64-CTA likeliest_p1 node for greedy picks!
//  Optional logical_n_out_override > 0 truncates vocab scan to Engine::draft_rows() for blk.40 MTP draft steps!).
//  Optional draft_vocab_remap (K int32 real token IDs on device) maps compact argmax index back to real vocab ID.
bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta& w, const float* x, int rows, void* out_likeliest,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale = 1.0f,
                           int logical_n_out_override = 0,
                           const int32_t* draft_vocab_remap = nullptr);

// Wave X70: Standalone diagnostic Top-4 token ID probe for blk.40 MTP (HERD_MUSA_MTP_TOPK_DIAG=1, default OFF).
bool imma_u3_lmhead_topk4_diag(const ImmaU4DenseMeta& w, const float* x, int32_t* out_top4_dev,
                               void* scratch, size_t scratch_bytes, void* stream, float out_scale = 1.0f,
                               int logical_n_out_override = 0,
                               const int32_t* draft_vocab_remap = nullptr);

// Wave X96 Campaign 3: Single-pass U3 lm_head argmax + Top-4 token IDs (0-ULP top4[0]==argmax).
bool imma_u3_lmhead_argmax_top4(const ImmaU4DenseMeta& w, const float* x,
                                void* out_likeliest, int32_t* out_top4_dev,
                                void* scratch, size_t scratch_bytes, void* stream,
                                float out_scale = 1.0f, int logical_n_out_override = 0,
                                const int32_t* draft_vocab_remap = nullptr);

// Wave M1B (O-22): Single-stream dual-S80 split U3 lm_head (1940+1940 blocks, 99.5 MB/GPU + 16B BAR2 merge).
struct alignas(16) U3SplitPartial {
    float max_val;
    int32_t idx;
    float sum_exp;
    uint32_t pad;
};
static_assert(sizeof(U3SplitPartial) == 16, "U3SplitPartial must be 16 bytes");

bool imma_u3_lmhead_argmax_half_prequant(const ImmaU4DenseMeta& w_half, const ImmaCompactX& cx, int rows,
                                         int block_start, int num_blocks, int logical_n_out,
                                         U3SplitPartial* out_partial, void* scratch, size_t scratch_bytes,
                                         void* stream, float out_scale = 1.0f,
                                         U3SplitPartial* peer_partial = nullptr,
                                         uint32_t* local_seq_tx = nullptr,
                                         volatile uint32_t* peer_flag = nullptr);

bool imma_u3_lmhead_argmax_half_merge_peer(const ImmaU4DenseMeta& w_full, const ImmaCompactX& cx, int rows,
                                           int block_start, int num_blocks, int logical_n_out,
                                           volatile uint32_t* my_flag, uint32_t* local_seq_rx,
                                           const U3SplitPartial* peer_partial, void* out_likeliest,
                                           void* scratch, size_t scratch_bytes, void* stream,
                                           float out_scale = 1.0f);

// Wave F2: 1-launch fused U4 Shared Expert Gate + Up + SwiGLU (optionally reusing prequant_x!).
bool imma_u4_shared_gate_up_swiglu(const ImmaU4DenseMeta& w_gate, const ImmaU4DenseMeta& w_up,
                                   const float* x, const void* xq, float* h_buf,
                                   int rows, float clamp_limit,
                                   void* x_scratch, size_t x_scratch_bytes, void* stream,
                                   float gate_scale = 1.0f, float up_scale = 1.0f,
                                   const ImmaCompactX* prequant_x = nullptr);

// Wave F4: Optional Shared Expert appended as extra assignment(s) [rr .. rr + n - 1]
// inside imma_u4_moe_decode (eliminates 40x shared_gu + 40x sh_down launches for B=1..8!).
// Wave K: When gu_already_done is true (computed in 33-CTA Router+Shared_GU), MoE_GU launches
// only the routed experts (128 CTAs = 4.0 full waves) while MoE_DOWN still computes Shared_DOWN.
struct ImmaU4SharedAppend {
    const ImmaU4DenseMeta* w_gate = nullptr;
    const ImmaU4DenseMeta* w_up = nullptr;
    const ImmaU4DenseMeta* w_down = nullptr;
    float* sh_h_buf = nullptr;
    float* sh_out = nullptr;
    float clamp_limit = 0.0f;
    float gate_scale = 1.0f;
    float up_scale = 1.0f;
    float down_scale = 1.0f;
    bool gu_already_done = false;
    uint32_t* moe_slot_bar = nullptr; // Resident 512 B (8x16 u32) barrier in e->dense_ decode scratch, cleared by Router CTA 0
};

// Wave H1a: Optional inline Top-8 softmax routing inside MoE Gate+Up SK2 (eliminates ALL 40x
// standalone 1-CTA musa_route_top8 launches: 61.25 -> 33.05 us, -28.20 us/layer = -1.13 ms/tok!).
struct ImmaU4InlineRoute {
    const float* rl = nullptr;
    int n_expert = 0;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    int parity_rank = -1;
};

// Optional Qwen4 residual destination. Only the combined path owns r_io.
struct ImmaU4DownCombine {
    float* r_io = nullptr;
    const float* sg = nullptr;
    const float* d_wts = nullptr;
    const float* prev_inj = nullptr;
    int hc = 4;
};

// out_combined signals that the caller must not consume d_buf or sh_out.
// Optional plan: 32 original d_ids slots, valid on this stream through both R4 LV64 projections.
bool imma_u4_moe_decode(const ImmaU4ExpertLayer& info,
                        const void* const* d_slots_layer, const int32_t* d_ids,
                        const float* xn, float* h_buf, float* d_buf,
                        void* x_scratch, size_t x_scratch_bytes,
                        void* h_scratch, size_t h_scratch_bytes,
                        int n, int n_used, float clamp_limit, void* stream,
                        const ImmaCompactX* prequant_x = nullptr,
                        const ImmaU4SharedAppend* shared_append = nullptr,
                        const ImmaU4InlineRoute* inline_route = nullptr,
                        const ImmaU4DownCombine* down_combine = nullptr,
                        bool* out_combined = nullptr,
                        const RocmRouteSlot* plan = nullptr);

// Wave C MoE Prefill (n >= 1, 100% GPU counting sort -> zero host route_wait!, zero cudaMalloc):
bool imma_u4_moe_prefill(const ImmaU4ExpertLayer& info,
                         const void* const* d_slots_layer, const int32_t* d_ids,
                         const float* xn, float* hx_buf, float* dx_buf,
                         void* mq_buf, size_t mq_bytes,
                         void* mq2_buf, size_t mq2_bytes,
                         int32_t* tab_scratch, size_t tab_ints,
                         int n, int n_used, float clamp_limit, void* stream,
                         int eid_rem = 0, int eid_stride = 1);

// Output record for fused U3_g256 lm_head argmax (matches upstream Likeliest layout).
struct U3LikeliestOut {
    int32_t token;
    float prob;
};

// Independent-TU launcher for per-block (64-row) U3_g256 lm_head argmax/logsumexp reductions
// without single-card final reduce (consumed by Sym-TP2 cross-card merge).
bool imma_u3_lmhead_block_reduce_launch(const ImmaU4DenseMeta& w_local, const float* x_local,
                                        int rows, int local_eff, float out_scale,
                                        void* scratch, size_t scratch_bytes, void* stream,
                                        float** out_bmax, int32_t** out_bidx, float** out_bsum,
                                        int* out_blocks) noexcept;

// Wave X93/X98 Campaign 1: Fail-closed toggle for MoE 272 -> 256 || 16 overlap (0=OFF, 1=X93, 2=X98 Steelman).
// 3 = X98d Steelman (256T/2136B sh_gu_only_r2 || router_128cta; sh_quant || routed_gu; routed_quant(16) || sh_down(16); pure 256-CTA routed_down).
int imma_musa_moe_256_sh16_overlap_mode() noexcept;
bool imma_musa_moe_256_sh16_overlap_enabled() noexcept;

// Wave X93 Campaign 1: Standalone 16x128T Shared Expert Gate+Up+SwiGLU for rows==2 (0-ULP vs gu_sk2).
// Exported so seams.cpp can overlap sh_gu_r2 with router_128cta in Batch 1 and set gu_already_done=true.
bool imma_launch_moe_shared_gu_r2(const ImmaU4SharedAppend& shared_append,
                                  const ImmaCompactX& cx, int rows, void* stream) noexcept;
const void* imma_u4_shared_gu_r2_kernel_ptr() noexcept;
bool imma_launch_moe_shared_gu_only_r2(const ImmaU4SharedAppend& shared_append,
                                       const ImmaCompactX& cx, int rows, void* stream) noexcept;
const void* imma_u4_shared_gu_only_r2_kernel_ptr() noexcept;

// Mystery 2 teardown: release per-device persistent U4/U3 decode scratch buffers cleanly.
void imma_release_u4_scratch(int dev) noexcept;

#endif

} // namespace herd::grouped_moe
