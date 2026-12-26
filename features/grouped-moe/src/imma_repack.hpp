#pragma once

#include <cstddef>
#include <cstdint>
#include "rocm_tp3_route_plan.hpp"
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include "rocm_tp3_gr_u8.hpp"
#endif

namespace herd::grouped_moe {

// MTT S80 (mp_21) offline-repacked native UINT8 IMMA weight metadata (Wave B v2: Per-Row Contig64).
// Single-copy in-place layout inside Engine::dense_ (NEVER stores a duplicate copy):
//   [0 .. scales_off)                 : uint4 codes[n_out/64][n_in/64][4][64]
//       Contiguous 4096-byte (64 rows x 64 K) tiles arranged directly in mp_21 __musa_imma_m16n8k16_mma
//       register order so Decode streams Global->Register with ZERO SMEM and ZERO __syncthreads(),
//       and Prefill shares the exact same weight copy with unbroken full-K IMMA pipelines (zero register spill!).
//       Mapping for logical (row r, col c):
//         b64 = r >> 6, sub = (r >> 4) & 3, r16 = r & 15,
//         kt  = c >> 6, ks  = (c >> 4) & 3, k4  = (c >> 2) & 3, lane = (r16 << 2) | k4,
//         u4_idx = ((b64 * (n_in/64) + kt) * 4 + sub) * 64 + lane,
//         u32_word = codes_u32[u4_idx * 4 + ks], byte = c & 3 (little-endian).
//   [scales_off .. wsums_off)         : float    scales[n_out] (per-row symmetric scale = amax / 127)
//   [wsums_off  .. total_bytes)       : uint32_t wsums[n_out]  (exact sum of all n_in uint8 codes per row)
// where n_in >= 256 && (n_in % 256) == 0 && n_in <= 32768 (INT32 IMMA dot product strictly overflow-free:
//   32768 * 255 * 255 = 2,130,739,200 < INT32_MAX), n_out >= 64 && (n_out % 64) == 0.
struct ImmaU8Meta {
    const void* base = nullptr;
    int n_in = 0;
    int n_out = 0;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    size_t total_bytes = 0;
    uint32_t orig_type = 0;
    int n_out_padded = 0; // >= n_out, multiple of 64 (0 means == n_out)
};

constexpr int kImmaGroupK = 256;
constexpr int kImmaMaxK = 32768; // 32768 * 255 * 255 < 2^31 - 1 (exact INT32 accumulator safety)
// Per-Engine resident Decode X-pack scratch carved inside e->dense_ (1 MiB, zero cudaMalloc, MUSA-Graph safe).
constexpr size_t kImmaDecodeXScratchBytes = size_t(1) << 20;

inline size_t imma_align16(size_t n) noexcept {
    return (n + 15u) & ~size_t(15u);
}

inline int imma_pad64(int n_out) noexcept {
    return ((n_out + 63) / 64) * 64;
}

inline bool imma_u8_eligible_shape(int n_in, int n_out) noexcept {
    return n_in >= kImmaGroupK && n_in <= kImmaMaxK && (n_in % kImmaGroupK) == 0 &&
           n_out >= 64 && (n_out % 64) == 0;
}

inline bool imma_u8_eligible_shape_pad(int n_in, int n_out) noexcept {
    return n_in >= kImmaGroupK && n_in <= kImmaMaxK && (n_in % kImmaGroupK) == 0 &&
           n_out >= 1;
}

// Compact linear per-row U8 activation view shared across BOTH U8 and U4 Contig64 Direct-Reg IMMA Decode.
// Eliminates scattered x_tiles packing & wasted pad-to-8 CTAs, and lets mixed U4+U8 projections quantize X ONCE!
struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr;   // [rows][n_in / 4] contiguous uint8 codes (q + 128)
    const float* x_scales = nullptr;   // [rows]
    const uint32_t* x_sums = nullptr;  // [rows]
    int n_in = 0;
    int rows = 0;
    const uint32_t* x_part_sums = nullptr; // optional [rows][n_part_sums] partial uint32_t sums (Wave X94 2A-PMAX)
    int n_part_sums = 0;
};

inline size_t imma_compact_x_bytes(int n_in, int rows) noexcept {
    if (n_in <= 0 || rows <= 0 || (n_in & 15) != 0) return 0;
    const size_t codes_b = imma_align16(size_t(rows) * size_t(n_in));
    const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t sums_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    return codes_b + scales_b + sums_b;
}

inline size_t imma_u8_scales_off(int n_in, int n_out) noexcept {
    return imma_align16(size_t(n_out) * size_t(n_in));
}

inline size_t imma_u8_wsums_off(int n_in, int n_out) noexcept {
    return imma_align16(imma_u8_scales_off(n_in, n_out) + size_t(n_out) * sizeof(float));
}

inline size_t imma_u8_bytes(int n_in, int n_out) noexcept {
    if (!imma_u8_eligible_shape(n_in, n_out)) return 0;
    return imma_align16(imma_u8_wsums_off(n_in, n_out) + size_t(n_out) * sizeof(uint32_t));
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

// Offline CPU multi-threaded per-row symmetric UINT8 packing directly into Contig64 IMMA layout.
void imma_pack_u8_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                       int row_begin, int row_end);

// Lock-free/spin-guarded pointer registry mapping Device base pointer -> ImmaU8Meta.
void imma_register_u8(const ImmaU8Meta& meta);
const ImmaU8Meta* imma_lookup_u8(const void* ptr) noexcept;
void imma_clear_u8_range(const void* base, size_t bytes);

// Per-Engine resident decode-X scratch table (carved from e->dense_, zero extra cudaMalloc).
void imma_register_decode_scratch(const void* engine_key, void* dev_ptr, size_t bytes);
void* imma_lookup_decode_scratch(const void* engine_key, size_t* out_bytes = nullptr) noexcept;
void imma_clear_decode_scratch_range(const void* base, size_t bytes);

// Scratch size required to quantize & pack X for Decode (rows 1..32) or Prefill (rows >= 1).
size_t imma_u8_decode_x_scratch_bytes(int n_in, int rows) noexcept;
size_t imma_u8_x_scratch_bytes(int n_in, int rows) noexcept;

// Unified weight descriptor for fused Hyper-Connection (GR) U8/U4/U3 IMMA/DP4A kernels (DRY).
struct ImmaGrMatDesc {
    const void* base = nullptr;
    size_t scales_off = 0; // for U3: meta_off
    size_t wsums_off = 0;
    int n_in = 0;
    int n_out = 0;
    int n_out_padded = 0;
    bool is_u4 = false;
    float out_scale = 1.0f;
    bool is_u3 = false;
    size_t smooth_off = 0; // Wave K (Black Magic 5B): optional FP16 per-input-channel SmoothQuant table
};

// Quantize FP32 (or Q8_1) activations into compact linear per-row U8 layout (1 CTA/row, 0 local mem).
// Optional w_smooth (FP16 per-input-channel SmoothQuant table) scales values strictly before quantization.
bool imma_quant_compact_u8(const float* x, const void* xq, int n_in, int rows,
                           void* scratch, size_t scratch_bytes, void* stream, ImmaCompactX* out,
                           const uint16_t* w_smooth = nullptr,
                           const int32_t* d_ids_skip = nullptr);

// Decode (rows 1..32) consuming an already-quantized ImmaCompactX (zero redundant quant!).
bool imma_u8_decode_prequant(const ImmaU8Meta& w, const ImmaCompactX& cx, float* y,
                             void* stream, float out_scale = 1.0f);

// Wave F2: 1-launch fused U8 Router (ffn_gate_inp) + BF16/F32 Shared Gate (sh_gate_inp, n_out=1).
// Quantizes FP32 xn ONCE into x_scratch (offset 0) and optionally returns the CompactX view
// so downstream moe_shared + moe_card reuse it with ZERO redundant quantization!
bool imma_u8_router_and_shgate(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16,
                               const float* xn, float* rl_out, float* sg_out,
                               int rows, void* x_scratch, size_t x_scratch_bytes,
                               void* stream, float router_scale = 1.0f, ImmaCompactX* out_cx = nullptr,
                               int32_t* d_ids_out = nullptr, float* d_wts_out = nullptr,
                               int parity_rank = -1, bool* out_routed = nullptr,
                               bool (*pre_router_fn)(void*, const ImmaCompactX&, void*) = nullptr,
                               void* pre_router_user = nullptr,
                               const void* pre_router_kfn = nullptr,
                               bool* out_pre_router_ok = nullptr,
                               bool fast_top8 = false, RocmRouteSlot* plan = nullptr,
                               bool* wrote_plan = nullptr);

// Wave K + Wave M2 (O-20a): 64-CTA BALANCED (32 SK8 Router [sh_gate on CTA 0] + 32 U4 SK4 Shared_Gate+Up+SwiGLU)
// 256T inline-quant fused kernel for rows == 1, n_in == 2048, sh_n_ff == 512.
// Strictly 64 CTAs = 2.00 full waves on 32-MP MTT S80 (eliminates 15 idle MPs during Router AND shrinks
// downstream MoE_GU from 144 CTAs = 4.5 waves down to 128 CTAs = 4.0 full waves!).
struct ImmaRouterSharedGuDesc {
    const void* sh_gate_base = nullptr;
    size_t sh_g_scales_off = 0;
    size_t sh_g_wsums_off = 0;
    const void* sh_up_base = nullptr;
    size_t sh_u_scales_off = 0;
    size_t sh_u_wsums_off = 0;
    float* sh_h_buf = nullptr;
    float clamp_limit = 0.0f;
    float gate_scale = 1.0f;
    float up_scale = 1.0f;
    uint32_t* moe_slot_bar = nullptr; // Wave K (Road 2B): optional 8x16 cache-line barrier in decode scratch, cleared by CTA 0
};

bool imma_u8_router_shgate_shgu_r1(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16,
                                   const ImmaRouterSharedGuDesc& sh_gu,
                                   const float* xn, float* rl_out, float* sg_out,
                                   void* x_scratch, size_t x_scratch_bytes,
                                   void* stream, float router_scale = 1.0f, ImmaCompactX* out_cx = nullptr);

// Wave F3: 4-stream segmented CompactX produced directly inside q4_gr_norm_compact_musa
// (zero fast_quant_compact_u8(8192) launch, higher dynamic-range precision per 2048-dim stream!).
struct ImmaSegCompactX {
    uint32_t* seg_u32 = nullptr;   // [rows * hc][n_embd / 4]
    float* seg_scales = nullptr;   // [rows * hc]
    uint32_t* seg_sums = nullptr;  // [rows * hc]
    int n_embd = 0;
    int hc = 0;
    int rows = 0;
    size_t used_bytes = 0;
};

inline bool imma_carve_seg_compact_x(void* scratch, size_t scratch_bytes,
                                     int n_embd, int hc, int rows, ImmaSegCompactX* out) noexcept {
    if (!scratch || !out || n_embd <= 0 || (n_embd & 15) != 0 || hc < 1 || rows < 1) return false;
    const size_t n_seg = size_t(rows) * size_t(hc);
    const size_t codes_b = imma_align16(n_seg * size_t(n_embd));
    const size_t sc_b = imma_align16(n_seg * sizeof(float));
    const size_t su_b = imma_align16(n_seg * sizeof(uint32_t));
    if (codes_b + sc_b + su_b > scratch_bytes) return false;
    auto* p = static_cast<uint8_t*>(scratch);
    out->seg_u32 = reinterpret_cast<uint32_t*>(p);
    out->seg_scales = reinterpret_cast<float*>(p + codes_b);
    out->seg_sums = reinterpret_cast<uint32_t*>(p + codes_b + sc_b);
    out->n_embd = n_embd;
    out->hc = hc;
    out->rows = rows;
    out->used_bytes = codes_b + sc_b + su_b;
    return true;
}

// Wave F3: 2-launch fused Hyper-Connection GR Down + SiLU + Inject + Up + Gate + Mean
// consuming ImmaSegCompactX directly from q4_gr_norm_compact_musa (eliminates BOTH
// 81x fast_quant_compact_u8(8192) AND 81x imma_gr_down_k4_finish_silu_quant_kernel!).
bool imma_gr_down_k4_seg_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                          const ImmaSegCompactX& seg_cx,
                                          const float* gr_xn, float* gr_lo, float* out_inj,
                                          float* out_mixed, int hc_lr, int n_embd, int hc,
                                          bool fused_inj, void* partials_scratch, size_t partials_bytes,
                                          void* stream);

// Wave H1b/c/d: 2-launch FULL-FUSED Hyper-Connection GR (eliminates ALL 80x standalone 4-CTA
// q4_gr_norm_compact / q4_moe_combine_gr_norm_compact launches per token!):
//   Launch 1: Fused [optional MoE combine +] [optional prev_inj*block_out] + RMSNorm + SMEM quant + GR_DOWN
//             (r_io stays 100% read-only -> ZERO data race; sub_g==0 writes gr_xn & optional comb_buf).
//   Launch 2: 32x256T GR_UP + gate_mean + coalesced 256T deferred `r_io += gw * prev_ao` update!
struct ImmaGrFusedMoeCombine {
    const float* fo = nullptr;
    const float* sg = nullptr;
    const float* d = nullptr;
    const float* w = nullptr;
    const float* inject = nullptr;
    int n_used = 0;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Alternative to a local combine: the collective itself supplies the GR input.
    const RocmTp3GrU8* tp3 = nullptr;
#endif
};

bool imma_gr_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                              float* r_io, const float* block_out, const float* prev_inj,
                                              const float* w_norm, float* gr_xn, float* gr_lo,
                                              float* out_inj, float* out_mixed,
                                              int hc_lr, int n_embd, int hc, int rows, float eps,
                                              bool write_prev, bool fused_inj,
                                              const ImmaGrFusedMoeCombine* moe_combine,
                                              void* work_scratch, size_t work_bytes, void* stream);

// Wave X70: In-graph 1-thread clock64() per-subkernel probe for rows==2 2xGR (HERD_MUSA_PROFILE_GR_GRAPH=1, default OFF).
void imma_gr_graph_prof_dump(int dev, void* stream) noexcept;

// Wave X8-C: 3-launch Single-Pass GR (prep -> 32-CTA single-pass down -> 128-CTA 0-shfl inline-lo up).
// Eliminates 80x/beat finish_lo_quant launches, partials global traffic, and 68-CTA 4-CTA tail wave (0-ULP).
bool imma_gr_singlepass_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                   float* r_io, const float* block_out, const float* prev_inj,
                                                   const float* w_norm, float* gr_xn, float* gr_lo,
                                                   float* out_inj, float* out_mixed,
                                                   int hc_lr, int n_embd, int hc, int rows, float eps,
                                                   bool write_prev, bool fused_inj,
                                                   const ImmaGrFusedMoeCombine* moe_combine,
                                                   void* work_scratch, size_t work_bytes, void* stream);

// Wave X10-A: 3-launch Zero-Tail 64-CTA GR (prep -> 64-CTA full-wave down with LPT out_inj ->
// 128-CTA 0-shfl/64T-float4/SFU finish_up). Eliminates 80x/beat finish_lo_quant launches and
// 80x/beat 4-CTA down tail waves while keeping 100% 0-ULP equivalence to the 4-launch path.
bool imma_gr_64cta_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                    float* r_io, const float* block_out, const float* prev_inj,
                                                    const float* w_norm, float* gr_xn, float* gr_lo,
                                                    float* out_inj, float* out_mixed,
                                                    int hc_lr, int n_embd, int hc, int rows, float eps,
                                                    bool write_prev, bool fused_inj,
                                                    const ImmaGrFusedMoeCombine* moe_combine,
                                                    void* work_scratch, size_t work_bytes, void* stream);

// Wave X22-C: 4-launch Single-Launch 2-Half GR for rows in [9..16] (prep_r16 -> down_r8_2half ->
// finish_lo_quant(rows) -> up_128cta_r8_2half). Halves GR kernel launches (8 -> 4/GR) and reuses
// L1/SLC-hot weight tiles across halves with 0-ULP equivalence to 2-chunk R=8.
bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                          float* r_io, const float* block_out, const float* prev_inj,
                                                          const float* w_norm, float* gr_xn, float* gr_lo,
                                                          float* out_inj, float* out_mixed,
                                                          int hc_lr, int n_embd, int hc, int rows, float eps,
                                                          bool write_prev, bool fused_inj,
                                                          const ImmaGrFusedMoeCombine* moe_combine,
                                                          void* work_scratch, size_t work_bytes, void* stream);

// Wave X39-1b: 128T 4-Cluster Native IMMA GR for rows in [2..8] (U8 Contig64 weights, 0-shfl, 0-atomic).
// Supports optional fused finish_lo_quant + up (HERD_MUSA_GR_R8_IMMA_FUSE_FINISH=0|1|2|3, default 0 unset/empty; explicit 1/2/3 opt-in rows<=2/4/8; invalid fail-closed abort)
// and opt-in 4-kt-per-pass IMMA down (HERD_MUSA_GR_R8_IMMA_DOWN=0|1, default 0), strict 0-ULP.
bool imma_gr_r8_imma_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                               float* r_io, const float* block_out, const float* prev_inj,
                                               const float* w_norm, float* gr_xn, float* gr_lo,
                                               float* out_inj, float* out_mixed,
                                               int hc_lr, int n_embd, int hc, int rows, float eps,
                                               bool write_prev, bool fused_inj,
                                               const ImmaGrFusedMoeCombine* moe_combine,
                                               void* work_scratch, size_t work_bytes, void* stream);

// Wave F3/F5: 1-launch heterogeneous U4+U8 mixed decode for rows in {1..4} (count in {2, 3, 5}, n_in == 2048).
// Inlines 8 KiB/row FP32 quantization into SMEM and uses unrolled scalar kernel args (ZERO LMEM!).
bool imma_mixed_u4u8_decode(const ImmaGrMatDesc* mats, float* const* ys, int count,
                            const float* x, int rows, void* stream);

bool imma_mixed_u4u8_decode_r1(const ImmaGrMatDesc* mats, float* const* ys, int count,
                               const float* x, void* stream);

bool imma_mixed_u4u8_decode_prequant(const ImmaGrMatDesc* mats, float* const* ys, int count,
                                     const ImmaCompactX& cx, void* stream);

// Wave M1 (O-07 / P0-1): Zero-barrier, zero-atomic, 0-LMEM 1-launch GDN wqkv_gate(U4) + beta_alpha(U8)
// fused with inline conv4 + SiLU + past/snap_past + alpha/beta epilogue (rows == 1, n_in == 2048).
// Eliminates standalone 64-CTA conv_l2_gates kernel (30 Graph nodes & 30 CDM CsFences / token!).
bool imma_mixed2_gdn_conv_gates_r1(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream);

// Wave M4-B (O-07-r2): 2-Pass K-Half (<= 3 KiB SMEM, 0-atomic, 0-barrier, 0-LMEM, 0-ULP)
// fused GDN projection + 2-step causal conv4 + SiLU + past/snap_past + alpha/beta epilogue (rows == 2).
// Eliminates 30 conv_l2_gates kernels & 30 CDM CsFences for dual-stream B=2 --batch-mtp and single-stream MTP!
bool imma_mixed2_gdn_conv_gates_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream);

// Wave M10-D: 192-CTA 4-Pass K-Quarter (<= 3 KiB SMEM, 0-atomic, 0-barrier, 0-LMEM, 0-ULP)
// fused GDN projection + multi-step causal conv4 + SiLU + past/arbitrary snap_past + alpha/beta epilogue
// for single-seq causal windows (rows in {1, 2, 3, 4}; forwards 1/2 to r1/r2 and dispatches <3>/<4>).
bool imma_mixed2_gdn_conv_gates_rN(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, int rows, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream);

// Wave X40-2a: 192-CTA SLC-Direct 0-shfl fused GDN U4 wqkv_gate + U8 beta_alpha + causal conv4 + SiLU
// + arbitrary snaps bitmask for single-seq causal windows rows in [5..8] (strict 0-ULP, <= 2,048 B SMEM).
bool imma_mixed2_u4u8_prequant_gdn_conv_r8(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                           const ImmaCompactX& cx, float* qkv_gate_out,
                                           const float* conv_w, float* past, float* qkv_out,
                                           const float* dt, const float* a,
                                           float* alpha_out, float* beta_out,
                                           int k_heads, int v_heads,
                                           float* snap_past, size_t snap_stride, unsigned snaps,
                                           void* stream);

bool imma_mixed2_gdn_conv_gates_r8(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, int rows, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream);

// Wave M10-S4B: Pure-scalar multi-sequence conv4 descriptor (0 array members -> prevents
// 254-VGPR / LMEM spill on mp_21) for B=4 HIT/MISS & B=8 No-Draft (n_seq in 1..4, rows in 2..4).
struct ImmaGdnSeqConv4 {
    int n_seq = 0;
    int first0 = 0, rows0 = 0;
    int first1 = 0, rows1 = 0;
    int first2 = 0, rows2 = 0;
    int first3 = 0, rows3 = 0;
    float* past0 = nullptr; float* snap0 = nullptr;
    float* past1 = nullptr; float* snap1 = nullptr;
    float* past2 = nullptr; float* snap2 = nullptr;
    float* past3 = nullptr; float* snap3 = nullptr;
    // Wave X11-A: Optional device-side per-seq bank parity (0=past/snap, 1=snap/past) for zero-copy packed ping-pong.
    const uint8_t* d_parity = nullptr;
};

// Wave M10-S4B: Multi-seq (rows in {2, 3, 4}, n_seq in {1..4}) fused GDN U4 wqkv_gate + U8 beta_alpha
// + per-seq causal conv4 + SiLU + past/snap + alpha/beta epilogue (<= 3 KiB SMEM, 0-LMEM, 0-atomic, 0-ULP).
bool imma_mixed2_gdn_conv_gates_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                      const float* x, int rows, float* qkv_gate_out,
                                      const float* conv_w,
                                      const ImmaGdnSeqConv4& sc,
                                      float* qkv_out,
                                      const float* dt, const float* a,
                                      float* alpha_out, float* beta_out,
                                      int k_heads, int v_heads,
                                      void* stream);

// Wave CDM-9C2: Prequantized multi-seq (rows in 2..8, n_seq in 1..4) 193-CTA fused GDN U4 wqkv_gate
// + U8 beta_alpha + 0-ULP non-fmaf causal conv4 + SiLU + past/snap + alpha/beta epilogue.
// Reuses ImmaCompactX and union-aliased SMEM (sx[512] <-> sv[R][64] == 2,048 B raw) to cut VGPR <= 64.
bool imma_mixed2_u4u8_prequant_gdn_conv_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                              const ImmaCompactX& cx, float* qkv_gate_out,
                                              const float* conv_w,
                                              const ImmaGdnSeqConv4& sc,
                                              float* qkv_out,
                                              const float* dt, const float* a,
                                              float* alpha_out, float* beta_out,
                                              int k_heads, int v_heads,
                                              void* stream);

// Wave R12-C: Multi-sequence conv4 descriptor for up to 8 sequences / 16 rows (b8_r16).
struct ImmaGdnSeqConv8 {
    int n_seq = 0;
    int first[8] = {};
    int rows[8] = {};
    float* past[8] = {};
    float* snap[8] = {};
    const uint8_t* d_parity = nullptr;
};

// Wave R12-C: Prequantized multi-seq (rows in 2..16, n_seq in 1..8) fused GDN U4 wqkv_gate
// + U8 beta_alpha + 0-ULP non-fmaf causal conv4 + SiLU + past/snap + alpha/beta epilogue.
// Packs sequences strictly on sequence boundaries into <= 2 groups (<= 4 seqs & <= 8 rows each)
// and isolates U8 beta_alpha into a dedicated tail CTA (blk == nb_wqkv) so wqkv CTAs stay <= 64 VGPR.
bool imma_mixed2_u4u8_prequant_gdn_conv_seqs8(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                              const ImmaCompactX& cx, float* qkv_gate_out,
                                              const float* conv_w,
                                              const ImmaGdnSeqConv8& sc,
                                              float* qkv_out,
                                              const float* dt, const float* a,
                                              float* alpha_out, float* beta_out,
                                              int k_heads, int v_heads,
                                              void* stream);

// Wave X10-B2: 192-CTA 0-shfl SFU inline-quant GDN wqkv_gate + LPT beta_alpha + seqs4 conv4 (rows in 1..4).
// Controlled by fail-closed HERD_MUSA_GDN_INLINE_0SHFL=2; eliminates 30x/beat fast_quant(2048) drains (0-ULP).
bool imma_mixed2_u4u8_inline_gdn_conv_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                            const float* x, int rows, float* qkv_gate_out,
                                            const float* conv_w,
                                            const ImmaGdnSeqConv4& sc,
                                            float* qkv_out,
                                            const float* dt, const float* a,
                                            float* alpha_out, float* beta_out,
                                            int k_heads, int v_heads,
                                            void* stream);

// Wave CDM-9E (E1): Prequantized 2-row single-seq 193-CTA fused GDN U4 wqkv_gate + U8 beta_alpha
// + 0-ULP fmaf causal conv4 + SiLU + arbitrary snap mask + alpha/beta epilogue (<= 48 VGPR, 4-CTA/MP).
bool imma_mixed2_u4u8_prequant_gdn_conv_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                           const ImmaCompactX& cx, float* qkv_gate_out,
                                           const float* conv_w, float* past, float* qkv_out,
                                           const float* dt, const float* a,
                                           float* alpha_out, float* beta_out,
                                           int k_heads, int v_heads,
                                           float* snap_past, size_t snap_stride, unsigned snaps,
                                           void* stream);

// Pre-warmed per-device 32 KiB scratch quantizer for GDN prequant fusion (capture-safe, 0 graph alloc).
bool imma_quant_compact_u8_gdn_scratch(const float* x, int n_in, int rows,
                                       void* stream, ImmaCompactX* out_cx) noexcept;

// Mystery 2 teardown: release per-device persistent repack scratch buffers cleanly.
void imma_release_repack_scratch(int dev) noexcept;

// Wave M6-C: 1-launch zero-barrier QSA mixed3/4 projection + q4_prep_5in1 fusion (rows in {1, 2}).
// 87/86-CTA U8-first topology (2 K + 4 V-half + 1 optional IDX + 16 Q + 64 Gate), Pass-Outer 2-Pass,
// 2,112 B static SMEM (<= 3 KiB 4-Cluster cliff), 0-LMEM, 0-atomic, 0-ULP bit-exact vs 2-kernel path.
// Eliminates 10+1 QSA q4_prep_5in1 launches, 10+1 CDM CsFences, and all qg_[Q]/kraw_/v_/idx_kraw_ DRAM traffic!
struct ImmaQsaMixedPrepDesc {
    ImmaGrMatDesc wq{};
    ImmaGrMatDesc wk{};
    ImmaGrMatDesc wv{};
    ImmaGrMatDesc widx{};
    bool has_idx = false;
    const float* x = nullptr;
    float* qg_out = nullptr;
    float* q_out = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    uint8_t* k_codes = nullptr;
    uint16_t* k_scales = nullptr;
    uint8_t* v_codes = nullptr;
    uint16_t* v_scales = nullptr;
    const float* idx_k_norm = nullptr;
    float* idx_raw_ring = nullptr;
    float* idx_pool = nullptr;
    int idx_block = 0;
    int n_rot = 64;
    float theta_scale = 0.0f;
    long long pos = 0;
    long long turn0 = 0;
    int rows = 1;
    float eps = 1e-6f;
    const long long* at = nullptr;
    uint16_t* hot_k = nullptr;
    uint16_t* hot_v = nullptr;
};

bool imma_qsa_mixed_prep_rN(const ImmaQsaMixedPrepDesc& d, void* stream);

// Wave F2: 2-launch fused Hyper-Connection GR Down + SiLU + Split Inject + Inline CompactX(gr_lo_)!
// K4-Split (80 CTAs, zero atomic) cuts 8192->260 from 138.7 us down to ~13-22 us and eliminates
// q4_gr_silu_kernel + fast_quant_compact_u8(gr_lo_)!
bool imma_gr_down_silu_split_compact(const ImmaGrMatDesc& w_down, const float* gr_xn,
                                     float* gr_lo, float* out_inj,
                                     int hc_lr, int hc, bool fused_inj, int rows,
                                     void* scratch, size_t scratch_bytes, void* stream,
                                     ImmaCompactX* out_lo_cx);

// Wave F2: 1-launch fused Hyper-Connection GR Up + Sigmoid Gate + Stream Mean (eliminates slow
// 1-CTA __shfl upstream q4_gr_gate_mean_kernel and zero-writes gr_gate_!).
bool imma_gr_up_gate_mean(const ImmaGrMatDesc& w_up, const ImmaCompactX& lo_cx,
                          const float* gr_xn, float* out_mixed,
                          int n_embd, int hc, int rows, void* stream);

// ROCm Prefill GR epilogue fusion toggle (default OFF, fail-closed).
bool imma_rocm_gr_pf_fuse_epilogue_enabled() noexcept;

// ROCm Prefill GR fused path: SK=4 v2 down -> fused reduce+split+SiLU+lo_quant -> v2 tiled w.up.
// Keeps exact expf(-v) and preserves 64x64 tiled reuse for w.up.
uint8_t* imma_rocm_gr_pf_u8_scratch_ensure(size_t need_bytes) noexcept;
bool imma_gr_pf_down_silu_up_tiled(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                   const float* gr_xn, float* gr_lo, float* out_inj,
                                   float* gr_gate, int hc_lr, int hc, bool fused_inj,
                                   int rows, void* stream,
                                   const ImmaCompactX* pre_cx_xn = nullptr);

// Decode (rows 1..32): compact linear per-row X quant + Direct-Reg Contig64 IMMA (__musa_imma_m16n8k16_mma).
bool imma_u8_decode(const ImmaU8Meta& w, const float* x, float* y, int rows, void* stream,
                    void* x_scratch, size_t x_scratch_bytes,
                    const ImmaU8Meta* w2 = nullptr, float* y2 = nullptr, const void* xq = nullptr,
                    float scale1 = 1.0f, float scale2 = 1.0f);

// Wave M10-S2A: 64x512T Split-K=4 2-KiB-SMEM inline mul_sigmoid + U8 decode (blk.40 attn_output 4096->2048).
bool imma_u8_dense_decode_mulsig(const ImmaU8Meta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale,
                                 void* x_scratch, size_t x_scratch_bytes);

// Wave M10-S2B: Full-wave 32x256T SK4 2-KiB-SMEM fused U8 Shared Expert Gate+Up+SwiGLU (2048->512, rows 1..4)
// and full-wave 32x256T inline-q512 U8 Shared Expert Down (512->2048, rows 1..4).
bool imma_u8_shared_gate_up_swiglu(const ImmaU8Meta& w_gate, const ImmaU8Meta& w_up,
                                   const float* x, const void* xq, float* h_buf,
                                   int rows, float clamp_limit,
                                   void* x_scratch, size_t x_scratch_bytes, void* stream,
                                   float gate_scale = 1.0f, float up_scale = 1.0f,
                                   const ImmaCompactX* prequant_x = nullptr);

bool imma_u8_shared_down_inline_q512(const ImmaU8Meta& w_down, const float* h_buf, float* y,
                                     int rows, void* stream, float out_scale = 1.0f);

// Wave M10-S2C + Wave CDM-9B (B2): Fused 0-ULP MTP eh_concat + CompactX(4096) quantization
// (eliminates gr_xn_ write+read & fast_quant for both contiguous h and DRBT device pointer table d_h_ptrs).
bool imma_u8_eh_concat_compact_4096(const float* e, const float* h,
                                    const float* w_enorm, const float* w_hnorm,
                                    int n_embd, int hc, int rows, float eps,
                                    void* x_scratch, size_t x_scratch_bytes,
                                    void* stream, ImmaCompactX* out_cx);

bool imma_u8_eh_concat_compact_4096_dptrs(const float* e, const float* const* d_h_ptrs,
                                          const float* w_enorm, const float* w_hnorm,
                                          int n_embd, int hc, int rows, float eps,
                                          void* x_scratch, size_t x_scratch_bytes,
                                          void* stream, ImmaCompactX* out_cx);

// Wave CDM-9E (E3): By-value 4-pointer table variant for DRWB (zero device staging, 0 gr_xn_ traffic).
struct ImmaEhHPtrs4 {
    const float* p[4];
};

bool imma_u8_eh_concat_compact_4096_ptrs(const float* e, ImmaEhHPtrs4 h_ptrs,
                                         const float* w_enorm, const float* w_hnorm,
                                         int n_embd, int hc, int rows, float eps,
                                         void* x_scratch, size_t x_scratch_bytes,
                                         void* stream, ImmaCompactX* out_cx);

// Decode multi-matrix fused projection (2..8 repacked matrices sharing the same input x / xq in ONE launch).
bool imma_u8_decode_mixed(const ImmaU8Meta* const* ws, float* const* ys, int count,
                          const float* x, int rows, void* stream,
                          void* x_scratch, size_t x_scratch_bytes, const void* xq = nullptr,
                          const float* out_scales = nullptr);

// Prefill (rows >= 1): per-row X quant+pack into x64 Contig64 layout inside scratch (e.g. e->mqx_)
// + unbroken full-K Zero-SMEM 1w 64x32 (rows <= 384) / low-SMEM 4w u2 128x128 (rows > 384) IMMA GEMM.
bool imma_u8_prefill(const ImmaU8Meta& w, const float* x, float* y, int rows,
                     void* scratch, size_t scratch_bytes, void* stream, float out_scale = 1.0f);

// Multi-matrix Prefill sharing a single X quantization/packing pass across 1..8 matrices with identical n_in.
bool imma_u8_prefill_multi(const ImmaU8Meta* const* ws, float* const* ys, int count,
                           const float* x, int rows, void* scratch, size_t scratch_bytes,
                           void* stream, const float* out_scales = nullptr);

// Wave X71 (Item 2a): Compile-time template-isolated 128-CTA N_TILE=8 re-tile prototype for GR down_prequant.
// Default OFF + fail-closed via HERD_MUSA_GR_DOWN_128CTA_TILE (does NOT alter default 68/36-CTA dispatch).
bool imma_gr_down_128cta_tile_enabled() noexcept;

// Wave X71 (Item 2b): Standalone Graph horizontal overlap schedule prototype for 2xGR.
// Keeps prep, down, finish, and up as 4 DISTINCT kernel launches (NO register-file merge).
// Default OFF + fail-closed via HERD_MUSA_GR_GRAPH_OVERLAP.
bool imma_gr_graph_overlap_enabled() noexcept;

struct ImmaGrOverlapSchedule {
    void* main_stream = nullptr;
    void* aux_stream = nullptr;
    void* fork_event = nullptr;
    void* join_event = nullptr;
    bool use_aux_overlap = false;
    bool serial_fallback = true;
    // Explicit DAG metadata preserving prep -> down -> finish -> up
    const char* stages[4] = {
        "imma_gr_prep_norm_quant_kernel",
        "imma_gr_down_prequant_rN_kernel",
        "imma_gr_finish_lo_quant_kernel",
        "imma_gr_up_gate_mean_128cta_rN_kernel"
    };
};

ImmaGrOverlapSchedule imma_gr_build_overlap_schedule(
    void* main_stream, void* aux_stream, void* fork_event, void* join_event) noexcept;

typedef void (*ImmaGrStageFn)(void* stream, void* ctx);

// Executes prep -> down -> finish -> up as 4 separate launches; when overlap is enabled and
// aux handles are non-null, forks side_fn onto aux_stream fenced by fork_event/join_event.
bool imma_gr_dispatch_overlap_schedule(
    const ImmaGrOverlapSchedule& sched,
    ImmaGrStageFn prep_fn,
    ImmaGrStageFn down_fn,
    ImmaGrStageFn finish_fn,
    ImmaGrStageFn up_fn,
    ImmaGrStageFn side_fn,
    void* ctx) noexcept;

#endif

} // namespace herd::grouped_moe
