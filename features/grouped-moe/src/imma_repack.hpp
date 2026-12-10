#pragma once

#include <cstddef>
#include <cstdint>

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

#if defined(__MUSA_BUILD__)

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
bool imma_quant_compact_u8(const float* x, const void* xq, int n_in, int rows,
                           void* scratch, size_t scratch_bytes, void* stream, ImmaCompactX* out);

// Decode (rows 1..32) consuming an already-quantized ImmaCompactX (zero redundant quant!).
bool imma_u8_decode_prequant(const ImmaU8Meta& w, const ImmaCompactX& cx, float* y,
                             void* stream, float out_scale = 1.0f);

// Wave F2: 1-launch fused U8 Router (ffn_gate_inp) + BF16/F32 Shared Gate (sh_gate_inp, n_out=1).
// Quantizes FP32 xn ONCE into x_scratch (offset 0) and optionally returns the CompactX view
// so downstream moe_shared + moe_card reuse it with ZERO redundant quantization!
bool imma_u8_router_and_shgate(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16,
                               const float* xn, float* rl_out, float* sg_out,
                               int rows, void* x_scratch, size_t x_scratch_bytes,
                               void* stream, float router_scale = 1.0f, ImmaCompactX* out_cx = nullptr);

// Wave K (Black Magic 3): 33-CTA (16 SK4 Router + 1 sh_gate + 16 U4 SK2 Shared_Gate+Up+SwiGLU)
// 256T inline-quant fused kernel for rows == 1, n_in == 2048, sh_n_ff == 512.
// Saturates all 32 MPs (eliminating 15 idle MPs during Router AND shrinking downstream MoE_GU
// from 144 CTAs = 4.5 waves down to 128 CTAs = 4.0 full waves!).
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
};

bool imma_gr_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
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

// Decode (rows 1..32): compact linear per-row X quant + Direct-Reg Contig64 IMMA (__musa_imma_m16n8k16_mma).
bool imma_u8_decode(const ImmaU8Meta& w, const float* x, float* y, int rows, void* stream,
                    void* x_scratch, size_t x_scratch_bytes,
                    const ImmaU8Meta* w2 = nullptr, float* y2 = nullptr, const void* xq = nullptr,
                    float scale1 = 1.0f, float scale2 = 1.0f);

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

#endif

} // namespace herd::grouped_moe
