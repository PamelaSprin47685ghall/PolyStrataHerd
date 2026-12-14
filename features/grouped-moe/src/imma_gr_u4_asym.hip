#include "imma_gr_u4_asym.hpp"

#if defined(__MUSA_BUILD__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace herd::grouped_moe {
namespace {

__device__ __forceinline__ int gr_asym_dp4a_s8(uint32_t a, uint32_t b, int acc) {
    return __dp4a(static_cast<int>(a), static_cast<int>(b), acc);
}

__device__ __forceinline__ int gr_asym_dp_u4_pair(uint32_t w0, uint32_t w1, const uint32_t* xp) {
    int d = gr_asym_dp4a_s8(w0 & 0x0F0F0F0Fu, xp[0], 0);
    d = gr_asym_dp4a_s8((w0 >> 4) & 0x0F0F0F0Fu, xp[4], d);
    d = gr_asym_dp4a_s8(w1 & 0x0F0F0F0Fu, xp[8], d);
    d = gr_asym_dp4a_s8((w1 >> 4) & 0x0F0F0F0Fu, xp[12], d);
    return d;
}

__device__ __forceinline__ void gr_asym_dp_s8_u4(uint4 wv, const uint32_t* xp, int& acc) {
    acc = gr_asym_dp4a_s8(wv.x, xp[0], acc);
    acc = gr_asym_dp4a_s8(wv.y, xp[4], acc);
    acc = gr_asym_dp4a_s8(wv.z, xp[8], acc);
    acc = gr_asym_dp4a_s8(wv.w, xp[12], acc);
}

__device__ __forceinline__ void gr_asym_unpack_h2(uint32_t h2_bits, float& s_out, float& m_out) {
    union {
        uint32_t u;
        __half2 h2;
    } cvt;
    cvt.u = h2_bits;
    s_out = __low2float(cvt.h2);
    m_out = __high2float(cvt.h2);
}

__device__ __forceinline__ uint32_t gr_asym_pack4_s8_from_f4(float4 f, float qinv, int& sum_out) {
    const int q0 = max(-127, min(127, __float2int_rn(f.x * qinv)));
    const int q1 = max(-127, min(127, __float2int_rn(f.y * qinv)));
    const int q2 = max(-127, min(127, __float2int_rn(f.z * qinv)));
    const int q3 = max(-127, min(127, __float2int_rn(f.w * qinv)));
    sum_out += q0 + q1 + q2 + q3;
    return uint32_t(uint8_t(int8_t(q0)))
        | (uint32_t(uint8_t(int8_t(q1))) << 8)
        | (uint32_t(uint8_t(int8_t(q2))) << 16)
        | (uint32_t(uint8_t(int8_t(q3))) << 24);
}

__device__ __forceinline__ float gr_asym_block_max_256(float v, float* s_wmax) {
    const int tid = int(threadIdx.x);
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = v;
    __syncthreads();
    float m = s_wmax[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, s_wmax[i]);
    return m;
}

__device__ __forceinline__ void gr_asym_shfl4_f(float& v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
}

__device__ __forceinline__ void gr_asym_shfl4_i(int& v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
}

// ============================================================================
// Kernel 1: Fused [MoE Combine / Prev-Inject] + RMSNorm + Signed-S8 Grouped Quant
// Grid: (4 streams, rows), Block: 256, raw SMEM = 160 B (<= 2500 B), 0 atomics, 0 __shfl_down_sync.
// Outputs seg_s8_u32 (int8 [-127, 127]), seg_sc, and 0.25f pre-scaled seg_gsum[4*rows*(2048/G)].
// Keeps r_io strictly read-only here (deferred coalesced update runs inside 128-CTA up kernel).
// ============================================================================
template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_s8_kernel(const float* __restrict__ r_io,
                                  const float* __restrict__ block_out,
                                  const float* __restrict__ fo,
                                  const float* __restrict__ sg,
                                  const float* __restrict__ d_exp,
                                  const float* __restrict__ w_moe,
                                  const float* __restrict__ prev_inj,
                                  const float* __restrict__ w_norm,
                                  float* __restrict__ gr_xn,
                                  float* __restrict__ comb_out,
                                  uint32_t* __restrict__ seg_u32,
                                  float* __restrict__ seg_sc,
                                  float* __restrict__ seg_gsum,
                                  int n_used, int rows, float eps) {
    static_assert(G == 64 || G == 128);
    constexpr int kSegGroups = 2048 / G;
    const int ks = int(blockIdx.x);    // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..255

    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ float s_wm[16];

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f0, f1;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
        __syncthreads();
        const uint32_t row_off = uint32_t(r_idx) * 2048u;
        const float sgv = 1.0f / (1.0f + __expf(-sg[r_idx]));
        f0 = reinterpret_cast<const float4*>(fo + row_off)[tid];
        f1 = reinterpret_cast<const float4*>(fo + row_off)[256 + tid];
        f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
        f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
        const uint32_t first_u = uint32_t(first);
#pragma unroll 1
        for (int k = 0; k < n_used; ++k) {
            const float wk = s_wm[k];
            const float4* d4 = reinterpret_cast<const float4*>(d_exp + (first_u + uint32_t(k)) * 2048u);
            const float4 d0 = d4[tid];
            f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
            f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
            const float4 d1 = d4[256 + tid];
            f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
            f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
        }
        if (ks == 0 && comb_out) {
            float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u);
            co4[tid] = f0;
            co4[256 + tid] = f1;
        }
        const float gw = 2.0f * (1.0f / (1.0f + __expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        const float4 r1 = r4[256 + tid];
        f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
        f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
    } else if constexpr (WRITE_PREV) {
        const float gw = 2.0f * (1.0f / (1.0f + __expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
        const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
        f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f0 = r4[tid];
        f1 = r4[256 + tid];
    }

    // RMSNorm across 2048 elements of stream ks
    float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
    if ((tid & 31) == 0) {
        s_wrms[tid >> 5] = ss0;
        s_wrms[8 + (tid >> 5)] = ss1;
    }
    __syncthreads();
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);

    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
    {
        const float4 w0 = wn4[tid];
        f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
        reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
    }
    {
        const float4 w1 = wn4[256 + tid];
        f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
        reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
    }

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    const float amax = gr_asym_block_max_256(am, s_wmax);
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int s0 = 0;
    int s1 = 0;
    uint32_t v_lo = 0u;
    uint32_t v_hi = 0u;
    if (amax > 0.0f) {
        v_lo = gr_asym_pack4_s8_from_f4(f0, qinv, s0);
        v_hi = gr_asym_pack4_s8_from_f4(f1, qinv, s1);
    }

    const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(r_idx);
    uint32_t* dst = seg_u32 + seg_idx * 512u;
    dst[tid] = v_lo;
    dst[256 + tid] = v_hi;

    // Sub-warp / warp reduction for per-group activation sum, pre-scaled by 0.25f (exact power of 2).
    // f0 maps tid 0..255 -> elems 0..1023; f1 maps tid 0..255 -> elems 1024..2047.
    float* gsum_dst = seg_gsum + seg_idx * size_t(kSegGroups);
    if constexpr (G == 64) {
        // 16 contiguous threads = 64 elems = 1 group (half-warp, zero barrier!)
        s0 += __shfl_xor_sync(0xffffffffu, s0, 8); s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 4); s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        if ((tid & 15) == 0) {
            const int g_lo = tid >> 4; // 0..15
            gsum_dst[g_lo] = float(s0) * 0.25f;
            gsum_dst[16 + g_lo] = float(s1) * 0.25f;
        }
    } else {
        // 32 contiguous threads = 128 elems = 1 full warp (zero barrier!)
        s0 += __shfl_xor_sync(0xffffffffu, s0, 16); s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 8);  s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 4);  s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2);  s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);  s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        if ((tid & 31) == 0) {
            const int g_lo = tid >> 5; // 0..7
            gsum_dst[g_lo] = float(s0) * 0.25f;
            gsum_dst[8 + g_lo] = float(s1) * 0.25f;
        }
    }
    if (tid == 0) seg_sc[seg_idx] = xsc;
}

// ============================================================================
// Kernel 2: Asymmetric Group-U4 GR Down + S8 Inject Tail (CTA-uniform sub_g split)
// Grid: ((n_act + 15) / 16, 4 streams, 1), Block: 256, __launch_bounds__(256, 4).
// Raw SMEM: sx[512] (2048 B) + s_gsum[2048/G] (128 B for G=64, 64 B for G=128) = 2176 B / 2112 B.
// R == 8 uses dual row-half mapping (r_half = tid >> 7, kt_loc = (tid >> 6) & 1):
//   100% active threads (256/256), only 4 FP32 accumulators/thread (<= 48 VGPR, 0 LMEM), 1x weight read!
// Outputs fully scaled FP32 per-stream partials for BOTH U4 rows [0..u4_rows-1] and S8 tail rows.
// ============================================================================
template <int G, int R>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_u4_asym_rN_kernel(const uint4* __restrict__ w_u4,
                               const void* __restrict__ w_meta,
                               const uint4* __restrict__ w_tail,
                               const float* __restrict__ w_tail_scales,
                               const uint32_t* __restrict__ seg_u32,
                               const float* __restrict__ seg_sc,
                               const float* __restrict__ seg_gsum,
                               float* __restrict__ partials,
                               int n_in, int u4_rows, int tail_rows,
                               int part_stride, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4 || R == 8);

    constexpr int kSegGroups = 2048 / G;   // 32 (G=64) or 16 (G=128)
    constexpr int kPasses = R;             // 1, 2, 4, 8
    constexpr int kStride = 512 / R;       // 512, 256, 128, 64 uint32s/row/pass
    constexpr int kPassGroups = kSegGroups / kPasses; // 32/16/8/4 (G=64) or 16/8/4/2 (G=128)
    constexpr int kRedSlots = (R == 8) ? 32 : 64;

    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int u4_sub_groups = u4_rows >> 4;

    __shared__ union {
        uint32_t sx[512];
        float sr_f[R][kRedSlots];
        int sr_tail[R][(R == 8) ? 16 : 64];
    } sm;
    __shared__ float s_gsum[kSegGroups]; // R * kPassGroups == kSegGroups always!

    const size_t seg_row_base = size_t(ks) * size_t(rows);
    const uint32_t* seg_base = seg_u32 + seg_row_base * 512u;
    const float* gsum_base = seg_gsum + seg_row_base * size_t(kSegGroups);
    const float* sc_base = seg_sc + seg_row_base;

    auto load_chunk = [&](int p, bool need_gsum) {
        if constexpr (R == 1) {
            sm.sx[tid]       = seg_base[size_t(tid)];
            sm.sx[256 + tid] = seg_base[256u + size_t(tid)];
        } else if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = seg_base[size_t(off)];
            sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)] : 0u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;  // 0..1
            const int wi = tid & 127; // 0..127
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]       : 0u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)]   : 0u;
        } else {
            const int ri = tid >> 6; // 0..3
            const int wi = tid & 63; // 0..63
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0u;
        }
        if (need_gsum && tid < kSegGroups) {
            const int ri = tid / kPassGroups;
            const int gi = tid & (kPassGroups - 1);
            s_gsum[tid] = (ri < rows) ? gsum_base[size_t(ri) * size_t(kSegGroups) + size_t(p * kPassGroups + gi)]
                                      : 0.0f;
        }
    };

    if (sub_g < u4_sub_groups) {
        // ---- CTA-uniform Branch A: Contig64 Asymmetric Group-U4 ----
        load_chunk(0, true);
        __syncthreads();

        const int b64 = sub_g >> 2;
        const int sub = sub_g & 3;
        const int lane64 = tid & 63;
        const int r16 = lane64 >> 2;
        const int k4 = lane64 & 3;
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2; // 16 for n_in=8192
        const int kt_beg = ks * k128_seg;

        auto dp_u4_pair = [&](uint32_t w0, uint32_t w1, const uint32_t* xp) -> int {
            int d = gr_asym_dp4a_s8(w0 & 0x0F0F0F0Fu, xp[0], 0);
            d = gr_asym_dp4a_s8((w0 >> 4) & 0x0F0F0F0Fu, xp[4], d);
            d = gr_asym_dp4a_s8(w1 & 0x0F0F0F0Fu, xp[8], d);
            d = gr_asym_dp4a_s8((w1 >> 4) & 0x0F0F0F0Fu, xp[12], d);
            return d;
        };

        if constexpr (R == 8) {
            // Dual row-half: r_half=0 computes rows 0..3, r_half=1 computes rows 4..7;
            // kt_loc=0..1 covers both kt128 tiles in each 256-elem pass -> 256/256 active threads!
            const int r_half = tid >> 7;        // 0 or 1
            const int kt_loc = (tid >> 6) & 1;  // 0 or 1
            const int r_off = r_half * 4;
            const size_t w_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                                + size_t(kt_beg + kt_loc) * 256u;
            const size_t m_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                                + size_t(kt_beg + kt_loc) * 64u;
            const uint4* wp = w_u4 + w_base;
            float facc0 = 0.0f, facc1 = 0.0f, facc2 = 0.0f, facc3 = 0.0f;

#pragma unroll 1
            for (int p = 0; p < 8; ++p) {
                const uint4 wv = wp[size_t(p) * 512u];
                const uint32_t* xp0 = sm.sx + r_off * 64 + kt_loc * 32 + k4;
                if constexpr (G == 64) {
                    const uint2 m2 = reinterpret_cast<const uint2*>(w_meta)[m_base + size_t(p) * 128u];
                    float s0, z0, s1, z1;
                    gr_asym_unpack_h2(m2.x, s0, z0);
                    gr_asym_unpack_h2(m2.y, s1, z1);
                    const int g0 = kt_loc * 2;
                    facc0 = fmaf(s0, float(dp_u4_pair(wv.x, wv.y, xp0 + 0 * 64)),
                                 fmaf(z0, s_gsum[(r_off + 0) * 4 + g0], facc0));
                    facc1 = fmaf(s0, float(dp_u4_pair(wv.x, wv.y, xp0 + 1 * 64)),
                                 fmaf(z0, s_gsum[(r_off + 1) * 4 + g0], facc1));
                    facc2 = fmaf(s0, float(dp_u4_pair(wv.x, wv.y, xp0 + 2 * 64)),
                                 fmaf(z0, s_gsum[(r_off + 2) * 4 + g0], facc2));
                    facc3 = fmaf(s0, float(dp_u4_pair(wv.x, wv.y, xp0 + 3 * 64)),
                                 fmaf(z0, s_gsum[(r_off + 3) * 4 + g0], facc3));

                    const int g1 = g0 + 1;
                    facc0 = fmaf(s1, float(dp_u4_pair(wv.z, wv.w, xp0 + 0 * 64 + 16)),
                                 fmaf(z1, s_gsum[(r_off + 0) * 4 + g1], facc0));
                    facc1 = fmaf(s1, float(dp_u4_pair(wv.z, wv.w, xp0 + 1 * 64 + 16)),
                                 fmaf(z1, s_gsum[(r_off + 1) * 4 + g1], facc1));
                    facc2 = fmaf(s1, float(dp_u4_pair(wv.z, wv.w, xp0 + 2 * 64 + 16)),
                                 fmaf(z1, s_gsum[(r_off + 2) * 4 + g1], facc2));
                    facc3 = fmaf(s1, float(dp_u4_pair(wv.z, wv.w, xp0 + 3 * 64 + 16)),
                                 fmaf(z1, s_gsum[(r_off + 3) * 4 + g1], facc3));
                } else {
                    const uint32_t mb = reinterpret_cast<const uint32_t*>(w_meta)[m_base + size_t(p) * 128u];
                    float s0, z0;
                    gr_asym_unpack_h2(mb, s0, z0);
                    const int g0 = kt_loc;
                    int d0 = dp_u4_pair(wv.x, wv.y, xp0 + 0 * 64) + dp_u4_pair(wv.z, wv.w, xp0 + 0 * 64 + 16);
                    int d1 = dp_u4_pair(wv.x, wv.y, xp0 + 1 * 64) + dp_u4_pair(wv.z, wv.w, xp0 + 1 * 64 + 16);
                    int d2 = dp_u4_pair(wv.x, wv.y, xp0 + 2 * 64) + dp_u4_pair(wv.z, wv.w, xp0 + 2 * 64 + 16);
                    int d3 = dp_u4_pair(wv.x, wv.y, xp0 + 3 * 64) + dp_u4_pair(wv.z, wv.w, xp0 + 3 * 64 + 16);
                    facc0 = fmaf(s0, float(d0), fmaf(z0, s_gsum[(r_off + 0) * 2 + g0], facc0));
                    facc1 = fmaf(s0, float(d1), fmaf(z0, s_gsum[(r_off + 1) * 2 + g0], facc1));
                    facc2 = fmaf(s0, float(d2), fmaf(z0, s_gsum[(r_off + 2) * 2 + g0], facc2));
                    facc3 = fmaf(s0, float(d3), fmaf(z0, s_gsum[(r_off + 3) * 2 + g0], facc3));
                }
                if (p + 1 < 8) {
                    __syncthreads();
                    load_chunk(p + 1, true);
                    __syncthreads();
                }
            }

            gr_asym_shfl4_f(facc0);
            gr_asym_shfl4_f(facc1);
            gr_asym_shfl4_f(facc2);
            gr_asym_shfl4_f(facc3);
            __syncthreads();
            if (k4 == 0) {
                const int rslot = kt_loc * 16 + r16;
                sm.sr_f[r_off + 0][rslot] = facc0;
                sm.sr_f[r_off + 1][rslot] = facc1;
                sm.sr_f[r_off + 2][rslot] = facc2;
                sm.sr_f[r_off + 3][rslot] = facc3;
            }
            __syncthreads();
            if (tid < 16) {
#pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    if (ri < rows) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid];
                        partials[(size_t(ri) * 4u + size_t(ks)) * size_t(part_stride) +
                                 size_t(sub_g * 16 + tid)] = dot_f * sc_base[ri];
                    }
                }
            }
        } else {
            // R in {1, 2, 4}: k_sub in 0..3 strides kt across k_p = 16 / R tiles per pass
            const int k_sub = tid >> 6;
            const int k_p = k128_seg / kPasses; // 16, 8, 4
            const size_t w_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                                + size_t(kt_beg + k_sub) * 256u;
            const size_t m_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                                + size_t(kt_beg + k_sub) * 64u;
            const uint4* wp = w_u4 + w_base;
            size_t m_cur = m_base;

            float facc0 = 0.0f;
            float facc1 = 0.0f;
            float facc2 = 0.0f;
            float facc3 = 0.0f;

            uint4 wv = wp[0];
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_p) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < kPasses) {
                        wp += size_t(k_p + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    if constexpr (G == 64) {
                        const uint2 m2 = reinterpret_cast<const uint2*>(w_meta)[m_cur];
                        float s0, z0, s1, z1;
                        gr_asym_unpack_h2(m2.x, s0, z0);
                        gr_asym_unpack_h2(m2.y, s1, z1);
                        const int g0 = kt * 2;
                        const int g1 = g0 + 1;
                        facc0 = fmaf(s0, float(dp_u4_pair(wv.x, wv.y, xp0 + 0 * kStride)),
                                     fmaf(z0, s_gsum[0 * kPassGroups + g0], facc0));
                        facc0 = fmaf(s1, float(dp_u4_pair(wv.z, wv.w, xp0 + 0 * kStride + 16)),
                                     fmaf(z1, s_gsum[0 * kPassGroups + g1], facc0));
                        if constexpr (R >= 2) {
                            facc1 = fmaf(s0, float(dp_u4_pair(wv.x, wv.y, xp0 + 1 * kStride)),
                                         fmaf(z0, s_gsum[1 * kPassGroups + g0], facc1));
                            facc1 = fmaf(s1, float(dp_u4_pair(wv.z, wv.w, xp0 + 1 * kStride + 16)),
                                         fmaf(z1, s_gsum[1 * kPassGroups + g1], facc1));
                        }
                        if constexpr (R >= 4) {
                            facc2 = fmaf(s0, float(dp_u4_pair(wv.x, wv.y, xp0 + 2 * kStride)),
                                         fmaf(z0, s_gsum[2 * kPassGroups + g0], facc2));
                            facc2 = fmaf(s1, float(dp_u4_pair(wv.z, wv.w, xp0 + 2 * kStride + 16)),
                                         fmaf(z1, s_gsum[2 * kPassGroups + g1], facc2));
                            facc3 = fmaf(s0, float(dp_u4_pair(wv.x, wv.y, xp0 + 3 * kStride)),
                                         fmaf(z0, s_gsum[3 * kPassGroups + g0], facc3));
                            facc3 = fmaf(s1, float(dp_u4_pair(wv.z, wv.w, xp0 + 3 * kStride + 16)),
                                         fmaf(z1, s_gsum[3 * kPassGroups + g1], facc3));
                        }
                    } else {
                        const uint32_t mb = reinterpret_cast<const uint32_t*>(w_meta)[m_cur];
                        float s0, z0;
                        gr_asym_unpack_h2(mb, s0, z0);
                        const int g0 = kt;
                        int d0 = dp_u4_pair(wv.x, wv.y, xp0 + 0 * kStride)
                               + dp_u4_pair(wv.z, wv.w, xp0 + 0 * kStride + 16);
                        facc0 = fmaf(s0, float(d0), fmaf(z0, s_gsum[0 * kPassGroups + g0], facc0));
                        if constexpr (R >= 2) {
                            int d1 = dp_u4_pair(wv.x, wv.y, xp0 + 1 * kStride)
                                   + dp_u4_pair(wv.z, wv.w, xp0 + 1 * kStride + 16);
                            facc1 = fmaf(s0, float(d1), fmaf(z0, s_gsum[1 * kPassGroups + g0], facc1));
                        }
                        if constexpr (R >= 4) {
                            int d2 = dp_u4_pair(wv.x, wv.y, xp0 + 2 * kStride)
                                   + dp_u4_pair(wv.z, wv.w, xp0 + 2 * kStride + 16);
                            facc2 = fmaf(s0, float(d2), fmaf(z0, s_gsum[2 * kPassGroups + g0], facc2));
                            int d3 = dp_u4_pair(wv.x, wv.y, xp0 + 3 * kStride)
                                   + dp_u4_pair(wv.z, wv.w, xp0 + 3 * kStride + 16);
                            facc3 = fmaf(s0, float(d3), fmaf(z0, s_gsum[3 * kPassGroups + g0], facc3));
                        }
                    }
                    if (kt + 4 < k_p) {
                        m_cur += 256u;
                    } else if (p + 1 < kPasses) {
                        m_cur += size_t(k_p + k_sub - kt) * 64u;
                    }
                    wv = wv_nxt;
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(p + 1, true);
                    __syncthreads();
                }
            }

            gr_asym_shfl4_f(facc0);
            if constexpr (R >= 2) gr_asym_shfl4_f(facc1);
            if constexpr (R >= 4) { gr_asym_shfl4_f(facc2); gr_asym_shfl4_f(facc3); }
            __syncthreads();
            if (k4 == 0) {
                const int rslot = k_sub * 16 + r16;
                sm.sr_f[0][rslot] = facc0;
                if constexpr (R >= 2) sm.sr_f[1][rslot] = facc1;
                if constexpr (R >= 4) {
                    sm.sr_f[2][rslot] = facc2;
                    sm.sr_f[3][rslot] = facc3;
                }
            }
            __syncthreads();
            if (tid < 16) {
#pragma unroll
                for (int ri = 0; ri < R; ++ri) {
                    if (ri < rows) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid]
                                          + sm.sr_f[ri][32 + tid] + sm.sr_f[ri][48 + tid];
                        partials[(size_t(ri) * 4u + size_t(ks)) * size_t(part_stride) +
                                 size_t(sub_g * 16 + tid)] = dot_f * sc_base[ri];
                    }
                }
            }
        }
    } else {
        // ---- CTA-uniform Branch B: Symmetric Per-Row S8 Inject Tail (up to 4 rows) ----
        load_chunk(0, false);
        __syncthreads();

        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;       // 32 for n_in=8192
        const int k_p64 = k64_seg / kPasses; // 32, 16, 8, 4
        const int kt64_beg = ks * k64_seg;

        auto dp_s8_u4 = [&](uint4 wv, const uint32_t* xp, int& acc) {
            acc = gr_asym_dp4a_s8(wv.x, xp[0], acc);
            acc = gr_asym_dp4a_s8(wv.y, xp[4], acc);
            acc = gr_asym_dp4a_s8(wv.z, xp[8], acc);
            acc = gr_asym_dp4a_s8(wv.w, xp[12], acc);
        };

        if constexpr (R == 8) {
            const int r_half = tid >> 7;       // 0 or 1
            const int k_sub8 = (tid >> 4) & 7; // 0..3 active (k_p64 == 4)
            const int tr = (tid >> 2) & 3;     // 0..3
            const int k4 = tid & 3;
            const int r_off = r_half * 4;
            int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
#pragma unroll 1
            for (int p = 0; p < 8; ++p) {
                if (k_sub8 < 4 && tr < tail_rows) {
                    const int kt_glob = kt64_beg + p * 4 + k_sub8;
                    const uint4 wv = w_tail[(size_t(kt_glob) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
                    const uint32_t* xp0 = sm.sx + r_off * 64 + k_sub8 * 16 + k4;
                    dp_s8_u4(wv, xp0 + 0 * 64, acc0);
                    dp_s8_u4(wv, xp0 + 1 * 64, acc1);
                    dp_s8_u4(wv, xp0 + 2 * 64, acc2);
                    dp_s8_u4(wv, xp0 + 3 * 64, acc3);
                }
                if (p + 1 < 8) {
                    __syncthreads();
                    load_chunk(p + 1, false);
                    __syncthreads();
                }
            }
            gr_asym_shfl4_i(acc0);
            gr_asym_shfl4_i(acc1);
            gr_asym_shfl4_i(acc2);
            gr_asym_shfl4_i(acc3);
            __syncthreads();
            if (k4 == 0 && k_sub8 < 4) {
                const int tslot = tr * 4 + k_sub8;
                sm.sr_tail[r_off + 0][tslot] = acc0;
                sm.sr_tail[r_off + 1][tslot] = acc1;
                sm.sr_tail[r_off + 2][tslot] = acc2;
                sm.sr_tail[r_off + 3][tslot] = acc3;
            }
            __syncthreads();
            if (tid < tail_rows) {
                const float tsc = w_tail_scales[tid];
#pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    if (ri < rows) {
                        const int sdot = sm.sr_tail[ri][tid * 4 + 0] + sm.sr_tail[ri][tid * 4 + 1]
                                       + sm.sr_tail[ri][tid * 4 + 2] + sm.sr_tail[ri][tid * 4 + 3];
                        partials[(size_t(ri) * 4u + size_t(ks)) * size_t(part_stride) +
                                 size_t(u4_rows + tid)] = float(sdot) * (tsc * sc_base[ri]);
                    }
                }
            }
        } else {
            const int k_sub16 = tid >> 4;  // 0..15
            const int tr = (tid >> 2) & 3; // 0..3
            const int k4 = tid & 3;
            int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
                if (tr < tail_rows) {
#pragma unroll 1
                    for (int kt = k_sub16; kt < k_p64; kt += 16) {
                        const int kt_glob = kt64_beg + p * k_p64 + kt;
                        const uint4 wv = w_tail[(size_t(kt_glob) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
                        const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                        dp_s8_u4(wv, xp0 + 0 * kStride, acc0);
                        if constexpr (R >= 2) dp_s8_u4(wv, xp0 + 1 * kStride, acc1);
                        if constexpr (R >= 4) {
                            dp_s8_u4(wv, xp0 + 2 * kStride, acc2);
                            dp_s8_u4(wv, xp0 + 3 * kStride, acc3);
                        }
                    }
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(p + 1, false);
                    __syncthreads();
                }
            }
            gr_asym_shfl4_i(acc0);
            if constexpr (R >= 2) gr_asym_shfl4_i(acc1);
            if constexpr (R >= 4) { gr_asym_shfl4_i(acc2); gr_asym_shfl4_i(acc3); }
            __syncthreads();
            if (k4 == 0) {
                const int tslot = tr * 16 + k_sub16;
                sm.sr_tail[0][tslot] = acc0;
                if constexpr (R >= 2) sm.sr_tail[1][tslot] = acc1;
                if constexpr (R >= 4) {
                    sm.sr_tail[2][tslot] = acc2;
                    sm.sr_tail[3][tslot] = acc3;
                }
            }
            __syncthreads();
            if (tid < tail_rows) {
                const float tsc = w_tail_scales[tid];
#pragma unroll
                for (int ri = 0; ri < R; ++ri) {
                    if (ri < rows) {
                        int sdot = 0;
#pragma unroll
                        for (int s = 0; s < 16; ++s) sdot += sm.sr_tail[ri][tid * 16 + s];
                        partials[(size_t(ri) * 4u + size_t(ks)) * size_t(part_stride) +
                                 size_t(u4_rows + tid)] = float(sdot) * (tsc * sc_base[ri]);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel 3: GR 4-Stream Partial Reduction + Inject Out + SiLU + Signed-S8 Lo-Quant
// Grid: (rows), Block: 256, __launch_bounds__(256, 4), raw SMEM = 64 B.
// Outputs lo_s8_u32 (int8 [-127, 127]), lo_sc (pre-multiplied by up_out_scale),
// and 0.25f pre-scaled lo_gsum[rows * (256 / G)].
// ============================================================================
template <int G>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_lo_quant_s8_kernel(const float* __restrict__ partials,
                                  float down_out_scale, int part_stride,
                                  float* __restrict__ gr_lo,
                                  float* __restrict__ out_inj, bool fused_inj,
                                  uint32_t* __restrict__ lo_u32,
                                  float* __restrict__ lo_sc_out,
                                  float* __restrict__ lo_gsum_out,
                                  float up_out_scale, int hc_lr) {
    static_assert(G == 64 || G == 128);
    constexpr int kUpGroups = 256 / G;
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];

    const float* pbase = partials + size_t(row) * 4u * size_t(part_stride);
    auto finish_dot = [&](int mr) -> float {
        const float sum4 = pbase[0u * size_t(part_stride) + size_t(mr)]
                         + pbase[1u * size_t(part_stride) + size_t(mr)]
                         + pbase[2u * size_t(part_stride) + size_t(mr)]
                         + pbase[3u * size_t(part_stride) + size_t(mr)];
        return sum4 * down_out_scale;
    };

    if (fused_inj && out_inj && tid < 4) {
        out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
    }

    float y = 0.0f;
    if (tid < hc_lr) {
        const float v = finish_dot(tid) * 0.25f;
        y = v / (1.0f + __expf(-v));
        if (gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
    }

    const float row_amax = gr_asym_block_max_256(fabsf(y), s_wmax);
    const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    int q = 0;
    if (tid < hc_lr && row_amax > 0.0f) {
        q = max(-127, min(127, __float2int_rn(y * lo_inv)));
    }

    const uint32_t b0 = uint32_t(uint8_t(int8_t(q)));
    const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
    if (tid < hc_lr && (tid & 3) == 0) {
        lo_u32[size_t(row) * 64u + size_t(tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    // Per-warp 32-element sum -> merge 2 warps (G=64) or 4 warps (G=128) -> pre-scale by 0.25f
    int wq = q;
    wq += __shfl_xor_sync(0xffffffffu, wq, 16);
    wq += __shfl_xor_sync(0xffffffffu, wq, 8);
    wq += __shfl_xor_sync(0xffffffffu, wq, 4);
    wq += __shfl_xor_sync(0xffffffffu, wq, 2);
    wq += __shfl_xor_sync(0xffffffffu, wq, 1);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = wq;
    __syncthreads();

    if constexpr (G == 64) {
        if (tid < 4) {
            lo_gsum_out[size_t(row) * size_t(kUpGroups) + size_t(tid)] =
                float(s_wsum[tid * 2] + s_wsum[tid * 2 + 1]) * 0.25f;
        }
    } else {
        if (tid < 2) {
            lo_gsum_out[size_t(row) * size_t(kUpGroups) + size_t(tid)] =
                float(s_wsum[tid * 4 + 0] + s_wsum[tid * 4 + 1] +
                      s_wsum[tid * 4 + 2] + s_wsum[tid * 4 + 3]) * 0.25f;
        }
    }
    if (tid == 0) lo_sc_out[row] = lo_sc;
}

// ============================================================================
// Kernel 4: 128-CTA Asymmetric Group-U4 GR Up + Gate + Mean + Deferred r_io Update
// Grid: (128), Block: 256, __launch_bounds__(256, 4).
// Raw SMEM: R=1: 276/268 B, R=2: 552/536 B, R=4: 1104/1072 B, R=8: 2208/2144 B (<= 2500 B).
// Single 128-bit (G=64 uint4) / 64-bit (G=128 uint2) metadata load per row when hc_lr == 256!
// ============================================================================
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel(const uint32_t* __restrict__ lo_u32,
                                              const float* __restrict__ lo_sc_in,
                                              const float* __restrict__ lo_gsum_in,
                                              const uint4* __restrict__ w_up,
                                              const void* __restrict__ w_up_meta,
                                              const float* __restrict__ gr_xn,
                                              float* __restrict__ out_mixed,
                                              float* __restrict__ r_io,
                                              const float* __restrict__ prev_ao,
                                              const float* __restrict__ prev_inj,
                                              int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4 || R == 8);
    constexpr int kUpGroups = 256 / G; // 4 (G=64) or 2 (G=128)

    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3 (HC stream)
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;  // 0..2047
    const int mr = c * 2048 + d;     // 0..8191

    __shared__ union {
        uint32_t s_lo[R * 64];
        float s_mix[R * 64];
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];

    if constexpr (R == 1) {
        if (tid < 64) buf.s_lo[tid] = lo_u32[tid];
    } else if constexpr (R == 2) {
        if (tid < 128) {
            const int r = tid >> 6;
            buf.s_lo[tid] = (r < rows) ? lo_u32[tid] : 0u;
        }
    } else if constexpr (R == 4) {
        const int r = tid >> 6;
        buf.s_lo[tid] = (r < rows) ? lo_u32[tid] : 0u;
    } else {
        const int r0 = tid >> 6;
        const int r1 = r0 + 4;
        buf.s_lo[tid]       = (r0 < rows) ? lo_u32[tid]       : 0u;
        buf.s_lo[256 + tid] = (r1 < rows) ? lo_u32[256 + tid] : 0u;
    }
    if (tid < R) {
        s_lo_sc[tid] = (tid < rows) ? lo_sc_in[tid] : 0.0f;
    }
    if (tid < R * kUpGroups) {
        const int r = tid / kUpGroups;
        s_lo_gsum[tid] = (r < rows) ? lo_gsum_in[tid] : 0.0f;
    }

    if constexpr (UPDATE_R) {
        if (k4 < rows) {
            const float gw = 2.0f * (1.0f / (1.0f + __expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
        if constexpr (R == 8) {
            const int r2 = 4 + k4;
            if (r2 < rows) {
                const float gw = 2.0f * (1.0f / (1.0f + __expf(-prev_inj[size_t(r2) * 4u + size_t(c)] * 0.25f)));
                const float ao = prev_ao[size_t(r2) * 2048u + size_t(d)];
                const size_t r_off = (size_t(r2) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    auto dp_u4_pair = [&](uint32_t w0, uint32_t w1, const uint32_t* xp) -> int {
        int acc = gr_asym_dp4a_s8(w0 & 0x0F0F0F0Fu, xp[0], 0);
        acc = gr_asym_dp4a_s8((w0 >> 4) & 0x0F0F0F0Fu, xp[4], acc);
        acc = gr_asym_dp4a_s8(w1 & 0x0F0F0F0Fu, xp[8], acc);
        acc = gr_asym_dp4a_s8((w1 >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        return acc;
    };

    auto accum_group64 = [&](uint32_t w0, uint32_t w1, uint32_t h2_bits, int off, int g) {
        float sg, mg;
        gr_asym_unpack_h2(h2_bits, sg, mg);
        a0 = fmaf(sg, float(dp_u4_pair(w0, w1, buf.s_lo + 0 * 64 + off)),
                  fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
        if constexpr (R >= 2) {
            a1 = fmaf(sg, float(dp_u4_pair(w0, w1, buf.s_lo + 1 * 64 + off)),
                      fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
        }
        if constexpr (R >= 4) {
            a2 = fmaf(sg, float(dp_u4_pair(w0, w1, buf.s_lo + 2 * 64 + off)),
                      fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
            a3 = fmaf(sg, float(dp_u4_pair(w0, w1, buf.s_lo + 3 * 64 + off)),
                      fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
        }
        if constexpr (R == 8) {
            a4 = fmaf(sg, float(dp_u4_pair(w0, w1, buf.s_lo + 4 * 64 + off)),
                      fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
            a5 = fmaf(sg, float(dp_u4_pair(w0, w1, buf.s_lo + 5 * 64 + off)),
                      fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
            a6 = fmaf(sg, float(dp_u4_pair(w0, w1, buf.s_lo + 6 * 64 + off)),
                      fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
            a7 = fmaf(sg, float(dp_u4_pair(w0, w1, buf.s_lo + 7 * 64 + off)),
                      fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
        }
    };

    auto accum_group128 = [&](uint4 wv, uint32_t h2_bits, int off, int g) {
        float sg, mg;
        gr_asym_unpack_h2(h2_bits, sg, mg);
        auto dp128 = [&](const uint32_t* xp) -> int {
            return dp_u4_pair(wv.x, wv.y, xp) + dp_u4_pair(wv.z, wv.w, xp + 16);
        };
        a0 = fmaf(sg, float(dp128(buf.s_lo + 0 * 64 + off)), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
        if constexpr (R >= 2) {
            a1 = fmaf(sg, float(dp128(buf.s_lo + 1 * 64 + off)), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
        }
        if constexpr (R >= 4) {
            a2 = fmaf(sg, float(dp128(buf.s_lo + 2 * 64 + off)), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
            a3 = fmaf(sg, float(dp128(buf.s_lo + 3 * 64 + off)), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
        }
        if constexpr (R == 8) {
            a4 = fmaf(sg, float(dp128(buf.s_lo + 4 * 64 + off)), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
            a5 = fmaf(sg, float(dp128(buf.s_lo + 5 * 64 + off)), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
            a6 = fmaf(sg, float(dp128(buf.s_lo + 6 * 64 + off)), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
            a7 = fmaf(sg, float(dp128(buf.s_lo + 7 * 64 + off)), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
        }
    };

    const int k128 = hc_lr >> 7; // 2 (standard hc_lr=256) or 1 (hc_lr=128)
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
    if (k128 == 2) {
        // Fast path: hc_lr == 256 -> row-major uint4 (G=64) or uint2 (G=128) in 1 coalesced load!
        const uint4 w0 = wp[0];
        const uint4 w1 = wp[256];
        if constexpr (G == 64) {
            const uint4 m4 = reinterpret_cast<const uint4*>(w_up_meta)[mr];
            accum_group64(w0.x, w0.y, m4.x, 0 + k4, 0);
            accum_group64(w0.z, w0.w, m4.y, 16 + k4, 1);
            accum_group64(w1.x, w1.y, m4.z, 32 + k4, 2);
            accum_group64(w1.z, w1.w, m4.w, 48 + k4, 3);
        } else {
            const uint2 m2 = reinterpret_cast<const uint2*>(w_up_meta)[mr];
            accum_group128(w0, m2.x, 0 + k4, 0);
            accum_group128(w1, m2.y, 32 + k4, 1);
        }
    } else if (k128 == 1) {
        // Fallback hc_lr == 128 (tile-major meta with k128 == 1)
        const uint4 w0 = wp[0];
        const size_t m_idx = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(row16);
        if constexpr (G == 64) {
            const uint2 m2 = reinterpret_cast<const uint2*>(w_up_meta)[m_idx];
            accum_group64(w0.x, w0.y, m2.x, 0 + k4, 0);
            accum_group64(w0.z, w0.w, m2.y, 16 + k4, 1);
        } else {
            const uint32_t mb = reinterpret_cast<const uint32_t*>(w_up_meta)[m_idx];
            accum_group128(w0, mb, 0 + k4, 0);
        }
    }

    gr_asym_shfl4_f(a0);
    if constexpr (R >= 2) gr_asym_shfl4_f(a1);
    if constexpr (R >= 4) { gr_asym_shfl4_f(a2); gr_asym_shfl4_f(a3); }
    if constexpr (R == 8) { gr_asym_shfl4_f(a4); gr_asym_shfl4_f(a5); gr_asym_shfl4_f(a6); gr_asym_shfl4_f(a7); }

    __syncthreads(); // WAR barrier: retire buf.s_lo before writing buf.s_mix
    if (k4 == 0) {
        auto store_stream = [&](int r, float acc) {
            if (r >= rows) return;
            const float gate = acc * s_lo_sc[r];
            const float sig = 1.0f / (1.0f + __expf(-gate));
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        if constexpr (R >= 2) store_stream(1, a1);
        if constexpr (R >= 4) { store_stream(2, a2); store_stream(3, a3); }
        if constexpr (R == 8) {
            store_stream(4, a4); store_stream(5, a5);
            store_stream(6, a6); store_stream(7, a7);
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}

// ============================================================================
// Kernel 5: General Signed-S8 Grouped Activation Quantizer (Prefill & Dense Decode)
// Supports arbitrary n_in >= 128 (n_in % 128 == 0, including n_in == 256 and n_in == 8192)
// and arbitrary rows >= 1 with safe stride loop (never skips n_in == 256!).
// Grid: (rows), Block: 256, __launch_bounds__(256, 4), raw SMEM = 32 B.
// ============================================================================
template <int G>
__global__ void __launch_bounds__(256, 4)
imma_quant_compact_s8_grouped_kernel(const float* __restrict__ x,
                                     uint32_t* __restrict__ dst_u32,
                                     float* __restrict__ dst_sc,
                                     float* __restrict__ dst_gsum,
                                     int n_in) {
    static_assert(G == 64 || G == 128);
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int n4 = n_in >> 2;
    const int n_groups = n_in / G;
    const float4* x4 = reinterpret_cast<const float4*>(x + size_t(row) * size_t(n_in));

    __shared__ float s_wmax[8];

    float am = 0.0f;
#pragma unroll 1
    for (int v = tid; v < n4; v += 256) {
        const float4 f = x4[v];
        const float fa = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
        am = fmaxf(am, fa);
    }
    const float amax = gr_asym_block_max_256(am, s_wmax);
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) dst_sc[row] = sc;

    uint32_t* out_u32 = dst_u32 + size_t(row) * size_t(n4);
    float* out_gsum = dst_gsum + size_t(row) * size_t(n_groups);

#pragma unroll 1
    for (int v_base = 0; v_base < n4; v_base += 256) {
        const int v = v_base + tid;
        int q4_sum = 0;
        if (v < n4) {
            if (amax > 0.0f) {
                out_u32[v] = gr_asym_pack4_s8_from_f4(x4[v], qinv, q4_sum);
            } else {
                out_u32[v] = 0u;
            }
        }
        if constexpr (G == 64) {
            q4_sum += __shfl_xor_sync(0xffffffffu, q4_sum, 8);
            q4_sum += __shfl_xor_sync(0xffffffffu, q4_sum, 4);
            q4_sum += __shfl_xor_sync(0xffffffffu, q4_sum, 2);
            q4_sum += __shfl_xor_sync(0xffffffffu, q4_sum, 1);
            if ((tid & 15) == 0) {
                const int g = (v_base >> 4) + (tid >> 4);
                if (g < n_groups) out_gsum[g] = float(q4_sum) * 0.25f;
            }
        } else {
            q4_sum += __shfl_xor_sync(0xffffffffu, q4_sum, 16);
            q4_sum += __shfl_xor_sync(0xffffffffu, q4_sum, 8);
            q4_sum += __shfl_xor_sync(0xffffffffu, q4_sum, 4);
            q4_sum += __shfl_xor_sync(0xffffffffu, q4_sum, 2);
            q4_sum += __shfl_xor_sync(0xffffffffu, q4_sum, 1);
            if ((tid & 31) == 0) {
                const int g = (v_base >> 5) + (tid >> 5);
                if (g < n_groups) out_gsum[g] = float(q4_sum) * 0.25f;
            }
        }
    }
}

// ============================================================================
// Kernel 6: General Asymmetric Group-U4 + S8 Tail Dense Decode / Prefill GEMM
// Grid: ((n_out + 15) / 16, (rows + R - 1) / R, 1), Block: 256, __launch_bounds__(256, 4).
// Raw SMEM: sx[512] (2048 B) + s_gsum[2048/G] (128 B / 64 B) = 2176 B / 2112 B (<= 2500 B).
// Handles arbitrary rows >= 1, n_in % 128 == 0, both U4 rows and arbitrary S8 tail rows.
// ============================================================================
template <int G, int R, bool META_ROWMAJOR>
__global__ void __launch_bounds__(256, 4)
imma_u4_asym_dense_rN_prequant_kernel(const uint4* __restrict__ w_u4,
                                      const void* __restrict__ w_meta,
                                      const uint4* __restrict__ w_tail,
                                      const float* __restrict__ w_tail_scales,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_sc,
                                      const float* __restrict__ x_gsum,
                                      float* __restrict__ y,
                                      int n_in, int n_out, int u4_rows, int tail_rows,
                                      int rows, float out_scale) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4);

    constexpr int kChunkU32 = 512 / R;              // 512, 256, 128 uint32s per row per pass
    constexpr int kChunkElems = kChunkU32 * 4;      // 2048, 1024, 512 elems per row per pass
    constexpr int kChunkK128 = kChunkElems >> 7;    // 16, 8, 4
    constexpr int kChunkK64 = kChunkElems >> 6;     // 32, 16, 8
    constexpr int kChunkGroups = kChunkElems / G;   // 32/16/8 (G=64) or 16/8/4 (G=128)
    constexpr int kTotalGsum = R * kChunkGroups;    // 32 (G=64) or 16 (G=128)

    const int sub_g = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * R;
    const int tid = int(threadIdx.x);
    const int u4_sub_groups = u4_rows >> 4;
    const int n4 = n_in >> 2;
    const int n_groups = n_in / G;
    const int n_passes = (n_in + kChunkElems - 1) / kChunkElems;

    __shared__ union {
        uint32_t sx[512];
        float sr_f[R][64];
        int sr_tail[R][64];
    } sm;
    __shared__ float s_gsum[kTotalGsum];

    auto load_chunk = [&](int p, bool need_gsum) {
        const int u32_off = p * kChunkU32;
        if constexpr (R == 1) {
            const int i0 = u32_off + tid;
            const int i1 = u32_off + 256 + tid;
            sm.sx[tid]       = (row_base < rows && i0 < n4) ? x_u32[size_t(row_base) * size_t(n4) + size_t(i0)] : 0u;
            sm.sx[256 + tid] = (row_base < rows && i1 < n4) ? x_u32[size_t(row_base) * size_t(n4) + size_t(i1)] : 0u;
        } else if constexpr (R == 2) {
            const int i0 = u32_off + tid;
            const int r0 = row_base + 0;
            const int r1 = row_base + 1;
            sm.sx[tid]       = (r0 < rows && i0 < n4) ? x_u32[size_t(r0) * size_t(n4) + size_t(i0)] : 0u;
            sm.sx[256 + tid] = (r1 < rows && i0 < n4) ? x_u32[size_t(r1) * size_t(n4) + size_t(i0)] : 0u;
        } else {
            const int ri = tid >> 7;  // 0..1
            const int wi = tid & 127; // 0..127
            const int i0 = u32_off + wi;
            const int r0 = row_base + ri;
            const int r2 = row_base + ri + 2;
            sm.sx[ri * 128 + wi]       = (r0 < rows && i0 < n4) ? x_u32[size_t(r0) * size_t(n4) + size_t(i0)] : 0u;
            sm.sx[(ri + 2) * 128 + wi] = (r2 < rows && i0 < n4) ? x_u32[size_t(r2) * size_t(n4) + size_t(i0)] : 0u;
        }
        if (need_gsum && tid < kTotalGsum) {
            const int ri = tid / kChunkGroups;
            const int gi = tid & (kChunkGroups - 1);
            const int r_act = row_base + ri;
            const int g_act = p * kChunkGroups + gi;
            s_gsum[tid] = (r_act < rows && g_act < n_groups)
                              ? x_gsum[size_t(r_act) * size_t(n_groups) + size_t(g_act)]
                              : 0.0f;
        }
    };

    if (sub_g < u4_sub_groups) {
        const int b64 = sub_g >> 2;
        const int sub = sub_g & 3;
        const int lane64 = tid & 63;
        const int r16 = lane64 >> 2;
        const int k4 = lane64 & 3;
        const int k_sub = tid >> 6;
        const int k128 = n_in >> 7;
        const int mr = sub_g * 16 + r16;

        auto dp_u4_pair = [&](uint32_t w0, uint32_t w1, const uint32_t* xp) -> int {
            int d = gr_asym_dp4a_s8(w0 & 0x0F0F0F0Fu, xp[0], 0);
            d = gr_asym_dp4a_s8((w0 >> 4) & 0x0F0F0F0Fu, xp[4], d);
            d = gr_asym_dp4a_s8(w1 & 0x0F0F0F0Fu, xp[8], d);
            d = gr_asym_dp4a_s8((w1 >> 4) & 0x0F0F0F0Fu, xp[12], d);
            return d;
        };

        float facc0 = 0.0f, facc1 = 0.0f, facc2 = 0.0f, facc3 = 0.0f;

#pragma unroll 1
        for (int p = 0; p < n_passes; ++p) {
            if (p > 0) __syncthreads();
            load_chunk(p, true);
            __syncthreads();

            const int kt_base = p * kChunkK128;
            const int kt_rem = min(kChunkK128, k128 - kt_base);
#pragma unroll 1
            for (int kt = k_sub; kt < kt_rem; kt += 4) {
                const int kt_glob = kt_base + kt;
                const uint4 wv = w_u4[((size_t(b64) * size_t(k128) + size_t(kt_glob)) * 4u + size_t(sub)) * 64u +
                                      size_t(lane64)];
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                if constexpr (G == 64) {
                    uint2 m2;
                    if constexpr (META_ROWMAJOR) {
                        m2 = reinterpret_cast<const uint2*>(w_meta)[size_t(mr) * size_t(k128) + size_t(kt_glob)];
                    } else {
                        const size_t m_idx =
                            ((size_t(b64) * size_t(k128) + size_t(kt_glob)) * 4u + size_t(sub)) * 16u + size_t(r16);
                        m2 = reinterpret_cast<const uint2*>(w_meta)[m_idx];
                    }
                    float s0, z0, s1, z1;
                    gr_asym_unpack_h2(m2.x, s0, z0);
                    gr_asym_unpack_h2(m2.y, s1, z1);
                    const int g0 = kt * 2;
                    const int g1 = g0 + 1;
                    facc0 = fmaf(s0, float(dp_u4_pair(wv.x, wv.y, xp0 + 0 * kChunkU32)),
                                 fmaf(z0, s_gsum[0 * kChunkGroups + g0], facc0));
                    facc0 = fmaf(s1, float(dp_u4_pair(wv.z, wv.w, xp0 + 0 * kChunkU32 + 16)),
                                 fmaf(z1, s_gsum[0 * kChunkGroups + g1], facc0));
                    if constexpr (R >= 2) {
                        facc1 = fmaf(s0, float(dp_u4_pair(wv.x, wv.y, xp0 + 1 * kChunkU32)),
                                     fmaf(z0, s_gsum[1 * kChunkGroups + g0], facc1));
                        facc1 = fmaf(s1, float(dp_u4_pair(wv.z, wv.w, xp0 + 1 * kChunkU32 + 16)),
                                     fmaf(z1, s_gsum[1 * kChunkGroups + g1], facc1));
                    }
                    if constexpr (R >= 4) {
                        facc2 = fmaf(s0, float(dp_u4_pair(wv.x, wv.y, xp0 + 2 * kChunkU32)),
                                     fmaf(z0, s_gsum[2 * kChunkGroups + g0], facc2));
                        facc2 = fmaf(s1, float(dp_u4_pair(wv.z, wv.w, xp0 + 2 * kChunkU32 + 16)),
                                     fmaf(z1, s_gsum[2 * kChunkGroups + g1], facc2));
                        facc3 = fmaf(s0, float(dp_u4_pair(wv.x, wv.y, xp0 + 3 * kChunkU32)),
                                     fmaf(z0, s_gsum[3 * kChunkGroups + g0], facc3));
                        facc3 = fmaf(s1, float(dp_u4_pair(wv.z, wv.w, xp0 + 3 * kChunkU32 + 16)),
                                     fmaf(z1, s_gsum[3 * kChunkGroups + g1], facc3));
                    }
                } else {
                    uint32_t mb;
                    if constexpr (META_ROWMAJOR) {
                        mb = reinterpret_cast<const uint32_t*>(w_meta)[size_t(mr) * size_t(k128) + size_t(kt_glob)];
                    } else {
                        const size_t m_idx =
                            ((size_t(b64) * size_t(k128) + size_t(kt_glob)) * 4u + size_t(sub)) * 16u + size_t(r16);
                        mb = reinterpret_cast<const uint32_t*>(w_meta)[m_idx];
                    }
                    float s0, z0;
                    gr_asym_unpack_h2(mb, s0, z0);
                    const int g0 = kt;
                    int d0 = dp_u4_pair(wv.x, wv.y, xp0 + 0 * kChunkU32)
                           + dp_u4_pair(wv.z, wv.w, xp0 + 0 * kChunkU32 + 16);
                    facc0 = fmaf(s0, float(d0), fmaf(z0, s_gsum[0 * kChunkGroups + g0], facc0));
                    if constexpr (R >= 2) {
                        int d1 = dp_u4_pair(wv.x, wv.y, xp0 + 1 * kChunkU32)
                               + dp_u4_pair(wv.z, wv.w, xp0 + 1 * kChunkU32 + 16);
                        facc1 = fmaf(s0, float(d1), fmaf(z0, s_gsum[1 * kChunkGroups + g0], facc1));
                    }
                    if constexpr (R >= 4) {
                        int d2 = dp_u4_pair(wv.x, wv.y, xp0 + 2 * kChunkU32)
                               + dp_u4_pair(wv.z, wv.w, xp0 + 2 * kChunkU32 + 16);
                        facc2 = fmaf(s0, float(d2), fmaf(z0, s_gsum[2 * kChunkGroups + g0], facc2));
                        int d3 = dp_u4_pair(wv.x, wv.y, xp0 + 3 * kChunkU32)
                               + dp_u4_pair(wv.z, wv.w, xp0 + 3 * kChunkU32 + 16);
                        facc3 = fmaf(s0, float(d3), fmaf(z0, s_gsum[3 * kChunkGroups + g0], facc3));
                    }
                }
            }
        }

        gr_asym_shfl4_f(facc0);
        if constexpr (R >= 2) gr_asym_shfl4_f(facc1);
        if constexpr (R >= 4) { gr_asym_shfl4_f(facc2); gr_asym_shfl4_f(facc3); }
        __syncthreads();
        if (k4 == 0) {
            const int rslot = k_sub * 16 + r16;
            sm.sr_f[0][rslot] = facc0;
            if constexpr (R >= 2) sm.sr_f[1][rslot] = facc1;
            if constexpr (R >= 4) {
                sm.sr_f[2][rslot] = facc2;
                sm.sr_f[3][rslot] = facc3;
            }
        }
        __syncthreads();
        if (tid < 16) {
            const int out_col = sub_g * 16 + tid;
            if (out_col < n_out) {
#pragma unroll
                for (int ri = 0; ri < R; ++ri) {
                    const int r_act = row_base + ri;
                    if (r_act < rows) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid]
                                          + sm.sr_f[ri][32 + tid] + sm.sr_f[ri][48 + tid];
                        y[size_t(r_act) * size_t(n_out) + size_t(out_col)] =
                            dot_f * (x_sc[r_act] * out_scale);
                    }
                }
            }
        }
    } else {
        // CTA-uniform S8 tail branch (handles arbitrary tail_rows in 4-row sub-batches)
        const int tail_base = (sub_g - u4_sub_groups) * 16;
        const int tail_cnt = min(16, max(0, tail_rows - tail_base));
        const int k64 = n_in >> 6;
        const int k_sub16 = tid >> 4;  // 0..15
        const int tr4 = (tid >> 2) & 3;
        const int k4 = tid & 3;

        auto dp_s8_u4 = [&](uint4 wv, const uint32_t* xp, int& acc) {
            acc = gr_asym_dp4a_s8(wv.x, xp[0], acc);
            acc = gr_asym_dp4a_s8(wv.y, xp[4], acc);
            acc = gr_asym_dp4a_s8(wv.z, xp[8], acc);
            acc = gr_asym_dp4a_s8(wv.w, xp[12], acc);
        };

#pragma unroll 1
        for (int tb = 0; tb < tail_cnt; tb += 4) {
            const int tr_abs = tail_base + tb + tr4;
            const bool active = (tb + tr4 < tail_cnt);
            int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

#pragma unroll 1
            for (int p = 0; p < n_passes; ++p) {
                if (p > 0 || tb > 0) __syncthreads();
                load_chunk(p, false);
                __syncthreads();
                const int kt_base = p * kChunkK64;
                const int kt_rem = min(kChunkK64, k64 - kt_base);
                if (active) {
#pragma unroll 1
                    for (int kt = k_sub16; kt < kt_rem; kt += 16) {
                        const int kt_glob = kt_base + kt;
                        const uint4 wv =
                            w_tail[(size_t(kt_glob) * size_t(tail_rows) + size_t(tr_abs)) * 4u + size_t(k4)];
                        const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                        dp_s8_u4(wv, xp0 + 0 * kChunkU32, acc0);
                        if constexpr (R >= 2) dp_s8_u4(wv, xp0 + 1 * kChunkU32, acc1);
                        if constexpr (R >= 4) {
                            dp_s8_u4(wv, xp0 + 2 * kChunkU32, acc2);
                            dp_s8_u4(wv, xp0 + 3 * kChunkU32, acc3);
                        }
                    }
                }
            }
            gr_asym_shfl4_i(acc0);
            if constexpr (R >= 2) gr_asym_shfl4_i(acc1);
            if constexpr (R >= 4) { gr_asym_shfl4_i(acc2); gr_asym_shfl4_i(acc3); }
            __syncthreads();
            if (k4 == 0) {
                const int tslot = tr4 * 16 + k_sub16;
                sm.sr_tail[0][tslot] = acc0;
                if constexpr (R >= 2) sm.sr_tail[1][tslot] = acc1;
                if constexpr (R >= 4) {
                    sm.sr_tail[2][tslot] = acc2;
                    sm.sr_tail[3][tslot] = acc3;
                }
            }
            __syncthreads();
            const int rem4 = min(4, tail_cnt - tb);
            if (tid < rem4) {
                const int tr_out = tail_base + tb + tid;
                const int out_col = u4_rows + tr_out;
                const float tsc = w_tail_scales[tr_out] * out_scale;
#pragma unroll
                for (int ri = 0; ri < R; ++ri) {
                    const int r_act = row_base + ri;
                    if (r_act < rows) {
                        int sdot = 0;
#pragma unroll
                        for (int s = 0; s < 16; ++s) sdot += sm.sr_tail[ri][tid * 16 + s];
                        y[size_t(r_act) * size_t(n_out) + size_t(out_col)] = float(sdot) * (tsc * x_sc[r_act]);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Wave CDM-12B: 2-Launch Full Fusion for Asymmetric Group-U4 GR (rows in {1, 2})
//   - Launch 1: imma_gr_fused_norm_down_u4_asym_r{1,2}_kernel
//               Fuses [MoE combine / prev-inject] + RMSNorm + S8 grouped quant +
//               Contig64 U4 Down + S8 Inject Tail in 1 launch (0 seg_u32 DRAM round-trip).
//               Phase-2 pointers parked in __shared__ s_proj; Pass-1 gsum held in
//               registers g0_hi/g1_hi and swapped with q0_hi/q1_hi -> raw SMEM <= 2,320 B
//               (ELF <= 3,072 B 4-Cluster cliff, 0 atomics, 0 __shfl_down_sync, <= 64 VGPR).
//   - Launch 2: imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel (64 CTA)
//               Fuses 4-stream partial reduce + out_inj + SiLU + S8 lo-quant + lo_gsum +
//               2-stream shared-weight U4 Up + sigmoid + mean + deferred r_io update.
// ============================================================================

template <int G, class Scratch, class ProjDesc>
__device__ __forceinline__ void imma_gr_down_u4_asym_project_r2(const ProjDesc& s_proj,
                                                                Scratch& sm,
                                                                float* s_gsum,
                                                                const uint32_t* s_ep,
                                                                uint32_t q0_hi, uint32_t q1_hi,
                                                                float g0_hi, float g1_hi,
                                                                int tid) {
    static_assert(G == 64 || G == 128);
    constexpr int k128 = 64;          // 8192 / 128
    constexpr int k128_seg = 16;      // 2048 / 128
    constexpr int kHalf128 = 8;       // 1024 / 128
    constexpr int kHalfGroups = 1024 / G;    // 16 (G=64) or 8 (G=128)
    constexpr int kGroupThreads = G / 4;     // 16 (G=64) or 32 (G=128)
    constexpr int kGroupShift = (G == 64) ? 4 : 5;

    int ks = int(s_ep[2]);
    int sub_g = int(s_ep[3]);
    asm volatile("" : "+R"(ks), "+R"(sub_g) :: "memory");

    const int u4_rows = s_proj.u4_rows;
    const int u4_sub_groups = u4_rows >> 4;

    if (sub_g < u4_sub_groups) {
        const uint4* w_u4 = s_proj.w_u4;
        const void* w_meta = s_proj.w_meta;
        const int b64 = sub_g >> 2;
        const int sub = sub_g & 3;
        const int lane64 = tid & 63;
        const int r16 = lane64 >> 2;
        const int k4 = lane64 & 3;
        const int k_sub = tid >> 6;
        const int kt_beg = ks * k128_seg;

        const size_t w_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        const size_t m_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                            + size_t(kt_beg + k_sub) * 64u;
        const uint4* wp = w_u4 + w_base;
        size_t m_cur = m_base;

        float facc0 = 0.0f;
        float facc1 = 0.0f;

        auto accum_tile = [&](uint4 wv, int kt) {
            const uint32_t* xp0 = sm.sx + kt * 32 + k4;
            if constexpr (G == 64) {
                const uint2 m2 = reinterpret_cast<const uint2*>(w_meta)[m_cur];
                float s0, z0, s1, z1;
                gr_asym_unpack_h2(m2.x, s0, z0);
                gr_asym_unpack_h2(m2.y, s1, z1);
                const int g0 = kt * 2;
                const int g1 = g0 + 1;
                facc0 = fmaf(s0, float(gr_asym_dp_u4_pair(wv.x, wv.y, xp0)),
                             fmaf(z0, s_gsum[0 * kHalfGroups + g0], facc0));
                facc1 = fmaf(s0, float(gr_asym_dp_u4_pair(wv.x, wv.y, xp0 + 256)),
                             fmaf(z0, s_gsum[1 * kHalfGroups + g0], facc1));
                asm volatile("" ::: "memory");
                facc0 = fmaf(s1, float(gr_asym_dp_u4_pair(wv.z, wv.w, xp0 + 16)),
                             fmaf(z1, s_gsum[0 * kHalfGroups + g1], facc0));
                facc1 = fmaf(s1, float(gr_asym_dp_u4_pair(wv.z, wv.w, xp0 + 272)),
                             fmaf(z1, s_gsum[1 * kHalfGroups + g1], facc1));
            } else {
                const uint32_t mb = reinterpret_cast<const uint32_t*>(w_meta)[m_cur];
                float s0, z0;
                gr_asym_unpack_h2(mb, s0, z0);
                const int g0 = kt;
                const int d0 = gr_asym_dp_u4_pair(wv.x, wv.y, xp0)
                             + gr_asym_dp_u4_pair(wv.z, wv.w, xp0 + 16);
                const int d1 = gr_asym_dp_u4_pair(wv.x, wv.y, xp0 + 256)
                             + gr_asym_dp_u4_pair(wv.z, wv.w, xp0 + 272);
                facc0 = fmaf(s0, float(d0), fmaf(z0, s_gsum[0 * kHalfGroups + g0], facc0));
                facc1 = fmaf(s0, float(d1), fmaf(z0, s_gsum[1 * kHalfGroups + g0], facc1));
            }
        };

        // Pass 0 (K-half [0..1023], kt = 0..7); last step prefetches Pass 1 first tile!
        uint4 wv = wp[0];
#pragma unroll 1
        for (int kt = k_sub; kt < kHalf128; kt += 4) {
            wp += 1024u;
            const uint4 wv_nxt = wp[0];
            accum_tile(wv, kt);
            m_cur += 256u;
            wv = wv_nxt;
        }

        // Convergent swap: load Pass 1 sx and Pass 1 gsum from registers (0 DRAM round-trip).
        __syncthreads();
        sm.sx[tid] = q0_hi;
        sm.sx[256 + tid] = q1_hi;
        if ((tid & (kGroupThreads - 1)) == 0) {
            const int g_lo = tid >> kGroupShift;
            s_gsum[0 * kHalfGroups + g_lo] = g0_hi;
            s_gsum[1 * kHalfGroups + g_lo] = g1_hi;
        }
        __syncthreads();

        // Pass 1 (K-half [1024..2047], kt = 0..7 -> global kt_beg + 8 + kt)
#pragma unroll 1
        for (int kt = k_sub; kt < kHalf128; kt += 4) {
            uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 4 < kHalf128) {
                wp += 1024u;
                wv_nxt = wp[0];
            }
            accum_tile(wv, kt);
            m_cur += 256u;
            wv = wv_nxt;
        }

        gr_asym_shfl4_f(facc0);
        gr_asym_shfl4_f(facc1);
        __syncthreads();
        if (k4 == 0) {
            const int rslot = k_sub * 16 + r16;
            sm.red.sr_f[0][rslot] = facc0;
            sm.red.sr_f[1][rslot] = facc1;
        }
        __syncthreads();
        if (tid < 16) {
            float* const partials = s_proj.partials;
            const int part_stride = s_proj.part_stride;
            int ep_ks = int(s_ep[2]);
            int ep_sub_g = int(s_ep[3]);
            asm volatile("" : "+R"(ep_ks), "+R"(ep_sub_g) :: "memory");
            const float xsc0 = __uint_as_float(s_ep[0]);
            const float xsc1 = __uint_as_float(s_ep[1]);
            const float dot0 = sm.red.sr_f[0][tid] + sm.red.sr_f[0][16 + tid]
                             + sm.red.sr_f[0][32 + tid] + sm.red.sr_f[0][48 + tid];
            const float dot1 = sm.red.sr_f[1][tid] + sm.red.sr_f[1][16 + tid]
                             + sm.red.sr_f[1][32 + tid] + sm.red.sr_f[1][48 + tid];
            const size_t col = size_t(ep_sub_g * 16 + tid);
            partials[(0u * 4u + size_t(ep_ks)) * size_t(part_stride) + col] = dot0 * xsc0;
            partials[(1u * 4u + size_t(ep_ks)) * size_t(part_stride) + col] = dot1 * xsc1;
        }
    } else {
        // CTA-uniform Branch B: Symmetric Per-Row S8 Inject Tail (up to 4 rows)
        const uint4* w_tail = s_proj.w_tail;
        const float* w_tail_scales = s_proj.w_tail_scales;
        const int tail_rows = s_proj.tail_rows;
        const int kt64_beg = ks * 32;
        const int k_sub16 = tid >> 4;  // 0..15 (exact match for 16 tiles/pass!)
        const int tr = (tid >> 2) & 3; // 0..3
        const int k4 = tid & 3;

        int acc0 = 0;
        int acc1 = 0;
        if (tr < tail_rows) {
            const int kt_glob = kt64_beg + k_sub16;
            const uint4 wv = w_tail[(size_t(kt_glob) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
            const uint32_t* xp0 = sm.sx + k_sub16 * 16 + k4;
            gr_asym_dp_s8_u4(wv, xp0, acc0);
            gr_asym_dp_s8_u4(wv, xp0 + 256, acc1);
        }

        __syncthreads();
        sm.sx[tid] = q0_hi;
        sm.sx[256 + tid] = q1_hi;
        __syncthreads();

        if (tr < tail_rows) {
            const int kt_glob = kt64_beg + 16 + k_sub16;
            const uint4 wv = w_tail[(size_t(kt_glob) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
            const uint32_t* xp0 = sm.sx + k_sub16 * 16 + k4;
            gr_asym_dp_s8_u4(wv, xp0, acc0);
            gr_asym_dp_s8_u4(wv, xp0 + 256, acc1);
        }

        gr_asym_shfl4_i(acc0);
        gr_asym_shfl4_i(acc1);
        __syncthreads();
        if (k4 == 0) {
            const int tslot = tr * 16 + k_sub16;
            sm.red.sr_tail[0][tslot] = acc0;
            sm.red.sr_tail[1][tslot] = acc1;
        }
        __syncthreads();
        if (tid < tail_rows) {
            float* const partials = s_proj.partials;
            const int part_stride = s_proj.part_stride;
            const int ep_ks = int(s_ep[2]);
            const float tsc = w_tail_scales[tid];
            const float xsc0 = __uint_as_float(s_ep[0]);
            const float xsc1 = __uint_as_float(s_ep[1]);
            int sdot0 = 0;
            int sdot1 = 0;
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                sdot0 += sm.red.sr_tail[0][tid * 16 + s];
                sdot1 += sm.red.sr_tail[1][tid * 16 + s];
            }
            const size_t col = size_t(u4_rows + tid);
            partials[(0u * 4u + size_t(ep_ks)) * size_t(part_stride) + col] = float(sdot0) * (tsc * xsc0);
            partials[(1u * 4u + size_t(ep_ks)) * size_t(part_stride) + col] = float(sdot1) * (tsc * xsc1);
        }
    }
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r2_kernel(const uint4* __restrict__ w_u4,
                                          const void* __restrict__ w_meta,
                                          const uint4* __restrict__ w_tail,
                                          const float* __restrict__ w_tail_scales,
                                          const float* __restrict__ r_io,
                                          const float* __restrict__ block_out,
                                          const float* __restrict__ fo,
                                          const float* __restrict__ sg,
                                          const float* __restrict__ d_exp,
                                          const float* __restrict__ w_moe,
                                          const float* __restrict__ prev_inj,
                                          const float* __restrict__ w_norm,
                                          float* __restrict__ gr_xn,
                                          float* __restrict__ comb_out,
                                          float* __restrict__ partials,
                                          int n_used, int u4_rows, int tail_rows,
                                          int part_stride, float eps) {
    static_assert(G == 64 || G == 128);
    (void)block_out; (void)fo; (void)sg; (void)d_exp;
    (void)w_moe; (void)prev_inj; (void)comb_out; (void)n_used;

    constexpr int kHalfGroups = 1024 / G; // 16 (G=64) or 8 (G=128)
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512]; // Pass 0: [0..255]=r0_lo, [256..511]=r1_lo; Pass 1: r0_hi/r1_hi
        struct {
            float sr_f[2][64];
            int sr_tail[2][64];
        } red;
    } sm; // 2,048 B
    __shared__ float s_gsum[2 * kHalfGroups]; // 128 B (G=64) or 64 B (G=128)
    __shared__ union {
        float wm[16];
        float wrms[16];
        float wmax[8];
    } rbuf; // 64 B
    __shared__ uint32_t s_ep[4]; // [0..1]=xsc bits, [2]=ks, [3]=sub_g (16 B)
    __shared__ float s_gw[2];    // 8 B
    __shared__ struct {
        const uint4* w_u4;
        const void* w_meta;
        const uint4* w_tail;
        const float* w_tail_scales;
        float* partials;
        int u4_rows;
        int tail_rows;
        int part_stride;
    } s_proj; // 56 B -> Total raw SMEM = 2,320 B (<= 2,500 B budget, ELF <= 3,072 B)

    if (tid == 0) {
        s_proj.w_u4 = w_u4;
        s_proj.w_meta = w_meta;
        s_proj.w_tail = w_tail;
        s_proj.w_tail_scales = w_tail_scales;
        s_proj.partials = partials;
        s_proj.u4_rows = u4_rows;
        s_proj.tail_rows = tail_rows;
        s_proj.part_stride = part_stride;
        s_ep[2] = uint32_t(ks);
        s_ep[3] = uint32_t(sub_g);
    }
    if constexpr (DO_MOE || WRITE_PREV) {
        if (tid < 2) {
            s_gw[tid] = 2.0f * (1.0f / (1.0f + __expf(-prev_inj[size_t(tid) * 4u + size_t(ks)] * 0.25f)));
        }
        __syncthreads();
    }

    uint32_t q0_hi = 0u, q1_hi = 0u;
    float g0_hi = 0.0f, g1_hi = 0.0f;

#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        asm volatile("" : "+R"(ri) :: "memory");
        const size_t stream_off = (size_t(ri) * 4u + size_t(ks)) * 2048u;
        float4 f0, f1;
        if constexpr (DO_MOE) {
            const size_t first = size_t(ri) * size_t(n_used);
            if (tid < n_used) rbuf.wm[tid] = w_moe[first + size_t(tid)];
            __syncthreads();
            const uint32_t row_off = uint32_t(ri) * 2048u;
            const float sgv = 1.0f / (1.0f + __expf(-sg[ri]));
            f0 = reinterpret_cast<const float4*>(fo + row_off)[tid];
            f1 = reinterpret_cast<const float4*>(fo + row_off)[256 + tid];
            f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
            f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
            const uint32_t first_u = uint32_t(first);
#pragma unroll 1
            for (int e_i = 0; e_i < n_used; ++e_i) {
                const float wk = rbuf.wm[e_i];
                const float4* d4 = reinterpret_cast<const float4*>(d_exp + (first_u + uint32_t(e_i)) * 2048u);
                const float4 d0 = d4[tid];
                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
                const float4 d1 = d4[256 + tid];
                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
            }
            if (sub_g == 0 && ks == 0 && comb_out) {
                float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(ri) * 2048u);
                co4[tid] = f0;
                co4[256 + tid] = f1;
            }
            const float gw = s_gw[ri];
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            const float4 r0 = r4[tid];
            const float4 r1 = r4[256 + tid];
            f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
            f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
            __syncthreads(); // WAR barrier: retire rbuf.wm before rbuf.wrms
        } else if constexpr (WRITE_PREV) {
            const float gw = s_gw[ri];
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(ri) * 2048u);
            const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
            const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
            f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
            f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
        } else {
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            f0 = r4[tid];
            f1 = r4[256 + tid];
        }

        float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
        float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
        if ((tid & 31) == 0) {
            rbuf.wrms[tid >> 5] = ss0;
            rbuf.wrms[8 + (tid >> 5)] = ss1;
        }
        __syncthreads();
        float ss_tot = rbuf.wrms[0];
#pragma unroll 5
        for (int i = 1; i < 16; ++i) ss_tot += rbuf.wrms[i];
        __syncthreads(); // WAR barrier: retire rbuf.wrms before rbuf.wmax
        const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);

        const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
        {
            const float4 w0 = wn4[tid];
            f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
        }
        {
            const float4 w1 = wn4[256 + tid];
            f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
        }

        float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        const float amax = gr_asym_block_max_256(am, rbuf.wmax);
        const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        int s0 = 0;
        int s1 = 0;
        uint32_t v_lo = 0u;
        uint32_t v_hi = 0u;
        if (amax > 0.0f) {
            v_lo = gr_asym_pack4_s8_from_f4(f0, qinv, s0);
            v_hi = gr_asym_pack4_s8_from_f4(f1, qinv, s1);
        }
        sm.sx[ri * 256 + tid] = v_lo;
        if (ri == 0) q0_hi = v_hi;
        else         q1_hi = v_hi;

        if constexpr (G == 64) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, 8); s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 4); s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            if ((tid & 15) == 0) {
                s_gsum[ri * 16 + (tid >> 4)] = float(s0) * 0.25f;
                const float gh = float(s1) * 0.25f;
                if (ri == 0) g0_hi = gh;
                else         g1_hi = gh;
            }
        } else {
            s0 += __shfl_xor_sync(0xffffffffu, s0, 16); s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 8);  s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 4);  s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);  s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);  s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            if ((tid & 31) == 0) {
                s_gsum[ri * 8 + (tid >> 5)] = float(s0) * 0.25f;
                const float gh = float(s1) * 0.25f;
                if (ri == 0) g0_hi = gh;
                else         g1_hi = gh;
            }
        }
        if (tid == 0) s_ep[ri] = __float_as_uint(xsc);
        __syncthreads();
        asm volatile("" ::: "memory");
    }

    imma_gr_down_u4_asym_project_r2<G>(s_proj, sm, s_gsum, s_ep, q0_hi, q1_hi, g0_hi, g1_hi, tid);
}

template <int G, class Scratch, class ProjDesc>
__device__ __forceinline__ void imma_gr_down_u4_asym_project_r1(const ProjDesc& s_proj,
                                                                Scratch& sm,
                                                                const float* s_gsum,
                                                                const uint32_t* s_ep,
                                                                int tid) {
    static_assert(G == 64 || G == 128);
    constexpr int k128 = 64;
    constexpr int k128_seg = 16;

    int ks = int(s_ep[1]);
    int sub_g = int(s_ep[2]);
    asm volatile("" : "+R"(ks), "+R"(sub_g) :: "memory");

    const int u4_rows = s_proj.u4_rows;
    const int u4_sub_groups = u4_rows >> 4;

    if (sub_g < u4_sub_groups) {
        const uint4* w_u4 = s_proj.w_u4;
        const void* w_meta = s_proj.w_meta;
        const int b64 = sub_g >> 2;
        const int sub = sub_g & 3;
        const int lane64 = tid & 63;
        const int r16 = lane64 >> 2;
        const int k4 = lane64 & 3;
        const int k_sub = tid >> 6;
        const int kt_beg = ks * k128_seg;

        const size_t w_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        const size_t m_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                            + size_t(kt_beg + k_sub) * 64u;
        const uint4* wp = w_u4 + w_base;
        size_t m_cur = m_base;

        float facc0 = 0.0f;
        uint4 wv = wp[0];
#pragma unroll 1
        for (int kt = k_sub; kt < k128_seg; kt += 4) {
            uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 4 < k128_seg) {
                wp += 1024u;
                wv_nxt = wp[0];
            }
            const uint32_t* xp0 = sm.sx + kt * 32 + k4;
            if constexpr (G == 64) {
                const uint2 m2 = reinterpret_cast<const uint2*>(w_meta)[m_cur];
                float s0, z0, s1, z1;
                gr_asym_unpack_h2(m2.x, s0, z0);
                gr_asym_unpack_h2(m2.y, s1, z1);
                const int g0 = kt * 2;
                const int g1 = g0 + 1;
                facc0 = fmaf(s0, float(gr_asym_dp_u4_pair(wv.x, wv.y, xp0)),
                             fmaf(z0, s_gsum[g0], facc0));
                facc0 = fmaf(s1, float(gr_asym_dp_u4_pair(wv.z, wv.w, xp0 + 16)),
                             fmaf(z1, s_gsum[g1], facc0));
            } else {
                const uint32_t mb = reinterpret_cast<const uint32_t*>(w_meta)[m_cur];
                float s0, z0;
                gr_asym_unpack_h2(mb, s0, z0);
                const int d0 = gr_asym_dp_u4_pair(wv.x, wv.y, xp0)
                             + gr_asym_dp_u4_pair(wv.z, wv.w, xp0 + 16);
                facc0 = fmaf(s0, float(d0), fmaf(z0, s_gsum[kt], facc0));
            }
            m_cur += 256u;
            wv = wv_nxt;
        }

        gr_asym_shfl4_f(facc0);
        __syncthreads();
        if (k4 == 0) {
            sm.red.sr_f[k_sub * 16 + r16] = facc0;
        }
        __syncthreads();
        if (tid < 16) {
            float* const partials = s_proj.partials;
            const int part_stride = s_proj.part_stride;
            const int ep_ks = int(s_ep[1]);
            const int ep_sub_g = int(s_ep[2]);
            const float xsc0 = __uint_as_float(s_ep[0]);
            const float dot0 = sm.red.sr_f[tid] + sm.red.sr_f[16 + tid]
                             + sm.red.sr_f[32 + tid] + sm.red.sr_f[48 + tid];
            partials[size_t(ep_ks) * size_t(part_stride) + size_t(ep_sub_g * 16 + tid)] = dot0 * xsc0;
        }
    } else {
        const uint4* w_tail = s_proj.w_tail;
        const float* w_tail_scales = s_proj.w_tail_scales;
        const int tail_rows = s_proj.tail_rows;
        const int kt64_beg = ks * 32;
        const int k_sub16 = tid >> 4;
        const int tr = (tid >> 2) & 3;
        const int k4 = tid & 3;

        int acc0 = 0;
        if (tr < tail_rows) {
#pragma unroll 1
            for (int kt = k_sub16; kt < 32; kt += 16) {
                const int kt_glob = kt64_beg + kt;
                const uint4 wv = w_tail[(size_t(kt_glob) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                gr_asym_dp_s8_u4(wv, xp0, acc0);
            }
        }

        gr_asym_shfl4_i(acc0);
        __syncthreads();
        if (k4 == 0) {
            sm.red.sr_tail[tr * 16 + k_sub16] = acc0;
        }
        __syncthreads();
        if (tid < tail_rows) {
            float* const partials = s_proj.partials;
            const int part_stride = s_proj.part_stride;
            const int ep_ks = int(s_ep[1]);
            const float tsc = w_tail_scales[tid];
            const float xsc0 = __uint_as_float(s_ep[0]);
            int sdot0 = 0;
#pragma unroll
            for (int s = 0; s < 16; ++s) sdot0 += sm.red.sr_tail[tid * 16 + s];
            partials[size_t(ep_ks) * size_t(part_stride) + size_t(u4_rows + tid)] = float(sdot0) * (tsc * xsc0);
        }
    }
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r1_kernel(const uint4* __restrict__ w_u4,
                                          const void* __restrict__ w_meta,
                                          const uint4* __restrict__ w_tail,
                                          const float* __restrict__ w_tail_scales,
                                          const float* __restrict__ r_io,
                                          const float* __restrict__ block_out,
                                          const float* __restrict__ fo,
                                          const float* __restrict__ sg,
                                          const float* __restrict__ d_exp,
                                          const float* __restrict__ w_moe,
                                          const float* __restrict__ prev_inj,
                                          const float* __restrict__ w_norm,
                                          float* __restrict__ gr_xn,
                                          float* __restrict__ comb_out,
                                          float* __restrict__ partials,
                                          int n_used, int u4_rows, int tail_rows,
                                          int part_stride, float eps) {
    static_assert(G == 64 || G == 128);
    (void)block_out; (void)fo; (void)sg; (void)d_exp;
    (void)w_moe; (void)prev_inj; (void)comb_out; (void)n_used;

    constexpr int kSegGroups = 2048 / G; // 32 (G=64) or 16 (G=128)
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512];
        struct {
            float sr_f[64];
            int sr_tail[64];
        } red;
    } sm; // 2,048 B
    __shared__ float s_gsum[kSegGroups]; // 128 B (G=64) or 64 B (G=128)
    __shared__ union {
        float wm[16];
        float wrms[16];
        float wmax[8];
    } rbuf; // 64 B
    __shared__ uint32_t s_ep[3]; // [0]=xsc bits, [1]=ks, [2]=sub_g (12 B)
    __shared__ float s_gw;       // 4 B
    __shared__ struct {
        const uint4* w_u4;
        const void* w_meta;
        const uint4* w_tail;
        const float* w_tail_scales;
        float* partials;
        int u4_rows;
        int tail_rows;
        int part_stride;
    } s_proj; // 56 B -> Total raw SMEM = 2,312 B (<= 2,500 B)

    if (tid == 0) {
        s_proj.w_u4 = w_u4;
        s_proj.w_meta = w_meta;
        s_proj.w_tail = w_tail;
        s_proj.w_tail_scales = w_tail_scales;
        s_proj.partials = partials;
        s_proj.u4_rows = u4_rows;
        s_proj.tail_rows = tail_rows;
        s_proj.part_stride = part_stride;
        s_ep[1] = uint32_t(ks);
        s_ep[2] = uint32_t(sub_g);
        if constexpr (DO_MOE || WRITE_PREV) {
            s_gw = 2.0f * (1.0f / (1.0f + __expf(-prev_inj[size_t(ks)] * 0.25f)));
        }
    }
    if constexpr (DO_MOE || WRITE_PREV) {
        __syncthreads();
    }

    const size_t stream_off = size_t(ks) * 2048u;
    float4 f0, f1;
    if constexpr (DO_MOE) {
        if (tid < n_used) rbuf.wm[tid] = w_moe[tid];
        __syncthreads();
        const float sgv = 1.0f / (1.0f + __expf(-sg[0]));
        f0 = reinterpret_cast<const float4*>(fo)[tid];
        f1 = reinterpret_cast<const float4*>(fo)[256 + tid];
        f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
        f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
#pragma unroll 1
        for (int e_i = 0; e_i < n_used; ++e_i) {
            const float wk = rbuf.wm[e_i];
            const float4* d4 = reinterpret_cast<const float4*>(d_exp + uint32_t(e_i) * 2048u);
            const float4 d0 = d4[tid];
            f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
            f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
            const float4 d1 = d4[256 + tid];
            f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
            f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
        }
        if (sub_g == 0 && ks == 0 && comb_out) {
            float4* co4 = reinterpret_cast<float4*>(comb_out);
            co4[tid] = f0;
            co4[256 + tid] = f1;
        }
        const float gw = s_gw;
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        const float4 r1 = r4[256 + tid];
        f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
        f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
        __syncthreads();
    } else if constexpr (WRITE_PREV) {
        const float gw = s_gw;
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out);
        const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
        const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
        f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f0 = r4[tid];
        f1 = r4[256 + tid];
    }

    float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
    if ((tid & 31) == 0) {
        rbuf.wrms[tid >> 5] = ss0;
        rbuf.wrms[8 + (tid >> 5)] = ss1;
    }
    __syncthreads();
    float ss_tot = rbuf.wrms[0];
#pragma unroll 5
    for (int i = 1; i < 16; ++i) ss_tot += rbuf.wrms[i];
    __syncthreads();
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);

    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + stream_off);
    {
        const float4 w0 = wn4[tid];
        f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
        if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
    }
    {
        const float4 w1 = wn4[256 + tid];
        f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
        if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
    }

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    const float amax = gr_asym_block_max_256(am, rbuf.wmax);
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int s0 = 0;
    int s1 = 0;
    uint32_t v_lo = 0u;
    uint32_t v_hi = 0u;
    if (amax > 0.0f) {
        v_lo = gr_asym_pack4_s8_from_f4(f0, qinv, s0);
        v_hi = gr_asym_pack4_s8_from_f4(f1, qinv, s1);
    }
    sm.sx[tid] = v_lo;
    sm.sx[256 + tid] = v_hi;

    if constexpr (G == 64) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, 8); s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 4); s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        if ((tid & 15) == 0) {
            const int g_lo = tid >> 4;
            s_gsum[g_lo] = float(s0) * 0.25f;
            s_gsum[16 + g_lo] = float(s1) * 0.25f;
        }
    } else {
        s0 += __shfl_xor_sync(0xffffffffu, s0, 16); s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 8);  s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 4);  s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2);  s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);  s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        if ((tid & 31) == 0) {
            const int g_lo = tid >> 5;
            s_gsum[g_lo] = float(s0) * 0.25f;
            s_gsum[8 + g_lo] = float(s1) * 0.25f;
        }
    }
    if (tid == 0) s_ep[0] = __float_as_uint(xsc);
    __syncthreads();
    asm volatile("" ::: "memory");

    imma_gr_down_u4_asym_project_r1<G>(s_proj, sm, s_gsum, s_ep, tid);
}

// ============================================================================
// Fused Launch 2: 64-CTA Finish 4-Stream Partial Reduce + Inject Out + SiLU +
//                 S8 Lo-Quant + Asymmetric Group-U4 Up + Gate + Mean + Deferred r_io Update
// Grid: (64, (rows + R - 1) / R), Block: 256, __launch_bounds__(256, 4).
// Raw SMEM (G=64): R=1 -> 452 B, R=2 -> 728 B, R=4 -> 1,280 B (conservative R=8 -> 2,384 B <= 2,500 B).
// All __syncthreads() are strictly convergent outside `if (r < m_rows)` (deadlock-free for odd rows).
// ============================================================================
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel(const float* __restrict__ partials,
                                                     float down_out_scale, int part_stride,
                                                     float* __restrict__ gr_lo,
                                                     float* __restrict__ out_inj,
                                                     bool fused_inj,
                                                     const uint4* __restrict__ w_up,
                                                     const void* __restrict__ w_up_meta,
                                                     const float* __restrict__ gr_xn,
                                                     float* __restrict__ out_mixed,
                                                     float* __restrict__ r_io,
                                                     const float* __restrict__ prev_ao,
                                                     const float* __restrict__ prev_inj,
                                                     float up_out_scale, int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4);
    (void)r_io; (void)prev_ao; (void)prev_inj;

    constexpr int kUpGroups = 256 / G; // 4 (G=64) or 2 (G=128)
    const int b32 = int(blockIdx.x);   // 0..63
    const int b64 = b32 >> 1;          // 0..31
    const int sub32 = b32 & 1;         // 0..1
    const int row_base = int(blockIdx.y) * R;
    const int m_rows = min(R, rows - row_base);
    const int tid = int(threadIdx.x);

    __shared__ union {
        float s_wmax[8];
        int s_wsum[8];
    } rw; // 32 B
    __shared__ float s_gw[4];  // 16 B
    __shared__ float s_ao[32]; // 128 B
    __shared__ union {
        uint32_t s_lo[R * 64]; // R=1: 256 B, R=2: 512 B, R=4: 1,024 B
        float s_mix[R * 32];   // R=1: 128 B, R=2: 256 B, R=4: 512 B
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];

    // Phase 1: Per-row 4-stream partial reduce + out_inj + SiLU + r_io update + S8 lo-quant + lo_gsum.
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float y = 0.0f;
        if (r < m_rows) {
            const int row = row_base + r;
            if constexpr (UPDATE_R) {
                if (tid < 4) {
                    s_gw[tid] = 2.0f * (1.0f / (1.0f + __expf(-prev_inj[size_t(row) * 4u + size_t(tid)] * 0.25f)));
                }
                if (tid < 32) {
                    s_ao[tid] = prev_ao[size_t(row) * 2048u + size_t(b32 * 32 + tid)];
                }
            }
            const float* pbase = partials + size_t(row) * 4u * size_t(part_stride);
            auto finish_dot = [&](int mr) -> float {
                const float sum4 = pbase[0u * size_t(part_stride) + size_t(mr)]
                                 + pbase[1u * size_t(part_stride) + size_t(mr)]
                                 + pbase[2u * size_t(part_stride) + size_t(mr)]
                                 + pbase[3u * size_t(part_stride) + size_t(mr)];
                return sum4 * down_out_scale;
            };
            if (b32 == 0 && fused_inj && out_inj && tid < 4) {
                out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
            }
            if (tid < hc_lr) {
                const float v = finish_dot(tid) * 0.25f;
                y = v / (1.0f + __expf(-v));
                if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
            }
        }
        // Strictly convergent block max outside `if (r < m_rows)` (also orders s_gw/s_ao writes).
        const float row_amax = gr_asym_block_max_256(fabsf(y), rw.s_wmax);
        __syncthreads(); // Convergent WAR barrier: retire rw.s_wmax before rw.s_wsum

        float lo_sc = 0.0f;
        if (r < m_rows) {
            const int row = row_base + r;
            if constexpr (UPDATE_R) {
                if (tid < 128) {
                    const int c = tid >> 5;
                    const int col = tid & 31;
                    const size_t r_off = (size_t(row) * 4u + size_t(c)) * 2048u + size_t(b32 * 32 + col);
                    r_io[r_off] = fmaf(s_ao[col], s_gw[c], r_io[r_off]);
                }
            }
            lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            int q = 0;
            if (tid < hc_lr && row_amax > 0.0f) {
                q = max(-127, min(127, __float2int_rn(y * lo_inv)));
            }
            const uint32_t b0 = uint32_t(uint8_t(int8_t(q)));
            const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
            if ((tid & 3) == 0) {
                buf.s_lo[r * 64 + (tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            int wq = q;
            wq += __shfl_xor_sync(0xffffffffu, wq, 16);
            wq += __shfl_xor_sync(0xffffffffu, wq, 8);
            wq += __shfl_xor_sync(0xffffffffu, wq, 4);
            wq += __shfl_xor_sync(0xffffffffu, wq, 2);
            wq += __shfl_xor_sync(0xffffffffu, wq, 1);
            if ((tid & 31) == 0) rw.s_wsum[tid >> 5] = wq;
        } else {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0u;
            if (tid < 8) rw.s_wsum[tid] = 0;
        }
        __syncthreads();

        if (r < m_rows) {
            if constexpr (G == 64) {
                if (tid < 4) {
                    s_lo_gsum[r * 4 + tid] = float(rw.s_wsum[tid * 2] + rw.s_wsum[tid * 2 + 1]) * 0.25f;
                }
            } else {
                if (tid < 2) {
                    s_lo_gsum[r * 2 + tid] = float(rw.s_wsum[tid * 4 + 0] + rw.s_wsum[tid * 4 + 1] +
                                                   rw.s_wsum[tid * 4 + 2] + rw.s_wsum[tid * 4 + 3]) * 0.25f;
                }
            }
            if (tid == 0) s_lo_sc[r] = lo_sc;
        } else {
            if (tid < kUpGroups) s_lo_gsum[r * kUpGroups + tid] = 0.0f;
            if (tid == 0) s_lo_sc[r] = 0.0f;
        }
        __syncthreads();
    }

    // Phase 2: 1-Pass 2-stream shared-weight asymmetric U4 GEMV (stream A then stream B -> minimal VGPR!).
    const int half = tid >> 7;      // 0 -> streams 0,1; 1 -> streams 2,3
    const int l128 = tid & 127;     // 0..127
    const int row32 = l128 >> 2;    // 0..31
    const int k4 = l128 & 3;        // 0..3
    const int loff = sub32 * 128 + l128;
    const int d = b32 * 32 + row32; // 0..2047
    const int cA = half * 2;
    const int cB = cA + 1;
    const int k128 = hc_lr >> 7;    // 2 (standard hc_lr=256) or 1 (hc_lr=128)

    float aA0 = 0.0f, aA1 = 0.0f, aA2 = 0.0f, aA3 = 0.0f;
    float aB0 = 0.0f, aB1 = 0.0f, aB2 = 0.0f, aB3 = 0.0f;

    auto accum_stream = [&](int c, float& acc0, float& acc1, float& acc2, float& acc3) {
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
        auto run_g64 = [&](uint32_t w0, uint32_t w1, uint32_t h2_bits, int off, int g) {
            float sg, mg;
            gr_asym_unpack_h2(h2_bits, sg, mg);
            acc0 = fmaf(sg, float(gr_asym_dp_u4_pair(w0, w1, buf.s_lo + 0 * 64 + off)),
                        fmaf(mg, s_lo_gsum[0 * kUpGroups + g], acc0));
            if constexpr (R >= 2) {
                acc1 = fmaf(sg, float(gr_asym_dp_u4_pair(w0, w1, buf.s_lo + 1 * 64 + off)),
                            fmaf(mg, s_lo_gsum[1 * kUpGroups + g], acc1));
            }
            if constexpr (R >= 4) {
                acc2 = fmaf(sg, float(gr_asym_dp_u4_pair(w0, w1, buf.s_lo + 2 * 64 + off)),
                            fmaf(mg, s_lo_gsum[2 * kUpGroups + g], acc2));
                acc3 = fmaf(sg, float(gr_asym_dp_u4_pair(w0, w1, buf.s_lo + 3 * 64 + off)),
                            fmaf(mg, s_lo_gsum[3 * kUpGroups + g], acc3));
            }
        };
        auto run_g128 = [&](uint4 wv, uint32_t h2_bits, int off, int g) {
            float sg, mg;
            gr_asym_unpack_h2(h2_bits, sg, mg);
            auto dp128 = [&](const uint32_t* xp) -> int {
                return gr_asym_dp_u4_pair(wv.x, wv.y, xp) + gr_asym_dp_u4_pair(wv.z, wv.w, xp + 16);
            };
            acc0 = fmaf(sg, float(dp128(buf.s_lo + 0 * 64 + off)), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], acc0));
            if constexpr (R >= 2) {
                acc1 = fmaf(sg, float(dp128(buf.s_lo + 1 * 64 + off)), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], acc1));
            }
            if constexpr (R >= 4) {
                acc2 = fmaf(sg, float(dp128(buf.s_lo + 2 * 64 + off)), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], acc2));
                acc3 = fmaf(sg, float(dp128(buf.s_lo + 3 * 64 + off)), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], acc3));
            }
        };

        if (k128 == 2) {
            const uint4 w0 = wp[0];
            const uint4 w1 = wp[256];
            const int mr = c * 2048 + d;
            if constexpr (G == 64) {
                const uint4 m4 = reinterpret_cast<const uint4*>(w_up_meta)[mr];
                run_g64(w0.x, w0.y, m4.x, 0 + k4, 0);
                run_g64(w0.z, w0.w, m4.y, 16 + k4, 1);
                run_g64(w1.x, w1.y, m4.z, 32 + k4, 2);
                run_g64(w1.z, w1.w, m4.w, 48 + k4, 3);
            } else {
                const uint2 m2 = reinterpret_cast<const uint2*>(w_up_meta)[mr];
                run_g128(w0, m2.x, 0 + k4, 0);
                run_g128(w1, m2.y, 32 + k4, 1);
            }
        } else if (k128 == 1) {
            const uint4 w0 = wp[0];
            const int sub16 = sub32 * 2 + (row32 >> 4);
            const int r16 = row32 & 15;
            const size_t m_idx = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(r16);
            if constexpr (G == 64) {
                const uint2 m2 = reinterpret_cast<const uint2*>(w_up_meta)[m_idx];
                run_g64(w0.x, w0.y, m2.x, 0 + k4, 0);
                run_g64(w0.z, w0.w, m2.y, 16 + k4, 1);
            } else {
                const uint32_t mb = reinterpret_cast<const uint32_t*>(w_up_meta)[m_idx];
                run_g128(w0, mb, 0 + k4, 0);
            }
        }
    };

    accum_stream(cA, aA0, aA1, aA2, aA3);
    asm volatile("" ::: "memory");
    accum_stream(cB, aB0, aB1, aB2, aB3);

    gr_asym_shfl4_f(aA0); gr_asym_shfl4_f(aB0);
    if constexpr (R >= 2) { gr_asym_shfl4_f(aA1); gr_asym_shfl4_f(aB1); }
    if constexpr (R >= 4) {
        gr_asym_shfl4_f(aA2); gr_asym_shfl4_f(aB2);
        gr_asym_shfl4_f(aA3); gr_asym_shfl4_f(aB3);
    }

    __syncthreads(); // WAR barrier: retire buf.s_lo before writing buf.s_mix

    float mh0_0 = 0.0f, mh0_1 = 0.0f, mh0_2 = 0.0f, mh0_3 = 0.0f;
    if (k4 == 0) {
        auto eval_half = [&](int r, float accA, float accB, float& mh0_slot) {
            if (r >= m_rows) return;
            const int row = row_base + r;
            const float sc = s_lo_sc[r];
            const float sigA = 1.0f / (1.0f + __expf(-(accA * sc)));
            const float sigB = 1.0f / (1.0f + __expf(-(accB * sc)));
            const float xvA = gr_xn[(size_t(row) * 4u + size_t(cA)) * 2048u + size_t(d)];
            const float xvB = gr_xn[(size_t(row) * 4u + size_t(cB)) * 2048u + size_t(d)];
            const float mix_h = fmaf(xvB, sigB, fmaf(xvA, sigA, 0.0f));
            if (half == 1) {
                buf.s_mix[r * 32 + row32] = mix_h;
            } else {
                mh0_slot = mix_h;
            }
        };
        eval_half(0, aA0, aB0, mh0_0);
        if constexpr (R >= 2) eval_half(1, aA1, aB1, mh0_1);
        if constexpr (R >= 4) {
            eval_half(2, aA2, aB2, mh0_2);
            eval_half(3, aA3, aB3, mh0_3);
        }
    }
    __syncthreads();

    if (half == 0 && k4 == 0) {
        if (0 < m_rows) out_mixed[size_t(row_base + 0) * 2048u + size_t(d)] = (mh0_0 + buf.s_mix[0 * 32 + row32]) * 0.25f;
        if constexpr (R >= 2) {
            if (1 < m_rows) out_mixed[size_t(row_base + 1) * 2048u + size_t(d)] = (mh0_1 + buf.s_mix[1 * 32 + row32]) * 0.25f;
        }
        if constexpr (R >= 4) {
            if (2 < m_rows) out_mixed[size_t(row_base + 2) * 2048u + size_t(d)] = (mh0_2 + buf.s_mix[2 * 32 + row32]) * 0.25f;
            if (3 < m_rows) out_mixed[size_t(row_base + 3) * 2048u + size_t(d)] = (mh0_3 + buf.s_mix[3 * 32 + row32]) * 0.25f;
        }
    }
}

template <int G, int R>
void launch_gr_finish_up_32x256_kernel(const float* partials, float down_out_scale, int part_stride,
                                       float* gr_lo, float* out_inj, bool fused_inj,
                                       const uint4* wu_u4, const void* wu_meta, const float* gr_xn,
                                       float* out_mixed, float* r_io, const float* upd_ao,
                                       const float* upd_inj, float up_out_scale, int hc_lr, int rows,
                                       bool update_r, cudaStream_t s) noexcept {
    const dim3 ugrid(64u, unsigned((rows + R - 1) / R), 1u);
    if (update_r) {
        imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel<G, R, true><<<ugrid, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, gr_xn, out_mixed, r_io, upd_ao, upd_inj, up_out_scale, hc_lr, rows);
    } else {
        imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel<G, R, false><<<ugrid, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, gr_xn, out_mixed, nullptr, nullptr, nullptr, up_out_scale, hc_lr, rows);
    }
}

template <int G, int R>
void launch_gr_up_kernel(const uint32_t* lo_u32, const float* lo_sc, const float* lo_gsum,
                         const uint4* wu_u4, const void* wu_meta, const float* gr_xn,
                         float* out_mixed, float* r_io, const float* upd_ao,
                         const float* upd_inj, int hc_lr, int rows, bool update_r,
                         cudaStream_t s) noexcept {
    if (update_r) {
        imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, true><<<128u, 256, 0, s>>>(
            lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, gr_xn, out_mixed,
            r_io, upd_ao, upd_inj, hc_lr, rows);
    } else {
        imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, false><<<128u, 256, 0, s>>>(
            lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, gr_xn, out_mixed,
            r_io, nullptr, nullptr, hc_lr, rows);
    }
}

template <int G, int R, bool RM>
void launch_dense_gemm_kernel(const uint4* w_u4, const void* w_meta,
                              const uint4* w_tail, const float* w_tail_sc,
                              const uint32_t* x_u32, const float* x_sc, const float* x_gsum,
                              float* y_chunk, int n_in, int n_out, int u4_rows, int tail_rows,
                              int cr, float eff_scale, unsigned grid_x, cudaStream_t s) noexcept {
    const dim3 grid(grid_x, unsigned((cr + R - 1) / R), 1u);
    imma_u4_asym_dense_rN_prequant_kernel<G, R, RM><<<grid, 256, 0, s>>>(
        w_u4, w_meta, w_tail, w_tail_sc, x_u32, x_sc, x_gsum, y_chunk,
        n_in, n_out, u4_rows, tail_rows, cr, eff_scale);
}

template <int G>
bool dispatch_gr_fused_g(const ImmaGrAsymDesc& w_down, const ImmaGrAsymDesc& w_up,
                         float* r_io, const float* block_out, const float* prev_inj,
                         const float* w_norm, float* gr_xn, float* gr_lo,
                         float* out_inj, float* out_mixed,
                         int hc_lr, int rows, float eps,
                         bool write_prev, bool fused_inj,
                         const ImmaGrFusedMoeCombine* moe_combine,
                         void* work_scratch, size_t work_bytes, cudaStream_t s) noexcept {
    constexpr int kSegGroups = 2048 / G;
    constexpr int kUpGroups = 256 / G;

    const bool do_moe = (moe_combine != nullptr);
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const int part_stride = (n_act + 15) & ~15;

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(part_stride) * sizeof(float));
    const size_t comb_b = do_moe ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const void* wd_meta = wdb + w_down.meta_off;
    const auto* wd_tail = (w_down.tail_rows > 0) ? reinterpret_cast<const uint4*>(wdb + w_down.tail_off) : nullptr;
    const auto* wd_tail_sc =
        (w_down.tail_rows > 0) ? reinterpret_cast<const float*>(wdb + w_down.tail_scales_off) : nullptr;

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const void* wu_meta = wub + w_up.meta_off;

    const bool fused2_on = imma_gr_u4_asym_fused2_enabled();
    const dim3 down_grid(unsigned((n_act + 15) / 16), 4u, 1u);

    // Wave CDM-12B Fast Path: strictly 2 launches for rows in {1, 2} (zero seg_u32/lo_u32 DRAM round-trips!)
    if (fused2_on && (rows == 1 || rows == 2) && w_down.n_in == 8192) {
        const size_t need_b = part_b + comb_b;
        if (need_b > work_bytes) return false;
        auto* sb = static_cast<uint8_t*>(work_scratch);
        auto* partials = reinterpret_cast<float*>(sb);
        auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;

        const float* upd_ao = nullptr;
        const float* upd_inj = nullptr;
        bool update_r = false;

        // Fused Launch 1: [MoE combine / prev-inject] + RMSNorm + S8 grouped quant + U4 Down + S8 Tail
        if (rows == 2) {
            if (do_moe) {
                imma_gr_fused_norm_down_u4_asym_r2_kernel<G, true, false><<<down_grid, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, r_io, nullptr,
                    moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, moe_combine->inject,
                    w_norm, gr_xn, comb_buf, partials, moe_combine->n_used,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
                upd_ao = comb_buf;
                upd_inj = moe_combine->inject;
                update_r = true;
            } else if (write_prev) {
                imma_gr_fused_norm_down_u4_asym_r2_kernel<G, false, true><<<down_grid, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, r_io, block_out,
                    nullptr, nullptr, nullptr, nullptr, prev_inj,
                    w_norm, gr_xn, nullptr, partials, 0,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
                upd_ao = block_out;
                upd_inj = prev_inj;
                update_r = true;
            } else {
                imma_gr_fused_norm_down_u4_asym_r2_kernel<G, false, false><<<down_grid, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, r_io, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    w_norm, gr_xn, nullptr, partials, 0,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
            }
            // Fused Launch 2: 64-CTA Finish + out_inj + SiLU + S8 lo-quant + U4 Up + Gate + Mean + r_io update
            launch_gr_finish_up_32x256_kernel<G, 2>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        } else {
            if (do_moe) {
                imma_gr_fused_norm_down_u4_asym_r1_kernel<G, true, false><<<down_grid, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, r_io, nullptr,
                    moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, moe_combine->inject,
                    w_norm, gr_xn, comb_buf, partials, moe_combine->n_used,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
                upd_ao = comb_buf;
                upd_inj = moe_combine->inject;
                update_r = true;
            } else if (write_prev) {
                imma_gr_fused_norm_down_u4_asym_r1_kernel<G, false, true><<<down_grid, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, r_io, block_out,
                    nullptr, nullptr, nullptr, nullptr, prev_inj,
                    w_norm, gr_xn, nullptr, partials, 0,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
                upd_ao = block_out;
                upd_inj = prev_inj;
                update_r = true;
            } else {
                imma_gr_fused_norm_down_u4_asym_r1_kernel<G, false, false><<<down_grid, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, r_io, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    w_norm, gr_xn, nullptr, partials, 0,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
            }
            launch_gr_finish_up_32x256_kernel<G, 1>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        }
        return true;
    }

    // Stage 1 scratch (seg_u32 + seg_sc + seg_gsum), reused by Stage 2 (lo_u32 + lo_sc + lo_gsum)
    const size_t seg_u32_b = imma_align16(4u * size_t(rows) * 512u * sizeof(uint32_t));
    const size_t seg_sc_b = imma_align16(4u * size_t(rows) * sizeof(float));
    const size_t seg_gsum_b = imma_align16(4u * size_t(rows) * size_t(kSegGroups) * sizeof(float));
    const size_t stage1_b = seg_u32_b + seg_sc_b + seg_gsum_b;

    const size_t lo_u32_b = imma_align16(size_t(rows) * 64u * sizeof(uint32_t));
    const size_t lo_sc_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t lo_gsum_b = imma_align16(size_t(rows) * size_t(kUpGroups) * sizeof(float));
    const size_t stage2_b = lo_u32_b + lo_sc_b + lo_gsum_b;

    const bool use_fused_up_r4 = fused2_on && (rows == 3 || rows == 4);
    const size_t need_b = part_b + comb_b + (use_fused_up_r4 ? stage1_b : std::max(stage1_b, stage2_b));
    if (need_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;
    uint8_t* stage_ptr = sb + part_b + comb_b;

    auto* seg_u32 = reinterpret_cast<uint32_t*>(stage_ptr);
    auto* seg_sc = reinterpret_cast<float*>(stage_ptr + seg_u32_b);
    auto* seg_gsum = reinterpret_cast<float*>(stage_ptr + seg_u32_b + seg_sc_b);

    // Launch 1: Prep (MoE combine / prev-inject + RMSNorm + S8 grouped quant)
    const dim3 prep_grid(4u, unsigned(rows));
    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;
    if (do_moe) {
        imma_gr_prep_norm_quant_s8_kernel<G, true, false><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
            moe_combine->inject, w_norm, gr_xn, comb_buf,
            seg_u32, seg_sc, seg_gsum, moe_combine->n_used, rows, eps);
        upd_ao = comb_buf;
        upd_inj = moe_combine->inject;
        update_r = true;
    } else if (write_prev) {
        imma_gr_prep_norm_quant_s8_kernel<G, false, true><<<prep_grid, 256, 0, s>>>(
            r_io, block_out, nullptr, nullptr, nullptr, nullptr,
            prev_inj, w_norm, gr_xn, nullptr,
            seg_u32, seg_sc, seg_gsum, 0, rows, eps);
        upd_ao = block_out;
        upd_inj = prev_inj;
        update_r = true;
    } else {
        imma_gr_prep_norm_quant_s8_kernel<G, false, false><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, w_norm, gr_xn, nullptr,
            seg_u32, seg_sc, seg_gsum, 0, rows, eps);
    }

    // Launch 2: Asymmetric Group-U4 Down + S8 Inject Tail
    if (rows >= 5) {
        imma_gr_down_u4_asym_rN_kernel<G, 8><<<down_grid, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, seg_u32, seg_sc, seg_gsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else if (rows >= 3) {
        imma_gr_down_u4_asym_rN_kernel<G, 4><<<down_grid, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, seg_u32, seg_sc, seg_gsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else if (rows == 2) {
        imma_gr_down_u4_asym_rN_kernel<G, 2><<<down_grid, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, seg_u32, seg_sc, seg_gsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else {
        imma_gr_down_u4_asym_rN_kernel<G, 1><<<down_grid, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, seg_u32, seg_sc, seg_gsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    }

    // 3-launch fused finish+up for rows in {3, 4} when fused2_on (eliminates 1-CTA finish_lo + lo_u32 DRAM)
    if (use_fused_up_r4) {
        launch_gr_finish_up_32x256_kernel<G, 4>(
            partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
            w_up.out_scale, hc_lr, rows, update_r, s);
        return true;
    }

    // Launch 3: Finish 4-stream reduction + SiLU + S8 Lo-Quant (reuses stage_ptr safely)
    auto* lo_u32 = reinterpret_cast<uint32_t*>(stage_ptr);
    auto* lo_sc = reinterpret_cast<float*>(stage_ptr + lo_u32_b);
    auto* lo_gsum = reinterpret_cast<float*>(stage_ptr + lo_u32_b + lo_sc_b);
    imma_gr_finish_lo_quant_s8_kernel<G><<<unsigned(rows), 256, 0, s>>>(
        partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
        lo_u32, lo_sc, lo_gsum, w_up.out_scale, hc_lr);

    // Launch 4: 128-CTA Asymmetric Group-U4 Up + Gate + Mean + optional deferred r_io update
    if (rows >= 5) {
        launch_gr_up_kernel<G, 8>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, gr_xn, out_mixed,
                                  r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    } else if (rows >= 3) {
        launch_gr_up_kernel<G, 4>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, gr_xn, out_mixed,
                                  r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    } else if (rows == 2) {
        launch_gr_up_kernel<G, 2>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, gr_xn, out_mixed,
                                  r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    } else {
        launch_gr_up_kernel<G, 1>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, gr_xn, out_mixed,
                                  r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    }

    return true;
}

template <int G>
bool dispatch_dense_g(const ImmaGrAsymDesc& w, const float* x, float* y, int rows,
                      void* work_scratch, size_t work_bytes, cudaStream_t s,
                      float out_scale) noexcept {
    const int n_in = w.n_in;
    const int n_out = w.n_out;
    const int n_groups = n_in / G;
    const size_t per_row_est = size_t(n_in) + sizeof(float) + size_t(n_groups) * sizeof(float) + 48u;
    if (work_bytes < per_row_est) return false;

    // Determine largest chunk of rows fitting inside work_bytes (with exact 16 B alignment).
    int max_chunk = int(std::min<size_t>(size_t(rows), work_bytes / per_row_est));
    if (max_chunk < 1) max_chunk = 1;
    if (max_chunk > 4) max_chunk &= ~3;

    auto chunk_bytes = [&](int cr) -> size_t {
        const size_t u32_b = imma_align16(size_t(cr) * size_t(n_in));
        const size_t sc_b = imma_align16(size_t(cr) * sizeof(float));
        const size_t gsum_b = imma_align16(size_t(cr) * size_t(n_groups) * sizeof(float));
        return u32_b + sc_b + gsum_b;
    };
    while (max_chunk > 1 && chunk_bytes(max_chunk) > work_bytes) {
        max_chunk = (max_chunk > 4) ? (max_chunk - 4) : (max_chunk - 1);
    }
    if (chunk_bytes(max_chunk) > work_bytes) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const void* w_meta = wb + w.meta_off;
    const auto* w_tail = (w.tail_rows > 0) ? reinterpret_cast<const uint4*>(wb + w.tail_off) : nullptr;
    const auto* w_tail_sc =
        (w.tail_rows > 0) ? reinterpret_cast<const float*>(wb + w.tail_scales_off) : nullptr;
    const float eff_scale = w.out_scale * out_scale;
    const bool meta_rowmajor = (n_in == 256);
    const unsigned grid_x = unsigned((n_out + 15) / 16);

    auto* sb = static_cast<uint8_t*>(work_scratch);
    for (int row_off = 0; row_off < rows; row_off += max_chunk) {
        const int cr = std::min(max_chunk, rows - row_off);
        const size_t u32_b = imma_align16(size_t(cr) * size_t(n_in));
        const size_t sc_b = imma_align16(size_t(cr) * sizeof(float));
        auto* x_u32 = reinterpret_cast<uint32_t*>(sb);
        auto* x_sc = reinterpret_cast<float*>(sb + u32_b);
        auto* x_gsum = reinterpret_cast<float*>(sb + u32_b + sc_b);

        const float* x_chunk = x + size_t(row_off) * size_t(n_in);
        float* y_chunk = y + size_t(row_off) * size_t(n_out);

        imma_quant_compact_s8_grouped_kernel<G><<<unsigned(cr), 256, 0, s>>>(
            x_chunk, x_u32, x_sc, x_gsum, n_in);

        if (cr >= 3) {
            if (meta_rowmajor) {
                if constexpr (G == 128) {
                    // Keeps mp_21 private_memory_size == 0 (R=4 spills 8 B on G=128 row-major).
                    launch_dense_gemm_kernel<128, 2, true>(
                        w_u4, w_meta, w_tail, w_tail_sc, x_u32, x_sc, x_gsum, y_chunk,
                        n_in, n_out, w.u4_rows, w.tail_rows, cr, eff_scale, grid_x, s);
                } else {
                    launch_dense_gemm_kernel<G, 4, true>(
                        w_u4, w_meta, w_tail, w_tail_sc, x_u32, x_sc, x_gsum, y_chunk,
                        n_in, n_out, w.u4_rows, w.tail_rows, cr, eff_scale, grid_x, s);
                }
            } else {
                launch_dense_gemm_kernel<G, 4, false>(
                    w_u4, w_meta, w_tail, w_tail_sc, x_u32, x_sc, x_gsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, cr, eff_scale, grid_x, s);
            }
        } else if (cr == 2) {
            if (meta_rowmajor) {
                launch_dense_gemm_kernel<G, 2, true>(
                    w_u4, w_meta, w_tail, w_tail_sc, x_u32, x_sc, x_gsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, cr, eff_scale, grid_x, s);
            } else {
                launch_dense_gemm_kernel<G, 2, false>(
                    w_u4, w_meta, w_tail, w_tail_sc, x_u32, x_sc, x_gsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, cr, eff_scale, grid_x, s);
            }
        } else {
            if (meta_rowmajor) {
                launch_dense_gemm_kernel<G, 1, true>(
                    w_u4, w_meta, w_tail, w_tail_sc, x_u32, x_sc, x_gsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, cr, eff_scale, grid_x, s);
            } else {
                launch_dense_gemm_kernel<G, 1, false>(
                    w_u4, w_meta, w_tail, w_tail_sc, x_u32, x_sc, x_gsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, cr, eff_scale, grid_x, s);
            }
        }
    }
    return true;
}

} // namespace

bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
    const ImmaGrAsymDesc& w_down, const ImmaGrAsymDesc& w_up,
    float* r_io, const float* block_out, const float* prev_inj,
    const float* w_norm, float* gr_xn, float* gr_lo,
    float* out_inj, float* out_mixed,
    int hc_lr, int n_embd, int hc, int rows, float eps,
    bool write_prev, bool fused_inj,
    const ImmaGrFusedMoeCombine* moe_combine,
    void* work_scratch, size_t work_bytes, void* stream) noexcept {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 1 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192 || w_up.u4_rows != 8192 || w_up.tail_rows != 0)
        return false;
    if (w_down.group_size != w_up.group_size) return false;
    if (w_down.group_size != 64 && w_down.group_size != 128) return false;
    if (w_down.u4_rows != hc_lr) return false;
    if (fused_inj) {
        if (w_down.tail_rows != 4 || w_down.n_out < hc_lr + 4) return false;
    } else {
        if (w_down.n_out < hc_lr || w_down.tail_rows > 4) return false;
    }
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u)
        return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        // Poka-yoke: prev_inj (gr_inj_ffn_) must never alias out_inj (gr_inj_attn_).
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    auto s = static_cast<cudaStream_t>(stream);
    if (w_down.group_size == 64) {
        return dispatch_gr_fused_g<64>(w_down, w_up, r_io, block_out, prev_inj, w_norm, gr_xn, gr_lo,
                                       out_inj, out_mixed, hc_lr, rows, eps, write_prev, fused_inj,
                                       moe_combine, work_scratch, work_bytes, s);
    }
    return dispatch_gr_fused_g<128>(w_down, w_up, r_io, block_out, prev_inj, w_norm, gr_xn, gr_lo,
                                    out_inj, out_mixed, hc_lr, rows, eps, write_prev, fused_inj,
                                    moe_combine, work_scratch, work_bytes, s);
}

bool imma_u4_asym_dense_decode(const ImmaGrAsymDesc& w, const float* x, float* y, int rows,
                               void* work_scratch, size_t work_bytes, void* stream,
                               float out_scale) noexcept {
    if (!w.base || !x || !y || !work_scratch || !stream || rows < 1) return false;
    if (w.n_in <= 0 || (w.n_in & 127) != 0 || w.n_out <= 0) return false;
    if (w.u4_rows < 0 || (w.u4_rows & 63) != 0 || w.tail_rows < 0 || w.u4_rows + w.tail_rows != w.n_out)
        return false;
    if (w.group_size != 64 && w.group_size != 128) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) return false;

    auto s = static_cast<cudaStream_t>(stream);
    if (w.group_size == 64) {
        return dispatch_dense_g<64>(w, x, y, rows, work_scratch, work_bytes, s, out_scale);
    }
    return dispatch_dense_g<128>(w, x, y, rows, work_scratch, work_bytes, s, out_scale);
}

bool imma_u4_asym_dense_prefill(const ImmaGrAsymDesc& w, const float* x, float* y, int rows,
                                void* work_scratch, size_t work_bytes, void* stream,
                                float out_scale) noexcept {
    return imma_u4_asym_dense_decode(w, x, y, rows, work_scratch, work_bytes, stream, out_scale);
}

} // namespace herd::grouped_moe

#endif // defined(__MUSA_BUILD__)
