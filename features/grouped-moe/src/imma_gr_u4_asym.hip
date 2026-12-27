#include "imma_gr_u4_asym.hpp"

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "herd_rocm_compat.cuh"
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#include "herd_musa_no_shfl.cuh"
#else
#include "../../musa-compat/include/herd_musa_fast_math.cuh"
#include "../../musa-compat/include/herd_musa_no_shfl.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace herd::grouped_moe {
namespace {

// Wave R9-B / R10-B (AMDGCN-only): Accumulator scheduling pins prevent LLVM from hoisting
// simultaneous ds_read_b32 operands across row-pairs/quads (keeps VGPR <= 64, 0 spill on gfx1030).
__device__ __forceinline__ void gr_asym_pin_f2(float& a, float& b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(a), "+v"(b) :: "memory");
#else
    (void)a; (void)b;
#endif
}

__device__ __forceinline__ void gr_asym_pin_u4(uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3) :: "memory");
#else
    (void)x0; (void)x1; (void)x2; (void)x3;
#endif
}

__device__ __forceinline__ void gr_asym_pin_f4(float& x0, float& x1, float& x2, float& x3) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3) :: "memory");
#else
    (void)x0; (void)x1; (void)x2; (void)x3;
#endif
}

// Wave CDM-12C: Strictly 1-cycle unsigned __dp4a -> __musa_dot8_u32 on mp_21.
// NEVER call signed __dp4a(int, int, int) on mp_21 (SDK expands it to 8 shifts + 2x int4 + dot8_s32).
__device__ __forceinline__ uint32_t gr_asym_dp4a_u8(uint32_t a, uint32_t b, uint32_t acc) {
    return __dp4a(a, b, acc);
}

__device__ __forceinline__ uint32_t gr_asym_dp_u4_pair_u8(uint32_t w0, uint32_t w1, const uint32_t* xp) {
    uint32_t d = gr_asym_dp4a_u8(w0 & 0x0F0F0F0Fu, xp[0], 0u);
    d = gr_asym_dp4a_u8((w0 >> 4) & 0x0F0F0F0Fu, xp[4], d);
    d = gr_asym_dp4a_u8(w1 & 0x0F0F0F0Fu, xp[8], d);
    d = gr_asym_dp4a_u8((w1 >> 4) & 0x0F0F0F0Fu, xp[12], d);
    return d;
}

__device__ __forceinline__ void gr_asym_dp_u8_u4(uint4 wv, const uint32_t* xp, uint32_t& acc) {
    acc = gr_asym_dp4a_u8(wv.x, xp[0], acc);
    acc = gr_asym_dp4a_u8(wv.y, xp[4], acc);
    acc = gr_asym_dp4a_u8(wv.z, xp[8], acc);
    acc = gr_asym_dp4a_u8(wv.w, xp[12], acc);
}

// Wave X16-C: Exact branchless IEEE-754 half -> float.
// On MUSA device (__MUSA_ARCH__), use native _Float16 hardware fpext (single instruction,
// eliminating the legacy software do-while normalization loop).
// On host/CPU view (#else), provide branchless bit decoding matching IEEE-754 0-ULP for all
// 65,536 half bit patterns (normals, subnormals, +/-0, +/-Inf, NaN).
__device__ __forceinline__ float gr_asym_fp16_to_f32(uint16_t h) {
#if defined(__MUSA_ARCH__)
    union {
        uint16_t u;
        _Float16 f16;
    } x;
    x.u = h;
    return static_cast<float>(x.f16);
#else
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = uint32_t((h >> 10) & 0x1Fu);
    const uint32_t mant = uint32_t(h & 0x03FFu);
    uint32_t out_bits;
    if (exp == 0) {
        if (mant == 0) {
            out_bits = sign;
        } else {
            const int shift = __builtin_clz(mant) - 21;
            const uint32_t norm_mant = (mant << shift) & 0x03FFu;
            out_bits = sign | ((uint32_t(113 - shift)) << 23) | (norm_mant << 13);
        }
    } else if (exp == 31) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    union {
        uint32_t u;
        float f;
    } y;
    y.u = out_bits;
    return y.f;
#endif
}

__device__ __forceinline__ void gr_asym_unpack_h2(uint32_t h2_bits, float& s_out, float& m_out) {
    s_out = gr_asym_fp16_to_f32(uint16_t(h2_bits & 0xFFFFu));
    m_out = gr_asym_fp16_to_f32(uint16_t(h2_bits >> 16));
}

// Quantize float4 -> signed q in [-127, +127], pack as unsigned offset (q + 128) in [1, 255],
// and accumulate exact signed sum into sum_out.
__device__ __forceinline__ uint32_t gr_asym_pack4_u8_from_f4(float4 f, float qinv, int& sum_out) {
    const int q0 = max(-127, min(127, __float2int_rn(f.x * qinv)));
    const int q1 = max(-127, min(127, __float2int_rn(f.y * qinv)));
    const int q2 = max(-127, min(127, __float2int_rn(f.z * qinv)));
    const int q3 = max(-127, min(127, __float2int_rn(f.w * qinv)));
    sum_out += q0 + q1 + q2 + q3;
    return uint32_t(q0 + 128)
        | (uint32_t(q1 + 128) << 8)
        | (uint32_t(q2 + 128) << 16)
        | (uint32_t(q3 + 128) << 24);
}

// Wave X2 (CF-08): Native mp_21 SFU fast-math helpers guarded strictly by __MUSA_ARCH__
// so host pass never sees device-only builtins.
__device__ __forceinline__ float gr_asym_sigmoidf(float x) {
#if defined(__MUSA_ARCH__)
    return herd::musa_math::sigmoidf_fast(x);
#else
    return 1.0f / (1.0f + __expf(-x));
#endif
}

__device__ __forceinline__ float gr_asym_siluf(float v) {
    return v * gr_asym_sigmoidf(v);
}

__device__ __forceinline__ float gr_asym_rsqrtf(float x) {
#if defined(__MUSA_ARCH__)
    return herd::musa_math::rsqrtf_fast(x);
#else
    return rsqrtf(x);
#endif
}

// Wave X2 (CF-06): 0-shfl, 0-ULP SMEM tree reducers (never __restrict__ on union-aliased scratch!).
__device__ __forceinline__ float gr_asym_tree32_max_f(const float* p) {
    const float u0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8],  p[24]));
    const float u1 = fmaxf(fmaxf(p[1], p[17]), fmaxf(p[9],  p[25]));
    const float u2 = fmaxf(fmaxf(p[2], p[18]), fmaxf(p[10], p[26]));
    const float u3 = fmaxf(fmaxf(p[3], p[19]), fmaxf(p[11], p[27]));
    const float u4 = fmaxf(fmaxf(p[4], p[20]), fmaxf(p[12], p[28]));
    const float u5 = fmaxf(fmaxf(p[5], p[21]), fmaxf(p[13], p[29]));
    const float u6 = fmaxf(fmaxf(p[6], p[22]), fmaxf(p[14], p[30]));
    const float u7 = fmaxf(fmaxf(p[7], p[23]), fmaxf(p[15], p[31]));
    return fmaxf(fmaxf(fmaxf(u0, u4), fmaxf(u2, u6)),
                 fmaxf(fmaxf(u1, u5), fmaxf(u3, u7)));
}

__device__ __forceinline__ float gr_asym_tree32_sum_f(const float* p) {
    const float u0 = (p[0] + p[16]) + (p[8]  + p[24]);
    const float u1 = (p[1] + p[17]) + (p[9]  + p[25]);
    const float u2 = (p[2] + p[18]) + (p[10] + p[26]);
    const float u3 = (p[3] + p[19]) + (p[11] + p[27]);
    const float u4 = (p[4] + p[20]) + (p[12] + p[28]);
    const float u5 = (p[5] + p[21]) + (p[13] + p[29]);
    const float u6 = (p[6] + p[22]) + (p[14] + p[30]);
    const float u7 = (p[7] + p[23]) + (p[15] + p[31]);
    return ((u0 + u4) + (u2 + u6)) + ((u1 + u5) + (u3 + u7));
}

__device__ __forceinline__ int gr_asym_tree16_sum_i(const int* p) {
    const int s0 = (p[0] + p[8])  + (p[4] + p[12]);
    const int s1 = (p[1] + p[9])  + (p[5] + p[13]);
    const int s2 = (p[2] + p[10]) + (p[6] + p[14]);
    const int s3 = (p[3] + p[11]) + (p[7] + p[15]);
    return (s0 + s2) + (s1 + s3);
}

__device__ __forceinline__ int gr_asym_tree32_sum_i(const int* p) {
    return gr_asym_tree16_sum_i(p) + gr_asym_tree16_sum_i(p + 16);
}

__device__ __forceinline__ float gr_asym_block_max_256_smem(float v, float* s256, float* s_wmax) {
    const int tid = int(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s256;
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
#else
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) s_wmax[tid] = gr_asym_tree32_max_f(s256 + tid * 32);
    __syncthreads();
    float m = s_wmax[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, s_wmax[i]);
    return m;
#endif
}

__device__ __forceinline__ void gr_asym_reduce4_f_smem(float& v, float* s256) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s256;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
#else
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if ((tid & 3) == 0) {
        v = (s256[tid] + s256[tid + 1]) + (s256[tid + 2] + s256[tid + 3]);
    }
    __syncthreads();
#endif
}

__device__ __forceinline__ void gr_asym_reduce4_f_pair_smem(float& a, float& b, float* s512) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s512;
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
#else
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
        b = (s512[256 + tid] + s512[256 + tid + 1]) + (s512[256 + tid + 2] + s512[256 + tid + 3]);
    }
    __syncthreads();
#endif
}

__device__ __forceinline__ void gr_asym_reduce4_u_smem(uint32_t& v, uint32_t* s256) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s256;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
#else
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if ((tid & 3) == 0) {
        v = (s256[tid] + s256[tid + 1]) + (s256[tid + 2] + s256[tid + 3]);
    }
    __syncthreads();
#endif
}

__device__ __forceinline__ void gr_asym_reduce4_u_pair_smem(uint32_t& a, uint32_t& b, uint32_t* s512) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s512;
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
#else
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
        b = (s512[256 + tid] + s512[256 + tid + 1]) + (s512[256 + tid + 2] + s512[256 + tid + 3]);
    }
    __syncthreads();
#endif
}

// ============================================================================
// Kernel 1: Fused [MoE Combine / Prev-Inject] + RMSNorm + Unsigned-Offset Grouped Quant
// Grid: (4 streams, rows), Block: 256, raw SMEM = 192 B (<= 2500 B), 0 atomics, 0 __shfl_down_sync.
// Outputs seg_u32 (unsigned offset q+128 in [1, 255], zero=0x80808080u), seg_sc,
// 0.25f pre-scaled seg_gsum[4*rows*(2048/G)], and exact seg_xsum[4*rows] = sum(q_x).
// When INPLACE_R is true, writes the updated residual to r_io before RMSNorm overwrites f0/f1
// (so the downstream up kernel runs UPDATE_R=false); otherwise r_io stays read-only here.
// ============================================================================
template <int G, bool DO_MOE, bool WRITE_PREV, bool INPLACE_R = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_s8_kernel(float* __restrict__ r_io,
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
                                  int32_t* __restrict__ seg_xsum,
                                  int n_used, int rows, float eps) {
    static_assert(G == 64 || G == 128);
    constexpr int kSegGroups = 2048 / G;
    const int ks = int(blockIdx.x);    // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..255

    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ float s_wm[16];
    __shared__ int s_wsum[8];
    __shared__ union {
        float f[512];
        int i[512];
    } s_red; // 2,048 B (total 2,240 B <= 2,500 B; reclaims 512 B implicit shfl SMEM)

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f0, f1;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
        __syncthreads();
        const uint32_t row_off = uint32_t(r_idx) * 2048u;
        const float sgv = gr_asym_sigmoidf(sg[r_idx]);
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
        if constexpr (!INPLACE_R) {
            if (ks == 0 && comb_out) {
                float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u);
                co4[tid] = f0;
                co4[256 + tid] = f1;
            }
        }
        const float gw = 2.0f * gr_asym_sigmoidf(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        const float4 r1 = r4[256 + tid];
        f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
        f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
        if constexpr (INPLACE_R) {
            float4* r4_w = reinterpret_cast<float4*>(r_io + stream_off);
            r4_w[tid] = f0;
            r4_w[256 + tid] = f1;
        }
    } else if constexpr (WRITE_PREV) {
        const float gw = 2.0f * gr_asym_sigmoidf(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
        const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
        f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
        if constexpr (INPLACE_R) {
            float4* r4_w = reinterpret_cast<float4*>(r_io + stream_off);
            r4_w[tid] = f0;
            r4_w[256 + tid] = f1;
        }
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f0 = r4[tid];
        f1 = r4[256 + tid];
    }

    // RMSNorm across 2048 elements of stream ks (0-shfl, 0-ULP)
    const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    const float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    s_red.f[tid] = ss0;
    s_red.f[256 + tid] = ss1;
    __syncthreads();
    if (tid < 8) {
        s_wrms[tid] = gr_asym_tree32_sum_f(s_red.f + tid * 32);
        s_wrms[8 + tid] = gr_asym_tree32_sum_f(s_red.f + 256 + tid * 32);
    }
    __syncthreads();
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
    const float inv = gr_asym_rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);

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
    const float amax = gr_asym_block_max_256_smem(am, s_red.f, s_wmax);
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int s0 = 0;
    int s1 = 0;
    uint32_t v_lo = 0x80808080u;
    uint32_t v_hi = 0x80808080u;
    if (amax > 0.0f) {
        v_lo = gr_asym_pack4_u8_from_f4(f0, qinv, s0);
        v_hi = gr_asym_pack4_u8_from_f4(f1, qinv, s1);
    }

    const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(r_idx);
    uint32_t* dst = seg_u32 + seg_idx * 512u;
    dst[tid] = v_lo;
    dst[256 + tid] = v_hi;

    // 0-shfl SMEM per-group activation sum (pre-scaled by 0.25f) and total segment sum.
    float* gsum_dst = seg_gsum + seg_idx * size_t(kSegGroups);
    s_red.i[tid] = s0;
    s_red.i[256 + tid] = s1;
    __syncthreads();
    if constexpr (G == 64) {
        if (tid < 16) {
            gsum_dst[tid] = float(gr_asym_tree16_sum_i(s_red.i + tid * 16)) * 0.25f;
            gsum_dst[16 + tid] = float(gr_asym_tree16_sum_i(s_red.i + 256 + tid * 16)) * 0.25f;
        }
    } else {
        if (tid < 8) {
            gsum_dst[tid] = float(gr_asym_tree32_sum_i(s_red.i + tid * 32)) * 0.25f;
            gsum_dst[8 + tid] = float(gr_asym_tree32_sum_i(s_red.i + 256 + tid * 32)) * 0.25f;
        }
    }
    if (tid < 8) {
        s_wsum[tid] = gr_asym_tree32_sum_i(s_red.i + tid * 32)
                    + gr_asym_tree32_sum_i(s_red.i + 256 + tid * 32);
    }
    __syncthreads();
    if (tid == 0) {
        int seg_tot = s_wsum[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) seg_tot += s_wsum[i];
        seg_xsum[seg_idx] = seg_tot;
        seg_sc[seg_idx] = xsc;
    }
}

// ============================================================================
// Kernel 2: Asymmetric Group-U4 GR Down + U8 Inject Tail (CTA-uniform sub_g split)
// 100% 1-cycle unsigned __dp4a + centered constant (-16384 / -32768) + offline u4_bias / tail_bias.
// Shared per-word nibble unpack + sequential G=64 metadata reuse -> <= 48 VGPR (4-Cluster)!
// Grid: ((n_act + 15) / 16, 4 streams, 1), Block: 256, __launch_bounds__(256, 4).
// R==2 host grid is capped at (hc_lr/16, 4, 1) = 64 CTAs (single wave at the
// <=48 VGPR / 4-Cluster budget) and CTAs sub_g 0..3 piggyback the U8 inject
// tail in Branch A below, so no 68-CTA second wave is launched.
// Raw SMEM: sx[512] (2048 B) + s_gsum[2048/G] (128 B for G=64, 64 B for G=128) = 2176 B / 2112 B.
// ============================================================================
template <int G, int R>
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN__)
__global__ void __launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(64)))
#else
__global__ void __launch_bounds__(256, 4)
#endif
imma_gr_down_u4_asym_rN_kernel(const uint4* __restrict__ w_u4,
                               const void* __restrict__ w_meta,
                               const uint4* __restrict__ w_tail,
                               const float* __restrict__ w_tail_scales,
                               const float* __restrict__ w_u4_bias,
                               const uint32_t* __restrict__ w_tail_bias,
                               const uint32_t* __restrict__ seg_u32,
                               const float* __restrict__ seg_sc,
                               const float* __restrict__ seg_gsum,
                               const int32_t* __restrict__ seg_xsum,
                               float* __restrict__ partials,
                               int n_in, int u4_rows, int tail_rows,
                               int part_stride, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4 || R == 8 || R == 16);

    constexpr int kSegGroups = 2048 / G;                  // 32 (G=64) or 16 (G=128)
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R9-B + R14-C + R19-B2a1 (HIP-only): 1-pass LDS for R<=4 (2/4/8 KiB -> 0 pass barriers)
    // and 2-pass LDS for R==8 (8 KiB, 4+ CTA/CU) and R==16 (16 KiB, 3 CTA/CU).
    constexpr int kPasses = (R == 16) ? 2 : ((R == 8) ? 2 : 1);            // 1, 1, 1, 2, 2
    constexpr int kStride = (R == 16) ? 256 : ((R == 8) ? 256 : 512);      // 512, 512, 512, 256, 256 uint32s/row/pass
    constexpr int kSxElems = (R == 16) ? 4096 : ((R == 8) ? 2048 : (R * 512)); // 2/4/8/8/16 KiB
#else
    constexpr int kPasses = (R == 16) ? 8 : R;            // 1, 2, 4, 8, 8
    constexpr int kStride = (R == 16) ? 64 : (512 / R);   // 512, 256, 128, 64, 64 uint32s/row/pass
    constexpr int kSxElems = (R == 16) ? 1024 : 512;
#endif
    constexpr int kPassGroups = kSegGroups / kPasses;     // HIP R<=4: 32/16; R>=8: 16/8
    constexpr int kRedSlots = (R >= 8) ? 32 : 64;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kGsumElems = R * kPassGroups;
#else
    constexpr int kGsumElems = (R == 16) ? (16 * kPassGroups) : kSegGroups;
#endif
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int u4_sub_groups = u4_rows >> 4;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R10-B2 (HIP-only): Optional grid.z row-group tiling for R == 8 (blockIdx.z == 0 -> row_base == 0).
    const int row_base = (R == 8) ? (int(blockIdx.z) * 8) : 0;
#else
    const int row_base = 0;
#endif

    // Wave X16-C: 64 B scalar/pointer parking (blocks LLVM LICM from keeping derived pointers
    // and epilogue-only bases live in VGPRs across the K-loop).
    // MUSA minimal raw SMEM = 2048 + 128 + 64 = 2240 B (G=64) / 2176 B (G=128) <= 2500 B budget.
    // HIP-only Wave R19-B2a1 1-pass uses 4352/4224 B (R==2) and 8704/8448 B (R==4) (0 pass barriers, 4+ CTAs/CU);
    // HIP-only R==8 (Wave R14-C 2-pass) uses 8192 + 512 = 8704 B (G=64) / 8192 + 256 = 8448 B (G=128) (4+ CTAs/CU);
    // HIP-only R==16 (Wave R9-B 2-pass) uses 16384 + 1024 = 17408 B (G=64) / 16384 + 512 = 16896 B (G=128)
    // (RDNA2 64 KiB LDS/CU -> 3 CTAs/CU, 24 waves32/CU).
    __shared__ union {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        uint32_t sx[kSxElems];
#else
        uint32_t sx[512];
#endif
        float sf[512];
        uint32_t su[512];
        float sr_f[R][kRedSlots];
        uint32_t sr_tail[64];
    } sm;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ float s_gsum[kGsumElems]; // R * kPassGroups == kGsumElems always!
#else
    __shared__ float s_gsum[kSegGroups]; // R * kPassGroups == kSegGroups always!
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // HIP RDNA2: keep typed global pointers in SGPRs instead of round-tripping through
    // uint64_t volatile LDS (which erases addrspace(1) -> flat_load and adds +64B LDS & +1 barrier).
    const size_t seg_row_base0_hip = size_t(ks) * size_t(rows);
    const uint32_t* const hip_seg_base = seg_u32 + seg_row_base0_hip * 512u;
    const float* const hip_gsum_base = seg_gsum + seg_row_base0_hip * size_t(kSegGroups);
    const float* const hip_sc_base = seg_sc + seg_row_base0_hip;
#else
    __shared__ struct {
        uint64_t partials_addr;
        uint64_t sc_base_addr;
        uint64_t w_u4_bias_addr;
        uint64_t seg_base_addr;
        uint64_t gsum_base_addr;
        int32_t u4_rows;
        int32_t part_stride;
        uint32_t rows;
        uint32_t ks;
        uint32_t sub_g;
    } s_park;

    if (tid == 0) {
        const size_t seg_row_base0 = size_t(ks) * size_t(rows);
        const float* const sc_base = seg_sc + seg_row_base0;
        s_park.partials_addr = reinterpret_cast<uintptr_t>(partials);
        s_park.sc_base_addr = reinterpret_cast<uintptr_t>(sc_base);
        s_park.w_u4_bias_addr = reinterpret_cast<uintptr_t>(w_u4_bias);
        s_park.seg_base_addr = reinterpret_cast<uintptr_t>(seg_u32 + seg_row_base0 * 512u);
        s_park.gsum_base_addr = reinterpret_cast<uintptr_t>(seg_gsum + seg_row_base0 * size_t(kSegGroups));
        s_park.u4_rows = u4_rows;
        s_park.part_stride = part_stride;
        s_park.rows = uint32_t(rows);
        s_park.ks = uint32_t(ks);
        s_park.sub_g = uint32_t(sub_g);
    }
    __syncthreads();
#endif

    auto load_chunk = [&](int p) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const uint32_t* const seg_b = hip_seg_base;
        const float* const gsum_b = hip_gsum_base;
        const int rows_l = rows;
#else
        const volatile auto& pk_l = s_park;
        const uint32_t* const seg_b = reinterpret_cast<const uint32_t*>(uintptr_t(pk_l.seg_base_addr));
        const float* const gsum_b = reinterpret_cast<const float*>(uintptr_t(pk_l.gsum_base_addr));
        const int rows_l = int(pk_l.rows);
#endif
        const uint32_t* const seg_base = seg_b;
        const float* const gsum_base = gsum_b;
        if constexpr (R == 1) {
            sm.sx[tid]       = seg_b[size_t(tid)];
            sm.sx[256 + tid] = seg_b[256u + size_t(tid)];
        } else if constexpr (R == 2) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            // Wave R19-B2a1 (HIP-only 1-pass): 256T coalesced 128B loads for 2 rows x 512 u32 (4 KiB LDS).
            (void)p;
            sm.sx[tid]             = (0 < rows) ? seg_base[size_t(tid)]             : 0x80808080u;
            sm.sx[256 + tid]       = (0 < rows) ? seg_base[256u + size_t(tid)]      : 0x80808080u;
            sm.sx[512 + tid]       = (1 < rows) ? seg_base[512u + size_t(tid)]      : 0x80808080u;
            sm.sx[512 + 256 + tid] = (1 < rows) ? seg_base[768u + size_t(tid)]      : 0x80808080u;
#else
            const int off = p * 256 + tid;
            sm.sx[tid]       = seg_b[size_t(off)];
            sm.sx[256 + tid] = (1 < rows_l) ? seg_b[512u + size_t(off)] : 0x80808080u;
#endif
        } else if constexpr (R == 4) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            // Wave R19-B2a1 (HIP-only 1-pass): 256T coalesced 128B loads for 4 rows x 512 u32 (8 KiB LDS).
            (void)p;
#pragma unroll 1
            for (int ri = 0; ri < 4; ++ri) {
                const bool inb = (ri < rows);
                const uint32_t* xrow = inb ? (seg_base + size_t(ri) * 512u) : nullptr;
                sm.sx[ri * 512 + tid]       = inb ? xrow[tid]       : 0x80808080u;
                sm.sx[ri * 512 + 256 + tid] = inb ? xrow[256 + tid] : 0x80808080u;
            }
#else
            const int ri = tid >> 7;  // 0..1
            const int wi = tid & 127; // 0..127
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows_l)     ? seg_b[size_t(ri) * 512u + size_t(off)]       : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows_l) ? seg_b[size_t(ri + 2) * 512u + size_t(off)]   : 0x80808080u;
#endif
        } else if constexpr (R == 8) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            // Wave R14-C (HIP-only 2-pass): 256T coalesced 128B loads for 8 rows x 256 u32/pass.
            const int off = p * 256 + tid;
#pragma unroll 1
            for (int ri = 0; ri < 8; ++ri) {
                const int g_ri = row_base + ri;
                sm.sx[ri * 256 + tid] = (g_ri < rows) ? seg_base[size_t(g_ri) * 512u + size_t(off)] : 0x80808080u;
            }
#else
            const int ri = tid >> 6; // 0..3
            const int wi = tid & 63; // 0..63
            const int off = p * 64 + wi;
            const int g_ri0 = row_base + ri;
            const int g_ri1 = row_base + ri + 4;
            sm.sx[ri * 64 + wi]       = (g_ri0 < rows_l) ? seg_b[size_t(g_ri0) * 512u + size_t(off)] : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (g_ri1 < rows_l) ? seg_b[size_t(g_ri1) * 512u + size_t(off)] : 0x80808080u;
#endif
        } else {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            // Wave R9-B (HIP-only 2-pass): 256T coalesced 128B loads for 16 rows x 256 u32/pass.
            const int off = p * 256 + tid;
#pragma unroll 1
            for (int ri = 0; ri < 16; ++ri) {
                sm.sx[ri * 256 + tid] = (ri < rows) ? seg_base[size_t(ri) * 512u + size_t(off)] : 0x80808080u;
            }
#else
            const int ri = tid >> 6; // 0..3
            const int wi = tid & 63; // 0..63
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]        = (ri < rows_l)      ? seg_b[size_t(ri) * 512u + size_t(off)]      : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi]  = (ri + 4 < rows_l)  ? seg_b[size_t(ri + 4) * 512u + size_t(off)]  : 0x80808080u;
            sm.sx[(ri + 8) * 64 + wi]  = (ri + 8 < rows_l)  ? seg_b[size_t(ri + 8) * 512u + size_t(off)]  : 0x80808080u;
            sm.sx[(ri + 12) * 64 + wi] = (ri + 12 < rows_l) ? seg_b[size_t(ri + 12) * 512u + size_t(off)] : 0x80808080u;
#endif
        }
        if (tid < kGsumElems) {
            const int ri = tid / kPassGroups;
            const int gi = tid & (kPassGroups - 1);
            const int g_ri = row_base + ri;
            s_gsum[tid] = (g_ri < rows) ? gsum_base[size_t(g_ri) * size_t(kSegGroups) + size_t(p * kPassGroups + gi)]
                                        : 0.0f;
        }
    };

    if (sub_g < u4_sub_groups) {
        // ---- CTA-uniform Branch A: Contig64 Asymmetric Group-U4 (1-cycle unsigned __dp4a, 2-row split) ----
        load_chunk(0);
        __syncthreads();

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const struct {
            int32_t u4_rows, part_stride;
            uint32_t rows, ks, sub_g;
        } pk{u4_rows, part_stride, uint32_t(rows), uint32_t(ks), uint32_t(sub_g)};
#else
        const volatile auto& pk = s_park;
#endif
        const int b64 = int(pk.sub_g) >> 2;
        const int sub = int(pk.sub_g) & 3;
        const int lane64 = tid & 63;
        const int r16 = lane64 >> 2;
        const int k4 = lane64 & 3;
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2; // 16 for n_in=8192
        const int kt_beg = int(pk.ks) * k128_seg;

        auto accum_2rows_g64 = [](uint32_t w0, uint32_t w1, const uint32_t* xp, int xoff,
                                  float s0, float z0, float gsA, float gsB, float& fa, float& fb) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr int kRow = (R >= 8) ? 256 : 512;
#else
            constexpr int kRow = (R == 16) ? 64 : (512 / R);
#endif
            uint32_t da = 0u, db = 0u;
            uint32_t lo = w0 & 0x0F0F0F0Fu;
            da = gr_asym_dp4a_u8(lo, xp[xoff + 0], da);
            if constexpr (R >= 2) db = gr_asym_dp4a_u8(lo, xp[xoff + kRow + 0], db);
            uint32_t hi = (w0 >> 4) & 0x0F0F0F0Fu;
            da = gr_asym_dp4a_u8(hi, xp[xoff + 4], da);
            if constexpr (R >= 2) db = gr_asym_dp4a_u8(hi, xp[xoff + kRow + 4], db);
            lo = w1 & 0x0F0F0F0Fu;
            da = gr_asym_dp4a_u8(lo, xp[xoff + 8], da);
            if constexpr (R >= 2) db = gr_asym_dp4a_u8(lo, xp[xoff + kRow + 8], db);
            hi = (w1 >> 4) & 0x0F0F0F0Fu;
            da = gr_asym_dp4a_u8(hi, xp[xoff + 12], da);
            if constexpr (R >= 2) db = gr_asym_dp4a_u8(hi, xp[xoff + kRow + 12], db);
            fa = fmaf(s0, float(int32_t(da) - kCenter), fmaf(z0, gsA, fa));
            if constexpr (R >= 2) fb = fmaf(s0, float(int32_t(db) - kCenter), fmaf(z0, gsB, fb));
        };

        auto accum_2rows_g128 = [](uint4 wv, const uint32_t* xp, int xoff,
                                   float s0, float z0, float gsA, float gsB, float& fa, float& fb) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr int kRow = (R >= 8) ? 256 : 512;
#else
            constexpr int kRow = (R == 16) ? 64 : (512 / R);
#endif
            uint32_t da = 0u, db = 0u;
            uint32_t lo = wv.x & 0x0F0F0F0Fu;      da = gr_asym_dp4a_u8(lo, xp[xoff + 0],  da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(lo, xp[xoff + kRow + 0],  db);
            uint32_t hi = (wv.x >> 4) & 0x0F0F0F0Fu; da = gr_asym_dp4a_u8(hi, xp[xoff + 4],  da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(hi, xp[xoff + kRow + 4],  db);
            lo = wv.y & 0x0F0F0F0Fu;               da = gr_asym_dp4a_u8(lo, xp[xoff + 8],  da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(lo, xp[xoff + kRow + 8],  db);
            hi = (wv.y >> 4) & 0x0F0F0F0Fu;        da = gr_asym_dp4a_u8(hi, xp[xoff + 12], da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(hi, xp[xoff + kRow + 12], db);
            lo = wv.z & 0x0F0F0F0Fu;               da = gr_asym_dp4a_u8(lo, xp[xoff + 16], da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(lo, xp[xoff + kRow + 16], db);
            hi = (wv.z >> 4) & 0x0F0F0F0Fu;        da = gr_asym_dp4a_u8(hi, xp[xoff + 20], da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(hi, xp[xoff + kRow + 20], db);
            lo = wv.w & 0x0F0F0F0Fu;               da = gr_asym_dp4a_u8(lo, xp[xoff + 24], da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(lo, xp[xoff + kRow + 24], db);
            hi = (wv.w >> 4) & 0x0F0F0F0Fu;        da = gr_asym_dp4a_u8(hi, xp[xoff + 28], da); if constexpr (R >= 2) db = gr_asym_dp4a_u8(hi, xp[xoff + kRow + 28], db);
            fa = fmaf(s0, float(int32_t(da) - kCenter), fmaf(z0, gsA, fa));
            if constexpr (R >= 2) fb = fmaf(s0, float(int32_t(db) - kCenter), fmaf(z0, gsB, fb));
        };

        if constexpr (R == 8) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            // Wave R14-C (HIP-only): 2-pass 8 KiB LDS + 2-deep weight prefetch (zero OOB on final step)
            // + 4-lane reduction (cuts 16 pass barriers -> 2, retains 4 CTA/CU).
            const int r_half = tid >> 7;        // 0 or 1
            const int kt_loc = (tid >> 6) & 1;  // 0 or 1
            const int r_off = r_half * 4;
            const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + kt_loc) * 256u;
            const size_t m_off0 = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                                + size_t(kt_beg + kt_loc) * 64u;
            const uint2* mp64 = reinterpret_cast<const uint2*>(w_meta) + m_off0;
            const uint32_t* mp128 = reinterpret_cast<const uint32_t*>(w_meta) + m_off0;
            float hacc0 = 0.0f, hacc1 = 0.0f, hacc2 = 0.0f, hacc3 = 0.0f;
            uint4 wv = wp[0];
            wp += 512u;
#pragma unroll 1
            for (int p = 0; p < 2; ++p) {
#pragma unroll 1
                for (int step = 0; step < 4; ++step) {
                    const uint32_t* const xp = sm.sx + r_off * 256 + step * 64 + kt_loc * 32 + k4;
                    const bool has_next = (p == 0 || step < 3);
                    uint4 wv_next;
                    if (has_next) {
                        wv_next = wp[0];
                        wp += 512u;
                    }
                    if constexpr (G == 64) {
                        const uint2 m2 = mp64[0];
                        mp64 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(m2.x, s0, z0);
                        const int g0 = step * 4 + kt_loc * 2;
                        accum_2rows_g64(wv.x, wv.y, xp, 0, s0, z0,
                                        s_gsum[(r_off + 0) * 16 + g0], s_gsum[(r_off + 1) * 16 + g0], hacc0, hacc1);
                        gr_asym_pin_f2(hacc0, hacc1);
                        accum_2rows_g64(wv.x, wv.y, xp, 512, s0, z0,
                                        s_gsum[(r_off + 2) * 16 + g0], s_gsum[(r_off + 3) * 16 + g0], hacc2, hacc3);
                        gr_asym_pin_f2(hacc2, hacc3);
                        gr_asym_unpack_h2(m2.y, s0, z0);
                        const int g1 = g0 + 1;
                        accum_2rows_g64(wv.z, wv.w, xp, 16, s0, z0,
                                        s_gsum[(r_off + 0) * 16 + g1], s_gsum[(r_off + 1) * 16 + g1], hacc0, hacc1);
                        gr_asym_pin_f2(hacc0, hacc1);
                        accum_2rows_g64(wv.z, wv.w, xp, 16 + 512, s0, z0,
                                        s_gsum[(r_off + 2) * 16 + g1], s_gsum[(r_off + 3) * 16 + g1], hacc2, hacc3);
                        gr_asym_pin_f2(hacc2, hacc3);
                    } else {
                        const uint32_t mb = mp128[0];
                        mp128 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(mb, s0, z0);
                        const int g0 = step * 2 + kt_loc;
                        accum_2rows_g128(wv, xp, 0, s0, z0,
                                         s_gsum[(r_off + 0) * 8 + g0], s_gsum[(r_off + 1) * 8 + g0], hacc0, hacc1);
                        gr_asym_pin_f2(hacc0, hacc1);
                        accum_2rows_g128(wv, xp, 512, s0, z0,
                                         s_gsum[(r_off + 2) * 8 + g0], s_gsum[(r_off + 3) * 8 + g0], hacc2, hacc3);
                        gr_asym_pin_f2(hacc2, hacc3);
                    }
                    if (has_next) wv = wv_next;
                }
                if (p == 0) {
                    __syncthreads();
                    load_chunk(1);
                    __syncthreads();
                }
            }

            auto reduce4_f = [](float& v) {
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
            };
            reduce4_f(hacc0); reduce4_f(hacc1);
            reduce4_f(hacc2); reduce4_f(hacc3);
            __syncthreads(); // WAR barrier: retire sm.sx before writing union-aliased sm.sr_f
            if (k4 == 0) {
                const int rslot = kt_loc * 16 + r16;
                sm.sr_f[r_off + 0][rslot] = hacc0;
                sm.sr_f[r_off + 1][rslot] = hacc1;
                sm.sr_f[r_off + 2][rslot] = hacc2;
                sm.sr_f[r_off + 3][rslot] = hacc3;
            }
            __syncthreads();
            if (tid < 16) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                const float* const sc_base = hip_sc_base;
#else
                const float* const sc_base = reinterpret_cast<const float*>(uintptr_t(pk.sc_base_addr));
#endif
                const int col = int(pk.sub_g) * 16 + tid;
                const float b_u4 = w_u4_bias[size_t(int(pk.ks)) * size_t(pk.u4_rows) + size_t(col)];
#pragma unroll 1
                for (int ri = 0; ri < 8; ++ri) {
                    const int g_ri = row_base + ri;
                    if (g_ri < int(pk.rows)) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid];
                        partials[(size_t(g_ri) * 4u + size_t(int(pk.ks))) * size_t(pk.part_stride) + size_t(col)] =
                            (dot_f - b_u4) * sc_base[g_ri];
                    }
                }
            }
#else
            // Wave X16-C: 2-pass 2-row split (only facc0/facc1 live) cuts V=89/94 -> <=64 VGPR.
            // Pass 0 computes rows r_off+0..1; pass 1 computes rows r_off+2..3.
            float facc0 = 0.0f, facc1 = 0.0f;
            float c0_out = 0.0f, c1_out = 0.0f;
#pragma unroll 1
            for (int r_chunk = 0; r_chunk < 2; ++r_chunk) {
                if (r_chunk > 0) {
                    load_chunk(0);
                    __syncthreads();
                }
                const int r_pair_off = ((tid >> 7) << 2) + (r_chunk << 1);
                const int kt_loc0 = (tid >> 6) & 1;
                const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                                + size_t(kt_beg + kt_loc0) * 256u;
                const size_t m_off0 = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                                    + size_t(kt_beg + kt_loc0) * 64u;
                const uint2* mp64 = reinterpret_cast<const uint2*>(w_meta) + m_off0;
                const uint32_t* mp128 = reinterpret_cast<const uint32_t*>(w_meta) + m_off0;
                facc0 = 0.0f;
                facc1 = 0.0f;
#pragma unroll 1
                for (int p = 0; p < 8; ++p) {
                    int xbase = (r_pair_off << 6) + (kt_loc0 << 5) + k4;
                    int gbase;
                    if constexpr (G == 64) {
                        gbase = (r_pair_off << 2) + (kt_loc0 << 1);
                    } else {
                        gbase = (r_pair_off << 1) + kt_loc0;
                    }
                    asm volatile("" : "+R"(xbase));
                    asm volatile("" : "+R"(gbase));
                    const uint32_t* const xp0 = sm.sx + xbase;
                    const uint4 wv = wp[0];
                    wp += 512u;
                    if constexpr (G == 64) {
                        const uint2 m2 = mp64[0];
                        mp64 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(m2.x, s0, z0);
                        accum_2rows_g64(wv.x, wv.y, xp0, 0, s0, z0,
                                        s_gsum[gbase + 0], s_gsum[gbase + 4], facc0, facc1);
                        asm volatile("" ::: "memory");
                        gr_asym_unpack_h2(m2.y, s0, z0);
                        accum_2rows_g64(wv.z, wv.w, xp0, 16, s0, z0,
                                        s_gsum[gbase + 1], s_gsum[gbase + 5], facc0, facc1);
                    } else {
                        const uint32_t mb = mp128[0];
                        mp128 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(mb, s0, z0);
                        accum_2rows_g128(wv, xp0, 0, s0, z0,
                                         s_gsum[gbase + 0], s_gsum[gbase + 2], facc0, facc1);
                    }
                    if (p + 1 < 8) {
                        __syncthreads();
                        load_chunk(p + 1);
                        __syncthreads();
                    }
                }
                __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.sf
                gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);
                if (r_chunk == 0) {
                    c0_out = facc0;
                    c1_out = facc1;
                } else if (k4 == 0) {
                    const int rslot = kt_loc0 * 16 + r16;
                    sm.sr_f[r_pair_off - 2][rslot] = c0_out;
                    sm.sr_f[r_pair_off - 1][rslot] = c1_out;
                    sm.sr_f[r_pair_off + 0][rslot] = facc0;
                    sm.sr_f[r_pair_off + 1][rslot] = facc1;
                }
            }
            __syncthreads();
            if (tid < 16) {
                const int ep_sub_g = int(pk.sub_g);
                const int ep_ks = int(pk.ks);
                const int ep_u4_rows = pk.u4_rows;
                const int ep_part_stride = pk.part_stride;
                const int ep_rows = int(pk.rows);
                const float* const sc_base = reinterpret_cast<const float*>(uintptr_t(pk.sc_base_addr));
                const int col = ep_sub_g * 16 + tid;
                const float b_u4 = w_u4_bias[size_t(ep_ks) * size_t(ep_u4_rows) + size_t(col)];
#pragma unroll 1
                for (int ri = 0; ri < 8; ++ri) {
                    if (ri < ep_rows) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid];
                        partials[(size_t(ri) * 4u + size_t(ep_ks)) * size_t(ep_part_stride) + size_t(col)] =
                            (dot_f - b_u4) * sc_base[ri];
                    }
                }
            }
#endif
        } else if constexpr (R == 16) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            // Wave R6 + Wave R9-B (HIP-only): Single-weight-read 16-row GR Down.
            // HIP uses 2-pass 16 KiB LDS + 2-deep weight prefetch + warp __shfl_xor_sync 4-lane reduction
            // (cuts total barriers from 24 -> 5 and drops VGPR from 112/121 -> <=64, 0 spill).
            const int r_half = tid >> 7;        // 0 or 1
            const int kt_loc = (tid >> 6) & 1;  // 0 or 1
            const int r_off = r_half * 8;
            const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + kt_loc) * 256u;
            const size_t m_off0 = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                                + size_t(kt_beg + kt_loc) * 64u;
            const uint2* mp64 = reinterpret_cast<const uint2*>(w_meta) + m_off0;
            const uint32_t* mp128 = reinterpret_cast<const uint32_t*>(w_meta) + m_off0;
            float facc0 = 0.0f, facc1 = 0.0f, facc2 = 0.0f, facc3 = 0.0f;
            float facc4 = 0.0f, facc5 = 0.0f, facc6 = 0.0f, facc7 = 0.0f;
            uint4 wv = wp[0];
            wp += 512u;
#pragma unroll 1
            for (int p = 0; p < 2; ++p) {
#pragma unroll 1
                for (int step = 0; step < 4; ++step) {
                    const uint32_t* const xp = sm.sx + r_off * 256 + step * 64 + kt_loc * 32 + k4;
                    const bool has_next = (p == 0 || step < 3);
                    uint4 wv_next;
                    if (has_next) {
                        wv_next = wp[0];
                        wp += 512u;
                    }
                    if constexpr (G == 64) {
                        const uint2 m2 = mp64[0];
                        mp64 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(m2.x, s0, z0);
                        const int g0 = step * 4 + kt_loc * 2;
                        accum_2rows_g64(wv.x, wv.y, xp, 0, s0, z0,
                                        s_gsum[(r_off + 0) * 16 + g0], s_gsum[(r_off + 1) * 16 + g0], facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        accum_2rows_g64(wv.x, wv.y, xp, 512, s0, z0,
                                        s_gsum[(r_off + 2) * 16 + g0], s_gsum[(r_off + 3) * 16 + g0], facc2, facc3);
                        gr_asym_pin_f2(facc2, facc3);
                        accum_2rows_g64(wv.x, wv.y, xp, 1024, s0, z0,
                                        s_gsum[(r_off + 4) * 16 + g0], s_gsum[(r_off + 5) * 16 + g0], facc4, facc5);
                        gr_asym_pin_f2(facc4, facc5);
                        accum_2rows_g64(wv.x, wv.y, xp, 1536, s0, z0,
                                        s_gsum[(r_off + 6) * 16 + g0], s_gsum[(r_off + 7) * 16 + g0], facc6, facc7);
                        gr_asym_pin_f2(facc6, facc7);
                        gr_asym_unpack_h2(m2.y, s0, z0);
                        const int g1 = g0 + 1;
                        accum_2rows_g64(wv.z, wv.w, xp, 16, s0, z0,
                                        s_gsum[(r_off + 0) * 16 + g1], s_gsum[(r_off + 1) * 16 + g1], facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        accum_2rows_g64(wv.z, wv.w, xp, 16 + 512, s0, z0,
                                        s_gsum[(r_off + 2) * 16 + g1], s_gsum[(r_off + 3) * 16 + g1], facc2, facc3);
                        gr_asym_pin_f2(facc2, facc3);
                        accum_2rows_g64(wv.z, wv.w, xp, 16 + 1024, s0, z0,
                                        s_gsum[(r_off + 4) * 16 + g1], s_gsum[(r_off + 5) * 16 + g1], facc4, facc5);
                        gr_asym_pin_f2(facc4, facc5);
                        accum_2rows_g64(wv.z, wv.w, xp, 16 + 1536, s0, z0,
                                        s_gsum[(r_off + 6) * 16 + g1], s_gsum[(r_off + 7) * 16 + g1], facc6, facc7);
                        gr_asym_pin_f2(facc6, facc7);
                    } else {
                        const uint32_t mb = mp128[0];
                        mp128 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(mb, s0, z0);
                        const int g0 = step * 2 + kt_loc;
                        accum_2rows_g128(wv, xp, 0, s0, z0,
                                         s_gsum[(r_off + 0) * 8 + g0], s_gsum[(r_off + 1) * 8 + g0], facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        accum_2rows_g128(wv, xp, 512, s0, z0,
                                         s_gsum[(r_off + 2) * 8 + g0], s_gsum[(r_off + 3) * 8 + g0], facc2, facc3);
                        gr_asym_pin_f2(facc2, facc3);
                        accum_2rows_g128(wv, xp, 1024, s0, z0,
                                         s_gsum[(r_off + 4) * 8 + g0], s_gsum[(r_off + 5) * 8 + g0], facc4, facc5);
                        gr_asym_pin_f2(facc4, facc5);
                        accum_2rows_g128(wv, xp, 1536, s0, z0,
                                         s_gsum[(r_off + 6) * 8 + g0], s_gsum[(r_off + 7) * 8 + g0], facc6, facc7);
                        gr_asym_pin_f2(facc6, facc7);
                    }
                    if (has_next) wv = wv_next;
                }
                if (p == 0) {
                    __syncthreads();
                    load_chunk(1);
                    __syncthreads();
                }
            }

            auto reduce4_f = [](float& v) {
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
            };
            reduce4_f(facc0); reduce4_f(facc1);
            reduce4_f(facc2); reduce4_f(facc3);
            reduce4_f(facc4); reduce4_f(facc5);
            reduce4_f(facc6); reduce4_f(facc7);
            __syncthreads(); // WAR barrier: retire sm.sx before writing union-aliased sm.sr_f
            if (k4 == 0) {
                const int rslot = kt_loc * 16 + r16;
                sm.sr_f[r_off + 0][rslot] = facc0;
                sm.sr_f[r_off + 1][rslot] = facc1;
                sm.sr_f[r_off + 2][rslot] = facc2;
                sm.sr_f[r_off + 3][rslot] = facc3;
                sm.sr_f[r_off + 4][rslot] = facc4;
                sm.sr_f[r_off + 5][rslot] = facc5;
                sm.sr_f[r_off + 6][rslot] = facc6;
                sm.sr_f[r_off + 7][rslot] = facc7;
            }
            __syncthreads();
            if (tid < 16) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                const float* const sc_base = hip_sc_base;
#else
                const float* const sc_base = reinterpret_cast<const float*>(uintptr_t(pk.sc_base_addr));
#endif
                const int col = int(pk.sub_g) * 16 + tid;
                const float b_u4 = w_u4_bias[size_t(int(pk.ks)) * size_t(pk.u4_rows) + size_t(col)];
#pragma unroll 1
                for (int ri = 0; ri < 16; ++ri) {
                    if (ri < rows) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid];
                        partials[(size_t(ri) * 4u + size_t(int(pk.ks))) * size_t(pk.part_stride) + size_t(col)] =
                            (dot_f - b_u4) * sc_base[ri];
                    }
                }
            }
#endif
        } else {
            // R in {1, 2, 4}: 2-row split + asm scheduling fence cuts live VGPRs to <=48V (4C)
            const int k_sub = tid >> 6;
            const int k_p = k128_seg / kPasses; // 16, 8, 4
            const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
            const size_t m_off0 = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                                + size_t(kt_beg + k_sub) * 64u;
            const uint2* mp64 = reinterpret_cast<const uint2*>(w_meta) + m_off0;
            const uint32_t* mp128 = reinterpret_cast<const uint32_t*>(w_meta) + m_off0;
            float facc0 = 0.0f, facc1 = 0.0f, facc2 = 0.0f, facc3 = 0.0f;

            // Wave X64 D1-A: disable 2-deep wv_next prefetch for <128, 2> on MUSA to cut 4-8 live VGPRs.
#if defined(__MUSA_BUILD__)
            constexpr bool kMusaDownNoPrefetch2 = (G == 128 && R == 2);
#else
            constexpr bool kMusaDownNoPrefetch2 = false;
#endif
            // Wave X19-E: 2-deep weight prefetch (has_next guard prevents tail over-read).
            uint4 wv = kMusaDownNoPrefetch2 ? make_uint4(0u, 0u, 0u, 0u) : wp[0];
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const bool has_next = (kt + 4 < k_p) || (p + 1 < kPasses);
                    uint4 wv_next = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (kMusaDownNoPrefetch2) {
                        wv = wp[0];
                    } else if (has_next) {
                        wv_next = wp[1024u];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    if constexpr (G == 64) {
                        const uint2 m2 = mp64[0];
                        mp64 += 256u;
                        float s0, z0;
                        gr_asym_unpack_h2(m2.x, s0, z0);
                        const int g0 = kt * 2;
                        accum_2rows_g64(wv.x, wv.y, xp0, 0, s0, z0,
                                        s_gsum[0 * kPassGroups + g0],
                                        (R >= 2) ? s_gsum[1 * kPassGroups + g0] : 0.0f, facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        if constexpr (R == 4) {
                            asm volatile("" ::: "memory");
                            accum_2rows_g64(wv.x, wv.y, xp0, 2 * kStride, s0, z0,
                                            s_gsum[2 * kPassGroups + g0], s_gsum[3 * kPassGroups + g0], facc2, facc3);
                            gr_asym_pin_f2(facc2, facc3);
                        }
                        asm volatile("" ::: "memory");
                        gr_asym_unpack_h2(m2.y, s0, z0);
                        const int g1 = kt * 2 + 1;
                        accum_2rows_g64(wv.z, wv.w, xp0, 16, s0, z0,
                                        s_gsum[0 * kPassGroups + g1],
                                        (R >= 2) ? s_gsum[1 * kPassGroups + g1] : 0.0f, facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        if constexpr (R == 4) {
                            asm volatile("" ::: "memory");
                            accum_2rows_g64(wv.z, wv.w, xp0, 16 + 2 * kStride, s0, z0,
                                            s_gsum[2 * kPassGroups + g1], s_gsum[3 * kPassGroups + g1], facc2, facc3);
                            gr_asym_pin_f2(facc2, facc3);
                        }
                    } else {
                        const uint32_t mb = mp128[0];
                        mp128 += 256u;
                        float s0, z0;
                        gr_asym_unpack_h2(mb, s0, z0);
                        const int g0 = kt;
                        accum_2rows_g128(wv, xp0, 0, s0, z0,
                                         s_gsum[0 * kPassGroups + g0],
                                         (R >= 2) ? s_gsum[1 * kPassGroups + g0] : 0.0f, facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        if constexpr (R == 4) {
                            asm volatile("" ::: "memory");
                            accum_2rows_g128(wv, xp0, 2 * kStride, s0, z0,
                                             s_gsum[2 * kPassGroups + g0], s_gsum[3 * kPassGroups + g0], facc2, facc3);
                            gr_asym_pin_f2(facc2, facc3);
                        }
                    }
                    if constexpr (kMusaDownNoPrefetch2) {
                        asm volatile("" ::: "memory");
                        if (has_next) wp += 1024u;
                    } else if (has_next) {
                        wp += 1024u;
                        wv = wv_next;
                    }
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(p + 1);
                    __syncthreads();
                }
            }

            __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.sf
            if constexpr (R == 1) {
                gr_asym_reduce4_f_smem(facc0, sm.sf);
            } else {
                gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);
                if constexpr (R >= 4) gr_asym_reduce4_f_pair_smem(facc2, facc3, sm.sf);
            }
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
                const int col = sub_g * 16 + tid;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                const float* const sc_base = hip_sc_base;
#else
                const float* const sc_base = reinterpret_cast<const float*>(uintptr_t(pk.sc_base_addr));
#endif
                const float b_u4 = w_u4_bias[size_t(ks) * size_t(u4_rows) + size_t(col)];
#pragma unroll 1
                for (int ri = 0; ri < R; ++ri) {
                    if (ri < rows) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid]
                                          + sm.sr_f[ri][32 + tid] + sm.sr_f[ri][48 + tid];
                        partials[(size_t(ri) * 4u + size_t(ks)) * size_t(part_stride) + size_t(col)] =
                            (dot_f - b_u4) * sc_base[ri];
                    }
                }
            }
            if constexpr (R == 2) {
                // rows==2 capped grid (64 CTAs): CTAs sub_g 0..3 also carry the
                // U8 inject tail in the else arm below, in the identical
                // 1-accumulator sequential-row form as Branch B (same SMEM
                // reuse and barrier pattern, same per-row accumulation order).
                // This removes the 68-CTA second wave at n_act=260.
                if (sub_g >= 4 || tail_rows == 0) {
                    // CTAs outside sub_g 0..3 (or no tail rows): the U4
                    // epilogue above is the whole job for this CTA.
                } else {
                    __syncthreads(); // WAR: retire epilogue sm.sr_f reads before sm.sx reuse
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    const uint32_t* const tail_seg_base = hip_seg_base;
                    const float* const tail_sc_base = hip_sc_base;
#else
                    const uint32_t* const tail_seg_base =
                        reinterpret_cast<const uint32_t*>(uintptr_t(pk.seg_base_addr));
                    const float* const tail_sc_base =
                        reinterpret_cast<const float*>(uintptr_t(pk.sc_base_addr));
#endif
                    const int32_t* const tail_xsum_base =
                        seg_xsum + size_t(pk.ks) * size_t(rows);
                    const int tail_ks = int(pk.ks);
                    const int tail_k64_seg = (n_in >> 6) >> 2; // 32 for n_in=8192
                    const int tail_kt64_beg = tail_ks * tail_k64_seg;
                    const int tail_k_sub16 = tid >> 4;    // 0..15
                    const int tail_tr = (tid >> 2) & 3;   // 0..3
#pragma unroll 1
                    for (int tail_ri = 0; tail_ri < rows; ++tail_ri) {
                        const uint32_t* const tail_xrow =
                            tail_seg_base + size_t(tail_ri) * 512u;
                        sm.sx[tid] = tail_xrow[tid];
                        sm.sx[256 + tid] = tail_xrow[256 + tid];
                        __syncthreads();
                        uint32_t tail_acc = 0u;
                        if (tail_tr < tail_rows) {
#pragma unroll 1
                            for (int kt = tail_k_sub16; kt < tail_k64_seg; kt += 16) {
                                const uint4 wv = w_tail[(size_t(tail_kt64_beg + kt) * size_t(tail_rows)
                                                         + size_t(tail_tr)) * 4u + size_t(k4)];
                                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                                gr_asym_dp_u8_u4(wv, xp0, tail_acc);
                            }
                        }
                        __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.su
                        gr_asym_reduce4_u_smem(tail_acc, sm.su);
                        if (k4 == 0) sm.sr_tail[tail_tr * 16 + tail_k_sub16] = tail_acc;
                        __syncthreads();
                        if (tid < tail_rows) {
                            uint32_t udot = 0u;
#pragma unroll 1
                            for (int s = 0; s < 16; ++s) {
                                udot += sm.sr_tail[tid * 16 + s];
                            }
                            const uint32_t t_sum =
                                w_tail_bias[size_t(tail_ks) * size_t(tail_rows) + size_t(tid)];
                            const int32_t sdot = int32_t(udot - (t_sum << 7)
                                                         - (uint32_t(tail_xsum_base[tail_ri]) << 7));
                            partials[(size_t(tail_ri) * 4u + size_t(tail_ks))
                                         * size_t(part_stride) + size_t(u4_rows + tid)] =
                                float(sdot) * (w_tail_scales[tid] * tail_sc_base[tail_ri]);
                        }
                        __syncthreads();
                    }
                }
            }
        }
    } else {
        // ---- CTA-uniform Branch B: Ultra-lean 1-accumulator sequential-row U8 Inject Tail (0-shfl, 4 CTAs only) ----
        // Keeping only 1 accumulator + #pragma unroll 1 16-term SMEM reduce prevents inflating Branch A VGPRs!
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const uint32_t* const seg_base = hip_seg_base;
        const float* const sc_base = hip_sc_base;
        const struct {
            int32_t u4_rows, part_stride;
            uint32_t ks;
        } pkb{u4_rows, part_stride, uint32_t(ks)};
#else
        const volatile auto& pkb = s_park;
        const uint32_t* const seg_base = reinterpret_cast<const uint32_t*>(uintptr_t(pkb.seg_base_addr));
        const float* const sc_base = reinterpret_cast<const float*>(uintptr_t(pkb.sc_base_addr));
#endif
        const int32_t* const xsum_base = seg_xsum + size_t(pkb.ks) * size_t(rows);
        const int ks_b = int(pkb.ks);
        const int u4_rows_b = pkb.u4_rows;
        const int part_stride_b = pkb.part_stride;
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2; // 32 for n_in=8192
        const int kt64_beg = ks_b * k64_seg;
        const int k_sub16 = tid >> 4; // 0..15
        const int tr = (tid >> 2) & 3;
        const int k4 = tid & 3;

#pragma unroll 1
        for (int ri = 0; ri < rows; ++ri) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            if constexpr (R == 8) {
                if (ri < row_base || ri >= row_base + 8) continue;
            }
#endif
            const uint32_t* xrow = seg_base + size_t(ri) * 512u;
            sm.sx[tid] = xrow[tid];
            sm.sx[256 + tid] = xrow[256 + tid];
            __syncthreads();

            uint32_t acc = 0u;
            if (tr < tail_rows) {
#pragma unroll 1
                for (int kt = k_sub16; kt < k64_seg; kt += 16) {
                    const uint4 wv = w_tail[(size_t(kt64_beg + kt) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    gr_asym_dp_u8_u4(wv, xp0, acc);
                }
            }
            __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.su
            gr_asym_reduce4_u_smem(acc, sm.su);
            if (k4 == 0) sm.sr_tail[tr * 16 + k_sub16] = acc;
            __syncthreads();
            if (tid < tail_rows) {
                uint32_t udot = 0u;
#pragma unroll 1
                for (int s = 0; s < 16; ++s) {
                    udot += sm.sr_tail[tid * 16 + s];
                }
                const uint32_t t_sum = w_tail_bias[size_t(ks_b) * size_t(tail_rows) + size_t(tid)];
                const int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(xsum_base[ri]) << 7));
                partials[(size_t(ri) * 4u + size_t(ks_b)) * size_t(part_stride_b) + size_t(u4_rows_b + tid)] =
                    float(sdot) * (w_tail_scales[tid] * sc_base[ri]);
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Kernel 3: GR 4-Stream Partial Reduction + Inject Out + SiLU + Unsigned-Offset Lo-Quant
// Grid: (rows), Block: 256, __launch_bounds__(256, 4), raw SMEM = 64 B.
// Outputs lo_u32 (unsigned offset q+128 in [1, 255]), lo_sc (pre-multiplied by up_out_scale),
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
    __shared__ union {
        float f[256];
        int i[256];
        alignas(4) uint8_t b[256];
    } s_red; // 1,024 B (total 1,088 B <= 2,500 B; reclaims 512 B implicit shfl SMEM)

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
        y = gr_asym_siluf(v);
        if (gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
    }

    const float row_amax = gr_asym_block_max_256_smem(fabsf(y), s_red.f, s_wmax);
    const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    int q = 0;
    if (tid < hc_lr && row_amax > 0.0f) {
        q = max(-127, min(127, __float2int_rn(y * lo_inv)));
    }

    s_red.b[tid] = static_cast<uint8_t>(q + 128);
    __syncthreads();
    if (tid < hc_lr && (tid & 3) == 0) {
        lo_u32[size_t(row) * 64u + size_t(tid >> 2)] =
            uint32_t(s_red.b[tid])
            | (uint32_t(s_red.b[tid + 1]) << 8)
            | (uint32_t(s_red.b[tid + 2]) << 16)
            | (uint32_t(s_red.b[tid + 3]) << 24);
    }
    __syncthreads();

    // 0-shfl 32-element sum -> merge 2 groups (G=64) or 4 groups (G=128) -> pre-scale by 0.25f
    s_red.i[tid] = q;
    __syncthreads();
    if (tid < 8) s_wsum[tid] = gr_asym_tree32_sum_i(s_red.i + tid * 32);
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
// 100% 1-cycle unsigned __dp4a + centered constant + single offline w_up_bias subtraction.
// Grid: (128), Block: 256, __launch_bounds__(256, 4).
// Raw SMEM: R=1: 276/268 B, R=2: 552/536 B, R=4: 1104/1072 B, R=8: 2208/2144 B (<= 2500 B).
// ============================================================================
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel(const uint32_t* __restrict__ lo_u32,
                                              const float* __restrict__ lo_sc_in,
                                              const float* __restrict__ lo_gsum_in,
                                              const uint4* __restrict__ w_up,
                                              const void* __restrict__ w_up_meta,
                                              const float* __restrict__ w_up_bias,
                                              const float* __restrict__ gr_xn,
                                              float* __restrict__ out_mixed,
                                              float* __restrict__ r_io,
                                              const float* __restrict__ prev_ao,
                                              const float* __restrict__ prev_inj,
                                              int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4 || R == 8 || R == 16);
    constexpr int kUpGroups = 256 / G; // 4 (G=64) or 2 (G=128)
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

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

    constexpr int kRedF = (R >= 8) ? 512 : 256; // 256 for R in {1,2,4}, 512 for R in {8,16} (+0 B on R<=8!)
    __shared__ union {
        uint32_t s_lo[R * 64];
        float s_mix[R * 64];
        float s_red[kRedF];
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    __shared__ float s_gw[R * 4]; // Eliminates 16x redundant SFU sigmoid in UPDATE_R (R=8: 128 B, total <= 2336 B <= 2500 B)

    if constexpr (R == 1) {
        if (tid < 64) buf.s_lo[tid] = lo_u32[tid];
    } else if constexpr (R == 2) {
        if (tid < 128) {
            const int r = tid >> 6;
            buf.s_lo[tid] = (r < rows) ? lo_u32[tid] : 0x80808080u;
        }
    } else if constexpr (R == 4) {
        const int r = tid >> 6;
        buf.s_lo[tid] = (r < rows) ? lo_u32[tid] : 0x80808080u;
    } else if constexpr (R == 8) {
        const int r0 = tid >> 6;
        const int r1 = r0 + 4;
        buf.s_lo[tid]       = (r0 < rows) ? lo_u32[tid]       : 0x80808080u;
        buf.s_lo[256 + tid] = (r1 < rows) ? lo_u32[256 + tid] : 0x80808080u;
    } else {
        const int r0 = tid >> 6;
        buf.s_lo[tid]       = (r0 < rows)      ? lo_u32[tid]       : 0x80808080u;
        buf.s_lo[256 + tid] = (r0 + 4 < rows)  ? lo_u32[256 + tid] : 0x80808080u;
        buf.s_lo[512 + tid] = (r0 + 8 < rows)  ? lo_u32[512 + tid] : 0x80808080u;
        buf.s_lo[768 + tid] = (r0 + 12 < rows) ? lo_u32[768 + tid] : 0x80808080u;
    }
    if (tid < R) {
        s_lo_sc[tid] = (tid < rows) ? lo_sc_in[tid] : 0.0f;
    }
    if (tid < R * kUpGroups) {
        const int r = tid / kUpGroups;
        s_lo_gsum[tid] = (r < rows) ? lo_gsum_in[tid] : 0.0f;
    }
    if constexpr (UPDATE_R) {
        if (tid < R * 4) {
            const int r = tid >> 2;
#if defined(__MUSA_ARCH__)
            s_gw[tid] = (r < rows) ? (2.0f * herd::musa_math::sigmoidf_fast(prev_inj[tid] * 0.25f)) : 0.0f;
#else
            s_gw[tid] = (r < rows) ? (2.0f * (1.0f / (1.0f + __expf(-prev_inj[tid] * 0.25f)))) : 0.0f;
#endif
        }
    }
    __syncthreads();

    if constexpr (UPDATE_R) {
        // 100% coalesced 64B half-warp transactions with 0 SFU __expf (broadcast from s_gw)
        const int u_col = tid & 15;
        const int u_c = (tid >> 4) & 3;
        const int u_r = tid >> 6;
        const int u_d = b16 * 16 + u_col;
        if (u_r < rows) {
            const float gw = s_gw[u_r * 4 + u_c];
            const float ao = prev_ao[size_t(u_r) * 2048u + size_t(u_d)];
            const size_t r_off = (size_t(u_r) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
        if constexpr (R >= 8) {
            const int r2 = 4 + u_r;
            if (r2 < rows) {
                const float gw = s_gw[r2 * 4 + u_c];
                const float ao = prev_ao[size_t(r2) * 2048u + size_t(u_d)];
                const size_t r_off = (size_t(r2) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
        if constexpr (R == 16) {
            const int r3 = 8 + u_r;
            if (r3 < rows) {
                const float gw = s_gw[r3 * 4 + u_c];
                const float ao = prev_ao[size_t(r3) * 2048u + size_t(u_d)];
                const size_t r_off = (size_t(r3) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
            const int r4 = 12 + u_r;
            if (r4 < rows) {
                const float gw = s_gw[r4 * 4 + u_c];
                const float ao = prev_ao[size_t(r4) * 2048u + size_t(u_d)];
                const size_t r_off = (size_t(r4) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a_hi[(R == 16) ? 8 : 1] = {};

    auto accum_word_quad = [&](uint32_t ww, const uint32_t* xp_base, int n_active,
                               uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo, xp_base[0 * 64], d0);
        if (n_active >= 2) d1 = gr_asym_dp4a_u8(lo, xp_base[1 * 64], d1);
        if (n_active >= 4) {
            d2 = gr_asym_dp4a_u8(lo, xp_base[2 * 64], d2);
            d3 = gr_asym_dp4a_u8(lo, xp_base[3 * 64], d3);
        }
        if constexpr (R >= 4) gr_asym_pin_u4(d0, d1, d2, d3);
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi, xp_base[0 * 64 + 4], d0);
        if (n_active >= 2) d1 = gr_asym_dp4a_u8(hi, xp_base[1 * 64 + 4], d1);
        if (n_active >= 4) {
            d2 = gr_asym_dp4a_u8(hi, xp_base[2 * 64 + 4], d2);
            d3 = gr_asym_dp4a_u8(hi, xp_base[3 * 64 + 4], d3);
        }
        if constexpr (R >= 4) gr_asym_pin_u4(d0, d1, d2, d3);
    };

    auto accum_group64 = [&](uint32_t w0, uint32_t w1, uint32_t h2_bits, int off, int g) {
        float sg, mg;
        gr_asym_unpack_h2(h2_bits, sg, mg);
        constexpr int kFirstQuad = (R >= 4) ? 4 : R;
        {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            accum_word_quad(w0, buf.s_lo + off,     kFirstQuad, d0, d1, d2, d3);
            accum_word_quad(w1, buf.s_lo + off + 8, kFirstQuad, d0, d1, d2, d3);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            if constexpr (R >= 2) a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            if constexpr (R >= 4) {
                a2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
                a3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
                gr_asym_pin_f4(a0, a1, a2, a3);
            }
        }
        if constexpr (R >= 8) {
            uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
            accum_word_quad(w0, buf.s_lo + 4 * 64 + off,     4, d4, d5, d6, d7);
            accum_word_quad(w1, buf.s_lo + 4 * 64 + off + 8, 4, d4, d5, d6, d7);
            a4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
            a5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
            a6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
            a7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
            gr_asym_pin_f4(a4, a5, a6, a7);
        }
        if constexpr (R == 16) {
            {
                uint32_t d8 = 0u, d9 = 0u, d10 = 0u, d11 = 0u;
                accum_word_quad(w0, buf.s_lo + 8 * 64 + off,     4, d8, d9, d10, d11);
                accum_word_quad(w1, buf.s_lo + 8 * 64 + off + 8, 4, d8, d9, d10, d11);
                a_hi[0] = fmaf(sg, float(int32_t(d8)  - kCenter), fmaf(mg, s_lo_gsum[8  * kUpGroups + g], a_hi[0]));
                a_hi[1] = fmaf(sg, float(int32_t(d9)  - kCenter), fmaf(mg, s_lo_gsum[9  * kUpGroups + g], a_hi[1]));
                a_hi[2] = fmaf(sg, float(int32_t(d10) - kCenter), fmaf(mg, s_lo_gsum[10 * kUpGroups + g], a_hi[2]));
                a_hi[3] = fmaf(sg, float(int32_t(d11) - kCenter), fmaf(mg, s_lo_gsum[11 * kUpGroups + g], a_hi[3]));
                gr_asym_pin_f4(a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
            }
            {
                uint32_t d12 = 0u, d13 = 0u, d14 = 0u, d15 = 0u;
                accum_word_quad(w0, buf.s_lo + 12 * 64 + off,     4, d12, d13, d14, d15);
                accum_word_quad(w1, buf.s_lo + 12 * 64 + off + 8, 4, d12, d13, d14, d15);
                a_hi[4] = fmaf(sg, float(int32_t(d12) - kCenter), fmaf(mg, s_lo_gsum[12 * kUpGroups + g], a_hi[4]));
                a_hi[5] = fmaf(sg, float(int32_t(d13) - kCenter), fmaf(mg, s_lo_gsum[13 * kUpGroups + g], a_hi[5]));
                a_hi[6] = fmaf(sg, float(int32_t(d14) - kCenter), fmaf(mg, s_lo_gsum[14 * kUpGroups + g], a_hi[6]));
                a_hi[7] = fmaf(sg, float(int32_t(d15) - kCenter), fmaf(mg, s_lo_gsum[15 * kUpGroups + g], a_hi[7]));
                gr_asym_pin_f4(a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
            }
        }
    };

    auto accum_group128 = [&](uint4 wv, uint32_t h2_bits, int off, int g) {
        float sg, mg;
        gr_asym_unpack_h2(h2_bits, sg, mg);
        constexpr int kFirstQuad = (R >= 4) ? 4 : R;
        {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            accum_word_quad(wv.x, buf.s_lo + off + 0,  kFirstQuad, d0, d1, d2, d3);
            accum_word_quad(wv.y, buf.s_lo + off + 8,  kFirstQuad, d0, d1, d2, d3);
            accum_word_quad(wv.z, buf.s_lo + off + 16, kFirstQuad, d0, d1, d2, d3);
            accum_word_quad(wv.w, buf.s_lo + off + 24, kFirstQuad, d0, d1, d2, d3);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            if constexpr (R >= 2) a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            if constexpr (R >= 4) {
                a2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
                a3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
                gr_asym_pin_f4(a0, a1, a2, a3);
            }
        }
        if constexpr (R >= 8) {
            uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
            accum_word_quad(wv.x, buf.s_lo + 4 * 64 + off + 0,  4, d4, d5, d6, d7);
            accum_word_quad(wv.y, buf.s_lo + 4 * 64 + off + 8,  4, d4, d5, d6, d7);
            accum_word_quad(wv.z, buf.s_lo + 4 * 64 + off + 16, 4, d4, d5, d6, d7);
            accum_word_quad(wv.w, buf.s_lo + 4 * 64 + off + 24, 4, d4, d5, d6, d7);
            a4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
            a5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
            a6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
            a7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
            gr_asym_pin_f4(a4, a5, a6, a7);
        }
        if constexpr (R == 16) {
            {
                uint32_t d8 = 0u, d9 = 0u, d10 = 0u, d11 = 0u;
                accum_word_quad(wv.x, buf.s_lo + 8 * 64 + off + 0,  4, d8, d9, d10, d11);
                accum_word_quad(wv.y, buf.s_lo + 8 * 64 + off + 8,  4, d8, d9, d10, d11);
                accum_word_quad(wv.z, buf.s_lo + 8 * 64 + off + 16, 4, d8, d9, d10, d11);
                accum_word_quad(wv.w, buf.s_lo + 8 * 64 + off + 24, 4, d8, d9, d10, d11);
                a_hi[0] = fmaf(sg, float(int32_t(d8)  - kCenter), fmaf(mg, s_lo_gsum[8  * kUpGroups + g], a_hi[0]));
                a_hi[1] = fmaf(sg, float(int32_t(d9)  - kCenter), fmaf(mg, s_lo_gsum[9  * kUpGroups + g], a_hi[1]));
                a_hi[2] = fmaf(sg, float(int32_t(d10) - kCenter), fmaf(mg, s_lo_gsum[10 * kUpGroups + g], a_hi[2]));
                a_hi[3] = fmaf(sg, float(int32_t(d11) - kCenter), fmaf(mg, s_lo_gsum[11 * kUpGroups + g], a_hi[3]));
                gr_asym_pin_f4(a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
            }
            {
                uint32_t d12 = 0u, d13 = 0u, d14 = 0u, d15 = 0u;
                accum_word_quad(wv.x, buf.s_lo + 12 * 64 + off + 0,  4, d12, d13, d14, d15);
                accum_word_quad(wv.y, buf.s_lo + 12 * 64 + off + 8,  4, d12, d13, d14, d15);
                accum_word_quad(wv.z, buf.s_lo + 12 * 64 + off + 16, 4, d12, d13, d14, d15);
                accum_word_quad(wv.w, buf.s_lo + 12 * 64 + off + 24, 4, d12, d13, d14, d15);
                a_hi[4] = fmaf(sg, float(int32_t(d12) - kCenter), fmaf(mg, s_lo_gsum[12 * kUpGroups + g], a_hi[4]));
                a_hi[5] = fmaf(sg, float(int32_t(d13) - kCenter), fmaf(mg, s_lo_gsum[13 * kUpGroups + g], a_hi[5]));
                a_hi[6] = fmaf(sg, float(int32_t(d14) - kCenter), fmaf(mg, s_lo_gsum[14 * kUpGroups + g], a_hi[6]));
                a_hi[7] = fmaf(sg, float(int32_t(d15) - kCenter), fmaf(mg, s_lo_gsum[15 * kUpGroups + g], a_hi[7]));
                gr_asym_pin_f4(a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
            }
        }
    };

    const int k128 = hc_lr >> 7; // 2 (standard hc_lr=256) or 1 (hc_lr=128)
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R10-B3 (HIP-only): Unified rolled k128 loop + pin_u4/pin_f4 stops LLVM from hoisting
    // 64+ simultaneous ds_read_b32 operands (drops <128,16> VGPR from 148/72 -> <= 64, 0 spill!).
    const size_t m_idx1 = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(row16);
#pragma unroll 1
    for (int t = 0; t < k128; ++t) {
        const uint4 wt = wp[size_t(t) * 256u];
        if constexpr (G == 64) {
            const uint2 mt = (k128 == 2)
                ? reinterpret_cast<const uint2*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                : reinterpret_cast<const uint2*>(w_up_meta)[m_idx1];
            accum_group64(wt.x, wt.y, mt.x, t * 32 + 0 + k4, t * 2 + 0);
            accum_group64(wt.z, wt.w, mt.y, t * 32 + 16 + k4, t * 2 + 1);
        } else {
            const uint32_t mt = (k128 == 2)
                ? reinterpret_cast<const uint32_t*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                : reinterpret_cast<const uint32_t*>(w_up_meta)[m_idx1];
            accum_group128(wt, mt, t * 32 + k4, t);
        }
    }
#else
    if (k128 == 2) {
        if constexpr (G == 64) {
            const uint4 m4 = reinterpret_cast<const uint4*>(w_up_meta)[mr];
            {
                const uint4 w0 = wp[0];
                accum_group64(w0.x, w0.y, m4.x, 0 + k4, 0);
                accum_group64(w0.z, w0.w, m4.y, 16 + k4, 1);
            }
            {
                const uint4 w1 = wp[256];
                accum_group64(w1.x, w1.y, m4.z, 32 + k4, 2);
                accum_group64(w1.z, w1.w, m4.w, 48 + k4, 3);
            }
        } else {
            const uint2 m2 = reinterpret_cast<const uint2*>(w_up_meta)[mr];
            accum_group128(wp[0],   m2.x, 0 + k4, 0);
            accum_group128(wp[256], m2.y, 32 + k4, 1);
        }
    } else if (k128 == 1) {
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
#endif

    __syncthreads(); // WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    if constexpr (R >= 8) {
        gr_asym_reduce4_f_pair_smem(a0, a1, buf.s_red);
        gr_asym_reduce4_f_pair_smem(a2, a3, buf.s_red);
        gr_asym_reduce4_f_pair_smem(a4, a5, buf.s_red);
        gr_asym_reduce4_f_pair_smem(a6, a7, buf.s_red);
        if constexpr (R == 16) {
            gr_asym_reduce4_f_pair_smem(a_hi[0], a_hi[1], buf.s_red);
            gr_asym_reduce4_f_pair_smem(a_hi[2], a_hi[3], buf.s_red);
            gr_asym_reduce4_f_pair_smem(a_hi[4], a_hi[5], buf.s_red);
            gr_asym_reduce4_f_pair_smem(a_hi[6], a_hi[7], buf.s_red);
        }
    } else {
        gr_asym_reduce4_f_smem(a0, buf.s_red);
        if constexpr (R >= 2) gr_asym_reduce4_f_smem(a1, buf.s_red);
        if constexpr (R >= 4) {
            gr_asym_reduce4_f_smem(a2, buf.s_red);
            gr_asym_reduce4_f_smem(a3, buf.s_red);
        }
    }
    if (k4 == 0) {
        const float b_u4 = w_up_bias[mr];
        auto store_sig = [&](int r, float acc) {
            if (r >= rows) return;
            const float gate = (acc - b_u4) * s_lo_sc[r];
            buf.s_mix[(r * 4 + c) * 16 + row16] = gr_asym_sigmoidf(gate);
        };
        store_sig(0, a0);
        if constexpr (R >= 2) store_sig(1, a1);
        if constexpr (R >= 4) { store_sig(2, a2); store_sig(3, a3); }
        if constexpr (R >= 8) {
            store_sig(4, a4); store_sig(5, a5);
            store_sig(6, a6); store_sig(7, a7);
        }
        if constexpr (R == 16) {
            store_sig(8,  a_hi[0]); store_sig(9,  a_hi[1]);
            store_sig(10, a_hi[2]); store_sig(11, a_hi[3]);
            store_sig(12, a_hi[4]); store_sig(13, a_hi[5]);
            store_sig(14, a_hi[6]); store_sig(15, a_hi[7]);
        }
    }
    __syncthreads();
    // Parallel coalesced 16-lane-contiguous epilogue across all R rows (zero serial row loop!)
    if (tid < R * 16) {
        const int r = tid >> 4;
        const int col16 = tid & 15;
        if (r < rows) {
            const int dd = b16 * 16 + col16;
            const float* gx_r = gr_xn + size_t(r) * 8192u + size_t(dd);
            const float* sm_r = &buf.s_mix[r * 64 + col16];
            const float mh01 = fmaf(gx_r[2048u], sm_r[16], fmaf(gx_r[0u],    sm_r[0],  0.0f));
            const float mh23 = fmaf(gx_r[6144u], sm_r[48], fmaf(gx_r[4096u], sm_r[32], 0.0f));
            out_mixed[size_t(r) * 2048u + size_t(dd)] = (mh01 + mh23) * 0.25f;
        }
    }
}

// ============================================================================
// Kernel 4b (Wave R13-C + X64 D1-A, MUSA 0-shfl & HIP): 128-CTA Single-Pass w_up with Inline Finish + Lo-Quant
// Eliminates standalone imma_gr_finish_lo_quant_s8_kernel launch (80 launches/step)
// while reading w_up strictly 1x across rows in [5..16] (grid = 128u, block = 256).
// Only CTA b16 == 0 writes optional out_inj / gr_lo so CTAs 1..127 never race-write.
// LDS (G=64, R=16, UPDATE_R=true): 4096 + 64 + 256 + 256 + 32 + 32 + 256 = 4,992 B (<= 6,144 B).
// O-12 (0-shfl SMEM finish_up): R=2 G=128 SMEM=2,104 B <= 3,072 B, target <= 48 VGPR (4-Cluster).
// ============================================================================
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel(
    const float* __restrict__ partials,
    float down_out_scale, int part_stride,
    float* __restrict__ gr_lo,
    float* __restrict__ out_inj,
    bool fused_inj,
    const uint4* __restrict__ w_up,
    const void* __restrict__ w_up_meta,
    const float* __restrict__ w_up_bias,
    const float* __restrict__ gr_xn,
    float* __restrict__ out_mixed,
    float* __restrict__ r_io,
    const float* __restrict__ prev_ao,
    const float* __restrict__ prev_inj,
    float up_out_scale, int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    constexpr int kUpGroups = 256 / G; // 4 (G=64) or 2 (G=128)
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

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
        float s_red[512];
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    __shared__ float s_gw[UPDATE_R ? (R * 4) : 1];

    // Phase 1: Wave32 1-wave-per-row 0-barrier inline 4-stream partial reduce + optional
    // out_inj/gr_lo (b16==0 only) + SiLU + Wave32 unsigned-offset lo-quant directly into SMEM.
    // Up to 8 waves process rows in parallel (R in {2,4,8}: 1 pass; R=16: 2 passes) with 0 intra-phase
    // __syncthreads(), 0 extra scratch LDS, and coalesced 128-bit float4 loads.
    {
        const int wave = tid >> 5;   // 0..7 (wave-uniform row index r = pass * 8 + wave)
        const int lane = tid & 31;   // 0..31 (each lane owns 8 contiguous cols [8*lane .. 8*lane+7])
        const int col0 = lane * 8;
        const size_t ps = size_t(part_stride);
        const bool vec4_ok = ((reinterpret_cast<uintptr_t>(partials) & 15u) == 0u) && ((part_stride & 3) == 0);
        constexpr int kPasses = (R + 7) >> 3;
#if !(defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__))
        float* const s_red_f = buf.s_red + wave * 32;
        int* const s_red_i = reinterpret_cast<int*>(buf.s_red) + wave * 32;
        // Keep packed s_lo words in registers until all passes finish reusing buf.s_red (0 extra SMEM).
        uint32_t keep_w0[kPasses];
        uint32_t keep_w1[kPasses];
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            keep_w0[pass] = 0x80808080u;
            keep_w1[pass] = 0x80808080u;
        }
#endif
#pragma unroll 1
        for (int pass = 0; pass < kPasses; ++pass) {
            const int r = pass * 8 + wave;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            if (r < R && r < rows) {
                float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
                float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
#else
            const bool active_row = (r < R && r < rows);
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
            float am = 0.0f;
            if (active_row) {
#endif
                const float* pbase = partials + size_t(r) * 4u * ps;
                auto finish_dot = [&](int col) -> float {
                    const float sum4 = pbase[0u * ps + size_t(col)]
                                     + pbase[1u * ps + size_t(col)]
                                     + pbase[2u * ps + size_t(col)]
                                     + pbase[3u * ps + size_t(col)];
                    return sum4 * down_out_scale;
                };
                if (b16 == 0 && fused_inj && out_inj && lane < 4) {
                    out_inj[size_t(r) * 4u + size_t(lane)] = finish_dot(hc_lr + lane);
                }
                if (col0 + 7 < hc_lr) {
                    float4 s0, s1;
                    if (vec4_ok) {
                        const size_t ps4 = ps >> 2;
                        const float4* p4 = reinterpret_cast<const float4*>(pbase);
                        const float4 a0 = p4[0u * ps4 + size_t(lane * 2 + 0)];
                        const float4 a1 = p4[0u * ps4 + size_t(lane * 2 + 1)];
                        const float4 b0 = p4[1u * ps4 + size_t(lane * 2 + 0)];
                        const float4 b1 = p4[1u * ps4 + size_t(lane * 2 + 1)];
                        const float4 c0 = p4[2u * ps4 + size_t(lane * 2 + 0)];
                        const float4 c1 = p4[2u * ps4 + size_t(lane * 2 + 1)];
                        const float4 d0 = p4[3u * ps4 + size_t(lane * 2 + 0)];
                        const float4 d1 = p4[3u * ps4 + size_t(lane * 2 + 1)];
                        s0 = make_float4(((a0.x + b0.x) + c0.x) + d0.x,
                                         ((a0.y + b0.y) + c0.y) + d0.y,
                                         ((a0.z + b0.z) + c0.z) + d0.z,
                                         ((a0.w + b0.w) + c0.w) + d0.w);
                        s1 = make_float4(((a1.x + b1.x) + c1.x) + d1.x,
                                         ((a1.y + b1.y) + c1.y) + d1.y,
                                         ((a1.z + b1.z) + c1.z) + d1.z,
                                         ((a1.w + b1.w) + c1.w) + d1.w);
                    } else {
                        auto sum4_at = [&](int c_i) -> float {
                            return ((pbase[0u * ps + size_t(c_i)] + pbase[1u * ps + size_t(c_i)])
                                  + pbase[2u * ps + size_t(c_i)]) + pbase[3u * ps + size_t(c_i)];
                        };
                        s0 = make_float4(sum4_at(col0 + 0), sum4_at(col0 + 1), sum4_at(col0 + 2), sum4_at(col0 + 3));
                        s1 = make_float4(sum4_at(col0 + 4), sum4_at(col0 + 5), sum4_at(col0 + 6), sum4_at(col0 + 7));
                    }
                    y0 = gr_asym_siluf((s0.x * down_out_scale) * 0.25f);
                    y1 = gr_asym_siluf((s0.y * down_out_scale) * 0.25f);
                    y2 = gr_asym_siluf((s0.z * down_out_scale) * 0.25f);
                    y3 = gr_asym_siluf((s0.w * down_out_scale) * 0.25f);
                    y4 = gr_asym_siluf((s1.x * down_out_scale) * 0.25f);
                    y5 = gr_asym_siluf((s1.y * down_out_scale) * 0.25f);
                    y6 = gr_asym_siluf((s1.z * down_out_scale) * 0.25f);
                    y7 = gr_asym_siluf((s1.w * down_out_scale) * 0.25f);
                    if (b16 == 0 && gr_lo) {
                        const size_t go = size_t(r) * size_t(hc_lr) + size_t(col0);
                        gr_lo[go + 0u] = y0; gr_lo[go + 1u] = y1;
                        gr_lo[go + 2u] = y2; gr_lo[go + 3u] = y3;
                        gr_lo[go + 4u] = y4; gr_lo[go + 5u] = y5;
                        gr_lo[go + 6u] = y6; gr_lo[go + 7u] = y7;
                    }
                } else if (col0 < hc_lr) {
                    float ys[8] = {};
                    for (int j = 0; j < 8; ++j) {
                        if (col0 + j < hc_lr) {
                            ys[j] = gr_asym_siluf(finish_dot(col0 + j) * 0.25f);
                            if (b16 == 0 && gr_lo) {
                                gr_lo[size_t(r) * size_t(hc_lr) + size_t(col0 + j)] = ys[j];
                            }
                        }
                    }
                    y0 = ys[0]; y1 = ys[1]; y2 = ys[2]; y3 = ys[3];
                    y4 = ys[4]; y5 = ys[5]; y6 = ys[6]; y7 = ys[7];
                }
#if !defined(__MUSA_BUILD__) && (defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__))
                // Restore warp-shuffle Phase-1 reduction on HIP (drops 8 CTA barriers injected by MUSA O-12).
                float am = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                                 fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                const float lo_sc = ((am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
                const float lo_inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                int qs = 0;
                if (col0 < hc_lr && am > 0.0f) {
                    auto q1 = [&](float yv) -> int { return max(-127, min(127, __float2int_rn(yv * lo_inv))); };
                    const int q0 = q1(y0), q1v = q1(y1), q2 = q1(y2), q3 = q1(y3);
                    const int q4 = q1(y4), q5 = q1(y5), q6 = q1(y6), q7 = q1(y7);
                    buf.s_lo[r * 64 + lane * 2 + 0] = uint32_t(q0 + 128) | (uint32_t(q1v + 128) << 8)
                                                    | (uint32_t(q2 + 128) << 16) | (uint32_t(q3 + 128) << 24);
                    buf.s_lo[r * 64 + lane * 2 + 1] = uint32_t(q4 + 128) | (uint32_t(q5 + 128) << 8)
                                                    | (uint32_t(q6 + 128) << 16) | (uint32_t(q7 + 128) << 24);
                    qs = (q0 + q1v + q2 + q3) + (q4 + q5 + q6 + q7);
                } else {
                    buf.s_lo[r * 64 + lane * 2 + 0] = 0x80808080u;
                    buf.s_lo[r * 64 + lane * 2 + 1] = 0x80808080u;
                }
                qs += __shfl_xor_sync(0xffffffffu, qs, 1);
                qs += __shfl_xor_sync(0xffffffffu, qs, 2);
                qs += __shfl_xor_sync(0xffffffffu, qs, 4);
                if constexpr (G == 64) {
                    if ((lane & 7) == 0) {
                        s_lo_gsum[r * kUpGroups + (lane >> 3)] = float(qs) * 0.25f;
                    }
                } else {
                    qs += __shfl_xor_sync(0xffffffffu, qs, 8);
                    if ((lane & 15) == 0) {
                        s_lo_gsum[r * kUpGroups + (lane >> 4)] = float(qs) * 0.25f;
                    }
                }
                if (lane == 0) s_lo_sc[r] = lo_sc;
            } else if (r < R) {
                buf.s_lo[r * 64 + lane * 2 + 0] = 0x80808080u;
                buf.s_lo[r * 64 + lane * 2 + 1] = 0x80808080u;
                if (lane < kUpGroups) s_lo_gsum[r * kUpGroups + lane] = 0.0f;
                if (lane == 0) s_lo_sc[r] = 0.0f;
            }
#else
                am = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                           fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
            }
            // O-12 0-shfl SMEM tree max reduction per wave (reuses buf.s_red, 0 extra SMEM)
            s_red_f[lane] = am;
            __syncthreads();
            if (lane < 16) s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 16]);
            __syncthreads();
            if (lane < 8)  s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 8]);
            __syncthreads();
            if (lane < 4)  s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 4]);
            __syncthreads();
            if (lane < 2)  s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 2]);
            __syncthreads();
            const float am_max = fmaxf(s_red_f[0], s_red_f[1]);
            int qs = 0;
            if (active_row) {
                const float lo_sc = ((am_max > 0.0f) ? (am_max * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
                const float lo_inv = (am_max > 0.0f) ? (127.0f / am_max) : 0.0f;
                if (col0 < hc_lr && am_max > 0.0f) {
                    auto q1 = [&](float yv) -> int { return max(-127, min(127, __float2int_rn(yv * lo_inv))); };
                    const int q0 = q1(y0), q1v = q1(y1), q2 = q1(y2), q3 = q1(y3);
                    const int q4 = q1(y4), q5 = q1(y5), q6 = q1(y6), q7 = q1(y7);
                    keep_w0[pass] = uint32_t(q0 + 128) | (uint32_t(q1v + 128) << 8)
                                  | (uint32_t(q2 + 128) << 16) | (uint32_t(q3 + 128) << 24);
                    keep_w1[pass] = uint32_t(q4 + 128) | (uint32_t(q5 + 128) << 8)
                                  | (uint32_t(q6 + 128) << 16) | (uint32_t(q7 + 128) << 24);
                    qs = (q0 + q1v + q2 + q3) + (q4 + q5 + q6 + q7);
                }
                if (lane == 0) s_lo_sc[r] = lo_sc;
            } else if (r < R) {
                if (lane < kUpGroups) s_lo_gsum[r * kUpGroups + lane] = 0.0f;
                if (lane == 0) s_lo_sc[r] = 0.0f;
            }
            // Ensure all lanes finished reading am_max from s_red_f before reusing for qs.
            __syncthreads();
            s_red_i[lane] = qs;
            __syncthreads();
            if (active_row) {
                if constexpr (G == 64) {
                    if ((lane & 7) == 0) {
                        const int gsum = ((s_red_i[lane + 0] + s_red_i[lane + 1])
                                        + (s_red_i[lane + 2] + s_red_i[lane + 3]))
                                       + ((s_red_i[lane + 4] + s_red_i[lane + 5])
                                        + (s_red_i[lane + 6] + s_red_i[lane + 7]));
                        s_lo_gsum[r * kUpGroups + (lane >> 3)] = float(gsum) * 0.25f;
                    }
                } else {
                    if ((lane & 15) == 0) {
                        int gsum = 0;
#pragma unroll
                        for (int k = 0; k < 16; ++k) gsum += s_red_i[lane + k];
                        s_lo_gsum[r * kUpGroups + (lane >> 4)] = float(gsum) * 0.25f;
                    }
                }
            }
            __syncthreads();
#endif
        }
#if !(defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__))
        // All passes finished reading buf.s_red; materialize packed s_lo words.
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            const int r = pass * 8 + wave;
            if (r < R) {
                buf.s_lo[r * 64 + lane * 2 + 0] = keep_w0[pass];
                buf.s_lo[r * 64 + lane * 2 + 1] = keep_w1[pass];
            }
        }
#endif
    }

    if constexpr (UPDATE_R) {
        if (tid < R * 4) {
            const int r = tid >> 2;
            s_gw[tid] = (r < rows) ? (2.0f * gr_asym_sigmoidf(prev_inj[tid] * 0.25f)) : 0.0f;
        }
    }
    __syncthreads();

    if constexpr (UPDATE_R) {
        const int u_col = tid & 15;
        const int u_c = (tid >> 4) & 3;
        const int u_r = tid >> 6;
        const int u_d = b16 * 16 + u_col;
#pragma unroll 1
        for (int base = 0; base < R; base += 4) {
            const int rr = base + u_r;
            if (rr < R && rr < rows) {
                const float gw = s_gw[rr * 4 + u_c];
                const float ao = prev_ao[size_t(rr) * 2048u + size_t(u_d)];
                const size_t r_off = (size_t(rr) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }

    // Phase 2: 128-CTA Single-Pass Asymmetric Group-U4 Up + Gate + Mean (rolled k128 + pin_u4/f4)
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a_hi[(R == 16) ? 8 : 1] = {};

    auto accum_word_pair = [&](uint32_t ww, const uint32_t* xp_base,
                               uint32_t& d0, uint32_t& d1) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo, xp_base[0 * 64], d0);
        d1 = gr_asym_dp4a_u8(lo, xp_base[1 * 64], d1);
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi, xp_base[0 * 64 + 4], d0);
        d1 = gr_asym_dp4a_u8(hi, xp_base[1 * 64 + 4], d1);
    };

    auto accum_word_quad = [&](uint32_t ww, const uint32_t* xp_base,
                               uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo, xp_base[0 * 64], d0);
        d1 = gr_asym_dp4a_u8(lo, xp_base[1 * 64], d1);
        d2 = gr_asym_dp4a_u8(lo, xp_base[2 * 64], d2);
        d3 = gr_asym_dp4a_u8(lo, xp_base[3 * 64], d3);
        gr_asym_pin_u4(d0, d1, d2, d3);
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi, xp_base[0 * 64 + 4], d0);
        d1 = gr_asym_dp4a_u8(hi, xp_base[1 * 64 + 4], d1);
        d2 = gr_asym_dp4a_u8(hi, xp_base[2 * 64 + 4], d2);
        d3 = gr_asym_dp4a_u8(hi, xp_base[3 * 64 + 4], d3);
        gr_asym_pin_u4(d0, d1, d2, d3);
    };

    auto accum_group64 = [&](uint32_t w0, uint32_t w1, uint32_t h2_bits, int off, int g) {
        float sg, mg;
        gr_asym_unpack_h2(h2_bits, sg, mg);
        if constexpr (R == 2) {
            uint32_t d0 = 0u, d1 = 0u;
            accum_word_pair(w0, buf.s_lo + off,     d0, d1);
            accum_word_pair(w1, buf.s_lo + off + 8, d0, d1);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            gr_asym_pin_f2(a0, a1);
        } else {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            accum_word_quad(w0, buf.s_lo + off,     d0, d1, d2, d3);
            accum_word_quad(w1, buf.s_lo + off + 8, d0, d1, d2, d3);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            a2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
            a3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
            gr_asym_pin_f4(a0, a1, a2, a3);
        }
        if constexpr (R >= 8) {
            uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
            accum_word_quad(w0, buf.s_lo + 4 * 64 + off,     d4, d5, d6, d7);
            accum_word_quad(w1, buf.s_lo + 4 * 64 + off + 8, d4, d5, d6, d7);
            a4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
            a5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
            a6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
            a7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
            gr_asym_pin_f4(a4, a5, a6, a7);
        }
        if constexpr (R == 16) {
            {
                uint32_t d8 = 0u, d9 = 0u, d10 = 0u, d11 = 0u;
                accum_word_quad(w0, buf.s_lo + 8 * 64 + off,     d8, d9, d10, d11);
                accum_word_quad(w1, buf.s_lo + 8 * 64 + off + 8, d8, d9, d10, d11);
                a_hi[0] = fmaf(sg, float(int32_t(d8)  - kCenter), fmaf(mg, s_lo_gsum[8  * kUpGroups + g], a_hi[0]));
                a_hi[1] = fmaf(sg, float(int32_t(d9)  - kCenter), fmaf(mg, s_lo_gsum[9  * kUpGroups + g], a_hi[1]));
                a_hi[2] = fmaf(sg, float(int32_t(d10) - kCenter), fmaf(mg, s_lo_gsum[10 * kUpGroups + g], a_hi[2]));
                a_hi[3] = fmaf(sg, float(int32_t(d11) - kCenter), fmaf(mg, s_lo_gsum[11 * kUpGroups + g], a_hi[3]));
                gr_asym_pin_f4(a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
            }
            {
                uint32_t d12 = 0u, d13 = 0u, d14 = 0u, d15 = 0u;
                accum_word_quad(w0, buf.s_lo + 12 * 64 + off,     d12, d13, d14, d15);
                accum_word_quad(w1, buf.s_lo + 12 * 64 + off + 8, d12, d13, d14, d15);
                a_hi[4] = fmaf(sg, float(int32_t(d12) - kCenter), fmaf(mg, s_lo_gsum[12 * kUpGroups + g], a_hi[4]));
                a_hi[5] = fmaf(sg, float(int32_t(d13) - kCenter), fmaf(mg, s_lo_gsum[13 * kUpGroups + g], a_hi[5]));
                a_hi[6] = fmaf(sg, float(int32_t(d14) - kCenter), fmaf(mg, s_lo_gsum[14 * kUpGroups + g], a_hi[6]));
                a_hi[7] = fmaf(sg, float(int32_t(d15) - kCenter), fmaf(mg, s_lo_gsum[15 * kUpGroups + g], a_hi[7]));
                gr_asym_pin_f4(a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
            }
        }
    };

    auto accum_group128 = [&](uint4 wv, uint32_t h2_bits, int off, int g) {
        float sg, mg;
        gr_asym_unpack_h2(h2_bits, sg, mg);
        if constexpr (R == 2) {
            uint32_t d0 = 0u, d1 = 0u;
            accum_word_pair(wv.x, buf.s_lo + off + 0,  d0, d1);
            accum_word_pair(wv.y, buf.s_lo + off + 8,  d0, d1);
            accum_word_pair(wv.z, buf.s_lo + off + 16, d0, d1);
            accum_word_pair(wv.w, buf.s_lo + off + 24, d0, d1);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            gr_asym_pin_f2(a0, a1);
        } else {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            accum_word_quad(wv.x, buf.s_lo + off + 0,  d0, d1, d2, d3);
            accum_word_quad(wv.y, buf.s_lo + off + 8,  d0, d1, d2, d3);
            accum_word_quad(wv.z, buf.s_lo + off + 16, d0, d1, d2, d3);
            accum_word_quad(wv.w, buf.s_lo + off + 24, d0, d1, d2, d3);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            a2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
            a3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
            gr_asym_pin_f4(a0, a1, a2, a3);
        }
        if constexpr (R >= 8) {
            uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
            accum_word_quad(wv.x, buf.s_lo + 4 * 64 + off + 0,  d4, d5, d6, d7);
            accum_word_quad(wv.y, buf.s_lo + 4 * 64 + off + 8,  d4, d5, d6, d7);
            accum_word_quad(wv.z, buf.s_lo + 4 * 64 + off + 16, d4, d5, d6, d7);
            accum_word_quad(wv.w, buf.s_lo + 4 * 64 + off + 24, d4, d5, d6, d7);
            a4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
            a5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
            a6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
            a7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
            gr_asym_pin_f4(a4, a5, a6, a7);
        }
        if constexpr (R == 16) {
            {
                uint32_t d8 = 0u, d9 = 0u, d10 = 0u, d11 = 0u;
                accum_word_quad(wv.x, buf.s_lo + 8 * 64 + off + 0,  d8, d9, d10, d11);
                accum_word_quad(wv.y, buf.s_lo + 8 * 64 + off + 8,  d8, d9, d10, d11);
                accum_word_quad(wv.z, buf.s_lo + 8 * 64 + off + 16, d8, d9, d10, d11);
                accum_word_quad(wv.w, buf.s_lo + 8 * 64 + off + 24, d8, d9, d10, d11);
                a_hi[0] = fmaf(sg, float(int32_t(d8)  - kCenter), fmaf(mg, s_lo_gsum[8  * kUpGroups + g], a_hi[0]));
                a_hi[1] = fmaf(sg, float(int32_t(d9)  - kCenter), fmaf(mg, s_lo_gsum[9  * kUpGroups + g], a_hi[1]));
                a_hi[2] = fmaf(sg, float(int32_t(d10) - kCenter), fmaf(mg, s_lo_gsum[10 * kUpGroups + g], a_hi[2]));
                a_hi[3] = fmaf(sg, float(int32_t(d11) - kCenter), fmaf(mg, s_lo_gsum[11 * kUpGroups + g], a_hi[3]));
                gr_asym_pin_f4(a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
            }
            {
                uint32_t d12 = 0u, d13 = 0u, d14 = 0u, d15 = 0u;
                accum_word_quad(wv.x, buf.s_lo + 12 * 64 + off + 0,  d12, d13, d14, d15);
                accum_word_quad(wv.y, buf.s_lo + 12 * 64 + off + 8,  d12, d13, d14, d15);
                accum_word_quad(wv.z, buf.s_lo + 12 * 64 + off + 16, d12, d13, d14, d15);
                accum_word_quad(wv.w, buf.s_lo + 12 * 64 + off + 24, d12, d13, d14, d15);
                a_hi[4] = fmaf(sg, float(int32_t(d12) - kCenter), fmaf(mg, s_lo_gsum[12 * kUpGroups + g], a_hi[4]));
                a_hi[5] = fmaf(sg, float(int32_t(d13) - kCenter), fmaf(mg, s_lo_gsum[13 * kUpGroups + g], a_hi[5]));
                a_hi[6] = fmaf(sg, float(int32_t(d14) - kCenter), fmaf(mg, s_lo_gsum[14 * kUpGroups + g], a_hi[6]));
                a_hi[7] = fmaf(sg, float(int32_t(d15) - kCenter), fmaf(mg, s_lo_gsum[15 * kUpGroups + g], a_hi[7]));
                gr_asym_pin_f4(a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
            }
        }
    };

    const int k128 = hc_lr >> 7; // 2 (standard hc_lr=256) or 1 (hc_lr=128)
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
    const size_t m_idx1 = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(row16);
#pragma unroll 1
    for (int t = 0; t < k128; ++t) {
        const uint4 wt = wp[size_t(t) * 256u];
        if constexpr (G == 64) {
            const uint2 mt = (k128 == 2)
                ? reinterpret_cast<const uint2*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                : reinterpret_cast<const uint2*>(w_up_meta)[m_idx1];
            accum_group64(wt.x, wt.y, mt.x, t * 32 + 0 + k4, t * 2 + 0);
            accum_group64(wt.z, wt.w, mt.y, t * 32 + 16 + k4, t * 2 + 1);
        } else {
            const uint32_t mt = (k128 == 2)
                ? reinterpret_cast<const uint32_t*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                : reinterpret_cast<const uint32_t*>(w_up_meta)[m_idx1];
            accum_group128(wt, mt, t * 32 + k4, t);
        }
    }

    __syncthreads(); // Convergent WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    gr_asym_reduce4_f_pair_smem(a0, a1, buf.s_red);
    if constexpr (R >= 4) gr_asym_reduce4_f_pair_smem(a2, a3, buf.s_red);
    if constexpr (R >= 8) {
        gr_asym_reduce4_f_pair_smem(a4, a5, buf.s_red);
        gr_asym_reduce4_f_pair_smem(a6, a7, buf.s_red);
    }
    if constexpr (R == 16) {
        gr_asym_reduce4_f_pair_smem(a_hi[0], a_hi[1], buf.s_red);
        gr_asym_reduce4_f_pair_smem(a_hi[2], a_hi[3], buf.s_red);
        gr_asym_reduce4_f_pair_smem(a_hi[4], a_hi[5], buf.s_red);
        gr_asym_reduce4_f_pair_smem(a_hi[6], a_hi[7], buf.s_red);
    }
    if (k4 == 0) {
        const float b_u4 = w_up_bias[mr];
        auto store_sig = [&](int r, float acc) {
            if (r >= rows) return;
            const float gate = (acc - b_u4) * s_lo_sc[r];
            buf.s_mix[(r * 4 + c) * 16 + row16] = gr_asym_sigmoidf(gate);
        };
        store_sig(0, a0); store_sig(1, a1);
        if constexpr (R >= 4) { store_sig(2, a2); store_sig(3, a3); }
        if constexpr (R >= 8) {
            store_sig(4, a4); store_sig(5, a5); store_sig(6, a6); store_sig(7, a7);
        }
        if constexpr (R == 16) {
            store_sig(8,  a_hi[0]); store_sig(9,  a_hi[1]);
            store_sig(10, a_hi[2]); store_sig(11, a_hi[3]);
            store_sig(12, a_hi[4]); store_sig(13, a_hi[5]);
            store_sig(14, a_hi[6]); store_sig(15, a_hi[7]);
        }
    }
    __syncthreads();
    if (tid < R * 16) {
        const int r = tid >> 4;
        const int col16 = tid & 15;
        if (r < rows) {
            const int dd = b16 * 16 + col16;
            const float* gx_r = gr_xn + size_t(r) * 8192u + size_t(dd);
            const float* sm_r = &buf.s_mix[r * 64 + col16];
            const float mh01 = fmaf(gx_r[2048u], sm_r[16], fmaf(gx_r[0u],    sm_r[0],  0.0f));
            const float mh23 = fmaf(gx_r[6144u], sm_r[48], fmaf(gx_r[4096u], sm_r[32], 0.0f));
            out_mixed[size_t(r) * 2048u + size_t(dd)] = (mh01 + mh23) * 0.25f;
        }
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// ============================================================================
// Kernel 4c (Wave R17-D, HIP-only): 64-CTA Single-Pass w_up with Inline Finish + Lo-Quant
// Processes 32 output columns per CTA (2 x 16-col sub-tiles) on grid = 64u, halving
// Phase 1 redundant partials reads & SiLU/quant work by 50% (1.07 waves on 60 CUs) while
// remaining bit-for-bit 0-ULP identical to the 128-CTA kernel.
// Uses dedicated s_lo[R*64] (read-only across both sub-tiles) + 8-row sliding s_mix[512]
// (2,048 B) -> max LDS = 6,720 B <= 8,192 B (4 CTA/CU on gfx1030).
// O-12 (0-shfl SMEM finish_up): R=2 G=128 SMEM=2,616 B <= 3,072 B, target <= 48 VGPR (4-Cluster).
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__)
#define HERD_GR_64CTA_VGPR64 __attribute__((amdgpu_num_vgpr(64)))
#else
#define HERD_GR_64CTA_VGPR64
#endif
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4) HERD_GR_64CTA_VGPR64
imma_gr_finish_up_gate_mean_u4_asym_64cta_rN_kernel(
    const float* __restrict__ partials,
    float down_out_scale, int part_stride,
    float* __restrict__ gr_lo,
    float* __restrict__ out_inj,
    bool fused_inj,
    const uint4* __restrict__ w_up,
    const void* __restrict__ w_up_meta,
    const float* __restrict__ w_up_bias,
    const float* __restrict__ gr_xn,
    float* __restrict__ out_mixed,
    float* __restrict__ r_io,
    const float* __restrict__ prev_ao,
    const float* __restrict__ prev_inj,
    float up_out_scale, int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 8 || R == 16);
    constexpr int kUpGroups = 256 / G; // 4 (G=64) or 2 (G=128)
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int cta = int(blockIdx.x); // 0..63
    const int tid = int(threadIdx.x);

    __shared__ uint32_t s_lo[R * 64];
    __shared__ float s_mix[512]; // 8-row sliding gate buffer (2,048 B); also host fallback reduce4 scratch
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    __shared__ float s_gw[UPDATE_R ? (R * 4) : 1];

    // Phase 1: Executed strictly once per CTA (64 CTAs total instead of 128).
    // Only CTA 0 writes optional out_inj / gr_lo so CTAs 1..63 never race-write.
    {
        const int wave = tid >> 5;   // 0..7
        const int lane = tid & 31;   // 0..31
        const int col0 = lane * 8;
        const size_t ps = size_t(part_stride);
        const bool vec4_ok = ((reinterpret_cast<uintptr_t>(partials) & 15u) == 0u) && ((part_stride & 3) == 0);
        constexpr int kPasses = R >> 3;
        float* const s_red_f = s_mix + wave * 32;
        int* const s_red_i = reinterpret_cast<int*>(s_mix) + wave * 32;
#pragma unroll 1
        for (int pass = 0; pass < kPasses; ++pass) {
            const int r = pass * 8 + wave;
            const bool active_row = (r < rows);
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
            float am = 0.0f;
            if (active_row) {
                const float* pbase = partials + size_t(r) * 4u * ps;
                auto finish_dot = [&](int col) -> float {
                    const float sum4 = pbase[0u * ps + size_t(col)]
                                     + pbase[1u * ps + size_t(col)]
                                     + pbase[2u * ps + size_t(col)]
                                     + pbase[3u * ps + size_t(col)];
                    return sum4 * down_out_scale;
                };
                if (cta == 0 && fused_inj && out_inj && lane < 4) {
                    out_inj[size_t(r) * 4u + size_t(lane)] = finish_dot(hc_lr + lane);
                }
                if (col0 + 7 < hc_lr) {
                    float4 s0, s1;
                    if (vec4_ok) {
                        const size_t ps4 = ps >> 2;
                        const float4* p4 = reinterpret_cast<const float4*>(pbase);
                        const float4 a0 = p4[0u * ps4 + size_t(lane * 2 + 0)];
                        const float4 a1 = p4[0u * ps4 + size_t(lane * 2 + 1)];
                        const float4 b0 = p4[1u * ps4 + size_t(lane * 2 + 0)];
                        const float4 b1 = p4[1u * ps4 + size_t(lane * 2 + 1)];
                        const float4 c0 = p4[2u * ps4 + size_t(lane * 2 + 0)];
                        const float4 c1 = p4[2u * ps4 + size_t(lane * 2 + 1)];
                        const float4 d0 = p4[3u * ps4 + size_t(lane * 2 + 0)];
                        const float4 d1 = p4[3u * ps4 + size_t(lane * 2 + 1)];
                        s0 = make_float4(((a0.x + b0.x) + c0.x) + d0.x,
                                         ((a0.y + b0.y) + c0.y) + d0.y,
                                         ((a0.z + b0.z) + c0.z) + d0.z,
                                         ((a0.w + b0.w) + c0.w) + d0.w);
                        s1 = make_float4(((a1.x + b1.x) + c1.x) + d1.x,
                                         ((a1.y + b1.y) + c1.y) + d1.y,
                                         ((a1.z + b1.z) + c1.z) + d1.z,
                                         ((a1.w + b1.w) + c1.w) + d1.w);
                    } else {
                        auto sum4_at = [&](int c_i) -> float {
                            return ((pbase[0u * ps + size_t(c_i)] + pbase[1u * ps + size_t(c_i)])
                                  + pbase[2u * ps + size_t(c_i)]) + pbase[3u * ps + size_t(c_i)];
                        };
                        s0 = make_float4(sum4_at(col0 + 0), sum4_at(col0 + 1), sum4_at(col0 + 2), sum4_at(col0 + 3));
                        s1 = make_float4(sum4_at(col0 + 4), sum4_at(col0 + 5), sum4_at(col0 + 6), sum4_at(col0 + 7));
                    }
                    y0 = gr_asym_siluf((s0.x * down_out_scale) * 0.25f);
                    y1 = gr_asym_siluf((s0.y * down_out_scale) * 0.25f);
                    y2 = gr_asym_siluf((s0.z * down_out_scale) * 0.25f);
                    y3 = gr_asym_siluf((s0.w * down_out_scale) * 0.25f);
                    y4 = gr_asym_siluf((s1.x * down_out_scale) * 0.25f);
                    y5 = gr_asym_siluf((s1.y * down_out_scale) * 0.25f);
                    y6 = gr_asym_siluf((s1.z * down_out_scale) * 0.25f);
                    y7 = gr_asym_siluf((s1.w * down_out_scale) * 0.25f);
                    if (cta == 0 && gr_lo) {
                        const size_t go = size_t(r) * size_t(hc_lr) + size_t(col0);
                        gr_lo[go + 0u] = y0; gr_lo[go + 1u] = y1;
                        gr_lo[go + 2u] = y2; gr_lo[go + 3u] = y3;
                        gr_lo[go + 4u] = y4; gr_lo[go + 5u] = y5;
                        gr_lo[go + 6u] = y6; gr_lo[go + 7u] = y7;
                    }
                } else if (col0 < hc_lr) {
                    float ys[8] = {};
                    for (int j = 0; j < 8; ++j) {
                        if (col0 + j < hc_lr) {
                            ys[j] = gr_asym_siluf(finish_dot(col0 + j) * 0.25f);
                            if (cta == 0 && gr_lo) {
                                gr_lo[size_t(r) * size_t(hc_lr) + size_t(col0 + j)] = ys[j];
                            }
                        }
                    }
                    y0 = ys[0]; y1 = ys[1]; y2 = ys[2]; y3 = ys[3];
                    y4 = ys[4]; y5 = ys[5]; y6 = ys[6]; y7 = ys[7];
                }
                am = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                           fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
            }
            // O-12 0-shfl SMEM tree max reduction per wave (reuses idle Phase 1 s_mix, 0 extra SMEM)
            s_red_f[lane] = am;
            __syncthreads();
            if (lane < 16) s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 16]);
            __syncthreads();
            if (lane < 8)  s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 8]);
            __syncthreads();
            if (lane < 4)  s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 4]);
            __syncthreads();
            if (lane < 2)  s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 2]);
            __syncthreads();
            const float am_max = fmaxf(s_red_f[0], s_red_f[1]);
            int qs = 0;
            if (active_row) {
                const float lo_sc = ((am_max > 0.0f) ? (am_max * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
                const float lo_inv = (am_max > 0.0f) ? (127.0f / am_max) : 0.0f;
                if (col0 < hc_lr && am_max > 0.0f) {
                    auto q1 = [&](float yv) -> int { return max(-127, min(127, __float2int_rn(yv * lo_inv))); };
                    const int q0 = q1(y0), q1v = q1(y1), q2 = q1(y2), q3 = q1(y3);
                    const int q4 = q1(y4), q5 = q1(y5), q6 = q1(y6), q7 = q1(y7);
                    const uint32_t w0 = uint32_t(q0 + 128) | (uint32_t(q1v + 128) << 8)
                                      | (uint32_t(q2 + 128) << 16) | (uint32_t(q3 + 128) << 24);
                    const uint32_t w1 = uint32_t(q4 + 128) | (uint32_t(q5 + 128) << 8)
                                      | (uint32_t(q6 + 128) << 16) | (uint32_t(q7 + 128) << 24);
                    s_lo[r * 64 + lane * 2 + 0] = w0;
                    s_lo[r * 64 + lane * 2 + 1] = w1;
                    qs = (q0 + q1v + q2 + q3) + (q4 + q5 + q6 + q7);
                } else {
                    s_lo[r * 64 + lane * 2 + 0] = 0x80808080u;
                    s_lo[r * 64 + lane * 2 + 1] = 0x80808080u;
                }
                if (lane == 0) s_lo_sc[r] = lo_sc;
            } else {
                s_lo[r * 64 + lane * 2 + 0] = 0x80808080u;
                s_lo[r * 64 + lane * 2 + 1] = 0x80808080u;
                if (lane < kUpGroups) s_lo_gsum[r * kUpGroups + lane] = 0.0f;
                if (lane == 0) s_lo_sc[r] = 0.0f;
            }
            // Ensure all lanes finished reading am_max from s_red_f before reusing for qs.
            __syncthreads();
            s_red_i[lane] = qs;
            __syncthreads();
            if (active_row) {
                if constexpr (G == 64) {
                    if ((lane & 7) == 0) {
                        const int gsum = ((s_red_i[lane + 0] + s_red_i[lane + 1])
                                        + (s_red_i[lane + 2] + s_red_i[lane + 3]))
                                       + ((s_red_i[lane + 4] + s_red_i[lane + 5])
                                        + (s_red_i[lane + 6] + s_red_i[lane + 7]));
                        s_lo_gsum[r * kUpGroups + (lane >> 3)] = float(gsum) * 0.25f;
                    }
                } else {
                    if ((lane & 15) == 0) {
                        int gsum = 0;
#pragma unroll
                        for (int k = 0; k < 16; ++k) gsum += s_red_i[lane + k];
                        s_lo_gsum[r * kUpGroups + (lane >> 4)] = float(gsum) * 0.25f;
                    }
                }
            }
            __syncthreads();
        }
    }

    if constexpr (UPDATE_R) {
        if (tid < R * 4) {
            const int r = tid >> 2;
            s_gw[tid] = (r < rows) ? (2.0f * gr_asym_sigmoidf(prev_inj[tid] * 0.25f)) : 0.0f;
        }
    }
    __syncthreads();

    if constexpr (UPDATE_R) {
        const int u_col = tid & 15;
        const int u_c = (tid >> 4) & 3;
        const int u_r = tid >> 6;
#pragma unroll 1
        for (int sub_u = 0; sub_u < 2; ++sub_u) {
            const int u_d = (cta * 2 + sub_u) * 16 + u_col;
#pragma unroll 1
            for (int base = 0; base < R; base += 4) {
                const int rr = base + u_r;
                if (rr < rows) {
                    const float gw = s_gw[rr * 4 + u_c];
                    const float ao = prev_ao[size_t(rr) * 2048u + size_t(u_d)];
                    const size_t r_off = (size_t(rr) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
                    r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
                }
            }
        }
    }

    // Phase 2: 2 x 16-col sub-tiles reusing read-only s_lo[R*64] and 8-row sliding s_mix[512].
    const int k128 = hc_lr >> 7;
    const int b64 = cta >> 1; // Wave-uniform invariant across both sub-tiles
    auto sched_fence = []() {
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    };
    auto accum_word_quad = [&](uint32_t ww, const uint32_t* xp_base,
                               uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo, xp_base[0 * 64], d0);
        d1 = gr_asym_dp4a_u8(lo, xp_base[1 * 64], d1);
        d2 = gr_asym_dp4a_u8(lo, xp_base[2 * 64], d2);
        d3 = gr_asym_dp4a_u8(lo, xp_base[3 * 64], d3);
        gr_asym_pin_u4(d0, d1, d2, d3);
        sched_fence();
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi, xp_base[0 * 64 + 4], d0);
        d1 = gr_asym_dp4a_u8(hi, xp_base[1 * 64 + 4], d1);
        d2 = gr_asym_dp4a_u8(hi, xp_base[2 * 64 + 4], d2);
        d3 = gr_asym_dp4a_u8(hi, xp_base[3 * 64 + 4], d3);
        gr_asym_pin_u4(d0, d1, d2, d3);
    };

#pragma unroll 1
    for (int sub_tile = 0; sub_tile < 2; ++sub_tile) {
        const int b16 = cta * 2 + sub_tile; // 0..127 (wave-uniform)
        const int sub16 = b16 & 3;          // 0..3 (wave-uniform)
        const int c = int(threadIdx.x) >> 6;
        const int l64 = int(threadIdx.x) & 63;
        const int row16 = l64 >> 2;
        const int k4 = l64 & 3;
        const int mr = c * 2048 + b16 * 16 + row16; // 0..8191

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float a_hi[(R == 16) ? 8 : 1] = {};

        auto accum_group64 = [&](uint32_t w0, uint32_t w1, uint32_t h2_bits, int off, int g) {
            float sg, mg;
            gr_asym_unpack_h2(h2_bits, sg, mg);
            auto quad4 = [&](int r_base, float& o0, float& o1, float& o2, float& o3) {
                uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                accum_word_quad(w0, s_lo + r_base * 64 + off,     d0, d1, d2, d3);
                accum_word_quad(w1, s_lo + r_base * 64 + off + 8, d0, d1, d2, d3);
                o0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 0) * kUpGroups + g], o0));
                o1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 1) * kUpGroups + g], o1));
                o2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 2) * kUpGroups + g], o2));
                o3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 3) * kUpGroups + g], o3));
                gr_asym_pin_f4(o0, o1, o2, o3);
                sched_fence();
            };
            quad4(0, a0, a1, a2, a3);
            quad4(4, a4, a5, a6, a7);
            if constexpr (R == 16) {
                quad4(8,  a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
                quad4(12, a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
            }
        };

        auto accum_group128 = [&](uint4 wv, uint32_t h2_bits, int off, int g) {
            float sg, mg;
            gr_asym_unpack_h2(h2_bits, sg, mg);
            auto quad4 = [&](int r_base, float& o0, float& o1, float& o2, float& o3) {
                if (r_base > 0) gr_asym_pin_u4(wv.x, wv.y, wv.z, wv.w);
                uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                accum_word_quad(wv.x, s_lo + r_base * 64 + off + 0,  d0, d1, d2, d3);
                sched_fence();
                accum_word_quad(wv.y, s_lo + r_base * 64 + off + 8,  d0, d1, d2, d3);
                sched_fence();
                accum_word_quad(wv.z, s_lo + r_base * 64 + off + 16, d0, d1, d2, d3);
                sched_fence();
                accum_word_quad(wv.w, s_lo + r_base * 64 + off + 24, d0, d1, d2, d3);
                o0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 0) * kUpGroups + g], o0));
                o1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 1) * kUpGroups + g], o1));
                o2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 2) * kUpGroups + g], o2));
                o3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[(r_base + 3) * kUpGroups + g], o3));
                gr_asym_pin_f4(o0, o1, o2, o3);
                sched_fence();
            };
            quad4(0, a0, a1, a2, a3);
            quad4(4, a4, a5, a6, a7);
            if constexpr (R == 16) {
                quad4(8,  a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
                quad4(12, a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
            }
        };

        {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(sub16 * 64 + l64);
            // (c * 32 + b64) * 64 + sub16 * 16 + row16 == c * 2048 + b16 * 16 + row16 == mr,
            // so meta index is uniformly mr * k128 + t for both hc_lr=128 (k128=1) and hc_lr=256 (k128=2).
            const size_t meta_base = size_t(mr) * size_t(k128);
#pragma unroll 1
            for (int t = 0; t < k128; ++t) {
                const uint4 wt = wp[size_t(t) * 256u];
                if constexpr (G == 64) {
                    const uint2 mt = reinterpret_cast<const uint2*>(w_up_meta)[meta_base + size_t(t)];
                    accum_group64(wt.x, wt.y, mt.x, t * 32 + 0 + k4,  t * 2 + 0);
                    accum_group64(wt.z, wt.w, mt.y, t * 32 + 16 + k4, t * 2 + 1);
                } else {
                    const uint32_t mt = reinterpret_cast<const uint32_t*>(w_up_meta)[meta_base + size_t(t)];
                    accum_group128(wt, mt, t * 32 + k4, t);
                }
            }
        }

        gr_asym_reduce4_f_pair_smem(a0, a1, s_mix);
        gr_asym_reduce4_f_pair_smem(a2, a3, s_mix);
        sched_fence();
        gr_asym_reduce4_f_pair_smem(a4, a5, s_mix);
        gr_asym_reduce4_f_pair_smem(a6, a7, s_mix);
        if constexpr (R == 16) {
            sched_fence();
            gr_asym_reduce4_f_pair_smem(a_hi[0], a_hi[1], s_mix);
            gr_asym_reduce4_f_pair_smem(a_hi[2], a_hi[3], s_mix);
            sched_fence();
            gr_asym_reduce4_f_pair_smem(a_hi[4], a_hi[5], s_mix);
            gr_asym_reduce4_f_pair_smem(a_hi[6], a_hi[7], s_mix);
        }

        // 8-row sliding writeout reusing compact s_mix[512] (2,048 B)
        auto writeout_8rows = [&](int r_base,
                                  float v0, float v1, float v2, float v3,
                                  float v4, float v5, float v6, float v7) {
            if (k4 == 0) {
                const float b_u4 = w_up_bias[mr];
                auto store_sig = [&](int ri, float acc) {
                    const int r = r_base + ri;
                    if (r >= rows) return;
                    s_mix[(ri * 4 + c) * 16 + row16] = gr_asym_sigmoidf((acc - b_u4) * s_lo_sc[r]);
                };
                store_sig(0, v0); store_sig(1, v1); store_sig(2, v2); store_sig(3, v3);
                store_sig(4, v4); store_sig(5, v5); store_sig(6, v6); store_sig(7, v7);
            }
            __syncthreads();
            if (int(threadIdx.x) < 8 * 16) {
                const int ri = int(threadIdx.x) >> 4;
                const int r = r_base + ri;
                const int col16 = int(threadIdx.x) & 15;
                if (r < rows) {
                    const int dd = b16 * 16 + col16;
                    const float* gx_r = gr_xn + size_t(r) * 8192u + size_t(dd);
                    const float* sm_r = &s_mix[ri * 64 + col16];
                    const float mh01 = fmaf(gx_r[2048u], sm_r[16], fmaf(gx_r[0u],    sm_r[0],  0.0f));
                    const float mh23 = fmaf(gx_r[6144u], sm_r[48], fmaf(gx_r[4096u], sm_r[32], 0.0f));
                    out_mixed[size_t(r) * 2048u + size_t(dd)] = (mh01 + mh23) * 0.25f;
                }
            }
        };
        writeout_8rows(0, a0, a1, a2, a3, a4, a5, a6, a7);
        if constexpr (R == 16) {
            __syncthreads(); // WAR barrier before reusing s_mix[512] for rows 8..15
            writeout_8rows(8, a_hi[0], a_hi[1], a_hi[2], a_hi[3],
                              a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
        }
        if (sub_tile == 0) {
            __syncthreads(); // WAR barrier before sub_tile == 1 reuses s_mix[512]
        }
    }
}
#endif

// ============================================================================
// Kernel 5: General Unsigned-Offset Grouped Activation Quantizer (Prefill & Dense Decode)
// Supports arbitrary n_in >= 128 (n_in % 128 == 0, including n_in == 256 and n_in == 8192)
// and arbitrary rows >= 1 with safe stride loop.
// Grid: (rows), Block: 256, __launch_bounds__(256, 4), raw SMEM = 64 B.
// ============================================================================
template <int G>
__global__ void __launch_bounds__(256, 4)
imma_quant_compact_s8_grouped_kernel(const float* __restrict__ x,
                                     uint32_t* __restrict__ dst_u32,
                                     float* __restrict__ dst_sc,
                                     float* __restrict__ dst_gsum,
                                     int32_t* __restrict__ dst_xsum,
                                     int n_in) {
    static_assert(G == 64 || G == 128);
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int n4 = n_in >> 2;
    const int n_groups = n_in / G;
    const float4* x4 = reinterpret_cast<const float4*>(x + size_t(row) * size_t(n_in));

    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ union {
        float f[256];
        int i[256];
    } s_red; // 1,024 B (total 1,088 B <= 2,500 B; reclaims 512 B implicit shfl SMEM)

    float am = 0.0f;
#pragma unroll 1
    for (int v = tid; v < n4; v += 256) {
        const float4 f = x4[v];
        const float fa = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
        am = fmaxf(am, fa);
    }
    const float amax = gr_asym_block_max_256_smem(am, s_red.f, s_wmax);
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) dst_sc[row] = sc;

    uint32_t* out_u32 = dst_u32 + size_t(row) * size_t(n4);
    float* out_gsum = dst_gsum + size_t(row) * size_t(n_groups);

    int row_xsum = 0;
#pragma unroll 1
    for (int v_base = 0; v_base < n4; v_base += 256) {
        const int v = v_base + tid;
        int q4_sum = 0;
        if (v < n4) {
            if (amax > 0.0f) {
                out_u32[v] = gr_asym_pack4_u8_from_f4(x4[v], qinv, q4_sum);
            } else {
                out_u32[v] = 0x80808080u;
            }
        }
        row_xsum += q4_sum;
        s_red.i[tid] = q4_sum;
        __syncthreads();
        if constexpr (G == 64) {
            if (tid < 16) {
                const int g = (v_base >> 4) + tid;
                if (g < n_groups) out_gsum[g] = float(gr_asym_tree16_sum_i(s_red.i + tid * 16)) * 0.25f;
            }
        } else {
            if (tid < 8) {
                const int g = (v_base >> 5) + tid;
                if (g < n_groups) out_gsum[g] = float(gr_asym_tree32_sum_i(s_red.i + tid * 32)) * 0.25f;
            }
        }
        __syncthreads(); // Convergent WAR barrier before next v_base or row_xsum reuses s_red.i
    }

    s_red.i[tid] = row_xsum;
    __syncthreads();
    if (tid < 8) s_wsum[tid] = gr_asym_tree32_sum_i(s_red.i + tid * 32);
    __syncthreads();
    if (tid == 0) {
        int tot = s_wsum[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) tot += s_wsum[i];
        dst_xsum[row] = tot;
    }
}

// Wave R9-B: Remove post-__syncthreads() read-only volatile on HIP to eliminate 24x unintended flat_load glc/dlc
// cache-bypass penalties per dense kernel while preserving exact MUSA anti-LICM __volatile__ semantics.
#if defined(__HIP_DEVICE_COMPILE__)
#define GR_ASYM_EP_REF(s) const auto& ep = (s)
#else
#define GR_ASYM_EP_REF(s) const __volatile__ auto& ep = (s)
#endif

// ============================================================================
// Kernel 6: General Asymmetric Group-U4 + U8 Tail Dense Decode / Prefill GEMM
// Grid: ((n_out + 15) / 16, (rows + R - 1) / R, 1), Block: 256, __launch_bounds__(256, 4).
// Raw SMEM: sx[512] (2048 B) + s_gsum[2048/G] (128 B / 64 B) = 2176 B / 2112 B (<= 2500 B).
// ============================================================================
template <int G, int R, bool META_ROWMAJOR>
__global__ void __launch_bounds__(256, 4)
imma_u4_asym_dense_rN_prequant_kernel(const uint4* __restrict__ w_u4,
                                      const void* __restrict__ w_meta,
                                      const uint4* __restrict__ w_tail,
                                      const float* __restrict__ w_tail_scales,
                                      const float* __restrict__ w_u4_bias,
                                      const uint32_t* __restrict__ w_tail_bias,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_sc,
                                      const float* __restrict__ x_gsum,
                                      const int32_t* __restrict__ x_xsum,
                                      float* __restrict__ y,
                                      int n_in, int n_out, int u4_rows, int tail_rows,
                                      int n_bias_segs, int rows, float out_scale) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4);

    constexpr int kChunkU32 = 512 / R;            // 512, 256, 128 uint32s per row per pass
    constexpr int kChunkElems = kChunkU32 * 4;    // 2048, 1024, 512 elems per row per pass
    constexpr int kChunkK128 = kChunkElems >> 7;  // 16, 8, 4
    constexpr int kChunkK64 = kChunkElems >> 6;   // 32, 16, 8
    constexpr int kChunkGroups = kChunkElems / G; // 32/16/8 (G=64) or 16/8/4 (G=128)
    constexpr int kTotalGsum = R * kChunkGroups;  // 32 (G=64) or 16 (G=128)
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int sub_g = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * R;
    const int tid = int(threadIdx.x);
    const int u4_sub_groups = u4_rows >> 4;
    const int n4 = n_in >> 2;
    const int n_groups = n_in / G;
    const int n_passes = (n_in + kChunkElems - 1) / kChunkElems;

    __shared__ union {
        uint32_t sx[512];
        float sf[512];
        uint32_t su[512];
        float sr_f[R][64];
        uint32_t sr_tail[R][64];
    } sm;
    __shared__ float s_gsum[kTotalGsum];
    __shared__ struct {
        uint64_t w_tail;
        uint64_t w_tail_scales;
        uint64_t w_u4_bias;
        uint64_t w_tail_bias;
        uint64_t x_sc;
        uint64_t x_xsum;
        uint64_t y;
        float out_scale;
        int n_out;
        int u4_rows;
        int tail_rows;
        int n_bias_segs;
        int rows;
        int sub_g;
        int row_base;
    } s_ep;
    if (tid == 0) {
        s_ep.w_tail = reinterpret_cast<uint64_t>(w_tail);
        s_ep.w_tail_scales = reinterpret_cast<uint64_t>(w_tail_scales);
        s_ep.w_u4_bias = reinterpret_cast<uint64_t>(w_u4_bias);
        s_ep.w_tail_bias = reinterpret_cast<uint64_t>(w_tail_bias);
        s_ep.x_sc = reinterpret_cast<uint64_t>(x_sc);
        s_ep.x_xsum = reinterpret_cast<uint64_t>(x_xsum);
        s_ep.y = reinterpret_cast<uint64_t>(y);
        s_ep.out_scale = out_scale;
        s_ep.n_out = n_out;
        s_ep.u4_rows = u4_rows;
        s_ep.tail_rows = tail_rows;
        s_ep.n_bias_segs = n_bias_segs;
        s_ep.rows = rows;
        s_ep.sub_g = sub_g;
        s_ep.row_base = row_base;
    }

    auto load_chunk = [&](int p, bool need_gsum) {
        const int u32_off = p * kChunkU32;
        if constexpr (R == 1) {
            const int i0 = u32_off + tid;
            const int i1 = u32_off + 256 + tid;
            sm.sx[tid]       = (row_base < rows && i0 < n4) ? x_u32[size_t(row_base) * size_t(n4) + size_t(i0)] : 0x80808080u;
            sm.sx[256 + tid] = (row_base < rows && i1 < n4) ? x_u32[size_t(row_base) * size_t(n4) + size_t(i1)] : 0x80808080u;
        } else if constexpr (R == 2) {
            const int i0 = u32_off + tid;
            const int r0 = row_base + 0;
            const int r1 = row_base + 1;
            sm.sx[tid]       = (r0 < rows && i0 < n4) ? x_u32[size_t(r0) * size_t(n4) + size_t(i0)] : 0x80808080u;
            sm.sx[256 + tid] = (r1 < rows && i0 < n4) ? x_u32[size_t(r1) * size_t(n4) + size_t(i0)] : 0x80808080u;
        } else {
            const int ri = tid >> 7;  // 0..1
            const int wi = tid & 127; // 0..127
            const int i0 = u32_off + wi;
            const int r0 = row_base + ri;
            const int r2 = row_base + ri + 2;
            sm.sx[ri * 128 + wi]       = (r0 < rows && i0 < n4) ? x_u32[size_t(r0) * size_t(n4) + size_t(i0)] : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (r2 < rows && i0 < n4) ? x_u32[size_t(r2) * size_t(n4) + size_t(i0)] : 0x80808080u;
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

        auto accum_word_rN = [](uint32_t ww, const uint32_t* xp0,
                                uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            d0 = gr_asym_dp4a_u8(lo, xp0[0 * kChunkU32], d0);
            if constexpr (R >= 2) d1 = gr_asym_dp4a_u8(lo, xp0[1 * kChunkU32], d1);
            if constexpr (R >= 4) {
                d2 = gr_asym_dp4a_u8(lo, xp0[2 * kChunkU32], d2);
                d3 = gr_asym_dp4a_u8(lo, xp0[3 * kChunkU32], d3);
            }
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            d0 = gr_asym_dp4a_u8(hi, xp0[0 * kChunkU32 + 4], d0);
            if constexpr (R >= 2) d1 = gr_asym_dp4a_u8(hi, xp0[1 * kChunkU32 + 4], d1);
            if constexpr (R >= 4) {
                d2 = gr_asym_dp4a_u8(hi, xp0[2 * kChunkU32 + 4], d2);
                d3 = gr_asym_dp4a_u8(hi, xp0[3 * kChunkU32 + 4], d3);
            }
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
                    float s0, z0;
                    {
                        uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                        accum_word_rN(wv.x, xp0 + 0, d0, d1, d2, d3);
                        accum_word_rN(wv.y, xp0 + 8, d0, d1, d2, d3);
                        gr_asym_unpack_h2(m2.x, s0, z0);
                        const int g0 = kt * 2;
                        facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[0 * kChunkGroups + g0], facc0));
                        if constexpr (R >= 2) facc1 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[1 * kChunkGroups + g0], facc1));
                        if constexpr (R >= 4) {
                            facc2 = fmaf(s0, float(int32_t(d2) - kCenter), fmaf(z0, s_gsum[2 * kChunkGroups + g0], facc2));
                            facc3 = fmaf(s0, float(int32_t(d3) - kCenter), fmaf(z0, s_gsum[3 * kChunkGroups + g0], facc3));
                        }
                    }
                    {
                        uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                        accum_word_rN(wv.z, xp0 + 16, d0, d1, d2, d3);
                        accum_word_rN(wv.w, xp0 + 24, d0, d1, d2, d3);
                        gr_asym_unpack_h2(m2.y, s0, z0);
                        const int g1 = kt * 2 + 1;
                        facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[0 * kChunkGroups + g1], facc0));
                        if constexpr (R >= 2) facc1 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[1 * kChunkGroups + g1], facc1));
                        if constexpr (R >= 4) {
                            facc2 = fmaf(s0, float(int32_t(d2) - kCenter), fmaf(z0, s_gsum[2 * kChunkGroups + g1], facc2));
                            facc3 = fmaf(s0, float(int32_t(d3) - kCenter), fmaf(z0, s_gsum[3 * kChunkGroups + g1], facc3));
                        }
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
                    uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                    accum_word_rN(wv.x, xp0 + 0,  d0, d1, d2, d3);
                    accum_word_rN(wv.y, xp0 + 8,  d0, d1, d2, d3);
                    accum_word_rN(wv.z, xp0 + 16, d0, d1, d2, d3);
                    accum_word_rN(wv.w, xp0 + 24, d0, d1, d2, d3);
                    float s0, z0;
                    gr_asym_unpack_h2(mb, s0, z0);
                    const int g0 = kt;
                    facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[0 * kChunkGroups + g0], facc0));
                    if constexpr (R >= 2) facc1 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[1 * kChunkGroups + g0], facc1));
                    if constexpr (R >= 4) {
                        facc2 = fmaf(s0, float(int32_t(d2) - kCenter), fmaf(z0, s_gsum[2 * kChunkGroups + g0], facc2));
                        facc3 = fmaf(s0, float(int32_t(d3) - kCenter), fmaf(z0, s_gsum[3 * kChunkGroups + g0], facc3));
                    }
                }
            }
        }

        __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.sf
        if constexpr (R == 1) {
            gr_asym_reduce4_f_smem(facc0, sm.sf);
        } else {
            gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);
            if constexpr (R >= 4) gr_asym_reduce4_f_pair_smem(facc2, facc3, sm.sf);
        }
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
            GR_ASYM_EP_REF(s_ep);
            const int ep_sg = ep.sub_g;
            const int ep_nout = ep.n_out;
            const int ep_u4 = ep.u4_rows;
            const int ep_nbs = ep.n_bias_segs;
            const int ep_rows = ep.rows;
            const int ep_rb = ep.row_base;
            const float ep_os = ep.out_scale;
            const float* ep_bias = reinterpret_cast<const float*>(static_cast<size_t>(ep.w_u4_bias));
            const float* ep_xsc = reinterpret_cast<const float*>(static_cast<size_t>(ep.x_sc));
            float* ep_y = reinterpret_cast<float*>(static_cast<size_t>(ep.y));
            const int out_col = ep_sg * 16 + tid;
            if (out_col < ep_nout) {
                float b_u4 = ep_bias[out_col];
                if (ep_nbs == 4) {
                    b_u4 += ep_bias[size_t(ep_u4) + size_t(out_col)]
                          + ep_bias[2u * size_t(ep_u4) + size_t(out_col)]
                          + ep_bias[3u * size_t(ep_u4) + size_t(out_col)];
                }
#pragma unroll
                for (int ri = 0; ri < R; ++ri) {
                    const int r_act = ep_rb + ri;
                    if (r_act < ep_rows) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid]
                                          + sm.sr_f[ri][32 + tid] + sm.sr_f[ri][48 + tid];
                        ep_y[size_t(r_act) * size_t(ep_nout) + size_t(out_col)] =
                            (dot_f - b_u4) * (ep_xsc[r_act] * ep_os);
                    }
                }
            }
        }
    } else {
        // CTA-uniform U8 tail branch (handles arbitrary tail_rows in 4-row sub-batches)
        __syncthreads();
        GR_ASYM_EP_REF(s_ep);
        const uint4* const wt_ptr = reinterpret_cast<const uint4*>(static_cast<size_t>(ep.w_tail));
        const int t_rows = ep.tail_rows;
        const int tail_base = (ep.sub_g - u4_sub_groups) * 16;
        const int tail_cnt = min(16, max(0, t_rows - tail_base));
        const int k64 = n_in >> 6;
        const int k_sub16 = tid >> 4; // 0..15
        const int tr4 = (tid >> 2) & 3;
        const int k4 = tid & 3;

#pragma unroll 1
        for (int tb = 0; tb < tail_cnt; tb += 4) {
            const int tr_abs = tail_base + tb + tr4;
            const bool active = (tb + tr4 < tail_cnt);
            uint32_t acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;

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
                            wt_ptr[(size_t(kt_glob) * size_t(t_rows) + size_t(tr_abs)) * 4u + size_t(k4)];
                        const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                        gr_asym_dp_u8_u4(wv, xp0 + 0 * kChunkU32, acc0);
                        if constexpr (R >= 2) gr_asym_dp_u8_u4(wv, xp0 + 1 * kChunkU32, acc1);
                        if constexpr (R >= 4) {
                            gr_asym_dp_u8_u4(wv, xp0 + 2 * kChunkU32, acc2);
                            gr_asym_dp_u8_u4(wv, xp0 + 3 * kChunkU32, acc3);
                        }
                    }
                }
            }
            __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.su
            if constexpr (R == 1) {
                gr_asym_reduce4_u_smem(acc0, sm.su);
            } else {
                gr_asym_reduce4_u_pair_smem(acc0, acc1, sm.su);
                if constexpr (R >= 4) gr_asym_reduce4_u_pair_smem(acc2, acc3, sm.su);
            }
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
                const int ep_nout = ep.n_out;
                const int ep_u4 = ep.u4_rows;
                const int ep_nbs = ep.n_bias_segs;
                const int ep_rows = ep.rows;
                const int ep_rb = ep.row_base;
                const float ep_os = ep.out_scale;
                const float* ep_tsc = reinterpret_cast<const float*>(static_cast<size_t>(ep.w_tail_scales));
                const uint32_t* ep_tb = reinterpret_cast<const uint32_t*>(static_cast<size_t>(ep.w_tail_bias));
                const float* ep_xsc = reinterpret_cast<const float*>(static_cast<size_t>(ep.x_sc));
                const int32_t* ep_xsum = reinterpret_cast<const int32_t*>(static_cast<size_t>(ep.x_xsum));
                float* ep_y = reinterpret_cast<float*>(static_cast<size_t>(ep.y));
                const int tr_out = tail_base + tb + tid;
                const int out_col = ep_u4 + tr_out;
                const float tsc = ep_tsc[tr_out] * ep_os;
                uint32_t t_sum = ep_tb[tr_out];
                if (ep_nbs == 4) {
                    t_sum += ep_tb[size_t(t_rows) + size_t(tr_out)]
                           + ep_tb[2u * size_t(t_rows) + size_t(tr_out)]
                           + ep_tb[3u * size_t(t_rows) + size_t(tr_out)];
                }
#pragma unroll
                for (int ri = 0; ri < R; ++ri) {
                    const int r_act = ep_rb + ri;
                    if (r_act < ep_rows) {
                        uint32_t udot = 0u;
#pragma unroll
                        for (int s = 0; s < 16; ++s) udot += sm.sr_tail[ri][tid * 16 + s];
                        const int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(ep_xsum[r_act]) << 7));
                        ep_y[size_t(r_act) * size_t(ep_nout) + size_t(out_col)] = float(sdot) * (tsc * ep_xsc[r_act]);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Wave CDM-12B/12C: 2-Launch Full Fusion for Asymmetric Group-U4 GR (rows in {1, 2})
//   100% 1-cycle unsigned __dp4a + centered constant + offline bias subtraction.
//   Raw SMEM <= 2,344 B (ELF <= 3,072 B 4-Cluster cliff, 0 atomics, 0 __shfl_down_sync).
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
    constexpr int k128 = 64;              // 8192 / 128
    constexpr int k128_seg = 16;          // 2048 / 128
    constexpr int kHalf128 = 8;           // 1024 / 128
    constexpr int kHalfGroups = 1024 / G; // 16 (G=64) or 8 (G=128)
    constexpr int kGroupThreads = G / 4;  // 16 (G=64) or 32 (G=128)
    constexpr int kGroupShift = (G == 64) ? 4 : 5;
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    int ks = int(s_ep[2]);
    int sub_g = int(s_ep[3]);
    HERD_KEEP_REG_2(ks, sub_g);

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

        auto accum_word_2 = [](uint32_t ww, const uint32_t* xp0, uint32_t& d0, uint32_t& d1) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            d0 = gr_asym_dp4a_u8(lo, xp0[0], d0);
            d1 = gr_asym_dp4a_u8(lo, xp0[256], d1);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            d0 = gr_asym_dp4a_u8(hi, xp0[4], d0);
            d1 = gr_asym_dp4a_u8(hi, xp0[260], d1);
        };

        auto accum_tile = [&](uint4 wv, int kt) {
            const uint32_t* xp0 = sm.sx + kt * 32 + k4;
            if constexpr (G == 64) {
                const uint2 m2 = reinterpret_cast<const uint2*>(w_meta)[m_cur];
                float s0, z0;
                {
                    uint32_t d0 = 0u, d1 = 0u;
                    accum_word_2(wv.x, xp0 + 0, d0, d1);
                    accum_word_2(wv.y, xp0 + 8, d0, d1);
                    gr_asym_unpack_h2(m2.x, s0, z0);
                    const int g0 = kt * 2;
                    facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[0 * kHalfGroups + g0], facc0));
                    facc1 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[1 * kHalfGroups + g0], facc1));
                }
                asm volatile("" ::: "memory");
                {
                    uint32_t d0 = 0u, d1 = 0u;
                    accum_word_2(wv.z, xp0 + 16, d0, d1);
                    accum_word_2(wv.w, xp0 + 24, d0, d1);
                    gr_asym_unpack_h2(m2.y, s0, z0);
                    const int g1 = kt * 2 + 1;
                    facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[0 * kHalfGroups + g1], facc0));
                    facc1 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[1 * kHalfGroups + g1], facc1));
                }
            } else {
                const uint32_t mb = reinterpret_cast<const uint32_t*>(w_meta)[m_cur];
                uint32_t d0 = 0u, d1 = 0u;
                accum_word_2(wv.x, xp0 + 0,  d0, d1);
                accum_word_2(wv.y, xp0 + 8,  d0, d1);
                accum_word_2(wv.z, xp0 + 16, d0, d1);
                accum_word_2(wv.w, xp0 + 24, d0, d1);
                float s0, z0;
                gr_asym_unpack_h2(mb, s0, z0);
                const int g0 = kt;
                facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[0 * kHalfGroups + g0], facc0));
                facc1 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[1 * kHalfGroups + g0], facc1));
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

        __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.sf
        gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);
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
            HERD_KEEP_REG_2(ep_ks, ep_sub_g);
            const float xsc0 = __uint_as_float(s_ep[0]);
            const float xsc1 = __uint_as_float(s_ep[1]);
            const int col = ep_sub_g * 16 + tid;
            const float b_u4 = s_proj.w_u4_bias[size_t(ep_ks) * size_t(u4_rows) + size_t(col)];
            const float dot0 = sm.red.sr_f[0][tid] + sm.red.sr_f[0][16 + tid]
                             + sm.red.sr_f[0][32 + tid] + sm.red.sr_f[0][48 + tid];
            const float dot1 = sm.red.sr_f[1][tid] + sm.red.sr_f[1][16 + tid]
                             + sm.red.sr_f[1][32 + tid] + sm.red.sr_f[1][48 + tid];
            partials[(0u * 4u + size_t(ep_ks)) * size_t(part_stride) + size_t(col)] = (dot0 - b_u4) * xsc0;
            partials[(1u * 4u + size_t(ep_ks)) * size_t(part_stride) + size_t(col)] = (dot1 - b_u4) * xsc1;
        }
    } else {
        // CTA-uniform Branch B: Unsigned-Offset U8 Inject Tail (up to 4 rows)
        const uint4* w_tail = s_proj.w_tail;
        const float* w_tail_scales = s_proj.w_tail_scales;
        const int tail_rows = s_proj.tail_rows;
        const int kt64_beg = ks * 32;
        const int k_sub16 = tid >> 4;  // 0..15 (exact match for 16 tiles/pass!)
        const int tr = (tid >> 2) & 3; // 0..3
        const int k4 = tid & 3;

        uint32_t acc0 = 0u;
        uint32_t acc1 = 0u;
        if (tr < tail_rows) {
            const int kt_glob = kt64_beg + k_sub16;
            const uint4 wv = w_tail[(size_t(kt_glob) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
            const uint32_t* xp0 = sm.sx + k_sub16 * 16 + k4;
            gr_asym_dp_u8_u4(wv, xp0, acc0);
            gr_asym_dp_u8_u4(wv, xp0 + 256, acc1);
        }

        __syncthreads();
        sm.sx[tid] = q0_hi;
        sm.sx[256 + tid] = q1_hi;
        __syncthreads();

        if (tr < tail_rows) {
            const int kt_glob = kt64_beg + 16 + k_sub16;
            const uint4 wv = w_tail[(size_t(kt_glob) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
            const uint32_t* xp0 = sm.sx + k_sub16 * 16 + k4;
            gr_asym_dp_u8_u4(wv, xp0, acc0);
            gr_asym_dp_u8_u4(wv, xp0 + 256, acc1);
        }

        __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.su
        gr_asym_reduce4_u_pair_smem(acc0, acc1, sm.su);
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
            const uint32_t t_sum = s_proj.w_tail_bias[size_t(ep_ks) * size_t(tail_rows) + size_t(tid)];
            uint32_t udot0 = 0u;
            uint32_t udot1 = 0u;
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                udot0 += sm.red.sr_tail[0][tid * 16 + s];
                udot1 += sm.red.sr_tail[1][tid * 16 + s];
            }
            const int32_t sdot0 = int32_t(udot0 - (t_sum << 7) - (s_ep[4] << 7));
            const int32_t sdot1 = int32_t(udot1 - (t_sum << 7) - (s_ep[5] << 7));
            const size_t col = size_t(u4_rows + tid);
            partials[(0u * 4u + size_t(ep_ks)) * size_t(part_stride) + col] = float(sdot0) * (tsc * xsc0);
            partials[(1u * 4u + size_t(ep_ks)) * size_t(part_stride) + col] = float(sdot1) * (tsc * xsc1);
        }
    }
}

// Fused rows==2 norm+down: 256T, 2-deep weight prefetch, single pair of float
// accumulators plus s_park/s_proj/s_ep parking -- source-level budget is
// <= 48 VGPR (4-Cluster) with raw SMEM 2,344 B (see s_proj note below); the
// exact VGPR count is settled by post-link ELF audit, not by this comment.
template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r2_kernel(const uint4* __restrict__ w_u4,
                                          const void* __restrict__ w_meta,
                                          const uint4* __restrict__ w_tail,
                                          const float* __restrict__ w_tail_scales,
                                          const float* __restrict__ w_u4_bias,
                                          const uint32_t* __restrict__ w_tail_bias,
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
        float sf[512];    // Reduction scratch: ri loop strictly uses upper half [+256] (preserves row-0 sx[0..255])!
        uint32_t su[512];
        int si[512];
        struct {
            float sr_f[2][64];
            uint32_t sr_tail[2][64];
        } red;
    } sm; // 2,048 B (+0 B SMEM)
    __shared__ float s_gsum[2 * kHalfGroups]; // 128 B (G=64) or 64 B (G=128)
    __shared__ union {
        float wm[16];
        float wrms[16];
        float wmax[8];
        int wsum[8];
    } rbuf; // 64 B
    __shared__ uint32_t s_ep[6]; // [0..1]=xsc bits, [2]=ks, [3]=sub_g, [4..5]=xsum_s32 bits (24 B)
    __shared__ float s_gw[2];    // 8 B
    __shared__ struct {
        const uint4* w_u4;
        const void* w_meta;
        const uint4* w_tail;
        const float* w_tail_scales;
        const float* w_u4_bias;
        const uint32_t* w_tail_bias;
        float* partials;
        int u4_rows;
        int tail_rows;
        int part_stride;
    } s_proj; // 72 B -> Total raw SMEM = 2,344 B (<= 2,500 B budget, ELF <= 3,072 B)

    if (tid == 0) {
        s_proj.w_u4 = w_u4;
        s_proj.w_meta = w_meta;
        s_proj.w_tail = w_tail;
        s_proj.w_tail_scales = w_tail_scales;
        s_proj.w_u4_bias = w_u4_bias;
        s_proj.w_tail_bias = w_tail_bias;
        s_proj.partials = partials;
        s_proj.u4_rows = u4_rows;
        s_proj.tail_rows = tail_rows;
        s_proj.part_stride = part_stride;
        s_ep[2] = uint32_t(ks);
        s_ep[3] = uint32_t(sub_g);
    }
    if constexpr (DO_MOE || WRITE_PREV) {
        if (tid < 2) {
            s_gw[tid] = 2.0f * gr_asym_sigmoidf(prev_inj[size_t(tid) * 4u + size_t(ks)] * 0.25f);
        }
        __syncthreads();
    }

    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;
    float g0_hi = 0.0f, g1_hi = 0.0f;

#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        HERD_KEEP_REG_1(ri);
        const size_t stream_off = (size_t(ri) * 4u + size_t(ks)) * 2048u;
        float4 f0, f1;
        if constexpr (DO_MOE) {
            const size_t first = size_t(ri) * size_t(n_used);
            if (tid < n_used) rbuf.wm[tid] = w_moe[first + size_t(tid)];
            __syncthreads();
            const uint32_t row_off = uint32_t(ri) * 2048u;
            const float sgv = gr_asym_sigmoidf(sg[ri]);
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

        // 0-shfl RMSNorm strictly in upper half sm.sf[256..511] (never clobbers row-0 sm.sx[0..255]!)
        const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
        const float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
        sm.sf[256 + tid] = ss0;
        __syncthreads();
        if (tid < 8) rbuf.wrms[tid] = gr_asym_tree32_sum_f(sm.sf + 256 + tid * 32);
        __syncthreads();
        sm.sf[256 + tid] = ss1;
        __syncthreads();
        if (tid < 8) rbuf.wrms[8 + tid] = gr_asym_tree32_sum_f(sm.sf + 256 + tid * 32);
        __syncthreads();
        float ss_tot = rbuf.wrms[0];
#pragma unroll 5
        for (int i = 1; i < 16; ++i) ss_tot += rbuf.wrms[i];
        __syncthreads(); // WAR barrier: retire rbuf.wrms before rbuf.wmax
        const float inv = gr_asym_rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);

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
        const float amax = gr_asym_block_max_256_smem(am, sm.sf + 256, rbuf.wmax);
        __syncthreads(); // WAR barrier: retire rbuf.wmax before rbuf.wsum
        const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        int s0 = 0;
        int s1 = 0;
        uint32_t v_lo = 0x80808080u;
        uint32_t v_hi = 0x80808080u;
        if (amax > 0.0f) {
            v_lo = gr_asym_pack4_u8_from_f4(f0, qinv, s0);
            v_hi = gr_asym_pack4_u8_from_f4(f1, qinv, s1);
        }
        if (ri == 0) q0_hi = v_hi;
        else         q1_hi = v_hi;

        // 0-shfl group sums strictly in upper half sm.si[256..511] BEFORE writing sm.sx[ri*256+tid]!
        sm.si[256 + tid] = s0;
        __syncthreads();
        if constexpr (G == 64) {
            if (tid < 16) s_gsum[ri * 16 + tid] = float(gr_asym_tree16_sum_i(sm.si + 256 + tid * 16)) * 0.25f;
        } else {
            if (tid < 8) s_gsum[ri * 8 + tid] = float(gr_asym_tree32_sum_i(sm.si + 256 + tid * 32)) * 0.25f;
        }
        if (tid < 8) rbuf.wsum[tid] = gr_asym_tree32_sum_i(sm.si + 256 + tid * 32);
        __syncthreads();

        sm.si[256 + tid] = s1;
        __syncthreads();
        if constexpr (G == 64) {
            if ((tid & 15) == 0) {
                const float gh = float(gr_asym_tree16_sum_i(sm.si + 256 + tid)) * 0.25f;
                if (ri == 0) g0_hi = gh;
                else         g1_hi = gh;
            }
        } else {
            if ((tid & 31) == 0) {
                const float gh = float(gr_asym_tree32_sum_i(sm.si + 256 + tid)) * 0.25f;
                if (ri == 0) g0_hi = gh;
                else         g1_hi = gh;
            }
        }
        if (tid < 8) rbuf.wsum[tid] += gr_asym_tree32_sum_i(sm.si + 256 + tid * 32);
        __syncthreads();
        if (tid == 0) {
            int seg_tot = rbuf.wsum[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) seg_tot += rbuf.wsum[i];
            s_ep[ri] = __float_as_uint(xsc);
            s_ep[4 + ri] = uint32_t(seg_tot);
        }
        // Deferred v_lo write after upper-half sm.si[256..511] is retired!
        sm.sx[ri * 256 + tid] = v_lo;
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
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    int ks = int(s_ep[1]);
    int sub_g = int(s_ep[2]);
    HERD_KEEP_REG_2(ks, sub_g);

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
                float s0, z0;
                const uint32_t d0 = gr_asym_dp_u4_pair_u8(wv.x, wv.y, xp0);
                gr_asym_unpack_h2(m2.x, s0, z0);
                facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[kt * 2], facc0));
                const uint32_t d1 = gr_asym_dp_u4_pair_u8(wv.z, wv.w, xp0 + 16);
                gr_asym_unpack_h2(m2.y, s0, z0);
                facc0 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[kt * 2 + 1], facc0));
            } else {
                const uint32_t mb = reinterpret_cast<const uint32_t*>(w_meta)[m_cur];
                const uint32_t d0 = gr_asym_dp_u4_pair_u8(wv.x, wv.y, xp0)
                                  + gr_asym_dp_u4_pair_u8(wv.z, wv.w, xp0 + 16);
                float s0, z0;
                gr_asym_unpack_h2(mb, s0, z0);
                facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[kt], facc0));
            }
            m_cur += 256u;
            wv = wv_nxt;
        }

        __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.sf
        gr_asym_reduce4_f_smem(facc0, sm.sf);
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
            const int col = ep_sub_g * 16 + tid;
            const float b_u4 = s_proj.w_u4_bias[size_t(ep_ks) * size_t(u4_rows) + size_t(col)];
            const float dot0 = sm.red.sr_f[tid] + sm.red.sr_f[16 + tid]
                             + sm.red.sr_f[32 + tid] + sm.red.sr_f[48 + tid];
            partials[size_t(ep_ks) * size_t(part_stride) + size_t(col)] = (dot0 - b_u4) * xsc0;
        }
    } else {
        const uint4* w_tail = s_proj.w_tail;
        const float* w_tail_scales = s_proj.w_tail_scales;
        const int tail_rows = s_proj.tail_rows;
        const int kt64_beg = ks * 32;
        const int k_sub16 = tid >> 4;
        const int tr = (tid >> 2) & 3;
        const int k4 = tid & 3;

        uint32_t acc0 = 0u;
        if (tr < tail_rows) {
#pragma unroll 1
            for (int kt = k_sub16; kt < 32; kt += 16) {
                const int kt_glob = kt64_beg + kt;
                const uint4 wv = w_tail[(size_t(kt_glob) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                gr_asym_dp_u8_u4(wv, xp0, acc0);
            }
        }

        __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.su
        gr_asym_reduce4_u_smem(acc0, sm.su);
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
            const uint32_t t_sum = s_proj.w_tail_bias[size_t(ep_ks) * size_t(tail_rows) + size_t(tid)];
            uint32_t udot0 = 0u;
#pragma unroll
            for (int s = 0; s < 16; ++s) udot0 += sm.red.sr_tail[tid * 16 + s];
            const int32_t sdot0 = int32_t(udot0 - (t_sum << 7) - (s_ep[3] << 7));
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
                                          const float* __restrict__ w_u4_bias,
                                          const uint32_t* __restrict__ w_tail_bias,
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
        float sf[512];
        uint32_t su[512];
        int si[512];
        struct {
            float sr_f[64];
            uint32_t sr_tail[64];
        } red;
    } sm; // 2,048 B (+0 B SMEM)
    __shared__ float s_gsum[kSegGroups]; // 128 B (G=64) or 64 B (G=128)
    __shared__ union {
        float wm[16];
        float wrms[16];
        float wmax[8];
        int wsum[8];
    } rbuf; // 64 B
    __shared__ uint32_t s_ep[4]; // [0]=xsc bits, [1]=ks, [2]=sub_g, [3]=xsum_s32 bits (16 B)
    __shared__ float s_gw;       // 4 B
    __shared__ struct {
        const uint4* w_u4;
        const void* w_meta;
        const uint4* w_tail;
        const float* w_tail_scales;
        const float* w_u4_bias;
        const uint32_t* w_tail_bias;
        float* partials;
        int u4_rows;
        int tail_rows;
        int part_stride;
    } s_proj; // 72 B -> Total raw SMEM = 2,336 B (<= 2,500 B)

    if (tid == 0) {
        s_proj.w_u4 = w_u4;
        s_proj.w_meta = w_meta;
        s_proj.w_tail = w_tail;
        s_proj.w_tail_scales = w_tail_scales;
        s_proj.w_u4_bias = w_u4_bias;
        s_proj.w_tail_bias = w_tail_bias;
        s_proj.partials = partials;
        s_proj.u4_rows = u4_rows;
        s_proj.tail_rows = tail_rows;
        s_proj.part_stride = part_stride;
        s_ep[1] = uint32_t(ks);
        s_ep[2] = uint32_t(sub_g);
        if constexpr (DO_MOE || WRITE_PREV) {
            s_gw = 2.0f * gr_asym_sigmoidf(prev_inj[size_t(ks)] * 0.25f);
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
        const float sgv = gr_asym_sigmoidf(sg[0]);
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

    const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    const float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    sm.sf[tid] = ss0;
    sm.sf[256 + tid] = ss1;
    __syncthreads();
    if (tid < 8) {
        rbuf.wrms[tid] = gr_asym_tree32_sum_f(sm.sf + tid * 32);
        rbuf.wrms[8 + tid] = gr_asym_tree32_sum_f(sm.sf + 256 + tid * 32);
    }
    __syncthreads();
    float ss_tot = rbuf.wrms[0];
#pragma unroll 5
    for (int i = 1; i < 16; ++i) ss_tot += rbuf.wrms[i];
    __syncthreads();
    const float inv = gr_asym_rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);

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
    const float amax = gr_asym_block_max_256_smem(am, sm.sf, rbuf.wmax);
    __syncthreads(); // WAR barrier: retire rbuf.wmax before rbuf.wsum
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int s0 = 0;
    int s1 = 0;
    uint32_t v_lo = 0x80808080u;
    uint32_t v_hi = 0x80808080u;
    if (amax > 0.0f) {
        v_lo = gr_asym_pack4_u8_from_f4(f0, qinv, s0);
        v_hi = gr_asym_pack4_u8_from_f4(f1, qinv, s1);
    }

    // 0-shfl group sum & segment sum in sm.si[0..511] BEFORE publishing v_lo/v_hi to sm.sx!
    sm.si[tid] = s0;
    sm.si[256 + tid] = s1;
    __syncthreads();
    if constexpr (G == 64) {
        if (tid < 16) {
            s_gsum[tid] = float(gr_asym_tree16_sum_i(sm.si + tid * 16)) * 0.25f;
            s_gsum[16 + tid] = float(gr_asym_tree16_sum_i(sm.si + 256 + tid * 16)) * 0.25f;
        }
    } else {
        if (tid < 8) {
            s_gsum[tid] = float(gr_asym_tree32_sum_i(sm.si + tid * 32)) * 0.25f;
            s_gsum[8 + tid] = float(gr_asym_tree32_sum_i(sm.si + 256 + tid * 32)) * 0.25f;
        }
    }
    if (tid < 8) {
        rbuf.wsum[tid] = gr_asym_tree32_sum_i(sm.si + tid * 32)
                       + gr_asym_tree32_sum_i(sm.si + 256 + tid * 32);
    }
    __syncthreads();
    if (tid == 0) {
        int seg_tot = rbuf.wsum[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) seg_tot += rbuf.wsum[i];
        s_ep[0] = __float_as_uint(xsc);
        s_ep[3] = uint32_t(seg_tot);
    }
    sm.sx[tid] = v_lo;
    sm.sx[256 + tid] = v_hi;
    __syncthreads();
    asm volatile("" ::: "memory");

    imma_gr_down_u4_asym_project_r1<G>(s_proj, sm, s_gsum, s_ep, tid);
}

// ============================================================================
// Fused Launch 2: 64-CTA Finish 4-Stream Partial Reduce + Inject Out + SiLU +
//                 Unsigned-Offset Lo-Quant + Asymmetric Group-U4 Up + Gate + Mean + Deferred r_io
// Grid: (64, (rows + R - 1) / R), Block: 256, __launch_bounds__(256, 4).
// Raw SMEM (G=64): R=1 -> 452 B, R=2 -> 728 B, R=4 -> 1,280 B (<= 2,500 B).
// All __syncthreads() are strictly convergent outside `if (r < m_rows)`.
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
                                                     const float* __restrict__ w_up_bias,
                                                     const float* __restrict__ gr_xn,
                                                     float* __restrict__ out_mixed,
                                                     float* __restrict__ r_io,
                                                     const float* __restrict__ prev_ao,
                                                     const float* __restrict__ prev_inj,
                                                     float up_out_scale, int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4 || R == 8);
    (void)r_io; (void)prev_ao; (void)prev_inj;

    constexpr int kUpGroups = 256 / G; // 4 (G=64) or 2 (G=128)
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;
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
        uint32_t s_lo[R * 64]; // R=1: 256 B, R=2: 512 B, R=4: 1,024 B, R=8: 2,048 B
        float s_mix[R * 32];   // R=1: 128 B, R=2: 256 B, R=4: 512 B, R=8: 1,024 B
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    __shared__ union {
        float f[256];
        int i[256];
        alignas(4) uint8_t b[256];
    } s_red; // 1,024 B -> R=4,G=64 total 2,304 B (reclaims 512 B implicit shfl SMEM)

    // Phase 1: Per-row 4-stream partial reduce + out_inj + SiLU + r_io update + unsigned lo-quant + lo_gsum.
    // Every __syncthreads() is strictly convergent outside `if (r < m_rows)` and never touches buf.s_lo as scratch.
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float y = 0.0f;
        if (r < m_rows) {
            const int row = row_base + r;
            if constexpr (UPDATE_R) {
                if (tid < 4) {
                    s_gw[tid] = 2.0f * gr_asym_sigmoidf(prev_inj[size_t(row) * 4u + size_t(tid)] * 0.25f);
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
                y = gr_asym_siluf(v);
                if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
            }
        }
        // Strictly convergent block max outside `if (r < m_rows)` (also orders s_gw/s_ao writes).
        const float row_amax = gr_asym_block_max_256_smem(fabsf(y), s_red.f, rw.s_wmax);
        __syncthreads(); // Convergent WAR barrier: retire rw.s_wmax before rw.s_wsum

        float lo_sc = 0.0f;
        int q = 0;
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
            if (tid < hc_lr && row_amax > 0.0f) {
                q = max(-127, min(127, __float2int_rn(y * lo_inv)));
            }
        }
        s_red.b[tid] = static_cast<uint8_t>(q + 128);
        __syncthreads();
        if (r < m_rows) {
            if ((tid & 3) == 0) {
                buf.s_lo[r * 64 + (tid >> 2)] =
                    uint32_t(s_red.b[tid])
                    | (uint32_t(s_red.b[tid + 1]) << 8)
                    | (uint32_t(s_red.b[tid + 2]) << 16)
                    | (uint32_t(s_red.b[tid + 3]) << 24);
            }
        } else {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
        }
        __syncthreads();
        s_red.i[tid] = (r < m_rows) ? q : 0;
        __syncthreads();
        if (tid < 8) rw.s_wsum[tid] = gr_asym_tree32_sum_i(s_red.i + tid * 32);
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

    // Phase 2: 1-Pass 2-stream shared-weight asymmetric U4 GEMV (1-cycle unsigned __dp4a!).
    const int half = tid >> 7;      // 0 -> streams 0,1; 1 -> streams 2,3
    const int l128 = tid & 127;     // 0..127
    const int row32 = l128 >> 2;    // 0..31
    const int k4 = l128 & 3;        // 0..3
    const int loff = sub32 * 128 + l128;
    const int d = b32 * 32 + row32; // 0..2047
    const int cA = half * 2;
    const int cB = cA + 1;
    const int k128 = hc_lr >> 7;    // 2 (standard hc_lr=256) or 1 (hc_lr=128)

    auto accum_word_rN = [&](uint32_t ww, const uint32_t* xp_base,
                             uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo, xp_base[0 * 64], d0);
        if constexpr (R >= 2) d1 = gr_asym_dp4a_u8(lo, xp_base[1 * 64], d1);
        if constexpr (R >= 4) {
            d2 = gr_asym_dp4a_u8(lo, xp_base[2 * 64], d2);
            d3 = gr_asym_dp4a_u8(lo, xp_base[3 * 64], d3);
            gr_asym_pin_u4(d0, d1, d2, d3);
        }
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi, xp_base[0 * 64 + 4], d0);
        if constexpr (R >= 2) d1 = gr_asym_dp4a_u8(hi, xp_base[1 * 64 + 4], d1);
        if constexpr (R >= 4) {
            d2 = gr_asym_dp4a_u8(hi, xp_base[2 * 64 + 4], d2);
            d3 = gr_asym_dp4a_u8(hi, xp_base[3 * 64 + 4], d3);
            gr_asym_pin_u4(d0, d1, d2, d3);
        }
    };

    auto accum_stream = [&](int c,
                            float& acc0, float& acc1, float& acc2, float& acc3,
                            float& acc4, float& acc5, float& acc6, float& acc7) {
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
        auto run_g64 = [&](uint32_t w0, uint32_t w1, uint32_t h2_bits, int off, int g) {
            float sg, mg;
            gr_asym_unpack_h2(h2_bits, sg, mg);
            {
                uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                accum_word_rN(w0, buf.s_lo + off,     d0, d1, d2, d3);
                accum_word_rN(w1, buf.s_lo + off + 8, d0, d1, d2, d3);
                acc0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], acc0));
                if constexpr (R >= 2) acc1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], acc1));
                if constexpr (R >= 4) {
                    acc2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], acc2));
                    acc3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], acc3));
                    gr_asym_pin_f4(acc0, acc1, acc2, acc3);
                }
            }
            if constexpr (R == 8) {
                uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
                accum_word_rN(w0, buf.s_lo + 4 * 64 + off,     d4, d5, d6, d7);
                accum_word_rN(w1, buf.s_lo + 4 * 64 + off + 8, d4, d5, d6, d7);
                acc4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], acc4));
                acc5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], acc5));
                acc6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], acc6));
                acc7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], acc7));
                gr_asym_pin_f4(acc4, acc5, acc6, acc7);
            }
        };
        auto run_g128 = [&](uint4 wv, uint32_t h2_bits, int off, int g) {
            float sg, mg;
            gr_asym_unpack_h2(h2_bits, sg, mg);
            {
                uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                accum_word_rN(wv.x, buf.s_lo + off + 0,  d0, d1, d2, d3);
                accum_word_rN(wv.y, buf.s_lo + off + 8,  d0, d1, d2, d3);
                accum_word_rN(wv.z, buf.s_lo + off + 16, d0, d1, d2, d3);
                accum_word_rN(wv.w, buf.s_lo + off + 24, d0, d1, d2, d3);
                acc0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], acc0));
                if constexpr (R >= 2) acc1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], acc1));
                if constexpr (R >= 4) {
                    acc2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], acc2));
                    acc3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], acc3));
                    gr_asym_pin_f4(acc0, acc1, acc2, acc3);
                }
            }
            if constexpr (R == 8) {
                uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
                accum_word_rN(wv.x, buf.s_lo + 4 * 64 + off + 0,  d4, d5, d6, d7);
                accum_word_rN(wv.y, buf.s_lo + 4 * 64 + off + 8,  d4, d5, d6, d7);
                accum_word_rN(wv.z, buf.s_lo + 4 * 64 + off + 16, d4, d5, d6, d7);
                accum_word_rN(wv.w, buf.s_lo + 4 * 64 + off + 24, d4, d5, d6, d7);
                acc4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], acc4));
                acc5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], acc5));
                acc6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], acc6));
                acc7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], acc7));
                gr_asym_pin_f4(acc4, acc5, acc6, acc7);
            }
        };

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const int mr = c * 2048 + d;
        const int sub16 = sub32 * 2 + (row32 >> 4);
        const int r16 = row32 & 15;
        const size_t m_idx1 = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(r16);
#pragma unroll 1
        for (int t = 0; t < k128; ++t) {
            const uint4 wt = wp[size_t(t) * 256u];
            if constexpr (G == 64) {
                const uint2 mt = (k128 == 2)
                    ? reinterpret_cast<const uint2*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                    : reinterpret_cast<const uint2*>(w_up_meta)[m_idx1];
                run_g64(wt.x, wt.y, mt.x, t * 32 + 0 + k4, t * 2 + 0);
                run_g64(wt.z, wt.w, mt.y, t * 32 + 16 + k4, t * 2 + 1);
            } else {
                const uint32_t mt = (k128 == 2)
                    ? reinterpret_cast<const uint32_t*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                    : reinterpret_cast<const uint32_t*>(w_up_meta)[m_idx1];
                run_g128(wt, mt, t * 32 + k4, t);
            }
        }
#else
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
#endif
    };

    if constexpr (R == 8) {
        // Wave R10-B1: Zero local arrays + single 8-acc sequential cA -> cB flow (<= 64 VGPR, 0 spill!).
        float mh0 = 0.0f, mh1 = 0.0f, mh2 = 0.0f, mh3 = 0.0f;
        float mh4 = 0.0f, mh5 = 0.0f, mh6 = 0.0f, mh7 = 0.0f;
        {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            accum_stream(cA, a0, a1, a2, a3, a4, a5, a6, a7);
            gr_asym_reduce4_f_smem(a0, s_red.f); gr_asym_reduce4_f_smem(a1, s_red.f);
            gr_asym_reduce4_f_smem(a2, s_red.f); gr_asym_reduce4_f_smem(a3, s_red.f);
            gr_asym_reduce4_f_smem(a4, s_red.f); gr_asym_reduce4_f_smem(a5, s_red.f);
            gr_asym_reduce4_f_smem(a6, s_red.f); gr_asym_reduce4_f_smem(a7, s_red.f);
            if (k4 == 0) {
                const float bA = w_up_bias[cA * 2048 + d];
                auto eval_A = [&](int r, float accA, float& dst_mh) {
                    if (r >= m_rows) return;
                    const int row = row_base + r;
                    const float sigA = gr_asym_sigmoidf((accA - bA) * s_lo_sc[r]);
                    const float xvA = gr_xn[(size_t(row) * 4u + size_t(cA)) * 2048u + size_t(d)];
                    dst_mh = fmaf(xvA, sigA, 0.0f);
                };
                eval_A(0, a0, mh0); eval_A(1, a1, mh1); eval_A(2, a2, mh2); eval_A(3, a3, mh3);
                eval_A(4, a4, mh4); eval_A(5, a5, mh5); eval_A(6, a6, mh6); eval_A(7, a7, mh7);
            }
        }
        gr_asym_pin_f4(mh0, mh1, mh2, mh3);
        gr_asym_pin_f4(mh4, mh5, mh6, mh7);
        {
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
            accum_stream(cB, b0, b1, b2, b3, b4, b5, b6, b7);
            gr_asym_reduce4_f_smem(b0, s_red.f); gr_asym_reduce4_f_smem(b1, s_red.f);
            gr_asym_reduce4_f_smem(b2, s_red.f); gr_asym_reduce4_f_smem(b3, s_red.f);
            gr_asym_reduce4_f_smem(b4, s_red.f); gr_asym_reduce4_f_smem(b5, s_red.f);
            gr_asym_reduce4_f_smem(b6, s_red.f); gr_asym_reduce4_f_smem(b7, s_red.f);
            // Mandatory convergent WAR barrier: on HIP gr_asym_reduce4_f_smem uses 0-barrier __shfl_xor_sync,
            // so all buf.s_lo reads must retire before half==1 writes union-aliased buf.s_mix!
            __syncthreads();
            if (k4 == 0) {
                const float bB = w_up_bias[cB * 2048 + d];
                auto eval_B = [&](int r, float accB, float& slot_mh) {
                    if (r >= m_rows) return;
                    const int row = row_base + r;
                    const float sigB = gr_asym_sigmoidf((accB - bB) * s_lo_sc[r]);
                    const float xvB = gr_xn[(size_t(row) * 4u + size_t(cB)) * 2048u + size_t(d)];
                    const float mix_h = fmaf(xvB, sigB, slot_mh);
                    if (half == 1) {
                        buf.s_mix[r * 32 + row32] = mix_h;
                    } else {
                        slot_mh = mix_h;
                    }
                };
                eval_B(0, b0, mh0); eval_B(1, b1, mh1); eval_B(2, b2, mh2); eval_B(3, b3, mh3);
                eval_B(4, b4, mh4); eval_B(5, b5, mh5); eval_B(6, b6, mh6); eval_B(7, b7, mh7);
            }
        }
        __syncthreads();

        if (half == 0 && k4 == 0) {
            if (0 < m_rows) out_mixed[size_t(row_base + 0) * 2048u + size_t(d)] = (mh0 + buf.s_mix[0 * 32 + row32]) * 0.25f;
            if (1 < m_rows) out_mixed[size_t(row_base + 1) * 2048u + size_t(d)] = (mh1 + buf.s_mix[1 * 32 + row32]) * 0.25f;
            if (2 < m_rows) out_mixed[size_t(row_base + 2) * 2048u + size_t(d)] = (mh2 + buf.s_mix[2 * 32 + row32]) * 0.25f;
            if (3 < m_rows) out_mixed[size_t(row_base + 3) * 2048u + size_t(d)] = (mh3 + buf.s_mix[3 * 32 + row32]) * 0.25f;
            if (4 < m_rows) out_mixed[size_t(row_base + 4) * 2048u + size_t(d)] = (mh4 + buf.s_mix[4 * 32 + row32]) * 0.25f;
            if (5 < m_rows) out_mixed[size_t(row_base + 5) * 2048u + size_t(d)] = (mh5 + buf.s_mix[5 * 32 + row32]) * 0.25f;
            if (6 < m_rows) out_mixed[size_t(row_base + 6) * 2048u + size_t(d)] = (mh6 + buf.s_mix[6 * 32 + row32]) * 0.25f;
            if (7 < m_rows) out_mixed[size_t(row_base + 7) * 2048u + size_t(d)] = (mh7 + buf.s_mix[7 * 32 + row32]) * 0.25f;
        }
    } else {
        float aA0 = 0.0f, aA1 = 0.0f, aA2 = 0.0f, aA3 = 0.0f;
        float aB0 = 0.0f, aB1 = 0.0f, aB2 = 0.0f, aB3 = 0.0f;
        float dummy4 = 0.0f, dummy5 = 0.0f, dummy6 = 0.0f, dummy7 = 0.0f;

        accum_stream(cA, aA0, aA1, aA2, aA3, dummy4, dummy5, dummy6, dummy7);
        asm volatile("" ::: "memory");
        accum_stream(cB, aB0, aB1, aB2, aB3, dummy4, dummy5, dummy6, dummy7);

        gr_asym_reduce4_f_smem(aA0, s_red.f); gr_asym_reduce4_f_smem(aB0, s_red.f);
        if constexpr (R >= 2) { gr_asym_reduce4_f_smem(aA1, s_red.f); gr_asym_reduce4_f_smem(aB1, s_red.f); }
        if constexpr (R >= 4) {
            gr_asym_reduce4_f_smem(aA2, s_red.f); gr_asym_reduce4_f_smem(aB2, s_red.f);
            gr_asym_reduce4_f_smem(aA3, s_red.f); gr_asym_reduce4_f_smem(aB3, s_red.f);
        }

        // Mandatory convergent WAR barrier: on HIP gr_asym_reduce4_f_smem uses 0-barrier __shfl_xor_sync,
        // so all buf.s_lo reads must retire before half==1 writes union-aliased buf.s_mix!
        __syncthreads();

        float mh0_0 = 0.0f, mh0_1 = 0.0f, mh0_2 = 0.0f, mh0_3 = 0.0f;
        if (k4 == 0) {
            const float bA = w_up_bias[cA * 2048 + d];
            const float bB = w_up_bias[cB * 2048 + d];
            auto eval_half = [&](int r, float accA, float accB, float& mh0_slot) {
                if (r >= m_rows) return;
                const int row = row_base + r;
                const float sc = s_lo_sc[r];
                const float sigA = gr_asym_sigmoidf((accA - bA) * sc);
                const float sigB = gr_asym_sigmoidf((accB - bB) * sc);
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
}

template <int G, int R>
void launch_gr_finish_up_32x256_kernel(const float* partials, float down_out_scale, int part_stride,
                                       float* gr_lo, float* out_inj, bool fused_inj,
                                       const uint4* wu_u4, const void* wu_meta, const float* wu_bias,
                                       const float* gr_xn, float* out_mixed, float* r_io,
                                       const float* upd_ao, const float* upd_inj,
                                       float up_out_scale, int hc_lr, int rows,
                                       bool update_r, cudaStream_t s) noexcept {
    const dim3 ugrid(64u, unsigned((rows + R - 1) / R), 1u);
    if (update_r) {
        imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel<G, R, true><<<ugrid, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj, up_out_scale, hc_lr, rows);
    } else {
        imma_gr_finish_up_gate_mean_u4_asym_32x256_rN_kernel<G, R, false><<<ugrid, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, nullptr, nullptr, nullptr, up_out_scale, hc_lr, rows);
    }
}

template <int G, int R>
void launch_gr_up_kernel(const uint32_t* lo_u32, const float* lo_sc, const float* lo_gsum,
                         const uint4* wu_u4, const void* wu_meta, const float* wu_bias,
                         const float* gr_xn, float* out_mixed, float* r_io,
                         const float* upd_ao, const float* upd_inj, int hc_lr, int rows,
                         bool update_r, cudaStream_t s) noexcept {
    if (update_r) {
        imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, true><<<128u, 256, 0, s>>>(
            lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
            r_io, upd_ao, upd_inj, hc_lr, rows);
    } else {
        imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, false><<<128u, 256, 0, s>>>(
            lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
            r_io, nullptr, nullptr, hc_lr, rows);
    }
}

template <int G, int R>
void launch_gr_finish_up_128cta_kernel(const float* partials, float down_out_scale, int part_stride,
                                       float* gr_lo, float* out_inj, bool fused_inj,
                                       const uint4* wu_u4, const void* wu_meta, const float* wu_bias,
                                       const float* gr_xn, float* out_mixed, float* r_io,
                                       const float* upd_ao, const float* upd_inj,
                                       float up_out_scale, int hc_lr, int rows,
                                       bool update_r, cudaStream_t s) noexcept {
    if (update_r) {
        imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, true><<<128u, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
            up_out_scale, hc_lr, rows);
    } else {
        imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, false><<<128u, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, nullptr, nullptr, nullptr,
            up_out_scale, hc_lr, rows);
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
template <int G, int R>
void launch_gr_finish_up_64cta_kernel(const float* partials, float down_out_scale, int part_stride,
                                      float* gr_lo, float* out_inj, bool fused_inj,
                                      const uint4* wu_u4, const void* wu_meta, const float* wu_bias,
                                      const float* gr_xn, float* out_mixed, float* r_io,
                                      const float* upd_ao, const float* upd_inj,
                                      float up_out_scale, int hc_lr, int rows,
                                      bool update_r, cudaStream_t s) noexcept {
    if (update_r) {
        imma_gr_finish_up_gate_mean_u4_asym_64cta_rN_kernel<G, R, true><<<64u, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
            up_out_scale, hc_lr, rows);
    } else {
        imma_gr_finish_up_gate_mean_u4_asym_64cta_rN_kernel<G, R, false><<<64u, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, nullptr, nullptr, nullptr,
            up_out_scale, hc_lr, rows);
    }
}
#endif

template <int G, int R, bool RM>
void launch_dense_gemm_kernel(const uint4* w_u4, const void* w_meta,
                              const uint4* w_tail, const float* w_tail_sc,
                              const float* w_u4_bias, const uint32_t* w_tail_bias,
                              const uint32_t* x_u32, const float* x_sc,
                              const float* x_gsum, const int32_t* x_xsum,
                              float* y_chunk, int n_in, int n_out, int u4_rows, int tail_rows,
                              int n_bias_segs, int cr, float eff_scale, unsigned grid_x, cudaStream_t s) noexcept {
    const dim3 grid(grid_x, unsigned((cr + R - 1) / R), 1u);
    imma_u4_asym_dense_rN_prequant_kernel<G, R, RM><<<grid, 256, 0, s>>>(
        w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
        x_u32, x_sc, x_gsum, x_xsum, y_chunk,
        n_in, n_out, u4_rows, tail_rows, n_bias_segs, cr, eff_scale);
}

// Wave X19-E: Fail-closed toggle for in-place r_io residual writeback inside GR prep
// (HERD_MUSA_GR_U4_ASYM_INPLACE_R: unset/""/"1" -> true; "0" -> false; invalid -> abort).
// Wave X64 D1-A: Fail-closed opt-in toggle for MUSA 0-shfl 3-launch GR path
// (prep -> down -> finish_up_gate_mean_128cta, skipping grid=2 finish_lo_quant_s8).
// HERD_MUSA_GR_U4_ASYM_3LAUNCH: unset/""/"0" -> false (default OFF); "1" -> true; invalid -> abort.
inline bool imma_gr_u4_asym_f32magic_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_F32MAGIC");
        if (!v || !*v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_U4_ASYM_F32MAGIC='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

__device__ __forceinline__ float gr_asym_u4_f32_magic(uint32_t nib) {
    // Asymmetric Group-U4 contract: w_i = m_g + s_g * u_i with raw u_i in [0, 15] (NOT centered at 8!).
    return __uint_as_float(0x4B000000u | (nib & 0xFu)) - 8388608.0f;
}

__device__ __forceinline__ float gr_asym_u8_f32_magic(uint32_t b) {
    return __uint_as_float(0x4B000000u | (b & 0xFFu)) - 8388736.0f;
}

// Wave X78: Isolated 64-CTA U4_ASYM Down (rows<=2, 0 tail piggyback -> target <=47V 4-Cluster!).
// Strips the +6V U8 inject tail piggyback (moved to up f32magic bid<4) and disables 2-deep prefetch.
// Strictly 0 __shfl*, 0 atomic*, raw SMEM = 2048 + 128 + 64 = 2240 B (G=64) / 2176 B (G=128).
template <int G>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_u4_asym_notail_r2_kernel(const uint4* __restrict__ w_u4,
                                      const void* __restrict__ w_meta,
                                      const float* __restrict__ w_u4_bias,
                                      const uint32_t* __restrict__ seg_u32,
                                      const float* __restrict__ seg_sc,
                                      const float* __restrict__ seg_gsum,
                                      float* __restrict__ partials,
                                      int n_in, int u4_rows, int part_stride, int rows) {
    static_assert(G == 64 || G == 128);
    constexpr int kSegGroups = 2048 / G;
    constexpr int kPasses = 2;
    constexpr int kStride = 256;
    constexpr int kPassGroups = kSegGroups / kPasses;
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int sub_g = int(blockIdx.x); // 0..15 (64 CTAs total, zero tail wave!)
    const int ks = int(blockIdx.y);    // 0..3
    const int tid = int(threadIdx.x);  // 0..255
    if (sub_g >= (u4_rows >> 4)) return;

    __shared__ union {
        uint32_t sx[512];
        float sf[512];
        float sr_f[2][64];
    } sm;
    __shared__ float s_gsum[kSegGroups];
    __shared__ struct {
        uint64_t sc_base_addr;
        uint64_t seg_base_addr;
        uint64_t gsum_base_addr;
        int32_t u4_rows;
        int32_t part_stride;
        uint32_t rows;
        uint32_t ks;
        uint32_t sub_g;
    } s_park;

    if (tid == 0) {
        const size_t seg_row_base0 = size_t(ks) * size_t(rows);
        s_park.sc_base_addr = reinterpret_cast<uintptr_t>(seg_sc + seg_row_base0);
        s_park.seg_base_addr = reinterpret_cast<uintptr_t>(seg_u32 + seg_row_base0 * 512u);
        s_park.gsum_base_addr = reinterpret_cast<uintptr_t>(seg_gsum + seg_row_base0 * size_t(kSegGroups));
        s_park.u4_rows = u4_rows;
        s_park.part_stride = part_stride;
        s_park.rows = uint32_t(rows);
        s_park.ks = uint32_t(ks);
        s_park.sub_g = uint32_t(sub_g);
    }
    __syncthreads();

    auto load_chunk = [&](int p) {
        const volatile auto& pk_l = s_park;
        const uint32_t* const seg_b = reinterpret_cast<const uint32_t*>(uintptr_t(pk_l.seg_base_addr));
        const float* const gsum_b = reinterpret_cast<const float*>(uintptr_t(pk_l.gsum_base_addr));
        const int rows_l = int(pk_l.rows);
        const int off = p * 256 + tid;
        sm.sx[tid] = seg_b[size_t(off)];
        sm.sx[256 + tid] = (1 < rows_l) ? seg_b[512u + size_t(off)] : 0x80808080u;
        if (tid < 2 * kPassGroups) {
            const int ri = tid / kPassGroups;
            const int gi = tid & (kPassGroups - 1);
            s_gsum[tid] = (ri < rows_l) ? gsum_b[size_t(ri) * size_t(kSegGroups) + size_t(p * kPassGroups + gi)]
                                        : 0.0f;
        }
    };

    load_chunk(0);
    __syncthreads();

    const volatile auto& pk = s_park;
    const int b64 = int(pk.sub_g) >> 2;
    const int sub = int(pk.sub_g) & 3;
    const int lane64 = tid & 63;
    const int r16 = lane64 >> 2;
    const int k4 = lane64 & 3;
    const int k_sub = tid >> 6;
    const int k128 = n_in >> 7;
    const int k128_seg = k128 >> 2;
    const int k_p = k128_seg / kPasses;
    const int kt_beg = int(pk.ks) * k128_seg;

    const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                    + size_t(kt_beg + k_sub) * 256u;
    const size_t m_off0 = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                        + size_t(kt_beg + k_sub) * 64u;
    const uint2* mp64 = reinterpret_cast<const uint2*>(w_meta) + m_off0;
    const uint32_t* mp128 = reinterpret_cast<const uint32_t*>(w_meta) + m_off0;

    auto accum_2rows_g64 = [](uint32_t w0, uint32_t w1, const uint32_t* xp0, int xoff,
                              float s, float z, float gs0, float gs1, float& fa0, float& fa1) {
        uint32_t d0 = 0u, d1 = 0u;
        const uint32_t lo0 = w0 & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo0, xp0[xoff + 0], d0);
        d1 = gr_asym_dp4a_u8(lo0, xp0[xoff + kStride + 0], d1);
        const uint32_t hi0 = (w0 >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi0, xp0[xoff + 4], d0);
        d1 = gr_asym_dp4a_u8(hi0, xp0[xoff + kStride + 4], d1);
        const uint32_t lo1 = w1 & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo1, xp0[xoff + 8], d0);
        d1 = gr_asym_dp4a_u8(lo1, xp0[xoff + kStride + 8], d1);
        const uint32_t hi1 = (w1 >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi1, xp0[xoff + 12], d0);
        d1 = gr_asym_dp4a_u8(hi1, xp0[xoff + kStride + 12], d1);
        fa0 = fmaf(s, float(int32_t(d0) - kCenter), fmaf(z, gs0, fa0));
        fa1 = fmaf(s, float(int32_t(d1) - kCenter), fmaf(z, gs1, fa1));
    };
    auto accum_2rows_g128 = [](uint4 wv, const uint32_t* xp0,
                               float s, float z, float gs0, float gs1, float& fa0, float& fa1) {
        uint32_t d0 = 0u, d1 = 0u;
        auto dw = [&](uint32_t ww, int o) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            d0 = gr_asym_dp4a_u8(lo, xp0[o], d0);
            d1 = gr_asym_dp4a_u8(lo, xp0[o + kStride], d1);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            d0 = gr_asym_dp4a_u8(hi, xp0[o + 4], d0);
            d1 = gr_asym_dp4a_u8(hi, xp0[o + kStride + 4], d1);
        };
        dw(wv.x, 0); dw(wv.y, 8); dw(wv.z, 16); dw(wv.w, 24);
        fa0 = fmaf(s, float(int32_t(d0) - kCenter), fmaf(z, gs0, fa0));
        fa1 = fmaf(s, float(int32_t(d1) - kCenter), fmaf(z, gs1, fa1));
    };

    float facc0 = 0.0f, facc1 = 0.0f;
#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = k_sub; kt < k_p; kt += 4) {
            const uint4 wv = wp[0];
            const uint32_t* xp0 = sm.sx + kt * 32 + k4;
            if constexpr (G == 64) {
                const uint2 m2 = mp64[0];
                mp64 += 256u;
                float s0, z0;
                gr_asym_unpack_h2(m2.x, s0, z0);
                const int g0 = kt * 2;
                accum_2rows_g64(wv.x, wv.y, xp0, 0, s0, z0,
                                s_gsum[0 * kPassGroups + g0], s_gsum[1 * kPassGroups + g0], facc0, facc1);
                gr_asym_pin_f2(facc0, facc1);
                asm volatile("" ::: "memory");
                gr_asym_unpack_h2(m2.y, s0, z0);
                const int g1 = kt * 2 + 1;
                accum_2rows_g64(wv.z, wv.w, xp0, 16, s0, z0,
                                s_gsum[0 * kPassGroups + g1], s_gsum[1 * kPassGroups + g1], facc0, facc1);
                gr_asym_pin_f2(facc0, facc1);
            } else {
                const uint32_t mb = mp128[0];
                mp128 += 256u;
                float s0, z0;
                gr_asym_unpack_h2(mb, s0, z0);
                const int g0 = kt;
                accum_2rows_g128(wv, xp0, s0, z0,
                                 s_gsum[0 * kPassGroups + g0], s_gsum[1 * kPassGroups + g0], facc0, facc1);
                gr_asym_pin_f2(facc0, facc1);
            }
            asm volatile("" ::: "memory");
            if ((kt + 4 < k_p) || (p + 1 < kPasses)) wp += 1024u;
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.sf
    gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);
    if (k4 == 0) {
        const int rslot = k_sub * 16 + r16;
        sm.sr_f[0][rslot] = facc0;
        sm.sr_f[1][rslot] = facc1;
    }
    __syncthreads();
    if (tid < 16) {
        const int col = int(pk.sub_g) * 16 + tid;
        const int ks_e = int(pk.ks);
        const int u4r_e = int(pk.u4_rows);
        const int ps_e = int(pk.part_stride);
        const float* const sc_base = reinterpret_cast<const float*>(uintptr_t(pk.sc_base_addr));
        const float b_u4 = w_u4_bias[size_t(ks_e) * size_t(u4r_e) + size_t(col)];
        const float d0 = sm.sr_f[0][tid] + sm.sr_f[0][16 + tid] + sm.sr_f[0][32 + tid] + sm.sr_f[0][48 + tid];
        partials[size_t(ks_e) * size_t(ps_e) + size_t(col)] = (d0 - b_u4) * sc_base[0];
        if (int(pk.rows) > 1) {
            const float d1 = sm.sr_f[1][tid] + sm.sr_f[1][16 + tid] + sm.sr_f[1][32 + tid] + sm.sr_f[1][48 + tid];
            partials[(4u + size_t(ks_e)) * size_t(ps_e) + size_t(col)] = (d1 - b_u4) * sc_base[1];
        }
    }
}

// Wave X78: Isolated 4-CTA U8 inject tail kernel (only launched when tail_rows > 0).
// Wait: to save the extra launch, we inline U8 tail inside up_f32magic bid < 4 ONLY if ELF stays <= 48V.
// Here we inline it cleanly in bid < 4 inside imma_gr_up_gate_mean_u4_asym_128cta_f32magic_r2_kernel!
template <int G, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_u4_asym_128cta_f32magic_r2_kernel(
    const float* __restrict__ partials,
    float down_out_scale, int part_stride,
    float* __restrict__ gr_lo,
    float* __restrict__ out_inj, bool fused_inj,
    const uint4* __restrict__ w_up,
    const void* __restrict__ w_up_meta,
    float up_out_scale,
    const float* __restrict__ gr_xn,
    float* __restrict__ out_mixed,
    float* __restrict__ r_io,
    const float* __restrict__ prev_ao,
    const float* __restrict__ prev_inj,
    int hc_lr, int rows,
    const uint4* __restrict__ w_tail,
    const float* __restrict__ w_tail_scales,
    const uint32_t* __restrict__ w_tail_bias,
    const uint32_t* __restrict__ seg_u32,
    const float* __restrict__ seg_sc,
    const int32_t* __restrict__ seg_xsum,
    int n_in, int tail_rows) {
    static_assert(G == 64 || G == 128);
    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const size_t mr = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(row16);

    __shared__ union {
        float s_lo[512];  // 2,048 B
        float s_mix[128]; // 512 B
        uint32_t sx[512]; // 2,048 B (for bid < 4 U8 tail)
    } buf;
    __shared__ float s_gw_and_tail[16];
    static_assert(sizeof(buf) + sizeof(s_gw_and_tail) <= 2560u, "u4_asym f32magic SMEM must stay <= 2,560 B");

    // Optional U8 inject tail for fused_inj && out_inj && tail_rows > 0:
    // Strictly CTA-uniform on b16 == 0 (computes all 4 streams x 4 tail rows sequentially, 1 acc, 0 atomics, 0 extra launch!).
    // Wait: b16 < 4 computes 1 tail row each (4x parallel!), then writes out_inj[r*4 + b16]!
    if (fused_inj && out_inj && tail_rows > 0 && b16 < tail_rows) {
        const int tr = b16;
        const int ks_t = tid >> 6;     // 0..3 (4 streams in parallel!)
        const int l64_t = tid & 63;    // 0..63
        const int k_sub16 = l64_t >> 2; // 0..15
        const int k4_t = l64_t & 3;     // 0..3
        const int k64_seg = (n_in >> 6) >> 2; // 32
        const int kt64_beg = ks_t * k64_seg;
        for (int r = 0; r < rows; ++r) {
            const uint32_t* seg_r = seg_u32 + (size_t(ks_t) * size_t(rows) + size_t(r)) * 512u;
            uint32_t acc = 0u;
            for (int kt = k_sub16; kt < k64_seg; kt += 16) {
                const uint4 wv = w_tail[(size_t(kt64_beg + kt) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4_t)];
                const uint32_t* xp = seg_r + kt * 16 + k4_t;
                acc = gr_asym_dp4a_u8(wv.x, xp[0], acc);
                acc = gr_asym_dp4a_u8(wv.y, xp[4], acc);
                acc = gr_asym_dp4a_u8(wv.z, xp[8], acc);
                acc = gr_asym_dp4a_u8(wv.w, xp[12], acc);
            }
            buf.sx[tid] = acc;
            __syncthreads();
            if ((tid & 3) == 0) {
                buf.sx[tid] = (buf.sx[tid] + buf.sx[tid + 1]) + (buf.sx[tid + 2] + buf.sx[tid + 3]);
            }
            __syncthreads();
            if (l64_t == 0) {
                const uint32_t* qb = buf.sx + ks_t * 64;
                uint32_t udot = 0u;
#pragma unroll
                for (int s = 0; s < 16; ++s) udot += qb[s * 4];
                const uint32_t t_sum = w_tail_bias[size_t(ks_t) * size_t(tail_rows) + size_t(tr)];
                const int32_t xsum = seg_xsum[size_t(ks_t) * size_t(rows) + size_t(r)];
                const int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(xsum) << 7));
                s_gw_and_tail[r * 4 + ks_t] = float(sdot) * (w_tail_scales[tr] * seg_sc[size_t(ks_t) * size_t(rows) + size_t(r)]);
            }
            __syncthreads();
        }
        if (tid < rows) {
            const int r = tid;
            const float sum4 = (s_gw_and_tail[r * 4 + 0] + s_gw_and_tail[r * 4 + 1])
                             + (s_gw_and_tail[r * 4 + 2] + s_gw_and_tail[r * 4 + 3]);
            out_inj[size_t(r) * 4u + size_t(tr)] = sum4 * down_out_scale;
        }
        __syncthreads();
    }

    // Phase 1: 1 thread/elem over hc_lr==256: reads 2 rows x 4 ks x 256 floats = 8 KiB/CTA (0 amax, 0 quant!).
    {
        const float* p0 = partials;
        const float s0 = ((p0[tid] + p0[part_stride + tid])
                        + (p0[2 * part_stride + tid] + p0[3 * part_stride + tid])) * (down_out_scale * 0.25f);
        const float y0 = gr_asym_siluf(s0);
        buf.s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(part_stride);
            const float s1 = ((p1[tid] + p1[part_stride + tid])
                            + (p1[2 * part_stride + tid] + p1[3 * part_stride + tid])) * (down_out_scale * 0.25f);
            y1 = gr_asym_siluf(s1);
        }
        buf.s_lo[256 + tid] = y1;
        if (b16 == 0 && gr_lo) {
            gr_lo[tid] = y0;
            if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
        }
    }
    if constexpr (UPDATE_R) {
        if (tid < 8) {
            const int r = tid >> 2;
            s_gw_and_tail[8 + tid] = (r < rows) ? (2.0f * gr_asym_sigmoidf(prev_inj[tid] * 0.25f)) : 0.0f;
        }
    }
    __syncthreads();

    if constexpr (UPDATE_R) {
        const int u_col = tid & 15;
        const int u_c = (tid >> 4) & 3;
        const int u_r = tid >> 6;
        if (u_r < rows) {
            const int u_d = b16 * 16 + u_col;
            const float gw = s_gw_and_tail[8 + u_r * 4 + u_c];
            const float ao = prev_ao[size_t(u_r) * 2048u + size_t(u_d)];
            const size_t r_off = (size_t(u_r) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }

    // Phase 2: w_up Asymmetric Group-U4 via IEEE-754 FP32 Magic Unpack!
    // Asymmetric Group-U4 contract: w_i = mg + sg * u_i, u_i in [0, 15] (no centering, no w_up_bias needed).
    const int k128 = hc_lr >> 7; // 2
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
    float a0 = 0.0f, a1 = 0.0f;
    auto f32_u4_4 = [&](uint32_t ww, const float* x0, const float* x1, float sg, float mg) {
        const float w0 = fmaf(sg, gr_asym_u4_f32_magic(ww),       mg);
        const float w1 = fmaf(sg, gr_asym_u4_f32_magic(ww >> 8),  mg);
        const float w2 = fmaf(sg, gr_asym_u4_f32_magic(ww >> 16), mg);
        const float w3 = fmaf(sg, gr_asym_u4_f32_magic(ww >> 24), mg);
        a0 = fmaf(w0, x0[0], a0); a1 = fmaf(w0, x1[0], a1);
        a0 = fmaf(w1, x0[1], a0); a1 = fmaf(w1, x1[1], a1);
        a0 = fmaf(w2, x0[2], a0); a1 = fmaf(w2, x1[2], a1);
        a0 = fmaf(w3, x0[3], a0); a1 = fmaf(w3, x1[3], a1);
    };
    if (k128 == 2) {
        if constexpr (G == 64) {
            const uint4 m4 = reinterpret_cast<const uint4*>(w_up_meta)[mr];
            float sg, mg;
            {
                const uint4 w0 = wp[0];
                const float* x0 = buf.s_lo + k4 * 4;
                const float* x1 = buf.s_lo + 256 + k4 * 4;
                gr_asym_unpack_h2(m4.x, sg, mg);
                f32_u4_4(w0.x & 0x0F0F0F0Fu,        x0 + 0,  x1 + 0,  sg, mg);
                f32_u4_4((w0.x >> 4) & 0x0F0F0F0Fu, x0 + 16, x1 + 16, sg, mg);
                f32_u4_4(w0.y & 0x0F0F0F0Fu,        x0 + 32, x1 + 32, sg, mg);
                f32_u4_4((w0.y >> 4) & 0x0F0F0F0Fu, x0 + 48, x1 + 48, sg, mg);
                gr_asym_unpack_h2(m4.y, sg, mg);
                f32_u4_4(w0.z & 0x0F0F0F0Fu,        x0 + 64, x1 + 64, sg, mg);
                f32_u4_4((w0.z >> 4) & 0x0F0F0F0Fu, x0 + 80, x1 + 80, sg, mg);
                f32_u4_4(w0.w & 0x0F0F0F0Fu,        x0 + 96, x1 + 96, sg, mg);
                f32_u4_4((w0.w >> 4) & 0x0F0F0F0Fu, x0 + 112,x1 + 112,sg, mg);
            }
            {
                const uint4 w1 = wp[256];
                const float* x0 = buf.s_lo + 128 + k4 * 4;
                const float* x1 = buf.s_lo + 384 + k4 * 4;
                gr_asym_unpack_h2(m4.z, sg, mg);
                f32_u4_4(w1.x & 0x0F0F0F0Fu,        x0 + 0,  x1 + 0,  sg, mg);
                f32_u4_4((w1.x >> 4) & 0x0F0F0F0Fu, x0 + 16, x1 + 16, sg, mg);
                f32_u4_4(w1.y & 0x0F0F0F0Fu,        x0 + 32, x1 + 32, sg, mg);
                f32_u4_4((w1.y >> 4) & 0x0F0F0F0Fu, x0 + 48, x1 + 48, sg, mg);
                gr_asym_unpack_h2(m4.w, sg, mg);
                f32_u4_4(w1.z & 0x0F0F0F0Fu,        x0 + 64, x1 + 64, sg, mg);
                f32_u4_4((w1.z >> 4) & 0x0F0F0F0Fu, x0 + 80, x1 + 80, sg, mg);
                f32_u4_4(w1.w & 0x0F0F0F0Fu,        x0 + 96, x1 + 96, sg, mg);
                f32_u4_4((w1.w >> 4) & 0x0F0F0F0Fu, x0 + 112,x1 + 112,sg, mg);
            }
        } else {
            const uint2 m2 = reinterpret_cast<const uint2*>(w_up_meta)[mr];
            float sg, mg;
            {
                const uint4 w0 = wp[0];
                const float* x0 = buf.s_lo + k4 * 4;
                const float* x1 = buf.s_lo + 256 + k4 * 4;
                gr_asym_unpack_h2(m2.x, sg, mg);
                f32_u4_4(w0.x & 0x0F0F0F0Fu,        x0 + 0,  x1 + 0,  sg, mg);
                f32_u4_4((w0.x >> 4) & 0x0F0F0F0Fu, x0 + 16, x1 + 16, sg, mg);
                f32_u4_4(w0.y & 0x0F0F0F0Fu,        x0 + 32, x1 + 32, sg, mg);
                f32_u4_4((w0.y >> 4) & 0x0F0F0F0Fu, x0 + 48, x1 + 48, sg, mg);
                f32_u4_4(w0.z & 0x0F0F0F0Fu,        x0 + 64, x1 + 64, sg, mg);
                f32_u4_4((w0.z >> 4) & 0x0F0F0F0Fu, x0 + 80, x1 + 80, sg, mg);
                f32_u4_4(w0.w & 0x0F0F0F0Fu,        x0 + 96, x1 + 96, sg, mg);
                f32_u4_4((w0.w >> 4) & 0x0F0F0F0Fu, x0 + 112,x1 + 112,sg, mg);
            }
            {
                const uint4 w1 = wp[256];
                const float* x0 = buf.s_lo + 128 + k4 * 4;
                const float* x1 = buf.s_lo + 384 + k4 * 4;
                gr_asym_unpack_h2(m2.y, sg, mg);
                f32_u4_4(w1.x & 0x0F0F0F0Fu,        x0 + 0,  x1 + 0,  sg, mg);
                f32_u4_4((w1.x >> 4) & 0x0F0F0F0Fu, x0 + 16, x1 + 16, sg, mg);
                f32_u4_4(w1.y & 0x0F0F0F0Fu,        x0 + 32, x1 + 32, sg, mg);
                f32_u4_4((w1.y >> 4) & 0x0F0F0F0Fu, x0 + 48, x1 + 48, sg, mg);
                f32_u4_4(w1.z & 0x0F0F0F0Fu,        x0 + 64, x1 + 64, sg, mg);
                f32_u4_4((w1.z >> 4) & 0x0F0F0F0Fu, x0 + 80, x1 + 80, sg, mg);
                f32_u4_4(w1.w & 0x0F0F0F0Fu,        x0 + 96, x1 + 96, sg, mg);
                f32_u4_4((w1.w >> 4) & 0x0F0F0F0Fu, x0 + 112,x1 + 112,sg, mg);
            }
        }
    }
    __syncthreads(); // WAR: retire buf.s_lo reads
    buf.s_lo[tid] = a0;
    buf.s_lo[256 + tid] = a1;
    __syncthreads();
    float s0_r = 0.0f, s1_r = 0.0f;
    if (k4 == 0) {
        s0_r = (buf.s_lo[tid] + buf.s_lo[tid + 1]) + (buf.s_lo[tid + 2] + buf.s_lo[tid + 3]);
        s1_r = (buf.s_lo[256 + tid] + buf.s_lo[256 + tid + 1]) + (buf.s_lo[256 + tid + 2] + buf.s_lo[256 + tid + 3]);
    }
    __syncthreads(); // WAR: all warps finish reading buf.s_lo before any writes buf.s_mix (union alias!)
    if (k4 == 0) {
        buf.s_mix[c * 16 + row16] = gr_asym_sigmoidf(s0_r * up_out_scale);
        if (rows > 1) buf.s_mix[(4 + c) * 16 + row16] = gr_asym_sigmoidf(s1_r * up_out_scale);
    }
    __syncthreads();
    if (tid < 32) {
        const int r = tid >> 4;
        const int col16 = tid & 15;
        if (r < rows) {
            const int dd = b16 * 16 + col16;
            const float* gx_r = gr_xn + size_t(r) * 8192u + size_t(dd);
            const float* sm_r = &buf.s_mix[r * 64 + col16];
            const float mh01 = fmaf(gx_r[2048u], sm_r[16], fmaf(gx_r[0u],    sm_r[0],  0.0f));
            const float mh23 = fmaf(gx_r[6144u], sm_r[48], fmaf(gx_r[4096u], sm_r[32], 0.0f));
            out_mixed[size_t(r) * 2048u + size_t(dd)] = (mh01 + mh23) * 0.25f;
        }
    }
}

inline bool imma_gr_u4_asym_3launch_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_3LAUNCH");
        if (!v || !*v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_U4_ASYM_3LAUNCH='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

inline bool imma_gr_u4_asym_inplace_r_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_INPLACE_R");
        if (!v || !*v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_U4_ASYM_INPLACE_R='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R10-B1: Fail-closed HIP selector for 3-launch fused finish+lo_quant+up on rows in [3..16].
//   - Respects explicit HERD_MUSA_GR_U4_ASYM_FUSED2=0 to force 4-launch fallback (fail-closed on invalid).
//   - HERD_ROCM_GR_FINISH_UP_R: unset/"" -> 8 (R=8 for rows>=5, R=4 for rows in {3,4});
//                               "0"      -> 0 (disable 3-launch finish+up, fallback to 4-launch);
//                               "4"      -> 4 (force 64-CTA R=4 grid.y=(rows+3)/4);
//                               "8"      -> 8 (force 64-CTA R=8 for rows>=5, R=4 for rows in {3,4});
//                               invalid  -> abort.
inline int imma_gr_rocm_finish_up_r() noexcept {
    static const int mode = []() noexcept -> int {
        const char* f2 = std::getenv("HERD_MUSA_GR_U4_ASYM_FUSED2");
        if (f2 && *f2) {
            if (f2[0] == '0' && f2[1] == '\0') return 0;
            if (!(f2[0] == '1' && f2[1] == '\0')) {
                std::fprintf(stderr,
                             "FATAL: invalid HERD_MUSA_GR_U4_ASYM_FUSED2='%s' "
                             "(expected unset, \"\", '0', or '1')\n",
                             f2);
                std::abort();
            }
        }
        const char* v = std::getenv("HERD_ROCM_GR_FINISH_UP_R");
        // Verified on 2x RX 6800 (Wave R10): 53-VGPR 4-launch up_128cta<128,16> (1x w_up read)
        // beats multi-yblock 3-launch finish_up by +21..+30 tok/s on rows>=5, while rows in {3,4}
        // keep single-yblock 3-launch via fused2_on. Explicit =4|=8 opts into multi-yblock 3-launch.
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '4' && v[1] == '\0') return 4;
        if (v[0] == '8' && v[1] == '\0') return 8;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_ROCM_GR_FINISH_UP_R='%s' "
                     "(expected unset, \"\", '0', '4', or '8')\n",
                     v);
        std::abort();
    }();
    return mode;
}

// Wave R10-B2: Fail-closed HIP toggle for GR Down R=16 dispatch (rows in [9..16]):
//   unset/""/"1" -> 1 (default on RX 6800: 136-CTA grid.z=2 R=8 kernel, 2.1 KiB LDS, +26.8 tok/s!);
//   "0"          -> 0 (68-CTA 2-pass R=16 kernel);
//   invalid      -> abort.
inline int imma_gr_rocm_down_r16_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_ROCM_GR_DOWN_R16_MODE");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return 1;
        if (v[0] == '0' && v[1] == '\0') return 0;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_ROCM_GR_DOWN_R16_MODE='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return mode;
}

// Wave R13-C + R19-B2a1: Fail-closed HIP toggle for 128-CTA single-pass w_up with inline finish+lo_quant
// on rows in [2..16]:
//   unset/""/"1" -> true  (default: 3-launch 128-CTA fused finish+up, 1x w_up read);
//   "0"          -> false (fallback to 4-launch standalone finish + 128-CTA up);
//   invalid      -> abort.
inline bool imma_gr_rocm_fuse_finish_128cta_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_GR_FUSE_FINISH_128CTA");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_ROCM_GR_FUSE_FINISH_128CTA='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave R17-D: Fail-closed opt-in HIP toggle for 64-CTA 32-col/CTA fused finish+up on rows in [5..16]:
//   unset/""/"0" -> false (default on RX 6800: 128-CTA avoids 2x Phase-2 serial tail on 60 CUs, +19 tok/s);
//   "1"          -> true  (opt-in 64-CTA halves Phase 1 partials/SiLU/quant work by 50%);
//   invalid      -> abort.
inline bool imma_gr_rocm_finish_64cta_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_GR_FINISH_64CTA");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_ROCM_GR_FINISH_64CTA='%s' "
                     "(expected unset, \"\", '0', or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}
#endif
template <int G_DOWN, int G_UP>
bool dispatch_gr_fused_g(const ImmaGrAsymDesc& w_down, const ImmaGrAsymDesc& w_up,
                         float* r_io, const float* block_out, const float* prev_inj,
                         const float* w_norm, float* gr_xn, float* gr_lo,
                         float* out_inj, float* out_mixed,
                         int hc_lr, int rows, float eps,
                         bool write_prev, bool fused_inj,
                         const ImmaGrFusedMoeCombine* moe_combine,
                         void* work_scratch, size_t work_bytes, cudaStream_t s,
                         bool skip_prep = false) noexcept {
    constexpr int kSegGroups = 2048 / G_DOWN;
    constexpr int kUpGroups = 256 / G_UP;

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
    const auto* wd_u4_bias = reinterpret_cast<const float*>(wdb + w_down.u4_bias_off);
    const auto* wd_tail_bias =
        (w_down.tail_rows > 0) ? reinterpret_cast<const uint32_t*>(wdb + w_down.tail_bias_off) : nullptr;

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const void* wu_meta = wub + w_up.meta_off;
    const auto* wu_bias = reinterpret_cast<const float*>(wub + w_up.u4_bias_off);

    const bool fused2_on = imma_gr_u4_asym_fused2_enabled();
    const bool inplace_r = imma_gr_u4_asym_inplace_r_enabled();
    const dim3 down_grid(unsigned((n_act + 15) / 16), 4u, 1u);
    // rows==2 dedicated grid: main U4 sub-groups only (((n_act/64)*4) x 4 = 64
    // CTAs at n_act=260, single wave at the <=48 VGPR budget); the 4 U8 tail
    // CTAs piggyback inside the R==2 kernel (sub_g 0..3), removing the wave.
    const dim3 down_grid_r2(unsigned((n_act / 64) * 4), 4u, 1u);

    // Wave CDM-12B Fast Path: strictly 2 launches for rows in {1, 2} (opt-in via HERD_MUSA_GR_U4_ASYM_FUSED2=1)
    // rows==2 with an inject tail stays on the Launch-2 route below (its R==2
    // kernel piggybacks the tail); the fused r2 kernel has no tail piggyback.
    if (!skip_prep && fused2_on && (rows == 1 || (rows == 2 && w_down.tail_rows == 0)) && w_down.n_in == 8192) {
        const size_t need_b = part_b + comb_b;
        if (need_b > work_bytes) return false;
        auto* sb = static_cast<uint8_t*>(work_scratch);
        auto* partials = reinterpret_cast<float*>(sb);
        auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;

        const float* upd_ao = nullptr;
        const float* upd_inj = nullptr;
        bool update_r = false;

        if (rows == 2) {
            if (do_moe) {
                imma_gr_fused_norm_down_u4_asym_r2_kernel<G_DOWN, true, false><<<down_grid_r2, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias, r_io, nullptr,
                    moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, moe_combine->inject,
                    w_norm, gr_xn, comb_buf, partials, moe_combine->n_used,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
                upd_ao = comb_buf;
                upd_inj = moe_combine->inject;
                update_r = true;
            } else if (write_prev) {
                imma_gr_fused_norm_down_u4_asym_r2_kernel<G_DOWN, false, true><<<down_grid_r2, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias, r_io, block_out,
                    nullptr, nullptr, nullptr, nullptr, prev_inj,
                    w_norm, gr_xn, nullptr, partials, 0,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
                upd_ao = block_out;
                upd_inj = prev_inj;
                update_r = true;
            } else {
                imma_gr_fused_norm_down_u4_asym_r2_kernel<G_DOWN, false, false><<<down_grid_r2, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias, r_io, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    w_norm, gr_xn, nullptr, partials, 0,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
            }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            if (imma_gr_rocm_finish_up_r() == 0 && imma_gr_rocm_fuse_finish_128cta_enabled()) {
                launch_gr_finish_up_128cta_kernel<G_UP, 2>(
                    partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                    w_up.out_scale, hc_lr, rows, update_r, s);
            } else
#endif
            launch_gr_finish_up_32x256_kernel<G_UP, 2>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        } else {
            if (do_moe) {
                imma_gr_fused_norm_down_u4_asym_r1_kernel<G_DOWN, true, false><<<down_grid, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias, r_io, nullptr,
                    moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, moe_combine->inject,
                    w_norm, gr_xn, comb_buf, partials, moe_combine->n_used,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
                upd_ao = comb_buf;
                upd_inj = moe_combine->inject;
                update_r = true;
            } else if (write_prev) {
                imma_gr_fused_norm_down_u4_asym_r1_kernel<G_DOWN, false, true><<<down_grid, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias, r_io, block_out,
                    nullptr, nullptr, nullptr, nullptr, prev_inj,
                    w_norm, gr_xn, nullptr, partials, 0,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
                upd_ao = block_out;
                upd_inj = prev_inj;
                update_r = true;
            } else {
                imma_gr_fused_norm_down_u4_asym_r1_kernel<G_DOWN, false, false><<<down_grid, 256, 0, s>>>(
                    wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias, r_io, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    w_norm, gr_xn, nullptr, partials, 0,
                    w_down.u4_rows, w_down.tail_rows, part_stride, eps);
            }
            launch_gr_finish_up_32x256_kernel<G_UP, 1>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        }
        return true;
    }

    // Stage 1 scratch (seg_u32 + seg_sc + seg_gsum + seg_xsum), reused by Stage 2 (lo_u32 + lo_sc + lo_gsum)
    const size_t seg_u32_b = imma_align16(4u * size_t(rows) * 512u * sizeof(uint32_t));
    const size_t seg_sc_b = imma_align16(4u * size_t(rows) * sizeof(float));
    const size_t seg_gsum_b = imma_align16(4u * size_t(rows) * size_t(kSegGroups) * sizeof(float));
    const size_t seg_xsum_b = imma_align16(4u * size_t(rows) * sizeof(int32_t));
    const size_t stage1_b = seg_u32_b + seg_sc_b + seg_gsum_b + seg_xsum_b;

    const size_t lo_u32_b = imma_align16(size_t(rows) * 64u * sizeof(uint32_t));
    const size_t lo_sc_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t lo_gsum_b = imma_align16(size_t(rows) * size_t(kUpGroups) * sizeof(float));
    const size_t stage2_b = lo_u32_b + lo_sc_b + lo_gsum_b;

    const bool use_inplace_r = inplace_r && (do_moe || write_prev);
    const size_t comb_b_stage = use_inplace_r ? 0u : comb_b;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const int rocm_fu_r = imma_gr_rocm_finish_up_r();
    // Wave R19-B2a1: Extend 128-CTA Wave32 single-pass finish+up to rows in [2..16] by default
    // (cuts 28-barrier MUSA 32x256 Phase-1 serial loop & 64-CTA tail on B=2 rows=2,4;
    // falls back cleanly to 32x256 when HERD_ROCM_GR_FUSE_FINISH_128CTA=0 or HERD_ROCM_GR_FINISH_UP_R>0).
    const bool use_fused_up_128cta = (rocm_fu_r == 0) && imma_gr_rocm_fuse_finish_128cta_enabled() && (rows >= 2);
    const bool use_fused_up_r4 = (rows >= 3 && rocm_fu_r > 0) || (!use_fused_up_128cta && fused2_on && (rows == 3 || rows == 4));
#else
    const bool use_fused_up_r4 = fused2_on && (rows == 3 || rows == 4);
    const bool use_fused_up_128cta = !fused2_on && imma_gr_u4_asym_3launch_enabled() && (rows >= 2);
#endif
    const size_t need_b = part_b + comb_b_stage + (use_fused_up_r4 || use_fused_up_128cta ? stage1_b : std::max(stage1_b, stage2_b));
    if (need_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* comb_buf = (do_moe && !use_inplace_r) ? reinterpret_cast<float*>(sb + part_b) : nullptr;
    uint8_t* stage_ptr = sb + part_b + comb_b_stage;

    auto* seg_u32 = reinterpret_cast<uint32_t*>(stage_ptr);
    auto* seg_sc = reinterpret_cast<float*>(stage_ptr + seg_u32_b);
    auto* seg_gsum = reinterpret_cast<float*>(stage_ptr + seg_u32_b + seg_sc_b);
    auto* seg_xsum = reinterpret_cast<int32_t*>(stage_ptr + seg_u32_b + seg_sc_b + seg_gsum_b);

    // Launch 1: Prep (MoE combine / prev-inject + RMSNorm + unsigned-offset grouped quant)
    // Wave R15-A: When skip_prep==true, upstream fused AR+GR-Prep already updated r_io, wrote
    // gr_xn, and populated stage_ptr (seg_u32/seg_sc/seg_gsum/seg_xsum), so skip Launch 1.
    const dim3 prep_grid(4u, unsigned(rows));
    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;
    if (!skip_prep) {
        if (do_moe) {
            if (use_inplace_r) {
                imma_gr_prep_norm_quant_s8_kernel<G_DOWN, true, false, true><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, gr_xn, nullptr,
                    seg_u32, seg_sc, seg_gsum, seg_xsum, moe_combine->n_used, rows, eps);
            } else {
                imma_gr_prep_norm_quant_s8_kernel<G_DOWN, true, false, false><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, gr_xn, comb_buf,
                    seg_u32, seg_sc, seg_gsum, seg_xsum, moe_combine->n_used, rows, eps);
                upd_ao = comb_buf;
                upd_inj = moe_combine->inject;
                update_r = true;
            }
        } else if (write_prev) {
            if (use_inplace_r) {
                imma_gr_prep_norm_quant_s8_kernel<G_DOWN, false, true, true><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, gr_xn, nullptr,
                    seg_u32, seg_sc, seg_gsum, seg_xsum, 0, rows, eps);
            } else {
                imma_gr_prep_norm_quant_s8_kernel<G_DOWN, false, true, false><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, gr_xn, nullptr,
                    seg_u32, seg_sc, seg_gsum, seg_xsum, 0, rows, eps);
                upd_ao = block_out;
                upd_inj = prev_inj;
                update_r = true;
            }
        } else {
            imma_gr_prep_norm_quant_s8_kernel<G_DOWN, false, false, false><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, w_norm, gr_xn, nullptr,
                seg_u32, seg_sc, seg_gsum, seg_xsum, 0, rows, eps);
        }
    }

    // Wave X78: Default-OFF fail-closed 3-launch f32magic path (rows<=2, 64-CTA <=47V down + 128-CTA f32magic up w/ inline tail).
#if defined(__MUSA_BUILD__)
    const bool use_musa_x78_f32m = !skip_prep && !fused2_on && imma_gr_u4_asym_f32magic_enabled()
        && rows >= 1 && rows <= 2 && hc_lr == 256 && w_down.n_in == 8192 && (w_down.u4_rows == 256)
        && (!fused_inj || !out_inj || (w_down.tail_rows > 0 && w_down.tail_rows <= 4 && wd_tail && wd_tail_sc && wd_tail_bias));
    if (use_musa_x78_f32m) {
        imma_gr_down_u4_asym_notail_r2_kernel<G_DOWN><<<down_grid_r2, 256, 0, s>>>(
            wd_u4, wd_meta, wd_u4_bias, seg_u32, seg_sc, seg_gsum,
            partials, w_down.n_in, w_down.u4_rows, part_stride, rows);
        if (update_r) {
            imma_gr_up_gate_mean_u4_asym_128cta_f32magic_r2_kernel<G_UP, true><<<128u, 256, 0, s>>>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, w_up.out_scale, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows,
                wd_tail, wd_tail_sc, wd_tail_bias, seg_u32, seg_sc, seg_xsum, w_down.n_in, w_down.tail_rows);
        } else {
            imma_gr_up_gate_mean_u4_asym_128cta_f32magic_r2_kernel<G_UP, false><<<128u, 256, 0, s>>>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, w_up.out_scale, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows,
                wd_tail, wd_tail_sc, wd_tail_bias, seg_u32, seg_sc, seg_xsum, w_down.n_in, w_down.tail_rows);
        }
        return true;
    }
#endif
    // Launch 2: Asymmetric Group-U4 Down + U8 Inject Tail (1-cycle unsigned __dp4a)
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (rows >= 9 && imma_gr_rocm_down_r16_mode() == 1) {
        const dim3 down_grid_z2(down_grid.x, down_grid.y, 2u);
        imma_gr_down_u4_asym_rN_kernel<G_DOWN, 8><<<down_grid_z2, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (rows >= 9) {
        imma_gr_down_u4_asym_rN_kernel<G_DOWN, 16><<<down_grid, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else
#endif
    if (rows >= 5) {
        imma_gr_down_u4_asym_rN_kernel<G_DOWN, 8><<<down_grid, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else if (rows >= 3) {
        imma_gr_down_u4_asym_rN_kernel<G_DOWN, 4><<<down_grid, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else if (rows == 2) {
        imma_gr_down_u4_asym_rN_kernel<G_DOWN, 2><<<down_grid_r2, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else {
        imma_gr_down_u4_asym_rN_kernel<G_DOWN, 1><<<down_grid, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    }

    // Wave R15-A + R19-B2a1: Keep rows in {1, 2} at 2 launches (down -> finish_up) when skip_prep && fused2_on
    // (HIP routes rows == 2 through Wave32 128-CTA when use_fused_up_128cta is active).
    if (skip_prep && fused2_on && (rows == 1 || (rows == 2 && !use_fused_up_128cta))) {
        if (rows == 2) {
            launch_gr_finish_up_32x256_kernel<G_UP, 2>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, nullptr, nullptr,
                w_up.out_scale, hc_lr, rows, false, s);
        } else {
            launch_gr_finish_up_32x256_kernel<G_UP, 1>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, nullptr, nullptr,
                w_up.out_scale, hc_lr, rows, false, s);
        }
        return true;
    }

    // 3-launch fused finish+up: rows in {3, 4} on MUSA when fused2_on; legacy fallback on HIP
    if (use_fused_up_r4) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rows >= 5 && rocm_fu_r == 8) {
            launch_gr_finish_up_32x256_kernel<G_UP, 8>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
            return true;
        }
#endif
        launch_gr_finish_up_32x256_kernel<G_UP, 4>(
            partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
            w_up.out_scale, hc_lr, rows, update_r, s);
        return true;
    }

    // Wave R13-C + R17-D + R19-B2a1 + X64 D1-A: 128-CTA single-pass w_up with inline finish+lo_quant
    // (HIP default rows in [2..16], opt-in 64-CTA for rows>=5; MUSA opt-in HERD_MUSA_GR_U4_ASYM_3LAUNCH=1).
    if (use_fused_up_128cta) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rows >= 5 && imma_gr_rocm_finish_64cta_enabled()) {
            if (rows >= 9) {
                launch_gr_finish_up_64cta_kernel<G_UP, 16>(
                    partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                    w_up.out_scale, hc_lr, rows, update_r, s);
            } else {
                launch_gr_finish_up_64cta_kernel<G_UP, 8>(
                    partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                    w_up.out_scale, hc_lr, rows, update_r, s);
            }
            return true;
        }
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rows >= 9) {
            launch_gr_finish_up_128cta_kernel<G_UP, 16>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        } else
#endif
        if (rows >= 5) {
            launch_gr_finish_up_128cta_kernel<G_UP, 8>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        } else if (rows >= 3) {
            launch_gr_finish_up_128cta_kernel<G_UP, 4>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        } else {
            launch_gr_finish_up_128cta_kernel<G_UP, 2>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        }
        return true;
    }

    // Launch 3: Finish 4-stream reduction + SiLU + unsigned-offset Lo-Quant (reuses stage_ptr safely)
    auto* lo_u32 = reinterpret_cast<uint32_t*>(stage_ptr);
    auto* lo_sc = reinterpret_cast<float*>(stage_ptr + lo_u32_b);
    auto* lo_gsum = reinterpret_cast<float*>(stage_ptr + lo_u32_b + lo_sc_b);
    imma_gr_finish_lo_quant_s8_kernel<G_UP><<<unsigned(rows), 256, 0, s>>>(
        partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
        lo_u32, lo_sc, lo_gsum, w_up.out_scale, hc_lr);

    // Launch 4: 128-CTA Asymmetric Group-U4 Up + Gate + Mean + optional deferred r_io update
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (rows >= 9) {
        launch_gr_up_kernel<G_UP, 16>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
                                   r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    } else
#endif
    if (rows >= 5) {
        launch_gr_up_kernel<G_UP, 8>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
                                  r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    } else if (rows >= 3) {
        launch_gr_up_kernel<G_UP, 4>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
                                  r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    } else if (rows == 2) {
        launch_gr_up_kernel<G_UP, 2>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
                                  r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    } else {
        launch_gr_up_kernel<G_UP, 1>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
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
    const size_t per_row_est = size_t(n_in) + sizeof(float) + size_t(n_groups) * sizeof(float) + sizeof(int32_t) + 64u;
    if (work_bytes < per_row_est) return false;

    int max_chunk = int(std::min<size_t>(size_t(rows), work_bytes / per_row_est));
    if (max_chunk < 1) max_chunk = 1;
    if (max_chunk > 4) max_chunk &= ~3;

    auto chunk_bytes = [&](int cr) -> size_t {
        const size_t u32_b = imma_align16(size_t(cr) * size_t(n_in));
        const size_t sc_b = imma_align16(size_t(cr) * sizeof(float));
        const size_t gsum_b = imma_align16(size_t(cr) * size_t(n_groups) * sizeof(float));
        const size_t xsum_b = imma_align16(size_t(cr) * sizeof(int32_t));
        return u32_b + sc_b + gsum_b + xsum_b;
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
    const auto* w_u4_bias = reinterpret_cast<const float*>(wb + w.u4_bias_off);
    const auto* w_tail_bias =
        (w.tail_rows > 0) ? reinterpret_cast<const uint32_t*>(wb + w.tail_bias_off) : nullptr;
    const float eff_scale = w.out_scale * out_scale;
    const bool meta_rowmajor = (n_in == 256);
    const int n_bias_segs = (w.n_bias_segs == 4) ? 4 : 1;
    const unsigned grid_x = unsigned((n_out + 15) / 16);

    auto* sb = static_cast<uint8_t*>(work_scratch);
    for (int row_off = 0; row_off < rows; row_off += max_chunk) {
        const int cr = std::min(max_chunk, rows - row_off);
        const size_t u32_b = imma_align16(size_t(cr) * size_t(n_in));
        const size_t sc_b = imma_align16(size_t(cr) * sizeof(float));
        const size_t gsum_b = imma_align16(size_t(cr) * size_t(n_groups) * sizeof(float));
        auto* x_u32 = reinterpret_cast<uint32_t*>(sb);
        auto* x_sc = reinterpret_cast<float*>(sb + u32_b);
        auto* x_gsum = reinterpret_cast<float*>(sb + u32_b + sc_b);
        auto* x_xsum = reinterpret_cast<int32_t*>(sb + u32_b + sc_b + gsum_b);

        const float* x_chunk = x + size_t(row_off) * size_t(n_in);
        float* y_chunk = y + size_t(row_off) * size_t(n_out);

        imma_quant_compact_s8_grouped_kernel<G><<<unsigned(cr), 256, 0, s>>>(
            x_chunk, x_u32, x_sc, x_gsum, x_xsum, n_in);

        if (cr >= 3) {
            if (meta_rowmajor) {
                if constexpr (G == 128) {
                    launch_dense_gemm_kernel<128, 2, true>(
                        w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                        x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                        n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
                } else {
                    launch_dense_gemm_kernel<G, 4, true>(
                        w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                        x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                        n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
                }
            } else {
                launch_dense_gemm_kernel<G, 4, false>(
                    w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                    x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
            }
        } else if (cr == 2) {
            if (meta_rowmajor) {
                launch_dense_gemm_kernel<G, 2, true>(
                    w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                    x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
            } else {
                launch_dense_gemm_kernel<G, 2, false>(
                    w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                    x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
            }
        } else {
            if (meta_rowmajor) {
                launch_dense_gemm_kernel<G, 1, true>(
                    w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                    x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
            } else {
                launch_dense_gemm_kernel<G, 1, false>(
                    w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                    x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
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
    void* work_scratch, size_t work_bytes, void* stream,
    bool skip_prep) noexcept {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kMaxGrRows = 16;
#else
    constexpr int kMaxGrRows = 8;
#endif
    if (hc != 4 || n_embd != 2048 || rows < 1 || rows > kMaxGrRows) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192 || w_up.u4_rows != 8192 || w_up.tail_rows != 0)
        return false;
    const bool same_g = (w_down.group_size == w_up.group_size) &&
                        (w_down.group_size == 64 || w_down.group_size == 128);
    const bool d128u64 = (w_down.group_size == 128 && w_up.group_size == 64);
    if (!same_g && !d128u64) return false;
    if (w_down.u4_rows != hc_lr) return false;
    if (w_down.u4_bias_off == 0u || w_up.u4_bias_off == 0u) return false;
    if (fused_inj) {
        if (w_down.tail_rows != 4 || w_down.n_out < hc_lr + 4 || w_down.tail_bias_off == 0u) return false;
    } else {
        if (w_down.n_out < hc_lr || w_down.tail_rows > 4) return false;
    }
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u)
        return false;

    const bool do_moe = (moe_combine != nullptr);
    if (skip_prep && do_moe) return false;
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev && !skip_prep) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    auto s = static_cast<cudaStream_t>(stream);
    if (w_down.group_size == 64 && w_up.group_size == 64) {
        return dispatch_gr_fused_g<64, 64>(w_down, w_up, r_io, block_out, prev_inj, w_norm, gr_xn, gr_lo,
                                           out_inj, out_mixed, hc_lr, rows, eps, write_prev, fused_inj,
                                           moe_combine, work_scratch, work_bytes, s, skip_prep);
    }
    if (w_down.group_size == 128 && w_up.group_size == 64) {
        return dispatch_gr_fused_g<128, 64>(w_down, w_up, r_io, block_out, prev_inj, w_norm, gr_xn, gr_lo,
                                            out_inj, out_mixed, hc_lr, rows, eps, write_prev, fused_inj,
                                            moe_combine, work_scratch, work_bytes, s, skip_prep);
    }
    return dispatch_gr_fused_g<128, 128>(w_down, w_up, r_io, block_out, prev_inj, w_norm, gr_xn, gr_lo,
                                         out_inj, out_mixed, hc_lr, rows, eps, write_prev, fused_inj,
                                         moe_combine, work_scratch, work_bytes, s, skip_prep);
}

bool imma_u4_asym_dense_decode(const ImmaGrAsymDesc& w, const float* x, float* y, int rows,
                               void* work_scratch, size_t work_bytes, void* stream,
                               float out_scale) noexcept {
    if (!w.base || !x || !y || !work_scratch || !stream || rows < 1) return false;
    if (w.n_in <= 0 || (w.n_in & 127) != 0 || w.n_out <= 0) return false;
    if (w.u4_rows < 0 || (w.u4_rows & 63) != 0 || w.tail_rows < 0 || w.u4_rows + w.tail_rows != w.n_out)
        return false;
    if (w.group_size != 64 && w.group_size != 128) return false;
    if (w.u4_rows > 0 && w.u4_bias_off == 0u) return false;
    if (w.tail_rows > 0 && w.tail_bias_off == 0u) return false;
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
