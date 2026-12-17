#pragma once

#if !defined(__MUSA_BUILD__) && !defined(STRATA_Q81_FASTMATH_DIV)
#define STRATA_Q81_FASTMATH_DIV 1
#endif
#include <strata/kernels/q8_1_finite.hpp>
#include "s26_tsum.cuh"

namespace herd::grouped_moe::device {
namespace ts = strata::kernels::s26ts;
constexpr int lanes = 32;

__device__ __forceinline__ float swiglu(float gate, float up, float limit) {
    const float g = fminf(gate, limit);
    const float u = fminf(fmaxf(up, -limit), limit);
    return g / (1.0f + expf(-g)) * u;
}

__device__ __forceinline__ float shfl_xor(float x, int mask) {
#if defined(__CUDA_ARCH__)
    return __shfl_xor_sync(0xffffffffu, x, mask, lanes);
#else
    return __shfl_xor(x, mask, lanes);
#endif
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) x += shfl_xor(x, step);
    return x;
}

// One full logical wave owns a Q8_1 block in output-column order.
__device__ __forceinline__ void quantize(float v, int i, block_q8_1* q) {
    using namespace strata::kernels;
    float peak = fabsf(v);
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) peak = fmaxf(peak, shfl_xor(peak, step));
    const float sum = warp_sum(v);
    const float d = q8_1_finite(q81_div(peak, 127.0f));
    q[i / lanes].qs[i % lanes] = q8_1_quant(v, d, peak);
    if (i % lanes == 0) q[i / lanes].ds = q8_1_ds(d, sum);
}
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave 18: 4-way/8-way folded SMEM reduction helpers for MTT S80 (mp_21, warpSize=128) & ROCm Q4 helpers.
// Cuts CTA-wide __syncthreads() barriers by 50%-67% vs 2-way binary trees while remaining
// 100% bank-conflict-free (lane 0..7 read strided by 8 across 32 banks) with zero __shfl.
__device__ __forceinline__ float musa_smem_sum8(const float* p) {
    return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

__device__ __forceinline__ float musa_smem_max8(const float* p) {
    return fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])),
                 fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7])));
}

__device__ __forceinline__ float musa_smem_sum16(const float* p) {
    return musa_smem_sum8(p) + musa_smem_sum8(p + 8);
}

// Sub-warp sum reduction in SMEM using only 3 CTA barriers (was 6 for 32 lanes).
// Callers MUST ensure all threads in the CTA participate in every __syncthreads().
template<int Lanes = 32>
__device__ __forceinline__ float musa_smem_sum_subwarp(float* s, int tid, float v) {
    static_assert(Lanes == 16 || Lanes == 32);
    const int lane = tid & (Lanes - 1);
    const int base = tid - lane;
    s[tid] = v;
    __syncthreads();
    if constexpr (Lanes == 32) {
        if (lane < 8) {
            s[base + lane] = (s[base + lane] + s[base + lane + 8]) +
                             (s[base + lane + 16] + s[base + lane + 24]);
        }
        __syncthreads();
        if (lane == 0) s[base] = musa_smem_sum8(s + base);
    } else {
        if (lane < 4) {
            s[base + lane] = (s[base + lane] + s[base + lane + 4]) +
                             (s[base + lane + 8] + s[base + lane + 12]);
        }
        __syncthreads();
        if (lane == 0) s[base] = (s[base] + s[base + 1]) + (s[base + 2] + s[base + 3]);
    }
    __syncthreads();
    return s[base];
}

// Quantize multiple 32-element Q8_1 blocks concurrently in SMEM using 3 barriers (was 6).
// All threads in the CTA MUST reach every __syncthreads(); inactive subwarps pass active=false.
__device__ __forceinline__ void musa_smem_quantize32(
    float* s_abs, float* s_val, int tid, float v, bool active, block_q8_1* dst_blk) {
    using namespace strata::kernels;
    const int lane = tid & 31;
    const int base = tid - lane;
    const float xv = active ? v : 0.0f;
    s_abs[tid] = fabsf(xv);
    s_val[tid] = xv;
    __syncthreads();
    if (lane < 8) {
        s_abs[base + lane] = fmaxf(fmaxf(s_abs[base + lane], s_abs[base + lane + 8]),
                                   fmaxf(s_abs[base + lane + 16], s_abs[base + lane + 24]));
        s_val[base + lane] = (s_val[base + lane] + s_val[base + lane + 8]) +
                             (s_val[base + lane + 16] + s_val[base + lane + 24]);
    }
    __syncthreads();
    if (lane == 0) {
        s_abs[base] = musa_smem_max8(s_abs + base);
        s_val[base] = musa_smem_sum8(s_val + base);
    }
    __syncthreads();
    if (active && dst_blk) {
        const float peak = s_abs[base];
        const float sum = s_val[base];
        const float d = q8_1_finite(q81_div(peak, 127.0f));
        dst_blk->qs[lane] = q8_1_quant(xv, d, peak);
        if (lane == 0) dst_blk->ds = q8_1_ds(d, sum);
    }
}
#endif

// The upstream tree is 512 logical lanes, each accumulating four terms in
// order; XOR (16,8,4,2,1) sums each wave, then waves are added left to right.
// A 256-thread CTA evaluates two logical lanes per thread, without changing
// the pairs of operands used in any sum.
template<int P, bool Sigmoid, int Limit = P, int Threads = 256, bool GateBf16 = false>
__device__ __forceinline__ void fp32_column(const void* w_raw, const float* x, float* y,
                                           int stride, int rows, float (*partial)[P]) {
    constexpr int threads = 256;
    const int tid = int(threadIdx.x), lane = tid % lanes;
    if (Threads == threads || tid < threads) {
        auto load_w = [&](int idx) -> float {
            if constexpr (GateBf16) {
                const uint32_t bits = static_cast<uint32_t>(static_cast<const uint16_t*>(w_raw)[idx]) << 16;
                return __uint_as_float(bits);
            } else {
                return static_cast<const float*>(w_raw)[idx];
            }
        };
        float early[4], late[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            early[k] = load_w(tid + k * 512);
            late[k] = load_w(tid + threads + k * 512);
        }
        float a[P] = {}, b[P] = {};
#pragma unroll
        for (int r = 0; r < Limit; ++r) {
            if (r < rows) {
                const float* ptr = x + r * fp32_k + tid;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    a[r] = fmaf(early[k], ptr[k * 512], a[r]);
                    b[r] = fmaf(late[k], ptr[threads + k * 512], b[r]);
                }
            }
        }
        const float av = ts::tsum<P>(a, lane), bv = ts::tsum<P>(b, lane);
        const int r = ts::tsum_token<P>(lane);
        if (lane == ts::tsum_lane<P>(r)) {
            partial[tid / lanes][r] = av;
            partial[(tid + threads) / lanes][r] = bv;
        }
    }
    __syncthreads();
    if (tid < rows) {
        float value = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) value += partial[i][tid];
        if constexpr (Sigmoid) value = 1.0f / (1.0f + expf(-value));
        y[tid * stride] = value;
    }
}
} // namespace herd::grouped_moe::device
