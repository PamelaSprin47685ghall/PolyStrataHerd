#pragma once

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
    const float d = q8_1_finite(peak / 127.0f);
    q[i / lanes].qs[i % lanes] = q8_1_quant(v, d, peak);
    if (i % lanes == 0) q[i / lanes].ds = q8_1_ds(d, sum);
}

// The upstream tree is 512 logical lanes, each accumulating four terms in
// order; XOR (16,8,4,2,1) sums each wave, then waves are added left to right.
// A 256-thread CTA evaluates two logical lanes per thread, without changing
// the pairs of operands used in any sum.
template<int P, bool Sigmoid, int Limit = P, int Threads = 256>
__device__ __forceinline__ void fp32_column(const float* w, const float* x, float* y,
                                           int stride, int rows, float (*partial)[P]) {
    constexpr int threads = 256;
    const int tid = int(threadIdx.x), lane = tid % lanes;
    if (Threads == threads || tid < threads) {
        float early[4], late[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            early[k] = w[tid + k * 512];
            late[k] = w[tid + threads + k * 512];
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
