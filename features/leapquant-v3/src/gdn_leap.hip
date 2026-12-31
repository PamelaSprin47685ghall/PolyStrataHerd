#include "leapquant/gdn_leap_gpu.hpp"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__MUSA_BUILD__)
#include <mma.h>
#include "herd_musa_fast_math.cuh"
#else
#include <cuda/atomic>
#endif
#include "cuda_compat.hpp"
// CUDA and MUSA (32-lane subwarp shuffle semantics on mp_21) both reduce at width 32.
#define LEAP_WARP_SIZE 32
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define LEAP_WARP_SIZE (warpSize)
#endif
#if !defined(__MUSA_BUILD__)
#define STRATA_Q81_FASTMATH_DIV 1
#endif
#include <strata/kernels/q8_1_finite.hpp>

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <herd/env.hpp>

#if !defined(__CUDACC__)
// HIP build compatibility spellings for host-side profiling helpers shared with MUSA/CUDA build.
using cudaEvent_t = hipEvent_t;
using cudaStream_t = hipStream_t;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
#define cudaSuccess hipSuccess
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaEventCreate hipEventCreate
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventDestroy hipEventDestroy
#endif

namespace herd::leapquant {

namespace {

#include "gdn_leap_p4_part1.cuh"
#include "gdn_leap_p4_part2.cuh"
#include "gdn_leap_p4_part3.cuh"
#include "gdn_leap_p4_part4.cuh"
    auto in = [&](int r) {
        if (r >= 0) return x[std::size_t(r) * x_stride + c];
        if (r == -3) return old0;
        if (r == -2) return old1;
        return old2;
    };
    st[0] = in(rows - 3);
    st[1] = in(rows - 2);
    st[2] = in(rows - 1);
}

__global__ void leap_gdn_gates_strided_kernel(float* __restrict__ alpha_out, float* __restrict__ beta_out,
                                              const float* __restrict__ beta_alpha_in, int gate_stride,
                                              const float* __restrict__ dt, const float* __restrict__ a,
                                              int heads, int total) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= total) return;
    const int row = at / heads;
    const int h = at - row * heads;
    const std::size_t src_at = std::size_t(row) * gate_stride + h;
    leap_gdn_gate_from(alpha_out, beta_out, beta_alpha_in + heads, beta_alpha_in, dt, a, h, at, src_at);
}

__global__ void leap_gdn_out_strided_kernel(float* __restrict__ out, const float* __restrict__ z,
                                            int z_stride, int heads,
                                            const float* __restrict__ o_norm, float norm_eps, bool output_sigmoid) {
    __shared__ float part[4];
    const int idx = blockIdx.x;
    const int row = idx / heads;
    const int h = idx - row * heads;
    const std::size_t at = std::size_t(idx) * kHeadDim + threadIdx.x;
    const std::size_t zat = std::size_t(row) * z_stride + std::size_t(h) * kHeadDim + threadIdx.x;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float gate = z[zat];
    out[at] = o / sqrtf(os / float(kHeadDim) + norm_eps) * o_norm[threadIdx.x] * dev_output_gate(gate, output_sigmoid);
}

__global__ void leap_gdn_step_fp32_state_kernel(const float* __restrict__ qkv,
                                                const float* __restrict__ alpha,
                                                const float* __restrict__ beta,
                                                float* __restrict__ state,
                                                float* __restrict__ out,
                                                int heads, int keys, int rows) {
    const int h = blockIdx.x;
    const int j = blockIdx.y;
    const int tid = threadIdx.x;
    const int hk = h % keys;
    const std::size_t row_n = (2 * std::size_t(keys) + heads) * kHeadDim;
    const std::size_t inner = std::size_t(heads) * kHeadDim;
    float* s_row = state + (std::size_t(h) * kHeadDim + j) * kHeadDim;
    float sv = s_row[tid];
    __shared__ float part[4];
    for (int r = 0; r < rows; ++r) {
        const float* x = qkv + std::size_t(r) * row_n;
        const float q = x[std::size_t(hk) * kHeadDim + tid];
        const float k = x[std::size_t(keys + hk) * kHeadDim + tid];
        const float v = x[2 * std::size_t(keys) * kHeadDim + std::size_t(h) * kHeadDim + j];
        const float dc = alpha[std::size_t(r) * heads + h];
        const float bt = beta[std::size_t(r) * heads + h];
        sv *= dc;
        const float kv = block_sum_128(sv * k, part);
        const float delta = (v - kv) * bt;
        sv += delta * k;
        const float ov = block_sum_128(sv * q, part);
        if (tid == 0) out[std::size_t(r) * inner + std::size_t(h) * kHeadDim + j] = ov;
    }
    s_row[tid] = sv;
}

void leap_gdn_conv4_silu_strided(const float* x, int x_stride, float* state, const float* w,
                                 float* out, int channels, int rows, void* stream) {
    if (rows <= 0) return;
    const auto st = as_stream(stream);
    const int gx = grid_div(channels, 256);
    for (int r0 = 0; r0 < rows; r0 += 65535) {
        const int chunk = std::min(rows - r0, 65535);
        leap_gdn_conv4_silu_strided_rows_kernel<<<dim3(gx, chunk), 256, 0, st>>>(
            x, x_stride, state, w, out, channels, r0);
    }
    leap_gdn_conv4_silu_strided_state_kernel<<<gx, 256, 0, st>>>(x, x_stride, state, channels, rows);
    check_hip(hipGetLastError(), "leap_gdn_conv4_silu_strided");
}

void leap_gdn_prefill_fp32_strided(float* qkv, const float* beta_alpha, int gate_stride,
                                   float* alpha_out, float* beta_out,
                                   const float* dt, const float* a, float* state,
                                   const float* z, int z_stride, const float* o_norm, float* out,
                                   int heads, int keys, int rows, float eps, void* stream,
                                   void* workspace, bool output_sigmoid) {
    if (rows <= 0) return;
    const auto st = as_stream(stream);
    const std::size_t row_n = (2 * std::size_t(keys) + heads) * kHeadDim;
    const int gates = rows * heads;
    leap_gdn_norm_kernel<><<<rows * keys, kHeadDim, 0, st>>>(qkv, keys, row_n, eps);
    leap_gdn_gates_strided_kernel<<<grid_div(gates, 256), 256, 0, st>>>(
        alpha_out, beta_out, beta_alpha, gate_stride, dt, a, heads, gates);
    auto* coeff = static_cast<WyChunk*>(workspace);
    for (int first = 0; first < rows;) {
        const int count = std::min(rows - first, kWyRows * kWyChunks);
        const float* x = qkv + first * row_n;
        const float* dc = alpha_out + std::size_t(first) * heads;
        const float* sh = beta_out + std::size_t(first) * heads;
        float* o = out + std::size_t(first) * heads * kHeadDim;
        leap_wy_coefficients<<<dim3(keys, grid_div(count, kWyRows), 3), kWyGramThreads, 0, st>>>(
            x, dc, sh, coeff, count, heads, keys);
        const dim3 grid(heads, kHeadDim / kWyValues);
        if (count % kWyRows == 0)
            leap_wy_state<true><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, state, o, count, heads, keys);
        else
            leap_wy_state<false><<<grid, kWyThreads, 0, st>>>(x, sh, coeff, state, o, count, heads, keys);
        first += count;
    }
    leap_gdn_out_strided_kernel<<<rows * heads, kHeadDim, 0, st>>>(
        out, z, z_stride, heads, o_norm, eps, output_sigmoid);
    check_hip(hipGetLastError(), "leap_gdn_prefill_fp32_strided");
}

void leap_gdn_step_fp32_strided(float* qkv, const float* beta_alpha, int gate_stride,
                                float* alpha_out, float* beta_out,
                                const float* dt, const float* a, float* state,
                                const float* z, int z_stride, const float* o_norm, float* out,
                                int heads, int keys, int rows, float eps, void* stream,
                                bool output_sigmoid) {
    if (rows <= 0) return;
    const auto st = as_stream(stream);
    const std::size_t row_n = (2 * std::size_t(keys) + heads) * kHeadDim;
    const int gates = rows * heads;
    leap_gdn_norm_kernel<><<<rows * keys, kHeadDim, 0, st>>>(qkv, keys, row_n, eps);
    leap_gdn_gates_strided_kernel<<<grid_div(gates, 256), 256, 0, st>>>(
        alpha_out, beta_out, beta_alpha, gate_stride, dt, a, heads, gates);
    leap_gdn_step_fp32_state_kernel<<<dim3(heads, kHeadDim), kHeadDim, 0, st>>>(
        qkv, alpha_out, beta_out, state, out, heads, keys, rows);
    leap_gdn_out_strided_kernel<<<rows * heads, kHeadDim, 0, st>>>(
        out, z, z_stride, heads, o_norm, eps, output_sigmoid);
    check_hip(hipGetLastError(), "leap_gdn_step_fp32_strided");
}

}  // namespace herd::leapquant
