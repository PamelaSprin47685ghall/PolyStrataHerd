#pragma once

#include "yarn_rows.hpp"
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_runtime.h>
#else
#include <hip/hip_runtime.h>
#endif
#include <cstddef>

namespace herd::yarn::detail {

// Match the pinned upstream kernel's logical 32-lane reduction, even on wave64.
__device__ __forceinline__ float sum_squares_32(float ss) {
#if defined(__HIP_PLATFORM_AMD__)
    // Do not contract a caller’s square with the first shuffle addition.
#pragma clang fp contract(off)
#endif
    for (int o = 16; o > 0; o >>= 1) {
#if defined(__CUDA_ARCH__)
        ss += __shfl_xor_sync(0xffffffffu, ss, o, 32);
#else
        ss += __shfl_xor(ss, o, 32);
#endif
    }
    return ss;
}

__device__ __forceinline__ float rms_scale(const float* part, int warps, int dim, float eps) {
#if defined(__HIP_PLATFORM_AMD__)
    // Keep the epsilon addition separate even when dim is a power-of-two constant.
#pragma clang fp contract(off)
#endif
    float ss = 0.0f;
    for (int k = 0; k < warps; ++k) ss += part[k];
    return 1.0f / sqrtf(ss / float(dim) + eps);
}

__device__ __forceinline__ float rotate_component(const float* xr, const float* w, int i,
                                                   int n_rot, float theta_scale, float own,
                                                   float scale, const strata::poly::RopeYarn& yarn) {
    if (i >= n_rot) return w ? xr[i] * scale * w[i] : xr[i] * scale;
    const int half = n_rot / 2;
    const int j = i < half ? i : i - half;
    const float theta = own * powf(theta_scale, float(j));
    const float x0 = w ? xr[j] * scale * w[j] : xr[j] * scale;
    const float x1 = w ? xr[j + half] * scale * w[j + half] : xr[j + half] * scale;
    const float interp = yarn.freq_scale * theta;
    float angle = interp;
    if (yarn.ext_factor != 0.0f) {
        const float ramp_y = (float(j) - yarn.corr_low) / fmaxf(0.001f, yarn.corr_high - yarn.corr_low);
        const float ramp = (1.0f - fminf(1.0f, fmaxf(0.0f, ramp_y))) * yarn.ext_factor;
        angle = interp * (1.0f - ramp) + theta * ramp;
    }
    const float c = cosf(angle) * yarn.mscale, s = sinf(angle) * yarn.mscale;
    return i < half ? x0 * c - x1 * s : x0 * s + x1 * c;
}

template<bool Axes>
[[maybe_unused]] static __global__ void batched_rope(const float* __restrict__ x, int x_stride, const float* __restrict__ w,
                                    float* __restrict__ y, int dim, int heads, int n_rot, float theta_scale,
                                    float eps, const long long* __restrict__ turns, strata::poly::RopeYarn yarn,
                                    const int* __restrict__ axes = nullptr, int sections = 1) {
    __shared__ float part[8];
    const size_t head = size_t(blockIdx.z) * heads + blockIdx.x;
    const float* xr = x + head * x_stride;
    float* yr = y + head * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    ss = sum_squares_32(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    const float scale = rms_scale(part, int(blockDim.x) / 32, dim, eps);
    __syncthreads();
    const float own = Axes ? 0.f : float(turns ? turns[size_t(blockIdx.z) * 2] : static_cast<long long>(blockIdx.z));
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float turn = own;
        if constexpr (Axes) {
            if (i < n_rot) {
                const int pair = i % (n_rot / 2);
                turn = float(axes[size_t(blockIdx.z) * 3 + (pair % sections) % 3]);
            }
        }
        yr[i] = rotate_component(xr, w, i, n_rot, theta_scale, turn, scale, yarn);
    }
}

} // namespace herd::yarn::detail
