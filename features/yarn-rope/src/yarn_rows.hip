#include "yarn_rows.hpp"
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_runtime.h>
#else
#include <hip/hip_runtime.h>
#endif
#include <cstddef>

namespace herd::yarn {
namespace {
// Match the pinned upstream kernel's 32-lane reduction and arithmetic order.
__global__ void batched_rope(const float* __restrict__ x, int x_stride, const float* __restrict__ w,
                             float* __restrict__ y, int dim, int heads, int n_rot, float theta_scale,
                             float eps, const long long* __restrict__ turns, strata::poly::RopeYarn yarn) {
    __shared__ float part[8];
    const size_t head = size_t(blockIdx.z) * heads + blockIdx.x;
    const float* xr = x + head * x_stride;
    float* yr = y + head * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    for (int o = 16; o > 0; o >>= 1) {
#if defined(__CUDA_ARCH__)
        ss += __shfl_xor_sync(0xffffffffu, ss, o, 32);
#else
        ss += __shfl_xor(ss, o, 32);
#endif
    }
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    ss = 0.0f;
    for (int k = 0; k < int(blockDim.x) / 32; ++k) ss += part[k];
    __syncthreads();
    const float scale = 1.0f / sqrtf(ss / float(dim) + eps);
    const float own = float(turns ? turns[size_t(blockIdx.z) * 2] : static_cast<long long>(blockIdx.z));
    const int half = n_rot / 2;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        if (i >= n_rot) {
            yr[i] = w ? xr[i] * scale * w[i] : xr[i] * scale;
            continue;
        }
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
        yr[i] = i < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
}
}

void rotate_rows(const float* x, int x_stride, const float* w, float* y, int dim, int heads,
                 int n_rot, float theta_scale, int rows, float eps, void* stream,
                 const strata::poly::RopeYarn& yarn, const long long* turns) {
    if (rows <= 0) return;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    using Stream = cudaStream_t;
#else
    using Stream = hipStream_t;
#endif
    batched_rope<<<dim3(heads, 1, rows), dim3(dim >= 256 ? 256 : 128), 0,
                   reinterpret_cast<Stream>(stream)>>>(x, x_stride, w, y, dim, heads,
                                                      n_rot, theta_scale, eps, turns, yarn);
}
}
