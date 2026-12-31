#include "imma_u4_experts.hpp"
#include "imma_gr_u4_asym.hpp"
#include "musa_sym_pp.hpp"

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__MUSA_BUILD__)
#include <mma.h>
#endif
#include "herd_rocm_compat.cuh"
#include "rocm_tp3_r8_slice.hpp"
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#else
#include "../../musa-compat/include/herd_musa_fast_math.cuh"
#include "rocm_u4_pf_tile64.hpp"
#if __has_include(<herd/env.hpp>)
#include <herd/env.hpp>
#else
#include "../../core/include/herd/env.hpp"
#endif
#endif

#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#endif
#include <strata/quant/strata-quant-common.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace herd::grouped_moe {
namespace {

__device__ __forceinline__ uint32_t u4_route_float_to_sortable_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

#if defined(__MUSA_BUILD__)
__device__ __forceinline__ void imma_u8_m16n8k16(uint32_t a, uint32_t b, int32_t& c) {
    int32_t ai = static_cast<int32_t>(a);
    int32_t bi = static_cast<int32_t>(b);
    __musa_imma_m16n8k16_mma(&c, &ai, &bi, &c, 0, 0, 0, false, 0, 1);
}
#endif

// Wave G2/G3: Exact 32-lane warp-shuffle block reductions for 128/256/512T on mp_21.
__device__ __forceinline__ float u4_block_max_128_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
}

__device__ __forceinline__ uint32_t u4_block_sum_128_shfl(uint32_t v, uint32_t* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return (sw[0] + sw[1]) + (sw[2] + sw[3]);
}

__device__ __forceinline__ float u4_block_max_512_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    if (tid < 16) {
        float x = sw[tid];
        x = fmaxf(x, __shfl_xor_sync(0xffffu, x, 8));
        x = fmaxf(x, __shfl_xor_sync(0xffffu, x, 4));
        x = fmaxf(x, __shfl_xor_sync(0xffffu, x, 2));
        x = fmaxf(x, __shfl_xor_sync(0xffffu, x, 1));
        if (tid == 0) sw[0] = x;
    }
    __syncthreads();
    return sw[0];
}

__device__ __forceinline__ uint32_t u4_block_sum_512_shfl(uint32_t v, uint32_t* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    if (tid < 16) {
        uint32_t x = sw[tid];
        x += __shfl_xor_sync(0xffffu, x, 8);
        x += __shfl_xor_sync(0xffffu, x, 4);
        x += __shfl_xor_sync(0xffffu, x, 2);
        x += __shfl_xor_sync(0xffffu, x, 1);
        if (tid == 0) sw[0] = x;
    }
    __syncthreads();
    return sw[0];
}

__device__ __forceinline__ float u4_block_max_256_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3])),
                 fmaxf(fmaxf(sw[4], sw[5]), fmaxf(sw[6], sw[7])));
}

__device__ __forceinline__ uint32_t u4_block_sum_256_shfl(uint32_t v, uint32_t* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
}

__device__ __forceinline__ uint64_t u4_shfl_xor_u64(uint64_t v, int lane_mask) {
    uint32_t lo = static_cast<uint32_t>(v & 0xffffffffu);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_xor_sync(0xffffffffu, lo, lane_mask);
    hi = __shfl_xor_sync(0xffffffffu, hi, lane_mask);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

// Wave X2: Zero-shuffle SMEM reduction primitives for mp_21 (eliminates CF-06 cluster mutex + 512 B implicit SMEM).
union U4Red128Smem {
    float f[128];
    uint32_t u[128];
    uint16_t u16[256];
};
static_assert(sizeof(U4Red128Smem) == 512u, "U4Red128Smem must be exactly 512 B");

union U4Red256Smem {
    float f[256];
    uint32_t u[256];
};
static_assert(sizeof(U4Red256Smem) == 1024u, "U4Red256Smem must be exactly 1024 B");

__device__ __forceinline__ float u4_block_max_128_smem(float v, U4Red128Smem& red, float* sw4) {
    const int tid = int(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    (void)red;
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw4[tid >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(sw4[0], sw4[1]), fmaxf(sw4[2], sw4[3]));
#else
    red.f[tid] = v;
    __syncthreads();
    if (tid < 4) {
        const float* p = red.f + tid * 32;
        float m = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) {
            const float mj = fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24]));
            m = fmaxf(m, mj);
        }
        sw4[tid] = m;
    }
    __syncthreads();
    return fmaxf(fmaxf(sw4[0], sw4[1]), fmaxf(sw4[2], sw4[3]));
#endif
}

__device__ __forceinline__ uint32_t u4_block_sum_128_smem(uint32_t v, U4Red128Smem& red, uint32_t* sw4) {
    const int tid = int(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    (void)red;
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw4[tid >> 5] = v;
    __syncthreads();
    return (sw4[0] + sw4[1]) + (sw4[2] + sw4[3]);
#else
    red.u[tid] = v;
    __syncthreads();
    if (tid < 4) {
        const uint32_t* p = red.u + tid * 32;
        uint32_t s = 0u;
#pragma unroll 1
        for (int j = 0; j < 32; ++j) s += p[j];
        sw4[tid] = s;
    }
    __syncthreads();
    return (sw4[0] + sw4[1]) + (sw4[2] + sw4[3]);
#endif
}

__device__ __forceinline__ float u4_block_max_256_smem128(float v, U4Red128Smem& red, float* sw8) {
    const int tid = int(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    (void)red;
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw8[tid >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(fmaxf(sw8[0], sw8[1]), fmaxf(sw8[2], sw8[3])),
                 fmaxf(fmaxf(sw8[4], sw8[5]), fmaxf(sw8[6], sw8[7])));
#else
    if (tid < 128) red.f[tid] = v;
    __syncthreads();
    if (tid >= 128) {
        const int i = tid - 128;
        red.f[i] = fmaxf(red.f[i], v);
    }
    __syncthreads();
    if (tid < 4) {
        const float* p = red.f + tid * 32;
        float m = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) {
            const float mj = fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24]));
            m = fmaxf(m, mj);
        }
        sw8[tid] = m;
    }
    __syncthreads();
    return fmaxf(fmaxf(sw8[0], sw8[1]), fmaxf(sw8[2], sw8[3]));
#endif
}

__device__ __forceinline__ uint32_t u4_block_sum_256_smem128(uint32_t v, U4Red128Smem& red, uint32_t* sw8) {
    const int tid = int(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    (void)red;
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw8[tid >> 5] = v;
    __syncthreads();
    return ((sw8[0] + sw8[1]) + (sw8[2] + sw8[3])) +
           ((sw8[4] + sw8[5]) + (sw8[6] + sw8[7]));
#else
    if (tid < 128) red.u[tid] = v;
    __syncthreads();
    if (tid >= 128) red.u[tid - 128] += v;
    __syncthreads();
    if (tid < 4) {
        const uint32_t* p = red.u + tid * 32;
        uint32_t s = 0u;
#pragma unroll 1
        for (int j = 0; j < 32; ++j) s += p[j];
        sw8[tid] = s;
    }
    __syncthreads();
    return (sw8[0] + sw8[1]) + (sw8[2] + sw8[3]);
#endif
}

__device__ __forceinline__ float u4_block_max_512_smem(float v, U4Red256Smem& red, float* sw16) {
    const int tid = int(threadIdx.x);
    if (tid < 256) red.f[tid] = v;
    __syncthreads();
    if (tid >= 256) {
        const int i = tid - 256;
        red.f[i] = fmaxf(red.f[i], v);
    }
    __syncthreads();
    if (tid < 8) {
        const float* p = red.f + tid * 32;
        float m = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) {
            const float mj = fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24]));
            m = fmaxf(m, mj);
        }
        sw16[tid] = m;
    }
    __syncthreads();
    return fmaxf(fmaxf(fmaxf(sw16[0], sw16[1]), fmaxf(sw16[2], sw16[3])),
                 fmaxf(fmaxf(sw16[4], sw16[5]), fmaxf(sw16[6], sw16[7])));
}

__device__ __forceinline__ uint32_t u4_block_sum_512_smem(uint32_t v, U4Red256Smem& red, uint32_t* sw16) {
    const int tid = int(threadIdx.x);
    if (tid < 256) red.u[tid] = v;
    __syncthreads();
    if (tid >= 256) red.u[tid - 256] += v;
    __syncthreads();
    if (tid < 8) {
        const uint32_t* p = red.u + tid * 32;
        uint32_t s = 0u;
#pragma unroll 1
        for (int j = 0; j < 32; ++j) s += p[j];
        sw16[tid] = s;
    }
    __syncthreads();
    return ((sw16[0] + sw16[1]) + (sw16[2] + sw16[3])) +
           ((sw16[4] + sw16[5]) + (sw16[6] + sw16[7]));
}

__device__ __forceinline__ unsigned int u4_reduce4_u32_smem128(unsigned int v, U4Red128Smem& red) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)red;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
#else
    const int tid = int(threadIdx.x);
    if ((tid & 1) == 0) red.u[tid >> 1] = v;
    __syncthreads();
    if ((tid & 1) == 1) red.u[tid >> 1] += v;
    __syncthreads();
    if ((tid & 3) == 0) v = red.u[tid >> 1] + red.u[(tid >> 1) + 1];
    __syncthreads();
    return v;
#endif
}

__device__ __forceinline__ float u4_reduce4_f32_smem128(float v, U4Red128Smem& red) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)red;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
#else
    const int tid = int(threadIdx.x);
    if ((tid & 1) == 0) red.f[tid >> 1] = v;
    __syncthreads();
    if ((tid & 1) == 1) red.f[tid >> 1] += v;
    __syncthreads();
    if ((tid & 3) == 0) v = red.f[tid >> 1] + red.f[(tid >> 1) + 1];
    __syncthreads();
    return v;
#endif
}

__device__ __forceinline__ void u4_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, uint32_t* s512) {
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

#include "imma_u4_registry_quant.cuh"
#include "imma_u4_dense_decode.cuh"
#include "imma_u4_moe_kernels.cuh"
#include "imma_u4_lmhead_u3.cuh"
#include "imma_u4_moe_prefill.cuh"
} // namespace

#include "imma_u4_host_wrappers.cuh"
} // namespace herd::grouped_moe

#endif // defined(__MUSA_BUILD__)
