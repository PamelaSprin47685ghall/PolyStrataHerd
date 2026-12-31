#include "imma_repack.hpp"

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__MUSA_BUILD__)
#include <mma.h>
#endif
#include "herd_rocm_compat.cuh"
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#include "musa_sym_pp.hpp"
#else
#include "../../musa-compat/include/herd_musa_fast_math.cuh"
#endif

#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#endif
#include <strata/quant/strata-quant-common.h>
#include <herd/env.hpp>
#include "../../turboquant-kv/include/idx_pool_quant.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace herd::grouped_moe {
namespace {

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
inline void check_tp3_launch(const char* operation) {
    if (const auto error = hipGetLastError(); error != hipSuccess)
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(error));
}
#endif

// Wave G2: Exact warp-shuffle block reductions (32-lane subwarp on MUSA mp_21; bit-exact, 1 barrier vs 2x16-loops).
__device__ __forceinline__ float imma_block_max_128_shfl(float v, float* sw) {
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

__device__ __forceinline__ uint32_t imma_block_sum_u_128_shfl(uint32_t v, uint32_t* sw) {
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

__device__ __forceinline__ float imma_block_max_256_shfl(float v, float* sw) {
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

__device__ __forceinline__ uint32_t imma_block_sum_u_256_shfl(uint32_t v, uint32_t* sw) {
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

__device__ __forceinline__ float imma_block_sum_f_256_shfl(float v, float* sw) {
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

__device__ __forceinline__ float imma_block_max_512_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    float m = sw[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) m = fmaxf(m, sw[i]);
    return m;
}

__device__ __forceinline__ float imma_block_sum_f_512_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    float s = sw[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) s += sw[i];
    return s;
}

__device__ __forceinline__ uint32_t imma_block_sum_u_512_shfl(uint32_t v, uint32_t* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    uint32_t s = sw[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) s += sw[i];
    return s;
}

// Wave X2 + Wave X3.5: Zero-shuffle, zero-ballot, ZERO-local-array SMEM tree reductions for MTT S80 (mp_21).
// Eliminates mp_21 __shfl_* MUTEX_LOCK_CLUSTER + 512 B implicit LMEM pool AND u[8] stack spills (<=5 VGPR, 0 B LMEM).
// Float tree pairing matches __shfl_xor_sync(off=16,8,4,2,1) bit-for-bit (0-ULP exact).
__device__ __forceinline__ float imma_tree32_max_f(const float* p) {
    float m = p[0];
#pragma unroll 1
    for (int i = 1; i < 32; ++i) m = fmaxf(m, p[i]);
    return m;
}

__device__ __forceinline__ float imma_tree32_sum_f(const float* p) {
    auto g4 = [p](int j) -> float {
        return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
    };
    const float e0 = g4(0) + g4(4);
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    const float e1 = g4(2) + g4(6);
    const float even = e0 + e1;
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    const float o0 = g4(1) + g4(5);
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    const float o1 = g4(3) + g4(7);
    return even + (o0 + o1);
}

__device__ __forceinline__ float imma_tree32_sqsum_f(const float* p) {
    auto g4 = [p](int j) -> float {
        const float a = p[j], b = p[j + 16], c = p[j + 8], d = p[j + 24];
        return (a * a + b * b) + (c * c + d * d);
    };
    const float e0 = g4(0) + g4(4);
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    const float e1 = g4(2) + g4(6);
    const float even = e0 + e1;
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    const float o0 = g4(1) + g4(5);
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    const float o1 = g4(3) + g4(7);
    return even + (o0 + o1);
}

__device__ __forceinline__ uint32_t imma_tree32_sum_u(const uint32_t* p) {
    uint32_t s = 0u;
#pragma unroll 1
    for (int i = 0; i < 32; ++i) s += p[i];
    return s;
}

__device__ __forceinline__ float imma_block_max_256_smem(float v, float* s256, float* sw8) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) sw8[tid] = imma_tree32_max_f(s256 + tid * 32);
    __syncthreads();
    return fmaxf(fmaxf(fmaxf(sw8[0], sw8[1]), fmaxf(sw8[2], sw8[3])),
                 fmaxf(fmaxf(sw8[4], sw8[5]), fmaxf(sw8[6], sw8[7])));
}

__device__ __forceinline__ uint32_t imma_block_sum_u_256_smem(uint32_t v, uint32_t* s256, uint32_t* sw8) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) sw8[tid] = imma_tree32_sum_u(s256 + tid * 32);
    __syncthreads();
    return ((sw8[0] + sw8[1]) + (sw8[2] + sw8[3])) + ((sw8[4] + sw8[5]) + (sw8[6] + sw8[7]));
}

__device__ __forceinline__ float imma_block_sum_f_256_smem(float v, float* s256, float* sw8) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) sw8[tid] = imma_tree32_sum_f(s256 + tid * 32);
    __syncthreads();
    return ((sw8[0] + sw8[1]) + (sw8[2] + sw8[3])) + ((sw8[4] + sw8[5]) + (sw8[6] + sw8[7]));
}

__device__ __forceinline__ float imma_block_max_256_half_smem(float v, float* s128, float* sw4) {
    const int tid = int(threadIdx.x);
    if (tid < 128) s128[tid] = v;
    __syncthreads();
    if (tid >= 128) s128[tid - 128] = fmaxf(s128[tid - 128], v);
    __syncthreads();
    if (tid < 4) sw4[tid] = imma_tree32_max_f(s128 + tid * 32);
    __syncthreads();
    return fmaxf(fmaxf(sw4[0], sw4[1]), fmaxf(sw4[2], sw4[3]));
}

__device__ __forceinline__ uint32_t imma_block_sum_u_256_half_smem(uint32_t v, uint32_t* s128, uint32_t* sw4) {
    const int tid = int(threadIdx.x);
    if (tid < 128) s128[tid] = v;
    __syncthreads();
    if (tid >= 128) s128[tid - 128] += v;
    __syncthreads();
    if (tid < 4) sw4[tid] = imma_tree32_sum_u(s128 + tid * 32);
    __syncthreads();
    return (sw4[0] + sw4[1]) + (sw4[2] + sw4[3]);
}

__device__ __forceinline__ void imma_reduce4_u32_smem(unsigned int& v, uint32_t* s256) {
#if defined(__MUSA_BUILD__) || defined(__MUSA_ARCH__)
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if ((tid & 3) == 0) {
        v = (s256[tid] + s256[tid + 1]) + (s256[tid + 2] + s256[tid + 3]);
    }
    __syncthreads();
#elif defined(__HIP_DEVICE_COMPILE__)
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

__device__ __forceinline__ void imma_reduce4_u32_pair_smem(
    unsigned int& a, unsigned int& b, uint32_t* s512) {
#if defined(__MUSA_BUILD__) || defined(__MUSA_ARCH__)
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
        const int o = 256 + tid;
        b = (s512[o] + s512[o + 1]) + (s512[o + 2] + s512[o + 3]);
    }
    __syncthreads();
#elif defined(__HIP_DEVICE_COMPILE__)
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
        const int o = 256 + tid;
        b = (s512[o] + s512[o + 1]) + (s512[o + 2] + s512[o + 3]);
    }
    __syncthreads();
#endif
}

template <int BLOCK_T>
__device__ __forceinline__ void imma_reduce4_u32_pair_smem_n(
    unsigned int& a, unsigned int& b, uint32_t* s_pair) {
#if defined(__MUSA_BUILD__) || defined(__MUSA_ARCH__)
    const int tid = int(threadIdx.x);
    s_pair[tid] = a;
    s_pair[BLOCK_T + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (s_pair[tid] + s_pair[tid + 1]) + (s_pair[tid + 2] + s_pair[tid + 3]);
        const int o = BLOCK_T + tid;
        b = (s_pair[o] + s_pair[o + 1]) + (s_pair[o + 2] + s_pair[o + 3]);
    }
    __syncthreads();
#elif defined(__HIP_DEVICE_COMPILE__)
    (void)s_pair;
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
#else
    const int tid = int(threadIdx.x);
    s_pair[tid] = a;
    s_pair[BLOCK_T + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (s_pair[tid] + s_pair[tid + 1]) + (s_pair[tid + 2] + s_pair[tid + 3]);
        const int o = BLOCK_T + tid;
        b = (s_pair[o] + s_pair[o + 1]) + (s_pair[o + 2] + s_pair[o + 3]);
    }
    __syncthreads();
#endif
}

// 0-ballot, 0-atomic, 0-data-race 128-lane boolean OR across 256T (2 half-heads or half_only=true).
__device__ __forceinline__ bool imma_any_bad_128_smem(
    bool is_bad, uint8_t* bad256, uint32_t* sw_bad8, int tid, bool half_only) {
    const int wsub = tid >> 7;
    const int lane = tid & 127;
    bad256[tid] = is_bad ? uint8_t(1u) : uint8_t(0u);
    __syncthreads();
    const uint32_t* b32 = reinterpret_cast<const uint32_t*>(bad256);
    if (lane < 4) {
        const int base = wsub * 32 + lane * 8;
        uint32_t m = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) m |= b32[base + i];
        sw_bad8[wsub * 4 + lane] = m;
    }
    __syncthreads();
    const int rsub = half_only ? 0 : wsub;
    const uint32_t any_m = sw_bad8[rsub * 4 + 0] | sw_bad8[rsub * 4 + 1]
                         | sw_bad8[rsub * 4 + 2] | sw_bad8[rsub * 4 + 3];
    __syncthreads();
    return any_m != 0u;
}

// 0-shuffle 7-stage in-place SMEM H128 butterfly (bit-exact; all barriers outside `if (active)`).
__device__ __forceinline__ float imma_wht128_smem_inplace(
    float* sv128, float x, int lane, bool active) {
#pragma unroll
    for (int st = 1; st <= 64; st <<= 1) {
        if (active) sv128[lane] = x;
        __syncthreads();
        if (active) {
            const float peer = sv128[lane ^ st];
            x = (lane & st) ? (peer - x) : (x + peer);
        }
        __syncthreads();
    }
    return x;
}

#include "imma_repack_quant.cuh"
#include "imma_repack_router_gr.cuh"
#include "imma_repack_gdn_mixed.cuh"
#include "imma_repack_prefill.cuh"
#include "imma_repack_host_wrappers.cuh"
} // namespace herd::grouped_moe

extern "C" __attribute__((visibility("default")))
bool herd_imma_gdn_conv_sibling_tree_arm(int rows) noexcept {
    if (rows != 3 && rows != 4) {
        herd::grouped_moe::g_imma_gdn_conv_sibling_tree_arm.armed = false;
        herd::grouped_moe::g_imma_gdn_conv_sibling_tree_arm.rows = 0;
        return false;
    }
    herd::grouped_moe::g_imma_gdn_conv_sibling_tree_arm.armed = true;
    herd::grouped_moe::g_imma_gdn_conv_sibling_tree_arm.rows = rows;
    return true;
}

extern "C" __attribute__((visibility("default")))
void herd_imma_gdn_conv_sibling_tree_disarm() noexcept {
    herd::grouped_moe::g_imma_gdn_conv_sibling_tree_arm.armed = false;
    herd::grouped_moe::g_imma_gdn_conv_sibling_tree_arm.rows = 0;
}

#else

extern "C" __attribute__((visibility("default")))
bool herd_imma_gdn_conv_sibling_tree_arm(int) noexcept {
    return false;
}

extern "C" __attribute__((visibility("default")))
void herd_imma_gdn_conv_sibling_tree_disarm() noexcept {}

#endif
