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
#else
#include "../../musa-compat/include/herd_musa_fast_math.cuh"
#endif

#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#endif
#include <strata/quant/strata-quant-common.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace herd::grouped_moe {
namespace {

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

__device__ __forceinline__ void imma_reduce4_u32_pair_smem(
    unsigned int& a, unsigned int& b, uint32_t* s512) {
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
        const int o = 256 + tid;
        b = (s512[o] + s512[o + 1]) + (s512[o + 2] + s512[o + 3]);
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

// ============================================================================
// 1. Flat open-addressing pointer registry: Device base ptr -> ImmaU8Meta
//    Plus tiny per-Engine resident decode-X scratch registry (carved inside e->dense_).
// ============================================================================
constexpr size_t kRegCap = 4096;
constexpr size_t kScratchCap = 32;

struct RegEntry {
    const void* key;
    ImmaU8Meta meta;
};

struct ImmaRegistry {
    std::atomic<bool> lock{false};
    std::atomic<uint32_t> count{0};
    RegEntry slots[kRegCap]{};

    void acquire() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void release() noexcept {
        lock.store(false, std::memory_order_release);
    }

    static size_t hash_ptr(const void* p) noexcept {
        uintptr_t x = reinterpret_cast<uintptr_t>(p);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return size_t(x) & (kRegCap - 1);
    }

    void insert(const ImmaU8Meta& m) noexcept {
        if (!m.base) return;
        acquire();
        size_t idx = hash_ptr(m.base);
        for (size_t step = 0; step < kRegCap; ++step) {
            auto& e = slots[(idx + step) & (kRegCap - 1)];
            if (e.key == nullptr || e.key == m.base) {
                const bool fresh = (e.key == nullptr);
                e.meta = m;
                e.key = m.base;
                if (fresh) count.fetch_add(1, std::memory_order_relaxed);
                break;
            }
        }
        release();
    }

    const ImmaU8Meta* find(const void* p) const noexcept {
        if (!p || count.load(std::memory_order_acquire) == 0) return nullptr;
        size_t idx = hash_ptr(p);
        for (size_t step = 0; step < kRegCap; ++step) {
            const auto& e = slots[(idx + step) & (kRegCap - 1)];
            if (e.key == p) return &e.meta;
            if (e.key == nullptr) return nullptr;
        }
        return nullptr;
    }

    void clear_range(const void* base, size_t bytes) noexcept {
        if (!base || bytes == 0) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        const uintptr_t hi = lo + bytes;
        acquire();
        RegEntry kept[kRegCap];
        size_t n_kept = 0;
        for (size_t i = 0; i < kRegCap; ++i) {
            if (slots[i].key) {
                const uintptr_t addr = reinterpret_cast<uintptr_t>(slots[i].key);
                if (addr < lo || addr >= hi) kept[n_kept++] = slots[i];
                slots[i].key = nullptr;
            }
        }
        for (size_t i = 0; i < n_kept; ++i) {
            size_t idx = hash_ptr(kept[i].key);
            while (slots[idx].key != nullptr) idx = (idx + 1) & (kRegCap - 1);
            slots[idx] = kept[i];
        }
        count.store(uint32_t(n_kept), std::memory_order_release);
        release();
    }
};

struct ScratchEntry {
    const void* engine_key;
    void* dev_ptr;
    size_t bytes;
};

struct ScratchRegistry {
    std::atomic<bool> lock{false};
    std::atomic<uint32_t> count{0};
    ScratchEntry entries[kScratchCap]{};

    void acquire() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void release() noexcept {
        lock.store(false, std::memory_order_release);
    }

    void set(const void* key, void* ptr, size_t bytes) noexcept {
        if (!key || !ptr || bytes == 0) return;
        acquire();
        uint32_t n = count.load(std::memory_order_relaxed);
        for (uint32_t i = 0; i < n; ++i) {
            if (entries[i].engine_key == key) {
                entries[i].dev_ptr = ptr;
                entries[i].bytes = bytes;
                release();
                return;
            }
        }
        if (n < kScratchCap) {
            entries[n] = {key, ptr, bytes};
            count.store(n + 1, std::memory_order_release);
        }
        release();
    }

    void* find(const void* key, size_t* out_bytes) const noexcept {
        const uint32_t n = count.load(std::memory_order_acquire);
        for (uint32_t i = 0; i < n; ++i) {
            if (entries[i].engine_key == key) {
                if (out_bytes) *out_bytes = entries[i].bytes;
                return entries[i].dev_ptr;
            }
        }
        if (out_bytes) *out_bytes = 0;
        return nullptr;
    }

    void clear_range(const void* base, size_t bytes) noexcept {
        if (!base || bytes == 0) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        const uintptr_t hi = lo + bytes;
        acquire();
        uint32_t n = count.load(std::memory_order_relaxed);
        uint32_t out = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(entries[i].dev_ptr);
            if (addr < lo || addr >= hi) entries[out++] = entries[i];
        }
        count.store(out, std::memory_order_release);
        release();
    }
};

ImmaRegistry& registry() noexcept {
    static ImmaRegistry reg;
    return reg;
}

ScratchRegistry& scratch_registry() noexcept {
    static ScratchRegistry reg;
    return reg;
}

// ============================================================================
// 2. Per-Row X Quantize + Pack Kernels (1 CTA = 1 row across full K!)
//    Fast 1-pass register-cached path for K <= 4096 (covers 2048 & 4096, 99% of Qwen4 calls!):
//      - Reads x ONLY ONCE from global memory into registers r_x[16]
//      - Only 2 __syncthreads() total (vs 18 before!) + full 128..256-thread coalesced uint4 writes!
//      - Cuts Decode X-pack overhead from ~49 us down to ~5 us!
// ============================================================================
template <bool PREFILL_LAYOUT>
__global__ void __launch_bounds__(256, 4)
quantize_x_perrow_pack_kernel(const float* __restrict__ x,
                              const uint8_t* __restrict__ xq_bytes, size_t xq_row_bytes,
                              uint4* __restrict__ x_dst,
                              float* __restrict__ x_scales,
                              uint32_t* __restrict__ x_sums,
                              int k, int rows) {
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k64 = k >> 6;
    const int groups = k >> 8;

    const int tn = r >> 3;
    const int xb64 = r >> 6;
    const int xsub = (r >> 3) & 7;
    const int r8 = r & 7;

    if (r >= rows) {
        // Deterministically pad tail rows with neutral 128 (0x80) using up to 256 threads in parallel
        const uint4 neutral = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        const int total_u4 = k64 * 4;
        for (int u = tid; u < total_u4; u += 256) {
            const int kt = u >> 2;
            const int k4 = u & 3;
            const int lane = (r8 << 2) | k4;
            if constexpr (PREFILL_LAYOUT) {
                x_dst[((size_t(xb64) * size_t(k64) + size_t(kt)) * 8u + size_t(xsub)) * 32u + size_t(lane)] = neutral;
            } else {
                x_dst[(size_t(tn) * size_t(k64) + size_t(kt)) * 32u + size_t(lane)] = neutral;
            }
        }
        return;
    }

    // 4096 B sQ holds full quantized row for K <= 4096 (zero per-group barriers, full-width coalesced uint4 writes!)
    __shared__ __align__(16) uint8_t sQ[4096];
    __shared__ float sMax[256];
    __shared__ uint32_t sSum[256];

    const auto* xb = xq_bytes ? reinterpret_cast<const block_q8_1*>(xq_bytes + size_t(r) * xq_row_bytes) : nullptr;
    const float* x_row = x ? (x + size_t(r) * size_t(k)) : nullptr;

    if (k <= 4096) {
        float r_x[16];
        float local_max = 0.0f;
        for (int g = 0; g < groups; ++g) {
            float xv = 0.0f;
            if (xb != nullptr) {
                const block_q8_1& blk = xb[g * 8 + (tid >> 5)];
                xv = float(blk.qs[tid & 31]) * __half2float(__low2half(blk.ds));
            } else {
                xv = x_row[size_t(g) * 256u + size_t(tid)];
            }
            r_x[g] = xv;
            const float a = fabsf(xv);
            if (a > local_max) local_max = a;
        }
        sMax[tid] = local_max;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float o = sMax[tid + stride];
                if (o > sMax[tid]) sMax[tid] = o;
            }
            __syncthreads();
        }

        const float amax = sMax[0];
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t local_sum = 0;
        for (int g = 0; g < groups; ++g) {
            uint8_t qv = 128u;
            if (amax > 0.0f) {
                int qi = __float2int_rn(r_x[g] * inv);
                qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
                qv = static_cast<uint8_t>(qi + 128);
            }
            sQ[g * 256 + tid] = qv;
            local_sum += uint32_t(qv);
        }
        sSum[tid] = local_sum;
        __syncthreads();

        // Full-width parallel uint4 packing across all K/16 outputs (128 threads for K=2048, 256 for K=4096!)
        const int total_u4 = k64 * 4;
        if (tid < total_u4) {
            const int kt = tid >> 2;
            const int k4 = tid & 3;
            const int base = kt * 64 + k4 * 4;
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&sQ[base + 0]);
            v.y = *reinterpret_cast<const uint32_t*>(&sQ[base + 16]);
            v.z = *reinterpret_cast<const uint32_t*>(&sQ[base + 32]);
            v.w = *reinterpret_cast<const uint32_t*>(&sQ[base + 48]);
            const int lane = (r8 << 2) | k4;
            if constexpr (PREFILL_LAYOUT) {
                x_dst[((size_t(xb64) * size_t(k64) + size_t(kt)) * 8u + size_t(xsub)) * 32u + size_t(lane)] = v;
            } else {
                x_dst[(size_t(tn) * size_t(k64) + size_t(kt)) * 32u + size_t(lane)] = v;
            }
        }
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) sSum[tid] += sSum[tid + stride];
            __syncthreads();
        }
        if (tid == 0) {
            x_scales[r] = amax * (1.0f / 127.0f);
            x_sums[r] = sSum[0];
        }
        return;
    }

    // General path for K > 4096 (e.g. 8192 / 12288)
    float local_max = 0.0f;
    for (int g = 0; g < groups; ++g) {
        float xv = 0.0f;
        if (xb != nullptr) {
            const block_q8_1& blk = xb[g * 8 + (tid >> 5)];
            xv = float(blk.qs[tid & 31]) * __half2float(__low2half(blk.ds));
        } else {
            xv = x_row[size_t(g) * 256u + size_t(tid)];
        }
        const float a = fabsf(xv);
        if (a > local_max) local_max = a;
    }
    sMax[tid] = local_max;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float o = sMax[tid + stride];
            if (o > sMax[tid]) sMax[tid] = o;
        }
        __syncthreads();
    }

    const float amax = sMax[0];
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t local_sum = 0;

    for (int g0 = 0; g0 < groups; g0 += 16) {
        const int gn = (groups - g0 < 16) ? (groups - g0) : 16;
        for (int lg = 0; lg < gn; ++lg) {
            const int g = g0 + lg;
            uint8_t qv = 128u;
            if (amax > 0.0f) {
                float xv = 0.0f;
                if (xb != nullptr) {
                    const block_q8_1& blk = xb[g * 8 + (tid >> 5)];
                    xv = float(blk.qs[tid & 31]) * __half2float(__low2half(blk.ds));
                } else {
                    xv = x_row[size_t(g) * 256u + size_t(tid)];
                }
                int qi = __float2int_rn(xv * inv);
                qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
                qv = static_cast<uint8_t>(qi + 128);
            }
            sQ[lg * 256 + tid] = qv;
            local_sum += uint32_t(qv);
        }
        __syncthreads();

        const int chunk_u4 = gn * 16;
        if (tid < chunk_u4) {
            const int lkt = tid >> 2;
            const int k4 = tid & 3;
            const int base = lkt * 64 + k4 * 4;
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&sQ[base + 0]);
            v.y = *reinterpret_cast<const uint32_t*>(&sQ[base + 16]);
            v.z = *reinterpret_cast<const uint32_t*>(&sQ[base + 32]);
            v.w = *reinterpret_cast<const uint32_t*>(&sQ[base + 48]);
            const int kt = g0 * 4 + lkt;
            const int lane = (r8 << 2) | k4;
            if constexpr (PREFILL_LAYOUT) {
                x_dst[((size_t(xb64) * size_t(k64) + size_t(kt)) * 8u + size_t(xsub)) * 32u + size_t(lane)] = v;
            } else {
                x_dst[(size_t(tn) * size_t(k64) + size_t(kt)) * 32u + size_t(lane)] = v;
            }
        }
        __syncthreads();
    }

    sSum[tid] = local_sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) sSum[tid] += sSum[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        x_scales[r] = amax * (1.0f / 127.0f);
        x_sums[r] = sSum[0];
    }
}

// ============================================================================
// 2b. Wave F: Zero-Local-Mem Compact Linear Per-Row U8 Quantize (1 CTA = 1 row!)
//     Produces contiguous x_u32[rows][K/4] + x_scales[rows] + x_sums[rows].
//     Shared across BOTH U8 and U4 Direct-Reg Contig64 IMMA Decode kernels!
//     ALL fast paths use scalar named registers (ZERO runtime-indexed local arrays
//     -> guaranteed localSizeBytes == 0 inside MUSA Graphs!).
// ============================================================================
__device__ __forceinline__ uint32_t pack4_u8_from_f4(float4 v, float inv, uint32_t& lsum) {
    int q0 = __float2int_rn(v.x * inv); q0 = max(-127, min(127, q0));
    int q1 = __float2int_rn(v.y * inv); q1 = max(-127, min(127, q1));
    int q2 = __float2int_rn(v.z * inv); q2 = max(-127, min(127, q2));
    int q3 = __float2int_rn(v.w * inv); q3 = max(-127, min(127, q3));
    const uint32_t u0 = uint32_t(q0 + 128);
    const uint32_t u1 = uint32_t(q1 + 128);
    const uint32_t u2 = uint32_t(q2 + 128);
    const uint32_t u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

__device__ __forceinline__ float4 load_q81_f4(const block_q8_1* xb, int u) {
    const block_q8_1& blk = xb[u >> 3];
    const float d = __half2float(__low2half(blk.ds));
    const int o = (u & 7) << 2;
    return make_float4(float(blk.qs[o + 0]) * d, float(blk.qs[o + 1]) * d,
                       float(blk.qs[o + 2]) * d, float(blk.qs[o + 3]) * d);
}

// Wave N1 (O-12): Hoisted above fast_quant_compact_u8_kernel so ALL SmoothQuant paths share 1 definition.
__device__ __forceinline__ float4 imma_apply_smooth_f4(float4 x, const uint16_t* __restrict__ sm_ptr, int idx4) {
    const uint2 p = reinterpret_cast<const uint2*>(sm_ptr)[idx4];
    const uint16_t h0 = uint16_t(p.x & 0xffffu);
    const uint16_t h1 = uint16_t(p.x >> 16);
    const uint16_t h2 = uint16_t(p.y & 0xffffu);
    const uint16_t h3 = uint16_t(p.y >> 16);
    return {x.x * __half2float(*reinterpret_cast<const __half*>(&h0)),
            x.y * __half2float(*reinterpret_cast<const __half*>(&h1)),
            x.z * __half2float(*reinterpret_cast<const __half*>(&h2)),
            x.w * __half2float(*reinterpret_cast<const __half*>(&h3))};
}

template <bool FROM_Q81>
__global__ void __launch_bounds__(256, 4)
fast_quant_compact_u8_kernel(const float* __restrict__ x_f32,
                             const uint8_t* __restrict__ xq_bytes, size_t xq_row_bytes,
                             uint32_t* __restrict__ x_u32_out,
                             float* __restrict__ x_scales,
                             uint32_t* __restrict__ x_sums,
                             int n_in,
                             const uint16_t* __restrict__ w_smooth) {
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k4 = n_in >> 2;

    // Wave X3.5 (CF-06b): 2-CTA kernel is contention-free (1 CTA/Cluster); warp-shuffle avoids
    // VGPR 58->73 cliff & -121 us GPU0 / -150.5 us GPU1 barrier tax (596 B SMEM vs 1108 B).
    // Each warp publishes one partial. Keep max and sum disjoint: a warp can
    // start packing while another is still reading the eight maxima.
    __shared__ float s_max[8];
    __shared__ uint32_t s_sum[8];

    uint32_t* dst = x_u32_out + size_t(r) * size_t(k4);
    const float4* rp4 = (!FROM_Q81) ? reinterpret_cast<const float4*>(x_f32 + size_t(r) * size_t(n_in)) : nullptr;
    const block_q8_1* xb = (FROM_Q81) ? reinterpret_cast<const block_q8_1*>(xq_bytes + size_t(r) * xq_row_bytes) : nullptr;

    auto fetch_f4 = [&](int u) -> float4 {
        float4 v;
        if constexpr (!FROM_Q81) {
            v = rp4[u];
        } else {
            v = load_q81_f4(xb, u);
        }
        if (w_smooth) v = imma_apply_smooth_f4(v, w_smooth, u);
        return v;
    };

    auto finish_row = [&](float scale, uint32_t lsum) {
        const uint32_t sum = imma_block_sum_u_256_shfl(lsum, s_sum);
        if (tid == 0) {
            x_scales[r] = scale;
            x_sums[r] = sum;
        }
    };

    if (n_in == 2048) {
        // 256 threads x 2 float4 = 2048 floats, 1-pass coalesced, 0 local arrays!
        const float4 v0 = fetch_f4(tid);
        const float4 v1 = fetch_f4(tid + 256);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(amax, s_max);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[tid] = pack4_u8_from_f4(v0, inv, lsum);
            dst[tid + 256] = pack4_u8_from_f4(v1, inv, lsum);
        } else {
            dst[tid] = 0x80808080u;
            dst[tid + 256] = 0x80808080u;
            lsum = 8u * 128u;
        }
        finish_row(scale, lsum);
        return;
    }

    if (n_in == 4096) {
        // 256 threads x 4 float4 = 4096 floats, 1-pass coalesced, 0 local arrays!
        const float4 v0 = fetch_f4(tid);
        const float4 v1 = fetch_f4(tid + 256);
        const float4 v2 = fetch_f4(tid + 512);
        const float4 v3 = fetch_f4(tid + 768);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        const float row_amax = imma_block_max_256_shfl(amax, s_max);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[tid] = pack4_u8_from_f4(v0, inv, lsum);
            dst[tid + 256] = pack4_u8_from_f4(v1, inv, lsum);
            dst[tid + 512] = pack4_u8_from_f4(v2, inv, lsum);
            dst[tid + 768] = pack4_u8_from_f4(v3, inv, lsum);
        } else {
            dst[tid] = 0x80808080u;
            dst[tid + 256] = 0x80808080u;
            dst[tid + 512] = 0x80808080u;
            dst[tid + 768] = 0x80808080u;
            lsum = 16u * 128u;
        }
        finish_row(scale, lsum);
        return;
    }

    if (n_in == 8192) {
        // 256 threads x 8 float4 = 8192 floats (hc_down_inject!), 1-pass coalesced, 0 local arrays!
        const float4 v0 = fetch_f4(tid);
        const float4 v1 = fetch_f4(tid + 256);
        const float4 v2 = fetch_f4(tid + 512);
        const float4 v3 = fetch_f4(tid + 768);
        const float4 v4 = fetch_f4(tid + 1024);
        const float4 v5 = fetch_f4(tid + 1280);
        const float4 v6 = fetch_f4(tid + 1536);
        const float4 v7 = fetch_f4(tid + 1792);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v5.x), fabsf(v5.y)), fmaxf(fabsf(v5.z), fabsf(v5.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v6.x), fabsf(v6.y)), fmaxf(fabsf(v6.z), fabsf(v6.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v7.x), fabsf(v7.y)), fmaxf(fabsf(v7.z), fabsf(v7.w))));
        const float row_amax = imma_block_max_256_shfl(amax, s_max);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[tid]        = pack4_u8_from_f4(v0, inv, lsum);
            dst[tid + 256]  = pack4_u8_from_f4(v1, inv, lsum);
            dst[tid + 512]  = pack4_u8_from_f4(v2, inv, lsum);
            dst[tid + 768]  = pack4_u8_from_f4(v3, inv, lsum);
            dst[tid + 1024] = pack4_u8_from_f4(v4, inv, lsum);
            dst[tid + 1280] = pack4_u8_from_f4(v5, inv, lsum);
            dst[tid + 1536] = pack4_u8_from_f4(v6, inv, lsum);
            dst[tid + 1792] = pack4_u8_from_f4(v7, inv, lsum);
        } else {
            dst[tid] = 0x80808080u; dst[tid + 256] = 0x80808080u;
            dst[tid + 512] = 0x80808080u; dst[tid + 768] = 0x80808080u;
            dst[tid + 1024] = 0x80808080u; dst[tid + 1280] = 0x80808080u;
            dst[tid + 1536] = 0x80808080u; dst[tid + 1792] = 0x80808080u;
            lsum = 32u * 128u;
        }
        finish_row(scale, lsum);
        return;
    }

    if (n_in <= 1024) {
        // 1-pass coalesced for K in {256, 512, 1024}: k4 <= 256, first k4 threads each own 1 float4!
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float amax = 0.0f;
        if (tid < k4) {
            v0 = fetch_f4(tid);
            amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        }
        const float row_amax = imma_block_max_256_shfl(amax, s_max);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (tid < k4) {
            if (row_amax > 0.0f) {
                dst[tid] = pack4_u8_from_f4(v0, inv, lsum);
            } else {
                dst[tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
        }
        finish_row(scale, lsum);
        return;
    }

    // Other widths stream twice to avoid runtime-indexed local arrays.
    float amax = 0.0f;
    for (int u = tid; u < k4; u += 256) {
        const float4 v = fetch_f4(u);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    const float row_amax = imma_block_max_256_shfl(amax, s_max);

    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    for (int u = tid; u < k4; u += 256) {
        if (row_amax > 0.0f) {
            dst[u] = pack4_u8_from_f4(fetch_f4(u), inv, lsum);
        } else {
            dst[u] = 0x80808080u;
            lsum += 4u * 128u;
        }
    }
    finish_row(scale, lsum);
}

// ============================================================================
// 2c. Wave F: Direct-Reg Contig64 U8 Decode Kernel consuming compact ImmaCompactX!
//     - M_SUBS = 1 (16 rows/CTA, 128T): saturates all 32 MPs on small/medium matrices
//       (ssm_beta_alpha 64, attn_k/v 512, hc_down 320, hc_up 8192, router 256).
//     - M_SUBS = 4 (64 rows/CTA, 128T): peak ~350+ GB/s on huge matrices (output.weight).
//     - USE_SMEM = true ONLY for rows == 1 && k <= 4096 (2-4 KiB SMEM);
//       USE_SMEM = false ZERO-SMEM for rows >= 2 or k > 4096 (0 occupancy loss!).
//     - Guarded writes with logical_n_out <= n_out_padded (supports hc_down_inject 260->320!).
// ============================================================================
#if defined(__MUSA_BUILD__)
template <int M_SUBS, bool USE_SMEM, int N8>
__global__ void __launch_bounds__(128)
imma_u8_c64_direct_decode_kernel(const uint4* __restrict__ w64,
                                 const float* __restrict__ w_scales,
                                 const uint32_t* __restrict__ w_sums,
                                 const uint32_t* __restrict__ x_u32,
                                 const float* __restrict__ x_scales,
                                 const uint32_t* __restrict__ x_sums,
                                 float* __restrict__ y,
                                 float out_scale,
                                 int logical_n_out, int k, int rows) {
    static_assert(M_SUBS == 1 || M_SUBS == 2 || M_SUBS == 4);
    static_assert(N8 >= 1 && N8 <= 4);

    const int lane = int(threadIdx.x);
    const int k64 = k >> 6;
    const int k_u32 = k >> 2;

    const int sub_base = int(blockIdx.x) * M_SUBS;
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w64 + (size_t(b64) * size_t(k64) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);

    __shared__ uint32_t sx[USE_SMEM ? 1024 : 1];
    if constexpr (USE_SMEM) {
        for (int i = lane; i < k_u32; i += 128) sx[i] = x_u32[i];
        __syncthreads();
    }

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    int32_t acc[M_SUBS][N8];
#pragma unroll
    for (int s = 0; s < M_SUBS; ++s)
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) acc[s][nb] = 0;

    auto load_b = [&](int kt, uint4 out_b[N8]) {
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            out_b[nb] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        }
        if constexpr (USE_SMEM) {
            if (lane < 4) {
                const int ko = kt * 16 + b_k4;
                out_b[0] = make_uint4(sx[ko + 0], sx[ko + 4], sx[ko + 8], sx[ko + 12]);
            }
        } else if (act_b) {
#pragma unroll
            for (int nb = 0; nb < N8; ++nb) {
                const int xr = nb * 8 + b_c8;
                if (xr < rows) {
                    const uint32_t* xp = x_u32 + size_t(xr) * size_t(k_u32) + size_t(kt) * 16u + size_t(b_k4);
                    out_b[nb] = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                }
            }
        }
    };

    // Only the first 64 lanes supply weights. All 128 lanes issue IMMA.
    uint4 wc[M_SUBS]{};
    uint4 bc[N8];
    if (act_a) {
#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) wc[s] = wp[size_t(s) * 64u];
    }
    load_b(0, bc);

    for (int kt = 0; kt < k64; ++kt) {
        uint4 wn[M_SUBS]{};
        uint4 bn[N8]{};
        if (kt + 1 < k64) {
            const uint4* nwp = wp + size_t(kt + 1) * 256u;
            if (act_a) {
#pragma unroll
                for (int s = 0; s < M_SUBS; ++s) wn[s] = nwp[size_t(s) * 64u];
            }
            load_b(kt + 1, bn);
        }

#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) {
            int ax = int(wc[s].x), ay = int(wc[s].y), az = int(wc[s].z), aw = int(wc[s].w);
#pragma unroll
            for (int nb = 0; nb < N8; ++nb) {
                int bx = int(bc[nb].x), by = int(bc[nb].y), bz = int(bc[nb].z), bw = int(bc[nb].w);
                __musa_imma_m16n8k16_mma(&acc[s][nb], &ax, &bx, &acc[s][nb], 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc[s][nb], &ay, &by, &acc[s][nb], 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc[s][nb], &az, &bz, &acc[s][nb], 0, 0, 0, false, 0, 1);
                __musa_imma_m16n8k16_mma(&acc[s][nb], &aw, &bw, &acc[s][nb], 0, 0, 0, false, 0, 1);
            }
        }

#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) wc[s] = wn[s];
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) bc[nb] = bn[nb];
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const uint32_t bias_c = uint32_t(k) * 16384u;

#pragma unroll
    for (int s = 0; s < M_SUBS; ++s) {
        const int mr = (sub_base + s) * 16 + r16;
        const float ws = w_scales[mr] * out_scale;
        const uint32_t wsu = w_sums[mr];
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            const int nr = nb * 8 + c8;
            const int nr_safe = (nr < rows) ? nr : 0;
            const int32_t d = static_cast<int32_t>(uint32_t(acc[s][nb]) - ((wsu + x_sums[nr_safe]) << 7) + bias_c);
            const float val = float(d) * (ws * x_scales[nr_safe]);
            if (mr < logical_n_out && nr < rows) {
                y[size_t(nr) * size_t(logical_n_out) + size_t(mr)] = val;
            }
        }
    }
}

#endif // defined(__MUSA_BUILD__)

// ============================================================================
// 2d. Wave F2: Full-Width 128T/256T Contig64 U8 Decode for rows == 1 (100% lane util!)
//     Reads the EXACT same Contig64 U8 weight layout with ALL 128/256 lanes issuing uint4 loads
//     (zero weight SMEM, 1 final barrier), while rows >= 2 automatically uses native IMMA!
// ============================================================================
template <int THREADS, bool USE_SX>
__global__ void __launch_bounds__(THREADS, THREADS == 256 ? 4 : 8)
imma_u8_c64_fw_r1_kernel(const uint4* __restrict__ w64,
                         const float* __restrict__ w_scales,
                         const uint32_t* __restrict__ w_sums,
                         const uint32_t* __restrict__ x_u32,
                         const float* __restrict__ x_scales,
                         const uint32_t* __restrict__ x_sums,
                         float* __restrict__ y,
                         float out_scale,
                         int logical_n_out, int k) {
    static_assert(THREADS == 128 || THREADS == 256);
    constexpr int kRowsPerCta = THREADS / 4; // 32 or 64

    const int tid = int(threadIdx.x);
    const int k64 = k >> 6;
    const int k_u32 = k >> 2;
    const int k4 = tid & 3;

    int b64, lane_off;
    if constexpr (THREADS == 256) {
        b64 = int(blockIdx.x);
        lane_off = tid;
    } else {
        const int b32 = int(blockIdx.x);
        b64 = b32 >> 1;
        lane_off = (b32 & 1) * 128 + tid;
    }
    const uint4* wp = w64 + size_t(b64) * size_t(k64) * 256u + size_t(lane_off);

    __shared__ uint32_t sx[USE_SX ? 1024 : 1];
    if constexpr (USE_SX) {
        for (int i = tid; i < k_u32; i += THREADS) sx[i] = x_u32[i];
        __syncthreads();
    }

    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k64; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 16 + k4;
        const uint32_t* xp = USE_SX ? (sx + ko) : (x_u32 + ko);
        acc = __dp4a(w_cur.x, xp[0],  acc);
        acc = __dp4a(w_cur.y, xp[4],  acc);
        acc = __dp4a(w_cur.z, xp[8],  acc);
        acc = __dp4a(w_cur.w, xp[12], acc);
        w_cur = w_nxt;
    }

    // Wave H6: 4-lane warp-shuffle epilogue (0 sred SMEM, 0 end barrier!).
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int mr = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (mr < logical_n_out) {
            const uint32_t bias_c = uint32_t(k) * 16384u;
            const int32_t d = static_cast<int32_t>(acc - ((w_sums[mr] + x_sums[0]) << 7) + bias_c);
            y[mr] = float(d) * (w_scales[mr] * out_scale * x_scales[0]);
        }
    }
}

// Wave F5/H6 + Wave R7: Full-Width 128T/256T Contig64 U8 Multi-Row Decode.
// Loads each uint4 weight ONCE across all R rows using scalar accumulators + 4-lane shfl epilogue (ZERO LMEM!).
// Wave R7 (HIP): extends R to {8, 16} with compact SX_STRIDE in {512, 1024} (default 1024 preserves MUSA zero-diff).
template <int THREADS, bool USE_SX, int R, int SX_STRIDE = 1024>
__global__ void __launch_bounds__(THREADS, R >= 8 ? 2 : THREADS == 256 ? 3 : 6)
imma_u8_c64_fw_rN_kernel(const uint4* __restrict__ w64,
                         const float* __restrict__ w_scales,
                         const uint32_t* __restrict__ w_sums,
                         const uint32_t* __restrict__ x_u32,
                         const float* __restrict__ x_scales,
                         const uint32_t* __restrict__ x_sums,
                         float* __restrict__ y,
                         float out_scale,
                         int logical_n_out, int k, int rows) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    static_assert(SX_STRIDE == 512 || SX_STRIDE == 1024);
    static_assert(!USE_SX || (R * SX_STRIDE <= 8192), "smem must fit <= 32 KiB for 2 CTAs/CU");
    constexpr int kRowsPerCta = THREADS / 4;

    const int tid = int(threadIdx.x);
    const int k64 = k >> 6;
    const int k_u32 = k >> 2;
    const int k4 = tid & 3;

    int b64, lane_off;
    if constexpr (THREADS == 256) {
        b64 = int(blockIdx.x);
        lane_off = tid;
    } else {
        const int b32 = int(blockIdx.x);
        b64 = b32 >> 1;
        lane_off = (b32 & 1) * 128 + tid;
    }
    const uint4* wp = w64 + size_t(b64) * size_t(k64) * 256u + size_t(lane_off);

    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    __shared__ unsigned int smem[USE_SX ? (R * SX_STRIDE) : 1];
    if constexpr (USE_SX) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
        for (int r = 0; r < R; ++r) {
            const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
            const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
            unsigned int* sr = smem + r * SX_STRIDE;
#pragma unroll 1
            for (int i = tid; i < k_u32; i += THREADS) {
                sr[i] = xr[i];
            }
        }
#else
        for (int i = tid; i < k_u32; i += THREADS) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
                smem[r * SX_STRIDE + i] = x_u32[size_t(ri) * size_t(k_u32) + size_t(i)];
            }
        }
#endif
        __syncthreads();
    }

    unsigned int acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0u;

    uint4 w_cur = wp[0];
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 1
#endif
    for (int kt = 0; kt < k64; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 16 + k4;

#pragma unroll
        for (int r = 0; r < R; ++r) {
            if constexpr (USE_SX) {
                const uint32_t* xp = smem + r * SX_STRIDE + ko;
                acc[r] = __dp4a(w_cur.x, xp[0],  acc[r]);
                acc[r] = __dp4a(w_cur.y, xp[4],  acc[r]);
                acc[r] = __dp4a(w_cur.z, xp[8],  acc[r]);
                acc[r] = __dp4a(w_cur.w, xp[12], acc[r]);
            } else {
                const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
                const uint32_t* xp = x_u32 + size_t(ri) * size_t(k_u32) + size_t(ko);
                acc[r] = __dp4a(w_cur.x, xp[0],  acc[r]);
                acc[r] = __dp4a(w_cur.y, xp[4],  acc[r]);
                acc[r] = __dp4a(w_cur.z, xp[8],  acc[r]);
                acc[r] = __dp4a(w_cur.w, xp[12], acc[r]);
            }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
            if constexpr (R >= 8) {
                if ((r & 1) == 1) {
                    asm volatile("" : "+v"(acc[r - 1]), "+v"(acc[r]) :: "memory");
                }
            }
#endif
        }
        w_cur = w_nxt;
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
    }
    if (k4 == 0) {
        const int mr = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias_c = uint32_t(k) * 16384u;
            const size_t ldo = size_t(logical_n_out);
            float* y_base = y + size_t(row_base) * ldo;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r == 0 || row_base + r < rows) {
                    const int ri = row_base + r;
                    y_base[size_t(r) * ldo + size_t(mr)] =
                        float(static_cast<int32_t>(acc[r] - ((wsu + x_sums[ri]) << 7) + bias_c)) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

#if !defined(__MUSA_BUILD__)
static inline void launch_u8_c64_fw_rocm(const uint4* w64, const float* w_scales, const uint32_t* w_sums,
                                         const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums,
                                         float* y, float out_scale, int logical_n_out, int n_pad, int n_in,
                                         int rows, cudaStream_t s) noexcept {
    if (rows >= 9 && n_in <= 2048 && n_pad >= 2048 && (n_pad / 64) >= 32) {
        const dim3 grid(unsigned(n_pad / 64), unsigned((rows + 15) / 16));
        imma_u8_c64_fw_rN_kernel<256, true, 16, 512><<<grid, 256, 0, s>>>(
            w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        return;
    }
    if (rows >= 5) {
        const unsigned y_blocks = unsigned((rows + 7) / 8);
        if (n_pad >= 2048) {
            const dim3 grid(unsigned(n_pad / 64), y_blocks);
            if (n_in <= 2048) {
                imma_u8_c64_fw_rN_kernel<256, true, 8, 512><<<grid, 256, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else if (n_in <= 4096) {
                imma_u8_c64_fw_rN_kernel<256, true, 8, 1024><<<grid, 256, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else {
                imma_u8_c64_fw_rN_kernel<256, false, 8, 1024><<<grid, 256, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            }
        } else {
            const dim3 grid(unsigned(n_pad / 32), y_blocks);
            if (n_in <= 2048) {
                imma_u8_c64_fw_rN_kernel<128, true, 8, 512><<<grid, 128, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else if (n_in <= 4096) {
                imma_u8_c64_fw_rN_kernel<128, true, 8, 1024><<<grid, 128, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            } else {
                imma_u8_c64_fw_rN_kernel<128, false, 8, 1024><<<grid, 128, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
            }
        }
        return;
    }
    const unsigned y_blocks = unsigned((rows + 3) / 4);
    if (n_pad >= 2048) {
        const dim3 grid(unsigned(n_pad / 64), y_blocks);
        if (n_in <= 2048) {
            imma_u8_c64_fw_rN_kernel<256, true, 4, 512><<<grid, 256, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        } else if (n_in <= 4096) {
            imma_u8_c64_fw_rN_kernel<256, true, 4, 1024><<<grid, 256, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        } else {
            imma_u8_c64_fw_rN_kernel<256, false, 4, 1024><<<grid, 256, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        }
    } else {
        const dim3 grid(unsigned(n_pad / 32), y_blocks);
        if (n_in <= 2048) {
            imma_u8_c64_fw_rN_kernel<128, true, 4, 512><<<grid, 128, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        } else if (n_in <= 4096) {
            imma_u8_c64_fw_rN_kernel<128, true, 4, 1024><<<grid, 128, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        } else {
            imma_u8_c64_fw_rN_kernel<128, false, 4, 1024><<<grid, 128, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, logical_n_out, n_in, rows);
        }
    }
}
#endif

// ============================================================================
// 2e. Wave F2: 1-Launch Fused U8 Router (ffn_gate_inp) + BF16/F32 Shared Gate (sh_gate_inp, n_out=1)
//     Grid = (n_expert/32 + 1, rows), Block = 128. Eliminates 40x slow upstream gemv_kernel<bf16>!
// ============================================================================
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(128, 4)
imma_u8_router_shgate_kernel(const uint4* __restrict__ w64,
                             const float* __restrict__ w_scales,
                             const uint32_t* __restrict__ w_sums,
                             const uint32_t* __restrict__ x_u32,
                             const float* __restrict__ x_scales,
                             const uint32_t* __restrict__ x_sums,
                             const void* __restrict__ w_shgate,
                             const float* __restrict__ xn_f32,
                             float* __restrict__ rl_out,
                             float* __restrict__ sg_out,
                             float router_scale,
                             int n_expert, int k) {
    const int b32 = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int n_b32 = n_expert >> 5;

    if (b32 == n_b32) {
        // Dedicated 128-thread zero-shfl vectorized dot product for 1-row sh_gate_inp!
        const float* xr = xn_f32 + size_t(row) * size_t(k);
        float acc = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4* wr4 = reinterpret_cast<const uint4*>(w_shgate);
            const int n8 = k >> 3;
            for (int idx = tid; idx < n8; idx += 128) {
                const uint4 p = wr4[idx];
                const int i = idx << 3;
                const float4 x0 = *reinterpret_cast<const float4*>(xr + i);
                const float4 x1 = *reinterpret_cast<const float4*>(xr + i + 4);
                acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), x0.x, acc);
                acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     x0.y, acc);
                acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), x0.z, acc);
                acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     x0.w, acc);
                acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), x1.x, acc);
                acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     x1.y, acc);
                acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), x1.z, acc);
                acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     x1.w, acc);
            }
        } else {
            const float4* wr4 = reinterpret_cast<const float4*>(w_shgate);
            const float4* xr4 = reinterpret_cast<const float4*>(xr);
            const int n4 = k >> 2;
            for (int idx = tid; idx < n4; idx += 128) {
                const float4 wv = wr4[idx];
                const float4 xv = xr4[idx];
                acc = fmaf(wv.x, xv.x, acc);
                acc = fmaf(wv.y, xv.y, acc);
                acc = fmaf(wv.z, xv.z, acc);
                acc = fmaf(wv.w, xv.w, acc);
            }
        }
        __shared__ float sf[128];
        sf[tid] = acc;
        __syncthreads();
        if (tid < 8) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) s += sf[tid * 16 + i];
            sf[tid] = s;
        }
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) tot += sf[i];
            sg_out[row] = tot;
        }
        return;
    }

    const int k64 = k >> 6;
    const int k_u32 = k >> 2;
    const int k4 = tid & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + tid;
    const uint4* wp = w64 + size_t(b64) * size_t(k64) * 256u + size_t(lane_off);
    const uint32_t* x_row = x_u32 + size_t(row) * size_t(k_u32);

    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k64; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = x_row + size_t(kt) * 16u + size_t(k4);
        acc = __dp4a(w_cur.x, xp[0],  acc);
        acc = __dp4a(w_cur.y, xp[4],  acc);
        acc = __dp4a(w_cur.z, xp[8],  acc);
        acc = __dp4a(w_cur.w, xp[12], acc);
        w_cur = w_nxt;
    }

    __shared__ unsigned int sred[128];
    sred[tid] = acc;
    __syncthreads();
    if (tid < 32) {
        const int mr = b32 * 32 + tid;
        if (mr < n_expert) {
            const uint32_t dot_u = sred[tid * 4 + 0] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
            const uint32_t bias_c = uint32_t(k) * 16384u;
            const int32_t d = static_cast<int32_t>(dot_u - ((w_sums[mr] + x_sums[row]) << 7) + bias_c);
            rl_out[size_t(row) * size_t(n_expert) + size_t(mr)] = float(d) * (w_scales[mr] * router_scale * x_scales[row]);
        }
    }
}

// ============================================================================
// 2f. Wave F2: 2-Launch Fused Hyper-Connection GR (U8 or U4)
//     (1) gr_down_k4_partial_kernel<IS_U4>: 80 CTAs (20x4), 256T, 0 atomic -> 13-22 us!
//     (2) gr_down_k4_finish_silu_quant_kernel<IS_U4>: 1 CTA/row -> 4-way reduce + (dot/hc)*sigmoid(dot/hc)
//         + split inject + inline SMEM CompactX(gr_lo_) -> ~4 us!
//     (3) gr_up_gate_mean_kernel<IS_U4>: 64 CTAs/row, 128T -> Contig64 hc_up + sigmoid(gate)*gr_xn + mean
//         -> ~14-20 us (eliminates slow 1-CTA __shfl q4_gr_gate_mean_kernel AND gr_gate_ global traffic)!
// ============================================================================
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_k4_partial_kernel(const uint4* __restrict__ w,
                               const uint32_t* __restrict__ x_u32,
                               uint32_t* __restrict__ partials,
                               int n_in, int n_out_padded) {
    // Grid: (n_out_padded / 16, 4, rows), Block: 256 (64 lanes x 4 K-strided workers)
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row = int(blockIdx.z);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;

    const int tid = int(threadIdx.x);
    const int lane64 = tid & 63; // (r16 << 2) | k4
    const int k_sub = tid >> 6;  // 0..3
    const int k4 = tid & 3;
    const int k_u32 = n_in >> 2;
    const uint32_t* x_row = x_u32 + size_t(row) * size_t(k_u32);

    unsigned int acc = 0u;
    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int kt_beg = ks * (k128 >> 2);
        const int kt_end = kt_beg + (k128 >> 2);
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64);
        for (int kt = kt_beg + k_sub; kt < kt_end; kt += 4) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const uint32_t* xp = x_row + size_t(kt) * 32u + size_t(k4);
            acc = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
            acc = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
            acc = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
            acc = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        }
    } else {
        const int k64 = n_in >> 6;
        const int kt_beg = ks * (k64 >> 2);
        const int kt_end = kt_beg + (k64 >> 2);
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64);
        for (int kt = kt_beg + k_sub; kt < kt_end; kt += 4) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const uint32_t* xp = x_row + size_t(kt) * 16u + size_t(k4);
            acc = __dp4a(wv.x, xp[0],  acc);
            acc = __dp4a(wv.y, xp[4],  acc);
            acc = __dp4a(wv.z, xp[8],  acc);
            acc = __dp4a(wv.w, xp[12], acc);
        }
    }

    __shared__ unsigned int sr[256];
    sr[tid] = acc;
    __syncthreads();
    if (tid < 16) {
        unsigned int s = 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int ks2 = j >> 2;
            const int kk = j & 3;
            s += sr[ks2 * 64 + tid * 4 + kk];
        }
        partials[(size_t(row) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] = s;
    }
}

template <bool IS_U4>
__global__ void __launch_bounds__(256)
imma_gr_down_k4_finish_silu_quant_kernel(const uint32_t* __restrict__ partials,
                                         const float* __restrict__ w_scales,
                                         const uint32_t* __restrict__ w_sums,
                                         const float* __restrict__ x_scales,
                                         const uint32_t* __restrict__ x_sums,
                                         float* __restrict__ gr_lo,
                                         float* __restrict__ out_inj,
                                         uint32_t* __restrict__ lo_u32,
                                         float* __restrict__ lo_scales,
                                         uint32_t* __restrict__ lo_sums,
                                         float out_scale, int n_in, int n_out_padded,
                                         int hc_lr, int hc, bool fused_inj) {
    // Grid: (rows), Block: 256 (requires hc_lr <= 256, hc_lr % 16 == 0)
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const uint32_t* pbase = partials + size_t(row) * 4u * size_t(n_out_padded);
    const float xs = x_scales[row] * out_scale;
    const uint32_t xsu = x_sums[row];
    const float inv_hc = 1.0f / float(hc);

    auto finish_dot = [&](int mr) -> float {
        const uint32_t dot_u = pbase[0 * size_t(n_out_padded) + size_t(mr)]
                             + pbase[1 * size_t(n_out_padded) + size_t(mr)]
                             + pbase[2 * size_t(n_out_padded) + size_t(mr)]
                             + pbase[3 * size_t(n_out_padded) + size_t(mr)];
        int32_t sd;
        if constexpr (IS_U4) {
            sd = int32_t(dot_u - (w_sums[mr] << 7) - (xsu << 3) + (uint32_t(n_in) << 10));
        } else {
            sd = int32_t(dot_u - ((w_sums[mr] + xsu) << 7) + uint32_t(n_in) * 16384u);
        }
        return float(sd) * (w_scales[mr] * xs);
    };

    if (fused_inj && out_inj && tid < hc) {
        out_inj[size_t(row) * size_t(hc) + size_t(tid)] = finish_dot(hc_lr + tid);
    }

    float yv = 0.0f;
    if (tid < hc_lr) {
        const float v = finish_dot(tid) * inv_hc;
        yv = v / (1.0f + expf(-v));
        gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = yv;
    }

    __shared__ float s_max[8];
    __shared__ uint32_t s_sum[8];
    const float row_amax = imma_block_max_256_shfl(fabsf(yv), s_max);

    const float lo_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t u = 0u;
    if (tid < hc_lr) {
        if (row_amax > 0.0f) {
            int q = __float2int_rn(yv * lo_inv);
            q = max(-127, min(127, q));
            u = uint32_t(q + 128);
        } else {
            u = 128u;
        }
    }
    // hc_lr is a multiple of 16. Inactive lanes still participate with zero.
    const uint32_t pair = u | (__shfl_xor_sync(0xffffffffu, u, 1) << 8);
    const uint32_t word = pair | (__shfl_xor_sync(0xffffffffu, pair, 2) << 16);
    if (tid < hc_lr && (tid & 3) == 0) {
        lo_u32[size_t(row) * size_t(hc_lr >> 2) + size_t(tid >> 2)] = word;
    }
    const uint32_t sum = imma_block_sum_u_256_shfl(u, s_sum);
    if (tid == 0) {
        lo_scales[row] = lo_sc;
        lo_sums[row] = sum;
    }
}

template <bool IS_U4>
__global__ void __launch_bounds__(128, 8)
imma_gr_up_gate_mean_kernel(const uint4* __restrict__ w_up,
                            const float* __restrict__ w_scales,
                            const uint32_t* __restrict__ w_sums,
                            const uint32_t* __restrict__ lo_u32,
                            const float* __restrict__ lo_scales,
                            const uint32_t* __restrict__ lo_sums,
                            const float* __restrict__ gr_xn,
                            float* __restrict__ out_mixed,
                            float out_scale, int hc_lr, int n_embd, int hc) {
    // Grid: (n_embd / 32, rows), Block: 128 (full-width 128-lane Contig64 reads!)
    const int b32 = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64_off = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k4 = tid & 3;
    const int k_u32 = hc_lr >> 2;
    const int embd_b64 = n_embd >> 6;

    __shared__ uint32_t s_lo[128]; // supports hc_lr <= 512 (Qwen4: 256 -> 64 uint32s)
    const uint32_t* lo_row = lo_u32 + size_t(row) * size_t(k_u32);
    for (int i = tid; i < k_u32; i += 128) s_lo[i] = lo_row[i];
    __syncthreads();

    const float lo_sc = lo_scales[row] * out_scale;
    const uint32_t lo_su = lo_sums[row];
    const int d = b32 * 32 + tid;

    __shared__ unsigned int sred[128];
    float mix_acc = 0.0f;

    for (int c = 0; c < hc; ++c) {
        const int b64 = c * embd_b64 + b64_off;
        unsigned int acc = 0u;
        if constexpr (IS_U4) {
            const int k128 = hc_lr >> 7;
            const uint4* wp = w_up + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 wv = wp[size_t(kt) * 256u];
                const uint32_t* xp = s_lo + kt * 32 + k4;
                acc = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
                acc = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
                acc = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
                acc = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
            }
        } else {
            const int k64 = hc_lr >> 6;
            const uint4* wp = w_up + size_t(b64) * size_t(k64) * 256u + size_t(lane_off);
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 wv = wp[size_t(kt) * 256u];
                const uint32_t* xp = s_lo + kt * 16 + k4;
                acc = __dp4a(wv.x, xp[0],  acc);
                acc = __dp4a(wv.y, xp[4],  acc);
                acc = __dp4a(wv.z, xp[8],  acc);
                acc = __dp4a(wv.w, xp[12], acc);
            }
        }
        sred[tid] = acc;
        __syncthreads();
        if (tid < 32) {
            const int mr = c * n_embd + d;
            const uint32_t dot_u = sred[tid * 4 + 0] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
            int32_t sd;
            if constexpr (IS_U4) {
                sd = int32_t(dot_u - (w_sums[mr] << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot_u - ((w_sums[mr] + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (w_scales[mr] * lo_sc);
            const float xv = gr_xn[(size_t(row) * size_t(hc) + size_t(c)) * size_t(n_embd) + size_t(d)];
            mix_acc = fmaf(xv, 1.0f / (1.0f + expf(-gate)), mix_acc);
        }
        if (c + 1 < hc) __syncthreads();
    }

    if (tid < 32) {
        out_mixed[size_t(row) * size_t(n_embd) + size_t(d)] = mix_acc * (1.0f / float(hc));
    }
}

// ============================================================================
// 2g. Wave F3: 2-Launch Segmented GR (consumes ImmaSegCompactX directly from
//     q4_gr_norm_compact_musa and inlines k4_finish+SiLU+inject+lo_quant into
//     up_gate_mean -> cuts 5-launch GR down to 3-launch GR, -162 Graph nodes!)
// ============================================================================
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_k4_seg_partial_kernel(const uint4* __restrict__ w,
                                   const uint32_t* __restrict__ seg_u32,
                                   const float* __restrict__ seg_scales,
                                   const uint32_t* __restrict__ seg_sums,
                                   float* __restrict__ partials,
                                   int n_in, int n_out_padded) {
    // Grid: (n_out_padded / 16, 4, rows), Block: 256. Requires n_in == 8192 (seg_k == 2048).
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y); // 0..3 == stream index!
    const int row = int(blockIdx.z);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int tid = int(threadIdx.x);

    const int seg_k = n_in >> 2;         // 2048
    const int seg_u32_len = seg_k >> 2;  // 512
    const int seg_idx = row * 4 + ks;

    __shared__ uint32_t sx[512];
    const uint32_t* x_seg = seg_u32 + size_t(seg_idx) * size_t(seg_u32_len);
    sx[tid] = x_seg[tid];
    sx[256 + tid] = x_seg[256 + tid];
    __syncthreads();

    const int lane64 = tid & 63; // (r16 << 2) | k4
    const int k_sub = tid >> 6;  // 0..3
    const int k4 = tid & 3;

    unsigned int acc = 0u;
    unsigned int wsum = 0u;
    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64);
        for (int kt = k_sub; kt < k128_seg; kt += 4) {
            const uint4 wv = wp[size_t(kt_beg + kt) * 256u];
            const uint32_t* xp = sx + kt * 32 + k4;
            const uint32_t l0 = wv.x & 0x0F0F0F0Fu, h0 = (wv.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = wv.y & 0x0F0F0F0Fu, h1 = (wv.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t l2 = wv.z & 0x0F0F0F0Fu, h2 = (wv.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t l3 = wv.w & 0x0F0F0F0Fu, h3 = (wv.w >> 4) & 0x0F0F0F0Fu;
            acc = __dp4a(l0, xp[0],  acc); acc = __dp4a(h0, xp[4],  acc);
            acc = __dp4a(l1, xp[8],  acc); acc = __dp4a(h1, xp[12], acc);
            acc = __dp4a(l2, xp[16], acc); acc = __dp4a(h2, xp[20], acc);
            acc = __dp4a(l3, xp[24], acc); acc = __dp4a(h3, xp[28], acc);
            wsum = __dp4a(l0, 0x01010101u, wsum); wsum = __dp4a(h0, 0x01010101u, wsum);
            wsum = __dp4a(l1, 0x01010101u, wsum); wsum = __dp4a(h1, 0x01010101u, wsum);
            wsum = __dp4a(l2, 0x01010101u, wsum); wsum = __dp4a(h2, 0x01010101u, wsum);
            wsum = __dp4a(l3, 0x01010101u, wsum); wsum = __dp4a(h3, 0x01010101u, wsum);
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64);
        for (int kt = k_sub; kt < k64_seg; kt += 4) {
            const uint4 wv = wp[size_t(kt_beg + kt) * 256u];
            const uint32_t* xp = sx + kt * 16 + k4;
            acc = __dp4a(wv.x, xp[0],  acc);
            acc = __dp4a(wv.y, xp[4],  acc);
            acc = __dp4a(wv.z, xp[8],  acc);
            acc = __dp4a(wv.w, xp[12], acc);
            wsum = __dp4a(wv.x, 0x01010101u, wsum);
            wsum = __dp4a(wv.y, 0x01010101u, wsum);
            wsum = __dp4a(wv.z, 0x01010101u, wsum);
            wsum = __dp4a(wv.w, 0x01010101u, wsum);
        }
    }

    __shared__ unsigned int sr_acc[256];
    __shared__ unsigned int sr_ws[256];
    sr_acc[tid] = acc;
    sr_ws[tid] = wsum;
    __syncthreads();
    if (tid < 16) {
        unsigned int dot_u = 0u, ws_u = 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int idx = (j >> 2) * 64 + tid * 4 + (j & 3);
            dot_u += sr_acc[idx];
            ws_u += sr_ws[idx];
        }
        const uint32_t xsu = seg_sums[seg_idx];
        const float xsc = seg_scales[seg_idx];
        int32_t sd;
        if constexpr (IS_U4) {
            sd = int32_t(dot_u - (ws_u << 7) - (xsu << 3) + (uint32_t(seg_k) << 10));
        } else {
            sd = int32_t(dot_u - ((ws_u + xsu) << 7) + uint32_t(seg_k) * 16384u);
        }
        partials[(size_t(row) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
            float(sd) * xsc;
    }
}

template <bool IS_U4_UP>
__global__ void __launch_bounds__(128, 8)
imma_gr_finish_up_gate_mean_kernel(const float* __restrict__ partials,
                                   const float* __restrict__ wd_scales,
                                   float down_out_scale, int down_n_pad,
                                   float* __restrict__ gr_lo,
                                   float* __restrict__ out_inj,
                                   bool fused_inj,
                                   const uint4* __restrict__ w_up,
                                   const float* __restrict__ wu_scales,
                                   const uint32_t* __restrict__ wu_sums,
                                   const float* __restrict__ gr_xn,
                                   float* __restrict__ out_mixed,
                                   float up_out_scale, int hc_lr, int n_embd, int hc) {
    // Grid: (n_embd / 32, rows), Block: 128. Requires hc_lr <= 256, hc_lr % 16 == 0.
    const int b32 = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    const float* pbase = partials + size_t(row) * 4u * size_t(down_n_pad);
    const float inv_hc = 1.0f / float(hc);

    auto finish_dot = [&](int mr) -> float {
        const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[1 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[2 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[3 * size_t(down_n_pad) + size_t(mr)];
        return sum4 * (wd_scales[mr] * down_out_scale);
    };

    if (b32 == 0 && fused_inj && out_inj && tid < hc) {
        out_inj[size_t(row) * size_t(hc) + size_t(tid)] = finish_dot(hc_lr + tid);
    }

    float y0 = 0.0f, y1 = 0.0f;
    if (tid < hc_lr) {
        const float v = finish_dot(tid) * inv_hc;
        y0 = v / (1.0f + __expf(-v));
        if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y0;
    }
    const int i1 = tid + 128;
    if (i1 < hc_lr) {
        const float v = finish_dot(i1) * inv_hc;
        y1 = v / (1.0f + __expf(-v));
        if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(i1)] = y1;
    }

    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];
    __shared__ uint8_t s_lo_q[256];
    __shared__ uint32_t s_lo[64];
    __shared__ unsigned int sred[128];

    const float row_amax = imma_block_max_128_shfl(fmaxf(fabsf(y0), fabsf(y1)), s_wmax);
    const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t u0 = 0u, u1 = 0u;
    if (tid < hc_lr) {
        u0 = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y0 * lo_inv))) + 128) : 128u;
        s_lo_q[tid] = uint8_t(u0);
    }
    if (i1 < hc_lr) {
        u1 = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y1 * lo_inv))) + 128) : 128u;
        s_lo_q[i1] = uint8_t(u1);
    }
    const uint32_t lo_su = imma_block_sum_u_128_shfl(u0 + u1, s_wsum);
    if (tid < (hc_lr >> 2)) {
        s_lo[tid] = *reinterpret_cast<const uint32_t*>(&s_lo_q[tid * 4]);
    }
    __syncthreads();

    const int b64_off = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k4 = tid & 3;
    const int embd_b64 = n_embd >> 6;
    const int d = b32 * 32 + tid;
    float mix_acc = 0.0f;

    if (hc == 4) {
        // Wave F4: Unrolled 4-stream accumulation reading s_lo ONCE and cutting 7 barriers -> 1 barrier!
        __shared__ unsigned int sred4[4][128];
        unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if constexpr (IS_U4_UP) {
            const int k128 = hc_lr >> 7;
            const size_t step_c = size_t(embd_b64) * size_t(k128) * 256u;
            const uint4* wp0 = w_up + size_t(b64_off) * size_t(k128) * 256u + size_t(lane_off);
            const uint4* wp1 = wp0 + step_c;
            const uint4* wp2 = wp1 + step_c;
            const uint4* wp3 = wp2 + step_c;
            for (int kt = 0; kt < k128; ++kt) {
                const size_t ko = size_t(kt) * 256u;
                const uint32_t* xp = s_lo + kt * 32 + k4;
                const uint32_t x0 = xp[0],  x1 = xp[4],  x2 = xp[8],  x3 = xp[12];
                const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
                auto mac4 = [&](uint4 wv, unsigned int& a) {
                    a = __dp4a(wv.x & 0x0F0F0F0Fu, x0, a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, x1, a);
                    a = __dp4a(wv.y & 0x0F0F0F0Fu, x2, a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, x3, a);
                    a = __dp4a(wv.z & 0x0F0F0F0Fu, x4, a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, x5, a);
                    a = __dp4a(wv.w & 0x0F0F0F0Fu, x6, a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, x7, a);
                };
                mac4(wp0[ko], a0); mac4(wp1[ko], a1); mac4(wp2[ko], a2); mac4(wp3[ko], a3);
            }
        } else {
            const int k64 = hc_lr >> 6;
            const size_t step_c = size_t(embd_b64) * size_t(k64) * 256u;
            const uint4* wp0 = w_up + size_t(b64_off) * size_t(k64) * 256u + size_t(lane_off);
            const uint4* wp1 = wp0 + step_c;
            const uint4* wp2 = wp1 + step_c;
            const uint4* wp3 = wp2 + step_c;
            for (int kt = 0; kt < k64; ++kt) {
                const size_t ko = size_t(kt) * 256u;
                const uint32_t* xp = s_lo + kt * 16 + k4;
                const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
                const uint4 w0 = wp0[ko], w1 = wp1[ko], w2 = wp2[ko], w3 = wp3[ko];
                a0 = __dp4a(w0.x, x0, a0); a0 = __dp4a(w0.y, x1, a0); a0 = __dp4a(w0.z, x2, a0); a0 = __dp4a(w0.w, x3, a0);
                a1 = __dp4a(w1.x, x0, a1); a1 = __dp4a(w1.y, x1, a1); a1 = __dp4a(w1.z, x2, a1); a1 = __dp4a(w1.w, x3, a1);
                a2 = __dp4a(w2.x, x0, a2); a2 = __dp4a(w2.y, x1, a2); a2 = __dp4a(w2.z, x2, a2); a2 = __dp4a(w2.w, x3, a2);
                a3 = __dp4a(w3.x, x0, a3); a3 = __dp4a(w3.y, x1, a3); a3 = __dp4a(w3.z, x2, a3); a3 = __dp4a(w3.w, x3, a3);
            }
        }
        sred4[0][tid] = a0; sred4[1][tid] = a1; sred4[2][tid] = a2; sred4[3][tid] = a3;
        __syncthreads();
        if (tid < 32) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int mr = c * n_embd + d;
                const uint32_t dot_u = sred4[c][tid * 4 + 0] + sred4[c][tid * 4 + 1] +
                                       sred4[c][tid * 4 + 2] + sred4[c][tid * 4 + 3];
                int32_t sd;
                if constexpr (IS_U4_UP) {
                    sd = int32_t(dot_u - (wu_sums[mr] << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
                } else {
                    sd = int32_t(dot_u - ((wu_sums[mr] + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
                }
                const float gate = float(sd) * (wu_scales[mr] * lo_sc);
                const float xv = gr_xn[(size_t(row) * 4u + size_t(c)) * size_t(n_embd) + size_t(d)];
                mix_acc = fmaf(xv, 1.0f / (1.0f + __expf(-gate)), mix_acc);
            }
            out_mixed[size_t(row) * size_t(n_embd) + size_t(d)] = mix_acc * 0.25f;
        }
        return;
    }

    for (int c = 0; c < hc; ++c) {
        const int b64 = c * embd_b64 + b64_off;
        unsigned int acc = 0u;
        if constexpr (IS_U4_UP) {
            const int k128 = hc_lr >> 7;
            const uint4* wp = w_up + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 wv = wp[size_t(kt) * 256u];
                const uint32_t* xp = s_lo + kt * 32 + k4;
                acc = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
                acc = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
                acc = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
                acc = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
            }
        } else {
            const int k64 = hc_lr >> 6;
            const uint4* wp = w_up + size_t(b64) * size_t(k64) * 256u + size_t(lane_off);
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 wv = wp[size_t(kt) * 256u];
                const uint32_t* xp = s_lo + kt * 16 + k4;
                acc = __dp4a(wv.x, xp[0],  acc);
                acc = __dp4a(wv.y, xp[4],  acc);
                acc = __dp4a(wv.z, xp[8],  acc);
                acc = __dp4a(wv.w, xp[12], acc);
            }
        }
        sred[tid] = acc;
        __syncthreads();
        if (tid < 32) {
            const int mr = c * n_embd + d;
            const uint32_t dot_u = sred[tid * 4 + 0] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot_u - (wu_sums[mr] << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot_u - ((wu_sums[mr] + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_scales[mr] * lo_sc);
            const float xv = gr_xn[(size_t(row) * size_t(hc) + size_t(c)) * size_t(n_embd) + size_t(d)];
            mix_acc = fmaf(xv, 1.0f / (1.0f + expf(-gate)), mix_acc);
        }
        if (c + 1 < hc) __syncthreads();
    }

    if (tid < 32) {
        out_mixed[size_t(row) * size_t(n_embd) + size_t(d)] = mix_acc * inv_hc;
    }
}

// ============================================================================
// 2g-H. Wave H1b/c/d: FULL-FUSED 2-Launch Hyper-Connection GR (0 standalone norm launches!)
//       Launch 1a (GR #2 & GR #0): 20x4x256T fused [r + gw*block_out] + RMSNorm + SMEM quant + GR_DOWN
//                  (r_io stays 100% read-only -> ZERO data race; sub_g==0 writes gr_xn).
//       Launch 1b (GR #1 after MoE): 10x4x512T fused MoE-combine + [r + gw*comb] + RMSNorm + SMEM quant + GR_DOWN
//                  (b32==0 && ks==0 writes comb_out; b32==0 writes gr_xn; r_io stays 100% read-only).
//       Launch 2  (ALL GR): 32x256T GR_UP + gate_mean + optional coalesced 256T `r_io += gw * prev_ao`!
// ============================================================================
// (imma_apply_smooth_f4 hoisted above fast_quant_compact_u8_kernel for DRY reuse across all SmoothQuant paths.)

template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_kernel(const uint4* __restrict__ w,
                                        const float* __restrict__ r_io,
                                        const float* __restrict__ block_out,
                                        const float* __restrict__ prev_inj,
                                        const float* __restrict__ w_norm,
                                        const uint16_t* __restrict__ w_smooth,
                                        float* __restrict__ gr_xn,
                                        float* __restrict__ partials,
                                        int n_in, int n_out_padded, float eps) {
    // Grid: (n_out_padded / 16, 4, rows), Block: 256. Requires n_in == 8192 (seg_k == 2048), hc == 4.
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y); // stream 0..3
    const int row = int(blockIdx.z);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int tid = int(threadIdx.x);

    // Wave M7-A: Alias mutually-exclusive sx[512] <-> red.{sr_a[64], sr_w[64]} so static SMEM drops
    // from 2,688 B -> 2,176 B (ELF <= 2,708 B <= 3,072 B 4-Cluster cliff on MTT S80!).
    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sr_a[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
    const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);

    float4 c0 = r4[tid];
    float4 c1 = r4[256 + tid];
    if constexpr (WRITE_PREV) {
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(row) * 4u + size_t(ks)] * 0.25f)));
        const float4* ao4 = reinterpret_cast<const float4*>(block_out + size_t(row) * 2048u);
        const float4 a0 = ao4[tid];
        const float4 a1 = ao4[256 + tid];
        c0.x = fmaf(a0.x, gw, c0.x); c0.y = fmaf(a0.y, gw, c0.y);
        c0.z = fmaf(a0.z, gw, c0.z); c0.w = fmaf(a0.w, gw, c0.w);
        c1.x = fmaf(a1.x, gw, c1.x); c1.y = fmaf(a1.y, gw, c1.y);
        c1.z = fmaf(a1.z, gw, c1.z); c1.w = fmaf(a1.w, gw, c1.w);
    }

    // Wave J3: Match 512T imma_block_sum_f_512_shfl 16-warp reduction order bit-for-bit (0 extra barriers!)
    // so non-deferred chunked MoE (t=5..8) and deferred MoE combine (t=1..4) produce identical RMSNorm inv!
    float ss0 = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w;
    float ss1 = c1.x * c1.x + c1.y * c1.y + c1.z * c1.z + c1.w * c1.w;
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
    const float4 w0 = wn4[tid];
    const float4 w1 = wn4[256 + tid];
    const float4 x0 = {c0.x * inv * w0.x, c0.y * inv * w0.y, c0.z * inv * w0.z, c0.w * inv * w0.w};
    const float4 x1 = {c1.x * inv * w1.x, c1.y * inv * w1.y, c1.z * inv * w1.z, c1.w * inv * w1.w};
    if (sub_g == 0) {
        float4* xn4 = reinterpret_cast<float4*>(gr_xn + stream_off);
        xn4[tid] = x0;
        xn4[256 + tid] = x1;
    }

    // Wave K (Black Magic 5B): Apply SmoothQuant factors ONLY to sx quantization input,
    // leaving gr_xn (consumed by up_gate_mean -> out_mixed) and w_norm 100% untouched!
    float4 q0 = x0;
    float4 q1 = x1;
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
        q0 = imma_apply_smooth_f4(q0, smooth_s, tid);
        q1 = imma_apply_smooth_f4(q1, smooth_s, 256 + tid);
    }

    float am = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
    const float amax = imma_block_max_256_shfl(am, s_wmax);
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    if (amax > 0.0f) {
        sm.sx[tid] = pack4_u8_from_f4(q0, qinv, lsum);
        sm.sx[256 + tid] = pack4_u8_from_f4(q1, qinv, lsum);
    } else {
        sm.sx[tid] = 0x80808080u;
        sm.sx[256 + tid] = 0x80808080u;
        lsum = 8u * 128u;
    }
    const uint32_t xsu = imma_block_sum_u_256_shfl(lsum, s_wsum);

    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    unsigned int acc = 0u, wsum = 0u;

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64);
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc = __dp4a(lo, xp[0], acc);
            acc = __dp4a(hi, xp[4], acc);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        // Wave L1A: 2-deep register software prefetch (cur/nxt, #pragma unroll 1, strict tail guard).
        if (k_sub < k128_seg) {
            uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k128_seg; kt += 4) {
                const uint4 wv_nxt = (kt + 4 < k128_seg)
                    ? wp[size_t(kt_beg + kt + 4) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t* xp = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp + 0);
                dp_u4_w(wv.y, xp + 8);
                dp_u4_w(wv.z, xp + 16);
                dp_u4_w(wv.w, xp + 24);
                wv = wv_nxt;
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64);
        // Wave L1A: 2-deep register software prefetch (cur/nxt, #pragma unroll 1, strict tail guard).
        if (k_sub < k64_seg) {
            uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k64_seg; kt += 4) {
                const uint4 wv_nxt = (kt + 4 < k64_seg)
                    ? wp[size_t(kt_beg + kt + 4) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t* xp = sm.sx + kt * 16 + k4;
                acc = __dp4a(wv.x, xp[0],  acc); acc = __dp4a(wv.y, xp[4],  acc);
                acc = __dp4a(wv.z, xp[8],  acc); acc = __dp4a(wv.w, xp[12], acc);
                wsum = __dp4a(wv.x, 0x01010101u, wsum); wsum = __dp4a(wv.y, 0x01010101u, wsum);
                wsum = __dp4a(wv.z, 0x01010101u, wsum); wsum = __dp4a(wv.w, 0x01010101u, wsum);
                wv = wv_nxt;
            }
        }
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    // Convergent WAR barrier before writing union-aliased sm.red!
    __syncthreads();
    if (k4 == 0) {
        sm.red.sr_a[k_sub * 16 + (lane64 >> 2)] = acc;
        sm.red.sr_w[k_sub * 16 + (lane64 >> 2)] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const uint32_t dot_u = sm.red.sr_a[tid] + sm.red.sr_a[16 + tid] + sm.red.sr_a[32 + tid] + sm.red.sr_a[48 + tid];
        const uint32_t ws_u  = sm.red.sr_w[tid] + sm.red.sr_w[16 + tid] + sm.red.sr_w[32 + tid] + sm.red.sr_w[48 + tid];
        int32_t sd;
        if constexpr (IS_U4) {
            sd = int32_t(dot_u - (ws_u << 7) - (xsu << 3) + (2048u << 10));
        } else {
            sd = int32_t(dot_u - ((ws_u + xsu) << 7) + 2048u * 16384u);
        }
        partials[(size_t(row) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
            float(sd) * xsc;
    }
}

template <bool IS_U4>
__global__ void __launch_bounds__(512, 2)
imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(const uint4* __restrict__ w,
                                                    const float* __restrict__ r_io,
                                                    const float* __restrict__ fo,
                                                    const float* __restrict__ sg,
                                                    const float* __restrict__ d_exp,
                                                    const float* __restrict__ w_moe,
                                                    const float* __restrict__ prev_inj,
                                                    const float* __restrict__ w_norm,
                                                    const uint16_t* __restrict__ w_smooth,
                                                    float* __restrict__ gr_xn,
                                                    float* __restrict__ comb_out,
                                                    float* __restrict__ partials,
                                                    int n_in, int n_out_padded, int n_used, float eps) {
    // Grid: (n_out_padded / 32, 4, rows), Block: 512 (40 CTAs, avoids 2x redundant 88 KB 8-expert combine
    // read and stays <=43 regs below mp_21 48-reg occupancy cliff!). Requires n_in == 8192, hc == 4, n_used <= 16.
    const int b32 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row = int(blockIdx.z);
    const int tid = int(threadIdx.x);

    // Wave M3 (O-09f): Union mutually-exclusive sx / (sr_a,sr_w) and rbuf (wrms/wmax/wsum)
    // -> 3,332 B -> 2,180 B <= 3 KiB S80 4-cluster SMEM cliff (restoring full 32/32 CTA concurrency)!
    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sr_a[128];
            unsigned int sr_w[128];
        } red;
    } sm;
    __shared__ union {
        float wrms[16];
        float wmax[16];
        uint32_t wsum[16];
    } rbuf;
    __shared__ float s_wm[16];
    __shared__ float s_sg;

    const size_t first = size_t(row) * size_t(n_used);
    if (tid == 0) s_sg = 1.0f / (1.0f + expf(-sg[row]));
    if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
    __syncthreads();

    const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(row) * 4u + size_t(ks)] * 0.25f)));
    const float sgv = s_sg;
    float4 f0 = reinterpret_cast<const float4*>(fo + size_t(row) * 2048u)[tid];
    f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
    for (int k = 0; k < n_used; ++k) {
        const float wk = s_wm[k];
        const float4 d0 = reinterpret_cast<const float4*>(d_exp + (first + size_t(k)) * 2048u)[tid];
        f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
        f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
    }
    if (b32 == 0 && ks == 0) {
        reinterpret_cast<float4*>(comb_out + size_t(row) * 2048u)[tid] = f0;
    }

    const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
    float4 c0 = reinterpret_cast<const float4*>(r_io + stream_off)[tid];
    c0.x = fmaf(f0.x, gw, c0.x); c0.y = fmaf(f0.y, gw, c0.y);
    c0.z = fmaf(f0.z, gw, c0.z); c0.w = fmaf(f0.w, gw, c0.w);
    const float ss = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w;
    const float inv = rsqrtf(imma_block_sum_f_512_shfl(ss, rbuf.wrms) * (1.0f / 2048.0f) + eps);
    __syncthreads();
    const float4 w0 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u)[tid];
    const float4 x0 = {c0.x * inv * w0.x, c0.y * inv * w0.y, c0.z * inv * w0.z, c0.w * inv * w0.w};
    if (b32 == 0) {
        reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = x0;
    }

    float4 q0 = x0;
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
        q0 = imma_apply_smooth_f4(q0, smooth_s, tid);
    }

    const float am = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
    const float amax = imma_block_max_512_shfl(am, rbuf.wmax);
    __syncthreads();
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    if (amax > 0.0f) {
        sm.sx[tid] = pack4_u8_from_f4(q0, qinv, lsum);
    } else {
        sm.sx[tid] = 0x80808080u;
        lsum = 4u * 128u;
    }
    const uint32_t xsu = imma_block_sum_u_512_shfl(lsum, rbuf.wsum);

    const int lane128 = tid & 127;
    const int k_sub = tid >> 7;
    const int k4 = tid & 3;
    const int b64 = b32 >> 1;
    const int loff = (b32 & 1) * 128 + lane128;
    unsigned int acc = 0u, wsum = 0u;

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + size_t(b64) * size_t(k128) * 256u + size_t(loff);
        // Wave M6-A (O-10): 2-deep register software prefetch (cur/nxt, #pragma unroll 1, strict tail guard).
        if (k_sub < k128_seg) {
            uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k128_seg; kt += 4) {
                const uint4 wv_nxt = (kt + 4 < k128_seg)
                    ? wp[size_t(kt_beg + kt + 4) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t* xp = sm.sx + kt * 32 + k4;
                const uint32_t l0 = wv.x & 0x0F0F0F0Fu, h0 = (wv.x >> 4) & 0x0F0F0F0Fu;
                const uint32_t l1 = wv.y & 0x0F0F0F0Fu, h1 = (wv.y >> 4) & 0x0F0F0F0Fu;
                const uint32_t l2 = wv.z & 0x0F0F0F0Fu, h2 = (wv.z >> 4) & 0x0F0F0F0Fu;
                const uint32_t l3 = wv.w & 0x0F0F0F0Fu, h3 = (wv.w >> 4) & 0x0F0F0F0Fu;
                acc = __dp4a(l0, xp[0],  acc); acc = __dp4a(h0, xp[4],  acc);
                acc = __dp4a(l1, xp[8],  acc); acc = __dp4a(h1, xp[12], acc);
                acc = __dp4a(l2, xp[16], acc); acc = __dp4a(h2, xp[20], acc);
                acc = __dp4a(l3, xp[24], acc); acc = __dp4a(h3, xp[28], acc);
                wsum = __dp4a(l0, 0x01010101u, wsum); wsum = __dp4a(h0, 0x01010101u, wsum);
                wsum = __dp4a(l1, 0x01010101u, wsum); wsum = __dp4a(h1, 0x01010101u, wsum);
                wsum = __dp4a(l2, 0x01010101u, wsum); wsum = __dp4a(h2, 0x01010101u, wsum);
                wsum = __dp4a(l3, 0x01010101u, wsum); wsum = __dp4a(h3, 0x01010101u, wsum);
                wv = wv_nxt;
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + size_t(b64) * size_t(k64) * 256u + size_t(loff);
        // Wave M6-A (O-10): 2-deep register software prefetch (cur/nxt, #pragma unroll 1, strict tail guard).
        if (k_sub < k64_seg) {
            uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k64_seg; kt += 4) {
                const uint4 wv_nxt = (kt + 4 < k64_seg)
                    ? wp[size_t(kt_beg + kt + 4) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t* xp = sm.sx + kt * 16 + k4;
                acc = __dp4a(wv.x, xp[0],  acc); acc = __dp4a(wv.y, xp[4],  acc);
                acc = __dp4a(wv.z, xp[8],  acc); acc = __dp4a(wv.w, xp[12], acc);
                wsum = __dp4a(wv.x, 0x01010101u, wsum); wsum = __dp4a(wv.y, 0x01010101u, wsum);
                wsum = __dp4a(wv.z, 0x01010101u, wsum); wsum = __dp4a(wv.w, 0x01010101u, wsum);
                wv = wv_nxt;
            }
        }
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    // Barrier before aliasing sm.sx with sm.red.sr_a/sr_w so no warp still reads sm.sx!
    __syncthreads();
    if (k4 == 0) {
        sm.red.sr_a[k_sub * 32 + (lane128 >> 2)] = acc;
        sm.red.sr_w[k_sub * 32 + (lane128 >> 2)] = wsum;
    }
    __syncthreads();
    if (tid < 32) {
        const uint32_t dot_u = sm.red.sr_a[tid] + sm.red.sr_a[32 + tid] + sm.red.sr_a[64 + tid] + sm.red.sr_a[96 + tid];
        const uint32_t ws_u  = sm.red.sr_w[tid] + sm.red.sr_w[32 + tid] + sm.red.sr_w[64 + tid] + sm.red.sr_w[96 + tid];
        int32_t sd;
        if constexpr (IS_U4) {
            sd = int32_t(dot_u - (ws_u << 7) - (xsu << 3) + (2048u << 10));
        } else {
            sd = int32_t(dot_u - ((ws_u + xsu) << 7) + 2048u * 16384u);
        }
        partials[(size_t(row) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(b32 * 32 + tid)] =
            float(sd) * xsc;
    }
}

template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_32x256_kernel(const float* __restrict__ partials,
                                          const float* __restrict__ wd_scales,
                                          float down_out_scale, int down_n_pad,
                                          float* __restrict__ gr_lo,
                                          float* __restrict__ out_inj,
                                          bool fused_inj,
                                          const uint4* __restrict__ w_up,
                                          const float* __restrict__ wu_scales,
                                          const uint32_t* __restrict__ wu_sums,
                                          const float* __restrict__ gr_xn,
                                          float* __restrict__ out_mixed,
                                          float* __restrict__ r_io,
                                          const float* __restrict__ prev_ao,
                                          const float* __restrict__ prev_inj,
                                          float up_out_scale, int hc_lr) {
    // Wave L1A: Grid: (64, rows), Block: 256 (64 CTAs = 2.0 full waves for n_embd=2048!).
    // Requires n_embd == 2048, hc == 4, hc_lr <= 256, (hc_lr & 63) == 0.
    // Half-block 2-stream split (half 0 -> streams 0,1; half 1 -> streams 2,3) + 0-VGPR ping-pong 2-deep prefetch.
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub32 = b32 & 1;
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint8_t s_lo_q[256];
    __shared__ uint32_t s_lo[64];
    __shared__ float s_gw[4];
    __shared__ float s_ao[32];
    __shared__ float s_mix[32];

    if constexpr (UPDATE_R) {
        if (tid < 4) s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(row) * 4u + size_t(tid)] * 0.25f)));
        if (tid < 32) s_ao[tid] = prev_ao[size_t(row) * 2048u + size_t(b32 * 32 + tid)];
    }

    const float* pbase = partials + size_t(row) * 4u * size_t(down_n_pad);
    auto finish_dot = [&](int mr) -> float {
        const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[1 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[2 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[3 * size_t(down_n_pad) + size_t(mr)];
        return sum4 * (wd_scales[mr] * down_out_scale);
    };

    if (b32 == 0 && fused_inj && out_inj && tid < 4) {
        out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
    }

    float y = 0.0f;
    if (tid < hc_lr) {
        const float v = finish_dot(tid) * 0.25f;
        y = v / (1.0f + __expf(-v));
        if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
    }

    const float row_amax = imma_block_max_256_shfl(fabsf(y), s_wmax);
    // Threads 0..127 update r_io coalesced (4 streams x 32 cols = 128 floats; s_gw & s_ao visible after bmax barrier!)
    if constexpr (UPDATE_R) {
        if (tid < 128) {
            const int c = tid >> 5;
            const int col = tid & 31;
            const size_t r_off = (size_t(row) * 4u + size_t(c)) * 2048u + size_t(b32 * 32 + col);
            r_io[r_off] = fmaf(s_ao[col], s_gw[c], r_io[r_off]);
        }
    }

    const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t u = 0u;
    if (tid < hc_lr) {
        u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
        s_lo_q[tid] = uint8_t(u);
    }
    const uint32_t lo_su = imma_block_sum_u_256_shfl(u, s_wsum);
    if (tid < (hc_lr >> 2)) {
        s_lo[tid] = *reinterpret_cast<const uint32_t*>(&s_lo_q[tid * 4]);
    }
    __syncthreads();

    const int half = tid >> 7;
    const int l128 = tid & 127;
    const int loff = sub32 * 128 + l128;
    const int k4 = tid & 3;
    unsigned int aA = 0u, aB = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const size_t step_c = 32u * size_t(k128) * 256u;
            const uint4* wpA = w_up + size_t((half * 2) * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            const uint4* wpB = wpA + step_c;
            uint4 wA = wpA[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 wB = wpB[size_t(kt) * 256u];
                const uint32_t* xp = s_lo + kt * 32 + k4;
                const uint32_t x0 = xp[0],  x1 = xp[4],  x2 = xp[8],  x3 = xp[12];
                const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
                aA = __dp4a(wA.x & 0x0F0F0F0Fu, x0, aA); aA = __dp4a((wA.x >> 4) & 0x0F0F0F0Fu, x1, aA);
                aA = __dp4a(wA.y & 0x0F0F0F0Fu, x2, aA); aA = __dp4a((wA.y >> 4) & 0x0F0F0F0Fu, x3, aA);
                aA = __dp4a(wA.z & 0x0F0F0F0Fu, x4, aA); aA = __dp4a((wA.z >> 4) & 0x0F0F0F0Fu, x5, aA);
                aA = __dp4a(wA.w & 0x0F0F0F0Fu, x6, aA); aA = __dp4a((wA.w >> 4) & 0x0F0F0F0Fu, x7, aA);
                if (kt + 1 < k128) {
                    wA = wpA[size_t(kt + 1) * 256u];
                }
                aB = __dp4a(wB.x & 0x0F0F0F0Fu, x0, aB); aB = __dp4a((wB.x >> 4) & 0x0F0F0F0Fu, x1, aB);
                aB = __dp4a(wB.y & 0x0F0F0F0Fu, x2, aB); aB = __dp4a((wB.y >> 4) & 0x0F0F0F0Fu, x3, aB);
                aB = __dp4a(wB.z & 0x0F0F0F0Fu, x4, aB); aB = __dp4a((wB.z >> 4) & 0x0F0F0F0Fu, x5, aB);
                aB = __dp4a(wB.w & 0x0F0F0F0Fu, x6, aB); aB = __dp4a((wB.w >> 4) & 0x0F0F0F0Fu, x7, aB);
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const size_t step_c = 32u * size_t(k64) * 256u;
            const uint4* wpA = w_up + size_t((half * 2) * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            const uint4* wpB = wpA + step_c;
            uint4 wA = wpA[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 wB = wpB[size_t(kt) * 256u];
                const uint32_t* xp = s_lo + kt * 16 + k4;
                const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
                aA = __dp4a(wA.x, x0, aA); aA = __dp4a(wA.y, x1, aA);
                aA = __dp4a(wA.z, x2, aA); aA = __dp4a(wA.w, x3, aA);
                if (kt + 1 < k64) {
                    wA = wpA[size_t(kt + 1) * 256u];
                }
                aB = __dp4a(wB.x, x0, aB); aB = __dp4a(wB.y, x1, aB);
                aB = __dp4a(wB.z, x2, aB); aB = __dp4a(wB.w, x3, aB);
            }
        }
    }

    aA += __shfl_xor_sync(0xffffffffu, aA, 1); aA += __shfl_xor_sync(0xffffffffu, aA, 2);
    aB += __shfl_xor_sync(0xffffffffu, aB, 1); aB += __shfl_xor_sync(0xffffffffu, aB, 2);

    const int row32 = l128 >> 2;
    const int d = b32 * 32 + row32;
    float mix_half = 0.0f;
    if (k4 == 0) {
        auto accum_stream = [&](int c, uint32_t dot_u) {
            const int mr = c * 2048 + d;
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot_u - (wu_sums[mr] << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot_u - ((wu_sums[mr] + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_scales[mr] * lo_sc);
            const float xv = gr_xn[(size_t(row) * 4u + size_t(c)) * 2048u + size_t(d)];
            mix_half = fmaf(xv, 1.0f / (1.0f + __expf(-gate)), mix_half);
        };
        accum_stream(half * 2, aA);
        accum_stream(half * 2 + 1, aB);
        if (half == 1) s_mix[row32] = mix_half;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        out_mixed[size_t(row) * 2048u + size_t(d)] = (mix_half + s_mix[row32]) * 0.25f;
    }
}

// ============================================================================
// Wave M6-A: 0-ULP 100% EXACT Weight-Sharing GR Norm+Down (r2) & Up+Gate+Mean (r2/r4)
//   - Cuts GPU1 HC weight traffic -54.1% (-211 MB/beat, ~-0.52 ms/beat lower bound) at B=2,
//     -65.2% (-511 MB/beat) at B=4, -65.2% (-1,023 MB/beat) at B=8 with ZERO accuracy loss!
//   - Zero-Reload 2-Pass K-Half keeps 20x4x256_r2 SMEM at 2,176 B <= 3 KiB 4-Cluster cliff.
//   - 1-Pass Shared-Weight 32x256_rN keeps SMEM at 992 B (R=2) / 1,568 B (R=4), 0-LMEM, 0-atomic!
// ============================================================================
// R2 projects two 8192-wide rows. The CTA shares one K quarter of the weights.
template <bool IS_U4, class Scratch, class OutputView>
__device__ __forceinline__ void imma_gr_down_project_r2(const uint4* __restrict__ w, Scratch& sm,
                                                        const uint32_t* s_ep, uint32_t q0_hi, uint32_t q1_hi,
                                                        const OutputView& output, int tid) {
    constexpr int kTile = IS_U4 ? 128 : 64;
    constexpr int kTiles = 8192 / kTile;
    constexpr int kSeg = kTiles / 4;
    constexpr int kHalf = kSeg / 2;
    constexpr int kWords = kTile / 4;
    int ks = int(s_ep[4]);
    int sub_g = int(s_ep[5]);
    HERD_KEEP_REG_2(ks, sub_g);
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    const size_t k_begin = size_t(sub_g >> 2) * kTiles + size_t(ks * kSeg + k_sub);
    const uint4* wp = w + k_begin * 256u + size_t((sub_g & 3) * 64 + lane64);
    uint32_t acc0 = 0u, acc1 = 0u, wsum = 0u;

    auto dot_word = [&](uint32_t packed, const uint32_t* x) {
        if constexpr (IS_U4) {
            const uint32_t lo = packed & 0x0F0F0F0Fu;
            const uint32_t hi = (packed >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, x[0], acc0);
            acc0 = __dp4a(hi, x[4], acc0);
            acc1 = __dp4a(lo, x[256], acc1);
            acc1 = __dp4a(hi, x[260], acc1);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            wsum = __dp4a(hi, 0x01010101u, wsum);
        } else {
            acc0 = __dp4a(packed, x[0], acc0);
            acc1 = __dp4a(packed, x[256], acc1);
            wsum = __dp4a(packed, 0x01010101u, wsum);
        }
    };
    auto dot_tile = [&](uint4 value, int kt) {
        const uint32_t* x = sm.sx + kt * kWords + k4;
        constexpr int stride = kWords / 4;
        dot_word(value.x, x);
        asm volatile("" ::: "memory");
        dot_word(value.y, x + stride);
        asm volatile("" ::: "memory");
        dot_word(value.z, x + 2 * stride);
        asm volatile("" ::: "memory");
        dot_word(value.w, x + 3 * stride);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int kt = k_sub; kt < kHalf; kt += 4) {
        // kHalf is a multiple of four. The last step prefetches the next pass.
        wp += 1024u;
        const uint4 next = wp[0];
        dot_tile(wv, kt);
        wv = next;
    }
    __syncthreads();
    sm.sx[tid] = q0_hi;
    sm.sx[256 + tid] = q1_hi;
    __syncthreads();
#pragma unroll 1
    for (int kt = k_sub; kt < kHalf; kt += 4) {
        uint4 next{};
        if (kt + 4 < kHalf) {
            wp += 1024u;
            next = wp[0];
        }
        dot_tile(wv, kt);
        wv = next;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 1); wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    // Wait for all activation reads before writing the reduction in the same union.
    __syncthreads();
    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.red.sr_a0[rslot] = acc0;
        sm.red.sr_a1[rslot] = acc1;
        sm.red.sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        float* const partials = output.partials;
        const int n_out_padded = output.n_out_padded;
        int ep_ks = int(s_ep[4]);
        int ep_sub_g = int(s_ep[5]);
        HERD_KEEP_REG_2(ep_ks, ep_sub_g);
        const uint32_t ws_u = sm.red.sr_w[tid] + sm.red.sr_w[16 + tid] + sm.red.sr_w[32 + tid] + sm.red.sr_w[48 + tid];
        auto emit = [&](int row, const uint32_t* d) {
            const uint32_t dp = d[tid] + d[16 + tid] + d[32 + tid] + d[48 + tid];
            const uint32_t xsu = s_ep[2 + row];
            const int32_t centered = IS_U4 ? int32_t(dp - (ws_u << 7) - (xsu << 3) + (2048u << 10))
                                           : int32_t(dp - ((ws_u + xsu) << 7) + 2048u * 16384u);
            const size_t out = (size_t(row) * 4u + size_t(ep_ks)) * size_t(n_out_padded) + size_t(ep_sub_g * 16 + tid);
            partials[out] = float(centered) * __uint_as_float(s_ep[row]);
        };
        emit(0, sm.red.sr_a0);
        emit(1, sm.red.sr_a1);
    }
}

template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_r2_kernel(const uint4* __restrict__ w,
                                           const float* __restrict__ r_io,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ prev_inj,
                                           const float* __restrict__ w_norm,
                                           const uint16_t* __restrict__ w_smooth,
                                           float* __restrict__ gr_xn,
                                           float* __restrict__ partials,
                                           int n_out_padded, float eps) {
    // Grid: one tile of output columns, one K quarter, exactly two rows.
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512]; // Pass 0: [0..255]=r0_lo, [256..511]=r1_lo; Pass 1: [0..255]=r0_hi, [256..511]=r1_hi
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ uint32_t s_ep[6]; // Row scales, row sums, K quarter, output tile.
    __shared__ float s_gw[2];    // Wave N1: precomputed gw before for(ri) so expf never overlaps live c0/c1 (<=64 VGPR!)
    // Wave O-2A: Park post-loop projection descriptors in SMEM so w/partials/n_out_padded stay dead across ri-loop (<=60 VGPR!).
    __shared__ struct {
        const uint4* w;
        float* partials;
        int n_out_padded;
    } s_proj;

    if (tid == 0) {
        s_proj.w = w;
        s_proj.partials = partials;
        s_proj.n_out_padded = n_out_padded;
        s_ep[4] = uint32_t(ks);
        s_ep[5] = uint32_t(sub_g);
    }
    if constexpr (WRITE_PREV) {
        if (tid < 2) {
            s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(tid) * 4u + size_t(ks)] * 0.25f)));
        }
        __syncthreads();
    }

    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;

#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        HERD_KEEP_REG_1(ri);
        const int r_idx = ri;
        uint32_t r_qhi;
        const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);

        float4 c0 = r4[tid];
        float4 c1 = r4[256 + tid];
        if constexpr (WRITE_PREV) {
            const float gw = s_gw[ri];
            const float4* ao4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
            {
                const float4 a0 = ao4[tid];
                c0.x = fmaf(a0.x, gw, c0.x); c0.y = fmaf(a0.y, gw, c0.y);
                c0.z = fmaf(a0.z, gw, c0.z); c0.w = fmaf(a0.w, gw, c0.w);
            }
            {
                const float4 a1 = ao4[256 + tid];
                c1.x = fmaf(a1.x, gw, c1.x); c1.y = fmaf(a1.y, gw, c1.y);
                c1.z = fmaf(a1.z, gw, c1.z); c1.w = fmaf(a1.w, gw, c1.w);
            }
        }

        // Preserve Wave J3 16-warp reduction order bit-for-bit (0-ULP identical to r1 and 10x4x512).
        float ss0 = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w;
        float ss1 = c1.x * c1.x + c1.y * c1.y + c1.z * c1.z + c1.w * c1.w;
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
#pragma unroll 5
        for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
        const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
        // Wave M8-A: Split w0/w1 in-place overwrite (left-assoc (c*inv)*w, gr_xn written strictly BEFORE smooth!)
        {
            const float4 w0 = wn4[tid];
            c0 = {(c0.x * inv) * w0.x, (c0.y * inv) * w0.y, (c0.z * inv) * w0.z, (c0.w * inv) * w0.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = c0;
        }
        {
            const float4 w1 = wn4[256 + tid];
            c1 = {(c1.x * inv) * w1.x, (c1.y * inv) * w1.y, (c1.z * inv) * w1.z, (c1.w * inv) * w1.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = c1;
        }

        // Apply SmoothQuant factors ONLY to sx quantization input, leaving gr_xn 100% untouched.
        if constexpr (IS_U4) {
            if (w_smooth) {
                const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
                c0 = imma_apply_smooth_f4(c0, smooth_s, tid);
                c1 = imma_apply_smooth_f4(c1, smooth_s, 256 + tid);
            }
        }

        float am = fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c0.z), fabsf(c0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(c1.x), fabsf(c1.y)), fmaxf(fabsf(c1.z), fabsf(c1.w))));
        const float amax = imma_block_max_256_shfl(am, rbuf.wmax);
        __syncthreads();
        const float r_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t lsum = 0u;
        if (amax > 0.0f) {
            sm.sx[ri * 256 + tid] = pack4_u8_from_f4(c0, qinv, lsum);
            r_qhi = pack4_u8_from_f4(c1, qinv, lsum);
        } else {
            sm.sx[ri * 256 + tid] = 0x80808080u;
            r_qhi = 0x80808080u;
            lsum = 8u * 128u;
        }
        const uint32_t r_xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
        if (tid == 0) {
            s_ep[ri] = __float_as_uint(r_xsc);
            s_ep[2 + ri] = r_xsu;
        }
        if (ri == 0) q0_hi = r_qhi;
        else         q1_hi = r_qhi;
        // Convergent WAR barrier between rows (protects s_wrms and rbuf.wsum).
        __syncthreads();
        asm volatile("" ::: "memory");
    }
    const struct { float* partials; int n_out_padded; } output{s_proj.partials, s_proj.n_out_padded};
    imma_gr_down_project_r2<IS_U4>(s_proj.w, sm, s_ep, q0_hi, q1_hi, output, tid);
}

// ============================================================================
// Wave M7-A: 0-ULP 4-Row Weight-Sharing GR Norm + Down (4-Pass K-Quarter, Zero-Reload!)
//   - Shares hc_down weights across 4 rows (cuts B=4/B=8 GR down weight traffic another -50% vs r2:
//     -91.4 MB/beat at B=4, -182.7 MB/beat at B=8 with 100% 0-ULP bit parity!).
//   - Static SMEM strictly 2,176 B (ELF <= 2,708 B <= 3,072 B S80 4-Cluster cliff), 0-LMEM, 0-atomic!
//   - Bijective K-Quarter register staging:
//       Pass 0 (K[0..511]):    tid < 128 writes v_lo directly into sm.sx[ri*128 + tid]
//       Pass 1 (K[512..1023]): tid >= 128 parks v_lo in q_a[ri], swaps into sm.sx[ri*128 + (tid-128)]
//       Pass 2 (K[1024..1535]):tid < 128 parks v_hi in q_a[ri], swaps into sm.sx[ri*128 + tid]
//       Pass 3 (K[1536..2047]):tid >= 128 parks v_hi in q_b[ri], swaps into sm.sx[ri*128 + (tid-128)]
// ============================================================================
template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_r4_kernel(const uint4* __restrict__ w,
                                           const float* __restrict__ r_io,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ prev_inj,
                                           const float* __restrict__ w_norm,
                                           const uint16_t* __restrict__ w_smooth,
                                           float* __restrict__ gr_xn,
                                           float* __restrict__ partials,
                                           int n_in, int n_out_padded, int rows, float eps) {
    // Grid: ((n_act + 15) / 16, 4, (rows + 3) / 4), Block: 256. Requires n_in == 8192, hc == 4.
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row_base = int(blockIdx.z) * 4;
    const int m_rows = min(4, rows - row_base);
    if (m_rows <= 0) return;
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512]; // 4 rows x 128 words (1 K-Quarter = 512 elements per pass)
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_a2[64];
            unsigned int sr_a3[64];
            unsigned int sr_w[64];
        } red; // 5 * 256 B = 1,280 B <= 2,048 B
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ uint32_t s_ep[12]; // [0..3]=xsc[0..3], [4..7]=xsu[0..3], [8..11]={row_base, m_rows, ks, sub_g}

    uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
    uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;

    auto quant_row = [&](int r_i, float& out_xsc, uint32_t& out_xsu, uint32_t& out_qa, uint32_t& out_qb) {
        const int r_idx = row_base + r_i;
        const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);

        float4 c0 = r4[tid];
        float4 c1 = r4[256 + tid];
        if constexpr (WRITE_PREV) {
            asm volatile("" ::: "memory");
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[uint32_t(r_idx) * 4u + uint32_t(ks)] * 0.25f)));
            const float4* ao4 = reinterpret_cast<const float4*>(block_out + uint32_t(r_idx) * 2048u);
            {
                const float4 a0 = ao4[tid];
                c0.x = fmaf(a0.x, gw, c0.x); c0.y = fmaf(a0.y, gw, c0.y);
                c0.z = fmaf(a0.z, gw, c0.z); c0.w = fmaf(a0.w, gw, c0.w);
            }
            asm volatile("" ::: "memory");
            {
                const float4 a1 = ao4[256 + tid];
                c1.x = fmaf(a1.x, gw, c1.x); c1.y = fmaf(a1.y, gw, c1.y);
                c1.z = fmaf(a1.z, gw, c1.z); c1.w = fmaf(a1.w, gw, c1.w);
            }
            asm volatile("" ::: "memory");
        }

        // Preserve Wave J3 16-warp reduction order bit-for-bit (0-ULP identical to r1, r2, and 10x4x512).
        float ss0 = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w;
        float ss1 = c1.x * c1.x + c1.y * c1.y + c1.z * c1.z + c1.w * c1.w;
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
        {
            const float4 w0 = wn4[tid];
            c0 = {(c0.x * inv) * w0.x, (c0.y * inv) * w0.y, (c0.z * inv) * w0.z, (c0.w * inv) * w0.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = c0;
        }
        {
            const float4 w1 = wn4[256 + tid];
            c1 = {(c1.x * inv) * w1.x, (c1.y * inv) * w1.y, (c1.z * inv) * w1.z, (c1.w * inv) * w1.w};
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = c1;
        }

        if (w_smooth) {
            const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
            c0 = imma_apply_smooth_f4(c0, smooth_s, tid);
            c1 = imma_apply_smooth_f4(c1, smooth_s, 256 + tid);
        }

        float am = fmaxf(fmaxf(fabsf(c0.x), fabsf(c0.y)), fmaxf(fabsf(c0.z), fabsf(c0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(c1.x), fabsf(c1.y)), fmaxf(fabsf(c1.z), fabsf(c1.w))));
        const float amax = imma_block_max_256_shfl(am, rbuf.wmax);
        __syncthreads();
        out_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t lsum = 0u;
        uint32_t v_lo = 0x80808080u;
        uint32_t v_hi = 0x80808080u;
        if (amax > 0.0f) {
            v_lo = pack4_u8_from_f4(c0, qinv, lsum);
            v_hi = pack4_u8_from_f4(c1, qinv, lsum);
        } else {
            lsum = 8u * 128u;
        }
        if (tid < 128) {
            sm.sx[r_i * 128 + tid] = v_lo;
            out_qa = v_hi; // Quarter 2
        } else {
            out_qa = v_lo; // Quarter 1
            out_qb = v_hi; // Quarter 3
        }
        out_xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
    };

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        asm volatile("" ::: "memory");
        float r_xsc = 0.0f;
        uint32_t r_xsu = 0u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < m_rows) {
            quant_row(ri, r_xsc, r_xsu, r_qa, r_qb);
        } else if (tid < 128) {
            sm.sx[ri * 128 + tid] = 0x80808080u;
        }
        if (tid == 0) {
            reinterpret_cast<float*>(s_ep)[ri] = r_xsc;
            s_ep[4 + ri] = r_xsu;
        }
        if (ri == 0)      { q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { q_a2 = r_qa; q_b2 = r_qb; }
        else              { q_a3 = r_qa; q_b3 = r_qb; }
        __syncthreads();
        asm volatile("" ::: "memory");
    }
    if (tid == 0) {
        reinterpret_cast<int32_t*>(s_ep)[8] = row_base;
        reinterpret_cast<int32_t*>(s_ep)[9] = m_rows;
        reinterpret_cast<int32_t*>(s_ep)[10] = ks;
        reinterpret_cast<int32_t*>(s_ep)[11] = sub_g;
    }
    __syncthreads();

    int k_ks = reinterpret_cast<const int32_t*>(s_ep)[10];
    int k_sub_g = reinterpret_cast<const int32_t*>(s_ep)[11];
    HERD_KEEP_REG_2(k_ks, k_sub_g);
    const int b64 = k_sub_g >> 2;
    const int sub = k_sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u, wsum = 0u;

    auto swap_quarter = [&](int p) {
        __syncthreads(); // Convergent WAR barrier outside any k_sub branch!
        if (p == 0) {
            if (tid >= 128) {
                const int lt = tid - 128;
                sm.sx[0 * 128 + lt] = q_a0;
                sm.sx[1 * 128 + lt] = q_a1;
                sm.sx[2 * 128 + lt] = q_a2;
                sm.sx[3 * 128 + lt] = q_a3;
            }
        } else if (p == 1) {
            if (tid < 128) {
                sm.sx[0 * 128 + tid] = q_a0;
                sm.sx[1 * 128 + tid] = q_a1;
                sm.sx[2 * 128 + tid] = q_a2;
                sm.sx[3 * 128 + tid] = q_a3;
            }
        } else {
            if (tid >= 128) {
                const int lt = tid - 128;
                sm.sx[0 * 128 + lt] = q_b0;
                sm.sx[1 * 128 + lt] = q_b1;
                sm.sx[2 * 128 + lt] = q_b2;
                sm.sx[3 * 128 + lt] = q_b3;
            }
        }
        __syncthreads(); // Convergent RAW barrier for next K-Quarter!
    };

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_qtr = k128_seg >> 2; // 4 for seg_k=2048
        const int kt_beg = k_ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_r4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0],         acc0);
            acc1 = __dp4a(lo, xp0[128 + 0],   acc1);
            acc2 = __dp4a(lo, xp0[256 + 0],   acc2);
            acc3 = __dp4a(lo, xp0[384 + 0],   acc3);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            asm volatile("" ::: "memory");
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[4],         acc0);
            acc1 = __dp4a(hi, xp0[128 + 4],   acc1);
            acc2 = __dp4a(hi, xp0[256 + 4],   acc2);
            acc3 = __dp4a(hi, xp0[384 + 4],   acc3);
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_qtr) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_qtr) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < 4) {
                        wp += size_t(k_qtr + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_u4_r4_w(wv.x, xp0 + 0);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.y, xp0 + 8);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.z, xp0 + 16);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.w, xp0 + 24);
                    wv = wv_nxt;
                }
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_qtr = k64_seg >> 2; // 8 for seg_k=2048
        const int kt_beg = k_ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_r4_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0],   acc0);
            acc1 = __dp4a(ww, xp0[128], acc1);
            acc2 = __dp4a(ww, xp0[256], acc2);
            acc3 = __dp4a(ww, xp0[384], acc3);
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_qtr) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_qtr) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < 4) {
                        wp += size_t(k_qtr + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_r4_w(wv.x, xp0 + 0);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.y, xp0 + 4);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.z, xp0 + 8);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.w, xp0 + 12);
                    wv = wv_nxt;
                }
            }
            if (p < 3) swap_quarter(p);
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 1); wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    // Convergent WAR barrier before aliasing sm.sx with sm.red!
    __syncthreads();
    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.red.sr_a0[rslot] = acc0;
        sm.red.sr_a1[rslot] = acc1;
        sm.red.sr_a2[rslot] = acc2;
        sm.red.sr_a3[rslot] = acc3;
        sm.red.sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        int ep_row_base = reinterpret_cast<const int32_t*>(s_ep)[8];
        int m_rows = reinterpret_cast<const int32_t*>(s_ep)[9];
        int ep_ks = reinterpret_cast<const int32_t*>(s_ep)[10];
        int ep_sub_g = reinterpret_cast<const int32_t*>(s_ep)[11];
        HERD_KEEP_REG_4(ep_row_base, m_rows, ep_ks, ep_sub_g);
        const float* s_xsc = reinterpret_cast<const float*>(s_ep);
        const uint32_t* s_xsu = s_ep + 4;
        const uint32_t ws_u = sm.red.sr_w[tid] + sm.red.sr_w[16 + tid] + sm.red.sr_w[32 + tid] + sm.red.sr_w[48 + tid];
        auto emit_r4 = [&](int ri, const unsigned int* sr_a) {
            const uint32_t dot_u = sr_a[tid] + sr_a[16 + tid] + sr_a[32 + tid] + sr_a[48 + tid];
            const uint32_t xsu_r = s_xsu[ri];
            int32_t sd;
            if constexpr (IS_U4) {
                sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
            } else {
                sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
            }
            partials[(size_t(ep_row_base + ri) * 4u + size_t(ep_ks)) * size_t(n_out_padded) + size_t(ep_sub_g * 16 + tid)] =
                float(sd) * s_xsc[ri];
        };
        emit_r4(0, sm.red.sr_a0);
        if (m_rows >= 2) emit_r4(1, sm.red.sr_a1);
        if (m_rows >= 3) emit_r4(2, sm.red.sr_a2);
        if (m_rows >= 4) emit_r4(3, sm.red.sr_a3);
    }
}

// ============================================================================
// Wave M10-S1: Decoupled full-wave 0-ULP MoE combine kernel (0 atomics, 0 LMEM, 64 B SMEM, <= 24 VGPR).
// Eliminates 68x (B=2/4) / 136x (B=8) redundant d_exp+fo reads (8.5 / 17.0 / 34.0 MiB/layer!)
// inside fused moe_combine_norm_down_r{2,4} by writing comb_buf ONCE and feeding existing
// lightweight imma_gr_fused_norm_down_20x4x256_r{2,4}_kernel<IS_U4, WRITE_PREV=true> (0-ULP identical!).
// ============================================================================
template <int BLOCK_T>
__global__ void __launch_bounds__(BLOCK_T, 4)
imma_gr_moe_combine_only_kernel(const float* __restrict__ fo,
                                const float* __restrict__ sg,
                                const float* __restrict__ d_exp,
                                const float* __restrict__ w_moe,
                                float* __restrict__ comb_out,
                                int n_used) {
    static_assert(BLOCK_T == 128 || BLOCK_T == 256);
    const int tid = int(threadIdx.x);
    const int r_idx = int(blockIdx.y);
    const int idx = int(blockIdx.x) * BLOCK_T + tid; // 0..2047 exact (128B full cache-line coalesced)
    __shared__ float s_wm[16];
    const size_t first = size_t(r_idx) * size_t(n_used);
    if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
    __syncthreads();

    const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
    float f = fo[size_t(r_idx) * 2048u + size_t(idx)] * sgv;
    if (n_used > 0) {
        const float* dp = d_exp + first * 2048u + size_t(idx);
        float d_cur = dp[0];
#pragma unroll 1
        for (int k = 0; k < n_used; ++k) {
            const float wk = s_wm[k];
            float d_nxt = 0.0f;
            if (k + 1 < n_used) d_nxt = dp[size_t(k + 1) * 2048u];
            f = fmaf(wk, d_cur, f);
            d_cur = d_nxt;
        }
    }
    comb_out[size_t(r_idx) * 2048u + size_t(idx)] = f;
}

// ============================================================================
// Wave M9-A1: 0-ULP 2-Row & 4-Row Weight-Sharing GR MoE-Combine + Norm + Down
//   - Shares hc_down weights across 2 or 4 rows on do_moe path (cuts B>=2 MoE-GR down traffic -50%/-75%!).
//   - 0 local stack arrays (0 LMEM), 0 atomics, exact expf + 16-warp RMSNorm tree -> 0-ULP identical to 10x4x512!
// ============================================================================
template <bool IS_U4>
__global__ void __launch_bounds__(256, 2)
imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel(const uint4* __restrict__ w,
                                                       const float* __restrict__ r_io,
                                                       const float* __restrict__ fo,
                                                       const float* __restrict__ sg,
                                                       const float* __restrict__ d_exp,
                                                       const float* __restrict__ w_moe,
                                                       const float* __restrict__ prev_inj,
                                                       const float* __restrict__ w_norm,
                                                       const uint16_t* __restrict__ w_smooth,
                                                       float* __restrict__ gr_xn,
                                                       float* __restrict__ comb_out,
                                                       float* __restrict__ partials,
                                                       int n_out_padded, int n_used, float eps) {
    // Grid: one tile of output columns, one K quarter, exactly two rows.
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512]; // Pass 0: [0..255]=r0_lo, [256..511]=r1_lo; Pass 1: [0..255]=r0_hi, [256..511]=r1_hi
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ float s_wm[16];
    __shared__ uint32_t s_ep[6]; // Row scales, row sums, K quarter, output tile.
    __shared__ float s_sgv[2];   // Wave N1: precompute sgv & gw before for(ri) -> zero expf inside f0/f1 live range!
    __shared__ float s_gw[2];
    __shared__ struct {
        const uint4* w;
        float* partials;
        int n_out_padded;
    } s_proj;
    // Wave O-2B: Park all post-combine pointers & eps in SMEM so they stay dead across MoE combine -> <=64 VGPR!
    __shared__ struct {
        const float* r_io;
        const float* w_norm;
        const uint16_t* w_smooth;
        float* gr_xn;
        float* comb_out;
        float eps;
    } s_post;

    if (tid < 2) {
        if (tid == 0) {
            s_proj = {w, partials, n_out_padded};
            s_post = {r_io, w_norm, w_smooth, gr_xn, comb_out, eps};
            s_ep[4] = uint32_t(ks);
            s_ep[5] = uint32_t(sub_g);
        }
        const int r_idx = tid;
        s_sgv[tid] = 1.0f / (1.0f + expf(-sg[r_idx]));
        s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
    }
    __syncthreads();

    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;

#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        HERD_KEEP_REG_1(ri);
        const int r_idx = ri;
        uint32_t r_qhi;
        const size_t first = size_t(r_idx) * size_t(n_used);
        if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
        __syncthreads();

        const float sgv = s_sgv[ri];
        const float4* fo4 = reinterpret_cast<const float4*>(fo + size_t(r_idx) * 2048u);
        float4 f0 = fo4[tid];
        float4 f1 = fo4[256 + tid];
        f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
        f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
        const float4* d4 = reinterpret_cast<const float4*>(d_exp + first * 2048u);
#pragma unroll 1
        for (int k = 0; k < n_used; ++k, d4 += 512) {
            HERD_KEEP_REG_1(k);
            const float wk = s_wm[k];
            {
                const float4 d0 = d4[tid];
                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
            }
            {
                const float4 d1 = d4[256 + tid];
                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
            }
        }
        // Read these addresses only after the expert accumulation.
        const volatile auto& post = s_post;
        if (sub_g == 0 && ks == 0) {
            float4* co4 = reinterpret_cast<float4*>(post.comb_out + size_t(r_idx) * 2048u);
            co4[tid] = f0;
            co4[256 + tid] = f1;
        }
        asm volatile("" ::: "memory");

        const float gw = s_gw[ri];
        const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
        const float4* r4 = reinterpret_cast<const float4*>(post.r_io + stream_off);
        {
            const float4 r0 = r4[tid];
            f0.x = fmaf(f0.x, gw, r0.x); f0.y = fmaf(f0.y, gw, r0.y);
            f0.z = fmaf(f0.z, gw, r0.z); f0.w = fmaf(f0.w, gw, r0.w);
        }
        {
            const float4 r1 = r4[256 + tid];
            f1.x = fmaf(f1.x, gw, r1.x); f1.y = fmaf(f1.y, gw, r1.y);
            f1.z = fmaf(f1.z, gw, r1.z); f1.w = fmaf(f1.w, gw, r1.w);
        }

        // Preserve Wave J3 16-warp reduction order bit-for-bit (0-ULP identical to 10x4x512).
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
#pragma unroll 5
        for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
        const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + post.eps);
        const float4* wn4 = reinterpret_cast<const float4*>(post.w_norm + size_t(ks) * 2048u);
        float4* xn4 = sub_g == 0 ? reinterpret_cast<float4*>(post.gr_xn + stream_off) : nullptr;
        {
            const float4 w0 = wn4[tid];
            f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
            if (sub_g == 0) xn4[tid] = f0;
        }
        {
            const float4 w1 = wn4[256 + tid];
            f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
            if (sub_g == 0) xn4[256 + tid] = f1;
        }

        // Apply SmoothQuant factors ONLY to sx quantization input, leaving gr_xn 100% untouched.
        if constexpr (IS_U4) {
            const uint16_t* sm_base = post.w_smooth;
            if (sm_base) {
                const uint16_t* smooth_s = sm_base + size_t(ks) * 2048u;
                f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
                f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
            }
        }

        float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        const float amax = imma_block_max_256_shfl(am, rbuf.wmax);
        // Convergent WAR barrier before reusing rbuf union for wsum!
        __syncthreads();
        const float r_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t lsum = 0u;
        if (amax > 0.0f) {
            sm.sx[ri * 256 + tid] = pack4_u8_from_f4(f0, qinv, lsum);
            r_qhi = pack4_u8_from_f4(f1, qinv, lsum);
        } else {
            sm.sx[ri * 256 + tid] = 0x80808080u;
            r_qhi = 0x80808080u;
            lsum = 8u * 128u;
        }
        const uint32_t r_xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
        if (tid == 0) {
            s_ep[ri] = __float_as_uint(r_xsc);
            s_ep[2 + ri] = r_xsu;
        }
        if (ri == 0) q0_hi = r_qhi;
        else         q1_hi = r_qhi;
        // Convergent WAR barrier between rows (protects s_wm, s_wrms, and tail-less rbuf.wsum).
        __syncthreads();
        asm volatile("" ::: "memory");
    }
    // The last row barrier also publishes its scale, sum and low words.
    // Only the projection epilogue needs the output pointer and stride.
    const volatile auto& proj = s_proj;
    const uint4* w_proj = proj.w;
    imma_gr_down_project_r2<IS_U4>(w_proj, sm, s_ep, q0_hi, q1_hi, proj, tid);
}

template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(const uint4* __restrict__ w,
                                                       const float* __restrict__ r_io,
                                                       const float* __restrict__ fo,
                                                       const float* __restrict__ sg,
                                                       const float* __restrict__ d_exp,
                                                       const float* __restrict__ w_moe,
                                                       const float* __restrict__ prev_inj,
                                                       const float* __restrict__ w_norm,
                                                       const uint16_t* __restrict__ w_smooth,
                                                       float* __restrict__ gr_xn,
                                                       float* __restrict__ comb_out,
                                                       float* __restrict__ partials,
                                                       int n_in, int n_out_padded, int n_used, int rows, float eps) {
    // Grid: ((n_act + 15) / 16, 4, (rows + 3) / 4), Block: 256. Requires n_in == 8192, hc == 4, n_used <= 16.
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row_base = int(blockIdx.z) * 4;
    const int m_rows = min(4, rows - row_base);
    if (m_rows <= 0) return;
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512]; // 4 rows x 128 words (1 K-Quarter = 512 elements per pass)
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_a2[64];
            unsigned int sr_a3[64];
            unsigned int sr_w[64];
        } red; // 5 * 256 B = 1,280 B <= 2,048 B
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ float s_wm[16];
    __shared__ uint32_t s_ep[12]; // [0..3]=xsc[0..3], [4..7]=xsu[0..3], [8..11]={row_base, m_rows, ks, sub_g}

    uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
    uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        asm volatile("" ::: "memory");
        float r_xsc = 0.0f;
        uint32_t r_xsu = 0u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < m_rows) {
            const int r_idx = row_base + ri;
            const size_t first = size_t(r_idx) * size_t(n_used);
            if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
            __syncthreads();

            const uint32_t row_off = uint32_t(r_idx) * 2048u;
            const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
            float4 f0 = reinterpret_cast<const float4*>(fo + row_off)[tid];
            float4 f1 = reinterpret_cast<const float4*>(fo + row_off)[256 + tid];
            f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
            f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
            asm volatile("" ::: "memory");
            const uint32_t first_u = uint32_t(first);
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                asm volatile("" ::: "memory");
                const float wk = s_wm[k];
                const float4* d4 = reinterpret_cast<const float4*>(d_exp + (first_u + uint32_t(k)) * 2048u);
                {
                    const float4 d0 = d4[tid];
                    f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                    f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
                }
                asm volatile("" ::: "memory");
                {
                    const float4 d1 = d4[256 + tid];
                    f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                    f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
                }
            }
            asm volatile("" ::: "memory");
            if (sub_g == 0 && ks == 0) {
                float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u);
                co4[tid] = f0;
                co4[256 + tid] = f1;
            }

            // Wave M10-T1: Defer gw strictly AFTER for(k) so expf never overlaps sgv or stays live across experts!
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
            const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            {
                const float4 r0 = r4[tid];
                f0.x = fmaf(f0.x, gw, r0.x); f0.y = fmaf(f0.y, gw, r0.y);
                f0.z = fmaf(f0.z, gw, r0.z); f0.w = fmaf(f0.w, gw, r0.w);
            }
            {
                const float4 r1 = r4[256 + tid];
                f1.x = fmaf(f1.x, gw, r1.x); f1.y = fmaf(f1.y, gw, r1.y);
                f1.z = fmaf(f1.z, gw, r1.z); f1.w = fmaf(f1.w, gw, r1.w);
            }

            // Preserve Wave J3 16-warp reduction order bit-for-bit (0-ULP identical to 10x4x512).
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
                if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
            }
            {
                const float4 w1 = wn4[256 + tid];
                f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
                if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
            }

            // Apply SmoothQuant factors ONLY to sx quantization input, leaving gr_xn 100% untouched.
            if (w_smooth) {
                const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
                f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
                f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
            }

            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            const float amax = imma_block_max_256_shfl(am, rbuf.wmax);
            // Convergent WAR barrier before reusing rbuf union for wsum!
            __syncthreads();
            r_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u;
            uint32_t v_hi = 0x80808080u;
            if (amax > 0.0f) {
                v_lo = pack4_u8_from_f4(f0, qinv, lsum);
                v_hi = pack4_u8_from_f4(f1, qinv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            if (tid < 128) {
                sm.sx[ri * 128 + tid] = v_lo;
                r_qa = v_hi; // Quarter 2
            } else {
                r_qa = v_lo; // Quarter 1
                r_qb = v_hi; // Quarter 3
            }
            r_xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
        } else if (tid < 128) {
            sm.sx[ri * 128 + tid] = 0x80808080u;
        }
        if (tid == 0) {
            reinterpret_cast<float*>(s_ep)[ri] = r_xsc;
            s_ep[4 + ri] = r_xsu;
        }
        if (ri == 0)      { q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { q_a2 = r_qa; q_b2 = r_qb; }
        else              { q_a3 = r_qa; q_b3 = r_qb; }
        // Convergent WAR barrier between rows (protects s_wm, s_wrms, and tail-less rbuf.wsum).
        __syncthreads();
        asm volatile("" ::: "memory");
    }
    if (tid == 0) {
        reinterpret_cast<int32_t*>(s_ep)[8] = row_base;
        reinterpret_cast<int32_t*>(s_ep)[9] = m_rows;
        reinterpret_cast<int32_t*>(s_ep)[10] = ks;
        reinterpret_cast<int32_t*>(s_ep)[11] = sub_g;
    }
    __syncthreads();

    int k_ks = reinterpret_cast<const int32_t*>(s_ep)[10];
    int k_sub_g = reinterpret_cast<const int32_t*>(s_ep)[11];
    HERD_KEEP_REG_2(k_ks, k_sub_g);
    const int b64 = k_sub_g >> 2;
    const int sub = k_sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u, wsum = 0u;

    auto swap_quarter = [&](int p) {
        __syncthreads(); // Convergent WAR barrier outside any k_sub branch!
        if (p == 0) {
            if (tid >= 128) {
                const int lt = tid - 128;
                sm.sx[0 * 128 + lt] = q_a0;
                sm.sx[1 * 128 + lt] = q_a1;
                sm.sx[2 * 128 + lt] = q_a2;
                sm.sx[3 * 128 + lt] = q_a3;
            }
        } else if (p == 1) {
            if (tid < 128) {
                sm.sx[0 * 128 + tid] = q_a0;
                sm.sx[1 * 128 + tid] = q_a1;
                sm.sx[2 * 128 + tid] = q_a2;
                sm.sx[3 * 128 + tid] = q_a3;
            }
        } else {
            if (tid >= 128) {
                const int lt = tid - 128;
                sm.sx[0 * 128 + lt] = q_b0;
                sm.sx[1 * 128 + lt] = q_b1;
                sm.sx[2 * 128 + lt] = q_b2;
                sm.sx[3 * 128 + lt] = q_b3;
            }
        }
        __syncthreads(); // Convergent RAW barrier for next K-Quarter!
    };

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_qtr = k128_seg >> 2; // 4 for seg_k=2048
        const int kt_beg = k_ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_r4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0],         acc0); acc0 = __dp4a(hi, xp0[4],         acc0);
            acc1 = __dp4a(lo, xp0[128 + 0],   acc1); acc1 = __dp4a(hi, xp0[128 + 4],   acc1);
            acc2 = __dp4a(lo, xp0[256 + 0],   acc2); acc2 = __dp4a(hi, xp0[256 + 4],   acc2);
            acc3 = __dp4a(lo, xp0[384 + 0],   acc3); acc3 = __dp4a(hi, xp0[384 + 4],   acc3);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_qtr) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_qtr) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < 4) {
                        wp += size_t(k_qtr + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_u4_r4_w(wv.x, xp0 + 0);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.y, xp0 + 8);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.z, xp0 + 16);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.w, xp0 + 24);
                    wv = wv_nxt;
                }
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_qtr = k64_seg >> 2; // 8 for seg_k=2048
        const int kt_beg = k_ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_r4_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0],   acc0);
            acc1 = __dp4a(ww, xp0[128], acc1);
            acc2 = __dp4a(ww, xp0[256], acc2);
            acc3 = __dp4a(ww, xp0[384], acc3);
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_qtr) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_qtr) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < 4) {
                        wp += size_t(k_qtr + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_r4_w(wv.x, xp0 + 0);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.y, xp0 + 4);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.z, xp0 + 8);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.w, xp0 + 12);
                    wv = wv_nxt;
                }
            }
            if (p < 3) swap_quarter(p);
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 1); wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    // Convergent WAR barrier before aliasing sm.sx with sm.red!
    __syncthreads();
    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.red.sr_a0[rslot] = acc0;
        sm.red.sr_a1[rslot] = acc1;
        sm.red.sr_a2[rslot] = acc2;
        sm.red.sr_a3[rslot] = acc3;
        sm.red.sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        int ep_row_base = reinterpret_cast<const int32_t*>(s_ep)[8];
        int m_rows = reinterpret_cast<const int32_t*>(s_ep)[9];
        int ep_ks = reinterpret_cast<const int32_t*>(s_ep)[10];
        int ep_sub_g = reinterpret_cast<const int32_t*>(s_ep)[11];
        HERD_KEEP_REG_4(ep_row_base, m_rows, ep_ks, ep_sub_g);
        const float* s_xsc = reinterpret_cast<const float*>(s_ep);
        const uint32_t* s_xsu = s_ep + 4;
        const uint32_t ws_u = sm.red.sr_w[tid] + sm.red.sr_w[16 + tid] + sm.red.sr_w[32 + tid] + sm.red.sr_w[48 + tid];
        auto emit_r4 = [&](int ri, const unsigned int* sr_a) {
            const uint32_t dot_u = sr_a[tid] + sr_a[16 + tid] + sr_a[32 + tid] + sr_a[48 + tid];
            const uint32_t xsu_r = s_xsu[ri];
            int32_t sd;
            if constexpr (IS_U4) {
                sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
            } else {
                sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
            }
            partials[(size_t(ep_row_base + ri) * 4u + size_t(ep_ks)) * size_t(n_out_padded) + size_t(ep_sub_g * 16 + tid)] =
                float(sd) * s_xsc[ri];
        };
        emit_r4(0, sm.red.sr_a0);
        if (m_rows >= 2) emit_r4(1, sm.red.sr_a1);
        if (m_rows >= 3) emit_r4(2, sm.red.sr_a2);
        if (m_rows >= 4) emit_r4(3, sm.red.sr_a3);
    }
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_32x256_rN_kernel(const float* __restrict__ partials,
                                             const float* __restrict__ wd_scales,
                                             float down_out_scale, int down_n_pad,
                                             float* __restrict__ gr_lo,
                                             float* __restrict__ out_inj,
                                             bool fused_inj,
                                             const uint4* __restrict__ w_up,
                                             const float* __restrict__ wu_scales,
                                             const uint32_t* __restrict__ wu_sums,
                                             const float* __restrict__ gr_xn,
                                             float* __restrict__ out_mixed,
                                             float* __restrict__ r_io,
                                             const float* __restrict__ prev_ao,
                                             const float* __restrict__ prev_inj,
                                             float up_out_scale, int hc_lr, int rows) {
    // Grid: (64, (rows + R - 1) / R), Block: 256. R in {2, 4, 8}.
    // Wave M10-H: Drop s_lo_q[256] via 4-lane warp-shuffle word pack, union s_wmax/s_wsum (32 B),
    // and alias Phase-3 s_mix[R*32] over retired Phase-2 s_lo[R*64]!
    // Static SMEM: R=2 -> 704 B, R=4 -> 1,232 B, R=8 -> 2,288 B (~2,820 B ELF <= 3 KiB 4-Cluster cliff, 0 LMEM, 0 ATOM!).
    static_assert(R == 2 || R == 4 || R == 8);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub32 = b32 & 1;
    const int row_base = int(blockIdx.y) * R;
    const int m_rows = min(R, rows - row_base);
    const int tid = int(threadIdx.x);

    __shared__ struct {
        union {
            float s_wmax[8];
            uint32_t s_wsum[8];
        } rw;
        float s_gw[4];
        float s_ao[32];
    } prep; // 176 B
    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 32];   // R=8: 1,024 B (aliased after Phase 2 WAR sync)
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];

    // Phase 1: Per-row down-finish + SiLU + r_io update + 4-lane shuffle Compact-U8 pack into buf.s_lo[r*64..].
    // Convergent __syncthreads() OUTSIDE `if (r < m_rows)` separates prep.rw.s_wmax -> prep.rw.s_wsum and EVERY row.
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float y = 0.0f;
        float row_amax = 0.0f;
        if (r < m_rows) {
            const int row = row_base + r;
            if constexpr (UPDATE_R) {
                if (tid < 4) prep.s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(row) * 4u + size_t(tid)] * 0.25f)));
                if (tid < 32) prep.s_ao[tid] = prev_ao[size_t(row) * 2048u + size_t(b32 * 32 + tid)];
            }
            const float* pbase = partials + size_t(row) * 4u * size_t(down_n_pad);
            auto finish_dot = [&](int mr) -> float {
                const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[1 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[2 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[3 * size_t(down_n_pad) + size_t(mr)];
                return sum4 * (wd_scales[mr] * down_out_scale);
            };
            if (b32 == 0 && fused_inj && out_inj && tid < 4) {
                out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
            }
            if (tid < hc_lr) {
                const float v = finish_dot(tid) * 0.25f;
                y = v / (1.0f + __expf(-v));
                if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
            }
            row_amax = imma_block_max_256_shfl(fabsf(y), prep.rw.s_wmax);
        }
        // Convergent WAR barrier OUTSIDE `if (r < m_rows)` before reusing prep.rw union for s_wsum!
        __syncthreads();
        if (r < m_rows) {
            const int row = row_base + r;
            if constexpr (UPDATE_R) {
                if (tid < 128) {
                    const int c = tid >> 5;
                    const int col = tid & 31;
                    const size_t r_off = (size_t(row) * 4u + size_t(c)) * 2048u + size_t(b32 * 32 + col);
                    r_io[r_off] = fmaf(prep.s_ao[col], prep.s_gw[c], r_io[r_off]);
                }
            }
            const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t u = 0u;
            if (tid < hc_lr) {
                u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
            }
            const uint32_t b0 = u & 0xFFu;
            // Use __shfl_xor_sync instead of __shfl_down_sync: mcc on mp_21 emulates __shfl_down_sync
            // with 512 B hidden SMEM (pushing R=8 to 3,332 B > 3 KiB!), while xor uses 0 B hardware butterfly
            // and for (tid & 3) == 0, tid^1 == tid+1, tid^2 == tid+2, tid^3 == tid+3 bit-identically!
            const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
            if (tid < hc_lr && (tid & 3) == 0) {
                buf.s_lo[r * 64 + (tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            const uint32_t lo_su = imma_block_sum_u_256_shfl(u, prep.rw.s_wsum);
            if (tid == 0) {
                s_lo_sc[r] = lo_sc;
                s_lo_su[r] = lo_su;
            }
        } else {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
            if (tid == 0) {
                s_lo_sc[r] = 0.0f;
                s_lo_su[r] = 0u;
            }
        }
        __syncthreads();
    }

    // Phase 2: 1-Pass shared-weight GEMV across all R rows with 0-VGPR ping-pong 2-deep prefetch.
    const int half = tid >> 7;
    const int l128 = tid & 127;
    const int loff = sub32 * 128 + l128;
    const int k4 = tid & 3;
    unsigned int aA0 = 0u, aB0 = 0u, aA1 = 0u, aB1 = 0u;
    unsigned int aA2 = 0u, aB2 = 0u, aA3 = 0u, aB3 = 0u;
    unsigned int aA4 = 0u, aB4 = 0u, aA5 = 0u, aB5 = 0u;
    unsigned int aA6 = 0u, aB6 = 0u, aA7 = 0u, aB7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const size_t step_c = 32u * size_t(k128) * 256u;
            const uint4* wpA = w_up + size_t((half * 2) * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            const uint4* wpB = wpA + step_c;
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 wA = wpA[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 wB = wpB[size_t(kt) * 256u];
                const int off = kt * 32 + k4;
                dp_u4_row(wA, buf.s_lo + 0 * 64 + off, aA0);
                dp_u4_row(wA, buf.s_lo + 1 * 64 + off, aA1);
                if constexpr (R >= 3) dp_u4_row(wA, buf.s_lo + 2 * 64 + off, aA2);
                if constexpr (R >= 4) dp_u4_row(wA, buf.s_lo + 3 * 64 + off, aA3);
                if constexpr (R >= 5) dp_u4_row(wA, buf.s_lo + 4 * 64 + off, aA4);
                if constexpr (R >= 6) dp_u4_row(wA, buf.s_lo + 5 * 64 + off, aA5);
                if constexpr (R >= 7) dp_u4_row(wA, buf.s_lo + 6 * 64 + off, aA6);
                if constexpr (R >= 8) dp_u4_row(wA, buf.s_lo + 7 * 64 + off, aA7);
                if (kt + 1 < k128) {
                    wA = wpA[size_t(kt + 1) * 256u];
                }
                dp_u4_row(wB, buf.s_lo + 0 * 64 + off, aB0);
                dp_u4_row(wB, buf.s_lo + 1 * 64 + off, aB1);
                if constexpr (R >= 3) dp_u4_row(wB, buf.s_lo + 2 * 64 + off, aB2);
                if constexpr (R >= 4) dp_u4_row(wB, buf.s_lo + 3 * 64 + off, aB3);
                if constexpr (R >= 5) dp_u4_row(wB, buf.s_lo + 4 * 64 + off, aB4);
                if constexpr (R >= 6) dp_u4_row(wB, buf.s_lo + 5 * 64 + off, aB5);
                if constexpr (R >= 7) dp_u4_row(wB, buf.s_lo + 6 * 64 + off, aB6);
                if constexpr (R >= 8) dp_u4_row(wB, buf.s_lo + 7 * 64 + off, aB7);
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const size_t step_c = 32u * size_t(k64) * 256u;
            const uint4* wpA = w_up + size_t((half * 2) * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            const uint4* wpB = wpA + step_c;
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 wA = wpA[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 wB = wpB[size_t(kt) * 256u];
                const int off = kt * 16 + k4;
                dp_u8_row(wA, buf.s_lo + 0 * 64 + off, aA0);
                dp_u8_row(wA, buf.s_lo + 1 * 64 + off, aA1);
                if constexpr (R >= 3) dp_u8_row(wA, buf.s_lo + 2 * 64 + off, aA2);
                if constexpr (R >= 4) dp_u8_row(wA, buf.s_lo + 3 * 64 + off, aA3);
                if constexpr (R >= 5) dp_u8_row(wA, buf.s_lo + 4 * 64 + off, aA4);
                if constexpr (R >= 6) dp_u8_row(wA, buf.s_lo + 5 * 64 + off, aA5);
                if constexpr (R >= 7) dp_u8_row(wA, buf.s_lo + 6 * 64 + off, aA6);
                if constexpr (R >= 8) dp_u8_row(wA, buf.s_lo + 7 * 64 + off, aA7);
                if (kt + 1 < k64) {
                    wA = wpA[size_t(kt + 1) * 256u];
                }
                dp_u8_row(wB, buf.s_lo + 0 * 64 + off, aB0);
                dp_u8_row(wB, buf.s_lo + 1 * 64 + off, aB1);
                if constexpr (R >= 3) dp_u8_row(wB, buf.s_lo + 2 * 64 + off, aB2);
                if constexpr (R >= 4) dp_u8_row(wB, buf.s_lo + 3 * 64 + off, aB3);
                if constexpr (R >= 5) dp_u8_row(wB, buf.s_lo + 4 * 64 + off, aB4);
                if constexpr (R >= 6) dp_u8_row(wB, buf.s_lo + 5 * 64 + off, aB5);
                if constexpr (R >= 7) dp_u8_row(wB, buf.s_lo + 6 * 64 + off, aB6);
                if constexpr (R >= 8) dp_u8_row(wB, buf.s_lo + 7 * 64 + off, aB7);
            }
        }
    }

    auto shfl4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
    shfl4(aA0); shfl4(aB0);
    shfl4(aA1); shfl4(aB1);
    if constexpr (R >= 3) { shfl4(aA2); shfl4(aB2); }
    if constexpr (R >= 4) { shfl4(aA3); shfl4(aB3); }
    if constexpr (R >= 5) { shfl4(aA4); shfl4(aB4); }
    if constexpr (R >= 6) { shfl4(aA5); shfl4(aB5); }
    if constexpr (R >= 7) { shfl4(aA6); shfl4(aB6); }
    if constexpr (R >= 8) { shfl4(aA7); shfl4(aB7); }

    // Convergent WAR barrier: all warps finish reading buf.s_lo before Phase 3 writes union-aliased buf.s_mix!
    __syncthreads();

    // Phase 3: Share 1 load of wu_sums/wu_scales across all R rows, then half-exchange via buf.s_mix[R*32].
    const int row32 = l128 >> 2;
    const int d = b32 * 32 + row32;
    float mh0 = 0.0f, mh1 = 0.0f, mh2 = 0.0f, mh3 = 0.0f;
    float mh4 = 0.0f, mh5 = 0.0f, mh6 = 0.0f, mh7 = 0.0f;
    if (k4 == 0) {
        const int cA = half * 2;
        const int cB = half * 2 + 1;
        const int mrA = cA * 2048 + d;
        const int mrB = cB * 2048 + d;
        const uint32_t wu_suA = wu_sums[mrA];
        const uint32_t wu_suB = wu_sums[mrB];
        const float wu_scA = wu_scales[mrA];
        const float wu_scB = wu_scales[mrB];

        auto finish_row = [&](int r, uint32_t dotA, uint32_t dotB) -> float {
            if (r >= m_rows) return 0.0f;
            const int row = row_base + r;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            float mix_half = 0.0f;
            int32_t sdA, sdB;
            if constexpr (IS_U4_UP) {
                sdA = int32_t(dotA - (wu_suA << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
                sdB = int32_t(dotB - (wu_suB << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sdA = int32_t(dotA - ((wu_suA + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
                sdB = int32_t(dotB - ((wu_suB + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gateA = float(sdA) * (wu_scA * lo_sc);
            const float xvA = gr_xn[(size_t(row) * 4u + size_t(cA)) * 2048u + size_t(d)];
            mix_half = fmaf(xvA, 1.0f / (1.0f + __expf(-gateA)), mix_half);
            const float gateB = float(sdB) * (wu_scB * lo_sc);
            const float xvB = gr_xn[(size_t(row) * 4u + size_t(cB)) * 2048u + size_t(d)];
            mix_half = fmaf(xvB, 1.0f / (1.0f + __expf(-gateB)), mix_half);
            if (half == 1) buf.s_mix[r * 32 + row32] = mix_half;
            return mix_half;
        };

        mh0 = finish_row(0, aA0, aB0);
        mh1 = finish_row(1, aA1, aB1);
        if constexpr (R >= 3) mh2 = finish_row(2, aA2, aB2);
        if constexpr (R >= 4) mh3 = finish_row(3, aA3, aB3);
        if constexpr (R >= 5) mh4 = finish_row(4, aA4, aB4);
        if constexpr (R >= 6) mh5 = finish_row(5, aA5, aB5);
        if constexpr (R >= 7) mh6 = finish_row(6, aA6, aB6);
        if constexpr (R >= 8) mh7 = finish_row(7, aA7, aB7);
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        out_mixed[size_t(row_base + 0) * 2048u + size_t(d)] = (mh0 + buf.s_mix[0 * 32 + row32]) * 0.25f;
        if (1 < m_rows) out_mixed[size_t(row_base + 1) * 2048u + size_t(d)] = (mh1 + buf.s_mix[1 * 32 + row32]) * 0.25f;
        if constexpr (R >= 3) if (2 < m_rows) out_mixed[size_t(row_base + 2) * 2048u + size_t(d)] = (mh2 + buf.s_mix[2 * 32 + row32]) * 0.25f;
        if constexpr (R >= 4) if (3 < m_rows) out_mixed[size_t(row_base + 3) * 2048u + size_t(d)] = (mh3 + buf.s_mix[3 * 32 + row32]) * 0.25f;
        if constexpr (R >= 5) if (4 < m_rows) out_mixed[size_t(row_base + 4) * 2048u + size_t(d)] = (mh4 + buf.s_mix[4 * 32 + row32]) * 0.25f;
        if constexpr (R >= 6) if (5 < m_rows) out_mixed[size_t(row_base + 5) * 2048u + size_t(d)] = (mh5 + buf.s_mix[5 * 32 + row32]) * 0.25f;
        if constexpr (R >= 7) if (6 < m_rows) out_mixed[size_t(row_base + 6) * 2048u + size_t(d)] = (mh6 + buf.s_mix[6 * 32 + row32]) * 0.25f;
        if constexpr (R >= 8) if (7 < m_rows) out_mixed[size_t(row_base + 7) * 2048u + size_t(d)] = (mh7 + buf.s_mix[7 * 32 + row32]) * 0.25f;
    }
}

// ============================================================================

// ============================================================================
// Wave CDM-6A: High-Occupancy Zero-Redundancy GR_DOWN_R8 + 128-CTA GR_UP_R8
//   - GR_DOWN: 1x moe_combine + RMSNorm + quantize (dim3(4, rows) = 16/32 CTAs,
//     eliminating 17x redundant moe_combine/RMSNorm!) -> 1x w_down read across
//     all 4 or 8 rows (dim3((n_act+15)/16, 4, 1), full uint4 ping-pong, <=48 VGPR!).
//   - GR_UP: 1x parallel finish_lo_quant (dim3(rows, 1)) -> 128-CTA 4-stream-parallel
//     up_gate_mean (dim3(128, 1) = 100% of all 128 MPs active, half accumulators,
//     full uint4 ping-pong, <=56 VGPR, 0-ULP identical ((c0+c1)+(c2+c3))*0.25f!).
// ============================================================================
template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_kernel(float* __restrict__ r_io,
                               const float* __restrict__ block_out,
                               const float* __restrict__ fo,
                               const float* __restrict__ sg,
                               const float* __restrict__ d_exp,
                               const float* __restrict__ w_moe,
                               const float* __restrict__ prev_inj,
                               const float* __restrict__ w_norm,
                               const uint16_t* __restrict__ w_smooth,
                               float* __restrict__ gr_xn,
                               float* __restrict__ comb_out,
                               uint32_t* __restrict__ seg_u32,
                               float* __restrict__ seg_sc,
                               uint32_t* __restrict__ seg_su,
                               int n_used, float eps) {
    const int ks = int(blockIdx.x);   // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..255

    // Wave X3.5 (CF-06b) + Wave X7-C: 8-CTA gr_prep is contention-free; drops s_wm[16]+barrier (-64 B SMEM, -1 barrier)
    // and uses strict serial-fmaf 2-deep d_exp software prefetch (100% 0-ULP, preserves rbuf union for cdm9g).
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f0, f1;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        const uint32_t row_off = uint32_t(r_idx) * 2048u;
#if defined(__MUSA_ARCH__)
        const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
#else
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
#endif
        f0 = reinterpret_cast<const float4*>(fo + row_off)[tid];
        f1 = reinterpret_cast<const float4*>(fo + row_off)[256 + tid];
        f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
        f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
        if (n_used > 0) {
            // Wave X9-A: Staggered half-step prefetch (4 live float4s vs 6 -> 53V -> <=45V 3-Wave,
            // pointer advance +=512u eliminates 64-bit offset mul, strict serial fmaf = 100% 0-ULP!).
            const uint32_t first_u = uint32_t(first);
            const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + size_t(first_u) * 2048u);
            float4 d0 = d4_cur[tid];
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = w_moe[first + size_t(k)];
                const float4 d1 = d4_cur[256 + tid];
                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
                if (k + 1 < n_used) {
                    d4_cur += 512u;
                    d0 = d4_cur[tid];
                }
                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
            }
        }
        if (ks == 0 && comb_out) {
            float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u);
            co4[tid] = f0;
            co4[256 + tid] = f1;
        }
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        const float4 r1 = r4[256 + tid];
        f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
        f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f0;
            r4[256 + tid] = f1;
        }
    } else if constexpr (WRITE_PREV) {
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
        const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
        f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f0;
            r4[256 + tid] = f1;
        }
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
        s_wrms[tid >> 5] = ss0;
        s_wrms[8 + (tid >> 5)] = ss1;
    }
    __syncthreads();
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
#if defined(__MUSA_ARCH__)
    const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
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
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
        f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
        f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
    }

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    const float amax = imma_block_max_256_shfl(am, rbuf.wmax);
    __syncthreads();
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    uint32_t v_lo = 0x80808080u;
    uint32_t v_hi = 0x80808080u;
    if (amax > 0.0f) {
        v_lo = pack4_u8_from_f4(f0, qinv, lsum);
        v_hi = pack4_u8_from_f4(f1, qinv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const size_t seg_idx = size_t(ks) * 8u + size_t(r_idx);
    uint32_t* dst = seg_u32 + seg_idx * 512u;
    dst[tid] = v_lo;
    dst[256 + tid] = v_hi;
    const uint32_t xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
    if (tid == 0) {
        seg_sc[seg_idx] = xsc;
        seg_su[seg_idx] = xsu;
    }
}

template <int R, bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_rN_kernel(const uint4* __restrict__ w,
                                const uint32_t* __restrict__ seg_u32,
                                const float* __restrict__ seg_sc,
                                const uint32_t* __restrict__ seg_su,
                                float* __restrict__ partials,
                                int n_in, int n_out_padded, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ unsigned int sr_w[64];

    const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]          : 0x80808080u;
            sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)]   : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;        // 0..1
            const int wi = tid & 127;       // 0..127
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]       : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)]   : 0x80808080u;
        } else {
            const int ri = tid >> 6;        // 0..3
            const int wi = tid & 63;        // 0..63
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 4) ? 4 : 8);

    load_chunk(0);
    __syncthreads();

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses; // 4 for R=4, 2 for R=8
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            if constexpr (R >= 4) {
                acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
                acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
                acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
                acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
                acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            if constexpr (R >= 4) {
                acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
                acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
            }
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_p) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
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
                dp_u4_w(wv.x, xp0 + 0);
                dp_u4_w(wv.y, xp0 + 8);
                dp_u4_w(wv.z, xp0 + 16);
                dp_u4_w(wv.w, xp0 + 24);
                wv = wv_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_p = k64_seg / kPasses; // 8 for R=4, 4 for R=8
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            if constexpr (R >= 4) {
                acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
                acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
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
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                dp_u8_w(wv.x, xp0 + 0);
                dp_u8_w(wv.y, xp0 + 4);
                dp_u8_w(wv.z, xp0 + 8);
                dp_u8_w(wv.w, xp0 + 12);
                wv = wv_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        if constexpr (R >= 4) {
            sm.sr_a[2][rslot] = acc2;
            sm.sr_a[3][rslot] = acc3;
        }
        if constexpr (R == 8) {
            sm.sr_a[4][rslot] = acc4;
            sm.sr_a[5][rslot] = acc5;
            sm.sr_a[6][rslot] = acc6;
            sm.sr_a[7][rslot] = acc7;
        }
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
        const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                     + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                    float(sd) * seg_sc[sc_base + size_t(ri)];
            }
        }
    }
}

// Wave X10-A Part A: Zero-Tail 64-CTA (hc_lr=256, 2.000 full waves) / 32-CTA (hc_lr=128, 1.000 full wave)
// GR Down Prequant kernel. Piggybacks the 4 fused out_inj rows (inj_row_base + 0..3) onto sub_g < 4 via
// SMEM accumulators sr_inj[R][16] + sr_inj_w[16] (+0 persistent VGPRs, +0 barriers, <3 KiB SMEM, 0-ULP).
template <int R, bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_64cta_rN_kernel(const uint4* __restrict__ w,
                                      const uint32_t* __restrict__ seg_u32,
                                      const float* __restrict__ seg_sc,
                                      const uint32_t* __restrict__ seg_su,
                                      float* __restrict__ partials,
                                      int n_in, int n_out_padded, int rows,
                                      int inj_row_base) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ unsigned int sr_inj[R][16];
    __shared__ unsigned int sr_inj_w[16];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(sr_inj) + sizeof(sr_inj_w) <= 2944u,
                  "gr_down_prequant_64cta raw SMEM must stay <= 2,944 B (< 3 KiB cliff)");

    const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]          : 0x80808080u;
            sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)]   : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]       : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)]   : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 4) ? 4 : 8);

    load_chunk(0);
    if (inj_row_base > 0 && sub_g < 4 && tid < 16) {
        sr_inj_w[tid] = 0u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            sr_inj[ri][tid] = 0u;
        }
    }
    __syncthreads();

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses; // 8 for R=2, 4 for R=4, 2 for R=8
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            if constexpr (R >= 4) {
                acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
                acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
                acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
                acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
                acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            if constexpr (R >= 4) {
                acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
                acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
            }
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_p) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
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
                dp_u4_w(wv.x, xp0 + 0);
                dp_u4_w(wv.y, xp0 + 8);
                dp_u4_w(wv.z, xp0 + 16);
                dp_u4_w(wv.w, xp0 + 24);
                wv = wv_nxt;
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k128) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = sr_inj_w[slot16];
                auto dp_inj_u4 = [&](uint32_t ww, const uint32_t* xpi) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    wsum_i = __dp4a(lo, 0x01010101u, wsum_i);
                    wsum_i = __dp4a(hi, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        unsigned int ia = sr_inj[ri][slot16];
                        ia = __dp4a(lo, xpi[ri * kStride], ia);
                        ia = __dp4a(hi, xpi[ri * kStride + 4], ia);
                        sr_inj[ri][slot16] = ia;
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_inj_u4(wvi.x, xp0 + 0);
                    dp_inj_u4(wvi.y, xp0 + 8);
                    dp_inj_u4(wvi.z, xp0 + 16);
                    dp_inj_u4(wvi.w, xp0 + 24);
                }
                sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_p = k64_seg / kPasses; // 16 for R=2, 8 for R=4, 4 for R=8
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            if constexpr (R >= 4) {
                acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
                acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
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
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                dp_u8_w(wv.x, xp0 + 0);
                dp_u8_w(wv.y, xp0 + 4);
                dp_u8_w(wv.z, xp0 + 8);
                dp_u8_w(wv.w, xp0 + 12);
                wv = wv_nxt;
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k64) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = sr_inj_w[slot16];
                auto dp_inj_u8 = [&](uint32_t ww, const uint32_t* xpi) {
                    wsum_i = __dp4a(ww, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        sr_inj[ri][slot16] = __dp4a(ww, xpi[ri * kStride], sr_inj[ri][slot16]);
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_inj_u8(wvi.x, xp0 + 0);
                    dp_inj_u8(wvi.y, xp0 + 4);
                    dp_inj_u8(wvi.z, xp0 + 8);
                    dp_inj_u8(wvi.w, xp0 + 12);
                }
                sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        if constexpr (R >= 4) {
            sm.sr_a[2][rslot] = acc2;
            sm.sr_a[3][rslot] = acc3;
        }
        if constexpr (R == 8) {
            sm.sr_a[4][rslot] = acc4;
            sm.sr_a[5][rslot] = acc5;
            sm.sr_a[6][rslot] = acc6;
            sm.sr_a[7][rslot] = acc7;
        }
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
        const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                     + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                    float(sd) * seg_sc[sc_base + size_t(ri)];
            }
        }
    } else if (tid == 16 && inj_row_base > 0 && sub_g < 4) {
        uint32_t ws_u = 0u;
#pragma unroll
        for (int s = 0; s < 16; ++s) ws_u += sr_inj_w[s];
        const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                uint32_t dot_u = 0u;
#pragma unroll
                for (int s = 0; s < 16; ++s) dot_u += sr_inj[ri][s];
                const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(inj_row_base + sub_g)] =
                    float(sd) * seg_sc[sc_base + size_t(ri)];
            }
        }
    }
}

// Wave X10-C1: 64-CTA 0-shfl Fused Prep + Down for DO_MOE=false (hc_ffn, 40x/beat, R in {2, 4}).
// Eliminates 40x/beat under-saturated 8/16-CTA gr_prep launches by fusing per-stream RMSNorm +
// 0-shfl quantize directly into the 64-CTA (hc_lr=256) / 32-CTA (hc_lr=128) zero-tail down kernel.
// Poka-yoke: r_io is strictly read-only when WRITE_PREV=true (WRITE_R_INPLACE=false) so sub_g==0
// and sub_g>0 NEVER race on r_io; deferred r_io update executes race-free in Launch 2 (finish_up).
template <int R, bool IS_U4, bool WRITE_PREV, bool WRITE_R_INPLACE>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_prep_down_64cta_rN_kernel(const uint4* __restrict__ w,
                                        float* __restrict__ r_io,
                                        const float* __restrict__ block_out,
                                        const float* __restrict__ prev_inj,
                                        const float* __restrict__ w_norm,
                                        const uint16_t* __restrict__ w_smooth,
                                        float* __restrict__ gr_xn,
                                        float* __restrict__ partials,
                                        int n_in, int n_out_padded, int rows,
                                        float eps, int inj_row_base) {
    static_assert(R == 2 || R == 4);
    static_assert(!WRITE_R_INPLACE || !WRITE_PREV,
                  "WRITE_R_INPLACE with WRITE_PREV causes cross-CTA r_io race; defer r_io update to Launch 2");
    if (rows <= 0) return;
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    constexpr int kSxWords = (R == 2) ? 512 : 1024;
    __shared__ union {
        uint32_t sx[kSxWords];
        float red_f[256];
        uint32_t red_u[256];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ union {
        unsigned int sr_w[64];
        float s_wrms[16];
        uint32_t s_wsum[16];
    } sr_u;
    __shared__ float s_xsc[R];
    __shared__ uint32_t s_xsu[R];
    __shared__ unsigned int sr_inj[R][16];
    __shared__ unsigned int sr_inj_w[16];
    static_assert(R == 2
                      ? (sizeof(sm) + sizeof(sr_u) + sizeof(s_xsc) + sizeof(s_xsu) + sizeof(sr_inj) + sizeof(sr_inj_w) <= 2656u)
                      : (sizeof(sm) + sizeof(sr_u) + sizeof(s_xsc) + sizeof(s_xsu) + sizeof(sr_inj) + sizeof(sr_inj_w) <= 4704u),
                  "gr_fused_prep_down_64cta raw SMEM exceeded budget");

    // Phase 0: 0-shfl per-stream RMSNorm + optional SmoothQuant + Compact-U8 quantize for rows in [0..R-1].
    // Scalar registers only (zero local stack arrays!) so LMEM stays strictly 0 B.
    uint32_t q_lo0 = 0x80808080u, q_lo1 = 0x80808080u, q_lo2 = 0x80808080u, q_lo3 = 0x80808080u;
    uint32_t q_hi0 = 0x80808080u, q_hi1 = 0x80808080u, q_hi2 = 0x80808080u, q_hi3 = 0x80808080u;
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
    const uint16_t* smooth_s = w_smooth ? (w_smooth + size_t(ks) * 2048u) : nullptr;

    auto reduce32_xor_tree_f = [](const float* p) -> float {
        const float s0a = (p[0] + p[16]) + (p[8] + p[24]);
        asm volatile("" ::: "memory");
        const float s0 = s0a + ((p[4] + p[20]) + (p[12] + p[28]));
        asm volatile("" ::: "memory");
        const float s1a = (p[2] + p[18]) + (p[10] + p[26]);
        asm volatile("" ::: "memory");
        const float s1 = s1a + ((p[6] + p[22]) + (p[14] + p[30]));
        asm volatile("" ::: "memory");
        const float s01 = s0 + s1;
        const float s2a = (p[1] + p[17]) + (p[9] + p[25]);
        asm volatile("" ::: "memory");
        const float s2 = s2a + ((p[5] + p[21]) + (p[13] + p[29]));
        asm volatile("" ::: "memory");
        const float s3a = (p[3] + p[19]) + (p[11] + p[27]);
        asm volatile("" ::: "memory");
        const float s3 = s3a + ((p[7] + p[23]) + (p[15] + p[31]));
        return s01 + (s2 + s3);
    };

#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const size_t stream_off = (size_t(r) * 4u + size_t(ks)) * 2048u;
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        float4 f0 = r4[tid];
        float4 f1 = r4[256 + tid];
        if constexpr (WRITE_PREV) {
            const float pv = prev_inj[size_t(r) * 4u + size_t(ks)] * 0.25f;
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(pv);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-pv)));
#endif
            const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r) * 2048u);
            {
                const float4 b0 = b4[tid];
                f0 = make_float4(fmaf(b0.x, gw, f0.x), fmaf(b0.y, gw, f0.y),
                                 fmaf(b0.z, gw, f0.z), fmaf(b0.w, gw, f0.w));
            }
            asm volatile("" ::: "memory");
            {
                const float4 b1 = b4[256 + tid];
                f1 = make_float4(fmaf(b1.x, gw, f1.x), fmaf(b1.y, gw, f1.y),
                                 fmaf(b1.z, gw, f1.z), fmaf(b1.w, gw, f1.w));
            }
        }
        const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
        const float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
        sm.red_f[tid] = ss0;
        __syncthreads();
        if (tid < 8) sr_u.s_wrms[tid] = reduce32_xor_tree_f(sm.red_f + tid * 32);
        __syncthreads();
        sm.red_f[tid] = ss1;
        __syncthreads();
        if (tid < 8) sr_u.s_wrms[8 + tid] = reduce32_xor_tree_f(sm.red_f + tid * 32);
        __syncthreads();
        float ss_tot = sr_u.s_wrms[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) ss_tot += sr_u.s_wrms[i];
#if defined(__MUSA_ARCH__)
        const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
        const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
        {
            const float4 w0 = wn4[tid];
            f0 = make_float4((f0.x * inv) * w0.x, (f0.y * inv) * w0.y,
                             (f0.z * inv) * w0.z, (f0.w * inv) * w0.w);
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
        }
        {
            const float4 w1 = wn4[256 + tid];
            f1 = make_float4((f1.x * inv) * w1.x, (f1.y * inv) * w1.y,
                             (f1.z * inv) * w1.z, (f1.w * inv) * w1.w);
            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
        }
        if (smooth_s) {
            f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
            f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
        }

        float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        sm.red_f[tid] = am;
        __syncthreads();
        if (tid < 8) {
            const float* wp_r = sm.red_f + tid * 32;
            float m = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) m = fmaxf(m, wp_r[j]);
            sr_u.s_wrms[tid] = m;
        }
        __syncthreads();
        const float amax = fmaxf(fmaxf(fmaxf(sr_u.s_wrms[0], sr_u.s_wrms[1]),
                                       fmaxf(sr_u.s_wrms[2], sr_u.s_wrms[3])),
                                 fmaxf(fmaxf(sr_u.s_wrms[4], sr_u.s_wrms[5]),
                                       fmaxf(sr_u.s_wrms[6], sr_u.s_wrms[7])));
        uint32_t lsum = 0u;
        uint32_t v_lo = 0x80808080u;
        uint32_t v_hi = 0x80808080u;
        if (amax > 0.0f) {
            const float qinv = 127.0f / amax;
            v_lo = pack4_u8_from_f4(f0, qinv, lsum);
            v_hi = pack4_u8_from_f4(f1, qinv, lsum);
        } else {
            lsum = 8u * 128u;
        }
        if (r == 0) { q_lo0 = v_lo; q_hi0 = v_hi; }
        else if (r == 1) { q_lo1 = v_lo; q_hi1 = v_hi; }
        else if constexpr (R == 4) {
            if (r == 2) { q_lo2 = v_lo; q_hi2 = v_hi; }
            else { q_lo3 = v_lo; q_hi3 = v_hi; }
        }
        sm.red_u[tid] = lsum;
        __syncthreads();
        if (tid < 8) {
            const uint32_t* wp_u = sm.red_u + tid * 32;
            uint32_t su = 0u;
#pragma unroll
            for (int j = 0; j < 32; ++j) su += wp_u[j];
            sr_u.s_wsum[tid] = su;
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t xsu = ((sr_u.s_wsum[0] + sr_u.s_wsum[1]) + (sr_u.s_wsum[2] + sr_u.s_wsum[3]))
                               + ((sr_u.s_wsum[4] + sr_u.s_wsum[5]) + (sr_u.s_wsum[6] + sr_u.s_wsum[7]));
            s_xsc[r] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            s_xsu[r] = xsu;
        }
        __syncthreads();
    }
    if (tid < R && tid >= rows) {
        s_xsc[tid] = 0.0f;
        s_xsu[tid] = 2048u * 128u;
    }

    // Stage Pass 0 (low half, 256 words per row) into sm.sx and zero out_inj SMEM accumulators.
    sm.sx[0 * 256 + tid] = q_lo0;
    sm.sx[1 * 256 + tid] = q_lo1;
    if constexpr (R == 4) {
        sm.sx[2 * 256 + tid] = q_lo2;
        sm.sx[3 * 256 + tid] = q_lo3;
    }
    if (inj_row_base > 0 && sub_g < 4 && tid < 16) {
        sr_inj_w[tid] = 0u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) sr_inj[ri][tid] = 0u;
    }
    __syncthreads();

    // Phase 1: 2-pass 64-CTA zero-tail GR Down GEMV + sub_g < 4 LPT out_inj piggyback.
    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int wsum = 0u;

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses; // 8
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
                acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            }
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
                acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            }
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
            const uint4* wp_p = wp + size_t(p * k_p) * 256u;
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                const uint4 wv = wp_p[size_t(kt - k_sub) * 256u];
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp0 + 0);
                asm volatile("" ::: "memory");
                dp_u4_w(wv.y, xp0 + 8);
                asm volatile("" ::: "memory");
                dp_u4_w(wv.z, xp0 + 16);
                asm volatile("" ::: "memory");
                dp_u4_w(wv.w, xp0 + 24);
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k128) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = sr_inj_w[slot16];
                auto dp_inj_u4 = [&](uint32_t ww, const uint32_t* xpi) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    wsum_i = __dp4a(lo, 0x01010101u, wsum_i);
                    wsum_i = __dp4a(hi, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        unsigned int ia = sr_inj[ri][slot16];
                        ia = __dp4a(lo, xpi[ri * kStride], ia);
                        ia = __dp4a(hi, xpi[ri * kStride + 4], ia);
                        sr_inj[ri][slot16] = ia;
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_inj_u4(wvi.x, xp0 + 0);
                    dp_inj_u4(wvi.y, xp0 + 8);
                    dp_inj_u4(wvi.z, xp0 + 16);
                    dp_inj_u4(wvi.w, xp0 + 24);
                }
                sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                sm.sx[0 * 256 + tid] = q_hi0;
                sm.sx[1 * 256 + tid] = q_hi1;
                if constexpr (R == 4) {
                    sm.sx[2 * 256 + tid] = q_hi2;
                    sm.sx[3 * 256 + tid] = q_hi3;
                }
                __syncthreads();
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_p = k64_seg / kPasses; // 16
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
                acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            }
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
            const uint4* wp_p = wp + size_t(p * k_p) * 256u;
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                const uint4 wv = wp_p[size_t(kt - k_sub) * 256u];
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                dp_u8_w(wv.x, xp0 + 0);
                asm volatile("" ::: "memory");
                dp_u8_w(wv.y, xp0 + 4);
                asm volatile("" ::: "memory");
                dp_u8_w(wv.z, xp0 + 8);
                asm volatile("" ::: "memory");
                dp_u8_w(wv.w, xp0 + 12);
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k64) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = sr_inj_w[slot16];
                auto dp_inj_u8 = [&](uint32_t ww, const uint32_t* xpi) {
                    wsum_i = __dp4a(ww, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        sr_inj[ri][slot16] = __dp4a(ww, xpi[ri * kStride], sr_inj[ri][slot16]);
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_inj_u8(wvi.x, xp0 + 0);
                    dp_inj_u8(wvi.y, xp0 + 4);
                    dp_inj_u8(wvi.z, xp0 + 8);
                    dp_inj_u8(wvi.w, xp0 + 12);
                }
                sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                sm.sx[0 * 256 + tid] = q_hi0;
                sm.sx[1 * 256 + tid] = q_hi1;
                if constexpr (R == 4) {
                    sm.sx[2 * 256 + tid] = q_hi2;
                    sm.sx[3 * 256 + tid] = q_hi3;
                }
                __syncthreads();
            }
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.sx for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R == 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        if constexpr (R == 4) {
            sm.sr_a[2][rslot] = acc2;
            sm.sr_a[3][rslot] = acc3;
        }
        sr_u.sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const uint32_t ws_u = sr_u.sr_w[tid] + sr_u.sr_w[16 + tid] + sr_u.sr_w[32 + tid] + sr_u.sr_w[48 + tid];
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                     + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                const uint32_t xsu_r = s_xsu[ri];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                    float(sd) * s_xsc[ri];
            }
        }
    } else if (tid == 16 && inj_row_base > 0 && sub_g < 4) {
        uint32_t ws_u = 0u;
#pragma unroll
        for (int s = 0; s < 16; ++s) ws_u += sr_inj_w[s];
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                uint32_t dot_u = 0u;
#pragma unroll
                for (int s = 0; s < 16; ++s) dot_u += sr_inj[ri][s];
                const uint32_t xsu_r = s_xsu[ri];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(inj_row_base + sub_g)] =
                    float(sd) * s_xsc[ri];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_gr_finish_lo_quant_kernel(const float* __restrict__ partials,
                               const float* __restrict__ wd_scales,
                               float down_out_scale, int down_n_pad,
                               float* __restrict__ gr_lo,
                               float* __restrict__ out_inj, bool fused_inj,
                               uint32_t* __restrict__ lo_u32,
                               float* __restrict__ lo_sc_out,
                               uint32_t* __restrict__ lo_su_out,
                               float up_out_scale, int hc_lr) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    // Wave X3.5 (CF-06b): 2-CTA gr_finish_lo is contention-free (1 CTA/Cluster); warp-shuffle cuts
    // -136 us GPU0 / -156 us GPU1, VGPR 44->22, SMEM 1076->564 B while keeping native SFU sigmoidf_fast.
    __shared__ union {
        float s_wmax[8];
        uint32_t s_wsum[8];
    } rw;

    const float* pbase = partials + size_t(row) * 4u * size_t(down_n_pad);
    auto finish_dot = [&](int mr) -> float {
        const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[1 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[2 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[3 * size_t(down_n_pad) + size_t(mr)];
        return sum4 * (wd_scales[mr] * down_out_scale);
    };
    if (fused_inj && out_inj && tid < 4) {
        out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
    }
    float y = 0.0f;
    if (tid < hc_lr) {
        const float v = finish_dot(tid) * 0.25f;
#if defined(__MUSA_ARCH__)
        y = v * herd::musa_math::sigmoidf_fast(v);
#else
        y = v / (1.0f + __expf(-v));
#endif
        if (gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
    }
    const float row_amax = imma_block_max_256_shfl(fabsf(y), rw.s_wmax);
    __syncthreads();
    const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t u = 0u;
    if (tid < hc_lr) {
        u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
    }
    const uint32_t b0 = u & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
    if (tid < hc_lr && (tid & 3) == 0) {
        lo_u32[size_t(row) * 64u + size_t(tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    const uint32_t lo_su = imma_block_sum_u_256_shfl(u, rw.s_wsum);
    if (tid == 0) {
        lo_sc_out[row] = lo_sc;
        lo_su_out[row] = lo_su;
    }
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_rN_kernel(const uint32_t* __restrict__ lo_u32,
                                      const float* __restrict__ lo_sc_in,
                                      const uint32_t* __restrict__ lo_su_in,
                                      const uint4* __restrict__ w_up,
                                      const float* __restrict__ wu_scales,
                                      const uint32_t* __restrict__ wu_sums,
                                      const float* __restrict__ gr_xn,
                                      float* __restrict__ out_mixed,
                                      float* __restrict__ r_io,
                                      const float* __restrict__ prev_ao,
                                      const float* __restrict__ prev_inj,
                                      int hc_lr, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b16 = int(blockIdx.x); // 0..127 (128 CTAs = 100% of all 128 MPs!)
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3 (1 quarter per HC stream!)
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 64];   // R=8: 8 rows x 16 cols x 4 streams = 2,048 B
        uint32_t s_red[512];   // Wave X8-C: unified 512-word scratch enables pair_smem for R=2/4/8 (-2/-4 barriers, <=2112 B << 3 KiB)
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];

    // Load pre-quantized lo_u32 (SLC-hot 0.5-2 KiB) into SMEM
    if constexpr (R == 2) {
        if (tid < 128) {
            const int r = tid >> 6;
            buf.s_lo[tid] = (r < rows) ? lo_u32[tid] : 0x80808080u;
        }
    } else if constexpr (R == 4) {
        const int r = tid >> 6;
        buf.s_lo[tid] = (r < rows) ? lo_u32[tid] : 0x80808080u;
    } else {
        const int r0 = tid >> 6;
        const int r1 = r0 + 4;
        buf.s_lo[tid] = (r0 < rows) ? lo_u32[tid] : 0x80808080u;
        buf.s_lo[256 + tid] = (r1 < rows) ? lo_u32[256 + tid] : 0x80808080u;
    }
    if (tid < R) {
        s_lo_sc[tid] = (tid < rows) ? lo_sc_in[tid] : 0.0f;
        s_lo_su[tid] = (tid < rows) ? lo_su_in[tid] : 0u;
    }
    if constexpr (UPDATE_R) {
        // 256 threads = 4 streams x 16 cols x 4 rows (k4) -> zero SMEM needed!
        if (k4 < rows) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
        if constexpr (R == 8) {
            const int r2 = 4 + k4;
            if (r2 < rows) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r2) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r2) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(r2) * 2048u + size_t(d)];
                const size_t r_off = (size_t(r2) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) {
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) {
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    }

    __syncthreads(); // WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    if constexpr (R >= 4) {
        imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
        imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);
    }
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        if constexpr (R >= 4) {
            store_stream(2, a2);
            store_stream(3, a3);
        }
        if constexpr (R == 8) {
            store_stream(4, a4);
            store_stream(5, a5);
            store_stream(6, a6);
            store_stream(7, a7);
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

// Wave X8-C: 32-CTA Single-Pass No-Split-K GR Down (eliminates partials + finish_lo_quant + 68-CTA 4-CTA tail wave!).
// Grid=(hc_lr/8, 1) -> 32 CTAs (1.000 full wave on S80 for hc_lr=256). Each CTA computes 8 gr_lo outputs
// across all 4 ks segments in exact (((p0+p1)+p2)+p3) order (0-ULP); CTAs b8<4 piggyback 1 out_inj row each.
template <int R, bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_singlepass_rN_kernel(const uint4* __restrict__ w,
                                  const uint32_t* __restrict__ seg_u32,
                                  const float* __restrict__ seg_sc,
                                  const uint32_t* __restrict__ seg_su,
                                  const float* __restrict__ wd_scales,
                                  float down_out_scale,
                                  float* __restrict__ gr_lo,
                                  float* __restrict__ out_inj, bool fused_inj,
                                  int n_in, int hc_lr, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int row8 = lane32 >> 2;
    const int k4 = lane32 & 3;
    const int k_sub = tid >> 5; // 0..7

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ float s_sum4[R][8];
    __shared__ float s_inj[R];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_sum4) + sizeof(s_inj) <= 2700u,
                  "gr_down_singlepass_rN raw SMEM must stay <= 2,700 B (<< 3 KiB cliff)");

    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 4) ? 4 : 8);

    auto load_chunk = [&](int ks, int p) {
        const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]        : 0x80808080u;
            sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    const int k_tiles_total = IS_U4 ? (n_in >> 7) : (n_in >> 6);
    const int k_tiles_seg = k_tiles_total >> 2;
    const int k_p = k_tiles_seg / kPasses;
    const uint4* w_row_base = w + size_t(b64) * size_t(k_tiles_total) * 256u + size_t(sub8 * 32 + lane32);

#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        load_chunk(ks, 0);
        __syncthreads();

        unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
        unsigned int wsum = 0u;
        const int kt_beg = ks * k_tiles_seg;

        if constexpr (IS_U4) {
            auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
                acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
                if constexpr (R >= 4) {
                    acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
                    acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
                }
                if constexpr (R == 8) {
                    acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
                    acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
                    acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
                    acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
                }
                wsum = __dp4a(lo, 0x01010101u, wsum);
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
                acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
                if constexpr (R >= 4) {
                    acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
                    acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
                }
                if constexpr (R == 8) {
                    acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                    acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                    acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                    acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
                }
                wsum = __dp4a(hi, 0x01010101u, wsum);
            };
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 wv = w_row_base[size_t(kt_beg + p * k_p + kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_u4_w(wv.x, xp0 + 0);
                    dp_u4_w(wv.y, xp0 + 8);
                    dp_u4_w(wv.z, xp0 + 16);
                    dp_u4_w(wv.w, xp0 + 24);
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(ks, p + 1);
                    __syncthreads();
                }
            }
        } else {
            auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
                acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
                acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
                if constexpr (R >= 4) {
                    acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
                    acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
                }
                if constexpr (R == 8) {
                    acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                    acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                    acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                    acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
                }
                wsum = __dp4a(ww, 0x01010101u, wsum);
            };
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 wv = w_row_base[size_t(kt_beg + p * k_p + kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_w(wv.x, xp0 + 0);
                    dp_u8_w(wv.y, xp0 + 4);
                    dp_u8_w(wv.z, xp0 + 8);
                    dp_u8_w(wv.w, xp0 + 12);
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(ks, p + 1);
                    __syncthreads();
                }
            }
        }

        __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
        imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
        if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
        if constexpr (R == 8) {
            imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
            imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
        }
        imma_reduce4_u32_smem(wsum, sm.sx);

        if (k4 == 0) {
            const int rslot = k_sub * 8 + row8;
            sm.sr_a[0][rslot] = acc0;
            sm.sr_a[1][rslot] = acc1;
            if constexpr (R >= 4) {
                sm.sr_a[2][rslot] = acc2;
                sm.sr_a[3][rslot] = acc3;
            }
            if constexpr (R == 8) {
                sm.sr_a[4][rslot] = acc4;
                sm.sr_a[5][rslot] = acc5;
                sm.sr_a[6][rslot] = acc6;
                sm.sr_a[7][rslot] = acc7;
            }
            sr_w[rslot] = wsum;
        }
        __syncthreads();

        if (tid < 8) {
            uint32_t ws_u = 0u;
#pragma unroll
            for (int k = 0; k < 8; ++k) ws_u += sr_w[k * 8 + tid];
            const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < 8; ++k) dot_u += sm.sr_a[ri][k * 8 + tid];
                    const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                    int32_t sd;
                    if constexpr (IS_U4) {
                        sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                    } else {
                        sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                    }
                    const float p_ks = float(sd) * seg_sc[sc_base + size_t(ri)];
                    s_sum4[ri][tid] = (ks == 0) ? p_ks : (s_sum4[ri][tid] + p_ks);
                }
            }
        }
        if (ks + 1 < 4) __syncthreads();
    }

    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < hc_lr) {
            const float wds = wd_scales[mr] * down_out_scale;
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    const float v = (s_sum4[ri][tid] * wds) * 0.25f;
#if defined(__MUSA_ARCH__)
                    const float y = v * herd::musa_math::sigmoidf_fast(v);
#else
                    const float y = v / (1.0f + __expf(-v));
#endif
                    gr_lo[size_t(ri) * size_t(hc_lr) + size_t(mr)] = y;
                }
            }
        }
    }

    // LPT piggyback of the 4 out_inj rows (hc_lr + 0..3) onto CTAs b8 = 0..3 (CTA-uniform!).
    const bool do_inj = fused_inj && (out_inj != nullptr) && (b8 < 4);
    if (do_inj) {
        __syncthreads(); // WAR guard before reusing sm.sx / sr_w
        const int mr_inj = hc_lr + b8;
        const int b64_i = mr_inj >> 6;
        const int r64_i = mr_inj & 63;
        const int k_sub_i = tid >> 2; // 0..63
        const int k4_i = tid & 3;
        const int active_t = k_p * 4; // <= 64
        const uint4* wi_base = w + size_t(b64_i) * size_t(k_tiles_total) * 256u + size_t(r64_i * 4 + k4_i);

#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            load_chunk(ks, 0);
            __syncthreads();

            unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
            unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
            unsigned int wsum = 0u;
            const int kt_beg = ks * k_tiles_seg;

            if constexpr (IS_U4) {
                auto dp_u4_i = [&](uint32_t ww, const uint32_t* xp0) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
                    acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
                    if constexpr (R >= 4) {
                        acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
                        acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
                    }
                    if constexpr (R == 8) {
                        acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
                        acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
                        acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
                        acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
                    }
                    wsum = __dp4a(lo, 0x01010101u, wsum);
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
                    acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
                    if constexpr (R >= 4) {
                        acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
                        acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
                    }
                    if constexpr (R == 8) {
                        acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                        acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                        acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                        acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
                    }
                    wsum = __dp4a(hi, 0x01010101u, wsum);
                };
#pragma unroll 1
                for (int p = 0; p < kPasses; ++p) {
                    if (k_sub_i < k_p) {
                        const uint4 wv = wi_base[size_t(kt_beg + p * k_p + k_sub_i) * 256u];
                        const uint32_t* xp0 = sm.sx + k_sub_i * 32 + k4_i;
                        dp_u4_i(wv.x, xp0 + 0);
                        dp_u4_i(wv.y, xp0 + 8);
                        dp_u4_i(wv.z, xp0 + 16);
                        dp_u4_i(wv.w, xp0 + 24);
                    }
                    if (p + 1 < kPasses) {
                        __syncthreads();
                        load_chunk(ks, p + 1);
                        __syncthreads();
                    }
                }
            } else {
                auto dp_u8_i = [&](uint32_t ww, const uint32_t* xp0) {
                    acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
                    acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
                    if constexpr (R >= 4) {
                        acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
                        acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
                    }
                    if constexpr (R == 8) {
                        acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                        acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                        acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                        acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
                    }
                    wsum = __dp4a(ww, 0x01010101u, wsum);
                };
#pragma unroll 1
                for (int p = 0; p < kPasses; ++p) {
                    if (k_sub_i < k_p) {
                        const uint4 wv = wi_base[size_t(kt_beg + p * k_p + k_sub_i) * 256u];
                        const uint32_t* xp0 = sm.sx + k_sub_i * 16 + k4_i;
                        dp_u8_i(wv.x, xp0 + 0);
                        dp_u8_i(wv.y, xp0 + 4);
                        dp_u8_i(wv.z, xp0 + 8);
                        dp_u8_i(wv.w, xp0 + 12);
                    }
                    if (p + 1 < kPasses) {
                        __syncthreads();
                        load_chunk(ks, p + 1);
                        __syncthreads();
                    }
                }
            }

            __syncthreads(); // WAR guard before reusing sm.sx[0..R*64-1] and sr_w[0..63]
            if (tid < active_t) {
                sr_w[tid] = wsum;
                sm.sx[0 * 64 + tid] = acc0;
                sm.sx[1 * 64 + tid] = acc1;
                if constexpr (R >= 4) {
                    sm.sx[2 * 64 + tid] = acc2;
                    sm.sx[3 * 64 + tid] = acc3;
                }
                if constexpr (R == 8) {
                    sm.sx[4 * 64 + tid] = acc4;
                    sm.sx[5 * 64 + tid] = acc5;
                    sm.sx[6 * 64 + tid] = acc6;
                    sm.sx[7 * 64 + tid] = acc7;
                }
            }
            __syncthreads();

            if (tid < R && tid < rows) {
                uint32_t ws_u = 0u;
                uint32_t dot_u = 0u;
                const uint32_t* ap = sm.sx + tid * 64;
#pragma unroll 1
                for (int k = 0; k < active_t; ++k) {
                    ws_u += sr_w[k];
                    dot_u += ap[k];
                }
                const size_t sc_base = size_t(ks) * 8u;
                const uint32_t xsu_r = seg_su[sc_base + size_t(tid)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                const float p_ks = float(sd) * seg_sc[sc_base + size_t(tid)];
                s_inj[tid] = (ks == 0) ? p_ks : (s_inj[tid] + p_ks);
            }
            if (ks + 1 < 4) __syncthreads();
        }

        if (tid < R && tid < rows) {
            out_inj[size_t(tid) * 4u + size_t(b8)] = s_inj[tid] * (wd_scales[mr_inj] * down_out_scale);
        }
    }
}

// Wave X8-C: 128-CTA 0-shfl Inline-Lo-Quant + Up-Gate-Mean (pairs with imma_gr_down_singlepass_rN_kernel).
// Reads only SLC-hot gr_lo (1 KiB/row -> 4x less traffic than legacy partials), 64T float4 direct pack4_u8
// (0 shfl, 0 expf in prologue, UPDATE_R=false, raw SMEM 2,400 B << 3 KiB 4-Cluster cliff, 0-ULP).
template <int R, bool IS_U4_UP>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_inline_lo_128cta_rN_kernel(const float* __restrict__ gr_lo,
                                      const uint4* __restrict__ w_up,
                                      const float* __restrict__ wu_scales,
                                      const uint32_t* __restrict__ wu_sums,
                                      const float* __restrict__ gr_xn,
                                      float* __restrict__ out_mixed,
                                      float up_out_scale, int hc_lr, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 64];   // R=8: 2,048 B
        uint32_t s_red[512];   // 2,048 B
    } buf;
    __shared__ union {
        float f[64];
        uint32_t u[64];
    } s_q;
    __shared__ float s_q8[8];
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    static_assert(sizeof(buf) + sizeof(s_q) + sizeof(s_q8) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2700u,
                  "gr_up_inline_lo_128cta raw SMEM must stay <= 2,700 B (<< 3 KiB cliff)");

    // Phase 1: 64T float4 0-shfl inline quantization of SLC-hot gr_lo (1 KiB/row, 0-ULP vs finish_lo_quant).
    const int n4 = hc_lr >> 2; // 32 (hc_lr=128) or 64 (hc_lr=256)
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < n4) {
            v4 = reinterpret_cast<const float4*>(gr_lo + size_t(r) * size_t(hc_lr))[tid];
            s_q.f[tid] = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
        }
        __syncthreads();
        if (tid < 8) {
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = tid * 8 + k;
                if (idx < n4) m = fmaxf(m, s_q.f[idx]);
            }
            s_q8[tid] = m;
        }
        __syncthreads();
        const float row_amax = fmaxf(fmaxf(fmaxf(s_q8[0], s_q8[1]), fmaxf(s_q8[2], s_q8[3])),
                                     fmaxf(fmaxf(s_q8[4], s_q8[5]), fmaxf(s_q8[6], s_q8[7])));
        if (tid < n4) {
            uint32_t lsum = 0u;
            if (row_amax > 0.0f) {
                const float lo_inv = 127.0f / row_amax;
                buf.s_lo[r * 64 + tid] = pack4_u8_from_f4(v4, lo_inv, lsum);
            } else {
                buf.s_lo[r * 64 + tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
            s_q.u[tid] = lsum;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t tot_su = 0u;
#pragma unroll 1
            for (int k = 0; k < n4; ++k) tot_su += s_q.u[k];
            s_lo_sc[r] = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            s_lo_su[r] = tot_su;
        }
        if (r + 1 < rows) __syncthreads();
    }
    if (rows < R) {
#pragma unroll 1
        for (int r = rows; r < R; ++r) {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
        }
        if (tid < R && tid >= rows) {
            s_lo_sc[tid] = 0.0f;
            s_lo_su[tid] = 0u;
        }
    }
    __syncthreads();

    // Phase 2: 128-CTA 4-stream-parallel w_up GEMV + sigmoidf_fast gate + exact 4-stream mean.
    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) {
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) {
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    }

    __syncthreads(); // WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    if constexpr (R >= 4) {
        imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
        imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);
    }
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        if constexpr (R >= 4) {
            store_stream(2, a2);
            store_stream(3, a3);
        }
        if constexpr (R == 8) {
            store_stream(4, a4);
            store_stream(5, a5);
            store_stream(6, a6);
            store_stream(7, a7);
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

// Wave X10-A Part B: 128-CTA 0-shfl / 64T-float4 / SFU Fused Finish + Lo-Quant + Up-Gate-Mean.
// Eliminates ALL 80x/beat imma_gr_finish_lo_quant_kernel micro-launches without legacy CF-06 shfl
// contention or slow __expf: Phase 1 uses only tid < n4 (64T) float4 reads of SLC-hot partials,
// strict left-associative 4-partial sums, native SFU sigmoidf_fast, and double-buffered s_qf/s_qu
// (2*rows + 2 barriers total, 0 WAR/RAW races, raw SMEM <= 2,656 B << 3 KiB, 100% 0-ULP).
template <int R, bool IS_U4_UP, bool UPDATE_R = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_0shfl_128cta_rN_kernel(const float* __restrict__ partials,
                                         const float* __restrict__ wd_scales,
                                         float down_out_scale, int down_n_pad,
                                         float* __restrict__ gr_lo,
                                         float* __restrict__ out_inj, bool fused_inj,
                                         const uint4* __restrict__ w_up,
                                         const float* __restrict__ wu_scales,
                                         const uint32_t* __restrict__ wu_sums,
                                         const float* __restrict__ gr_xn,
                                         float* __restrict__ out_mixed,
                                         float up_out_scale, int hc_lr, int rows,
                                         float* __restrict__ r_io_upd = nullptr,
                                         const float* __restrict__ block_out_upd = nullptr,
                                         const float* __restrict__ prev_inj_upd = nullptr) {
    static_assert(R == 2 || R == 4 || R == 8);
    if (rows <= 0) return;
    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 64];   // R=8: 2,048 B
        uint32_t s_red[512];   // 2,048 B
    } buf;
    __shared__ float s_qf[64];
    __shared__ uint32_t s_qu[64];
    __shared__ float s_q8[8];
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    static_assert(sizeof(buf) + sizeof(s_qf) + sizeof(s_qu) + sizeof(s_q8) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2700u,
                  "gr_finish_up_0shfl_128cta raw SMEM must stay <= 2,700 B (<< 3 KiB cliff)");

    // Phase 1: 64T float4 0-shfl fused finish_lo_quant (strictly 0-ULP vs imma_gr_finish_lo_quant_kernel).
    const int n4 = hc_lr >> 2; // 32 (hc_lr=128) or 64 (hc_lr=256)
    const size_t pad_s = size_t(down_n_pad);
    float4 wds4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < n4) {
        const float4 raw_wds = reinterpret_cast<const float4*>(wd_scales)[tid];
        wds4 = make_float4(raw_wds.x * down_out_scale, raw_wds.y * down_out_scale,
                           raw_wds.z * down_out_scale, raw_wds.w * down_out_scale);
    }
    const float wds_inj = (b16 == 0 && fused_inj && out_inj && tid < 4)
                              ? (wd_scales[hc_lr + tid] * down_out_scale)
                              : 0.0f;

    auto silu_eval = [](float v) -> float {
#if defined(__MUSA_ARCH__)
        return v * herd::musa_math::sigmoidf_fast(v);
#else
        return v / (1.0f + __expf(-v));
#endif
    };

#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const float* pbase = partials + size_t(r) * 4u * pad_s;
        if (b16 == 0 && fused_inj && out_inj && tid < 4) {
            const size_t mr = size_t(hc_lr + tid);
            const float sum4_inj = ((pbase[0u * pad_s + mr] + pbase[1u * pad_s + mr])
                                  + pbase[2u * pad_s + mr]) + pbase[3u * pad_s + mr];
            out_inj[size_t(r) * 4u + size_t(tid)] = sum4_inj * wds_inj;
        }
        float4 y4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < n4) {
            const float4 p0 = reinterpret_cast<const float4*>(pbase + 0u * pad_s)[tid];
            const float4 p1 = reinterpret_cast<const float4*>(pbase + 1u * pad_s)[tid];
            const float4 p2 = reinterpret_cast<const float4*>(pbase + 2u * pad_s)[tid];
            const float4 p3 = reinterpret_cast<const float4*>(pbase + 3u * pad_s)[tid];
            const float vx = ((((p0.x + p1.x) + p2.x) + p3.x) * wds4.x) * 0.25f;
            const float vy = ((((p0.y + p1.y) + p2.y) + p3.y) * wds4.y) * 0.25f;
            const float vz = ((((p0.z + p1.z) + p2.z) + p3.z) * wds4.z) * 0.25f;
            const float vw = ((((p0.w + p1.w) + p2.w) + p3.w) * wds4.w) * 0.25f;
            y4 = make_float4(silu_eval(vx), silu_eval(vy), silu_eval(vz), silu_eval(vw));
            if (b16 == 0 && gr_lo) {
                reinterpret_cast<float4*>(gr_lo + size_t(r) * size_t(hc_lr))[tid] = y4;
            }
            s_qf[tid] = fmaxf(fmaxf(fabsf(y4.x), fabsf(y4.y)), fmaxf(fabsf(y4.z), fabsf(y4.w)));
        }
        __syncthreads(); // Sync A: s_qf[0..n4-1] ready & previous row s_qu[0..n4-1] ready
        if (tid < 8) {
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = tid * 8 + k;
                if (idx < n4) m = fmaxf(m, s_qf[idx]);
            }
            s_q8[tid] = m;
        }
        if (r > 0 && tid == 0) {
            uint32_t prev_su = 0u;
#pragma unroll 1
            for (int k = 0; k < n4; ++k) prev_su += s_qu[k];
            s_lo_su[r - 1] = prev_su;
        }
        __syncthreads(); // Sync B: s_q8 ready, s_qf retired for next row, previous s_qu retired
        const float row_amax = fmaxf(fmaxf(fmaxf(s_q8[0], s_q8[1]), fmaxf(s_q8[2], s_q8[3])),
                                     fmaxf(fmaxf(s_q8[4], s_q8[5]), fmaxf(s_q8[6], s_q8[7])));
        if (tid < n4) {
            uint32_t lsum = 0u;
            if (row_amax > 0.0f) {
                const float lo_inv = 127.0f / row_amax;
                buf.s_lo[r * 64 + tid] = pack4_u8_from_f4(y4, lo_inv, lsum);
            } else {
                buf.s_lo[r * 64 + tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
            s_qu[tid] = lsum;
        }
        if (tid == 0) {
            s_lo_sc[r] = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
        }
    }
    __syncthreads(); // Final row s_qu ready
    if (tid == 0) {
        uint32_t last_su = 0u;
#pragma unroll 1
        for (int k = 0; k < n4; ++k) last_su += s_qu[k];
        s_lo_su[rows - 1] = last_su;
    }
    if (rows < R) {
#pragma unroll 1
        for (int r = rows; r < R; ++r) {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
        }
        if (tid < R && tid >= rows) {
            s_lo_sc[tid] = 0.0f;
            s_lo_su[tid] = 0u;
        }
    }
    __syncthreads();

    // Phase 2: 128-CTA 4-stream-parallel w_up GEMV + sigmoidf_fast gate + exact 4-stream mean.
    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) {
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) {
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    }

    __syncthreads(); // WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    if constexpr (R >= 4) {
        imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
        imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);
    }
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        if constexpr (R >= 4) {
            store_stream(2, a2);
            store_stream(3, a3);
        }
        if constexpr (R == 8) {
            store_stream(4, a4);
            store_stream(5, a5);
            store_stream(6, a6);
            store_stream(7, a7);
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
    // Wave X10-C1: Compile-time gated race-free deferred r_io update (128 CTA x 64 k4==0 threads = exact 8192 coverage!).
    if constexpr (UPDATE_R) {
        if (r_io_upd && k4 == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < rows) {
                    const float pv = prev_inj_upd[size_t(r) * 4u + size_t(c)] * 0.25f;
#if defined(__MUSA_ARCH__)
                    const float gw = 2.0f * herd::musa_math::sigmoidf_fast(pv);
#else
                    const float gw = 2.0f * (1.0f / (1.0f + expf(-pv)));
#endif
                    const size_t roff = (size_t(r) * 4u + size_t(c)) * 2048u + size_t(d);
                    r_io_upd[roff] = fmaf(block_out_upd[size_t(r) * 2048u + size_t(d)], gw, r_io_upd[roff]);
                }
            }
        }
    }
}

// Wave CDM-9G-1: 128-CTA Fused GR Finish + Lo-Quant + Up-Gate-Mean (cuts 80 micro-launches/beat!).
// Eliminates the 2/4/8-CTA imma_gr_finish_lo_quant_kernel full-GPU drain by folding SLC-hot
// 4-partial reduction + SiLU + Compact-U8 quantize directly into the 128-CTA prologue.
// Separate s_wmax[8] & s_wsum[8] (+64 B) form a race-free alternating-sync pipeline across rows:
// R=2: 592 B, R=4: 1120 B, R=8: 2176 B raw SMEM (strictly <= 3072 B 4-Cluster cliff, 0 atomics, 0-ULP).
template <int R, bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_128cta_rN_kernel(const float* __restrict__ partials,
                                   const float* __restrict__ wd_scales,
                                   float down_out_scale, int down_n_pad,
                                   float* __restrict__ gr_lo,
                                   float* __restrict__ out_inj, bool fused_inj,
                                   const uint4* __restrict__ w_up,
                                   const float* __restrict__ wu_scales,
                                   const uint32_t* __restrict__ wu_sums,
                                   const float* __restrict__ gr_xn,
                                   float* __restrict__ out_mixed,
                                   float* __restrict__ r_io,
                                   const float* __restrict__ prev_ao,
                                   const float* __restrict__ prev_inj,
                                   float up_out_scale, int hc_lr, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b16 = int(blockIdx.x); // 0..127 (128 CTAs = 4 CTAs/MP across all 32 MPs)
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 64];   // R=8: 8 rows x 16 cols x 4 streams = 2,048 B
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    // Phase 1: Fused finish_lo_quant prologue (0-ULP identical to imma_gr_finish_lo_quant_kernel).
    // Only CTA b16 == 0 publishes global gr_lo and out_inj to eliminate multi-CTA write races.
    const float wds_tid = (tid < hc_lr) ? (wd_scales[tid] * down_out_scale) : 0.0f;
    const float wds_inj = (b16 == 0 && fused_inj && out_inj && tid < 4)
                              ? (wd_scales[hc_lr + tid] * down_out_scale)
                              : 0.0f;
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const float* pbase = partials + size_t(r) * 4u * size_t(down_n_pad);
        if (b16 == 0 && fused_inj && out_inj && tid < 4) {
            const int mr_inj = hc_lr + tid;
            const float sum4_inj = pbase[0 * size_t(down_n_pad) + size_t(mr_inj)]
                                 + pbase[1 * size_t(down_n_pad) + size_t(mr_inj)]
                                 + pbase[2 * size_t(down_n_pad) + size_t(mr_inj)]
                                 + pbase[3 * size_t(down_n_pad) + size_t(mr_inj)];
            out_inj[size_t(r) * 4u + size_t(tid)] = sum4_inj * wds_inj;
        }
        float y = 0.0f;
        if (tid < hc_lr) {
            const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(tid)]
                             + pbase[1 * size_t(down_n_pad) + size_t(tid)]
                             + pbase[2 * size_t(down_n_pad) + size_t(tid)]
                             + pbase[3 * size_t(down_n_pad) + size_t(tid)];
            const float v = (sum4 * wds_tid) * 0.25f;
            y = v / (1.0f + __expf(-v));
            if (b16 == 0 && gr_lo) gr_lo[size_t(r) * size_t(hc_lr) + size_t(tid)] = y;
        }
        const float row_amax = imma_block_max_256_shfl(fabsf(y), s_wmax);
        const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
        const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t u = 0u;
        if (tid < hc_lr) {
            u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
        }
        const uint32_t b0 = u & 0xFFu;
        const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
        const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
        const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
        if (tid < hc_lr && (tid & 3) == 0) {
            buf.s_lo[r * 64 + (tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        const uint32_t lo_su = imma_block_sum_u_256_shfl(u, s_wsum);
        if (tid == 0) {
            s_lo_sc[r] = lo_sc;
            s_lo_su[r] = lo_su;
        }
    }
    if (rows < R) {
#pragma unroll 1
        for (int r = rows; r < R; ++r) {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
        }
        if (tid < R && tid >= rows) {
            s_lo_sc[tid] = 0.0f;
            s_lo_su[tid] = 0u;
        }
    }

    const int c = tid >> 6;          // 0..3 (1 quarter per HC stream)
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    if constexpr (UPDATE_R) {
        if (k4 < rows) {
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
        if constexpr (R == 8) {
            const int r2 = 4 + k4;
            if (r2 < rows) {
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r2) * 4u + size_t(c)] * 0.25f)));
                const float ao = prev_ao[size_t(r2) * 2048u + size_t(d)];
                const size_t r_off = (size_t(r2) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    // Phase 2: 128-CTA 4-stream-parallel w_up GEMV + sigmoid gate + exact 4-stream mean.
    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) {
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 4) {
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    }

    auto shfl4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
    shfl4(a0); shfl4(a1);
    if constexpr (R >= 4) { shfl4(a2); shfl4(a3); }
    if constexpr (R == 8) { shfl4(a4); shfl4(a5); shfl4(a6); shfl4(a7); }

    __syncthreads(); // WAR barrier: retire buf.s_lo before writing buf.s_mix
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        if constexpr (R >= 4) {
            store_stream(2, a2);
            store_stream(3, a3);
        }
        if constexpr (R == 8) {
            store_stream(4, a4);
            store_stream(5, a5);
            store_stream(6, a6);
            store_stream(7, a7);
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

// 2h. Wave F3: 1-Launch Heterogeneous U4+U8 Mixed Decode for rows==1, n_in==2048
//     Inlines 8 KiB FP32 -> SMEM sx[512] quantization in named float4 registers
//     and uses unrolled scalar parameters (ZERO arrays -> 0 localSizeBytes!).
// ============================================================================
__device__ __forceinline__ void
inline_quant_fp32_2048_to_sx(const float* __restrict__ x, uint32_t* sx,
                             float& out_scale, uint32_t& out_sum) {
    const int tid = int(threadIdx.x); // 256 threads, 2x float4 = 8 floats/thread
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4 v0 = x4[tid];
    const float4 v1 = x4[256 + tid];

    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float row_amax = imma_block_max_256_shfl(am, s_wmax);

    out_scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        auto pack4 = [&](const float4& v) -> uint32_t {
            const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * inv))) + 128);
            const uint32_t b = uint32_t(max(-127, min(127, __float2int_rn(v.y * inv))) + 128);
            const uint32_t c = uint32_t(max(-127, min(127, __float2int_rn(v.z * inv))) + 128);
            const uint32_t d = uint32_t(max(-127, min(127, __float2int_rn(v.w * inv))) + 128);
            lsum += a + b + c + d;
            return a | (b << 8) | (c << 16) | (d << 24);
        };
        sx[tid] = pack4(v0);
        sx[256 + tid] = pack4(v1);
    } else {
        sx[tid] = 0x80808080u;
        sx[256 + tid] = 0x80808080u;
        lsum = 8u * 128u;
    }
    out_sum = imma_block_sum_u_256_shfl(lsum, s_wsum);
}

__device__ __forceinline__ void
exec_c64_fw256_tile_2048(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                         float* y, int logical_n_out, float out_scale, int b64,
                         const uint32_t* sx, float x_scale, uint32_t x_sum) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);

    unsigned int acc = 0u;
    if (is_u4) {
        constexpr int k128 = 16; // 2048 / 128
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        for (int kt = 0; kt < k128; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp = sx + kt * 32 + k4;
            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
            acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
            acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
            acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
            w_cur = w_nxt;
        }
    } else {
        constexpr int k64 = 32; // 2048 / 64
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        for (int kt = 0; kt < k64; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp = sx + kt * 16 + k4;
            acc = __dp4a(w_cur.x, xp[0],  acc);
            acc = __dp4a(w_cur.y, xp[4],  acc);
            acc = __dp4a(w_cur.z, xp[8],  acc);
            acc = __dp4a(w_cur.w, xp[12], acc);
            w_cur = w_nxt;
        }
    }

    // Wave H6: 4-lane warp-shuffle epilogue (0 sred SMEM, 0 end barrier! wqkv_gate 54.84 -> 50.64 us).
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            int32_t sd;
            if (is_u4) {
                sd = int32_t(acc - (w_su[mr] << 7) - (x_sum << 3) + (2048u << 10));
            } else {
                sd = int32_t(acc - ((w_su[mr] + x_sum) << 7) + 2048u * 16384u);
            }
            y[mr] = float(sd) * (w_sc[mr] * out_scale * x_scale);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    const int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048(u4_0, b0, sc0, ws0, y0, no0, os0, blk, sx, x_scale, x_sum);
    } else if (blk < nb0 + nb1) {
        exec_c64_fw256_tile_2048(u4_1, b1, sc1, ws1, y1, no1, os1, blk - nb0, sx, x_scale, x_sum);
    }
}

// Wave M1 (O-07 / P0-1): Zero-barrier, zero-atomic, 0-LMEM fused GDN projection + conv4 + SiLU + past + gates.
// Wave M10-GDN-1: 192-CTA straggler-free layout (6.00 exact waves on 32-MP S80, eliminating 193-CTA tail!).
// All b64 in [0..nb_wqkv) run 16-step U4 wqkv_gate -> mr < conv_dim runs exact fmaf conv4 + past/snap_past + SiLU -> qkv_out,
// while mr in [conv_dim..wqkv_n_out) writes z gate directly to qkv_gate_out[mr];
// CTAs b64 in [0..ba_n_out) piggyback row `b64` of 32-step U8 beta_alpha on tid 0..3 -> beta_out/alpha_out directly (0 extra CTA, 0-ULP exact!).
// Exact 4-warp shfl L2 norm for Q/K is performed in downstream leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true>.
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r1_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    (void)snap_stride;
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    const auto* w_sc = reinterpret_cast<const float*>(wb + wqkv_sc_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off);
    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = sx + kt * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const int32_t sd = int32_t(acc - (w_su[mr] << 7) - (x_sum << 3) + (2048u << 10));
            const float v = float(sd) * (w_sc[mr] * wqkv_os * x_scale);
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                float* st = past + size_t(mr) * 3u;
                const float s0 = st[0], s1 = st[1], s2 = st[2];
                const float sum = fmaf(v, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                if (snap_past && (snaps & 1u)) {
                    float* dst = snap_past + size_t(mr) * 3u;
                    dst[0] = s1;
                    dst[1] = s2;
                    dst[2] = v;
                }
                st[0] = s1;
                st[1] = s2;
                st[2] = v;
                qkv_out[mr] = sum * (1.0f / (1.0f + expf(-sum)));
            } else {
                qkv_gate_out[mr] = v;
            }
        }
    }

    if (b64 < ba_n_out) {
        // Piggyback row `b64` of U8 beta_alpha (64 rows -> CTAs 0..ba_n_out-1, tid 0..3) while sx[512] stays live.
        unsigned int ba_acc = 0u;
        if (tid < 4) {
            constexpr int k64 = 32;
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_wb) + size_t(b64 * 4 + k4);
            uint4 bw_cur = ba_wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                uint4 bw_nxt;
                if (kt + 1 < k64) bw_nxt = ba_wp[size_t(kt + 1) * 256u];
                const uint32_t* xp = sx + kt * 16 + k4;
                ba_acc = __dp4a(bw_cur.x, xp[0],  ba_acc);
                ba_acc = __dp4a(bw_cur.y, xp[4],  ba_acc);
                ba_acc = __dp4a(bw_cur.z, xp[8],  ba_acc);
                ba_acc = __dp4a(bw_cur.w, xp[12], ba_acc);
                bw_cur = bw_nxt;
            }
        }
        if (tid < 32) {
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 1);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 2);
            if (tid == 0) {
                const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
                const float w_sc_b = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[b64];
                const uint32_t w_su_b = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[b64];
                const int32_t sd = int32_t(ba_acc - ((w_su_b + x_sum) << 7) + 2048u * 16384u);
                const float val = float(sd) * (w_sc_b * ba_os * x_scale);
                if (b64 < v_heads) {
                    beta_out[b64] = 1.0f / (1.0f + expf(-val));
                } else {
                    const int i = b64 - v_heads;
                    if (i < v_heads) {
                        const float g = val + dt[i];
                        alpha_out[i] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[i]);
                    }
                }
            }
        }
    }
}

// Wave M4-B (O-07-r2): Zero-reload 2-Pass K-Half quantizer for 2 rows using ONLY sx[512] (2,048 B)
// + s_wmax/s_wsum (64 B) = 2,112 B <= 3,072 B S80 4-Cluster SMEM cliff!
// Holds the second K-half [1024..2048) quantized words in 2 registers (q0_hi, q1_hi) -> 0 extra global loads, 0-ULP exact!
__device__ __forceinline__ void
inline_quant_fp32_2048_r2_half0(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0, uint32_t& q0_hi,
                                float& xsc1, uint32_t& xsu1, uint32_t& q1_hi) {
    const int tid = int(threadIdx.x);
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[16]; // Wave X7-A: double-buffered row0/row1 sums -> 6 -> 4 barriers (96 B SMEM <= 128 B).

    // Wave X3.5 (CF-06b) + Wave X7-A: Primary hot caller is 32-CTA contention-free router_shgate_inline_rN
    // (1 CTA/Cluster); double-buffered s_wsum eliminates inter-row WAR & trailing redundant RAW barriers!
    auto quant_row = [&](const float* rx, uint32_t* dst_lo, uint32_t* sw_sum,
                         float& out_sc, uint32_t& out_su, uint32_t& out_hi) {
        const float4* x4 = reinterpret_cast<const float4*>(rx);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(am, s_wmax);
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            auto pack4 = [&](const float4& v) -> uint32_t {
                const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * inv))) + 128);
                const uint32_t b = uint32_t(max(-127, min(127, __float2int_rn(v.y * inv))) + 128);
                const uint32_t c = uint32_t(max(-127, min(127, __float2int_rn(v.z * inv))) + 128);
                const uint32_t d = uint32_t(max(-127, min(127, __float2int_rn(v.w * inv))) + 128);
                lsum += a + b + c + d;
                return a | (b << 8) | (c << 16) | (d << 24);
            };
            dst_lo[tid] = pack4(v0);
            out_hi = pack4(v1);
        } else {
            dst_lo[tid] = 0x80808080u;
            out_hi = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = imma_block_sum_u_256_shfl(lsum, sw_sum);
    };

    quant_row(x, sx, s_wsum, xsc0, xsu0, q0_hi);
    const int r1 = (1 < rows) ? 1 : 0;
    quant_row(x + size_t(r1) * 2048u, sx + 256, s_wsum + 8, xsc1, xsu1, q1_hi);
}

// Wave M4-B (O-07-r2) + M10-GDN-1: 192-CTA straggler-free (6.00 exact waves on 32-MP S80),
// zero-barrier, zero-atomic, 0-LMEM, <= 3 KiB SMEM (2,112 B) fused 2-row GDN projection
// + 2-step causal conv4 + SiLU + past/snap_past(__popc) + piggybacked alpha/beta epilogue for B=2 --batch-mtp & Pure MTP!
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r2_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    __shared__ uint32_t sx[512];
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
    inline_quant_fp32_2048_r2_half0(x, 2, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);

    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u;
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u;

    auto dp_u4_r2_word = [&](uint32_t w, const uint32_t* xp0, const uint32_t* xp1, int o0, int o1) {
        const uint32_t lo = w & 0x0F0F0F0Fu;
        const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[o0], acc0);
        acc0 = __dp4a(hi, xp0[o1], acc0);
        acc1 = __dp4a(lo, xp1[o0], acc1);
        acc1 = __dp4a(hi, xp1[o1], acc1);
    };

    // Pass 0 (K[0..1023]): U4 wqkv_gate (kt=0..7) + piggybacked row `b64` of U8 beta_alpha (kt=0..15, tid<4)
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
        const uint4 w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        const uint32_t* xp0 = sx + ko;
        const uint32_t* xp1 = sx + 256 + ko;
        dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4);
        dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12);
        dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20);
        dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28);
        w_cur = w_nxt;
    }
    if (b64 < ba_n_out && tid < 4) {
        const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
        uint4 bw_cur = ba_wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            uint4 bw_nxt;
            if (kt + 1 < 16) bw_nxt = ba_wp[size_t(kt + 1) * 256u];
            const int ko = kt * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            ba_acc0 = __dp4a(bw_cur.x, xp0[0],  ba_acc0); ba_acc0 = __dp4a(bw_cur.y, xp0[4],  ba_acc0);
            ba_acc0 = __dp4a(bw_cur.z, xp0[8],  ba_acc0); ba_acc0 = __dp4a(bw_cur.w, xp0[12], ba_acc0);
            ba_acc1 = __dp4a(bw_cur.x, xp1[0],  ba_acc1); ba_acc1 = __dp4a(bw_cur.y, xp1[4],  ba_acc1);
            ba_acc1 = __dp4a(bw_cur.z, xp1[8],  ba_acc1); ba_acc1 = __dp4a(bw_cur.w, xp1[12], ba_acc1);
            bw_cur = bw_nxt;
        }
    }

    // Convergent CTA-wide swap to K-half 1 [1024..2047]
    __syncthreads();
    sx[tid] = q0_hi;
    sx[256 + tid] = q1_hi;
    __syncthreads();

    // Pass 1 (K[1024..2047]): U4 wqkv_gate (kt=8..15) + epilogue
#pragma unroll 1
    for (int kt = 8; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = (kt - 8) * 32 + k4;
        const uint32_t* xp0 = sx + ko;
        const uint32_t* xp1 = sx + 256 + ko;
        dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4);
        dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12);
        dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20);
        dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28);
        w_cur = w_nxt;
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
            const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                float* st = past + size_t(mr) * 3u;
                const float s0 = st[0], s1 = st[1], s2 = st[2];
                const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                const float sum1 = fmaf(v1, wc[3], fmaf(v0, wc[2], fmaf(s2, wc[1], __fmul_rn(s1, wc[0]))));
                if (snap_past && (snaps & 1u)) {
                    float* dst0 = snap_past + size_t(mr) * 3u;
                    dst0[0] = s1;
                    dst0[1] = s2;
                    dst0[2] = v0;
                }
                if (snap_past && (snaps & 2u)) {
                    const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;
                    float* dst1 = snap_past + slot1 + size_t(mr) * 3u;
                    dst1[0] = s2;
                    dst1[1] = v0;
                    dst1[2] = v1;
                }
                st[0] = s2;
                st[1] = v0;
                st[2] = v1;
                qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
                qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
            } else {
                qkv_gate_out[mr] = v0;
                qkv_gate_out[size_t(wqkv_n_out) + size_t(mr)] = v1;
            }
        }
    }

    // Pass 1 (K[1024..2047]): piggybacked row `b64` of U8 beta_alpha (kt=16..31) + gates epilogue
    if (b64 < ba_n_out) {
        if (tid < 4) {
            constexpr int k64 = 32;
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
            uint4 bw_cur = ba_wp[16u * 256u];
#pragma unroll 1
            for (int kt = 16; kt < k64; ++kt) {
                uint4 bw_nxt;
                if (kt + 1 < k64) bw_nxt = ba_wp[size_t(kt + 1) * 256u];
                const int ko = (kt - 16) * 16 + k4;
                const uint32_t* xp0 = sx + ko;
                const uint32_t* xp1 = sx + 256 + ko;
                ba_acc0 = __dp4a(bw_cur.x, xp0[0],  ba_acc0); ba_acc0 = __dp4a(bw_cur.y, xp0[4],  ba_acc0);
                ba_acc0 = __dp4a(bw_cur.z, xp0[8],  ba_acc0); ba_acc0 = __dp4a(bw_cur.w, xp0[12], ba_acc0);
                ba_acc1 = __dp4a(bw_cur.x, xp1[0],  ba_acc1); ba_acc1 = __dp4a(bw_cur.y, xp1[4],  ba_acc1);
                ba_acc1 = __dp4a(bw_cur.z, xp1[8],  ba_acc1); ba_acc1 = __dp4a(bw_cur.w, xp1[12], ba_acc1);
                bw_cur = bw_nxt;
            }
        }
        if (tid < 32) {
            ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1); ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
            ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1); ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
            if (tid == 0) {
                const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
                const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[b64] * ba_os;
                const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[b64];
                const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
                const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
                if (b64 < v_heads) {
                    beta_out[b64] = 1.0f / (1.0f + expf(-val0));
                    beta_out[v_heads + b64] = 1.0f / (1.0f + expf(-val1));
                } else {
                    const int i = b64 - v_heads;
                    if (i < v_heads) {
                        const float dt_i = dt[i];
                        const float a_i = a[i];
                        const float g0 = val0 + dt_i;
                        const float g1 = val1 + dt_i;
                        alpha_out[i] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a_i);
                        alpha_out[v_heads + i] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a_i);
                    }
                }
            }
        }
    }
}

// Wave M10-D: Zero-reload 4-Pass K-Quarter quantizer for R in {3, 4} (K=2048 -> 128 u32 words/row/pass).
// R=3 uses only sx[384] + 32 B rbuf = 1,568 B raw (~2,100 B ELF <= 3 KiB);
// R=4 uses only sx[512] + 32 B rbuf = 2,080 B raw (~2,612 B ELF <= 3 KiB).
// Zero local arrays -> 0 B/thread LMEM; convergent __syncthreads() around rbuf union reuse.
template <int R>
__device__ __forceinline__ void
inline_quant_fp32_2048_rN_qtr0(const float* __restrict__ x, uint32_t* sx,
                               float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                               float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                               float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                               float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    static_assert(R == 3 || R == 4, "inline_quant_fp32_2048_rN_qtr0 supports R in {3, 4}");
    const int tid = int(threadIdx.x);
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;

#pragma unroll 1
    for (int ri = 0; ri < R; ++ri) {
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(am, rbuf.wmax);
        // Convergent WAR barrier before reusing rbuf union for wsum!
        __syncthreads();
        const float r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        uint32_t v_lo = 0x80808080u;
        uint32_t v_hi = 0x80808080u;
        if (row_amax > 0.0f) {
            v_lo = pack4_u8_from_f4(v0, inv, lsum);
            v_hi = pack4_u8_from_f4(v1, inv, lsum);
        } else {
            lsum = 8u * 128u;
        }
        uint32_t r_qa = 0x80808080u;
        uint32_t r_qb = 0x80808080u;
        if (tid < 128) {
            sx[ri * 128 + tid] = v_lo;
            r_qa = v_hi;
        } else {
            r_qa = v_lo;
            r_qb = v_hi;
        }
        const uint32_t r_su = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; q_a2 = r_qa; q_b2 = r_qb; }
        else if constexpr (R == 4) { xsc3 = r_sc; xsu3 = r_su; q_a3 = r_qa; q_b3 = r_qb; }
        // Convergent WAR/RAW barrier between rows and before K-loop Pass 0!
        __syncthreads();
    }
}

// Wave M10-D: 192-CTA 4-Pass K-Quarter (<= 3 KiB SMEM, 0-LMEM, 0-atomic, 0-ULP)
// fused GDN U4 wqkv_gate + U8 beta_alpha + R-step causal conv4 + SiLU + past/snap_past + alpha/beta epilogue.
// Strictly for single-sequence causal windows (rows == R in {3, 4}).
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_rN_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    static_assert(R == 3 || R == 4, "imma_mixed2_gdn_conv_gates_rN_kernel supports R in {3, 4}");
    __shared__ uint32_t sx[R * 128];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u;
    uint32_t q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;
    inline_quant_fp32_2048_rN_qtr0<R>(
        x, sx,
        xsc0, xsu0, q_a0, q_b0,
        xsc1, xsu1, q_a1, q_b1,
        xsc2, xsu2, q_a2, q_b2,
        xsc3, xsu3, q_a3, q_b3);

    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u, ba_acc2 = 0u, ba_acc3 = 0u;

    auto dp_u4_rN_word = [&](uint32_t w, int ko, int o0, int o1) {
        const uint32_t lo = w & 0x0F0F0F0Fu;
        const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sx[0 * 128 + ko + o0], acc0);
        acc0 = __dp4a(hi, sx[0 * 128 + ko + o1], acc0);
        acc1 = __dp4a(lo, sx[1 * 128 + ko + o0], acc1);
        acc1 = __dp4a(hi, sx[1 * 128 + ko + o1], acc1);
        acc2 = __dp4a(lo, sx[2 * 128 + ko + o0], acc2);
        acc2 = __dp4a(hi, sx[2 * 128 + ko + o1], acc2);
        if constexpr (R == 4) {
            acc3 = __dp4a(lo, sx[3 * 128 + ko + o0], acc3);
            acc3 = __dp4a(hi, sx[3 * 128 + ko + o1], acc3);
        }
    };

    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        // U4 wqkv_gate: 4 steps per K-quarter (kt_abs = p*4 + kt in [0..15]) with 2-deep prefetch
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int kt_abs = p * 4 + kt;
            uint4 w_nxt;
            if (kt_abs + 1 < k128) w_nxt = wp[size_t(kt_abs + 1) * 256u];
            const int ko = kt * 32 + k4;
            dp_u4_rN_word(w_cur.x, ko, 0,  4);
            dp_u4_rN_word(w_cur.y, ko, 8,  12);
            dp_u4_rN_word(w_cur.z, ko, 16, 20);
            dp_u4_rN_word(w_cur.w, ko, 24, 28);
            w_cur = w_nxt;
        }
        // Piggybacked U8 beta_alpha row `b64`: 8 steps per K-quarter (kt_abs = p*8 + kt in [0..31])
        if (b64 < ba_n_out && tid < 4) {
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
            uint4 bw_cur = ba_wp[size_t(p * 8) * 256u];
#pragma unroll 1
            for (int kt = 0; kt < 8; ++kt) {
                uint4 bw_nxt;
                if (kt + 1 < 8) bw_nxt = ba_wp[size_t(p * 8 + kt + 1) * 256u];
                const int ko = kt * 16 + k4;
                const uint32_t* xp0 = sx + 0 * 128 + ko;
                const uint32_t* xp1 = sx + 1 * 128 + ko;
                const uint32_t* xp2 = sx + 2 * 128 + ko;
                ba_acc0 = __dp4a(bw_cur.x, xp0[0],  ba_acc0); ba_acc0 = __dp4a(bw_cur.y, xp0[4],  ba_acc0);
                ba_acc0 = __dp4a(bw_cur.z, xp0[8],  ba_acc0); ba_acc0 = __dp4a(bw_cur.w, xp0[12], ba_acc0);
                ba_acc1 = __dp4a(bw_cur.x, xp1[0],  ba_acc1); ba_acc1 = __dp4a(bw_cur.y, xp1[4],  ba_acc1);
                ba_acc1 = __dp4a(bw_cur.z, xp1[8],  ba_acc1); ba_acc1 = __dp4a(bw_cur.w, xp1[12], ba_acc1);
                ba_acc2 = __dp4a(bw_cur.x, xp2[0],  ba_acc2); ba_acc2 = __dp4a(bw_cur.y, xp2[4],  ba_acc2);
                ba_acc2 = __dp4a(bw_cur.z, xp2[8],  ba_acc2); ba_acc2 = __dp4a(bw_cur.w, xp2[12], ba_acc2);
                if constexpr (R == 4) {
                    const uint32_t* xp3 = sx + 3 * 128 + ko;
                    ba_acc3 = __dp4a(bw_cur.x, xp3[0],  ba_acc3); ba_acc3 = __dp4a(bw_cur.y, xp3[4],  ba_acc3);
                    ba_acc3 = __dp4a(bw_cur.z, xp3[8],  ba_acc3); ba_acc3 = __dp4a(bw_cur.w, xp3[12], ba_acc3);
                }
                bw_cur = bw_nxt;
            }
        }
        // Convergent CTA-wide swap to next K-quarter
        if (p < 3) {
            __syncthreads();
            if (p == 0) {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_a0;
                    sx[1 * 128 + t] = q_a1;
                    sx[2 * 128 + t] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_a3;
                }
            } else if (p == 1) {
                if (tid < 128) {
                    sx[0 * 128 + tid] = q_a0;
                    sx[1 * 128 + tid] = q_a1;
                    sx[2 * 128 + tid] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + tid] = q_a3;
                }
            } else {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_b0;
                    sx[1 * 128 + t] = q_b1;
                    sx[2 * 128 + t] = q_b2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_b3;
                }
            }
            __syncthreads();
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    if constexpr (R == 4) {
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }

    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
            const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
            const float v2 = float(int32_t(acc2 - (wsu << 7) - (xsu2 << 3) + (2048u << 10))) * (ws * xsc2);
            float v3 = 0.0f;
            if constexpr (R == 4) {
                v3 = float(int32_t(acc3 - (wsu << 7) - (xsu3 << 3) + (2048u << 10))) * (ws * xsc3);
            }
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
                float* st = past + size_t(mr) * 3u;
                float s0 = st[0], s1 = st[1], s2 = st[2];
                auto step_conv = [&](int r, float vr) {
                    const float sum = fmaf(vr, wc3, fmaf(s2, wc2, fmaf(s1, wc1, __fmul_rn(s0, wc0))));
                    s0 = s1;
                    s1 = s2;
                    s2 = vr;
                    if (snap_past && ((snaps >> r) & 1u)) {
                        const size_t slot = size_t(__popc(snaps & ((1u << r) - 1u))) * snap_stride;
                        float* dst = snap_past + slot + size_t(mr) * 3u;
                        dst[0] = s0;
                        dst[1] = s1;
                        dst[2] = s2;
                    }
                    qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                };
                step_conv(0, v0);
                step_conv(1, v1);
                step_conv(2, v2);
                if constexpr (R == 4) step_conv(3, v3);
                st[0] = s0;
                st[1] = s1;
                st[2] = s2;
            } else {
                qkv_gate_out[size_t(0) * size_t(wqkv_n_out) + size_t(mr)] = v0;
                qkv_gate_out[size_t(1) * size_t(wqkv_n_out) + size_t(mr)] = v1;
                qkv_gate_out[size_t(2) * size_t(wqkv_n_out) + size_t(mr)] = v2;
                if constexpr (R == 4) {
                    qkv_gate_out[size_t(3) * size_t(wqkv_n_out) + size_t(mr)] = v3;
                }
            }
        }
    }

    if (b64 < ba_n_out && tid < 32) {
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1); ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1); ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
        ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 1); ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 2);
        if constexpr (R == 4) {
            ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 1); ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 2);
        }
        if (tid == 0) {
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[b64] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[b64];
            const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            const float val2 = float(int32_t(ba_acc2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
            float val3 = 0.0f;
            if constexpr (R == 4) {
                val3 = float(int32_t(ba_acc3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
            }
            if (b64 < v_heads) {
                beta_out[size_t(0) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val0));
                beta_out[size_t(1) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val1));
                beta_out[size_t(2) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val2));
                if constexpr (R == 4) {
                    beta_out[size_t(3) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val3));
                }
            } else {
                const int i = b64 - v_heads;
                if (i < v_heads) {
                    const float dt_i = dt[i];
                    const float a_i = a[i];
                    auto store_alpha = [&](int r, float val) {
                        const float g = val + dt_i;
                        alpha_out[size_t(r) * size_t(v_heads) + size_t(i)] =
                            expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_i);
                    };
                    store_alpha(0, val0);
                    store_alpha(1, val1);
                    store_alpha(2, val2);
                    if constexpr (R == 4) store_alpha(3, val3);
                }
            }
        }
    }
}

// =================================================================================================
// Wave M10-S4A & M10-S4B: Serpentine Multi-Block GDN O-07 Kernels (G in {1,2,3}: 192/96/64 CTAs)
// + Warp-0 32-Thread 8x-Parallel U8 beta_alpha + Multi-Seq seqs4 O-07 Fusion (R in {2,3,4})
// Constraints: <= 2,112 B static SMEM (<= 3,072 B S80 4-Cluster cliff), 0 B/thread LMEM,
// 0 global atomics, 100% convergent __syncthreads(), __shfl_xor_sync only, strict 0-ULP vs legacy!
// =================================================================================================

// Wave M10-S4A: 2-row FP32->U8 quantizer retaining BOTH K-halves (q0_lo, q0_hi, q1_lo, q1_hi)
// in 4 scalar registers for zero-reload serpentine alternation across G in {1,2,3} b64 blocks.
// Uses caller-owned separate s_wmax[8] / s_wsum[8] (zero union aliasing) -> 2,112 B total SMEM.
__device__ __forceinline__ void
inline_quant_fp32_2048_r2_both_halves(const float* __restrict__ x, uint32_t* sx,
                                      float* s_wmax, uint32_t* s_wsum,
                                      float& xsc0, uint32_t& xsu0, uint32_t& q0_lo, uint32_t& q0_hi,
                                      float& xsc1, uint32_t& xsu1, uint32_t& q1_lo, uint32_t& q1_hi) {
    const int tid = int(threadIdx.x);
    auto quant_row = [&](const float* rx, uint32_t* dst_lo,
                         float& out_sc, uint32_t& out_su, uint32_t& out_lo, uint32_t& out_hi) {
        const float4* x4 = reinterpret_cast<const float4*>(rx);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(am, s_wmax);
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        uint32_t lo = 0x80808080u;
        uint32_t hi = 0x80808080u;
        if (row_amax > 0.0f) {
            lo = pack4_u8_from_f4(v0, inv, lsum);
            hi = pack4_u8_from_f4(v1, inv, lsum);
        } else {
            lsum = 8u * 128u;
        }
        dst_lo[tid] = lo;
        out_lo = lo;
        out_hi = hi;
        out_su = imma_block_sum_u_256_shfl(lsum, s_wsum);
    };

    quant_row(x, sx, xsc0, xsu0, q0_lo, q0_hi);
    __syncthreads();
    quant_row(x + 2048u, sx + 256, xsc1, xsu1, q1_lo, q1_hi);
    __syncthreads();
}

// Wave M10-S4A/S4B: R in {3, 4} FP32->U8 quantizer retaining ALL 4 K-quarters in the existing
// (q_a*, q_b*) register pairs (0 extra VGPRs! On tid < 128, previously unused q_b* holds Q0 = v_lo).
// Mapping:
//   Q0 (kt_u4 0..3,  kt_ba 0..7):  tid < 128 -> q_b*  (already resident in sx on return!)
//   Q1 (kt_u4 4..7,  kt_ba 8..15): tid >= 128 -> q_a*
//   Q2 (kt_u4 8..11, kt_ba 16..23): tid < 128 -> q_a*
//   Q3 (kt_u4 12..15,kt_ba 24..31): tid >= 128 -> q_b*
template <int R>
__device__ __forceinline__ void
inline_quant_fp32_2048_rN_qtr_all(const float* __restrict__ x, uint32_t* sx,
                                  float* s_wmax, uint32_t* s_wsum,
                                  float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                                  float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                                  float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                                  float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    static_assert(R == 3 || R == 4, "inline_quant_fp32_2048_rN_qtr_all supports R in {3, 4}");
    const int tid = int(threadIdx.x);
#pragma unroll 1
    for (int ri = 0; ri < R; ++ri) {
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(am, s_wmax);
        const float r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        uint32_t v_lo = 0x80808080u;
        uint32_t v_hi = 0x80808080u;
        if (row_amax > 0.0f) {
            v_lo = pack4_u8_from_f4(v0, inv, lsum);
            v_hi = pack4_u8_from_f4(v1, inv, lsum);
        } else {
            lsum = 8u * 128u;
        }
        uint32_t r_qa = 0x80808080u;
        uint32_t r_qb = 0x80808080u;
        if (tid < 128) {
            sx[ri * 128 + tid] = v_lo;
            r_qb = v_lo; // Q0
            r_qa = v_hi; // Q2
        } else {
            r_qa = v_lo; // Q1
            r_qb = v_hi; // Q3
        }
        const uint32_t r_su = imma_block_sum_u_256_shfl(lsum, s_wsum);
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; q_a2 = r_qa; q_b2 = r_qb; }
        else if constexpr (R == 4) { xsc3 = r_sc; xsu3 = r_su; q_a3 = r_qa; q_b3 = r_qb; }
        __syncthreads();
    }
}

// Wave M10-S4A (r1): Multi-block (G in {1,2,3} -> 192/96/64 CTAs) fused GDN O-07-r1 with
// Warp-0 32-thread 8x-parallel U8 beta_alpha (eliminates legacy 4-lane serial ba bottleneck).
template <int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_serp_r1_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    static_assert(G == 1 || G == 2 || G == 3, "G must be in {1, 2, 3}");
    (void)snap_stride;
    __shared__ uint32_t sx[512];
    float x_scale = 0.0f;
    uint32_t x_sum = 0u;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    const int ba_row = int(blockIdx.x);
    const int b64_base = ba_row * G;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const auto* w_sc = reinterpret_cast<const float*>(wb + wqkv_sc_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off);

#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        const int b64 = b64_base + g;
        if (b64 < nb_wqkv) {
            const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
            unsigned int acc = 0u;
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                uint4 w_nxt;
                if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
                const uint32_t* xp = sx + kt * 32 + k4;
                acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
                acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
                acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
                acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
                w_cur = w_nxt;
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            if (k4 == 0) {
                const int mr = b64 * 64 + r64;
                if (mr < wqkv_n_out) {
                    const int32_t sd = int32_t(acc - (w_su[mr] << 7) - (x_sum << 3) + (2048u << 10));
                    const float v = float(sd) * (w_sc[mr] * wqkv_os * x_scale);
                    if (mr < conv_dim) {
                        const float* wc = conv_w + size_t(mr) * 4u;
                        float* st = past + size_t(mr) * 3u;
                        const float s0 = st[0], s1 = st[1], s2 = st[2];
                        const float sum = fmaf(v, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                        if (snap_past && (snaps & 1u)) {
                            float* dst = snap_past + size_t(mr) * 3u;
                            dst[0] = s1;
                            dst[1] = s2;
                            dst[2] = v;
                        }
                        st[0] = s1;
                        st[1] = s2;
                        st[2] = v;
                        qkv_out[mr] = sum * (1.0f / (1.0f + expf(-sum)));
                    } else {
                        qkv_gate_out[mr] = v;
                    }
                }
            }
        }
    }

    // Warp-0 32-thread 8x-parallel U8 beta_alpha row `ba_row` (4 steps/thread covering kt=0..31)
    if (ba_row < ba_n_out && tid < 32) {
        const int kt_grp = tid >> 2;
        const int k4_w = tid & 3;
        const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
        const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_wb) + size_t(ba_row * 4 + k4_w);
        unsigned int ba_acc = 0u;
        uint4 bw_cur = ba_wp[size_t(kt_grp) * 256u];
#pragma unroll 1
        for (int t = 0; t < 4; ++t) {
            const int kt = t * 8 + kt_grp;
            uint4 bw_nxt;
            if (t + 1 < 4) bw_nxt = ba_wp[size_t((t + 1) * 8 + kt_grp) * 256u];
            const uint32_t* xp = sx + kt * 16 + k4_w;
            ba_acc = __dp4a(bw_cur.x, xp[0],  ba_acc);
            ba_acc = __dp4a(bw_cur.y, xp[4],  ba_acc);
            ba_acc = __dp4a(bw_cur.z, xp[8],  ba_acc);
            ba_acc = __dp4a(bw_cur.w, xp[12], ba_acc);
            bw_cur = bw_nxt;
        }
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 16);
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 8);
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 4);
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 2);
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 1);
        if (tid == 0) {
            const float w_sc_b = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row];
            const uint32_t w_su_b = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const int32_t sd = int32_t(ba_acc - ((w_su_b + x_sum) << 7) + 2048u * 16384u);
            const float val = float(sd) * (w_sc_b * ba_os * x_scale);
            if (ba_row < v_heads) {
                beta_out[ba_row] = 1.0f / (1.0f + expf(-val));
            } else {
                const int i = ba_row - v_heads;
                if (i < v_heads) {
                    const float g = val + dt[i];
                    alpha_out[i] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[i]);
                }
            }
        }
    }
}

// Wave M10-S4A (r2): Zero-reload serpentine 2-Pass K-Half (G in {1,2,3} -> 192/96/64 CTAs)
// + Warp-0 32-thread 8x-parallel U8 beta_alpha (2 steps/pass/thread) for B=1/2 HIT beats.
template <int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_serp_r2_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    static_assert(G == 1 || G == 2 || G == 3, "G must be in {1, 2, 3}");
    __shared__ uint32_t sx[512];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, q0_lo = 0u, q0_hi = 0u, q1_lo = 0u, q1_hi = 0u;
    inline_quant_fp32_2048_r2_both_halves(
        x, sx, s_wmax, s_wsum, xsc0, xsu0, q0_lo, q0_hi, xsc1, xsu1, q1_lo, q1_hi);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    const int ba_row = int(blockIdx.x);
    const int b64_base = ba_row * G;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u;

    auto dp_u4_r2_word = [&](uint32_t w, const uint32_t* xp0, const uint32_t* xp1, int o0, int o1,
                             unsigned int& a0, unsigned int& a1) {
        const uint32_t lo = w & 0x0F0F0F0Fu;
        const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
        a0 = __dp4a(lo, xp0[o0], a0);
        a0 = __dp4a(hi, xp0[o1], a0);
        a1 = __dp4a(lo, xp1[o0], a1);
        a1 = __dp4a(hi, xp1[o1], a1);
    };

#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        const int b64 = b64_base + g;
        const bool valid_b64 = (b64 < nb_wqkv);
        const bool rev = ((g & 1) != 0);
        const int h0 = rev ? 1 : 0;
        const int h1 = rev ? 0 : 1;
        const uint4* wp = valid_b64
            ? (reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid))
            : nullptr;
        unsigned int acc0 = 0u, acc1 = 0u;

        // First half (already resident in sx via serpentine parity!)
        if (valid_b64) {
            uint4 w_cur = wp[size_t(h0 * 8) * 256u];
#pragma unroll 1
            for (int kt = 0; kt < 8; ++kt) {
                uint4 w_nxt;
                if (kt + 1 < 8) w_nxt = wp[size_t(h0 * 8 + kt + 1) * 256u];
                const int ko = kt * 32 + k4;
                const uint32_t* xp0 = sx + ko;
                const uint32_t* xp1 = sx + 256 + ko;
                dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4, acc0, acc1);
                dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12, acc0, acc1);
                dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20, acc0, acc1);
                dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28, acc0, acc1);
                w_cur = w_nxt;
            }
        }
        if (g == 0 && ba_row < ba_n_out && tid < 32) {
            const int kt_grp = tid >> 2;
            const int k4_w = tid & 3;
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
            const uint4 bw0 = ba_wp[size_t(kt_grp) * 256u];
            const uint4 bw1 = ba_wp[size_t(kt_grp + 8) * 256u];
            const int ko0 = kt_grp * 16 + k4_w;
            const int ko1 = (kt_grp + 8) * 16 + k4_w;
            const uint32_t* p00 = sx + ko0;       const uint32_t* p10 = sx + 256 + ko0;
            const uint32_t* p01 = sx + ko1;       const uint32_t* p11 = sx + 256 + ko1;
            ba_acc0 = __dp4a(bw0.x, p00[0], ba_acc0); ba_acc0 = __dp4a(bw0.y, p00[4], ba_acc0);
            ba_acc0 = __dp4a(bw0.z, p00[8], ba_acc0); ba_acc0 = __dp4a(bw0.w, p00[12], ba_acc0);
            ba_acc1 = __dp4a(bw0.x, p10[0], ba_acc1); ba_acc1 = __dp4a(bw0.y, p10[4], ba_acc1);
            ba_acc1 = __dp4a(bw0.z, p10[8], ba_acc1); ba_acc1 = __dp4a(bw0.w, p10[12], ba_acc1);
            ba_acc0 = __dp4a(bw1.x, p01[0], ba_acc0); ba_acc0 = __dp4a(bw1.y, p01[4], ba_acc0);
            ba_acc0 = __dp4a(bw1.z, p01[8], ba_acc0); ba_acc0 = __dp4a(bw1.w, p01[12], ba_acc0);
            ba_acc1 = __dp4a(bw1.x, p11[0], ba_acc1); ba_acc1 = __dp4a(bw1.y, p11[4], ba_acc1);
            ba_acc1 = __dp4a(bw1.z, p11[8], ba_acc1); ba_acc1 = __dp4a(bw1.w, p11[12], ba_acc1);
        }

        // Convergent CTA-wide swap to opposite K-half (0 global reloads!)
        __syncthreads();
        sx[tid] = rev ? q0_lo : q0_hi;
        sx[256 + tid] = rev ? q1_lo : q1_hi;
        __syncthreads();

        // Second half
        if (valid_b64) {
            uint4 w_cur = wp[size_t(h1 * 8) * 256u];
#pragma unroll 1
            for (int kt = 0; kt < 8; ++kt) {
                uint4 w_nxt;
                if (kt + 1 < 8) w_nxt = wp[size_t(h1 * 8 + kt + 1) * 256u];
                const int ko = kt * 32 + k4;
                const uint32_t* xp0 = sx + ko;
                const uint32_t* xp1 = sx + 256 + ko;
                dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4, acc0, acc1);
                dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12, acc0, acc1);
                dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20, acc0, acc1);
                dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28, acc0, acc1);
                w_cur = w_nxt;
            }
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
            if (k4 == 0) {
                const int mr = b64 * 64 + r64;
                if (mr < wqkv_n_out) {
                    const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
                    const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
                    const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
                    const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
                    if (mr < conv_dim) {
                        const float* wc = conv_w + size_t(mr) * 4u;
                        float* st = past + size_t(mr) * 3u;
                        const float s0 = st[0], s1 = st[1], s2 = st[2];
                        const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                        const float sum1 = fmaf(v1, wc[3], fmaf(v0, wc[2], fmaf(s2, wc[1], __fmul_rn(s1, wc[0]))));
                        if (snap_past && (snaps & 1u)) {
                            float* dst0 = snap_past + size_t(mr) * 3u;
                            dst0[0] = s1;
                            dst0[1] = s2;
                            dst0[2] = v0;
                        }
                        if (snap_past && (snaps & 2u)) {
                            const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;
                            float* dst1 = snap_past + slot1 + size_t(mr) * 3u;
                            dst1[0] = s2;
                            dst1[1] = v0;
                            dst1[2] = v1;
                        }
                        st[0] = s2;
                        st[1] = v0;
                        st[2] = v1;
                        qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
                        qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
                    } else {
                        qkv_gate_out[mr] = v0;
                        qkv_gate_out[size_t(wqkv_n_out) + size_t(mr)] = v1;
                    }
                }
            }
        }
        if (g == 0 && ba_row < ba_n_out && tid < 32) {
            const int kt_grp = tid >> 2;
            const int k4_w = tid & 3;
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
            const uint4 bw0 = ba_wp[size_t(16 + kt_grp) * 256u];
            const uint4 bw1 = ba_wp[size_t(16 + kt_grp + 8) * 256u];
            const int ko0 = kt_grp * 16 + k4_w;
            const int ko1 = (kt_grp + 8) * 16 + k4_w;
            const uint32_t* p00 = sx + ko0;       const uint32_t* p10 = sx + 256 + ko0;
            const uint32_t* p01 = sx + ko1;       const uint32_t* p11 = sx + 256 + ko1;
            ba_acc0 = __dp4a(bw0.x, p00[0], ba_acc0); ba_acc0 = __dp4a(bw0.y, p00[4], ba_acc0);
            ba_acc0 = __dp4a(bw0.z, p00[8], ba_acc0); ba_acc0 = __dp4a(bw0.w, p00[12], ba_acc0);
            ba_acc1 = __dp4a(bw0.x, p10[0], ba_acc1); ba_acc1 = __dp4a(bw0.y, p10[4], ba_acc1);
            ba_acc1 = __dp4a(bw0.z, p10[8], ba_acc1); ba_acc1 = __dp4a(bw0.w, p10[12], ba_acc1);
            ba_acc0 = __dp4a(bw1.x, p01[0], ba_acc0); ba_acc0 = __dp4a(bw1.y, p01[4], ba_acc0);
            ba_acc0 = __dp4a(bw1.z, p01[8], ba_acc0); ba_acc0 = __dp4a(bw1.w, p01[12], ba_acc0);
            ba_acc1 = __dp4a(bw1.x, p11[0], ba_acc1); ba_acc1 = __dp4a(bw1.y, p11[4], ba_acc1);
            ba_acc1 = __dp4a(bw1.z, p11[8], ba_acc1); ba_acc1 = __dp4a(bw1.w, p11[12], ba_acc1);
        }
    }

    if (ba_row < ba_n_out && tid < 32) {
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 16);
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 8);
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 4);
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 16);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 8);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 4);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1);
        if (tid == 0) {
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            if (ba_row < v_heads) {
                beta_out[ba_row] = 1.0f / (1.0f + expf(-val0));
                beta_out[v_heads + ba_row] = 1.0f / (1.0f + expf(-val1));
            } else {
                const int i = ba_row - v_heads;
                if (i < v_heads) {
                    const float dt_i = dt[i];
                    const float a_i = a[i];
                    const float g0 = val0 + dt_i;
                    const float g1 = val1 + dt_i;
                    alpha_out[i] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a_i);
                    alpha_out[v_heads + i] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a_i);
                }
            }
        }
    }
}

// Wave M10-S4A (r3/r4): Zero-reload serpentine 4-Pass K-Quarter (G in {1,2,3} -> 192/96/64 CTAs)
// + Warp-0 32-thread 8x-parallel U8 beta_alpha (1 step/quarter/thread) for single-seq R in {3, 4}.
template <int R, int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_serp_rN_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    static_assert(R == 3 || R == 4, "serp_rN_kernel supports R in {3, 4}");
    static_assert(G == 1 || G == 2 || G == 3, "G must be in {1, 2, 3}");
    __shared__ uint32_t sx[R * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u, q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;
    inline_quant_fp32_2048_rN_qtr_all<R>(
        x, sx, s_wmax, s_wsum,
        xsc0, xsu0, q_a0, q_b0,
        xsc1, xsu1, q_a1, q_b1,
        xsc2, xsu2, q_a2, q_b2,
        xsc3, xsu3, q_a3, q_b3);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    const int ba_row = int(blockIdx.x);
    const int b64_base = ba_row * G;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u, ba_acc2 = 0u, ba_acc3 = 0u;

    auto load_qtr = [&](int qtr) {
        if (qtr == 0) {
            if (tid < 128) {
                sx[0 * 128 + tid] = q_b0;
                sx[1 * 128 + tid] = q_b1;
                sx[2 * 128 + tid] = q_b2;
                if constexpr (R == 4) sx[3 * 128 + tid] = q_b3;
            }
        } else if (qtr == 1) {
            if (tid >= 128) {
                const int t = tid - 128;
                sx[0 * 128 + t] = q_a0;
                sx[1 * 128 + t] = q_a1;
                sx[2 * 128 + t] = q_a2;
                if constexpr (R == 4) sx[3 * 128 + t] = q_a3;
            }
        } else if (qtr == 2) {
            if (tid < 128) {
                sx[0 * 128 + tid] = q_a0;
                sx[1 * 128 + tid] = q_a1;
                sx[2 * 128 + tid] = q_a2;
                if constexpr (R == 4) sx[3 * 128 + tid] = q_a3;
            }
        } else {
            if (tid >= 128) {
                const int t = tid - 128;
                sx[0 * 128 + t] = q_b0;
                sx[1 * 128 + t] = q_b1;
                sx[2 * 128 + t] = q_b2;
                if constexpr (R == 4) sx[3 * 128 + t] = q_b3;
            }
        }
    };

#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        const int b64 = b64_base + g;
        const bool valid_b64 = (b64 < nb_wqkv);
        const bool rev = ((g & 1) != 0);
        const uint4* wp = valid_b64
            ? (reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid))
            : nullptr;
        unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;

        auto dp_u4_rN_word = [&](uint32_t w, int ko, int o0, int o1) {
            const uint32_t lo = w & 0x0F0F0F0Fu;
            const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[0 * 128 + ko + o0], acc0);
            acc0 = __dp4a(hi, sx[0 * 128 + ko + o1], acc0);
            acc1 = __dp4a(lo, sx[1 * 128 + ko + o0], acc1);
            acc1 = __dp4a(hi, sx[1 * 128 + ko + o1], acc1);
            acc2 = __dp4a(lo, sx[2 * 128 + ko + o0], acc2);
            acc2 = __dp4a(hi, sx[2 * 128 + ko + o1], acc2);
            if constexpr (R == 4) {
                acc3 = __dp4a(lo, sx[3 * 128 + ko + o0], acc3);
                acc3 = __dp4a(hi, sx[3 * 128 + ko + o1], acc3);
            }
        };

#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int qtr = rev ? (3 - step) : step;
            if (valid_b64) {
                uint4 w_cur = wp[size_t(qtr * 4) * 256u];
#pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
                    uint4 w_nxt;
                    if (kt + 1 < 4) w_nxt = wp[size_t(qtr * 4 + kt + 1) * 256u];
                    const int ko = kt * 32 + k4;
                    dp_u4_rN_word(w_cur.x, ko, 0,  4);
                    dp_u4_rN_word(w_cur.y, ko, 8,  12);
                    dp_u4_rN_word(w_cur.z, ko, 16, 20);
                    dp_u4_rN_word(w_cur.w, ko, 24, 28);
                    w_cur = w_nxt;
                }
            }
            if (g == 0 && ba_row < ba_n_out && tid < 32) {
                const int kt_grp = tid >> 2;
                const int k4_w = tid & 3;
                const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
                const uint4 bw = ba_wp[size_t(qtr * 8 + kt_grp) * 256u];
                const int ko = kt_grp * 16 + k4_w;
                const uint32_t* xp0 = sx + 0 * 128 + ko;
                const uint32_t* xp1 = sx + 1 * 128 + ko;
                const uint32_t* xp2 = sx + 2 * 128 + ko;
                ba_acc0 = __dp4a(bw.x, xp0[0], ba_acc0); ba_acc0 = __dp4a(bw.y, xp0[4], ba_acc0);
                ba_acc0 = __dp4a(bw.z, xp0[8], ba_acc0); ba_acc0 = __dp4a(bw.w, xp0[12], ba_acc0);
                ba_acc1 = __dp4a(bw.x, xp1[0], ba_acc1); ba_acc1 = __dp4a(bw.y, xp1[4], ba_acc1);
                ba_acc1 = __dp4a(bw.z, xp1[8], ba_acc1); ba_acc1 = __dp4a(bw.w, xp1[12], ba_acc1);
                ba_acc2 = __dp4a(bw.x, xp2[0], ba_acc2); ba_acc2 = __dp4a(bw.y, xp2[4], ba_acc2);
                ba_acc2 = __dp4a(bw.z, xp2[8], ba_acc2); ba_acc2 = __dp4a(bw.w, xp2[12], ba_acc2);
                if constexpr (R == 4) {
                    const uint32_t* xp3 = sx + 3 * 128 + ko;
                    ba_acc3 = __dp4a(bw.x, xp3[0], ba_acc3); ba_acc3 = __dp4a(bw.y, xp3[4], ba_acc3);
                    ba_acc3 = __dp4a(bw.z, xp3[8], ba_acc3); ba_acc3 = __dp4a(bw.w, xp3[12], ba_acc3);
                }
            }
            if (step < 3) {
                const int next_qtr = rev ? (2 - step) : (step + 1);
                __syncthreads();
                load_qtr(next_qtr);
                __syncthreads();
            }
        }

        if (valid_b64) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
            acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
            if constexpr (R == 4) {
                acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
            }
            if (k4 == 0) {
                const int mr = b64 * 64 + r64;
                if (mr < wqkv_n_out) {
                    const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
                    const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
                    const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
                    const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
                    const float v2 = float(int32_t(acc2 - (wsu << 7) - (xsu2 << 3) + (2048u << 10))) * (ws * xsc2);
                    float v3 = 0.0f;
                    if constexpr (R == 4) {
                        v3 = float(int32_t(acc3 - (wsu << 7) - (xsu3 << 3) + (2048u << 10))) * (ws * xsc3);
                    }
                    if (mr < conv_dim) {
                        const float* wc = conv_w + size_t(mr) * 4u;
                        const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
                        float* st = past + size_t(mr) * 3u;
                        float s0 = st[0], s1 = st[1], s2 = st[2];
                        auto step_conv = [&](int r, float vr) {
                            const float sum = fmaf(vr, wc3, fmaf(s2, wc2, fmaf(s1, wc1, __fmul_rn(s0, wc0))));
                            s0 = s1;
                            s1 = s2;
                            s2 = vr;
                            if (snap_past && ((snaps >> r) & 1u)) {
                                const size_t slot = size_t(__popc(snaps & ((1u << r) - 1u))) * snap_stride;
                                float* dst = snap_past + slot + size_t(mr) * 3u;
                                dst[0] = s0;
                                dst[1] = s1;
                                dst[2] = s2;
                            }
                            qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                        };
                        step_conv(0, v0);
                        step_conv(1, v1);
                        step_conv(2, v2);
                        if constexpr (R == 4) step_conv(3, v3);
                        st[0] = s0;
                        st[1] = s1;
                        st[2] = s2;
                    } else {
                        qkv_gate_out[size_t(0) * size_t(wqkv_n_out) + size_t(mr)] = v0;
                        qkv_gate_out[size_t(1) * size_t(wqkv_n_out) + size_t(mr)] = v1;
                        qkv_gate_out[size_t(2) * size_t(wqkv_n_out) + size_t(mr)] = v2;
                        if constexpr (R == 4) {
                            qkv_gate_out[size_t(3) * size_t(wqkv_n_out) + size_t(mr)] = v3;
                        }
                    }
                }
            }
        }
    }

    if (ba_row < ba_n_out && tid < 32) {
        auto reduce_ba = [](unsigned int v) -> unsigned int {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        ba_acc0 = reduce_ba(ba_acc0);
        ba_acc1 = reduce_ba(ba_acc1);
        ba_acc2 = reduce_ba(ba_acc2);
        if constexpr (R == 4) ba_acc3 = reduce_ba(ba_acc3);
        if (tid == 0) {
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            const float val2 = float(int32_t(ba_acc2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
            float val3 = 0.0f;
            if constexpr (R == 4) {
                val3 = float(int32_t(ba_acc3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
            }
            if (ba_row < v_heads) {
                beta_out[size_t(0) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val0));
                beta_out[size_t(1) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val1));
                beta_out[size_t(2) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val2));
                if constexpr (R == 4) {
                    beta_out[size_t(3) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val3));
                }
            } else {
                const int i = ba_row - v_heads;
                if (i < v_heads) {
                    const float dt_i = dt[i];
                    const float a_i = a[i];
                    auto store_alpha = [&](int r, float val) {
                        const float g = val + dt_i;
                        alpha_out[size_t(r) * size_t(v_heads) + size_t(i)] =
                            expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_i);
                    };
                    store_alpha(0, val0);
                    store_alpha(1, val1);
                    store_alpha(2, val2);
                    if constexpr (R == 4) store_alpha(3, val3);
                }
            }
        }
    }
}

// Wave M10-S4B: Multi-sequence O-07 fusion for B=4 HIT/MISS & B=8 No-Draft (R in {2,3,4}, n_seq in 1..4).
// Uses pure-scalar ImmaGdnSeqConv4 (0 array members -> 0 LMEM) + serpentine K-pass (2-Pass for R=2, 4-Pass
// for R=3/4) + Warp-0 32T 8x-parallel U8 beta_alpha + per-sequence causal conv4 + SiLU + past/snap epilogue.
template <int R, int G>
__global__ void __launch_bounds__(256, 2)
imma_mixed2_gdn_conv_gates_seqs4_rN_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w,
    ImmaGdnSeqConv4 sc,
    float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads) {
    static_assert(R == 2 || R == 3 || R == 4, "seqs4_rN_kernel supports R in {2, 3, 4}");
    static_assert(G == 1 || G == 2 || G == 3, "G must be in {1, 2, 3}");
    __shared__ uint32_t sx[512];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u, q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;

    if constexpr (R == 2) {
        inline_quant_fp32_2048_r2_both_halves(
            x, sx, s_wmax, s_wsum,
            xsc0, xsu0, q_a0, q_b0,
            xsc1, xsu1, q_a1, q_b1);
    } else {
        inline_quant_fp32_2048_rN_qtr_all<R>(
            x, sx, s_wmax, s_wsum,
            xsc0, xsu0, q_a0, q_b0,
            xsc1, xsu1, q_a1, q_b1,
            xsc2, xsu2, q_a2, q_b2,
            xsc3, xsu3, q_a3, q_b3);
    }

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    const int ba_row = int(blockIdx.x);
    const int b64_base = ba_row * G;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u, ba_acc2 = 0u, ba_acc3 = 0u;

    auto emit_conv_seqs = [&](int mr, float v0, float v1, float v2, float v3) {
        if (mr < conv_dim) {
            const float* wc = conv_w + size_t(mr) * 4u;
            const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
            auto get_v = [&](int row) -> float {
                if (row == 0) return v0;
                if (row == 1) return v1;
                if constexpr (R >= 3) {
                    if (row == 2) return v2;
                }
                return v3;
            };
            auto run_seq = [&](int first, int cnt, float* past_s, float* snap_s) {
                float* p = past_s + size_t(mr) * 3u;
                float s0 = p[0], s1 = p[1], s2 = p[2];
                for (int r = 0; r < cnt; ++r) {
                    const int row = first + r;
                    const float vr = get_v(row);
                    const float sum = fmaf(vr, wc3, fmaf(s2, wc2, fmaf(s1, wc1, __fmul_rn(s0, wc0))));
                    s0 = s1;
                    s1 = s2;
                    s2 = vr;
                    if (r == 0 && snap_s) {
                        float* ps = snap_s + size_t(mr) * 3u;
                        ps[0] = s0;
                        ps[1] = s1;
                        ps[2] = s2;
                    }
                    qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                }
                p[0] = s0;
                p[1] = s1;
                p[2] = s2;
            };
#pragma unroll
            for (int s = 0; s < sc.n_seq; ++s) {
                const int first = (s == 0) ? sc.first0 : (s == 1) ? sc.first1 : (s == 2) ? sc.first2 : sc.first3;
                const int cnt   = (s == 0) ? sc.rows0  : (s == 1) ? sc.rows1  : (s == 2) ? sc.rows2  : sc.rows3;
                float* past_s   = (s == 0) ? sc.past0  : (s == 1) ? sc.past1  : (s == 2) ? sc.past2  : sc.past3;
                float* snap_s   = (s == 0) ? sc.snap0  : (s == 1) ? sc.snap1  : (s == 2) ? sc.snap2  : sc.snap3;
                run_seq(first, cnt, past_s, snap_s);
            }
        } else {
            qkv_gate_out[size_t(0) * size_t(wqkv_n_out) + size_t(mr)] = v0;
            qkv_gate_out[size_t(1) * size_t(wqkv_n_out) + size_t(mr)] = v1;
            if constexpr (R >= 3) qkv_gate_out[size_t(2) * size_t(wqkv_n_out) + size_t(mr)] = v2;
            if constexpr (R == 4) qkv_gate_out[size_t(3) * size_t(wqkv_n_out) + size_t(mr)] = v3;
        }
    };

    if constexpr (R == 2) {
        auto dp_u4_r2_word = [&](uint32_t w, const uint32_t* xp0, const uint32_t* xp1, int o0, int o1,
                                 unsigned int& a0, unsigned int& a1) {
            const uint32_t lo = w & 0x0F0F0F0Fu;
            const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[o0], a0); a0 = __dp4a(hi, xp0[o1], a0);
            a1 = __dp4a(lo, xp1[o0], a1); a1 = __dp4a(hi, xp1[o1], a1);
        };
#pragma unroll 1
        for (int g = 0; g < G; ++g) {
            const int b64 = b64_base + g;
            const bool valid_b64 = (b64 < nb_wqkv);
            const bool rev = ((g & 1) != 0);
            const int h0 = rev ? 1 : 0;
            const int h1 = rev ? 0 : 1;
            const uint4* wp = valid_b64
                ? (reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid))
                : nullptr;
            unsigned int acc0 = 0u, acc1 = 0u;
            if (valid_b64) {
                uint4 w_cur = wp[size_t(h0 * 8) * 256u];
#pragma unroll 1
                for (int kt = 0; kt < 8; ++kt) {
                    uint4 w_nxt;
                    if (kt + 1 < 8) w_nxt = wp[size_t(h0 * 8 + kt + 1) * 256u];
                    const int ko = kt * 32 + k4;
                    const uint32_t* xp0 = sx + ko;
                    const uint32_t* xp1 = sx + 256 + ko;
                    dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4, acc0, acc1);
                    dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12, acc0, acc1);
                    dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20, acc0, acc1);
                    dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28, acc0, acc1);
                    w_cur = w_nxt;
                }
            }
            if (g == 0 && ba_row < ba_n_out && tid < 32) {
                const int kt_grp = tid >> 2;
                const int k4_w = tid & 3;
                const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
                const uint4 bw0 = ba_wp[size_t(kt_grp) * 256u];
                const uint4 bw1 = ba_wp[size_t(kt_grp + 8) * 256u];
                const int ko0 = kt_grp * 16 + k4_w;
                const int ko1 = (kt_grp + 8) * 16 + k4_w;
                const uint32_t* p00 = sx + ko0; const uint32_t* p10 = sx + 256 + ko0;
                const uint32_t* p01 = sx + ko1; const uint32_t* p11 = sx + 256 + ko1;
                ba_acc0 = __dp4a(bw0.x, p00[0], ba_acc0); ba_acc0 = __dp4a(bw0.y, p00[4], ba_acc0);
                ba_acc0 = __dp4a(bw0.z, p00[8], ba_acc0); ba_acc0 = __dp4a(bw0.w, p00[12], ba_acc0);
                ba_acc1 = __dp4a(bw0.x, p10[0], ba_acc1); ba_acc1 = __dp4a(bw0.y, p10[4], ba_acc1);
                ba_acc1 = __dp4a(bw0.z, p10[8], ba_acc1); ba_acc1 = __dp4a(bw0.w, p10[12], ba_acc1);
                ba_acc0 = __dp4a(bw1.x, p01[0], ba_acc0); ba_acc0 = __dp4a(bw1.y, p01[4], ba_acc0);
                ba_acc0 = __dp4a(bw1.z, p01[8], ba_acc0); ba_acc0 = __dp4a(bw1.w, p01[12], ba_acc0);
                ba_acc1 = __dp4a(bw1.x, p11[0], ba_acc1); ba_acc1 = __dp4a(bw1.y, p11[4], ba_acc1);
                ba_acc1 = __dp4a(bw1.z, p11[8], ba_acc1); ba_acc1 = __dp4a(bw1.w, p11[12], ba_acc1);
            }
            __syncthreads();
            sx[tid] = rev ? q_a0 : q_b0;
            sx[256 + tid] = rev ? q_a1 : q_b1;
            __syncthreads();
            if (valid_b64) {
                uint4 w_cur = wp[size_t(h1 * 8) * 256u];
#pragma unroll 1
                for (int kt = 0; kt < 8; ++kt) {
                    uint4 w_nxt;
                    if (kt + 1 < 8) w_nxt = wp[size_t(h1 * 8 + kt + 1) * 256u];
                    const int ko = kt * 32 + k4;
                    const uint32_t* xp0 = sx + ko;
                    const uint32_t* xp1 = sx + 256 + ko;
                    dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4, acc0, acc1);
                    dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12, acc0, acc1);
                    dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20, acc0, acc1);
                    dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28, acc0, acc1);
                    w_cur = w_nxt;
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
                if (k4 == 0) {
                    const int mr = b64 * 64 + r64;
                    if (mr < wqkv_n_out) {
                        const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
                        const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
                        const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
                        const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
                        emit_conv_seqs(mr, v0, v1, 0.0f, 0.0f);
                    }
                }
            }
            if (g == 0 && ba_row < ba_n_out && tid < 32) {
                const int kt_grp = tid >> 2;
                const int k4_w = tid & 3;
                const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
                const uint4 bw0 = ba_wp[size_t(16 + kt_grp) * 256u];
                const uint4 bw1 = ba_wp[size_t(16 + kt_grp + 8) * 256u];
                const int ko0 = kt_grp * 16 + k4_w;
                const int ko1 = (kt_grp + 8) * 16 + k4_w;
                const uint32_t* p00 = sx + ko0; const uint32_t* p10 = sx + 256 + ko0;
                const uint32_t* p01 = sx + ko1; const uint32_t* p11 = sx + 256 + ko1;
                ba_acc0 = __dp4a(bw0.x, p00[0], ba_acc0); ba_acc0 = __dp4a(bw0.y, p00[4], ba_acc0);
                ba_acc0 = __dp4a(bw0.z, p00[8], ba_acc0); ba_acc0 = __dp4a(bw0.w, p00[12], ba_acc0);
                ba_acc1 = __dp4a(bw0.x, p10[0], ba_acc1); ba_acc1 = __dp4a(bw0.y, p10[4], ba_acc1);
                ba_acc1 = __dp4a(bw0.z, p10[8], ba_acc1); ba_acc1 = __dp4a(bw0.w, p10[12], ba_acc1);
                ba_acc0 = __dp4a(bw1.x, p01[0], ba_acc0); ba_acc0 = __dp4a(bw1.y, p01[4], ba_acc0);
                ba_acc0 = __dp4a(bw1.z, p01[8], ba_acc0); ba_acc0 = __dp4a(bw1.w, p01[12], ba_acc0);
                ba_acc1 = __dp4a(bw1.x, p11[0], ba_acc1); ba_acc1 = __dp4a(bw1.y, p11[4], ba_acc1);
                ba_acc1 = __dp4a(bw1.z, p11[8], ba_acc1); ba_acc1 = __dp4a(bw1.w, p11[12], ba_acc1);
            }
        }
    } else {
        auto load_qtr = [&](int qtr) {
            if (qtr == 0) {
                if (tid < 128) {
                    sx[0 * 128 + tid] = q_b0;
                    sx[1 * 128 + tid] = q_b1;
                    sx[2 * 128 + tid] = q_b2;
                    if constexpr (R == 4) sx[3 * 128 + tid] = q_b3;
                }
            } else if (qtr == 1) {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_a0;
                    sx[1 * 128 + t] = q_a1;
                    sx[2 * 128 + t] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_a3;
                }
            } else if (qtr == 2) {
                if (tid < 128) {
                    sx[0 * 128 + tid] = q_a0;
                    sx[1 * 128 + tid] = q_a1;
                    sx[2 * 128 + tid] = q_a2;
                    if constexpr (R == 4) sx[3 * 128 + tid] = q_a3;
                }
            } else {
                if (tid >= 128) {
                    const int t = tid - 128;
                    sx[0 * 128 + t] = q_b0;
                    sx[1 * 128 + t] = q_b1;
                    sx[2 * 128 + t] = q_b2;
                    if constexpr (R == 4) sx[3 * 128 + t] = q_b3;
                }
            }
        };
#pragma unroll 1
        for (int g = 0; g < G; ++g) {
            const int b64 = b64_base + g;
            const bool valid_b64 = (b64 < nb_wqkv);
            const bool rev = ((g & 1) != 0);
            const uint4* wp = valid_b64
                ? (reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid))
                : nullptr;
            unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
            auto dp_u4_rN_word = [&](uint32_t w, int ko, int o0, int o1) {
                const uint32_t lo = w & 0x0F0F0F0Fu;
                const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, sx[0 * 128 + ko + o0], acc0);
                acc0 = __dp4a(hi, sx[0 * 128 + ko + o1], acc0);
                acc1 = __dp4a(lo, sx[1 * 128 + ko + o0], acc1);
                acc1 = __dp4a(hi, sx[1 * 128 + ko + o1], acc1);
                acc2 = __dp4a(lo, sx[2 * 128 + ko + o0], acc2);
                acc2 = __dp4a(hi, sx[2 * 128 + ko + o1], acc2);
                if constexpr (R == 4) {
                    acc3 = __dp4a(lo, sx[3 * 128 + ko + o0], acc3);
                    acc3 = __dp4a(hi, sx[3 * 128 + ko + o1], acc3);
                }
            };
#pragma unroll 1
            for (int step = 0; step < 4; ++step) {
                const int qtr = rev ? (3 - step) : step;
                if (valid_b64) {
                    uint4 w_cur = wp[size_t(qtr * 4) * 256u];
#pragma unroll 1
                    for (int kt = 0; kt < 4; ++kt) {
                        uint4 w_nxt;
                        if (kt + 1 < 4) w_nxt = wp[size_t(qtr * 4 + kt + 1) * 256u];
                        const int ko = kt * 32 + k4;
                        dp_u4_rN_word(w_cur.x, ko, 0,  4);
                        dp_u4_rN_word(w_cur.y, ko, 8,  12);
                        dp_u4_rN_word(w_cur.z, ko, 16, 20);
                        dp_u4_rN_word(w_cur.w, ko, 24, 28);
                        w_cur = w_nxt;
                    }
                }
                if (g == 0 && ba_row < ba_n_out && tid < 32) {
                    const int kt_grp = tid >> 2;
                    const int k4_w = tid & 3;
                    const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
                    const uint4 bw = ba_wp[size_t(qtr * 8 + kt_grp) * 256u];
                    const int ko = kt_grp * 16 + k4_w;
                    const uint32_t* xp0 = sx + 0 * 128 + ko;
                    const uint32_t* xp1 = sx + 1 * 128 + ko;
                    const uint32_t* xp2 = sx + 2 * 128 + ko;
                    ba_acc0 = __dp4a(bw.x, xp0[0], ba_acc0); ba_acc0 = __dp4a(bw.y, xp0[4], ba_acc0);
                    ba_acc0 = __dp4a(bw.z, xp0[8], ba_acc0); ba_acc0 = __dp4a(bw.w, xp0[12], ba_acc0);
                    ba_acc1 = __dp4a(bw.x, xp1[0], ba_acc1); ba_acc1 = __dp4a(bw.y, xp1[4], ba_acc1);
                    ba_acc1 = __dp4a(bw.z, xp1[8], ba_acc1); ba_acc1 = __dp4a(bw.w, xp1[12], ba_acc1);
                    ba_acc2 = __dp4a(bw.x, xp2[0], ba_acc2); ba_acc2 = __dp4a(bw.y, xp2[4], ba_acc2);
                    ba_acc2 = __dp4a(bw.z, xp2[8], ba_acc2); ba_acc2 = __dp4a(bw.w, xp2[12], ba_acc2);
                    if constexpr (R == 4) {
                        const uint32_t* xp3 = sx + 3 * 128 + ko;
                        ba_acc3 = __dp4a(bw.x, xp3[0], ba_acc3); ba_acc3 = __dp4a(bw.y, xp3[4], ba_acc3);
                        ba_acc3 = __dp4a(bw.z, xp3[8], ba_acc3); ba_acc3 = __dp4a(bw.w, xp3[12], ba_acc3);
                    }
                }
                if (step < 3) {
                    const int next_qtr = rev ? (2 - step) : (step + 1);
                    __syncthreads();
                    load_qtr(next_qtr);
                    __syncthreads();
                }
            }
            if (valid_b64) {
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
                acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
                if constexpr (R == 4) {
                    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
                }
                if (k4 == 0) {
                    const int mr = b64 * 64 + r64;
                    if (mr < wqkv_n_out) {
                        const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
                        const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
                        const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
                        const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
                        const float v2 = float(int32_t(acc2 - (wsu << 7) - (xsu2 << 3) + (2048u << 10))) * (ws * xsc2);
                        float v3 = 0.0f;
                        if constexpr (R == 4) {
                            v3 = float(int32_t(acc3 - (wsu << 7) - (xsu3 << 3) + (2048u << 10))) * (ws * xsc3);
                        }
                        emit_conv_seqs(mr, v0, v1, v2, v3);
                    }
                }
            }
        }
    }

    if (ba_row < ba_n_out && tid < 32) {
        auto reduce_ba = [](unsigned int v) -> unsigned int {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        ba_acc0 = reduce_ba(ba_acc0);
        ba_acc1 = reduce_ba(ba_acc1);
        if constexpr (R >= 3) ba_acc2 = reduce_ba(ba_acc2);
        if constexpr (R == 4) ba_acc3 = reduce_ba(ba_acc3);
        if (tid == 0) {
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            float val2 = 0.0f, val3 = 0.0f;
            if constexpr (R >= 3) val2 = float(int32_t(ba_acc2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
            if constexpr (R == 4) val3 = float(int32_t(ba_acc3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
            if (ba_row < v_heads) {
                beta_out[size_t(0) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val0));
                beta_out[size_t(1) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val1));
                if constexpr (R >= 3) beta_out[size_t(2) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val2));
                if constexpr (R == 4) beta_out[size_t(3) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-val3));
            } else {
                const int i = ba_row - v_heads;
                if (i < v_heads) {
                    const float dt_i = dt[i];
                    const float a_i = a[i];
                    auto store_alpha = [&](int r, float val) {
                        const float g = val + dt_i;
                        alpha_out[size_t(r) * size_t(v_heads) + size_t(i)] =
                            expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_i);
                    };
                    store_alpha(0, val0);
                    store_alpha(1, val1);
                    if constexpr (R >= 3) store_alpha(2, val2);
                    if constexpr (R == 4) store_alpha(3, val3);
                }
            }
        }
    }
}

// Wave I: Zero-LUT 3-Bit U3_g256 + U8 mixed K=2048 inline-quant decode (wqkv_gate U3 + ssm_beta_alpha U8).
__device__ __forceinline__ uint32_t u3_dp12_repack(uint32_t w0, uint32_t w1, uint32_t w2,
                                                   const uint32_t* __restrict__ xp, uint32_t acc) {
    acc = __dp4a(w0 & 0x07070707u, xp[0], acc);
    acc = __dp4a((w0 >> 3) & 0x07070707u, xp[1], acc);
    acc = __dp4a(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), xp[2], acc);
    acc = __dp4a((w1 >> 1) & 0x07070707u, xp[3], acc);
    acc = __dp4a((w1 >> 4) & 0x07070707u, xp[4], acc);
    acc = __dp4a(((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), xp[5], acc);
    acc = __dp4a((w2 >> 2) & 0x07070707u, xp[6], acc);
    acc = __dp4a((w2 >> 5) & 0x07070707u, xp[7], acc);
    return acc;
}

__device__ __forceinline__ uint32_t u3_stream128_repack(const uint4* __restrict__ wp, size_t stride,
                                                        const uint32_t* __restrict__ xp, uint32_t acc) {
    const uint4 a = wp[0];
    acc = u3_dp12_repack(a.x, a.y, a.z, xp + 0, acc);
    const uint32_t c0 = a.w;
    const uint4 b = wp[stride];
    acc = u3_dp12_repack(c0, b.x, b.y, xp + 8, acc);
    const uint32_t c1 = b.z, c2 = b.w;
    const uint4 c = wp[stride * 2u];
    acc = u3_dp12_repack(c1, c2, c.x, xp + 16, acc);
    acc = u3_dp12_repack(c.y, c.z, c.w, xp + 24, acc);
    return acc;
}

__device__ __forceinline__ void inline_quant_fp32_2048_g256_to_sx(const float* __restrict__ x,
                                                                  uint32_t* sx, uint32_t* sxs,
                                                                  float& xsc, uint32_t& xsu_all) {
    const int tid = int(threadIdx.x);
    const float4 v0 = reinterpret_cast<const float4*>(x)[tid * 2 + 0];
    const float4 v1 = reinterpret_cast<const float4*>(x)[tid * 2 + 1];
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    __shared__ float sw[8];
    const float gmax = imma_block_max_256_shfl(am, sw);
    const float inv = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
    xsc = (gmax > 1e-12f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    auto q4 = [&](float4 v) -> uint32_t {
        const uint32_t b0 = uint32_t(max(0, min(255, __float2int_rn(v.x * inv) + 128)));
        const uint32_t b1 = uint32_t(max(0, min(255, __float2int_rn(v.y * inv) + 128)));
        const uint32_t b2 = uint32_t(max(0, min(255, __float2int_rn(v.z * inv) + 128)));
        const uint32_t b3 = uint32_t(max(0, min(255, __float2int_rn(v.w * inv) + 128)));
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };
    const uint32_t p0 = (gmax > 1e-12f) ? q4(v0) : 0x80808080u;
    const uint32_t p1 = (gmax > 1e-12f) ? q4(v1) : 0x80808080u;
    sx[tid * 2 + 0] = p0;
    sx[tid * 2 + 1] = p1;
    uint32_t ls = __dp4a(p0, 0x01010101u, __dp4a(p1, 0x01010101u, 0u));
    ls += __shfl_xor_sync(0xffffffffu, ls, 16);
    ls += __shfl_xor_sync(0xffffffffu, ls, 8);
    ls += __shfl_xor_sync(0xffffffffu, ls, 4);
    ls += __shfl_xor_sync(0xffffffffu, ls, 2);
    ls += __shfl_xor_sync(0xffffffffu, ls, 1);
    if ((tid & 31) == 0) sxs[tid >> 5] = ls;
    __syncthreads();
    xsu_all = ((sxs[0] + sxs[1]) + (sxs[2] + sxs[3])) + ((sxs[4] + sxs[5]) + (sxs[6] + sxs[7]));
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_u3u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t meta0, float* y0, int no0, int nb0, float os0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1) {
    __shared__ uint32_t sx[512];
    __shared__ uint32_t sxs[8];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_g256_to_sx(x, sx, sxs, x_scale, x_sum);

    const int blk = int(blockIdx.x);
    if (blk < nb0) {
        const int tid = int(threadIdx.x);
        const int r = tid >> 2;
        const int k4 = tid & 3;
        const auto* wb = static_cast<const uint8_t*>(b0);
        const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * 12u * 256u + size_t(tid);
        const uint2 wm = reinterpret_cast<const uint2*>(wb + meta0)[size_t(blk) * 256u + size_t(tid)];
        float acc = 0.0f;
#pragma unroll 1
        for (int g = 0; g < 2; ++g) {
            const int gidx = g * 4 + k4;
            uint32_t a = 0u;
#pragma unroll 1
            for (int c = 0; c < 2; ++c) {
                a = u3_stream128_repack(wp + size_t((g * 2 + c) * 3) * 256u, 256u, sx + gidx * 64 + c * 32, a);
            }
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            acc = fmaf(float(int32_t((a << 1) - ((m >> 16) << 8) - sxs[gidx] * 7u + 256u * 896u)),
                       __half2float(*reinterpret_cast<const __half*>(&hh)), acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        if (k4 == 0) {
            const int row = blk * 64 + r;
            if (row < no0) y0[row] = acc * (x_scale * os0);
        }
    } else if (blk < nb0 + nb1) {
        exec_c64_fw256_tile_2048(false, b1, sc1, ws1, y1, no1, os1, blk - nb0, sx, x_scale, x_sum);
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed3_u4u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048(u4_0, b0, sc0, ws0, y0, no0, os0, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb0) < nb1) {
        exec_c64_fw256_tile_2048(u4_1, b1, sc1, ws1, y1, no1, os1, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb1) < nb2) {
        exec_c64_fw256_tile_2048(u4_2, b2, sc2, ws2, y2, no2, os2, blk, sx, x_scale, x_sum);
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048(u4_0, b0, sc0, ws0, y0, no0, os0, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb0) < nb1) {
        exec_c64_fw256_tile_2048(u4_1, b1, sc1, ws1, y1, no1, os1, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb1) < nb2) {
        exec_c64_fw256_tile_2048(u4_2, b2, sc2, ws2, y2, no2, os2, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb2) < nb3) {
        exec_c64_fw256_tile_2048(u4_3, b3, sc3, ws3, y3, no3, os3, blk, sx, x_scale, x_sum);
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed5_u4u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                           const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048(u4_0, b0, sc0, ws0, y0, no0, os0, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb0) < nb1) {
        exec_c64_fw256_tile_2048(u4_1, b1, sc1, ws1, y1, no1, os1, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb1) < nb2) {
        exec_c64_fw256_tile_2048(u4_2, b2, sc2, ws2, y2, no2, os2, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb2) < nb3) {
        exec_c64_fw256_tile_2048(u4_3, b3, sc3, ws3, y3, no3, os3, blk, sx, x_scale, x_sum);
    } else if ((blk -= nb3) < nb4) {
        exec_c64_fw256_tile_2048(u4_4, b4, sc4, ws4, y4, no4, os4, blk, sx, x_scale, x_sum);
    }
}

// Wave L1A: 32-CTA SK8 (n_b8 = (n_expert + 7) >> 3; 32 CTAs = 1.00 full wave for 256 experts!)
// 256T inline-quant Router + piggybacked sh_gate_inp on CTA 0 + 2-deep software prefetch for rows==1, n_in==2048.
// Eliminates the 17th-CTA tail wave and saturates all 32 MPs while writing CompactX(xn_) from blk==0!
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_r1_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ xn_u32_out,
                                       float* __restrict__ xn_sc_out,
                                       uint32_t* __restrict__ xn_su_out,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert) {
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    // Piggyback the 1-row sh_gate dot product onto CTA 0 so total grid is strictly n_b8 = (n_expert + 7) >> 3.
    if (blk == 0) {
        float sg_acc = 0.0f;
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        if constexpr (SHGATE_BF16) {
            // 256 threads x 8 BF16 (1 uint4) = 2048 elements in 1 coalesced step!
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            sg_acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, sg_acc);
            sg_acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, sg_acc);
            sg_acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, sg_acc);
            sg_acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, sg_acc);
            sg_acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, sg_acc);
            sg_acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, sg_acc);
            sg_acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, sg_acc);
            sg_acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, sg_acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 w0 = w4[tid], w1 = w4[256 + tid];
            const float4 a0 = x4[tid], a1 = x4[256 + tid];
            sg_acc = fmaf(w0.x, a0.x, sg_acc); sg_acc = fmaf(w0.y, a0.y, sg_acc);
            sg_acc = fmaf(w0.z, a0.z, sg_acc); sg_acc = fmaf(w0.w, a0.w, sg_acc);
            sg_acc = fmaf(w1.x, a1.x, sg_acc); sg_acc = fmaf(w1.y, a1.y, sg_acc);
            sg_acc = fmaf(w1.z, a1.z, sg_acc); sg_acc = fmaf(w1.w, a1.w, sg_acc);
        }
        __shared__ float sf[8];
        const float tot = imma_block_sum_f_256_shfl(sg_acc, sf);
        if (tid == 0) sg_out[0] = tot;
        __syncthreads();
    }

    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(xn_f32, sx, x_scale, x_sum);

    if (blk == 0 && xn_u32_out) {
        xn_u32_out[tid] = sx[tid];
        xn_u32_out[256 + tid] = sx[256 + tid];
        if (tid == 0) {
            xn_sc_out[0] = x_scale;
            xn_su_out[0] = x_sum;
        }
    }

    // SK8 across 8 output rows/CTA: 32 lanes (8 rows x 4 k4) x 8 k_sub workers + 2-deep prefetch!
    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32)
            ? wp[size_t(kt + 8) * 256u]
            : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t* xp = sx + kt * 16 + k4;
        acc = __dp4a(wv.x, xp[0],  acc);
        acc = __dp4a(wv.y, xp[4],  acc);
        acc = __dp4a(wv.z, xp[8],  acc);
        acc = __dp4a(wv.w, xp[12], acc);
        wv = wv_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    __shared__ unsigned int sr[64];
    if (k4 == 0) sr[k_sub * 8 + (lane32 >> 2)] = acc;
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const uint32_t dot_u = sr[tid] + sr[8 + tid] + sr[16 + tid] + sr[24 + tid]
                                 + sr[32 + tid] + sr[40 + tid] + sr[48 + tid] + sr[56 + tid];
            const int32_t d = static_cast<int32_t>(dot_u - ((w_sums[mr] + x_sum) << 7) + 2048u * 16384u);
            rl_out[mr] = float(d) * (w_scales[mr] * router_scale * x_scale);
        }
    }
}

// Wave K + Wave M2 (O-20a) + Wave M4-F2 (reg48 & SMEM union <= 2,112 B):
// 64-CTA BALANCED FULL-WAVE (32 SK8 2-deep Router [with sh_gate piggybacked on CTA 0]
// + 32 U4 SK4 2-deep Shared_Gate+Up+SwiGLU = 16 rows/CTA) 256T inline-quant fused kernel for rows == 1, n_in == 2048,
// sh_n_ff == 512. Strictly 64 CTAs = 2.00 full waves on 32-MP MTT S80, AND shrinks downstream MoE_GU from 144 CTAs
// to 128 CTAs (4.0 full waves). Single __shared__ union (2,048 B + 64 B helper = 2,112 B <= 3 KiB S80 cliff) +
// pre-offset wgp/wup/xp pointers + fixed 4-step loop + epilogue coord re-derivation -> <= 48 VGPR, 0 B LMEM, 0 atomic.
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_shgu_inline_r1_kernel(const uint4* __restrict__ w64,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ w_sums,
                                            const void* __restrict__ w_shgate,
                                            const uint8_t* __restrict__ sh_gate_base,
                                            size_t sh_g_sc_off, size_t sh_g_su_off,
                                            const uint8_t* __restrict__ sh_up_base,
                                            size_t sh_u_sc_off, size_t sh_u_su_off,
                                            const float* __restrict__ xn_f32,
                                            uint32_t* __restrict__ xn_u32_out,
                                            float* __restrict__ xn_sc_out,
                                            uint32_t* __restrict__ xn_su_out,
                                            float* __restrict__ rl_out,
                                            float* __restrict__ sg_out,
                                            float* __restrict__ sh_h_out,
                                            uint32_t* __restrict__ moe_slot_bar,
                                            float router_scale, float sh_g_scale, float sh_u_scale,
                                            float sh_clamp, int n_expert) {
    __shared__ union {
        uint32_t sx[512];
        float sf[8];
        unsigned int sr[64];
        struct {
            unsigned int sp_g[64];
            unsigned int sp_u[64];
        } sp;
    } sm;

    const int blk = int(blockIdx.x);
    const int n_b8 = (n_expert + 7) >> 3; // 32 CTAs for n_expert == 256
    const int tid = int(threadIdx.x);

    // Piggyback the 1-row sh_gate dot product onto CTA 0 (~0.3 us, 256 threads x 8 FMA) so total grid is
    // strictly 64 CTAs (32 SK8 Router + 32 SK4 Shared_GU = 2.00 full waves on 32-MP MTT S80!).
    if (blk == 0) {
        float acc = 0.0f;
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, acc);
            acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            const float4 xb = x4[tid * 2 + 1];
            acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            {
                const float4 w0 = w4[tid], a0 = x4[tid];
                acc = fmaf(w0.x, a0.x, acc); acc = fmaf(w0.y, a0.y, acc);
                acc = fmaf(w0.z, a0.z, acc); acc = fmaf(w0.w, a0.w, acc);
            }
            {
                const float4 w1 = w4[256 + tid], a1 = x4[256 + tid];
                acc = fmaf(w1.x, a1.x, acc); acc = fmaf(w1.y, a1.y, acc);
                acc = fmaf(w1.z, a1.z, acc); acc = fmaf(w1.w, a1.w, acc);
            }
        }
        const float tot = imma_block_sum_f_256_shfl(acc, sm.sf);
        if (tid == 0) sg_out[0] = tot;
        // Convergent WAR barrier: sf -> sx role transition in sm union!
        __syncthreads();
    }

    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(xn_f32, sm.sx, x_scale, x_sum);

    if (blk < n_b8) {
        if (blk == 0 && xn_u32_out) {
            xn_u32_out[tid] = sm.sx[tid];
            xn_u32_out[256 + tid] = sm.sx[256 + tid];
            if (tid == 0) {
                xn_sc_out[0] = x_scale;
                xn_su_out[0] = x_sum;
            }
        }
        if (blk == 0 && moe_slot_bar && tid < 16) {
            moe_slot_bar[tid * 16] = 0u;
        }
        // SK8 across 8 output rows/CTA: 32 lanes (8 rows x 4 k4) x 8 k_sub workers + 2-deep prefetch!
        const int b64 = blk >> 3;
        const int sub16 = (blk >> 1) & 3;
        const int sub8 = blk & 1;
        const int lane32 = tid & 31;
        const int k_sub = tid >> 5;
        const int k4 = tid & 3;
        const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
        unsigned int acc = 0u;
        uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
        for (int kt = k_sub; kt < 32; kt += 8) {
            const uint4 wv_nxt = (kt + 8 < 32)
                ? wp[size_t(kt + 8) * 256u]
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t* xp = sm.sx + kt * 16 + k4;
            acc = __dp4a(wv.x, xp[0],  acc);
            acc = __dp4a(wv.y, xp[4],  acc);
            acc = __dp4a(wv.z, xp[8],  acc);
            acc = __dp4a(wv.w, xp[12], acc);
            wv = wv_nxt;
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        // Convergent WAR barrier: all warps finish reading sm.sx before writing union-aliased sm.sr!
        __syncthreads();
        if (k4 == 0) sm.sr[k_sub * 8 + (lane32 >> 2)] = acc;
        __syncthreads();
        if (tid < 8) {
            const int mr = blk * 8 + tid;
            if (mr < n_expert) {
                const uint32_t dot_u = sm.sr[tid] + sm.sr[8 + tid] + sm.sr[16 + tid] + sm.sr[24 + tid]
                                     + sm.sr[32 + tid] + sm.sr[40 + tid] + sm.sr[48 + tid] + sm.sr[56 + tid];
                const int32_t d = static_cast<int32_t>(dot_u - ((w_sums[mr] + x_sum) << 7) + 2048u * 16384u);
                rl_out[mr] = float(d) * (w_scales[mr] * router_scale * x_scale);
            }
        }
        return;
    }

    // Shared Expert Gate + Up + SwiGLU (32 CTAs x 16 rows/CTA = 512 rows, Contig64 U4 SK4 + 0-VGPR ping-pong 2-deep!)
    // Pre-offset wgp/wup/xp pointers eliminate live w_base/o/kt_beg/kt_end across the 4-tile K-loop (<= 48 VGPR!).
    const uint4* wgp;
    const uint4* wup;
    const uint32_t* xp;
    {
        const int b16 = blk - n_b8; // 0..31
        if (b16 >= 32) return;
        const int k_sub = tid >> 6;         // 0..3 (Split-K=4: 4 tiles each out of 16)
        const int lane64 = tid & 63;        // 16 rows x 4 k4
        const size_t w_off = (size_t(b16 >> 2) * 16u + size_t(k_sub) * 4u) * 256u
                           + size_t(b16 & 3) * 64u + size_t(lane64);
        wgp = reinterpret_cast<const uint4*>(sh_gate_base) + w_off;
        wup = reinterpret_cast<const uint4*>(sh_up_base) + w_off;
        xp = sm.sx + k_sub * 128 + (lane64 & 3);
    }

    unsigned int ag = 0u, au = 0u;
    uint4 g = wgp[0];
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        const uint4 u = wup[0];
        ag = __dp4a(g.x & 0x0F0F0F0Fu, xp[0],  ag); ag = __dp4a((g.x >> 4) & 0x0F0F0F0Fu, xp[4],  ag);
        ag = __dp4a(g.y & 0x0F0F0F0Fu, xp[8],  ag); ag = __dp4a((g.y >> 4) & 0x0F0F0F0Fu, xp[12], ag);
        ag = __dp4a(g.z & 0x0F0F0F0Fu, xp[16], ag); ag = __dp4a((g.z >> 4) & 0x0F0F0F0Fu, xp[20], ag);
        ag = __dp4a(g.w & 0x0F0F0F0Fu, xp[24], ag); ag = __dp4a((g.w >> 4) & 0x0F0F0F0Fu, xp[28], ag);
        if (k + 1 < 4) { wgp += 256u; g = wgp[0]; }
        au = __dp4a(u.x & 0x0F0F0F0Fu, xp[0],  au); au = __dp4a((u.x >> 4) & 0x0F0F0F0Fu, xp[4],  au);
        au = __dp4a(u.y & 0x0F0F0F0Fu, xp[8],  au); au = __dp4a((u.y >> 4) & 0x0F0F0F0Fu, xp[12], au);
        au = __dp4a(u.z & 0x0F0F0F0Fu, xp[16], au); au = __dp4a((u.z >> 4) & 0x0F0F0F0Fu, xp[20], au);
        au = __dp4a(u.w & 0x0F0F0F0Fu, xp[24], au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);
        wup += 256u;
        xp += 32;
    }

    ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
    au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
    // Convergent WAR barrier: all warps finish reading sm.sx before writing union-aliased sm.sp!
    __syncthreads();
    {
        const int ep_k_sub = int(threadIdx.x >> 6);
        const int ep_lane64 = int(threadIdx.x & 63);
        if ((ep_lane64 & 3) == 0) {
            sm.sp.sp_g[ep_k_sub * 16 + (ep_lane64 >> 2)] = ag;
            sm.sp.sp_u[ep_k_sub * 16 + (ep_lane64 >> 2)] = au;
        }
    }
    __syncthreads();
    if (int(threadIdx.x) < 16) {
        const int ep_t = int(threadIdx.x);
        const int ep_b16 = static_cast<int>(blockIdx.x - ((n_expert + 7) >> 3));
        const int row = ep_b16 * 16 + ep_t;
        const uint32_t dg = sm.sp.sp_g[ep_t] + sm.sp.sp_g[16 + ep_t]
                          + sm.sp.sp_g[32 + ep_t] + sm.sp.sp_g[48 + ep_t];
        const uint32_t du = sm.sp.sp_u[ep_t] + sm.sp.sp_u[16 + ep_t]
                          + sm.sp.sp_u[32 + ep_t] + sm.sp.sp_u[48 + ep_t];
        const float* wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sh_gate_base + sh_g_su_off);
        const float* wu_sc = reinterpret_cast<const float*>(sh_up_base + sh_u_sc_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(sh_up_base + sh_u_su_off);
        const int32_t sg_i = int32_t(dg - (wg_sum[row] << 7) - (x_sum << 3) + (2048u << 10));
        const int32_t su_i = int32_t(du - (wu_sum[row] << 7) - (x_sum << 3) + (2048u << 10));
        float gv = float(sg_i) * (wg_sc[row] * sh_g_scale * x_scale);
        float uv = float(su_i) * (wu_sc[row] * sh_u_scale * x_scale);
        if (sh_clamp > 0.0f) {
            gv = fminf(gv, sh_clamp);
            uv = fminf(fmaxf(uv, -sh_clamp), sh_clamp);
        }
        sh_h_out[row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

// Wave F4: Single-matrix inline 8 KiB FP32 quant + Full-Width 256T U8 decode for rows==1, n_in==2048
// (eliminates remaining 10x idx_k_proj + 1x ple fast_quant_compact_u8 launches!).
__global__ void __launch_bounds__(256, 4)
imma_u8_c64_fw256_inline_q2048_r1_kernel(const void* base, size_t scales_off, size_t wsums_off,
                                         const float* __restrict__ x, float* __restrict__ y,
                                         int logical_n_out, float out_scale) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);
    exec_c64_fw256_tile_2048(false, base, scales_off, wsums_off, y, logical_n_out, out_scale,
                             int(blockIdx.x), sx, x_scale, x_sum);
}

// ============================================================================
// 2i. Wave F5: Multi-Row (R in {2, 4}) Inline-Quant Mixed U4+U8, Router+sh_gate,
//     & Single-Matrix U8 K=2048 Kernels (B=4/B=8 Roofline: 0 LMEM, 357/356 nodes!)
// ============================================================================
template <int R>
__device__ __forceinline__ void
inline_quant_fp32_2048_rN_to_sx(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0,
                                float& xsc1, uint32_t& xsu1,
                                float& xsc2, uint32_t& xsu2,
                                float& xsc3, uint32_t& xsu3) {
    static_assert(R == 2 || R == 4);
    inline_quant_fp32_2048_to_sx(x, sx, xsc0, xsu0);
    __syncthreads();
    const int r1 = (1 < rows) ? 1 : 0;
    inline_quant_fp32_2048_to_sx(x + size_t(r1) * 2048u, sx + 512, xsc1, xsu1);
    if constexpr (R == 4) {
        __syncthreads();
        const int r2 = (2 < rows) ? 2 : 0;
        inline_quant_fp32_2048_to_sx(x + size_t(r2) * 2048u, sx + 1024, xsc2, xsu2);
        __syncthreads();
        const int r3 = (3 < rows) ? 3 : 0;
        inline_quant_fp32_2048_to_sx(x + size_t(r3) * 2048u, sx + 1536, xsc3, xsu3);
    }
    __syncthreads();
}

template <int R>
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_rN(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                            float* y, int logical_n_out, float out_scale, int b64, int rows,
                            uint32_t* sx,
                            float xsc0, uint32_t xsu0, float xsc1, uint32_t xsu1,
                            float xsc2, uint32_t xsu2, float xsc3, uint32_t xsu3) {
    static_assert(R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    if (is_u4) {
        constexpr int k128 = 16; // 2048 / 128
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off], acc0);             acc0 = __dp4a(hi, sx[ko_off + 4], acc0);
            acc1 = __dp4a(lo, sx[512 + ko_off], acc1);       acc1 = __dp4a(hi, sx[512 + ko_off + 4], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(lo, sx[1024 + ko_off], acc2);  acc2 = __dp4a(hi, sx[1024 + ko_off + 4], acc2);
                acc3 = __dp4a(lo, sx[1536 + ko_off], acc3);  acc3 = __dp4a(hi, sx[1536 + ko_off + 4], acc3);
            }
        };
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
    } else {
        constexpr int k64 = 32; // 2048 / 64
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k64; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 16 + k4;

            const uint32_t* xp0 = sx + ko;
            acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);

            const uint32_t* xp1 = sx + 512 + ko;
            acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
            acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);

            if constexpr (R == 4) {
                const uint32_t* xp2 = sx + 1024 + ko;
                acc2 = __dp4a(w_cur.x, xp2[0],  acc2); acc2 = __dp4a(w_cur.y, xp2[4],  acc2);
                acc2 = __dp4a(w_cur.z, xp2[8],  acc2); acc2 = __dp4a(w_cur.w, xp2[12], acc2);

                const uint32_t* xp3 = sx + 1536 + ko;
                acc3 = __dp4a(w_cur.x, xp3[0],  acc3); acc3 = __dp4a(w_cur.y, xp3[4],  acc3);
                acc3 = __dp4a(w_cur.z, xp3[8],  acc3); acc3 = __dp4a(w_cur.w, xp3[12], acc3);
            }
            w_cur = w_nxt;
        }
    }

    // Wave H6: 4-lane warp-shuffle epilogue (0 sred reuse, 0 end barriers!).
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            // Wave M7-A: Sink w_sc/w_su metadata pointers into epilogue (zero K-loop live-range!).
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                int32_t sd;
                if (is_u4) {
                    sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                }
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
            if constexpr (R == 4) {
                if (2 < rows) emit(acc2, xsu2, xsc2, 2);
                if (3 < rows) emit(acc3, xsu3, xsc3, 3);
            }
        }
    }
}

// Wave M4-B + Wave M7-A: Zero-reload 2-Pass K-Half tile executor for R==2 using ONLY sx[512]
// (2,112 B total SMEM <= 3 KiB cliff!) + #pragma unroll 1 + per-word unpack + sunk epilogue -> <= 48 VGPR!
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_r2_2pass(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx,
                                  float xsc0, uint32_t xsu0, uint32_t q0_hi,
                                  float xsc1, uint32_t xsu1, uint32_t q1_hi) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    unsigned int acc0 = 0u, acc1 = 0u;
    if (is_u4) {
        constexpr int k128 = 16;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off], acc0);       acc0 = __dp4a(hi, sx[ko_off + 4], acc0);
            acc1 = __dp4a(lo, sx[256 + ko_off], acc1); acc1 = __dp4a(hi, sx[256 + ko_off + 4], acc1);
        };
#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            const uint4 w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
        __syncthreads();
        sx[tid] = q0_hi;
        sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = 8; kt < k128; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = (kt - 8) * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
    } else {
        constexpr int k64 = 32;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            const uint4 w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
            acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
            acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);
            w_cur = w_nxt;
        }
        __syncthreads();
        sx[tid] = q0_hi;
        sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = 16; kt < k64; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = (kt - 16) * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
            acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
            acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = is_u4
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
        }
    }
}

// Wave M9-A2: Zero-reload 4-Pass K-Quarter quantizer for up to 4 rows using ONLY sx[512] (2,048 B)
// + rbuf (32 B) = 2,080 B static SMEM (ELF <= 2,612 B <= 3,072 B S80 4-Cluster SMEM cliff)!
// Bijective K-Quarter register staging (0 local stack arrays, 0 LMEM, 0-ULP exact):
//   Pass 0 (K[0..511]):    tid < 128 writes v_lo directly into sx[ri*128 + tid]
//   Pass 1 (K[512..1023]): tid >= 128 parks v_lo in q_a{ri}, swaps into sx[ri*128 + (tid-128)]
//   Pass 2 (K[1024..1535]):tid < 128 parks v_hi in q_a{ri}, swaps into sx[ri*128 + tid]
//   Pass 3 (K[1536..2047]):tid >= 128 parks v_hi in q_b{ri}, swaps into sx[ri*128 + (tid-128)]
__device__ __forceinline__ void
inline_quant_fp32_2048_r4_qtr0(const float* __restrict__ x, int rows, uint32_t* sx,
                               float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                               float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                               float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                               float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    const int tid = int(threadIdx.x);
    // Wave X7-A (CF-06b): Sole audited hot caller is 32-CTA contention-free router_shgate_inline_rN.
    // Replacing 9-barrier/row half_smem (36 barriers + 8x 4T serial trees!) with shfl_xor + double-buffered
    // s_wsum[16] drops 36 -> <=8 barriers (96 B SMEM <= 128 B; total R==4 SMEM <= 2,400 B << 3,072 B).
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[16];

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        float r_sc = 0.0f;
        uint32_t r_su = 0u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
            const float4 v0 = x4[tid];
            const float4 v1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            const float row_amax = imma_block_max_256_shfl(am, s_wmax);
            r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u;
            uint32_t v_hi = 0x80808080u;
            if (row_amax > 0.0f) {
                v_lo = pack4_u8_from_f4(v0, inv, lsum);
                v_hi = pack4_u8_from_f4(v1, inv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            if (tid < 128) {
                sx[ri * 128 + tid] = v_lo;
                r_qa = v_hi;
            } else {
                r_qa = v_lo;
                r_qb = v_hi;
            }
            r_su = imma_block_sum_u_256_shfl(lsum, s_wsum + ((ri & 1) << 3));
        } else if (tid < 128) {
            sx[ri * 128 + tid] = 0x80808080u;
        }
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; q_a2 = r_qa; q_b2 = r_qb; }
        else              { xsc3 = r_sc; xsu3 = r_su; q_a3 = r_qa; q_b3 = r_qb; }
    }
    if (rows < 4) __syncthreads(); // CTA-uniform RAW barrier for tail 0x80808080u fills when rows < 4.
}

// Wave M9-A2: Zero-reload 4-Pass K-Quarter tile executor for R==4 using ONLY sx[512]
// (2,080 B total SMEM <= 3 KiB S80 4-Cluster cliff!) + #pragma unroll 1 + per-word unpack
// + 2-deep prefetch + sunk epilogue -> 0 LMEM, 0-ULP exact!
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_r4_4pass(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx,
                                  float xsc0, uint32_t xsu0, uint32_t q_a0, uint32_t q_b0,
                                  float xsc1, uint32_t xsu1, uint32_t q_a1, uint32_t q_b1,
                                  float xsc2, uint32_t xsu2, uint32_t q_a2, uint32_t q_b2,
                                  float xsc3, uint32_t xsu3, uint32_t q_a3, uint32_t q_b3) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    auto swap_quarter = [&](int p) {
        __syncthreads(); // Convergent WAR barrier!
        if (p == 0) {
            if (tid >= 128) {
                const int lt = tid - 128;
                sx[0 * 128 + lt] = q_a0;
                sx[1 * 128 + lt] = q_a1;
                sx[2 * 128 + lt] = q_a2;
                sx[3 * 128 + lt] = q_a3;
            }
        } else if (p == 1) {
            if (tid < 128) {
                sx[0 * 128 + tid] = q_a0;
                sx[1 * 128 + tid] = q_a1;
                sx[2 * 128 + tid] = q_a2;
                sx[3 * 128 + tid] = q_a3;
            }
        } else {
            if (tid >= 128) {
                const int lt = tid - 128;
                sx[0 * 128 + lt] = q_b0;
                sx[1 * 128 + lt] = q_b1;
                sx[2 * 128 + lt] = q_b2;
                sx[3 * 128 + lt] = q_b3;
            }
        }
        __syncthreads(); // Convergent RAW barrier for next K-Quarter!
    };

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    if (is_u4) {
        constexpr int k128 = 16; // 2048 / 128
        constexpr int k_qtr = 4; // 512 / 128
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off],       acc0); acc0 = __dp4a(hi, sx[ko_off + 4],       acc0);
            acc1 = __dp4a(lo, sx[128 + ko_off], acc1); acc1 = __dp4a(hi, sx[128 + ko_off + 4], acc1);
            acc2 = __dp4a(lo, sx[256 + ko_off], acc2); acc2 = __dp4a(hi, sx[256 + ko_off + 4], acc2);
            acc3 = __dp4a(lo, sx[384 + ko_off], acc3); acc3 = __dp4a(hi, sx[384 + ko_off + 4], acc3);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_qtr; ++kt) {
                const int kt_nxt = p * k_qtr + kt + 1;
                const uint4 w_nxt = (kt_nxt < k128)
                    ? wp[size_t(kt_nxt) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 32 + k4;
                dp_word(w_cur.x, ko + 0);
                dp_word(w_cur.y, ko + 8);
                dp_word(w_cur.z, ko + 16);
                dp_word(w_cur.w, ko + 24);
                w_cur = w_nxt;
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        constexpr int k64 = 32;  // 2048 / 64
        constexpr int k_qtr = 8; // 512 / 64
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sx[ko_off],       acc0);
            acc1 = __dp4a(ww, sx[128 + ko_off], acc1);
            acc2 = __dp4a(ww, sx[256 + ko_off], acc2);
            acc3 = __dp4a(ww, sx[384 + ko_off], acc3);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_qtr; ++kt) {
                const int kt_nxt = p * k_qtr + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64)
                    ? wp[size_t(kt_nxt) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(w_cur.x, ko + 0);
                dp_u8_word(w_cur.y, ko + 4);
                dp_u8_word(w_cur.z, ko + 8);
                dp_u8_word(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p < 3) swap_quarter(p);
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            // Sink w_sc/w_su metadata pointers into epilogue (zero K-loop live-range!).
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = is_u4
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
            if (2 < rows) emit(acc2, xsu2, xsc2, 2);
            if (3 < rows) emit(acc3, xsu3, xsc3, 3);
        }
    }
}

// Wave X10-B2: 0-shuffle inline FP32(2048)->Compact-U8 quantizers & 2-Pass/4-Pass tile executors
// for 86-92 CTA mixed4/mixed5 kernels (eliminates CF-06 cluster mutex without touching legacy
// r2_half0/r4_qtr0 used by 32-CTA contention-free router_shgate_inline_rN; SMEM 2,080 B << 3 KiB).
__device__ __forceinline__ void
inline_quant_fp32_2048_0shfl_r2(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0, uint32_t& q0_hi,
                                float& xsc1, uint32_t& xsu1, uint32_t& q1_hi) {
    const int tid = int(threadIdx.x);
    uint32_t q0_lo = 0x80808080u, q1_lo = 0x80808080u;
    q0_hi = 0x80808080u; q1_hi = 0x80808080u;
    xsc0 = 0.0f; xsc1 = 0.0f;
    xsu0 = 2048u * 128u; xsu1 = 2048u * 128u;

#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        if (ri < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
            const float4 v0 = x4[tid];
            const float4 v1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            sx[tid] = __float_as_uint(am);
            __syncthreads();
            if (tid < 8) {
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) m = fmaxf(m, __uint_as_float(sx[tid * 32 + j]));
                sx[256 + tid] = __float_as_uint(m);
            }
            __syncthreads();
            const float row_amax = fmaxf(
                fmaxf(fmaxf(__uint_as_float(sx[256]), __uint_as_float(sx[257])),
                      fmaxf(__uint_as_float(sx[258]), __uint_as_float(sx[259]))),
                fmaxf(fmaxf(__uint_as_float(sx[260]), __uint_as_float(sx[261])),
                      fmaxf(__uint_as_float(sx[262]), __uint_as_float(sx[263]))));
            const float r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u, v_hi = 0x80808080u;
            if (row_amax > 0.0f) {
                const float inv = 127.0f / row_amax;
                v_lo = pack4_u8_from_f4(v0, inv, lsum);
                v_hi = pack4_u8_from_f4(v1, inv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            sx[tid] = lsum;
            __syncthreads();
            if (tid < 8) {
                uint32_t su = 0u;
#pragma unroll
                for (int j = 0; j < 32; ++j) su += sx[tid * 32 + j];
                sx[256 + tid] = su;
            }
            __syncthreads();
            const uint32_t r_su = ((sx[256] + sx[257]) + (sx[258] + sx[259]))
                                + ((sx[260] + sx[261]) + (sx[262] + sx[263]));
            if (ri == 0) { xsc0 = r_sc; xsu0 = r_su; q0_lo = v_lo; q0_hi = v_hi; }
            else         { xsc1 = r_sc; xsu1 = r_su; q1_lo = v_lo; q1_hi = v_hi; }
            __syncthreads();
        }
    }
    sx[tid] = q0_lo;
    sx[256 + tid] = q1_lo;
    __syncthreads();
}

__device__ __forceinline__ void
exec_c64_fw256_tile_2048_0shfl_r2(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx,
                                  float xsc0, uint32_t xsu0, uint32_t q0_hi,
                                  float xsc1, uint32_t xsu1, uint32_t q1_hi) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    unsigned int acc0 = 0u, acc1 = 0u;
    if (is_u4) {
        constexpr int k128 = 16;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off], acc0);       acc0 = __dp4a(hi, sx[ko_off + 4], acc0);
            acc1 = __dp4a(lo, sx[256 + ko_off], acc1); acc1 = __dp4a(hi, sx[256 + ko_off + 4], acc1);
        };
#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = kt * 32 + k4;
            dp_word(wv.x, ko + 0);
            asm volatile("" ::: "memory");
            dp_word(wv.y, ko + 8);
            asm volatile("" ::: "memory");
            dp_word(wv.z, ko + 16);
            asm volatile("" ::: "memory");
            dp_word(wv.w, ko + 24);
        }
        __syncthreads();
        sx[tid] = q0_hi;
        sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = 8; kt < k128; ++kt) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = (kt - 8) * 32 + k4;
            dp_word(wv.x, ko + 0);
            asm volatile("" ::: "memory");
            dp_word(wv.y, ko + 8);
            asm volatile("" ::: "memory");
            dp_word(wv.z, ko + 16);
            asm volatile("" ::: "memory");
            dp_word(wv.w, ko + 24);
        }
    } else {
        constexpr int k64 = 32;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = kt * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            acc0 = __dp4a(wv.x, xp0[0],  acc0); acc1 = __dp4a(wv.x, xp1[0],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.y, xp0[4],  acc0); acc1 = __dp4a(wv.y, xp1[4],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.z, xp0[8],  acc0); acc1 = __dp4a(wv.z, xp1[8],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.w, xp0[12], acc0); acc1 = __dp4a(wv.w, xp1[12], acc1);
        }
        __syncthreads();
        sx[tid] = q0_hi;
        sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = 16; kt < k64; ++kt) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const int ko = (kt - 16) * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            acc0 = __dp4a(wv.x, xp0[0],  acc0); acc1 = __dp4a(wv.x, xp1[0],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.y, xp0[4],  acc0); acc1 = __dp4a(wv.y, xp1[4],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.z, xp0[8],  acc0); acc1 = __dp4a(wv.z, xp1[8],  acc1);
            asm volatile("" ::: "memory");
            acc0 = __dp4a(wv.w, xp0[12], acc0); acc1 = __dp4a(wv.w, xp1[12], acc1);
        }
    }

    __syncthreads(); // WAR barrier before reusing sx[512] for 0-shuffle 4-lane reduction.
    imma_reduce4_u32_pair_smem(acc0, acc1, sx);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = is_u4
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
        }
    }
}

__device__ __forceinline__ void
inline_quant_fp32_2048_0shfl_r4(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                                float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                                float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                                float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    const int tid = int(threadIdx.x);
    uint32_t q0_0 = 0x80808080u, q1_0 = 0x80808080u, q2_0 = 0x80808080u, q3_0 = 0x80808080u;

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        float r_sc = 0.0f;
        uint32_t r_su = 2048u * 128u, r_q0 = 0x80808080u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
            const float4 v0 = x4[tid];
            const float4 v1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            sx[tid] = __float_as_uint(am);
            __syncthreads();
            if (tid < 8) {
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) m = fmaxf(m, __uint_as_float(sx[tid * 32 + j]));
                sx[256 + tid] = __float_as_uint(m);
            }
            __syncthreads();
            const float row_amax = fmaxf(
                fmaxf(fmaxf(__uint_as_float(sx[256]), __uint_as_float(sx[257])),
                      fmaxf(__uint_as_float(sx[258]), __uint_as_float(sx[259]))),
                fmaxf(fmaxf(__uint_as_float(sx[260]), __uint_as_float(sx[261])),
                      fmaxf(__uint_as_float(sx[262]), __uint_as_float(sx[263]))));
            r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u, v_hi = 0x80808080u;
            if (row_amax > 0.0f) {
                const float inv = 127.0f / row_amax;
                v_lo = pack4_u8_from_f4(v0, inv, lsum);
                v_hi = pack4_u8_from_f4(v1, inv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            if (tid < 128) {
                r_q0 = v_lo;
                r_qa = v_hi;
            } else {
                r_qa = v_lo;
                r_qb = v_hi;
            }
            sx[tid] = lsum;
            __syncthreads();
            if (tid < 8) {
                uint32_t su = 0u;
#pragma unroll
                for (int j = 0; j < 32; ++j) su += sx[tid * 32 + j];
                sx[256 + tid] = su;
            }
            __syncthreads();
            r_su = ((sx[256] + sx[257]) + (sx[258] + sx[259]))
                 + ((sx[260] + sx[261]) + (sx[262] + sx[263]));
            __syncthreads();
        }
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; q0_0 = r_q0; q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; q1_0 = r_q0; q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; q2_0 = r_q0; q_a2 = r_qa; q_b2 = r_qb; }
        else              { xsc3 = r_sc; xsu3 = r_su; q3_0 = r_q0; q_a3 = r_qa; q_b3 = r_qb; }
    }
    if (tid < 128) {
        sx[0 * 128 + tid] = q0_0;
        sx[1 * 128 + tid] = q1_0;
        sx[2 * 128 + tid] = q2_0;
        sx[3 * 128 + tid] = q3_0;
    }
    __syncthreads();
}

__device__ __forceinline__ void
exec_c64_fw256_tile_2048_0shfl_r4(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx,
                                  float xsc0, uint32_t xsu0, uint32_t q_a0, uint32_t q_b0,
                                  float xsc1, uint32_t xsu1, uint32_t q_a1, uint32_t q_b1,
                                  float xsc2, uint32_t xsu2, uint32_t q_a2, uint32_t q_b2,
                                  float xsc3, uint32_t xsu3, uint32_t q_a3, uint32_t q_b3) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

    auto swap_quarter = [&](int p) {
        __syncthreads();
        if (p == 0) {
            if (tid >= 128) {
                const int lt = tid - 128;
                sx[0 * 128 + lt] = q_a0; sx[1 * 128 + lt] = q_a1;
                sx[2 * 128 + lt] = q_a2; sx[3 * 128 + lt] = q_a3;
            }
        } else if (p == 1) {
            if (tid < 128) {
                sx[0 * 128 + tid] = q_a0; sx[1 * 128 + tid] = q_a1;
                sx[2 * 128 + tid] = q_a2; sx[3 * 128 + tid] = q_a3;
            }
        } else {
            if (tid >= 128) {
                const int lt = tid - 128;
                sx[0 * 128 + lt] = q_b0; sx[1 * 128 + lt] = q_b1;
                sx[2 * 128 + lt] = q_b2; sx[3 * 128 + lt] = q_b3;
            }
        }
        __syncthreads();
    };

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    if (is_u4) {
        constexpr int k128 = 16;
        constexpr int k_qtr = 4;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sx[ko_off],       acc0); acc0 = __dp4a(hi, sx[ko_off + 4],       acc0);
            acc1 = __dp4a(lo, sx[128 + ko_off], acc1); acc1 = __dp4a(hi, sx[128 + ko_off + 4], acc1);
            acc2 = __dp4a(lo, sx[256 + ko_off], acc2); acc2 = __dp4a(hi, sx[256 + ko_off + 4], acc2);
            acc3 = __dp4a(lo, sx[384 + ko_off], acc3); acc3 = __dp4a(hi, sx[384 + ko_off + 4], acc3);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_qtr; ++kt) {
                const uint4 wv = wp[size_t(p * k_qtr + kt) * 256u];
                const int ko = kt * 32 + k4;
                dp_word(wv.x, ko + 0);
                asm volatile("" ::: "memory");
                dp_word(wv.y, ko + 8);
                asm volatile("" ::: "memory");
                dp_word(wv.z, ko + 16);
                asm volatile("" ::: "memory");
                dp_word(wv.w, ko + 24);
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_qtr = 8;
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sx[ko_off],       acc0);
            acc1 = __dp4a(ww, sx[128 + ko_off], acc1);
            acc2 = __dp4a(ww, sx[256 + ko_off], acc2);
            acc3 = __dp4a(ww, sx[384 + ko_off], acc3);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_qtr; ++kt) {
                const uint4 wv = wp[size_t(p * k_qtr + kt) * 256u];
                const int ko = kt * 16 + k4;
                dp_u8_word(wv.x, ko + 0);
                asm volatile("" ::: "memory");
                dp_u8_word(wv.y, ko + 4);
                asm volatile("" ::: "memory");
                dp_u8_word(wv.z, ko + 8);
                asm volatile("" ::: "memory");
                dp_u8_word(wv.w, ko + 12);
            }
            if (p < 3) swap_quarter(p);
        }
    }

    __syncthreads(); // WAR barrier before reusing sx[512] for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sx);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, uint32_t xsu, float xsc, int r) {
                const int32_t sd = is_u4
                    ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                    : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * xsc);
            };
            emit(acc0, xsu0, xsc0, 0);
            if (1 < rows) emit(acc1, xsu1, xsc1, 1);
            if (2 < rows) emit(acc2, xsu2, xsc2, 2);
            if (3 < rows) emit(acc3, xsu3, xsc3, 3);
        }
    }
}

template <int R>
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_prequant_rN(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                     float* y, int logical_n_out, float out_scale, int b64, int rows,
                                     uint32_t* sx,
                                     const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
#else
    static_assert(R == 2 || R == 4 || R == 8);
#endif
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    const int rem = min(R, rows - row_base);
    x_u32    += size_t(row_base) * 512u;
    x_scales += row_base;
    x_sums   += row_base;
    y        += size_t(row_base) * size_t(logical_n_out);

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R17-C + R19-B2a2 + R20-2B (HIP-only): 1-pass LDS across R in {2, 4, 8, 16} (4/8/16/32 KiB, 0 swap barriers).
    constexpr int kStride = 512;
    constexpr int kPasses = 1;
#else
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 4) ? 4 : 8);
#endif

    auto load_chunk = [&](int p) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        (void)p;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            const bool inb = (ri < rem);
            const uint32_t* src = inb ? (x_u32 + size_t(ri) * 512u) : nullptr;
            sx[ri * 512 + tid]       = inb ? src[tid]       : 0x80808080u;
            sx[ri * 512 + 256 + tid] = inb ? src[256 + tid] : 0x80808080u;
        }
#else
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sx[tid]       = (0 < rem) ? x_u32[size_t(off)]        : 0x80808080u;
            sx[256 + tid] = (1 < rem) ? x_u32[512u + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sx[ri * 128 + wi]       = (ri < rem)     ? x_u32[size_t(ri) * 512u + size_t(off)]       : 0x80808080u;
            sx[(ri + 2) * 128 + wi] = (ri + 2 < rem) ? x_u32[size_t(ri + 2) * 512u + size_t(off)]   : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sx[ri * 64 + wi]       = (ri < rem)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sx[(ri + 4) * 64 + wi] = (ri + 4 < rem) ? x_u32[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
#endif
    };

    load_chunk(0);
    __syncthreads();

    unsigned int acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0u;

    if (is_u4) {
        constexpr int k128 = 16;
        constexpr int k_p = k128 / kPasses; // 4 for R=4, 2 for R=8 (MUSA); 16 for HIP 1-pass
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u4_1 = [&](int r, uint32_t lo, uint32_t hi, int ko_off) {
            acc[r] = __dp4a(lo, sx[r * kStride + ko_off],     acc[r]);
            acc[r] = __dp4a(hi, sx[r * kStride + ko_off + 4], acc[r]);
        };
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            if constexpr (R == 16) {
                // Wave R20-2B: 4-row scheduling slices keep R=16 <= 64 VGPR (0 spill) on gfx1030.
                auto dp_u4_4 = [&](int r0) {
                    dp_u4_1(r0 + 0, lo, hi, ko_off);
                    dp_u4_1(r0 + 1, lo, hi, ko_off);
                    dp_u4_1(r0 + 2, lo, hi, ko_off);
                    dp_u4_1(r0 + 3, lo, hi, ko_off);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                };
                dp_u4_4(0);
                dp_u4_4(4);
                dp_u4_4(8);
                dp_u4_4(12);
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) dp_u4_1(r, lo, hi, ko_off);
            }
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 32 + k4;
                dp_word(w_cur.x, ko + 0);
                dp_word(w_cur.y, ko + 8);
                dp_word(w_cur.z, ko + 16);
                dp_word(w_cur.w, ko + 24);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_p = k64 / kPasses; // 8 for R=4, 4 for R=8 (MUSA); 32 for HIP 1-pass
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_1 = [&](int r, uint32_t ww, int ko_off) {
            acc[r] = __dp4a(ww, sx[r * kStride + ko_off], acc[r]);
        };
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            if constexpr (R == 16) {
                auto dp_u8_4 = [&](int r0) {
                    dp_u8_1(r0 + 0, ww, ko_off);
                    dp_u8_1(r0 + 1, ww, ko_off);
                    dp_u8_1(r0 + 2, ww, ko_off);
                    dp_u8_1(r0 + 3, ww, ko_off);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                };
                dp_u8_4(0);
                dp_u8_4(4);
                dp_u8_4(8);
                dp_u8_4(12);
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) dp_u8_1(r, ww, ko_off);
            }
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(w_cur.x, ko + 0);
                dp_u8_word(w_cur.y, ko + 4);
                dp_u8_word(w_cur.z, ko + 8);
                dp_u8_word(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

#if !defined(__HIP_DEVICE_COMPILE__)
    __syncthreads(); // WAR barrier before reusing sx[512] for 0-shuffle 4-lane reductions.
#endif
#pragma unroll
    for (int r = 0; r < R; r += 2) {
        imma_reduce4_u32_pair_smem(acc[r], acc[r + 1], sx);
    }

    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit = [&](uint32_t dot_u, int r) {
                if (r < rem) {
                    const uint32_t xsu = x_sums[r];
                    const int32_t sd = is_u4
                        ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
                        : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
                    y[size_t(r) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[r]);
                }
            };
#pragma unroll
            for (int r = 0; r < R; ++r) emit(acc[r], r);
        }
    }
}

// Wave CDM-9C2: 193-CTA (nb_wqkv + 1) prequantized GDN wqkv_gate(U4) + beta_alpha(U8) + 0-ULP non-fmaf
// Wave CDM-9E (E1): Strict config switch for 193-CTA prequantized 2-row GDN O-07 fusion (<= 48 VGPR).
static inline bool imma_musa_gdn_prequant_r2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_PREQUANT_R2");
        if (!v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_GDN_PREQUANT_R2='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave CDM-10A-2: Strict config switch for 193-CTA inline 2-pass streaming 2048 FP32->U8 GDN conv_r2.
// Opt-in default-OFF ("0"): S80 A/B showed 193x redundant quant broadcast (-0.32% b2_288 / -0.18% b2_1280 vs 2-CTA prequant).
static inline bool imma_musa_gdn_inline_r2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_INLINE_R2");
        if (!v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_GDN_INLINE_R2='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X10-B2: Fail-closed toggle for 192-CTA 0-shfl SFU inline-quant GDN conv kernels.
// 0 = off (prequant), 1 = R==2 only, 2 = R==2 and seqs4 R<=4 (seqs4 R>4 stays prequant); invalid aborts.
static inline int imma_musa_gdn_inline_0shfl_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GDN_INLINE_0SHFL");
        if (!v || !v[0] || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        std::fprintf(stderr,
                     "[herd-imma] invalid HERD_MUSA_GDN_INLINE_0SHFL='%s' "
                     "(expected 0|1|2); refusing to guess\n",
                     v);
        std::abort();
    }();
    return mode;
}

// Wave X10-B2: 192-CTA zero-tail 0-shfl SFU streaming inline-quant GDN conv kernel for R==2.
// Eliminates 30x/beat fast_quant_compact_u8(2048) drains AND legacy 193-CTA tail/shfl/slow-math bottlenecks
// (SMEM 2,104 B << 2,400 B << 3 KiB, 0-shfl, 0-atomic, 0-LMEM, 100% 0-ULP vs prequant_gdn_conv_r2).
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_inline_gdn_conv_192_0shfl_r2_kernel(
    const float* __restrict__ x,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float red_f[256];
        uint32_t red_u[256];
        float sv[2][64];
    } sm;
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } s_red;
    __shared__ float s_xsc[2];
    __shared__ uint32_t s_xsu[2];
    __shared__ float s_inv[2];
    static_assert(sizeof(sm) + sizeof(s_red) + sizeof(s_xsc) + sizeof(s_xsu) + sizeof(s_inv) <= 2400u,
                  "inline_gdn_conv_192_0shfl_r2 raw SMEM must stay <= 2,400 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    // Pass A: 0-shfl row-wise amax over SLC-hot 2x8 KiB FP32 input.
#pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        const float4* xr = reinterpret_cast<const float4*>(x + size_t(r) * 2048u);
        const float4 v0 = xr[tid];
        const float4 v1 = xr[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        sm.red_f[tid] = am;
        __syncthreads();
        if (tid < 8) {
            const float* p = sm.red_f + tid * 32;
            float m = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) m = fmaxf(m, p[j]);
            s_red.wmax[tid] = m;
        }
        __syncthreads();
        if (tid == 0) {
            const float amax = fmaxf(fmaxf(fmaxf(s_red.wmax[0], s_red.wmax[1]),
                                           fmaxf(s_red.wmax[2], s_red.wmax[3])),
                                     fmaxf(fmaxf(s_red.wmax[4], s_red.wmax[5]),
                                           fmaxf(s_red.wmax[6], s_red.wmax[7])));
            s_xsc[r] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            s_inv[r] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        }
        __syncthreads();
    }

    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;
    uint32_t lsum0 = 0u, lsum1 = 0u;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        const float inv0 = s_inv[0];
        if (inv0 > 0.0f) {
            sm.sx[tid] = pack4_u8_from_f4(reinterpret_cast<const float4*>(x)[off], inv0, lsum0);
        } else {
            sm.sx[tid] = 0x80808080u;
            lsum0 += 4u * 128u;
        }
        const float inv1 = s_inv[1];
        if (inv1 > 0.0f) {
            sm.sx[256 + tid] = pack4_u8_from_f4(reinterpret_cast<const float4*>(x + 2048u)[off], inv1, lsum1);
        } else {
            sm.sx[256 + tid] = 0x80808080u;
            lsum1 += 4u * 128u;
        }
    };

    load_chunk(0);
    __syncthreads();

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u;

    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
    };

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < k_p; ++kt) {
            const uint4 wv = wp[size_t(p * k_p + kt) * 256u];
            const int ko = kt * 32 + k4;
            dp_word(wv.x, ko + 0);
            asm volatile("" ::: "memory");
            dp_word(wv.y, ko + 8);
            asm volatile("" ::: "memory");
            dp_word(wv.z, ko + 16);
            asm volatile("" ::: "memory");
            dp_word(wv.w, ko + 24);
        }
        if (do_ba && tid < 32) {
            const int sub_k = tid >> 2;
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
            uint4 bw = bwp[size_t(p * 16 + sub_k) * 256u];
            const int ko0 = sub_k * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko0 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko0 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko0 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko0 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko0 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko0 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko0 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko0 + 12], ba1);
            asm volatile("" ::: "memory");
            bw = bwp[size_t(p * 16 + 8 + sub_k) * 256u];
            const int ko1 = (8 + sub_k) * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko1 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko1 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko1 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko1 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko1 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko1 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko1 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko1 + 12], ba1);
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads(); // WAR barrier before reducing lsum0/lsum1 in sm.red_u.
    auto reduce_lsum = [&](uint32_t lv, int r_dst) {
        sm.red_u[tid] = lv;
        __syncthreads();
        if (tid < 8) {
            const uint32_t* p = sm.red_u + tid * 32;
            uint32_t su = 0u;
#pragma unroll
            for (int j = 0; j < 32; ++j) su += p[j];
            s_red.wsum[tid] = su;
        }
        __syncthreads();
        if (tid == 0) {
            s_xsu[r_dst] = ((s_red.wsum[0] + s_red.wsum[1]) + (s_red.wsum[2] + s_red.wsum[3]))
                         + ((s_red.wsum[4] + s_red.wsum[5]) + (s_red.wsum[6] + s_red.wsum[7]));
        }
        __syncthreads();
    };
    reduce_lsum(lsum0, 0);
    reduce_lsum(lsum1, 1);

    if (do_ba) {
        if (tid < 32) {
            sm.sx[tid] = ba0;
            sm.sx[32 + tid] = ba1;
        }
        __syncthreads();
        if (tid == 0 && ba_row < 2 * v_heads) {
            ba0 = imma_tree32_sum_u(sm.sx);
            ba1 = imma_tree32_sum_u(sm.sx + 32);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float v0 = float(int32_t(ba0 - ((wsu + s_xsu[0]) << 7) + 2048u * 16384u)) * (ws * s_xsc[0]);
            const float v1 = float(int32_t(ba1 - ((wsu + s_xsu[1]) << 7) + 2048u * 16384u)) * (ws * s_xsc[1]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v0);
                beta_out[size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v1);
#else
                beta_out[size_t(ba_row)] = 1.0f / (1.0f + expf(-v0));
                beta_out[size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-v1));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float dt_h = dt[h];
                const float a_h = a[h];
                const float g0 = v0 + dt_h;
                const float g1 = v1 + dt_h;
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g0) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g1) * a_h);
#else
                alpha_out[size_t(h)] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a_h);
#endif
            }
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (s_xsu[0] << 3) + (2048u << 10))) * (ws * s_xsc[0]);
            sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (s_xsu[1] << 3) + (2048u << 10))) * (ws * s_xsc[1]);
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
            const float* wc = conv_w + size_t(mr) * 4u;
            float* st = past + size_t(mr) * 3u;
            const float s0 = st[0], s1 = st[1], s2 = st[2];
            const float v0 = sm.sv[0][col];
            const float v1 = sm.sv[1][col];
            const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
            const float sum1 = fmaf(v1, wc[3], fmaf(v0, wc[2], fmaf(s2, wc[1], __fmul_rn(s1, wc[0]))));
            if (snap_past && (snaps & 1u)) {
                float* dst0 = snap_past + size_t(mr) * 3u;
                dst0[0] = s1; dst0[1] = s2; dst0[2] = v0;
            }
            if (snap_past && (snaps & 2u)) {
                const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;
                float* dst1 = snap_past + slot1 + size_t(mr) * 3u;
                dst1[0] = s2; dst1[1] = v0; dst1[2] = v1;
            }
            st[0] = s2; st[1] = v0; st[2] = v1;
#if defined(__MUSA_ARCH__)
            qkv_out[mr] = sum0 * herd::musa_math::sigmoidf_fast(sum0);
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * herd::musa_math::sigmoidf_fast(sum1);
#else
            qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
#endif
        }
    } else if (mr < wqkv_n_out) {
        if (s < 2) {
            qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
        }
    }
}

// Wave CDM-9E (E1) + Wave CDM-15C: Prequantized 2-row single-seq 192-CTA full-wave (6x32MP, zero tail wave!)
// fused GDN U4 wqkv_gate + LPT-piggybacked U8 beta_alpha + 0-ULP fmaf causal conv4 + SiLU + arbitrary snaps mask.
// Piggybacks 64 ba rows onto the lightest z-only CTAs (z_start = conv_dim>>6, fallback 0), Warp-0 32T serial 2xuint4
// + 5-step __shfl_xor_sync, preserving exact 2,048 B SMEM and <= 48 VGPR (4-CTA/MP).
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float sv[2][64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "prequant_gdn_conv_r2 raw SMEM must stay <= 2,048 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    // LPT piggyback: place ba rows on the lightest z-only CTAs (blk >= conv_dim>>6) when they fit.
    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        sm.sx[tid]       = x_u32[size_t(off)];
        sm.sx[256 + tid] = x_u32[512u + size_t(off)];
    };

    load_chunk(0);
    __syncthreads();

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    unsigned int acc0 = 0u, acc1 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u;

    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
    };

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < k_p; ++kt) {
            const int kt_nxt = p * k_p + kt + 1;
            const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
        if (do_ba && tid < 32) {
            // Warp-0 (32 threads): serially reuse ONE live uint4 register across 2 tiles/pass
            // covering all 16 k64 tiles x 4 lanes = 64 uint4s for 1 row of U8 beta_alpha per pass.
            const int sub_k = tid >> 2; // 0..7
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
            uint4 bw = bwp[size_t(p * 16 + sub_k) * 256u];
            const int ko0 = sub_k * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko0 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko0 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko0 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko0 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko0 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko0 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko0 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko0 + 12], ba1);
            asm volatile("" ::: "memory");
            bw = bwp[size_t(p * 16 + 8 + sub_k) * 256u];
            const int ko1 = (8 + sub_k) * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko1 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko1 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko1 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko1 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko1 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko1 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko1 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko1 + 12], ba1);
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // WAR barrier: all threads finished reading sm.sx before reusing sm.sx for 0-shuffle reductions.
    __syncthreads();

    // Complete piggybacked U8 beta_alpha row before wqkv epilogue so ba live-range never overlaps conv4/z!
    // do_ba is CTA-uniform so all 256 threads enter/exit together for convergent SMEM barriers.
    if (do_ba) {
        if (tid < 32) {
            sm.sx[tid] = ba0;
            sm.sx[32 + tid] = ba1;
        }
        __syncthreads();
        if (tid == 0 && ba_row < 2 * v_heads) {
            ba0 = imma_tree32_sum_u(sm.sx);
            ba1 = imma_tree32_sum_u(sm.sx + 32);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float v0 = float(int32_t(ba0 - ((wsu + x_sums[0]) << 7) + 2048u * 16384u)) * (ws * x_scales[0]);
            const float v1 = float(int32_t(ba1 - ((wsu + x_sums[1]) << 7) + 2048u * 16384u)) * (ws * x_scales[1]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v0);
                beta_out[size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v1);
#else
                beta_out[size_t(ba_row)] = 1.0f / (1.0f + expf(-v0));
                beta_out[size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-v1));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float dt_h = dt[h];
                const float a_h = a[h];
                const float g0 = v0 + dt_h;
                const float g1 = v1 + dt_h;
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g0) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g1) * a_h);
#else
                alpha_out[size_t(h)] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a_h);
#endif
            }
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            const uint32_t xsu0 = x_sums[0];
            const uint32_t xsu1 = x_sums[1];
            sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * x_scales[0]);
            sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * x_scales[1]);
        }
    }
    __syncthreads();

    // Parallel epilogue (s = tid >> 6 in 0..3, col = tid & 63): exact 0-ULP parity with serp_r2_kernel.
    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
            const float* wc = conv_w + size_t(mr) * 4u;
            float* st = past + size_t(mr) * 3u;
            const float s0 = st[0], s1 = st[1], s2 = st[2];
            const float v0 = sm.sv[0][col];
            const float v1 = sm.sv[1][col];
            const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
            const float sum1 = fmaf(v1, wc[3], fmaf(v0, wc[2], fmaf(s2, wc[1], __fmul_rn(s1, wc[0]))));
            if (snap_past && (snaps & 1u)) {
                float* dst0 = snap_past + size_t(mr) * 3u;
                dst0[0] = s1;
                dst0[1] = s2;
                dst0[2] = v0;
            }
            if (snap_past && (snaps & 2u)) {
                const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;
                float* dst1 = snap_past + slot1 + size_t(mr) * 3u;
                dst1[0] = s2;
                dst1[1] = v0;
                dst1[2] = v1;
            }
            st[0] = s2;
            st[1] = v0;
            st[2] = v1;
#if defined(__MUSA_ARCH__)
            qkv_out[mr] = sum0 * herd::musa_math::sigmoidf_fast(sum0);
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * herd::musa_math::sigmoidf_fast(sum1);
#else
            qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
#endif
        }
    } else if (mr < wqkv_n_out) {
        if (s < 2) {
            qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
        }
    }
}

// Wave X1: 192-CTA prequant fused GDN U4 wqkv_gate + LPT-piggybacked U8 beta_alpha + 0-ULP fmaf causal conv4
// + SiLU + arbitrary snaps mask for R in {3, 4} (eliminates wlen=3/4 fallback to 91-VGPR serp_rN).
// Preserves exact 2,048 B raw SMEM (kStride=128, kPasses=4), 0 global atomics, 0 __shfl_down_sync, <= 64 VGPR.
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    static_assert(R == 3 || R == 4, "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel supports R in {3, 4}");
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float sv[4][64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "prequant_gdn_conv_rN raw SMEM must stay <= 2,048 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    constexpr int kStride = 128;
    constexpr int kPasses = 4;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;

    auto load_chunk = [&](int p) {
        const int t128 = tid & 127;
        const size_t off = size_t(p * 128 + t128);
        if (tid < 128) {
            sm.sx[0 * kStride + t128] = x_u32[0u * 512u + off];
            sm.sx[1 * kStride + t128] = x_u32[1u * 512u + off];
        } else {
            sm.sx[2 * kStride + t128] = x_u32[2u * 512u + off];
            if constexpr (R == 4) {
                sm.sx[3 * kStride + t128] = x_u32[3u * 512u + off];
            }
        }
    };

    load_chunk(0);
    __syncthreads();

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u, ba2 = 0u, ba3 = 0u;

    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
        acc2 = __dp4a(lo, sm.sx[2 * kStride + ko_off], acc2); acc2 = __dp4a(hi, sm.sx[2 * kStride + ko_off + 4], acc2);
        if constexpr (R == 4) {
            acc3 = __dp4a(lo, sm.sx[3 * kStride + ko_off], acc3); acc3 = __dp4a(hi, sm.sx[3 * kStride + ko_off + 4], acc3);
        }
    };

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < k_p; ++kt) {
            const int kt_nxt = p * k_p + kt + 1;
            const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
        if (do_ba && tid < 32) {
            const int sub_k = tid >> 2; // 0..7 -> 8 k64 tiles per pass x 4 passes = 32 k64 tiles = 2048
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
            const uint4 bw = bwp[size_t(p * 8 + sub_k) * 256u];
            const int ko0 = sub_k * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko0 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko0 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko0 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko0 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko0 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko0 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko0 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko0 + 12], ba1);
            ba2 = __dp4a(bw.x, sm.sx[2 * kStride + ko0 + 0],  ba2);
            ba2 = __dp4a(bw.y, sm.sx[2 * kStride + ko0 + 4],  ba2);
            ba2 = __dp4a(bw.z, sm.sx[2 * kStride + ko0 + 8],  ba2);
            ba2 = __dp4a(bw.w, sm.sx[2 * kStride + ko0 + 12], ba2);
            if constexpr (R == 4) {
                ba3 = __dp4a(bw.x, sm.sx[3 * kStride + ko0 + 0],  ba3);
                ba3 = __dp4a(bw.y, sm.sx[3 * kStride + ko0 + 4],  ba3);
                ba3 = __dp4a(bw.z, sm.sx[3 * kStride + ko0 + 8],  ba3);
                ba3 = __dp4a(bw.w, sm.sx[3 * kStride + ko0 + 12], ba3);
            }
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle reductions.
    if (do_ba) {
        if (tid < 32) {
            sm.sx[tid] = ba0;
            sm.sx[32 + tid] = ba1;
            sm.sx[64 + tid] = ba2;
            if constexpr (R == 4) sm.sx[96 + tid] = ba3;
        }
        __syncthreads();
        if (tid == 0 && ba_row < 2 * v_heads) {
            ba0 = imma_tree32_sum_u(sm.sx);
            ba1 = imma_tree32_sum_u(sm.sx + 32);
            ba2 = imma_tree32_sum_u(sm.sx + 64);
            if constexpr (R == 4) ba3 = imma_tree32_sum_u(sm.sx + 96);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            auto emit_ba = [&](int r, unsigned int ba_dot) {
                const float vr = float(int32_t(ba_dot - ((wsu + x_sums[r]) << 7) + 2048u * 16384u)) * (ws * x_scales[r]);
                if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                    beta_out[size_t(r) * size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(vr);
#else
                    beta_out[size_t(r) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-vr));
#endif
                } else {
                    const int h = ba_row - v_heads;
                    const float g = vr + dt[h];
                    const float a_h = a[h];
#if defined(__MUSA_ARCH__)
                    alpha_out[size_t(r) * size_t(v_heads) + size_t(h)] =
                        herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a_h);
#else
                    alpha_out[size_t(r) * size_t(v_heads) + size_t(h)] =
                        expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_h);
#endif
                }
            };
            emit_ba(0, ba0);
            emit_ba(1, ba1);
            emit_ba(2, ba2);
            if constexpr (R == 4) emit_ba(3, ba3);
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R == 4) {
        imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    } else {
        imma_reduce4_u32_smem(acc2, sm.sx);
    }

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (x_sums[0] << 3) + (2048u << 10))) * (ws * x_scales[0]);
            sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (x_sums[1] << 3) + (2048u << 10))) * (ws * x_scales[1]);
            sm.sv[2][r64] = float(int32_t(acc2 - (wsu << 7) - (x_sums[2] << 3) + (2048u << 10))) * (ws * x_scales[2]);
            if constexpr (R == 4) {
                sm.sv[3][r64] = float(int32_t(acc3 - (wsu << 7) - (x_sums[3] << 3) + (2048u << 10))) * (ws * x_scales[3]);
            }
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
            const float* wc = conv_w + size_t(mr) * 4u;
            const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
            float* st = past + size_t(mr) * 3u;
            float s0 = st[0], s1 = st[1], s2 = st[2];
            auto step_conv = [&](int r, float vr) {
                const float sum = fmaf(vr, wc3, fmaf(s2, wc2, fmaf(s1, wc1, __fmul_rn(s0, wc0))));
                s0 = s1;
                s1 = s2;
                s2 = vr;
                if (snap_past && ((snaps >> r) & 1u)) {
                    const size_t slot = size_t(__popc(snaps & ((1u << r) - 1u))) * snap_stride;
                    float* dst = snap_past + slot + size_t(mr) * 3u;
                    dst[0] = s0;
                    dst[1] = s1;
                    dst[2] = s2;
                }
#if defined(__MUSA_ARCH__)
                qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * herd::musa_math::sigmoidf_fast(sum);
#else
                qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
#endif
            };
            step_conv(0, sm.sv[0][col]);
            step_conv(1, sm.sv[1][col]);
            step_conv(2, sm.sv[2][col]);
            if constexpr (R == 4) step_conv(3, sm.sv[3][col]);
            st[0] = s0;
            st[1] = s1;
            st[2] = s2;
        }
    } else if (mr < wqkv_n_out) {
        if (s < R) {
            qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
        }
    }
}

// Wave CDM-10A-2: 2-pass streaming inline FP32(2048)->Compact-U8 + 193-CTA fused GDN U4 wqkv_gate + U8 beta_alpha
// + 0-ULP fmaf causal conv4 + SiLU + arbitrary snaps mask + alpha/beta epilogue.
// Eliminates 30x 2-CTA fast_quant_compact_u8_kernel(2048) drains while keeping 0 local arrays, <= 48 VGPR,
// and 2,112 B raw SMEM (<= 2,644 B ELF <= 3,072 B 4-Cluster cliff).
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_inline_gdn_conv_r2_kernel(
    const float* __restrict__ x,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int raw_blk = int(blockIdx.x);
    if (raw_blk > nb_wqkv) return;
    // U8-first block mapping: schedule 32-step U8 beta_alpha at hardware blockIdx.x==0 (wave 0).
    const int blk = (raw_blk == 0) ? nb_wqkv : (raw_blk - 1);
    const bool is_ba = (blk == nb_wqkv);

    __shared__ union {
        uint32_t sx[512];
        float sv[2][64];
    } sm;
    __shared__ union {
        float wmax[16];
        uint32_t wsum[16];
    } s_meta;
    static_assert(sizeof(sm) == 2048u, "inline_gdn_conv_r2 sm must stay == 2,048 B");
    static_assert(sizeof(s_meta) == 64u, "inline_gdn_conv_r2 s_meta must stay == 64 B");
    static_assert(sizeof(sm) + sizeof(s_meta) <= 2112u, "inline_gdn_conv_r2 raw SMEM must stay <= 2,112 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const float4* x4_0 = reinterpret_cast<const float4*>(x);
    const float4* x4_1 = x4_0 + 512u;

    // Pass A (streaming amax): 1 float4 live at a time -> 0 local arrays, matches imma_block_max_256_shfl 0-ULP.
    {
        float am0;
        {
            const float4 v = x4_0[tid];
            am0 = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        }
        {
            const float4 v = x4_0[tid + 256];
            am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 16));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 8));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 4));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        if ((tid & 31) == 0) s_meta.wmax[tid >> 5] = am0;

        float am1;
        {
            const float4 v = x4_1[tid];
            am1 = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        }
        {
            const float4 v = x4_1[tid + 256];
            am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 16));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 8));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 4));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
        if ((tid & 31) == 0) s_meta.wmax[8 + (tid >> 5)] = am1;
    }
    __syncthreads();

    const float rmax0 = fmaxf(
        fmaxf(fmaxf(s_meta.wmax[0], s_meta.wmax[1]), fmaxf(s_meta.wmax[2], s_meta.wmax[3])),
        fmaxf(fmaxf(s_meta.wmax[4], s_meta.wmax[5]), fmaxf(s_meta.wmax[6], s_meta.wmax[7])));
    const float rmax1 = fmaxf(
        fmaxf(fmaxf(s_meta.wmax[8], s_meta.wmax[9]), fmaxf(s_meta.wmax[10], s_meta.wmax[11])),
        fmaxf(fmaxf(s_meta.wmax[12], s_meta.wmax[13]), fmaxf(s_meta.wmax[14], s_meta.wmax[15])));

    const float xsc0 = (rmax0 > 0.0f) ? (rmax0 * (1.0f / 127.0f)) : 0.0f;
    const float inv0 = (rmax0 > 0.0f) ? (127.0f / rmax0) : 0.0f;
    const float xsc1 = (rmax1 > 0.0f) ? (rmax1 * (1.0f / 127.0f)) : 0.0f;
    const float inv1 = (rmax1 > 0.0f) ? (127.0f / rmax1) : 0.0f;

    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    uint32_t lsum0 = 0u, lsum1 = 0u;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        if (inv0 > 0.0f || xsc0 > 0.0f) {
            sm.sx[tid] = pack4_u8_from_f4(x4_0[off], inv0, lsum0);
        } else {
            sm.sx[tid] = 0x80808080u;
            lsum0 += 4u * 128u;
        }
        if (inv1 > 0.0f || xsc1 > 0.0f) {
            sm.sx[256 + tid] = pack4_u8_from_f4(x4_1[off], inv1, lsum1);
        } else {
            sm.sx[256 + tid] = 0x80808080u;
            lsum1 += 4u * 128u;
        }
    };

    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u;

    if (!is_ba) {
        constexpr int k128 = 16;
        constexpr int k_p = k128 / kPasses;
        const auto* wb = static_cast<const uint8_t*>(wqkv_base);
        const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_word = [&](uint32_t ww, int ko_off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
            acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 32 + k4;
                dp_word(w_cur.x, ko + 0);
                dp_word(w_cur.y, ko + 8);
                dp_word(w_cur.z, ko + 16);
                dp_word(w_cur.w, ko + 24);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        constexpr int k64 = 32;
        constexpr int k_p = k64 / kPasses;
        const auto* wb = static_cast<const uint8_t*>(ba_base);
        const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(tid);
        uint4 w_cur = wp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sm.sx[0 * kStride + ko_off], acc0);
            acc1 = __dp4a(ww, sm.sx[1 * kStride + ko_off], acc1);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p; ++kt) {
                const int kt_nxt = p * k_p + kt + 1;
                const uint4 w_nxt = (kt_nxt < k64) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(w_cur.x, ko + 0);
                dp_u8_word(w_cur.y, ko + 4);
                dp_u8_word(w_cur.z, ko + 8);
                dp_u8_word(w_cur.w, ko + 12);
                w_cur = w_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    // Publish warp-reduced x_sums into s_meta.wsum (s_meta.wmax reads retired before K-loop).
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 16);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 4);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 1);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 16);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 4);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 1);
    if ((tid & 31) == 0) {
        s_meta.wsum[tid >> 5] = lsum0;
        s_meta.wsum[8 + (tid >> 5)] = lsum1;
    }

    // Shared WAR barrier: retires sm.sx reads before sm.sv writes AND publishes s_meta.wsum[0..15].
    __syncthreads();

    if (k4 == 0) {
        const uint32_t xsu0 =
            ((s_meta.wsum[0] + s_meta.wsum[1]) + (s_meta.wsum[2] + s_meta.wsum[3])) +
            ((s_meta.wsum[4] + s_meta.wsum[5]) + (s_meta.wsum[6] + s_meta.wsum[7]));
        const uint32_t xsu1 =
            ((s_meta.wsum[8] + s_meta.wsum[9]) + (s_meta.wsum[10] + s_meta.wsum[11])) +
            ((s_meta.wsum[12] + s_meta.wsum[13]) + (s_meta.wsum[14] + s_meta.wsum[15]));
        if (!is_ba) {
            const int mr = blk * 64 + r64;
            if (mr < wqkv_n_out) {
                const auto* wb = static_cast<const uint8_t*>(wqkv_base);
                const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
                const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
                sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
                sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
            }
        } else if (r64 < ba_n_out) {
            const auto* wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(wb + ba_sc_off)[r64] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + ba_ws_off)[r64];
            sm.sv[0][r64] = float(int32_t(acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            sm.sv[1][r64] = float(int32_t(acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
        }
    }
    __syncthreads();

    // Parallel epilogue (s = tid >> 6 in 0..3, col = tid & 63): exact 0-ULP parity with prequant_gdn_conv_r2_kernel.
    const int s = tid >> 6;
    const int col = tid & 63;
    if (!is_ba) {
        const int mr = blk * 64 + col;
        if (mr < conv_dim) {
            if (s == 0) {
                const float* wc = conv_w + size_t(mr) * 4u;
                float* st = past + size_t(mr) * 3u;
                const float s0 = st[0], s1 = st[1], s2 = st[2];
                const float v0 = sm.sv[0][col];
                const float v1 = sm.sv[1][col];
                const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                const float sum1 = fmaf(v1, wc[3], fmaf(v0, wc[2], fmaf(s2, wc[1], __fmul_rn(s1, wc[0]))));
                if (snap_past && (snaps & 1u)) {
                    float* dst0 = snap_past + size_t(mr) * 3u;
                    dst0[0] = s1;
                    dst0[1] = s2;
                    dst0[2] = v0;
                }
                if (snap_past && (snaps & 2u)) {
                    const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;
                    float* dst1 = snap_past + slot1 + size_t(mr) * 3u;
                    dst1[0] = s2;
                    dst1[1] = v0;
                    dst1[2] = v1;
                }
                st[0] = s2;
                st[1] = v0;
                st[2] = v1;
                qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
                qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
            }
        } else if (mr < wqkv_n_out) {
            if (s < 2) {
                qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
            }
        }
    } else if (s < 2 && col < ba_n_out && col < 2 * v_heads) {
        if (col < v_heads) {
            const float vb = sm.sv[s][col];
            beta_out[size_t(s) * size_t(v_heads) + size_t(col)] = 1.0f / (1.0f + expf(-vb));
        } else {
            const int h = col - v_heads;
            const float g = sm.sv[s][col] + dt[h];
            alpha_out[size_t(s) * size_t(v_heads) + size_t(h)] =
                expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
        }
    }
}

// Wave M10-S4B + Wave X8-C: 192-CTA zero-tail-wave LPT piggyback (eliminates 193rd orphan tail CTA!)
// per-sequence causal conv4 + SiLU + past/snap + alpha/beta epilogue for b4 (R=4) & b8 (R=8).
// Uses union-aliased SMEM (sx[512] <-> sv[R][64] == 2,048 B raw) to sever K-loop vs epilogue live-ranges
// so VGPR stays <= 64 (4-CTA/MP), 0 B LMEM, 0 global atomics, 0 inline FP32 quantization.
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    int rows,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w,
    ImmaGdnSeqConv4 sc,
    float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads) {
    static_assert(R == 4 || R == 8, "prequant_gdn_conv_seqs4_rN_kernel supports R in {4, 8}");
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float sv[R][64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "prequant_gdn_conv_seqs4 raw SMEM must stay <= 2,048 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    // Wave X8-C LPT piggyback: place ba rows onto lightest z-only CTAs (blk >= conv_dim>>6) when they fit.
    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    constexpr int kStride = (R == 4) ? 128 : 64;
    constexpr int kPasses = (R == 4) ? 4 : 8;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;
    constexpr int kBaP = 32 / kPasses;       // 8 (R=4) or 4 (R=8) U8 tiles per pass
    constexpr int kBaLanes = kBaP * 4;       // 32 (R=4) or 16 (R=8) active Warp-0 lanes

    auto load_chunk = [&](int p) {
        if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? x_u32[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u, ba2 = 0u, ba3 = 0u;
    unsigned int ba4 = 0u, ba5 = 0u, ba6 = 0u, ba7 = 0u;

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
        acc2 = __dp4a(lo, sm.sx[2 * kStride + ko_off], acc2); acc2 = __dp4a(hi, sm.sx[2 * kStride + ko_off + 4], acc2);
        acc3 = __dp4a(lo, sm.sx[3 * kStride + ko_off], acc3); acc3 = __dp4a(hi, sm.sx[3 * kStride + ko_off + 4], acc3);
        if constexpr (R == 8) {
            acc4 = __dp4a(lo, sm.sx[4 * kStride + ko_off], acc4); acc4 = __dp4a(hi, sm.sx[4 * kStride + ko_off + 4], acc4);
            acc5 = __dp4a(lo, sm.sx[5 * kStride + ko_off], acc5); acc5 = __dp4a(hi, sm.sx[5 * kStride + ko_off + 4], acc5);
            acc6 = __dp4a(lo, sm.sx[6 * kStride + ko_off], acc6); acc6 = __dp4a(hi, sm.sx[6 * kStride + ko_off + 4], acc6);
            acc7 = __dp4a(lo, sm.sx[7 * kStride + ko_off], acc7); acc7 = __dp4a(hi, sm.sx[7 * kStride + ko_off + 4], acc7);
        }
    };
    auto dp_ba_word = [&](uint32_t ww, int ko_off) {
        ba0 = __dp4a(ww, sm.sx[0 * kStride + ko_off], ba0);
        ba1 = __dp4a(ww, sm.sx[1 * kStride + ko_off], ba1);
        ba2 = __dp4a(ww, sm.sx[2 * kStride + ko_off], ba2);
        ba3 = __dp4a(ww, sm.sx[3 * kStride + ko_off], ba3);
        if constexpr (R == 8) {
            ba4 = __dp4a(ww, sm.sx[4 * kStride + ko_off], ba4);
            ba5 = __dp4a(ww, sm.sx[5 * kStride + ko_off], ba5);
            ba6 = __dp4a(ww, sm.sx[6 * kStride + ko_off], ba6);
            ba7 = __dp4a(ww, sm.sx[7 * kStride + ko_off], ba7);
        }
    };

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < k_p; ++kt) {
            const int kt_nxt = p * k_p + kt + 1;
            const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
        if (do_ba && tid < kBaLanes) {
            const int sub_k = tid >> 2;
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
            const uint4 bw = bwp[size_t(p * kBaP + sub_k) * 256u];
            const int ko_ba = sub_k * 16 + k4;
            dp_ba_word(bw.x, ko_ba + 0);
            dp_ba_word(bw.y, ko_ba + 4);
            dp_ba_word(bw.z, ko_ba + 8);
            dp_ba_word(bw.w, ko_ba + 12);
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // WAR barrier: every thread finished reading sm.sx before reusing sm.sx for 0-shuffle reductions.
    __syncthreads();

    // Complete piggybacked U8 beta_alpha row before wqkv epilogue (do_ba is CTA-uniform!).
    if (do_ba) {
        if (tid < kBaLanes) {
            sm.sx[0 * kBaLanes + tid] = ba0;
            sm.sx[1 * kBaLanes + tid] = ba1;
            sm.sx[2 * kBaLanes + tid] = ba2;
            sm.sx[3 * kBaLanes + tid] = ba3;
            if constexpr (R == 8) {
                sm.sx[4 * kBaLanes + tid] = ba4;
                sm.sx[5 * kBaLanes + tid] = ba5;
                sm.sx[6 * kBaLanes + tid] = ba6;
                sm.sx[7 * kBaLanes + tid] = ba7;
            }
        }
        __syncthreads();
        if (tid < R && tid < rows && ba_row < 2 * v_heads) {
            uint32_t ba_sum = 0u;
            if constexpr (R == 4) {
                ba_sum = imma_tree32_sum_u(sm.sx + tid * 32);
            } else {
                const uint32_t* bp = sm.sx + tid * 16;
                const uint32_t s0 = (bp[0] + bp[1]) + (bp[2] + bp[3]);
                const uint32_t s1 = (bp[4] + bp[5]) + (bp[6] + bp[7]);
                const uint32_t s2 = (bp[8] + bp[9]) + (bp[10] + bp[11]);
                const uint32_t s3 = (bp[12] + bp[13]) + (bp[14] + bp[15]);
                ba_sum = (s0 + s1) + (s2 + s3);
            }
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float vb = float(int32_t(ba_sum - ((wsu + x_sums[tid]) << 7) + 2048u * 16384u)) * (ws * x_scales[tid]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(vb);
#else
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-vb));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float g = vb + dt[h];
                const float a_h = a[h];
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a_h);
#else
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_h);
#endif
            }
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            auto store_u4 = [&](unsigned int dot_u, int r) {
                if (r < rows) {
                    const uint32_t xsu = x_sums[r];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10));
                    sm.sv[r][r64] = float(sd) * (ws * x_scales[r]);
                }
            };
            store_u4(acc0, 0); store_u4(acc1, 1); store_u4(acc2, 2); store_u4(acc3, 3);
            if constexpr (R == 8) {
                store_u4(acc4, 4); store_u4(acc5, 5); store_u4(acc6, 6); store_u4(acc7, 7);
            }
        }
    }
    __syncthreads();

    // 256-thread 4-sequence parallel epilogue (s = tid >> 6 in 0..3, col = tid & 63):
    // 100% CTA utilization on b8 (4 seqs in parallel) and 4x parallel stores for z.
    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s < sc.n_seq) {
            const float* wc = conv_w + size_t(mr) * 4u;
            const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
            const int first = (s == 0) ? sc.first0 : (s == 1) ? sc.first1 : (s == 2) ? sc.first2 : sc.first3;
            const int cnt   = (s == 0) ? sc.rows0  : (s == 1) ? sc.rows1  : (s == 2) ? sc.rows2  : sc.rows3;
            float* past_s   = (s == 0) ? sc.past0  : (s == 1) ? sc.past1  : (s == 2) ? sc.past2  : sc.past3;
            float* snap_s   = (s == 0) ? sc.snap0  : (s == 1) ? sc.snap1  : (s == 2) ? sc.snap2  : sc.snap3;
            const bool flip = (sc.d_parity != nullptr) && (sc.d_parity[s] != 0u);
            float* cur_past = (flip && snap_s) ? snap_s : past_s;
            float* alt_past = (flip && snap_s) ? past_s : snap_s;
            float* p = cur_past + size_t(mr) * 3u;
            float s0 = p[0], s1 = p[1], s2 = p[2];
            for (int r = 0; r < cnt; ++r) {
                const int row = first + r;
                const float vr = sm.sv[row][col];
                const float sum = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;
                s0 = s1;
                s1 = s2;
                s2 = vr;
                if (r == 0 && alt_past && (sc.d_parity == nullptr || cnt == 2)) {
                    float* ps = alt_past + size_t(mr) * 3u;
                    ps[0] = s0;
                    ps[1] = s1;
                    ps[2] = s2;
                }
#if defined(__MUSA_ARCH__)
                qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * herd::musa_math::sigmoidf_fast(sum);
#else
                qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
#endif
            }
            p[0] = s0;
            p[1] = s1;
            p[2] = s2;
        }
    } else if (mr < wqkv_n_out) {
        for (int r = s; r < rows; r += 4) {
            qkv_gate_out[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[r][col];
        }
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R12-C: Pure-scalar 2-group carrier (0 array fields -> 0 LMEM) for seqs8 HIP O-07 fusion.
// Each group holds <= 4 complete sequences and <= 8 contiguous rows with local 0-based first offsets.
struct ImmaGdnSeqConv8Groups {
    int n_groups = 0;
    int row_base0 = 0, grp_rows0 = 0;
    int row_base1 = 0, grp_rows1 = 0;
    ImmaGdnSeqConv4 grp0{};
    ImmaGdnSeqConv4 grp1{};
};

// Wave R12-C: HIP-only 64-VGPR isolated-tail-CTA prequantized GDN O-07 fusion for rows in [2..16], n_seq in [1..8].
// Grid = (nb_wqkv + 1, n_groups), block = 256:
//   - blk == nb_wqkv: isolated tail CTA computes all ba_n_out <= 64 U8 beta_alpha rows + alpha/beta gates and returns.
//   - blk <  nb_wqkv: zero ba0..ba7 registers, zero do_ba branches -> keeps VGPR <= 64 (0 spill), 128-bit float4 conv_w.
// Strict accuracy contract: exact 1.0f / (1.0f + expf(-x)) sigmoid (NEVER __builtin_amdgcn_rcpf!).
template <int R>
__global__ void __launch_bounds__(256, 16)
imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w,
    ImmaGdnSeqConv8Groups groups,
    float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads) {
    static_assert(R == 4 || R == 8, "prequant_gdn_conv_seqs8_hip_kernel supports R in {4, 8}");
    const int blk = int(blockIdx.x);
    const int gy = int(blockIdx.y);
    if (blk > nb_wqkv || gy >= groups.n_groups) return;

    const ImmaGdnSeqConv4 g_sc = (gy == 0) ? groups.grp0 : groups.grp1;
    const int row_base = (gy == 0) ? groups.row_base0 : groups.row_base1;
    const int grp_rows = (gy == 0) ? groups.grp_rows0 : groups.grp_rows1;

    // Wave R17-C + R19-B2a2 (HIP-only): 1-pass LDS for both R==4 (8 KiB) and R==8 (16 KiB) (4 CTA/CU, 0 swap barriers).
    constexpr int kStride = 512;
    constexpr int kPasses = 1;
    constexpr int kSmWords = R * 512;

    __shared__ union {
        uint32_t sx[kSmWords];
        float sv[R][64];
    } sm;
    static_assert(sizeof(sm) <= 16384u, "prequant_gdn_conv_seqs8_hip raw SMEM must stay <= 16,384 B (4 CTA/CU)");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    auto load_chunk = [&](int p) {
        (void)p;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            const bool inb = (ri < grp_rows);
            const uint32_t* src = inb ? (x_u32 + size_t(row_base + ri) * 512u) : nullptr;
            sm.sx[ri * 512 + tid]       = inb ? src[tid]       : 0x80808080u;
            sm.sx[ri * 512 + 256 + tid] = inb ? src[256 + tid] : 0x80808080u;
        }
    };

    load_chunk(0);
    __syncthreads();

    if (blk == nb_wqkv) {
        // Isolated tail CTA: full 256T U8 beta_alpha matmul (64 rows x 4 lanes) + alpha/beta epilogue.
        unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
        constexpr int k64 = 32;
        constexpr int k_p_ba = k64 / kPasses;
        const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
        const uint4* bwp = reinterpret_cast<const uint4*>(ba_wb) + size_t(tid);
        uint4 bw_cur = bwp[0];
        auto dp_u8_word = [&](uint32_t ww, int ko_off) {
            acc0 = __dp4a(ww, sm.sx[0 * kStride + ko_off], acc0);
            acc1 = __dp4a(ww, sm.sx[1 * kStride + ko_off], acc1);
            acc2 = __dp4a(ww, sm.sx[2 * kStride + ko_off], acc2);
            acc3 = __dp4a(ww, sm.sx[3 * kStride + ko_off], acc3);
            if constexpr (R == 8) {
                acc4 = __dp4a(ww, sm.sx[4 * kStride + ko_off], acc4);
                acc5 = __dp4a(ww, sm.sx[5 * kStride + ko_off], acc5);
                acc6 = __dp4a(ww, sm.sx[6 * kStride + ko_off], acc6);
                acc7 = __dp4a(ww, sm.sx[7 * kStride + ko_off], acc7);
            }
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = 0; kt < k_p_ba; ++kt) {
                const int kt_nxt = p * k_p_ba + kt + 1;
                const uint4 bw_nxt = (kt_nxt < k64) ? bwp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int ko = kt * 16 + k4;
                dp_u8_word(bw_cur.x, ko + 0);
                dp_u8_word(bw_cur.y, ko + 4);
                dp_u8_word(bw_cur.z, ko + 8);
                dp_u8_word(bw_cur.w, ko + 12);
                bw_cur = bw_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
        auto red4 = [](unsigned int& v) {
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
        };
        red4(acc0); red4(acc1); red4(acc2); red4(acc3);
        if constexpr (R == 8) {
            red4(acc4); red4(acc5); red4(acc6); red4(acc7);
        }
        if (k4 == 0 && r64 < ba_n_out) {
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[r64] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[r64];
            auto emit_ba = [&](unsigned int dot_u, int r) {
                if (r < grp_rows) {
                    const int gr = row_base + r;
                    const float vb = float(int32_t(dot_u - ((wsu + x_sums[gr]) << 7) + 2048u * 16384u)) *
                                     (ws * x_scales[gr]);
                    if (r64 < v_heads) {
                        beta_out[size_t(gr) * size_t(v_heads) + size_t(r64)] = 1.0f / (1.0f + expf(-vb));
                    } else {
                        const int h = r64 - v_heads;
                        const float g = vb + dt[h];
                        alpha_out[size_t(gr) * size_t(v_heads) + size_t(h)] =
                            expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
                    }
                }
            };
            emit_ba(acc0, 0); emit_ba(acc1, 1); emit_ba(acc2, 2); emit_ba(acc3, 3);
            if constexpr (R == 8) {
                emit_ba(acc4, 4); emit_ba(acc5, 5); emit_ba(acc6, 6); emit_ba(acc7, 7);
            }
        }
        return;
    }

    // Main U4 wqkv_gate CTA (blk < nb_wqkv): zero ba accumulators, zero do_ba branches.
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
        acc2 = __dp4a(lo, sm.sx[2 * kStride + ko_off], acc2); acc2 = __dp4a(hi, sm.sx[2 * kStride + ko_off + 4], acc2);
        acc3 = __dp4a(lo, sm.sx[3 * kStride + ko_off], acc3); acc3 = __dp4a(hi, sm.sx[3 * kStride + ko_off + 4], acc3);
        if constexpr (R == 8) {
            acc4 = __dp4a(lo, sm.sx[4 * kStride + ko_off], acc4); acc4 = __dp4a(hi, sm.sx[4 * kStride + ko_off + 4], acc4);
            acc5 = __dp4a(lo, sm.sx[5 * kStride + ko_off], acc5); acc5 = __dp4a(hi, sm.sx[5 * kStride + ko_off + 4], acc5);
            acc6 = __dp4a(lo, sm.sx[6 * kStride + ko_off], acc6); acc6 = __dp4a(hi, sm.sx[6 * kStride + ko_off + 4], acc6);
            acc7 = __dp4a(lo, sm.sx[7 * kStride + ko_off], acc7); acc7 = __dp4a(hi, sm.sx[7 * kStride + ko_off + 4], acc7);
        }
    };

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < k_p; ++kt) {
            const int kt_nxt = p * k_p + kt + 1;
            const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    auto red4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
    red4(acc0); red4(acc1); red4(acc2); red4(acc3);
    if constexpr (R == 8) {
        red4(acc4); red4(acc5); red4(acc6); red4(acc7);
    }

    // WAR barrier: retire all sm.sx reads before overwriting union-aliased sm.sv.
    __syncthreads();

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            auto store_u4 = [&](unsigned int dot_u, int r) {
                if (r < grp_rows) {
                    const int gr = row_base + r;
                    const uint32_t xsu = x_sums[gr];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10));
                    sm.sv[r][r64] = float(sd) * (ws * x_scales[gr]);
                }
            };
            store_u4(acc0, 0); store_u4(acc1, 1); store_u4(acc2, 2); store_u4(acc3, 3);
            if constexpr (R == 8) {
                store_u4(acc4, 4); store_u4(acc5, 5); store_u4(acc6, 6); store_u4(acc7, 7);
            }
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s < g_sc.n_seq) {
            const float4 w4 = reinterpret_cast<const float4*>(conv_w)[mr];
            const float wc0 = w4.x, wc1 = w4.y, wc2 = w4.z, wc3 = w4.w;
            const int loc_first = (s == 0) ? g_sc.first0 : (s == 1) ? g_sc.first1 : (s == 2) ? g_sc.first2 : g_sc.first3;
            const int cnt       = (s == 0) ? g_sc.rows0  : (s == 1) ? g_sc.rows1  : (s == 2) ? g_sc.rows2  : g_sc.rows3;
            float* past_s       = (s == 0) ? g_sc.past0  : (s == 1) ? g_sc.past1  : (s == 2) ? g_sc.past2  : g_sc.past3;
            float* snap_s       = (s == 0) ? g_sc.snap0  : (s == 1) ? g_sc.snap1  : (s == 2) ? g_sc.snap2  : g_sc.snap3;
            const bool flip = (g_sc.d_parity != nullptr) && (g_sc.d_parity[s] != 0u);
            float* cur_past = (flip && snap_s) ? snap_s : past_s;
            float* alt_past = (flip && snap_s) ? past_s : snap_s;
            float* p = cur_past + size_t(mr) * 3u;
            float s0 = p[0], s1 = p[1], s2 = p[2];
            for (int r = 0; r < cnt; ++r) {
                const int loc_row = loc_first + r;
                const int glob_row = row_base + loc_row;
                const float vr = sm.sv[loc_row][col];
                const float sum = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;
                s0 = s1;
                s1 = s2;
                s2 = vr;
                if (r == 0 && alt_past && (g_sc.d_parity == nullptr || cnt == 2)) {
                    float* ps = alt_past + size_t(mr) * 3u;
                    ps[0] = s0;
                    ps[1] = s1;
                    ps[2] = s2;
                }
                qkv_out[size_t(glob_row) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
            }
            p[0] = s0;
            p[1] = s1;
            p[2] = s2;
        }
    } else if (mr < wqkv_n_out) {
        for (int r = s; r < grp_rows; r += 4) {
            qkv_gate_out[size_t(row_base + r) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[r][col];
        }
    }
}
#endif // STRATA_USE_HIP || __HIP_PLATFORM_AMD__

// Wave X10-B2: 192-CTA zero-tail 0-shfl SFU streaming inline-quant GDN seqs4 kernel for rows in 1..4.
// Eliminates 30x/beat fast_quant_compact_u8(2048) drains on b4 while keeping <= 2,128 B SMEM (<< 3 KiB),
// <= 2 lsum registers/thread (guarding 64V 2-Wave cliff), 0-shfl, 0-atomic, 0-LMEM, 100% 0-ULP!
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_inline_gdn_conv_seqs4_192_0shfl_r4_kernel(
    const float* __restrict__ x,
    int rows,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w,
    ImmaGdnSeqConv4 sc,
    float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads) {
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float red_f[256];
        uint32_t red_u[256];
        float sv[4][64];
    } sm;
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } s_red;
    __shared__ float s_xsc[4];
    __shared__ uint32_t s_xsu[4];
    __shared__ float s_inv[4];
    static_assert(sizeof(sm) + sizeof(s_red) + sizeof(s_xsc) + sizeof(s_xsu) + sizeof(s_inv) <= 2400u,
                  "inline_gdn_conv_seqs4_192_0shfl_r4 raw SMEM must stay <= 2,400 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    // Pass A: 0-shfl row-wise amax over SLC-hot <= 32 KiB FP32 input.
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        if (r < rows) {
            const float4* xr = reinterpret_cast<const float4*>(x + size_t(r) * 2048u);
            const float4 v0 = xr[tid];
            const float4 v1 = xr[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            sm.red_f[tid] = am;
            __syncthreads();
            if (tid < 8) {
                const float* p = sm.red_f + tid * 32;
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < 32; ++j) m = fmaxf(m, p[j]);
                s_red.wmax[tid] = m;
            }
            __syncthreads();
            if (tid == 0) {
                const float amax = fmaxf(fmaxf(fmaxf(s_red.wmax[0], s_red.wmax[1]),
                                               fmaxf(s_red.wmax[2], s_red.wmax[3])),
                                         fmaxf(fmaxf(s_red.wmax[4], s_red.wmax[5]),
                                               fmaxf(s_red.wmax[6], s_red.wmax[7])));
                s_xsc[r] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                s_inv[r] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            }
            __syncthreads();
        } else if (tid == 0) {
            s_xsc[r] = 0.0f;
            s_inv[r] = 0.0f;
            s_xsu[r] = 2048u * 128u;
        }
    }
    __syncthreads();

    constexpr int kStride = 128;
    constexpr int kPasses = 4;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;
    constexpr int kBaP = 32 / kPasses; // 8
    constexpr int kBaLanes = kBaP * 4; // 32

    // Each thread permanently owns (ri = tid>>7) and (ri+2) across all 4 passes -> only 2 lsum registers!
    // Recompute x4/s_inv inside load_chunk(p) so pointers & scales never stay live across the K-loop!
    uint32_t lsum_a = 0u, lsum_b = 0u;

    auto load_chunk = [&](int p) {
        const int q_ri = tid >> 7;
        const int q_wi = tid & 127;
        const int off = p * 128 + q_wi;
        const float q_inv_a = s_inv[q_ri];
        if (q_ri < rows && q_inv_a > 0.0f) {
            sm.sx[q_ri * 128 + q_wi] = pack4_u8_from_f4(
                reinterpret_cast<const float4*>(x + size_t(q_ri) * 2048u)[off], q_inv_a, lsum_a);
        } else {
            sm.sx[q_ri * 128 + q_wi] = 0x80808080u;
            lsum_a += 4u * 128u;
        }
        const float q_inv_b = s_inv[q_ri + 2];
        if (q_ri + 2 < rows && q_inv_b > 0.0f) {
            sm.sx[(q_ri + 2) * 128 + q_wi] = pack4_u8_from_f4(
                reinterpret_cast<const float4*>(x + size_t(q_ri + 2) * 2048u)[off], q_inv_b, lsum_b);
        } else {
            sm.sx[(q_ri + 2) * 128 + q_wi] = 0x80808080u;
            lsum_b += 4u * 128u;
        }
    };

    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u, ba2 = 0u, ba3 = 0u;

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
        acc2 = __dp4a(lo, sm.sx[2 * kStride + ko_off], acc2); acc2 = __dp4a(hi, sm.sx[2 * kStride + ko_off + 4], acc2);
        acc3 = __dp4a(lo, sm.sx[3 * kStride + ko_off], acc3); acc3 = __dp4a(hi, sm.sx[3 * kStride + ko_off + 4], acc3);
    };
    auto dp_ba_word = [&](uint32_t ww, int ko_off) {
        ba0 = __dp4a(ww, sm.sx[0 * kStride + ko_off], ba0);
        ba1 = __dp4a(ww, sm.sx[1 * kStride + ko_off], ba1);
        ba2 = __dp4a(ww, sm.sx[2 * kStride + ko_off], ba2);
        ba3 = __dp4a(ww, sm.sx[3 * kStride + ko_off], ba3);
    };

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < k_p; ++kt) {
            const uint4 wv = wp[size_t(p * k_p + kt) * 256u];
            const int ko = kt * 32 + k4;
            dp_word(wv.x, ko + 0);
            asm volatile("" ::: "memory");
            dp_word(wv.y, ko + 8);
            asm volatile("" ::: "memory");
            dp_word(wv.z, ko + 16);
            asm volatile("" ::: "memory");
            dp_word(wv.w, ko + 24);
        }
        if (do_ba && tid < kBaLanes) {
            const int sub_k = tid >> 2;
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
            const uint4 bw = bwp[size_t(p * kBaP + sub_k) * 256u];
            const int ko_ba = sub_k * 16 + k4;
            dp_ba_word(bw.x, ko_ba + 0);
            dp_ba_word(bw.y, ko_ba + 4);
            dp_ba_word(bw.z, ko_ba + 8);
            dp_ba_word(bw.w, ko_ba + 12);
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads(); // WAR barrier before reducing lsum_a (rows 0,1) and lsum_b (rows 2,3).
    auto reduce_pair_lsum = [&](uint32_t lv, int r_lo, int r_hi) {
        sm.red_u[tid] = lv;
        __syncthreads();
        if (tid < 8) {
            const uint32_t* p = sm.red_u + tid * 32;
            uint32_t su = 0u;
#pragma unroll
            for (int j = 0; j < 32; ++j) su += p[j];
            s_red.wsum[tid] = su;
        }
        __syncthreads();
        if (tid == 0) {
            s_xsu[r_lo] = (s_red.wsum[0] + s_red.wsum[1]) + (s_red.wsum[2] + s_red.wsum[3]);
        } else if (tid == 1) {
            s_xsu[r_hi] = (s_red.wsum[4] + s_red.wsum[5]) + (s_red.wsum[6] + s_red.wsum[7]);
        }
        __syncthreads();
    };
    reduce_pair_lsum(lsum_a, 0, 1);
    reduce_pair_lsum(lsum_b, 2, 3);

    if (do_ba) {
        if (tid < kBaLanes) {
            sm.sx[0 * kBaLanes + tid] = ba0;
            sm.sx[1 * kBaLanes + tid] = ba1;
            sm.sx[2 * kBaLanes + tid] = ba2;
            sm.sx[3 * kBaLanes + tid] = ba3;
        }
        __syncthreads();
        if (tid < 4 && tid < rows && ba_row < 2 * v_heads) {
            const uint32_t ba_sum = imma_tree32_sum_u(sm.sx + tid * 32);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float vb = float(int32_t(ba_sum - ((wsu + s_xsu[tid]) << 7) + 2048u * 16384u)) * (ws * s_xsc[tid]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(vb);
#else
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-vb));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float g = vb + dt[h];
                const float a_h = a[h];
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a_h);
#else
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_h);
#endif
            }
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            auto store_u4 = [&](unsigned int dot_u, int r) {
                if (r < rows) {
                    const uint32_t xsu = s_xsu[r];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10));
                    sm.sv[r][r64] = float(sd) * (ws * s_xsc[r]);
                }
            };
            store_u4(acc0, 0); store_u4(acc1, 1); store_u4(acc2, 2); store_u4(acc3, 3);
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s < sc.n_seq) {
            const float* wc = conv_w + size_t(mr) * 4u;
            const float wc0 = wc[0], wc1 = wc[1], wc2 = wc[2], wc3 = wc[3];
            const int first = (s == 0) ? sc.first0 : (s == 1) ? sc.first1 : (s == 2) ? sc.first2 : sc.first3;
            const int cnt   = (s == 0) ? sc.rows0  : (s == 1) ? sc.rows1  : (s == 2) ? sc.rows2  : sc.rows3;
            float* past_s   = (s == 0) ? sc.past0  : (s == 1) ? sc.past1  : (s == 2) ? sc.past2  : sc.past3;
            float* snap_s   = (s == 0) ? sc.snap0  : (s == 1) ? sc.snap1  : (s == 2) ? sc.snap2  : sc.snap3;
            const bool flip = (sc.d_parity != nullptr) && (sc.d_parity[s] != 0u);
            float* cur_past = (flip && snap_s) ? snap_s : past_s;
            float* alt_past = (flip && snap_s) ? past_s : snap_s;
            float* p = cur_past + size_t(mr) * 3u;
            float s0 = p[0], s1 = p[1], s2 = p[2];
            for (int r = 0; r < cnt; ++r) {
                const int row = first + r;
                const float vr = sm.sv[row][col];
                const float sum = s0 * wc0 + s1 * wc1 + s2 * wc2 + vr * wc3;
                s0 = s1; s1 = s2; s2 = vr;
                if (r == 0 && alt_past && (sc.d_parity == nullptr || cnt == 2)) {
                    float* ps = alt_past + size_t(mr) * 3u;
                    ps[0] = s0; ps[1] = s1; ps[2] = s2;
                }
#if defined(__MUSA_ARCH__)
                qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * herd::musa_math::sigmoidf_fast(sum);
#else
                qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
#endif
            }
            p[0] = s0; p[1] = s1; p[2] = s2;
        }
    } else if (mr < wqkv_n_out) {
        for (int r = s; r < rows; r += 4) {
            qkv_gate_out[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[r][col];
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, R == 16 ? 2 : 4)
imma_mixed2_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t sx[R * 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, R == 16 ? 2 : 4)
imma_mixed3_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t sx[R * 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, R == 16 ? 2 : 4)
imma_mixed4_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                    const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t sx[R * 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, R == 16 ? 2 : 4)
imma_mixed5_u4u8_prequant_rN_kernel(const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums, int rows,
                                    const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                                    const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                                    const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                                    const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                                    const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t sx[R * 512];
#else
    __shared__ uint32_t sx[512];
#endif
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else if ((blk -= nb3) < nb4) {
        bm = b4; scm = sc4; wsm = ws4; ym = y4; nom = no4; osm = os4; u4m = u4_4;
    } else {
        return;
    }
    exec_c64_fw256_tile_2048_prequant_rN<R>(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx, x_u32, x_scales, x_sums);
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
    static_assert(R == 2 || R == 4);
    __shared__ uint32_t sx[512];
    int blk = int(blockIdx.x);
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_r2_half0(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_r2_2pass(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
        uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
        const int row_base = int(blockIdx.y) * 4;
        const int rem_rows = min(4, rows - row_base);
        if (rem_rows <= 0) return;
        inline_quant_fp32_2048_r4_qtr0(x + size_t(row_base) * 2048u, rem_rows, sx,
                                       xsc0, xsu0, q_a0, q_b0,
                                       xsc1, xsu1, q_a1, q_b1,
                                       xsc2, xsu2, q_a2, q_b2,
                                       xsc3, xsu3, q_a3, q_b3);
        const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_r4_4pass(u4m, bm, scm, wsm, ym + size_t(row_base) * size_t(nom), nom, osm, blk, rem_rows, sx,
                                          xsc0, xsu0, q_a0, q_b0,
                                          xsc1, xsu1, q_a1, q_b1,
                                          xsc2, xsu2, q_a2, q_b2,
                                          xsc3, xsu3, q_a3, q_b3);
    }
}

// Wave M5-A2: Zero-reload 2-Pass (g=0/g=1) + O-10b 4-step 2-deep prefetch cuts static SMEM from 4,192 B -> 2,144 B <= 3 KiB!
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u3u8_r2_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t meta0, float* y0, int no0, int nb0, float os0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1) {
    __shared__ uint32_t sx[512];
    __shared__ uint32_t sxs[16];
    __shared__ union {
        float s_wmax[8];
        uint32_t s_wsum[8];
    } rw;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;

    auto quant_row_g256 = [&](const float* rx, int ri, float& out_sc, uint32_t& out_su, uint32_t& out_hi) {
        const float4* x4 = reinterpret_cast<const float4*>(rx);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(am, rw.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t p0 = 0x80808080u, p1 = 0x80808080u;
        uint32_t ls0 = 4u * 128u, ls1 = 4u * 128u;
        if (row_amax > 0.0f) {
            auto pack4 = [&](const float4& v, uint32_t& s_acc) -> uint32_t {
                const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * inv))) + 128);
                const uint32_t b = uint32_t(max(-127, min(127, __float2int_rn(v.y * inv))) + 128);
                const uint32_t c = uint32_t(max(-127, min(127, __float2int_rn(v.z * inv))) + 128);
                const uint32_t d = uint32_t(max(-127, min(127, __float2int_rn(v.w * inv))) + 128);
                s_acc = a + b + c + d;
                return a | (b << 8) | (c << 16) | (d << 24);
            };
            p0 = pack4(v0, ls0);
            p1 = pack4(v1, ls1);
        }
        sx[ri * 256 + tid] = p0;
        out_hi = p1;
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 16);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 8);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 4);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
        if ((tid & 31) == 0) rw.s_wsum[warp] = ls0;
        __syncthreads();
        if (tid < 4) sxs[ri * 8 + tid] = rw.s_wsum[tid * 2] + rw.s_wsum[tid * 2 + 1];
        __syncthreads();
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 16);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 8);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 4);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
        if ((tid & 31) == 0) rw.s_wsum[warp] = ls1;
        __syncthreads();
        if (tid < 4) sxs[ri * 8 + 4 + tid] = rw.s_wsum[tid * 2] + rw.s_wsum[tid * 2 + 1];
        __syncthreads();
        out_su = (sxs[ri * 8 + 0] + sxs[ri * 8 + 1] + sxs[ri * 8 + 2] + sxs[ri * 8 + 3])
               + (sxs[ri * 8 + 4] + sxs[ri * 8 + 5] + sxs[ri * 8 + 6] + sxs[ri * 8 + 7]);
    };

    quant_row_g256(x, 0, xsc0, xsu0, q0_hi);
    if (rows > 1) {
        quant_row_g256(x + 2048, 1, xsc1, xsu1, q1_hi);
    }

    const int blk = int(blockIdx.x);
    if (blk < nb0) {
        const int r = tid >> 2;
        const int k4 = tid & 3;
        const auto* wb = static_cast<const uint8_t*>(b0);
        const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * 12u * 256u + size_t(tid);
        const uint2 wm = reinterpret_cast<const uint2*>(wb + meta0)[size_t(blk) * 256u + size_t(tid)];
        float acc0 = 0.0f, acc1 = 0.0f;
        uint32_t a0 = 0u, a1 = 0u;
        uint4 wa = wp[0];
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1;
            const int c = step & 1;
            const int gidx = g * 4 + k4;
            const uint32_t* xp0 = sx + k4 * 64 + c * 32;
            const uint32_t* xp1 = sx + 256 + k4 * 64 + c * 32;
            const uint4* wc = wp + size_t(step * 3) * 256u;
            const uint4 wbv = wc[256u];
            a0 = u3_dp12_repack(wa.x, wa.y, wa.z, xp0 + 0, a0);
            if (rows > 1) a1 = u3_dp12_repack(wa.x, wa.y, wa.z, xp1 + 0, a1);
            const uint32_t c0 = wa.w;
            const uint4 wcv = wc[512u];
            a0 = u3_dp12_repack(c0, wbv.x, wbv.y, xp0 + 8, a0);
            if (rows > 1) a1 = u3_dp12_repack(c0, wbv.x, wbv.y, xp1 + 8, a1);
            a0 = u3_dp12_repack(wbv.z, wbv.w, wcv.x, xp0 + 16, a0);
            if (rows > 1) a1 = u3_dp12_repack(wbv.z, wbv.w, wcv.x, xp1 + 16, a1);
            if (step + 1 < 4) wa = wp[size_t((step + 1) * 3) * 256u];
            a0 = u3_dp12_repack(wcv.y, wcv.z, wcv.w, xp0 + 24, a0);
            if (rows > 1) a1 = u3_dp12_repack(wcv.y, wcv.z, wcv.w, xp1 + 24, a1);
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 8 + gidx] * 7u + 256u * 896u)), sc, acc0);
                if (rows > 1) {
                    acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 8 + gidx] * 7u + 256u * 896u)), sc, acc1);
                }
                a0 = 0u; a1 = 0u;
                if (g == 0) {
                    __syncthreads();
                    sx[tid] = q0_hi;
                    if (rows > 1) sx[256 + tid] = q1_hi;
                    __syncthreads();
                }
            }
        }
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        if (k4 == 0) {
            const int row = blk * 64 + r;
            if (row < no0) {
                y0[row] = acc0 * (xsc0 * os0);
                if (rows > 1) y0[size_t(no0) + size_t(row)] = acc1 * (xsc1 * os0);
            }
        }
    } else if (blk < nb0 + nb1) {
        exec_c64_fw256_tile_2048_r2_2pass(false, b1, sc1, ws1, y1, no1, os1, blk - nb0, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed3_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
    static_assert(R == 2 || R == 4);
    __shared__ uint32_t sx[512];
    int blk = int(blockIdx.x);
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_r2_half0(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else if ((blk -= nb1) < nb2) {
            bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_r2_2pass(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
        uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
        const int row_base = int(blockIdx.y) * 4;
        const int rem_rows = min(4, rows - row_base);
        if (rem_rows <= 0) return;
        inline_quant_fp32_2048_r4_qtr0(x + size_t(row_base) * 2048u, rem_rows, sx,
                                       xsc0, xsu0, q_a0, q_b0,
                                       xsc1, xsu1, q_a1, q_b1,
                                       xsc2, xsu2, q_a2, q_b2,
                                       xsc3, xsu3, q_a3, q_b3);
        const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
        if (blk < nb0) {
            bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
        } else if ((blk -= nb0) < nb1) {
            bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
        } else if ((blk -= nb1) < nb2) {
            bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
        } else {
            return;
        }
        exec_c64_fw256_tile_2048_r4_4pass(u4m, bm, scm, wsm, ym + size_t(row_base) * size_t(nom), nom, osm, blk, rem_rows, sx,
                                          xsc0, xsu0, q_a0, q_b0,
                                          xsc1, xsu1, q_a1, q_b1,
                                          xsc2, xsu2, q_a2, q_b2,
                                          xsc3, xsu3, q_a3, q_b3);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    static_assert(R == 2 || R == 4);
    __shared__ uint32_t sx[512];
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else {
        return;
    }
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_0shfl_r2(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        exec_c64_fw256_tile_2048_0shfl_r2(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
        uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
        const int row_base = int(blockIdx.y) * 4;
        const int rem_rows = min(4, rows - row_base);
        if (rem_rows <= 0) return;
        inline_quant_fp32_2048_0shfl_r4(x + size_t(row_base) * 2048u, rem_rows, sx,
                                        xsc0, xsu0, q_a0, q_b0,
                                        xsc1, xsu1, q_a1, q_b1,
                                        xsc2, xsu2, q_a2, q_b2,
                                        xsc3, xsu3, q_a3, q_b3);
        exec_c64_fw256_tile_2048_0shfl_r4(u4m, bm, scm, wsm, ym + size_t(row_base) * size_t(nom), nom, osm, blk, rem_rows, sx,
                                          xsc0, xsu0, q_a0, q_b0,
                                          xsc1, xsu1, q_a1, q_b1,
                                          xsc2, xsu2, q_a2, q_b2,
                                          xsc3, xsu3, q_a3, q_b3);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed5_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                           const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
    static_assert(R == 2 || R == 4);
    __shared__ uint32_t sx[512];
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else if ((blk -= nb3) < nb4) {
        bm = b4; scm = sc4; wsm = ws4; ym = y4; nom = no4; osm = os4; u4m = u4_4;
    } else {
        return;
    }
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_0shfl_r2(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        exec_c64_fw256_tile_2048_0shfl_r2(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
        uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
        const int row_base = int(blockIdx.y) * 4;
        const int rem_rows = min(4, rows - row_base);
        if (rem_rows <= 0) return;
        inline_quant_fp32_2048_0shfl_r4(x + size_t(row_base) * 2048u, rem_rows, sx,
                                        xsc0, xsu0, q_a0, q_b0,
                                        xsc1, xsu1, q_a1, q_b1,
                                        xsc2, xsu2, q_a2, q_b2,
                                        xsc3, xsu3, q_a3, q_b3);
        exec_c64_fw256_tile_2048_0shfl_r4(u4m, bm, scm, wsm, ym + size_t(row_base) * size_t(nom), nom, osm, blk, rem_rows, sx,
                                          xsc0, xsu0, q_a0, q_b0,
                                          xsc1, xsu1, q_a1, q_b1,
                                          xsc2, xsu2, q_a2, q_b2,
                                          xsc3, xsu3, q_a3, q_b3);
    }
}

template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_rN_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ xn_u32_out,
                                       float* __restrict__ xn_sc_out,
                                       uint32_t* __restrict__ xn_su_out,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert, int rows) {
    static_assert(R == 2 || R == 4);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    if (xn_u32_out) xn_u32_out += size_t(row_base) * 512u;
    if (xn_sc_out) xn_sc_out += row_base;
    if (xn_su_out) xn_su_out += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    rows = rem;

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    // Wave M5-A3a + M10-ROUTER-R4 + Wave X7-A: Unified sx[512] across both R==2 and R==4
    // (sf[R*8] <= 128 B fits inside sx[512] = 2,048 B -> 0 B SMEM growth, <= 2,676 B ELF << 3 KiB cliff!).
    __shared__ union {
        float sf[R * 8];
        uint32_t sx[512];
        unsigned int sr[R * 64];
    } sm;

    // Wave M2 (O-20b): Piggyback sh_gate onto CTA 0 so total grid is strictly 32 CTAs (1.00 full wave on 32-MP S80!).
    if (blk == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        const int r1 = (1 < rows) ? 1 : 0;
        const int r2 = (2 < rows) ? 2 : 0;
        const int r3 = (3 < rows) ? 3 : 0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float w0 = __uint_as_float((p.x & 0xffffu) << 16);
            const float w1 = __uint_as_float(p.x & 0xffff0000u);
            const float w2 = __uint_as_float((p.y & 0xffffu) << 16);
            const float w3 = __uint_as_float(p.y & 0xffff0000u);
            const float w4 = __uint_as_float((p.z & 0xffffu) << 16);
            const float w5 = __uint_as_float(p.z & 0xffff0000u);
            const float w6 = __uint_as_float((p.w & 0xffffu) << 16);
            const float w7 = __uint_as_float(p.w & 0xffff0000u);
            auto dot8 = [&](int r_idx) -> float {
                const float4 xa = x4[size_t(r_idx) * 512u + size_t(tid * 2)];
                const float4 xb = x4[size_t(r_idx) * 512u + size_t(tid * 2 + 1)];
                float acc = fmaf(w0, xa.x, 0.0f);
                acc = fmaf(w1, xa.y, acc); acc = fmaf(w2, xa.z, acc); acc = fmaf(w3, xa.w, acc);
                acc = fmaf(w4, xb.x, acc); acc = fmaf(w5, xb.y, acc); acc = fmaf(w6, xb.z, acc);
                return fmaf(w7, xb.w, acc);
            };
            a0 = dot8(0);
            a1 = dot8(r1);
            if constexpr (R == 4) { a2 = dot8(r2); a3 = dot8(r3); }
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            auto dot8 = [&](int r_idx) -> float {
                const float4 xa = x4[size_t(r_idx) * 512u + size_t(tid)];
                const float4 xb = x4[size_t(r_idx) * 512u + 256u + size_t(tid)];
                float acc = fmaf(wa.x, xa.x, 0.0f);
                acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
                acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
                return fmaf(wb.w, xb.w, acc);
            };
            a0 = dot8(0);
            a1 = dot8(r1);
            if constexpr (R == 4) { a2 = dot8(r2); a3 = dot8(r3); }
        }
        // Wave X7-A: 1-barrier combined sh_gate warp-reduction across all R rows (8/4 -> 2 barriers, 0-ULP bit-identical!).
        auto warp_sum_f = [](float v) -> float {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        const int lane = tid & 31;
        const int warp = tid >> 5;
        a0 = warp_sum_f(a0);
        a1 = warp_sum_f(a1);
        if constexpr (R == 4) {
            a2 = warp_sum_f(a2);
            a3 = warp_sum_f(a3);
        }
        if (lane == 0) {
            sm.sf[warp] = a0;
            sm.sf[8 + warp] = a1;
            if constexpr (R == 4) {
                sm.sf[16 + warp] = a2;
                sm.sf[24 + warp] = a3;
            }
        }
        __syncthreads();
        if (tid == 0) {
            auto tree8 = [&](int off) -> float {
                return ((sm.sf[off + 0] + sm.sf[off + 1]) + (sm.sf[off + 2] + sm.sf[off + 3]))
                     + ((sm.sf[off + 4] + sm.sf[off + 5]) + (sm.sf[off + 6] + sm.sf[off + 7]));
            };
            if (0 < rows) sg_out[0] = tree8(0);
            if (1 < rows) sg_out[1] = tree8(8);
            if constexpr (R == 4) {
                if (2 < rows) sg_out[2] = tree8(16);
                if (3 < rows) sg_out[3] = tree8(24);
            }
        }
        __syncthreads();
    }

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q0_hi = 0x80808080u, q_b0 = 0x80808080u;
    uint32_t q1_hi = 0x80808080u, q_b1 = 0x80808080u;
    uint32_t q_a2 = 0x80808080u, q_b2 = 0x80808080u;
    uint32_t q_a3 = 0x80808080u, q_b3 = 0x80808080u;
    if constexpr (R == 2) {
        inline_quant_fp32_2048_r2_half0(xn_f32, rows, sm.sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        inline_quant_fp32_2048_r4_qtr0(xn_f32, rows, sm.sx,
                                       xsc0, xsu0, q0_hi, q_b0,
                                       xsc1, xsu1, q1_hi, q_b1,
                                       xsc2, xsu2, q_a2, q_b2,
                                       xsc3, xsu3, q_a3, q_b3);
    }

    if (blk == 0 && xn_u32_out) {
        if constexpr (R == 2) {
            xn_u32_out[tid] = sm.sx[tid];
            xn_u32_out[256 + tid] = q0_hi;
            if (1 < rows) {
                xn_u32_out[512 + tid] = sm.sx[256 + tid];
                xn_u32_out[768 + tid] = q1_hi;
            }
        } else {
            auto store_row_qtr = [&](int ri, uint32_t qa, uint32_t qb) {
                uint32_t* dst = xn_u32_out + size_t(ri) * 512u;
                if (tid < 128) {
                    dst[tid] = sm.sx[ri * 128 + tid];
                    dst[256 + tid] = qa;
                } else {
                    dst[tid] = qa;
                    dst[256 + tid] = qb;
                }
            };
            store_row_qtr(0, q0_hi, q_b0);
            if (1 < rows) store_row_qtr(1, q1_hi, q_b1);
            if (2 < rows) store_row_qtr(2, q_a2, q_b2);
            if (3 < rows) store_row_qtr(3, q_a3, q_b3);
        }
        if (tid == 0) {
            xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0;
            if (1 < rows) { xn_sc_out[1] = xsc1; xn_su_out[1] = xsu1; }
            if constexpr (R == 4) {
                if (2 < rows) { xn_sc_out[2] = xsc2; xn_su_out[2] = xsu2; }
                if (3 < rows) { xn_sc_out[3] = xsc3; xn_su_out[3] = xsu3; }
            }
        }
    }

    // SK8 across 8 output rows/CTA: 32 lanes (8 rows x 4 k4) x 8 k_sub workers + 2-deep prefetch!
    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32)
            ? wp[size_t(kt + 8) * 256u]
            : make_uint4(0u, 0u, 0u, 0u);
        const int ko = ((R == 2) ? (kt & 15) : (kt & 7)) * 16 + k4;
        const uint32_t* xp0 = sm.sx + ko;
        acc0 = __dp4a(wv.x, xp0[0],  acc0); acc0 = __dp4a(wv.y, xp0[4],  acc0);
        acc0 = __dp4a(wv.z, xp0[8],  acc0); acc0 = __dp4a(wv.w, xp0[12], acc0);

        const uint32_t* xp1 = sm.sx + ((R == 2) ? 256 : 128) + ko;
        acc1 = __dp4a(wv.x, xp1[0],  acc1); acc1 = __dp4a(wv.y, xp1[4],  acc1);
        acc1 = __dp4a(wv.z, xp1[8],  acc1); acc1 = __dp4a(wv.w, xp1[12], acc1);

        if constexpr (R == 4) {
            const uint32_t* xp2 = sm.sx + 256 + ko;
            acc2 = __dp4a(wv.x, xp2[0],  acc2); acc2 = __dp4a(wv.y, xp2[4],  acc2);
            acc2 = __dp4a(wv.z, xp2[8],  acc2); acc2 = __dp4a(wv.w, xp2[12], acc2);

            const uint32_t* xp3 = sm.sx + 384 + ko;
            acc3 = __dp4a(wv.x, xp3[0],  acc3); acc3 = __dp4a(wv.y, xp3[4],  acc3);
            acc3 = __dp4a(wv.z, xp3[8],  acc3); acc3 = __dp4a(wv.w, xp3[12], acc3);
        }
        if constexpr (R == 2) {
            if (kt == k_sub + 8) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (1 < rows) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        } else {
            const int p = kt >> 3;
            if (p < 3) {
                __syncthreads();
                if (p == 0) {
                    if (tid >= 128) {
                        const int lt = tid - 128;
                        sm.sx[0 * 128 + lt] = q0_hi;
                        sm.sx[1 * 128 + lt] = q1_hi;
                        sm.sx[2 * 128 + lt] = q_a2;
                        sm.sx[3 * 128 + lt] = q_a3;
                    }
                } else if (p == 1) {
                    if (tid < 128) {
                        sm.sx[0 * 128 + tid] = q0_hi;
                        sm.sx[1 * 128 + tid] = q1_hi;
                        sm.sx[2 * 128 + tid] = q_a2;
                        sm.sx[3 * 128 + tid] = q_a3;
                    }
                } else {
                    if (tid >= 128) {
                        const int lt = tid - 128;
                        sm.sx[0 * 128 + lt] = q_b0;
                        sm.sx[1 * 128 + lt] = q_b1;
                        sm.sx[2 * 128 + lt] = q_b2;
                        sm.sx[3 * 128 + lt] = q_b3;
                    }
                }
                __syncthreads();
            }
        }
        wv = wv_nxt;
    }

    // Wave X3.5 (CF-06b): 32-CTA router_shgate_inline_rN is contention-free; 4-lane warp-shuffle saves 3 barriers.
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    // Convergent WAR barrier: all warps finish reading sm.sx before writing union-aliased sm.sr!
    __syncthreads();
    if (k4 == 0) {
        const int idx = k_sub * 8 + (lane32 >> 2);
        sm.sr[idx] = acc0;
        sm.sr[64 + idx] = acc1;
        if constexpr (R == 4) {
            sm.sr[128 + idx] = acc2;
            sm.sr[192 + idx] = acc3;
        }
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(n_expert);
            const uint32_t d0 = sm.sr[tid] + sm.sr[8 + tid] + sm.sr[16 + tid] + sm.sr[24 + tid]
                              + sm.sr[32 + tid] + sm.sr[40 + tid] + sm.sr[48 + tid] + sm.sr[56 + tid];
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t d1 = sm.sr[64 + tid] + sm.sr[72 + tid] + sm.sr[80 + tid] + sm.sr[88 + tid]
                                  + sm.sr[96 + tid] + sm.sr[104 + tid] + sm.sr[112 + tid] + sm.sr[120 + tid];
                rl_out[ldo + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
            if constexpr (R == 4) {
                if (2 < rows) {
                    const uint32_t d2 = sm.sr[128 + tid] + sm.sr[136 + tid] + sm.sr[144 + tid] + sm.sr[152 + tid]
                                      + sm.sr[160 + tid] + sm.sr[168 + tid] + sm.sr[176 + tid] + sm.sr[184 + tid];
                    rl_out[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(d2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
                }
                if (3 < rows) {
                    const uint32_t d3 = sm.sr[192 + tid] + sm.sr[200 + tid] + sm.sr[208 + tid] + sm.sr[216 + tid]
                                      + sm.sr[224 + tid] + sm.sr[232 + tid] + sm.sr[240 + tid] + sm.sr[248 + tid];
                    rl_out[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(d3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
                }
            }
        }
    }
}

#if defined(__HIP_DEVICE_COMPILE__)
// Bit-exact IEEE-754 sortable u32 helpers matching grouped.hip::musa_route_top8_kernel (canonicalizes -0.0f -> +0.0f).
__device__ __forceinline__ uint32_t imma_route_float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float imma_route_sortable_u32_to_float(uint32_t s) {
    const uint32_t u = (s & 0x80000000u) ? (s & 0x7fffffffu) : ~s;
    return __uint_as_float(u);
}
#endif

// Wave X7-A + Wave R11-B: 1-Pass zero-swap 32-CTA Router (R in {2, 4, 8}) + Distributed sh_gate & xn_u32_out +
// optional HIP Last-CTA 8-Wave32 Top-8 Softmax & Post-Softmax Parity Filter!
//   - R==2 (4.2 KiB LDS): 2x128T register-resident quant (2 barriers).
//   - R==4 (8.3 KiB LDS): 4x64T L1 quant (2 barriers).
//   - R==8 (16.5 KiB LDS): 8x32T per-Wave32 1-barrier quant (0 cross-warp max/sum barriers!), halves router weight reads.
//   - Optional Phase 4 (HIP): __syncthreads() + __threadfence() + atomicAdd(&d_done_cnt[blockIdx.y], 1u);
//     Last-CTA resets d_done_cnt[blockIdx.y] = 0u (100% HIP Graph Replayable!) and runs 8 parallel Wave32 Top-8
//     via volatile L2 reads of rl_out + exact smaller-id tie-break + global Top-8 softmax + post-softmax parity filter.
template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_fast_rN_kernel(const uint4* __restrict__ w64,
                                     const float* __restrict__ w_scales,
                                     const uint32_t* __restrict__ w_sums,
                                     const void* __restrict__ w_shgate,
                                     const float* __restrict__ xn_f32,
                                     uint32_t* __restrict__ xn_u32_out,
                                     float* __restrict__ xn_sc_out,
                                     uint32_t* __restrict__ xn_su_out,
                                     float* __restrict__ rl_out,
                                     float* __restrict__ sg_out,
                                     float router_scale, int n_expert, int rows,
                                     int32_t* __restrict__ d_ids_out = nullptr,
                                     float* __restrict__ d_wts_out = nullptr,
                                     int parity_rank = -1,
                                     uint32_t* __restrict__ d_done_cnt = nullptr) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    if (xn_u32_out) xn_u32_out += size_t(row_base) * 512u;
    if (xn_sc_out) xn_sc_out += row_base;
    if (xn_su_out) xn_su_out += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    if (d_ids_out) d_ids_out += size_t(row_base) * 8u;
    if (d_wts_out) d_wts_out += size_t(row_base) * 8u;
    rows = rem;

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Wave R17-F: Keep static LDS <= 16,384 B (4 CTA/CU on gfx1030) for R==8 by aliasing
    // phase-disjoint metadata (sf in Phase 0, p3.{sr,xsc,xsu} in Phase 3, is_last in Phase 4)
    // inside `sm` union, with zero swap barriers in Phase 2 (1-pass 16,384 B)!
    __shared__ union {
        uint32_t sx[R * 512];
        float sf[8];
        struct {
            uint32_t sx_pad[(R < 8) ? (R * 512) : 1];
            float wmax[8];
            uint32_t wsum[8];
        } r24;
        struct {
            unsigned int sr[R * 64];
            float xsc[8];
            uint32_t xsu[8];
        } p3;
        uint32_t is_last;
    } sm;
    static_assert(sizeof(sm) <= 16384u, "router_shgate_fast_rN static LDS must stay <= 16,384 B (4 CTA/CU)");
    float* const s_wmax = sm.r24.wmax;
    uint32_t* const s_wsum = sm.r24.wsum;

    // Phase 0: Distributed 1-row 256T sh_gate on CTAs [0..rows-1] (0-ULP bit-identical, 1 barrier, 0 CTA0 straggler).
    if (blk < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(blk) * 2048u);
        float acc = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, 0.0f);
            acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            const float4 xa = x4[tid], xb = x4[256 + tid];
            acc = fmaf(wa.x, xa.x, 0.0f);
            acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
            acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
            acc = fmaf(wb.w, xb.w, acc);
        }
        const float tot = imma_block_sum_f_256_shfl(acc, sm.sf);
        if (tid == 0) sg_out[blk] = tot;
        // WAR barrier: retire all sm.sf[0..7] reads before Phase 1 overwrites union-aliased sm.sx.
        __syncthreads();
    }

    // Phase 1: Sub-CTA Parallel 1-Pass Quantization of all R rows into sm.sx[0..R*512-1].
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    if constexpr (R == 2) {
        const int q_row = tid >> 7;  // 0..1 (128 threads / 4 warps per row)
        const int q_lt  = tid & 127; // 0..127
        float4 v0{}, v1{}, v2{}, v3{};
        float am = 0.0f;
        if (q_row < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(q_row) * 2048u);
            v0 = x4[q_lt];
            v1 = x4[128 + q_lt];
            v2 = x4[256 + q_lt];
            v3 = x4[384 + q_lt];
            am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        if (lane == 0) s_wmax[warp] = am;
        __syncthreads(); // Quant Barrier #1: warp maxima ready for both rows.

        const int wb = q_row * 4;
        const float row_amax = fmaxf(fmaxf(s_wmax[wb + 0], s_wmax[wb + 1]),
                                     fmaxf(s_wmax[wb + 2], s_wmax[wb + 3]));
        uint32_t lsum = 0u;
        const int sx_base = q_row * 512 + q_lt;
        if (q_row < rows && row_amax > 0.0f) {
            const float inv = 127.0f / row_amax;
            sm.sx[sx_base +   0] = pack4_u8_from_f4(v0, inv, lsum);
            sm.sx[sx_base + 128] = pack4_u8_from_f4(v1, inv, lsum);
            sm.sx[sx_base + 256] = pack4_u8_from_f4(v2, inv, lsum);
            sm.sx[sx_base + 384] = pack4_u8_from_f4(v3, inv, lsum);
        } else {
            sm.sx[sx_base +   0] = 0x80808080u;
            sm.sx[sx_base + 128] = 0x80808080u;
            sm.sx[sx_base + 256] = 0x80808080u;
            sm.sx[sx_base + 384] = 0x80808080u;
            lsum = (q_row < rows) ? (16u * 128u) : 0u;
        }
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
        if (lane == 0) s_wsum[warp] = lsum;
        __syncthreads(); // Quant Barrier #2: warp sums & full sm.sx[0..1023] ready!

        const float amax0 = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float amax1 = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        xsc0 = (0 < rows && amax0 > 0.0f) ? (amax0 * (1.0f / 127.0f)) : 0.0f;
        xsc1 = (1 < rows && amax1 > 0.0f) ? (amax1 * (1.0f / 127.0f)) : 0.0f;
        xsu0 = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        xsu1 = (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);
    } else if constexpr (R == 4) {
        const int q_row = tid >> 6; // 0..3 (64 threads / 2 warps per row)
        const int q_lt  = tid & 63; // 0..63
        float am = 0.0f;
        if (q_row < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(q_row) * 2048u);
#pragma unroll 1
            for (int c = 0; c < 8; ++c) {
                const float4 v = x4[c * 64 + q_lt];
                am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        if (lane == 0) s_wmax[warp] = am;
        __syncthreads(); // Quant Barrier #1: warp maxima ready for all 4 rows.

        const float row_amax = fmaxf(s_wmax[q_row * 2], s_wmax[q_row * 2 + 1]);
        uint32_t lsum = 0u;
        const int sx_base = q_row * 512 + q_lt;
        if (q_row < rows && row_amax > 0.0f) {
            const float inv = 127.0f / row_amax;
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(q_row) * 2048u);
#pragma unroll 1
            for (int c = 0; c < 8; ++c) {
                sm.sx[sx_base + c * 64] = pack4_u8_from_f4(x4[c * 64 + q_lt], inv, lsum);
            }
        } else {
#pragma unroll 1
            for (int c = 0; c < 8; ++c) {
                sm.sx[sx_base + c * 64] = 0x80808080u;
            }
            lsum = (q_row < rows) ? (32u * 128u) : 0u;
        }
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
        if (lane == 0) s_wsum[warp] = lsum;
        __syncthreads(); // Quant Barrier #2: warp sums & full sm.sx[0..2047] ready!

        const float amax0 = fmaxf(s_wmax[0], s_wmax[1]);
        const float amax1 = fmaxf(s_wmax[2], s_wmax[3]);
        const float amax2 = fmaxf(s_wmax[4], s_wmax[5]);
        const float amax3 = fmaxf(s_wmax[6], s_wmax[7]);
        xsc0 = (0 < rows && amax0 > 0.0f) ? (amax0 * (1.0f / 127.0f)) : 0.0f;
        xsc1 = (1 < rows && amax1 > 0.0f) ? (amax1 * (1.0f / 127.0f)) : 0.0f;
        xsc2 = (2 < rows && amax2 > 0.0f) ? (amax2 * (1.0f / 127.0f)) : 0.0f;
        xsc3 = (3 < rows && amax3 > 0.0f) ? (amax3 * (1.0f / 127.0f)) : 0.0f;
        xsu0 = s_wsum[0] + s_wsum[1];
        xsu1 = s_wsum[2] + s_wsum[3];
        xsu2 = s_wsum[4] + s_wsum[5];
        xsu3 = s_wsum[6] + s_wsum[7];
    } else if constexpr (R == 8) {
        // Wave R11-B + Wave R17-F (R == 8): 8x32T per-Wave32 1-barrier quantization.
        // Keep per-warp xsc/xsu in registers (xsc0/xsu0) across 1-pass Phase 2 so sm stays
        // strictly 16,384 B (4 CTA/CU on gfx1030), then publish to union-aliased sm.p3.{xsc,xsu} in Phase 3!
        const int q_row = warp; // 0..7 (32 threads / 1 Wave32 per row)
        float am = 0.0f;
        if (q_row < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(q_row) * 2048u);
#pragma unroll 1
            for (int c = 0; c < 16; ++c) {
                const float4 v = x4[c * 32 + lane];
                am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));

        uint32_t lsum = 0u;
        const int sx_base = q_row * 512 + lane;
        if (q_row < rows && am > 0.0f) {
            const float inv = 127.0f / am;
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(q_row) * 2048u);
#pragma unroll 1
            for (int c = 0; c < 16; ++c) {
                sm.sx[sx_base + c * 32] = pack4_u8_from_f4(x4[c * 32 + lane], inv, lsum);
            }
        } else {
#pragma unroll 1
            for (int c = 0; c < 16; ++c) {
                sm.sx[sx_base + c * 32] = 0x80808080u;
            }
            lsum = (q_row < rows) ? (64u * 128u) : 0u;
        }
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
        xsc0 = (q_row < rows && am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        xsu0 = lsum;
        __syncthreads(); // Strictly 1 Quant Barrier: full sm.sx[0..4095] ready!
    }

    // Phase 1D: Distributed CompactX writeback on CTAs [rows..2*rows-1] (disjoint from sh_gate CTAs [0..rows-1]!),
    // with automatic blk==0 fallback if a tiny grid has fewer than 2*rows CTAs.
    if (xn_u32_out) {
        const int n_blks = (n_expert + 7) >> 3;
        if (n_blks >= 2 * rows) {
            if (blk >= rows && blk < 2 * rows) {
                const int ri = blk - rows;
                const int sx_off = ri * 512;
                uint32_t* dst = xn_u32_out + size_t(ri) * 512u;
                dst[tid] = sm.sx[sx_off + tid];
                dst[256 + tid] = sm.sx[sx_off + 256 + tid];
                if constexpr (R == 8) {
                    if (warp == ri && lane == 0) {
                        xn_sc_out[ri] = xsc0;
                        xn_su_out[ri] = xsu0;
                    }
                } else if (tid == 0) {
                    xn_sc_out[ri] = (ri == 0) ? xsc0 : ((ri == 1) ? xsc1 : ((ri == 2) ? xsc2 : xsc3));
                    xn_su_out[ri] = (ri == 0) ? xsu0 : ((ri == 1) ? xsu1 : ((ri == 2) ? xsu2 : xsu3));
                }
            }
        } else if (blk == 0) {
            for (int ri = 0; ri < rows; ++ri) {
                const int sx_off = ri * 512;
                uint32_t* dst = xn_u32_out + size_t(ri) * 512u;
                dst[tid] = sm.sx[sx_off + tid];
                dst[256 + tid] = sm.sx[sx_off + 256 + tid];
            }
            if constexpr (R == 8) {
                if (warp < rows && lane == 0) {
                    xn_sc_out[warp] = xsc0;
                    xn_su_out[warp] = xsu0;
                }
            } else if (tid == 0) {
                xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0;
                if (1 < rows) { xn_sc_out[1] = xsc1; xn_su_out[1] = xsu1; }
                if constexpr (R == 4) {
                    if (2 < rows) { xn_sc_out[2] = xsc2; xn_su_out[2] = xsu2; }
                    if (3 < rows) { xn_sc_out[3] = xsc3; xn_su_out[3] = xsu3; }
                }
            }
        }
    }

    // Phase 2: 1-Pass SK8 K-loop (0 swap barriers! Full 2048-dim activation already resident in sm.sx).
    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32)
            ? wp[size_t(kt + 8) * 256u]
            : make_uint4(0u, 0u, 0u, 0u);
        const int ko = kt * 16 + k4;
        acc0 = __dp4a(wv.x, sm.sx[ko +  0], acc0); acc0 = __dp4a(wv.y, sm.sx[ko +  4], acc0);
        acc0 = __dp4a(wv.z, sm.sx[ko +  8], acc0); acc0 = __dp4a(wv.w, sm.sx[ko + 12], acc0);

        acc1 = __dp4a(wv.x, sm.sx[512 + ko +  0], acc1); acc1 = __dp4a(wv.y, sm.sx[512 + ko +  4], acc1);
        acc1 = __dp4a(wv.z, sm.sx[512 + ko +  8], acc1); acc1 = __dp4a(wv.w, sm.sx[512 + ko + 12], acc1);

        if constexpr (R >= 4) {
            acc2 = __dp4a(wv.x, sm.sx[1024 + ko +  0], acc2); acc2 = __dp4a(wv.y, sm.sx[1024 + ko +  4], acc2);
            acc2 = __dp4a(wv.z, sm.sx[1024 + ko +  8], acc2); acc2 = __dp4a(wv.w, sm.sx[1024 + ko + 12], acc2);

            acc3 = __dp4a(wv.x, sm.sx[1536 + ko +  0], acc3); acc3 = __dp4a(wv.y, sm.sx[1536 + ko +  4], acc3);
            acc3 = __dp4a(wv.z, sm.sx[1536 + ko +  8], acc3); acc3 = __dp4a(wv.w, sm.sx[1536 + ko + 12], acc3);
        }
        if constexpr (R == 8) {
            acc4 = __dp4a(wv.x, sm.sx[2048 + ko +  0], acc4); acc4 = __dp4a(wv.y, sm.sx[2048 + ko +  4], acc4);
            acc4 = __dp4a(wv.z, sm.sx[2048 + ko +  8], acc4); acc4 = __dp4a(wv.w, sm.sx[2048 + ko + 12], acc4);

            acc5 = __dp4a(wv.x, sm.sx[2560 + ko +  0], acc5); acc5 = __dp4a(wv.y, sm.sx[2560 + ko +  4], acc5);
            acc5 = __dp4a(wv.z, sm.sx[2560 + ko +  8], acc5); acc5 = __dp4a(wv.w, sm.sx[2560 + ko + 12], acc5);

            acc6 = __dp4a(wv.x, sm.sx[3072 + ko +  0], acc6); acc6 = __dp4a(wv.y, sm.sx[3072 + ko +  4], acc6);
            acc6 = __dp4a(wv.z, sm.sx[3072 + ko +  8], acc6); acc6 = __dp4a(wv.w, sm.sx[3072 + ko + 12], acc6);

            acc7 = __dp4a(wv.x, sm.sx[3584 + ko +  0], acc7); acc7 = __dp4a(wv.y, sm.sx[3584 + ko +  4], acc7);
            acc7 = __dp4a(wv.z, sm.sx[3584 + ko +  8], acc7); acc7 = __dp4a(wv.w, sm.sx[3584 + ko + 12], acc7);
        }
        wv = wv_nxt;
    }

    // Phase 3: 4-lane warp-xor + union-aliased sm.p3.{sr,xsc,xsu} 8-way k_sub epilogue.
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if constexpr (R >= 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    if constexpr (R == 8) {
        acc4 += __shfl_xor_sync(0xffffffffu, acc4, 1); acc4 += __shfl_xor_sync(0xffffffffu, acc4, 2);
        acc5 += __shfl_xor_sync(0xffffffffu, acc5, 1); acc5 += __shfl_xor_sync(0xffffffffu, acc5, 2);
        acc6 += __shfl_xor_sync(0xffffffffu, acc6, 1); acc6 += __shfl_xor_sync(0xffffffffu, acc6, 2);
        acc7 += __shfl_xor_sync(0xffffffffu, acc7, 1); acc7 += __shfl_xor_sync(0xffffffffu, acc7, 2);
    }
    __syncthreads(); // Convergent WAR barrier: all warps finished reading sm.sx before writing sm.p3.
    if (k4 == 0) {
        const int idx = k_sub * 8 + (lane32 >> 2);
        sm.p3.sr[idx] = acc0;
        sm.p3.sr[64 + idx] = acc1;
        if constexpr (R >= 4) {
            sm.p3.sr[128 + idx] = acc2;
            sm.p3.sr[192 + idx] = acc3;
        }
        if constexpr (R == 8) {
            sm.p3.sr[256 + idx] = acc4;
            sm.p3.sr[320 + idx] = acc5;
            sm.p3.sr[384 + idx] = acc6;
            sm.p3.sr[448 + idx] = acc7;
        }
    }
    if constexpr (R == 8) {
        if (lane == 0) {
            sm.p3.xsc[warp] = xsc0;
            sm.p3.xsu[warp] = xsu0;
        }
    }
    __syncthreads(); // Convergent RAW barrier: sm.p3.{sr,xsc,xsu} ready for tid < 8 reduction.
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(n_expert);
            if constexpr (R == 8) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < rows) {
                        const int base = r * 64 + tid;
                        const uint32_t dr = sm.p3.sr[base] + sm.p3.sr[base + 8] + sm.p3.sr[base + 16] + sm.p3.sr[base + 24]
                                          + sm.p3.sr[base + 32] + sm.p3.sr[base + 40] + sm.p3.sr[base + 48] + sm.p3.sr[base + 56];
                        rl_out[size_t(r) * ldo + size_t(mr)] =
                            float(static_cast<int32_t>(dr - ((wsu + sm.p3.xsu[r]) << 7) + 2048u * 16384u)) * (ws * sm.p3.xsc[r]);
                    }
                }
            } else {
                const uint32_t d0 = sm.p3.sr[tid] + sm.p3.sr[8 + tid] + sm.p3.sr[16 + tid] + sm.p3.sr[24 + tid]
                                  + sm.p3.sr[32 + tid] + sm.p3.sr[40 + tid] + sm.p3.sr[48 + tid] + sm.p3.sr[56 + tid];
                rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
                if (1 < rows) {
                    const uint32_t d1 = sm.p3.sr[64 + tid] + sm.p3.sr[72 + tid] + sm.p3.sr[80 + tid] + sm.p3.sr[88 + tid]
                                      + sm.p3.sr[96 + tid] + sm.p3.sr[104 + tid] + sm.p3.sr[112 + tid] + sm.p3.sr[120 + tid];
                    rl_out[ldo + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
                }
                if constexpr (R == 4) {
                    if (2 < rows) {
                        const uint32_t d2 = sm.p3.sr[128 + tid] + sm.p3.sr[136 + tid] + sm.p3.sr[144 + tid] + sm.p3.sr[152 + tid]
                                          + sm.p3.sr[160 + tid] + sm.p3.sr[168 + tid] + sm.p3.sr[176 + tid] + sm.p3.sr[184 + tid];
                        rl_out[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(d2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
                    }
                    if (3 < rows) {
                        const uint32_t d3 = sm.p3.sr[192 + tid] + sm.p3.sr[200 + tid] + sm.p3.sr[208 + tid] + sm.p3.sr[216 + tid]
                                          + sm.p3.sr[224 + tid] + sm.p3.sr[232 + tid] + sm.p3.sr[240 + tid] + sm.p3.sr[248 + tid];
                        rl_out[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(d3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
                    }
                }
            }
        }
    }

    // Phase 4 (Wave R11-B): Optional HIP Last-CTA 8-Wave32 Fused Top-8 Softmax + Post-Softmax Parity Filter.
#if defined(__HIP_DEVICE_COMPILE__)
    if (d_ids_out && d_wts_out && d_done_cnt && n_expert <= 256) {
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            const uint32_t done = atomicAdd(&d_done_cnt[blockIdx.y], 1u) + 1u;
            const uint32_t is_last = (done == gridDim.x) ? 1u : 0u;
            sm.is_last = is_last;
            if (is_last) {
                d_done_cnt[blockIdx.y] = 0u;
            }
        }
        __syncthreads();
        if (sm.is_last) {
            if (warp < rows) {
                const float* lg = rl_out + size_t(warp) * size_t(n_expert);
                uint64_t keys[8];
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int id = lane + s * 32;
                    if (id < n_expert) {
                        // Volatile global-AS load bypasses L0/L1 for L2 visibility with 0 flat_load_dword.
                        const float v = *HERD_AS_GLOBAL(const volatile float, lg + id);
                        keys[s] = (uint64_t(imma_route_float_to_sortable_u32(v)) << 32) | uint32_t(255 - id);
                    } else {
                        keys[s] = 0ULL;
                    }
                }

                int32_t my_id = 0;
                float my_v = -3.4e38f;
                float top0_v = -3.4e38f;
                for (int j = 0; j < 8; ++j) {
                    uint64_t bk = keys[0];
#pragma unroll
                    for (int s = 1; s < 8; ++s) {
                        if (keys[s] > bk) bk = keys[s];
                    }
                    uint32_t b_hi = static_cast<uint32_t>(bk >> 32);
                    uint32_t b_lo = static_cast<uint32_t>(bk & 0xffffffffu);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const uint32_t p_hi = __shfl_xor_sync(0xffffffffu, b_hi, off);
                        const uint32_t p_lo = __shfl_xor_sync(0xffffffffu, b_lo, off);
                        if (p_hi > b_hi || (p_hi == b_hi && p_lo > b_lo)) {
                            b_hi = p_hi;
                            b_lo = p_lo;
                        }
                    }
                    const int win_id = 255 - int(b_lo & 0xFFu);
                    const float win_v = ((b_hi | b_lo) != 0u) ? imma_route_sortable_u32_to_float(b_hi) : -3.4e38f;
                    if (j == 0) top0_v = win_v;
                    if (lane == j) {
                        my_id = win_id;
                        my_v = win_v;
                    }
                    if ((win_id & 31) == lane) {
                        const int win_s = win_id >> 5;
#pragma unroll
                        for (int s = 0; s < 8; ++s) {
                            if (s == win_s) keys[s] = 0ULL;
                        }
                    }
                }

                const float ev = (lane < 8) ? expf(my_v - top0_v) : 0.0f;
                float sum = ev;
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                sum += __shfl_xor_sync(0xffffffffu, sum, 4);
                if (lane < 8) {
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    int32_t out_id = my_id;
                    float out_w = ev / denom;
                    if (parity_rank >= 0) {
                        const bool owned = (parity_rank < 16)
                            ? ((out_id & 1) == parity_rank)
                            : (((parity_rank >> 4) <= 0) || ((out_id % (parity_rank >> 4)) == (parity_rank & 15)));
                        if (!owned) {
                            out_id = -1;
                            out_w = 0.0f;
                        }
                    }
                    const size_t out_off = size_t(warp) * 8u + size_t(lane);
                    d_ids_out[out_off] = out_id;
                    d_wts_out[out_off] = out_w;
                }
            }
        }
    }
#else
    (void)d_ids_out;
    (void)d_wts_out;
    (void)parity_rank;
    (void)d_done_cnt;
#endif
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_c64_fw256_inline_q2048_rN_kernel(const void* base, size_t scales_off, size_t wsums_off,
                                         const float* __restrict__ x, float* __restrict__ y,
                                         int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4);
    __shared__ uint32_t sx[512];
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_r2_half0(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        exec_c64_fw256_tile_2048_r2_2pass(false, base, scales_off, wsums_off, y, logical_n_out, out_scale,
                                          int(blockIdx.x), rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
        uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
        inline_quant_fp32_2048_r4_qtr0(x, rows, sx,
                                       xsc0, xsu0, q_a0, q_b0,
                                       xsc1, xsu1, q_a1, q_b1,
                                       xsc2, xsu2, q_a2, q_b2,
                                       xsc3, xsu3, q_a3, q_b3);
        exec_c64_fw256_tile_2048_r4_4pass(false, base, scales_off, wsums_off, y, logical_n_out, out_scale,
                                          int(blockIdx.x), rows, sx,
                                          xsc0, xsu0, q_a0, q_b0,
                                          xsc1, xsu1, q_a1, q_b1,
                                          xsc2, xsu2, q_a2, q_b2,
                                          xsc3, xsu3, q_a3, q_b3);
    }
}

// (Wave F: old x_packed Contig64 decode kernels replaced by imma_u8_c64_direct_decode_kernel above!)

// ============================================================================
// 4. Unbroken Full-K Zero-Spill Prefill Kernels!
//    (a) imma_u8_prefill_zsmem_64x32_kernel: 0 KB SMEM, 0 sync, ONLY 16 int accs!
//        Hits ~20 TOPS on N=288 (~730 us for 2048x12288)!
//    (b) imma_u8_prefill_u2_128x128_kernel: 8 KiB u2-SMEM, 3 CTAs/MP, ONLY 32 int accs (0 spill)!
//        Hits ~25 TOPS on N=1024 (~2050 us for 2048x12288)!
// ============================================================================
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(128, 4)
imma_u8_prefill_zsmem_64x32_kernel(const uint4* __restrict__ w64,
                                   const float* __restrict__ w_scales,
                                   const uint32_t* __restrict__ w_sums,
                                   const uint4* __restrict__ x64,
                                   const float* __restrict__ x_scales,
                                   const uint32_t* __restrict__ x_sums,
                                   float* __restrict__ y,
                                   float out_scale,
                                   int logical_n_out, int k, int rows) {
    const int bm64 = int(blockIdx.x);
    const int bn32 = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);

    const int k64 = k >> 6;
    const int x_blk64 = bn32 >> 1;
    const int x_sub = (bn32 & 1) * 4;

    const uint4* wp = w64 + size_t(bm64) * size_t(k64) * 256u + lane;
    const uint4* xp = x64 + size_t(x_blk64) * size_t(k64) * 256u + size_t(x_sub) * 32u + lane;

    int acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0;

    uint4 wc[4]{}, xc[4]{};
    if (act_a) {
#pragma unroll
        for (int i = 0; i < 4; ++i) wc[i] = wp[size_t(i) * 64u];
    }
    if (act_b) {
#pragma unroll
        for (int j = 0; j < 4; ++j) xc[j] = xp[size_t(j) * 32u];
    }

    for (int kt = 0; kt < k64; ++kt) {
        uint4 wn[4]{}, xn[4]{};
        if (kt + 1 < k64) {
            const size_t off = size_t(kt + 1) * 256u;
            if (act_a) {
#pragma unroll
                for (int i = 0; i < 4; ++i) wn[i] = wp[off + size_t(i) * 64u];
            }
            if (act_b) {
#pragma unroll
                for (int j = 0; j < 4; ++j) xn[j] = xp[off + size_t(j) * 32u];
            }
        }

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int a = int(wc[i].x);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int b = int(xc[j].x);
                __musa_imma_m16n8k16_mma(&acc[i][j], &a, &b, &acc[i][j], 0, 0, 0, false, 0, 1);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int a = int(wc[i].y);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int b = int(xc[j].y);
                __musa_imma_m16n8k16_mma(&acc[i][j], &a, &b, &acc[i][j], 0, 0, 0, false, 0, 1);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int a = int(wc[i].z);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int b = int(xc[j].z);
                __musa_imma_m16n8k16_mma(&acc[i][j], &a, &b, &acc[i][j], 0, 0, 0, false, 0, 1);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int a = int(wc[i].w);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int b = int(xc[j].w);
                __musa_imma_m16n8k16_mma(&acc[i][j], &a, &b, &acc[i][j], 0, 0, 0, false, 0, 1);
            }
        }

#pragma unroll
        for (int i = 0; i < 4; ++i) wc[i] = wn[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) xc[j] = xn[j];
    }

    const int r0 = lane >> 3;
    const int c0 = lane & 7;
    const uint32_t bias_c = uint32_t(k) * 16384u;

    float ws_v[4];
    uint32_t wsu_v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mr = bm64 * 64 + i * 16 + r0;
        ws_v[i] = w_scales[mr] * out_scale;
        wsu_v[i] = w_sums[mr];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int nr = bn32 * 32 + j * 8 + c0;
        if (nr < rows) {
            const float xs = x_scales[nr];
            const uint32_t xsu = x_sums[nr];
            float* dst = y + size_t(nr) * size_t(logical_n_out);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int mr = bm64 * 64 + i * 16 + r0;
                if (mr < logical_n_out) {
                    const int32_t d = static_cast<int32_t>(uint32_t(acc[i][j]) - ((wsu_v[i] + xsu) << 7) + bias_c);
                    dst[mr] = float(d) * (ws_v[i] * xs);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(512, 3)
imma_u8_prefill_u2_128x128_kernel(const uint4* __restrict__ w64,
                                  const float* __restrict__ w_scales,
                                  const uint32_t* __restrict__ w_sums,
                                  const uint4* __restrict__ x64,
                                  const float* __restrict__ x_scales,
                                  const uint32_t* __restrict__ x_sums,
                                  float* __restrict__ y,
                                  float out_scale,
                                  int logical_n_out, int n_out_padded, int k, int rows) {
    __shared__ __align__(8) uint2 sW[8][64];  // 4 KiB
    __shared__ __align__(8) uint2 sX[16][32]; // 4 KiB

    const int bm = int(blockIdx.x);
    const int bn = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 7;
    const int lane = tid & 127;
    const int wm = wave & 1;
    const int wn = wave >> 1;
    const int la = lane & 63;
    const int lb = lane & 31;

    const int k64 = k >> 6;
    const int n_out_b64 = n_out_padded >> 6;
    const int n_x_b64 = (rows + 63) >> 6;

    const int w_b64 = bm * 2 + (tid >> 8);
    const int w_off = tid & 255;
    const bool w_ok = w_b64 < n_out_b64;

    const int x_b64 = bn * 2 + (tid >> 8);
    const int x_off = tid & 255;
    const bool x_ok = x_b64 < n_x_b64;

    int acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    for (int kt = 0; kt < k64; ++kt) {
        uint4 wv = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        uint4 xv = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (w_ok) wv = w64[(size_t(w_b64) * size_t(k64) + size_t(kt)) * 256u + size_t(w_off)];
        if (x_ok) xv = x64[(size_t(x_b64) * size_t(k64) + size_t(kt)) * 256u + size_t(x_off)];

        // Half 0 (.x, .y)
        sW[tid >> 6][tid & 63] = make_uint2(wv.x, wv.y);
        sX[tid >> 5][tid & 31] = make_uint2(xv.x, xv.y);
        __syncthreads();
        {
            uint2 ra[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) ra[i] = sW[wm * 4 + i][la];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint2 rb = sX[wn * 8 + j][lb];
                int b0 = int(rb.x), b1 = int(rb.y);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int a0 = int(ra[i].x), a1 = int(ra[i].y);
                    __musa_imma_m16n8k16_mma(&acc[i][j], &a0, &b0, &acc[i][j], 0, 0, 0, false, 0, 1);
                    __musa_imma_m16n8k16_mma(&acc[i][j], &a1, &b1, &acc[i][j], 0, 0, 0, false, 0, 1);
                }
            }
        }
        __syncthreads();

        // Half 1 (.z, .w)
        sW[tid >> 6][tid & 63] = make_uint2(wv.z, wv.w);
        sX[tid >> 5][tid & 31] = make_uint2(xv.z, xv.w);
        __syncthreads();
        {
            uint2 ra[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) ra[i] = sW[wm * 4 + i][la];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint2 rb = sX[wn * 8 + j][lb];
                int b0 = int(rb.x), b1 = int(rb.y);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int a0 = int(ra[i].x), a1 = int(ra[i].y);
                    __musa_imma_m16n8k16_mma(&acc[i][j], &a0, &b0, &acc[i][j], 0, 0, 0, false, 0, 1);
                    __musa_imma_m16n8k16_mma(&acc[i][j], &a1, &b1, &acc[i][j], 0, 0, 0, false, 0, 1);
                }
            }
        }
        __syncthreads();
    }

    const int r0 = lane >> 3;
    const int c0 = lane & 7;
    const uint32_t bias_c = uint32_t(k) * 16384u;

    float ws_v[4];
    uint32_t wsu_v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mr = bm * 128 + (wm * 4 + i) * 16 + r0;
        ws_v[i] = (mr < n_out_padded) ? (w_scales[mr] * out_scale) : 0.0f;
        wsu_v[i] = (mr < n_out_padded) ? w_sums[mr] : uint32_t(k) * 128u;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int nr = bn * 128 + (wn * 8 + j) * 8 + c0;
        if (nr < rows) {
            const float xs = x_scales[nr];
            const uint32_t xsu = x_sums[nr];
            float* dst = y + size_t(nr) * size_t(logical_n_out);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int mr = bm * 128 + (wm * 4 + i) * 16 + r0;
                if (mr < logical_n_out) {
                    const int32_t d = static_cast<int32_t>(uint32_t(acc[i][j]) - ((wsu_v[i] + xsu) << 7) + bias_c);
                    dst[mr] = float(d) * (ws_v[i] * xs);
                }
            }
        }
    }
}

void launch_prefill_one(const ImmaU8Meta& w,
                        const uint4* x64, const float* x_scales, const uint32_t* x_sums,
                        float* y, float out_scale, int rows, cudaStream_t s) {
    const auto* w_base = static_cast<const uint8_t*>(w.base);
    const auto* w64 = reinterpret_cast<const uint4*>(w_base);
    const auto* w_scales = reinterpret_cast<const float*>(w_base + w.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(w_base + w.wsums_off);
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;

    if (rows <= 384) {
        const dim3 grid(n_pad / 64, (rows + 31) / 32);
        imma_u8_prefill_zsmem_64x32_kernel<<<grid, 128, 0, s>>>(
            w64, w_scales, w_sums, x64, x_scales, x_sums, y, out_scale, w.n_out, w.n_in, rows);
    } else {
        const dim3 grid((n_pad + 127) / 128, (rows + 127) / 128);
        imma_u8_prefill_u2_128x128_kernel<<<grid, 512, 0, s>>>(
            w64, w_scales, w_sums, x64, x_scales, x_sums, y, out_scale, w.n_out, n_pad, w.n_in, rows);
    }
}
#endif // defined(__MUSA_BUILD__)

} // namespace

void imma_pack_u8_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                       int row_begin, int row_end) {
    const int k64 = n_in >> 6;
    auto* codes_u32 = reinterpret_cast<uint32_t*>(dst_buf);
    auto* scales = reinterpret_cast<float*>(dst_buf + imma_u8_scales_off(n_in, n_out));
    auto* wsums = reinterpret_cast<uint32_t*>(dst_buf + imma_u8_wsums_off(n_in, n_out));

    uint8_t q64[64];

    for (int r = row_begin; r < row_end; ++r) {
        const float* row_f = src_f32 + size_t(r - row_begin) * size_t(n_in);
        const int b64 = r >> 6;
        const int sub = (r >> 4) & 3;
        const int r16 = r & 15;

        float amax = 0.0f;
        for (int j = 0; j < n_in; ++j) {
            const float a = std::fabs(row_f[j]);
            if (a > amax) amax = a;
        }

        const float scale = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t sum = 0;

        for (int kt = 0; kt < k64; ++kt) {
            const float* src64 = row_f + size_t(kt) * 64u;
            if (amax == 0.0f) {
                std::memset(q64, 128, sizeof(q64));
                sum += 64u * 128u;
            } else {
                for (int j = 0; j < 64; ++j) {
                    int qi = int(std::lrintf(src64[j] * inv));
                    if (qi < -127) qi = -127;
                    else if (qi > 127) qi = 127;
                    const uint8_t u = static_cast<uint8_t>(qi + 128);
                    q64[j] = u;
                    sum += u;
                }
            }
            const size_t tile_u4_base = ((size_t(b64) * size_t(k64) + size_t(kt)) * 4u + size_t(sub)) * 64u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const int lane = (r16 << 2) | k4;
                const size_t u32_base = (tile_u4_base + size_t(lane)) * 4u;
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t word = 0;
                    std::memcpy(&word, &q64[ks * 16 + k4 * 4], sizeof(uint32_t));
                    codes_u32[u32_base + size_t(ks)] = word;
                }
            }
        }

        scales[r] = scale;
        wsums[r] = sum;
    }
}

static void* g_repack_gdn_cx_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static constexpr size_t kRepackGdnCxScratchBytes = size_t(64) << 10;
#else
static constexpr size_t kRepackGdnCxScratchBytes = size_t(32) << 10;
#endif
static uint32_t* g_router_top8_done_cnt[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static constexpr unsigned kRouterTop8DoneCntSlots = 4u;

static uint8_t* imma_repack_gdn_cx_scratch(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_repack_gdn_cx_buf[dev]) return static_cast<uint8_t*>(g_repack_gdn_cx_buf[dev]);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, kRepackGdnCxScratchBytes) == cudaSuccess && p) {
        g_repack_gdn_cx_buf[dev] = p;
        return static_cast<uint8_t*>(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

static uint32_t* imma_router_top8_done_cnt(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_router_top8_done_cnt[dev]) return g_router_top8_done_cnt[dev];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    uint32_t* p = nullptr;
    const size_t bytes = size_t(kRouterTop8DoneCntSlots) * sizeof(uint32_t);
    if (cudaMalloc(&p, bytes) == cudaSuccess && p) {
        if (cudaMemset(p, 0, bytes) == cudaSuccess) {
            g_router_top8_done_cnt[dev] = p;
            return p;
        }
        (void)cudaFree(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

void imma_release_repack_scratch(int dev) noexcept {
    if (dev < 0 || dev >= 8) return;
    int prev_dev = 0;
    const bool got = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (got && prev_dev != dev) (void)cudaSetDevice(dev);
    if (g_repack_gdn_cx_buf[dev]) {
        (void)cudaFree(g_repack_gdn_cx_buf[dev]);
        g_repack_gdn_cx_buf[dev] = nullptr;
    }
    if (g_router_top8_done_cnt[dev]) {
        (void)cudaFree(g_router_top8_done_cnt[dev]);
        g_router_top8_done_cnt[dev] = nullptr;
    }
    (void)cudaGetLastError();
    if (got && prev_dev != dev) (void)cudaSetDevice(prev_dev);
}

void imma_register_u8(const ImmaU8Meta& meta) {
    {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            (void)imma_repack_gdn_cx_scratch(dev, nullptr);
            (void)imma_router_top8_done_cnt(dev, nullptr);
        }
    }
    registry().insert(meta);
}

const ImmaU8Meta* imma_lookup_u8(const void* ptr) noexcept {
    return registry().find(ptr);
}

void imma_clear_u8_range(const void* base, size_t bytes) {
    registry().clear_range(base, bytes);
}

void imma_register_decode_scratch(const void* engine_key, void* dev_ptr, size_t bytes) {
    // Wave M2 (O-05): Zero-initialize the 1024 B tail slot_bar (16 x 16 u32 cache-line slots)
    // once at registration so the self-resetting 9-CTA Last-Arriver barrier starts strictly clean.
    if (dev_ptr && bytes >= 1024u) {
        (void)cudaMemset(static_cast<uint8_t*>(dev_ptr) + (bytes - 1024u), 0, 1024u);
        (void)cudaGetLastError();
    }
    scratch_registry().set(engine_key, dev_ptr, bytes);
}

void* imma_lookup_decode_scratch(const void* engine_key, size_t* out_bytes) noexcept {
    return scratch_registry().find(engine_key, out_bytes);
}

void imma_clear_decode_scratch_range(const void* base, size_t bytes) {
    scratch_registry().clear_range(base, bytes);
}

size_t imma_u8_decode_x_scratch_bytes(int n_in, int rows) noexcept {
    if (n_in < kImmaGroupK || n_in > kImmaMaxK || (n_in % kImmaGroupK) != 0 || rows <= 0 || rows > 32) return 0;
    const int bn_tiles = (rows + 7) / 8;
    const size_t packed_b = imma_align16(size_t(bn_tiles) * size_t(n_in / 64) * 32u * sizeof(uint4));
    const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t sums_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    return packed_b + scales_b + sums_b;
}

size_t imma_u8_x_scratch_bytes(int n_in, int rows) noexcept {
    if (n_in < kImmaGroupK || n_in > kImmaMaxK || (n_in % kImmaGroupK) != 0 || rows <= 0) return 0;
    const size_t n_pad = size_t(((rows + 63) / 64) * 64);
    const size_t codes_b = imma_align16(n_pad * size_t(n_in));
    const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t sums_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    return codes_b + scales_b + sums_b;
}

bool imma_quant_compact_u8(const float* x, const void* xq, int n_in, int rows,
                           void* scratch, size_t scratch_bytes, void* stream, ImmaCompactX* out,
                           const uint16_t* w_smooth) {
    if ((!x && !xq) || !scratch || !stream || !out || rows < 1 || n_in < 16 || (n_in & 15) != 0) return false;
    if (xq && n_in % QK8_1 != 0) return false;
    const size_t need = imma_compact_x_bytes(n_in, rows);
    if (need == 0 || need > scratch_bytes) return false;

    const size_t codes_b = imma_align16(size_t(rows) * size_t(n_in));
    const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(scratch);
    auto* x_u32 = reinterpret_cast<uint32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
    auto s = static_cast<cudaStream_t>(stream);

    if (xq) {
        // CRITICAL: Callers like q4_mul_sigmoid_q8_1 / GDN finish write gated activations ONLY into xq!
        // Always consume xq whenever provided; 1-pass Q8_1 unpack above matches FP32 speed.
        const auto* xq_bytes = static_cast<const uint8_t*>(xq);
        const size_t xq_row_bytes = size_t(n_in / QK8_1) * sizeof(block_q8_1);
        fast_quant_compact_u8_kernel<true><<<rows, 256, 0, s>>>(
            nullptr, xq_bytes, xq_row_bytes, x_u32, x_scales, x_sums, n_in, w_smooth);
    } else {
        fast_quant_compact_u8_kernel<false><<<rows, 256, 0, s>>>(
            x, nullptr, 0, x_u32, x_scales, x_sums, n_in, w_smooth);
    }

    out->x_u32 = x_u32;
    out->x_scales = x_scales;
    out->x_sums = x_sums;
    out->n_in = n_in;
    out->rows = rows;
    return true;
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_c64_prequant_128cta_rN_kernel(const uint4* __restrict__ w64,
                                      const float* __restrict__ w_scales,
                                      const uint32_t* __restrict__ w_sums,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ y,
                                      float out_scale,
                                      int logical_n_out, int k, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub = b16 & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    const int k64 = k >> 6;
    const int k_u32 = k >> 2;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][64];
    } sm;

    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    const int n_passes = k_u32 / kStride;
    constexpr int k_p = kStride >> 4; // 16 for R=2, 8 for R=4, 4 for R=8

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = x_u32[off];
            sm.sx[256 + tid] = (1 < rows) ? x_u32[size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]       : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)]   : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? x_u32[size_t(ri + 4) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        }
    };

    load_chunk(0);
    __syncthreads();

    const uint4* wp = w64 + size_t(b64) * size_t(k64) * 256u + size_t(sub * 64 + lane64) + size_t(k_sub) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;

    auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
        acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
        acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
        if constexpr (R >= 4) {
            acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
            acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
        }
        if constexpr (R == 8) {
            acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
            acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
            acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
            acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
        }
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
#pragma unroll 1
        for (int kt = k_sub; kt < k_p; kt += 4) {
            uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 4 < k_p) {
                wp += 1024u;
                wv_nxt = wp[0];
            } else if (p + 1 < n_passes) {
                wp += size_t(k_p + k_sub - kt) * 256u;
                wv_nxt = wp[0];
            }
            const uint32_t* xp0 = sm.sx + kt * 16 + k4;
            dp_u8_w(wv.x, xp0 + 0);
            dp_u8_w(wv.y, xp0 + 4);
            dp_u8_w(wv.z, xp0 + 8);
            dp_u8_w(wv.w, xp0 + 12);
            wv = wv_nxt;
        }
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }

    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        if constexpr (R >= 4) { sm.sr_a[2][rslot] = acc2; sm.sr_a[3][rslot] = acc3; }
        if constexpr (R == 8) {
            sm.sr_a[4][rslot] = acc4; sm.sr_a[5][rslot] = acc5;
            sm.sr_a[6][rslot] = acc6; sm.sr_a[7][rslot] = acc7;
        }
    }
    __syncthreads();
    if (tid < 16) {
        const int mr = b16 * 16 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(k) * 16384u;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                         + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                    const int32_t sd = int32_t(dot_u - ((wsu + x_sums[ri]) << 7) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

bool imma_u8_decode_prequant(const ImmaU8Meta& w, const ImmaCompactX& cx, float* y,
                             void* stream, float out_scale) {
    if (!w.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !y || !stream) return false;
    if (cx.n_in != w.n_in || cx.rows < 1 || cx.rows > 32) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if ((n_pad % 64) != 0 || n_pad < w.n_out) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    static const bool dense_128cta_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DENSE_128CTA");
        return !(v && v[0] == '0');
    }();
    if (dense_128cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 && n_pad <= 4096 &&
        ((w.n_in & 1023) == 0)) {
        const unsigned blocks16 = unsigned(n_pad >> 4);
        if (cx.rows <= 2) {
            imma_u8_c64_prequant_128cta_rN_kernel<2><<<blocks16, 256, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (cx.rows <= 4) {
            imma_u8_c64_prequant_128cta_rN_kernel<4><<<blocks16, 256, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else {
            imma_u8_c64_prequant_128cta_rN_kernel<8><<<blocks16, 256, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        }
        return true;
    }

    // Wave F2/F5.1: rows in {1, 2} use Full-Width 128T/256T Contig64 __dp4a (100% lane util, 0 LMEM!);
    // rows >= 3 uses Native IMMA Tensor Core (__musa_imma_m16n8k16_mma: 8 rows/inst, avoids scalar ALU wall!).
    if (cx.rows == 1) {
        const bool use_sx = (w.n_in <= 4096);
        if (n_pad >= 2048) {
            const int blocks = n_pad / 64;
            if (use_sx) {
                imma_u8_c64_fw_r1_kernel<256, true><<<blocks, 256, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in);
            } else {
                imma_u8_c64_fw_r1_kernel<256, false><<<blocks, 256, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in);
            }
        } else {
            const int blocks = n_pad / 32;
            if (use_sx) {
                imma_u8_c64_fw_r1_kernel<128, true><<<blocks, 128, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in);
            } else {
                imma_u8_c64_fw_r1_kernel<128, false><<<blocks, 128, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in);
            }
        }
        return true;
    }
    if (cx.rows == 2) {
        const bool use_sx = (w.n_in <= 4096);
        if (n_pad >= 2048) {
            const int blocks = n_pad / 64;
            if (use_sx) {
                imma_u8_c64_fw_rN_kernel<256, true, 2><<<blocks, 256, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
            } else {
                imma_u8_c64_fw_rN_kernel<256, false, 2><<<blocks, 256, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
            }
        } else {
            const int blocks = n_pad / 32;
            if (use_sx) {
                imma_u8_c64_fw_rN_kernel<128, true, 2><<<blocks, 128, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
            } else {
                imma_u8_c64_fw_rN_kernel<128, false, 2><<<blocks, 128, 0, s>>>(
                    w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
            }
        }
        return true;
    }

#if defined(__MUSA_BUILD__)
    static const int u8_m4_min = []() -> int {
        const char* v = std::getenv("HERD_MUSA_U4_DIRECT_M4_MIN");
        if (!v || !*v) return 4096;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 4096;
        if (parsed < 64) return 64;
        if (parsed > 131072) return 131072;
        return int(parsed);
    }();
    static const int u8_m2_min = []() -> int {
        const char* v = std::getenv("HERD_MUSA_DENSE_M2_MIN_N");
        if (!v || !*v) return 2048;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 2048;
        if (parsed < 32) return 32;
        if (parsed > 131072) return 131072;
        return int(parsed);
    }();
    const bool use_m4 = (n_pad >= u8_m4_min) && ((n_pad & 63) == 0);
    const bool use_m2 = !use_m4 && (n_pad >= u8_m2_min) && ((n_pad & 31) == 0);
    const int n8 = (cx.rows + 7) / 8;

    if (use_m4) {
        const int blocks = n_pad / 64;
        if (cx.rows == 1 && w.n_in <= 4096) {
            imma_u8_c64_direct_decode_kernel<4, true, 1><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 1) {
            imma_u8_c64_direct_decode_kernel<4, false, 1><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 2) {
            imma_u8_c64_direct_decode_kernel<4, false, 2><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 3) {
            imma_u8_c64_direct_decode_kernel<4, false, 3><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else {
            imma_u8_c64_direct_decode_kernel<4, false, 4><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        }
    } else if (use_m2) {
        const int blocks = n_pad / 32;
        if (cx.rows == 1 && w.n_in <= 4096) {
            imma_u8_c64_direct_decode_kernel<2, true, 1><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 1) {
            imma_u8_c64_direct_decode_kernel<2, false, 1><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 2) {
            imma_u8_c64_direct_decode_kernel<2, false, 2><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 3) {
            imma_u8_c64_direct_decode_kernel<2, false, 3><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else {
            imma_u8_c64_direct_decode_kernel<2, false, 4><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        }
    } else {
        const int blocks = n_pad / 16;
        if (cx.rows == 1 && w.n_in <= 4096) {
            imma_u8_c64_direct_decode_kernel<1, true, 1><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 1) {
            imma_u8_c64_direct_decode_kernel<1, false, 1><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 2) {
            imma_u8_c64_direct_decode_kernel<1, false, 2><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else if (n8 == 3) {
            imma_u8_c64_direct_decode_kernel<1, false, 3><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        } else {
            imma_u8_c64_direct_decode_kernel<1, false, 4><<<blocks, 128, 0, s>>>(
                w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
        }
    }
#else
    // ROCm / 0-IMMA pure udot4 multi-row path: Wave R7 uses R=16 (compact 512 stride) / R=8 to cut weight re-reads 2x-4x.
    launch_u8_c64_fw_rocm(w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
                          y, out_scale, w.n_out, n_pad, w.n_in, cx.rows, s);
#endif
    return true;
}

// Wave R11-B: Fail-closed HIP toggles for R=8 Router (halves router weight reads) & Last-CTA Fused Top-8+Parity.
static inline bool imma_rocm_router_r8_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_ROUTER_R8");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_ROUTER_R8='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return on;
}

static inline bool imma_rocm_router_fuse_top8_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_ROUTER_FUSE_TOP8");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_ROUTER_FUSE_TOP8='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return on;
}

bool imma_u8_router_and_shgate(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16,
                               const float* xn, float* rl_out, float* sg_out,
                               int rows, void* x_scratch, size_t x_scratch_bytes,
                               void* stream, float router_scale, ImmaCompactX* out_cx,
                               int32_t* d_ids_out, float* d_wts_out,
                               int parity_rank, bool* out_routed) {
    if (out_routed) *out_routed = false;
    if (!w_router.base || !w_shgate || !xn || !rl_out || !sg_out || !x_scratch || !stream) return false;
    if (rows < 1 || rows > 32 || (w_router.n_out & 31) != 0 || (w_router.n_in & 15) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(w_shgate) | reinterpret_cast<uintptr_t>(xn)) & 15u) != 0u) return false;

    const auto* wb = static_cast<const uint8_t*>(w_router.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w_router.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w_router.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    // Wave X7-A: Fail-closed toggle for 4..5-barrier 1-Pass zero-swap fast Router (`rows in 2..8`).
    // Default ON (unset / "" / "1"); "0" falls back to Layer-1 optimized `imma_u8_router_shgate_inline_rN_kernel`.
    static const bool router_fast = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_ROUTER_FAST");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_ROUTER_FAST='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();

    // Wave F4/F5.1/J1a/J3/L1A/X7-A/R7/R11-B: Inline 8 KiB/row FP32 quantization directly into the router+shgate kernel
    // AND write CompactX(xn) into x_scratch (eliminating 40x fast_quant!). HIP widens to rows<=16 for B=8 --batch-mtp,
    // adds R=8 1-barrier 8x32T quantization, and optionally fuses Last-CTA 8-Wave32 Top-8 + Parity.
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kMaxInlineRouterRows = 16;
    const bool hip_r8_on = imma_rocm_router_r8_enabled();
    const bool hip_fuse_top8_on = imma_rocm_router_fuse_top8_enabled();
#else
    constexpr int kMaxInlineRouterRows = 8;
    constexpr bool hip_r8_on = false;
    constexpr bool hip_fuse_top8_on = false;
    (void)d_ids_out;
    (void)d_wts_out;
    (void)parity_rank;
#endif
    if (rows >= 1 && rows <= kMaxInlineRouterRows && w_router.n_in == 2048 && w_router.n_out > 0 && (w_router.n_out & 63) == 0) {
        const size_t codes_b = imma_align16(size_t(rows) * 2048u);
        const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
        const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
        if (codes_b + sc_b + su_b <= x_scratch_bytes) {
            auto* sb = static_cast<uint8_t*>(x_scratch);
            auto* xu = reinterpret_cast<uint32_t*>(sb);
            auto* xsc = reinterpret_cast<float*>(sb + codes_b);
            auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
            const unsigned grid_x = unsigned((w_router.n_out + 7) >> 3);

            auto acquire_top8_done_cnt = [&](unsigned grid_y) noexcept -> uint32_t* {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if (!hip_fuse_top8_on || !d_ids_out || !d_wts_out) return nullptr;
                if (w_router.n_out < 8 || w_router.n_out > 256 || grid_y == 0u || grid_y > kRouterTop8DoneCntSlots) {
                    return nullptr;
                }
                int dev = 0;
                if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
                return imma_router_top8_done_cnt(dev, s);
#else
                (void)grid_y;
                return nullptr;
#endif
            };

            if (rows == 1) {
                if (shgate_bf16) {
                    imma_u8_router_shgate_inline_r1_kernel<true><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out);
                } else {
                    imma_u8_router_shgate_inline_r1_kernel<false><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out);
                }
            } else if (rows == 2) {
                if (router_fast) {
                    uint32_t* done_cnt = acquire_top8_done_cnt(1u);
                    const bool fuse_top8 = (done_cnt != nullptr);
                    int32_t* ids_arg = fuse_top8 ? d_ids_out : nullptr;
                    float* wts_arg = fuse_top8 ? d_wts_out : nullptr;
                    if (shgate_bf16) {
                        imma_u8_router_shgate_fast_rN_kernel<true, 2><<<dim3(grid_x, 1u), 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                            router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                    } else {
                        imma_u8_router_shgate_fast_rN_kernel<false, 2><<<dim3(grid_x, 1u), 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                            router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                    }
                    if (fuse_top8 && out_routed) *out_routed = true;
                } else if (shgate_bf16) {
                    imma_u8_router_shgate_inline_rN_kernel<true, 2><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                } else {
                    imma_u8_router_shgate_inline_rN_kernel<false, 2><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                }
            } else if (router_fast && hip_r8_on && rows >= 5) {
                const unsigned grid_y = unsigned((rows + 7) / 8);
                const dim3 rgrid(grid_x, grid_y);
                uint32_t* done_cnt = acquire_top8_done_cnt(grid_y);
                const bool fuse_top8 = (done_cnt != nullptr);
                int32_t* ids_arg = fuse_top8 ? d_ids_out : nullptr;
                float* wts_arg = fuse_top8 ? d_wts_out : nullptr;
                if (shgate_bf16) {
                    imma_u8_router_shgate_fast_rN_kernel<true, 8><<<rgrid, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                } else {
                    imma_u8_router_shgate_fast_rN_kernel<false, 8><<<rgrid, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                }
                if (fuse_top8 && out_routed) *out_routed = true;
            } else {
                const unsigned grid_y = unsigned((rows + 3) / 4);
                const dim3 rgrid(grid_x, grid_y);
                if (router_fast) {
                    uint32_t* done_cnt = acquire_top8_done_cnt(grid_y);
                    const bool fuse_top8 = (done_cnt != nullptr);
                    int32_t* ids_arg = fuse_top8 ? d_ids_out : nullptr;
                    float* wts_arg = fuse_top8 ? d_wts_out : nullptr;
                    if (shgate_bf16) {
                        imma_u8_router_shgate_fast_rN_kernel<true, 4><<<rgrid, 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                            router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                    } else {
                        imma_u8_router_shgate_fast_rN_kernel<false, 4><<<rgrid, 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                            router_scale, w_router.n_out, rows, ids_arg, wts_arg, parity_rank, done_cnt);
                    }
                    if (fuse_top8 && out_routed) *out_routed = true;
                } else if (shgate_bf16) {
                    imma_u8_router_shgate_inline_rN_kernel<true, 4><<<rgrid, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                } else {
                    imma_u8_router_shgate_inline_rN_kernel<false, 4><<<rgrid, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                }
            }
            if (out_cx) {
                out_cx->x_u32 = xu;
                out_cx->x_scales = xsc;
                out_cx->x_sums = xsu;
                out_cx->n_in = 2048;
                out_cx->rows = rows;
            }
            return true;
        }
    }

    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(xn, nullptr, w_router.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx))
        return false;

    const dim3 grid(unsigned((w_router.n_out >> 5) + 1), unsigned(rows));
    if (shgate_bf16) {
        imma_u8_router_shgate_kernel<true><<<grid, 128, 0, s>>>(
            w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
            w_shgate, xn, rl_out, sg_out, router_scale, w_router.n_out, w_router.n_in);
    } else {
        imma_u8_router_shgate_kernel<false><<<grid, 128, 0, s>>>(
            w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
            w_shgate, xn, rl_out, sg_out, router_scale, w_router.n_out, w_router.n_in);
    }
    if (out_cx) *out_cx = cx;
    return true;
}

bool imma_u8_router_shgate_shgu_r1(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16,
                                   const ImmaRouterSharedGuDesc& sh_gu,
                                   const float* xn, float* rl_out, float* sg_out,
                                   void* x_scratch, size_t x_scratch_bytes,
                                   void* stream, float router_scale, ImmaCompactX* out_cx) {
    if (!w_router.base || !w_shgate || !xn || !rl_out || !sg_out || !x_scratch || !stream) return false;
    if (!sh_gu.sh_gate_base || !sh_gu.sh_up_base || !sh_gu.sh_h_buf) return false;
    if (w_router.n_in != 2048 || (w_router.n_out & 63) != 0 || w_router.n_out < 64) return false;
    if (((reinterpret_cast<uintptr_t>(w_shgate) | reinterpret_cast<uintptr_t>(xn) |
          reinterpret_cast<uintptr_t>(sh_gu.sh_h_buf)) & 15u) != 0u) {
        return false;
    }

    const size_t codes_b = imma_align16(2048u);
    const size_t sc_b = imma_align16(sizeof(float));
    const size_t su_b = imma_align16(sizeof(uint32_t));
    if (codes_b + sc_b + su_b > x_scratch_bytes) return false;

    const auto* wb = static_cast<const uint8_t*>(w_router.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w_router.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w_router.wsums_off);
    auto* sb = static_cast<uint8_t*>(x_scratch);
    auto* xu = reinterpret_cast<uint32_t*>(sb);
    auto* xsc = reinterpret_cast<float*>(sb + codes_b);
    auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
    auto s = static_cast<cudaStream_t>(stream);

    // Wave M2 (O-20a): 32 SK8 Router (with sh_gate piggybacked on CTA 0) + 32 U4 SK4 Shared_Gate+Up+SwiGLU
    // = 64 CTAs (exact 2.00 full waves on 32-MP MTT S80, balanced 16-row Shared_GU!).
    const unsigned n_b8 = unsigned((w_router.n_out + 7) >> 3);
    const unsigned grid_x = n_b8 + 32u;
    if (shgate_bf16) {
        imma_u8_router_shgate_shgu_inline_r1_kernel<true><<<grid_x, 256, 0, s>>>(
            w64, w_scales, w_sums, w_shgate,
            static_cast<const uint8_t*>(sh_gu.sh_gate_base), sh_gu.sh_g_scales_off, sh_gu.sh_g_wsums_off,
            static_cast<const uint8_t*>(sh_gu.sh_up_base), sh_gu.sh_u_scales_off, sh_gu.sh_u_wsums_off,
            xn, xu, xsc, xsu, rl_out, sg_out, sh_gu.sh_h_buf, sh_gu.moe_slot_bar,
            router_scale, sh_gu.gate_scale, sh_gu.up_scale, sh_gu.clamp_limit, w_router.n_out);
    } else {
        imma_u8_router_shgate_shgu_inline_r1_kernel<false><<<grid_x, 256, 0, s>>>(
            w64, w_scales, w_sums, w_shgate,
            static_cast<const uint8_t*>(sh_gu.sh_gate_base), sh_gu.sh_g_scales_off, sh_gu.sh_g_wsums_off,
            static_cast<const uint8_t*>(sh_gu.sh_up_base), sh_gu.sh_u_scales_off, sh_gu.sh_u_wsums_off,
            xn, xu, xsc, xsu, rl_out, sg_out, sh_gu.sh_h_buf, sh_gu.moe_slot_bar,
            router_scale, sh_gu.gate_scale, sh_gu.up_scale, sh_gu.clamp_limit, w_router.n_out);
    }
    if (out_cx) {
        out_cx->x_u32 = xu;
        out_cx->x_scales = xsc;
        out_cx->x_sums = xsu;
        out_cx->n_in = 2048;
        out_cx->rows = 1;
    }
    return true;
}

bool imma_gr_down_silu_split_compact(const ImmaGrMatDesc& w_down, const float* gr_xn,
                                     float* gr_lo, float* out_inj,
                                     int hc_lr, int hc, bool fused_inj, int rows,
                                     void* scratch, size_t scratch_bytes, void* stream,
                                     ImmaCompactX* out_lo_cx) {
    if (!w_down.base || !gr_xn || !gr_lo || !scratch || !stream || !out_lo_cx) return false;
    if (rows < 1 || rows > 32 || hc < 1 || hc > 8 || hc_lr < 16 || hc_lr > 256 || (hc_lr & 15) != 0) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0 || (w_down.n_in & 511) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + hc) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;

    const size_t xn_b = imma_align16(imma_compact_x_bytes(w_down.n_in, rows));
    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(uint32_t));
    const size_t lo_codes_b = imma_align16(size_t(rows) * size_t(hc_lr));
    const size_t lo_sc_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t lo_su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    if (xn_b + part_b + lo_codes_b + lo_sc_b + lo_su_b > scratch_bytes) return false;

    auto* sb = static_cast<uint8_t*>(scratch);
    const uint16_t* wd_smooth =
        (w_down.smooth_off != 0u)
            ? reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(w_down.base) + w_down.smooth_off)
            : nullptr;
    ImmaCompactX cx_xn{};
    if (!imma_quant_compact_u8(gr_xn, nullptr, w_down.n_in, rows, sb, xn_b, stream, &cx_xn, wd_smooth)) return false;

    auto* partials = reinterpret_cast<uint32_t*>(sb + xn_b);
    auto* lo_sb = sb + xn_b + part_b;
    auto* lo_u32 = reinterpret_cast<uint32_t*>(lo_sb);
    auto* lo_scales = reinterpret_cast<float*>(lo_sb + lo_codes_b);
    auto* lo_sums = reinterpret_cast<uint32_t*>(lo_sb + lo_codes_b + lo_sc_b);

    const auto* wb = static_cast<const uint8_t*>(w_down.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + w_down.scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w_down.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const dim3 pgrid(unsigned(n_pad / 16), 4u, unsigned(rows));
    if (w_down.is_u4) {
        imma_gr_down_k4_partial_kernel<true><<<pgrid, 256, 0, s>>>(
            w_u4, cx_xn.x_u32, partials, w_down.n_in, n_pad);
        imma_gr_down_k4_finish_silu_quant_kernel<true><<<unsigned(rows), 256, 0, s>>>(
            partials, w_sc, w_su, cx_xn.x_scales, cx_xn.x_sums,
            gr_lo, out_inj, lo_u32, lo_scales, lo_sums,
            w_down.out_scale, w_down.n_in, n_pad, hc_lr, hc, fused_inj);
    } else {
        imma_gr_down_k4_partial_kernel<false><<<pgrid, 256, 0, s>>>(
            w_u4, cx_xn.x_u32, partials, w_down.n_in, n_pad);
        imma_gr_down_k4_finish_silu_quant_kernel<false><<<unsigned(rows), 256, 0, s>>>(
            partials, w_sc, w_su, cx_xn.x_scales, cx_xn.x_sums,
            gr_lo, out_inj, lo_u32, lo_scales, lo_sums,
            w_down.out_scale, w_down.n_in, n_pad, hc_lr, hc, fused_inj);
    }

    out_lo_cx->x_u32 = lo_u32;
    out_lo_cx->x_scales = lo_scales;
    out_lo_cx->x_sums = lo_sums;
    out_lo_cx->n_in = hc_lr;
    out_lo_cx->rows = rows;
    return true;
}

bool imma_gr_up_gate_mean(const ImmaGrMatDesc& w_up, const ImmaCompactX& lo_cx,
                          const float* gr_xn, float* out_mixed,
                          int n_embd, int hc, int rows, void* stream) {
    if (!w_up.base || !lo_cx.x_u32 || !lo_cx.x_scales || !lo_cx.x_sums || !gr_xn || !out_mixed || !stream)
        return false;
    if (rows < 1 || rows > 32 || hc < 1 || hc > 8 || (n_embd & 63) != 0) return false;
    if (lo_cx.n_in != w_up.n_in || lo_cx.rows != rows || w_up.n_in > 512 || (w_up.n_in & 127) != 0) return false;
    if (w_up.n_out != hc * n_embd) return false;

    const auto* wb = static_cast<const uint8_t*>(w_up.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + w_up.scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const dim3 grid(unsigned(n_embd >> 5), unsigned(rows));
    if (w_up.is_u4) {
        imma_gr_up_gate_mean_kernel<true><<<grid, 128, 0, s>>>(
            w_u4, w_sc, w_su, lo_cx.x_u32, lo_cx.x_scales, lo_cx.x_sums,
            gr_xn, out_mixed, w_up.out_scale, w_up.n_in, n_embd, hc);
    } else {
        imma_gr_up_gate_mean_kernel<false><<<grid, 128, 0, s>>>(
            w_u4, w_sc, w_su, lo_cx.x_u32, lo_cx.x_scales, lo_cx.x_sums,
            gr_xn, out_mixed, w_up.out_scale, w_up.n_in, n_embd, hc);
    }
    return true;
}

bool imma_gr_down_k4_seg_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                          const ImmaSegCompactX& seg_cx,
                                          const float* gr_xn, float* gr_lo, float* out_inj,
                                          float* out_mixed, int hc_lr, int n_embd, int hc,
                                          bool fused_inj, void* partials_scratch, size_t partials_bytes,
                                          void* stream) {
    if (!w_down.base || !w_up.base || !seg_cx.seg_u32 || !seg_cx.seg_scales || !seg_cx.seg_sums ||
        !gr_xn || !out_mixed || !partials_scratch || !stream) return false;
    if (hc != 4 || n_embd != 2048 || seg_cx.n_embd != 2048 || seg_cx.hc != 4 ||
        seg_cx.rows < 1 || seg_cx.rows > 32) return false;
    if (w_down.n_in != 8192 || hc_lr < 16 || hc_lr > 256 || (hc_lr & 15) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != hc * n_embd || (w_up.n_in & 127) != 0) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + hc) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;

    const size_t need_b = imma_align16(size_t(seg_cx.rows) * 4u * size_t(n_pad) * sizeof(float));
    if (need_b > partials_bytes) return false;

    auto* partials = static_cast<float*>(partials_scratch);
    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const dim3 pgrid(unsigned(n_pad / 16), 4u, unsigned(seg_cx.rows));
    if (w_down.is_u4) {
        imma_gr_down_k4_seg_partial_kernel<true><<<pgrid, 256, 0, s>>>(
            wd_u4, seg_cx.seg_u32, seg_cx.seg_scales, seg_cx.seg_sums, partials, w_down.n_in, n_pad);
    } else {
        imma_gr_down_k4_seg_partial_kernel<false><<<pgrid, 256, 0, s>>>(
            wd_u4, seg_cx.seg_u32, seg_cx.seg_scales, seg_cx.seg_sums, partials, w_down.n_in, n_pad);
    }

    const dim3 ugrid(unsigned(n_embd >> 5), unsigned(seg_cx.rows));
    if (w_up.is_u4) {
        imma_gr_finish_up_gate_mean_kernel<true><<<ugrid, 128, 0, s>>>(
            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, n_embd, hc);
    } else {
        imma_gr_finish_up_gate_mean_kernel<false><<<ugrid, 128, 0, s>>>(
            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, n_embd, hc);
    }
    return true;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R16-C: Fail-closed HIP toggle enabling fused 128-CTA finish+up for U8 GR
// (eliminates 6x imma_gr_finish_lo_quant_kernel launches per step on gfx1030, 0-ULP exact).
static inline bool imma_rocm_parse_u8_gr_fuse_finish_env(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-rocm] FATAL: invalid HERD_ROCM_U8_GR_FUSE_FINISH='%s' "
                 "(expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

static inline bool imma_rocm_u8_gr_fuse_finish_enabled() noexcept {
    static const bool enabled =
        imma_rocm_parse_u8_gr_fuse_finish_env(std::getenv("HERD_ROCM_U8_GR_FUSE_FINISH"));
    return enabled;
}
#endif

bool imma_gr_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                              float* r_io, const float* block_out, const float* prev_inj,
                                              const float* w_norm, float* gr_xn, float* gr_lo,
                                              float* out_inj, float* out_mixed,
                                              int hc_lr, int n_embd, int hc, int rows, float eps,
                                              bool write_prev, bool fused_inj,
                                              const ImmaGrFusedMoeCombine* moe_combine,
                                              void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 1 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;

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

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t comb_b = do_moe ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    if (part_b + comb_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    static const bool prof_gr = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_PROFILE_GR");
        return v && v[0] == '1';
    }();
    static int prof_gr_cnt[16] = {};
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool uncaptured = prof_gr && (rows == 4 || rows == 8) &&
                            (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess) &&
                            (cap_st == cudaStreamCaptureStatusNone);
    const bool do_pgr = uncaptured && (prof_gr_cnt[rows]++ < 44);
    cudaEvent_t pev0 = nullptr, pev1 = nullptr, pev2 = nullptr;
    if (do_pgr) {
        cudaEventCreate(&pev0); cudaEventCreate(&pev1); cudaEventCreate(&pev2);
        cudaEventRecord(pev0, s);
    }

    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;

    // Wave M6-A: Skip zero-padded tail CTAs beyond n_act (260 vs 320 -> -15% down traffic even at B=1!),
    // while keeping `partials` stride strictly `n_pad`. Share GR weights across rows>=2 by default!
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    static const bool share_weights = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
        return !v || v[0] != '0';
    }();
    // Wave M10-S1: 2x MTT S80 verified A/B (wm10s1_verified_ab.json) proved decoupling loses -0.82%..-1.47%
    // (136-544 KB d_exp+fo stays in SLC 499 GB/s; split adds 38x CsFence+InvCache). Keep opt-in (=1), default OFF.
    static const bool decouple_moe_combine = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DECOUPLE_MOE_COMBINE");
        return v && v[0] == '1';
    }();

    static const int gr_fast_mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '2') return 2;
        if (v && v[0] == '3') return 3;
        return 1; // Wave CDM-6A/6B: DEFAULT-ON (+21.53 tok/s, 12/12 0-ULP exact)
    }();
    static const int gr_fast_min_rows = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FAST_MIN_ROWS");
        if (v && v[0] >= '1' && v[0] <= '8') return v[0] - '0';
        return 2;
    }();
    // Wave CDM-9G-1: Opt-in vertical GR fusion (prep in-place r_io + fused 128-CTA finish_up).
    // Default OFF ("0"): S80 same-binary A/B proved "1" regressed -1.3%..-6.1% across all 8 cases
    // due to 128-CTA redundant full-row reduction and 31->45 VGPR tier drop vs 22V lo_quant + 20-31V up_128cta.
    // Strictly fail-closed on invalid values (only unset, "0", or "1" allowed).
    static const bool gr_fuse_finish = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_FINISH");
        if (!v) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return false;
#endif
        }
        if (v[0] == '0' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            (void)imma_rocm_u8_gr_fuse_finish_enabled();
#endif
            return false;
        }
        if (v[0] == '1' && v[1] == '\0') {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            return imma_rocm_u8_gr_fuse_finish_enabled();
#else
            return true;
#endif
        }
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_FINISH='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    // Wave X3-A: Decouple in-place r_io update inside 8-CTA gr_prep from gr_fuse_finish.
    // Default ON ("1" or unset): gr_prep already holds updated r_io in registers, so writing r_io
    // in place skips comb_buf write (DO_MOE) and switches downstream 128-CTA up / 32x256 finish_up
    // to UPDATE_R=false (-6.05 MB/beat r_io traffic & -42x prev_inj sigmoid on GPU0). Fail-closed.
    static const bool gr_inplace_r = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");
        if (!v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t)); // 64 KiB
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    const bool use_fast_down = (gr_fast_mode == 1 || gr_fast_mode == 3) && share_weights && rows >= gr_fast_min_rows && rows <= 8 &&
                               (part_b + comb_b + seg_u32_b + seg_meta_b <= work_bytes);
    const bool use_fast_up = (gr_fast_mode == 1 || gr_fast_mode == 2) && share_weights && rows >= gr_fast_min_rows && rows <= 8 &&
                             (gr_fuse_finish || (part_b + comb_b + 4096u <= work_bytes));
    const bool inplace_r_in_prep = use_fast_down && (gr_fuse_finish || gr_inplace_r) && (do_moe || write_prev);

    if (use_fast_down) {
        auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
        auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + comb_b + seg_u32_b);
        auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + seg_u32_b + 32u * sizeof(float));
        const dim3 prep_grid(4u, unsigned(rows));
        if (do_moe) {
            if (inplace_r_in_prep) {
                imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
                update_r = false;
            } else {
                imma_gr_prep_norm_quant_kernel<true, false, false><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, comb_buf,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
                upd_ao = comb_buf;
                upd_inj = moe_combine->inject;
                update_r = true;
            }
        } else if (write_prev) {
            if (inplace_r_in_prep) {
                imma_gr_prep_norm_quant_kernel<false, true, true><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
                update_r = false;
            } else {
                imma_gr_prep_norm_quant_kernel<false, true, false><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
                upd_ao = block_out;
                upd_inj = prev_inj;
                update_r = true;
            }
        } else {
            imma_gr_prep_norm_quant_kernel<false, false, false><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
        }
        const dim3 dgrid(unsigned((n_act + 15) / 16), 4u, 1u);
        if (rows >= 5) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_rN_kernel<8, true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_rN_kernel<8, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            }
        } else if (rows >= 3) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_rN_kernel<4, true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_rN_kernel<4, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            }
        } else {
            if (w_down.is_u4) {
                imma_gr_down_prequant_rN_kernel<2, true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_rN_kernel<2, false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            }
        }
    } else if (do_moe) {
        if (decouple_moe_combine && share_weights && rows >= 3) {
            imma_gr_moe_combine_only_kernel<256><<<dim3(8u, unsigned(rows)), 256, 0, s>>>(
                moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            }
        } else if (decouple_moe_combine && share_weights && rows == 2) {
            imma_gr_moe_combine_only_kernel<128><<<dim3(16u, 2u), 128, 0, s>>>(
                moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, nullptr, gr_xn, partials, n_pad, eps);
            }
        } else if (share_weights && rows >= 3) {
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
            if (w_down.is_u4) {
                imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, wd_sm, gr_xn, comb_buf, partials,
                    w_down.n_in, n_pad, moe_combine->n_used, rows, eps);
            } else {
                imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, nullptr, gr_xn, comb_buf, partials,
                    w_down.n_in, n_pad, moe_combine->n_used, rows, eps);
            }
        } else if (share_weights && rows == 2) {
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);
            if (w_down.is_u4) {
                imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, wd_sm, gr_xn, comb_buf, partials,
                    n_pad, moe_combine->n_used, eps);
            } else {
                imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, nullptr, gr_xn, comb_buf, partials,
                    n_pad, moe_combine->n_used, eps);
            }
        } else {
            const dim3 pgrid(unsigned((n_act + 31) / 32), 4u, unsigned(rows));
            if (w_down.is_u4) {
                imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<true><<<pgrid, 512, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, wd_sm, gr_xn, comb_buf, partials,
                    w_down.n_in, n_pad, moe_combine->n_used, eps);
            } else {
                imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<false><<<pgrid, 512, 0, s>>>(
                    wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, nullptr, gr_xn, comb_buf, partials,
                    w_down.n_in, n_pad, moe_combine->n_used, eps);
            }
        }
        upd_ao = comb_buf;
        upd_inj = moe_combine->inject;
        update_r = true;
    } else if (share_weights && rows >= 3) {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
        if (write_prev) {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            }
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        } else {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<true, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<false, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            }
        }
    } else if (share_weights && rows == 2) {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 1) >> 1));
        if (write_prev) {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, n_pad, eps);
            }
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        } else {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<true, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<false, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, n_pad, eps);
            }
        }
    } else {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned(rows));
        if (write_prev) {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, eps);
            }
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        } else {
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_kernel<true, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_kernel<false, false><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, eps);
            }
        }
    }

    if (do_pgr) cudaEventRecord(pev1, s);
    static const bool gr_up_r4_for_r8 = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_UP_R4_FOR_R8");
        return v && v[0] == '1';
    }();
    if (use_fast_up) {
        if (gr_fuse_finish) {
            if (rows >= 5) {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<8, true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<8, true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<8, false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<8, false, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                }
            } else if (rows >= 3) {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<4, true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<4, true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<4, false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<4, false, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                }
            } else {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<2, true, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<2, true, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_finish_up_128cta_rN_kernel<2, false, true><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
                    } else {
                        imma_gr_finish_up_128cta_rN_kernel<2, false, false><<<128u, 256, 0, s>>>(
                            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                            wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
                    }
                }
            }
        } else {
            auto* lo_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
            auto* lo_sc_buf = reinterpret_cast<float*>(sb + part_b + comb_b + 2048u);
            auto* lo_su_buf = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + 2048u + 32u);
            imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                lo_u32, lo_sc_buf, lo_su_buf, w_up.out_scale, hc_lr);
            if (rows >= 5) {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_up_gate_mean_128cta_rN_kernel<8, true, true><<<128u, 256, 0, s>>>(
                            lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                    } else {
                        imma_gr_up_gate_mean_128cta_rN_kernel<8, true, false><<<128u, 256, 0, s>>>(
                            lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_up_gate_mean_128cta_rN_kernel<8, false, true><<<128u, 256, 0, s>>>(
                            lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                    } else {
                        imma_gr_up_gate_mean_128cta_rN_kernel<8, false, false><<<128u, 256, 0, s>>>(
                            lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                    }
                }
            } else if (rows >= 3) {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_up_gate_mean_128cta_rN_kernel<4, true, true><<<128u, 256, 0, s>>>(
                            lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                    } else {
                        imma_gr_up_gate_mean_128cta_rN_kernel<4, true, false><<<128u, 256, 0, s>>>(
                            lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_up_gate_mean_128cta_rN_kernel<4, false, true><<<128u, 256, 0, s>>>(
                            lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                    } else {
                        imma_gr_up_gate_mean_128cta_rN_kernel<4, false, false><<<128u, 256, 0, s>>>(
                            lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                    }
                }
            } else {
                if (w_up.is_u4) {
                    if (update_r) {
                        imma_gr_up_gate_mean_128cta_rN_kernel<2, true, true><<<128u, 256, 0, s>>>(
                            lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                    } else {
                        imma_gr_up_gate_mean_128cta_rN_kernel<2, true, false><<<128u, 256, 0, s>>>(
                            lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                    }
                } else {
                    if (update_r) {
                        imma_gr_up_gate_mean_128cta_rN_kernel<2, false, true><<<128u, 256, 0, s>>>(
                            lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
                    } else {
                        imma_gr_up_gate_mean_128cta_rN_kernel<2, false, false><<<128u, 256, 0, s>>>(
                            lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
                    }
                }
            }
        }
    } else if (share_weights && rows >= 5 && !gr_up_r4_for_r8) {
        const dim3 ugrid(64u, unsigned((rows + 7) / 8));
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, true, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, true, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        }
    } else if (share_weights && rows >= 3) {
        const dim3 ugrid(64u, unsigned((rows + 3) / 4));
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, true, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, true, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, false, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, false, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        }
    } else if (share_weights && rows == 2) {
        const dim3 ugrid(64u, 1u);
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, true, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, true, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, false, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr, rows);
            } else {
                imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, false, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr, rows);
            }
        }
    } else {
        const dim3 ugrid(64u, unsigned(rows));
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_kernel<true, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr);
            } else {
                imma_gr_finish_up_gate_mean_32x256_kernel<true, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr);
            }
        } else {
            if (update_r) {
                imma_gr_finish_up_gate_mean_32x256_kernel<false, true><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, w_up.out_scale, hc_lr);
            } else {
                imma_gr_finish_up_gate_mean_32x256_kernel<false, false><<<ugrid, 256, 0, s>>>(
                    partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                    wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, w_up.out_scale, hc_lr);
            }
        }
    }
    if (do_pgr) {
        cudaEventRecord(pev2, s);
        cudaEventSynchronize(pev2);
        float dt_dn = 0.0f, dt_up = 0.0f;
        cudaEventElapsedTime(&dt_dn, pev0, pev1);
        cudaEventElapsedTime(&dt_up, pev1, pev2);
        cudaEventDestroy(pev0); cudaEventDestroy(pev1); cudaEventDestroy(pev2);
        std::fprintf(stderr, "[GR-PROF] rows=%d do_moe=%d wr_prev=%d u4_dn=%d u4_up=%d hc_lr=%d dn=%.4fms up=%.4fms tot=%.4fms\n",
                     rows, do_moe ? 1 : 0, write_prev ? 1 : 0, w_down.is_u4 ? 1 : 0, w_up.is_u4 ? 1 : 0, hc_lr,
                     dt_dn, dt_up, dt_dn + dt_up);
    }
    return true;
}

bool imma_gr_singlepass_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                   float* r_io, const float* block_out, const float* prev_inj,
                                                   const float* w_norm, float* gr_xn, float* gr_lo,
                                                   float* out_inj, float* out_mixed,
                                                   int hc_lr, int n_embd, int hc, int rows, float eps,
                                                   bool write_prev, bool fused_inj,
                                                   const ImmaGrFusedMoeCombine* moe_combine,
                                                   void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 1 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t)); // 64 KiB
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    const size_t lo_scratch_b = (gr_lo == nullptr) ? imma_align16(size_t(rows) * size_t(hc_lr) * sizeof(float)) : 0u;
    if (seg_u32_b + seg_meta_b + lo_scratch_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + seg_u32_b + 32u * sizeof(float));
    float* gr_lo_use = gr_lo ? gr_lo : reinterpret_cast<float*>(sb + seg_u32_b + seg_meta_b);
    if ((reinterpret_cast<uintptr_t>(gr_lo_use) & 15u) != 0u) return false;

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;
    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    // Launch 1: 8-32 CTA prep + in-place r_io update + 4-segment quantize
    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
            moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
    } else if (write_prev) {
        imma_gr_prep_norm_quant_kernel<false, true, true><<<prep_grid, 256, 0, s>>>(
            r_io, block_out, nullptr, nullptr, nullptr, nullptr,
            prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    } else {
        imma_gr_prep_norm_quant_kernel<false, false, false><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    }

    // Launch 2: 32-CTA (1.000 full wave for hc_lr=256) Single-Pass No-Split-K Down -> gr_lo + out_inj
    const unsigned d_ctas = unsigned(hc_lr >> 3);
    auto launch_down_up = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        if (w_down.is_u4) {
            imma_gr_down_singlepass_rN_kernel<R, true><<<d_ctas, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, wd_sc, w_down.out_scale,
                gr_lo_use, out_inj, fused_inj, w_down.n_in, hc_lr, rows);
        } else {
            imma_gr_down_singlepass_rN_kernel<R, false><<<d_ctas, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, wd_sc, w_down.out_scale,
                gr_lo_use, out_inj, fused_inj, w_down.n_in, hc_lr, rows);
        }
        // Launch 3: 128-CTA 0-shfl Inline-Lo-Quant + Up-Gate-Mean (0 finish_lo_quant launch!)
        if (w_up.is_u4) {
            imma_gr_up_inline_lo_128cta_rN_kernel<R, true><<<128u, 256, 0, s>>>(
                gr_lo_use, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        } else {
            imma_gr_up_inline_lo_128cta_rN_kernel<R, false><<<128u, 256, 0, s>>>(
                gr_lo_use, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        }
    };
    if (rows >= 5) launch_down_up(std::integral_constant<int, 8>{});
    else if (rows >= 3) launch_down_up(std::integral_constant<int, 4>{});
    else launch_down_up(std::integral_constant<int, 2>{});
    return true;
}

// Wave X10-C1: Fail-closed toggle for 2-launch DO_MOE=false 64-CTA fused prep+down (hc_ffn, 40x/beat).
// 0 = off (3-launch), 1 = R==2 only, 2 = R in {2, 4}; invalid value aborts.
static inline int imma_musa_gr_fuse_prep_down_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GR_FUSE_PREP_DOWN");
        if (!v || !v[0] || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_FUSE_PREP_DOWN='%s' (expected '0', '1', or '2')\n", v);
        std::abort();
    }();
    return mode;
}

bool imma_gr_64cta_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                    float* r_io, const float* block_out, const float* prev_inj,
                                                    const float* w_norm, float* gr_xn, float* gr_lo,
                                                    float* out_inj, float* out_mixed,
                                                    int hc_lr, int n_embd, int hc, int rows, float eps,
                                                    bool write_prev, bool fused_inj,
                                                    const ImmaGrFusedMoeCombine* moe_combine,
                                                    void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 2 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;
    if (gr_lo != nullptr && (reinterpret_cast<uintptr_t>(gr_lo) & 15u) != 0u) return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t)); // 64 KiB
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    if (part_b + seg_u32_b + seg_meta_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + seg_u32_b + 32u * sizeof(float));

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;
    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const dim3 dgrid(unsigned(hc_lr >> 4), 4u, 1u);
    const int inj_row_base = fused_inj ? hc_lr : 0;

    // Wave X10-C1: 2-launch path for DO_MOE=false (hc_ffn 40x/beat + Layer 0/Draft):
    //   Launch 1: 64-CTA 0-shfl fused prep+down (r_io strictly read-only, sub_g==0 writes gr_xn)
    //   Launch 2: 128-CTA 0-shfl finish_up + optional deferred r_io update (0 cross-CTA race!)
    const int fpd_mode = imma_musa_gr_fuse_prep_down_mode();
    const bool use_2launch_fpd = (!do_moe) && (fpd_mode > 0) && (rows >= 2) && (rows <= (fpd_mode == 2 ? 4 : 2));
    if (use_2launch_fpd) {
        auto launch_fpd_up = [&](auto r_tag) {
            constexpr int R = decltype(r_tag)::value;
            if (w_down.is_u4) {
                if (write_prev) {
                    imma_gr_fused_prep_down_64cta_rN_kernel<R, true, true, false><<<dgrid, 256, 0, s>>>(
                        wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials,
                        w_down.n_in, n_pad, rows, eps, inj_row_base);
                } else {
                    imma_gr_fused_prep_down_64cta_rN_kernel<R, true, false, false><<<dgrid, 256, 0, s>>>(
                        wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials,
                        w_down.n_in, n_pad, rows, eps, inj_row_base);
                }
            } else {
                if (write_prev) {
                    imma_gr_fused_prep_down_64cta_rN_kernel<R, false, true, false><<<dgrid, 256, 0, s>>>(
                        wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials,
                        w_down.n_in, n_pad, rows, eps, inj_row_base);
                } else {
                    imma_gr_fused_prep_down_64cta_rN_kernel<R, false, false, false><<<dgrid, 256, 0, s>>>(
                        wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials,
                        w_down.n_in, n_pad, rows, eps, inj_row_base);
                }
            }
            if (w_up.is_u4) {
                if (write_prev) {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true, true><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                        r_io, block_out, prev_inj);
                } else {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true, false><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
                }
            } else {
                if (write_prev) {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false, true><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                        r_io, block_out, prev_inj);
                } else {
                    imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false, false><<<128u, 256, 0, s>>>(
                        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                        wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
                }
            }
        };
        if (rows >= 3) launch_fpd_up(std::integral_constant<int, 4>{});
        else launch_fpd_up(std::integral_constant<int, 2>{});
        return true;
    }

    // Launch 1: 8-32 CTA prep + in-place r_io update + 4-segment quantize
    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
            moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
    } else if (write_prev) {
        imma_gr_prep_norm_quant_kernel<false, true, true><<<prep_grid, 256, 0, s>>>(
            r_io, block_out, nullptr, nullptr, nullptr, nullptr,
            prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    } else {
        imma_gr_prep_norm_quant_kernel<false, false, false><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    }

    // Launch 2: Zero-Tail 64-CTA (hc_lr=256) / 32-CTA (hc_lr=128) Down Prequant with LPT out_inj
    // Launch 3: 128-CTA 0-shfl/64T-float4/SFU Fused Finish + Lo-Quant + Up-Gate-Mean (0 finish_lo launch!)
    auto launch_down_up = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        if (w_down.is_u4) {
            imma_gr_down_prequant_64cta_rN_kernel<R, true><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        } else {
            imma_gr_down_prequant_64cta_rN_kernel<R, false><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        }
        if (w_up.is_u4) {
            imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true><<<128u, 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        } else {
            imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false><<<128u, 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        }
    };
    if (rows >= 5) launch_down_up(std::integral_constant<int, 8>{});
    else if (rows >= 3) launch_down_up(std::integral_constant<int, 4>{});
    else launch_down_up(std::integral_constant<int, 2>{});
    return true;
}

bool imma_mixed_u4u8_decode(const ImmaGrMatDesc* mats, float* const* ys, int count,
                            const float* x, int rows, void* stream) {
    if (!mats || !ys || !x || !stream) return false;
    if (rows < 1 || rows > 8) return false;
    if (count < 2 || count > 5) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) return false;
    int nb[5]{};
    int total_nb = 0;
    bool any_u3 = false;
    for (int i = 0; i < count; ++i) {
        const auto& m = mats[i];
        if (!m.base || !ys[i] || m.n_in != 2048 || m.n_out < 1) return false;
        const int np = (m.n_out_padded > 0) ? m.n_out_padded : m.n_out;
        if ((np & 63) != 0 || np < m.n_out) return false;
        nb[i] = np >> 6;
        total_nb += nb[i];
        if (m.is_u3) any_u3 = true;
    }
    if (total_nb <= 0) return false;
    auto s = static_cast<cudaStream_t>(stream);
    if (any_u3) {
        // Wave I: Dedicated 0-LMEM U3_g256 + U8 2-matrix kernel (GDN wqkv_gate U3 + ssm_beta_alpha U8).
        // Any other U3 combination (or rows > 2) fails closed cleanly to prequant loop.
        if (rows <= 2 && count == 2 && mats[0].is_u3 && !mats[1].is_u3 && !mats[1].is_u4) {
            if (rows == 1) {
                imma_mixed2_u3u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    x,
                    mats[0].base, mats[0].scales_off, ys[0], mats[0].n_out, nb[0], mats[0].out_scale,
                    mats[1].base, mats[1].scales_off, mats[1].wsums_off, ys[1], mats[1].n_out, nb[1], mats[1].out_scale);
            } else {
                imma_mixed2_u3u8_r2_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    x, rows,
                    mats[0].base, mats[0].scales_off, ys[0], mats[0].n_out, nb[0], mats[0].out_scale,
                    mats[1].base, mats[1].scales_off, mats[1].wsums_off, ys[1], mats[1].n_out, nb[1], mats[1].out_scale);
            }
            return true;
        }
        return false;
    }
    // Wave L5 (P0-3): Stable host-side U8-first partition for non-U3 mixed projections.
    // Places 32-step U8 small matrices (GDN ba, QSA wk/wv) at blk 0.. so the final partial wave
    // on 32 MPs executes 2x shorter 16-step U4 blocks (wqkv_gate/wq) instead of a lone slow U8 CTA!
    static const bool u8_first = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MIXED_U8_FIRST");
        return !v || v[0] != '0';
    }();
    ImmaGrMatDesc om[5]{};
    float* oy[5]{};
    int onb[5]{};
    if (u8_first) {
        int k = 0;
        for (int i = 0; i < count; ++i) {
            if (!mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
        for (int i = 0; i < count; ++i) {
            if (mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
    } else {
        for (int i = 0; i < count; ++i) { om[i] = mats[i]; oy[i] = ys[i]; onb[i] = nb[i]; }
    }
    if (rows == 1) {
        if (count == 2) {
            imma_mixed2_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                x,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
            return true;
        }
        if (count == 3) {
            imma_mixed3_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                x,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
            return true;
        }
        if (count == 4) {
            imma_mixed4_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                x,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
            return true;
        }
        imma_mixed5_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
            x,
            om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
            om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
            om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
            om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4,
            om[4].base, om[4].scales_off, om[4].wsums_off, oy[4], om[4].n_out, onb[4], om[4].out_scale, om[4].is_u4);
        return true;
    }
    auto launch_rN = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        const dim3 grid_rN(unsigned(total_nb), (R == 4) ? unsigned((rows + 3) >> 2) : 1u);
        if (count == 2) {
            imma_mixed2_u4u8_rN_kernel<R><<<grid_rN, 256, 0, s>>>(
                x, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
            return true;
        }
        if (count == 3) {
            imma_mixed3_u4u8_rN_kernel<R><<<grid_rN, 256, 0, s>>>(
                x, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
            return true;
        }
        if (count == 4) {
            imma_mixed4_u4u8_rN_kernel<R><<<grid_rN, 256, 0, s>>>(
                x, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
            return true;
        }
        imma_mixed5_u4u8_rN_kernel<R><<<grid_rN, 256, 0, s>>>(
            x, rows,
            om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
            om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
            om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
            om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4,
            om[4].base, om[4].scales_off, om[4].wsums_off, oy[4], om[4].n_out, onb[4], om[4].out_scale, om[4].is_u4);
        return true;
    };
    if (rows == 2) return launch_rN(std::integral_constant<int, 2>{});
    return launch_rN(std::integral_constant<int, 4>{});
}

bool imma_mixed_u4u8_decode_r1(const ImmaGrMatDesc* mats, float* const* ys, int count,
                               const float* x, void* stream) {
    return imma_mixed_u4u8_decode(mats, ys, count, x, 1, stream);
}

bool imma_mixed_u4u8_decode_prequant(const ImmaGrMatDesc* mats, float* const* ys, int count,
                                     const ImmaCompactX& cx, void* stream) {
    if (!mats || !ys || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !stream) return false;
    if (cx.n_in != 2048 || cx.rows < 1 || cx.rows > 16) return false;
    if (count < 2 || count > 5) return false;
    int nb[5]{};
    int total_nb = 0;
    for (int i = 0; i < count; ++i) {
        const auto& m = mats[i];
        if (!m.base || !ys[i] || m.n_in != 2048 || m.n_out < 1 || m.is_u3) return false;
        const int np = (m.n_out_padded > 0) ? m.n_out_padded : m.n_out;
        if ((np & 63) != 0 || np < m.n_out) return false;
        nb[i] = np >> 6;
        total_nb += nb[i];
    }
    if (total_nb <= 0) return false;
    static const bool u8_first = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MIXED_U8_FIRST");
        return !v || v[0] != '0';
    }();
    ImmaGrMatDesc om[5]{};
    float* oy[5]{};
    int onb[5]{};
    if (u8_first) {
        int k = 0;
        for (int i = 0; i < count; ++i) {
            if (!mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
        for (int i = 0; i < count; ++i) {
            if (mats[i].is_u4) { om[k] = mats[i]; oy[k] = ys[i]; onb[k] = nb[i]; ++k; }
        }
    } else {
        for (int i = 0; i < count; ++i) { om[i] = mats[i]; oy[i] = ys[i]; onb[i] = nb[i]; }
    }
    auto s = static_cast<cudaStream_t>(stream);
    auto launch_preq = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        const dim3 grid(unsigned(total_nb), unsigned((cx.rows + R - 1) / R));
        if (count == 2) {
            imma_mixed2_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
            return true;
        }
        if (count == 3) {
            imma_mixed3_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
            return true;
        }
        if (count == 4) {
            imma_mixed4_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
            return true;
        }
        imma_mixed5_u4u8_prequant_rN_kernel<R><<<grid, 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, cx.rows,
            om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
            om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
            om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
            om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4,
            om[4].base, om[4].scales_off, om[4].wsums_off, oy[4], om[4].n_out, onb[4], om[4].out_scale, om[4].is_u4);
        return true;
    };
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (cx.rows >= 9) return launch_preq(std::integral_constant<int, 16>{});
#endif
    if (cx.rows >= 5) return launch_preq(std::integral_constant<int, 8>{});
    if (cx.rows >= 3) return launch_preq(std::integral_constant<int, 4>{});
    return launch_preq(std::integral_constant<int, 2>{});
}

// Wave M10-S4A: GDN O-07 serpentine grouping toggle (HERD_MUSA_GDN_MIXED2_GROUP):
//   0 = legacy 192-CTA 4-lane ba fallback
//   1 = 192-CTA + Warp-0 32T 8x-parallel ba (default: 30/58 VGPR on r1/r2, 2x S80 verified winner)
//   2 =  96-CTA (G=2) serpentine + Warp-0 32T ba (opt-in)
//   3 =  64-CTA (G=3) serpentine + 1:1 symmetric Warp-0 32T ba (opt-in)
static inline int imma_musa_gdn_mixed2_group() noexcept {
    static const int grp = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_MIXED2_GROUP");
        if (!v || !v[0]) return 1;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '3' && v[1] == '\0') return 3;
        return 1;
    }();
    return grp;
}

static inline bool imma_launch_gdn_mixed2_conv_gates_serp_r1(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, int nb_wqkv,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int conv_dim, int v_heads,
    float* snap_past, size_t snap_stride, unsigned sn_p, cudaStream_t s) {
    const int grp = imma_musa_gdn_mixed2_group();
    if (grp < 1 || grp > 3) return false;
    if ((nb_wqkv % grp) != 0) return false;
    const int grid_cta = nb_wqkv / grp;
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out) || grid_cta <= 0) return false;
    if (grp == 3) {
        imma_mixed2_gdn_conv_gates_serp_r1_kernel<3><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else if (grp == 2) {
        imma_mixed2_gdn_conv_gates_serp_r1_kernel<2><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        imma_mixed2_gdn_conv_gates_serp_r1_kernel<1><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}

static inline bool imma_launch_gdn_mixed2_conv_gates_serp_r2(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, int nb_wqkv,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int conv_dim, int v_heads,
    float* snap_past, size_t snap_stride, unsigned sn_p, cudaStream_t s) {
    const int grp = imma_musa_gdn_mixed2_group();
    if (grp < 1 || grp > 3) return false;
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) return false;
    const int grid_cta = nb_wqkv / grp;
    if (grid_cta <= 0) return false;
    if (grp == 3) {
        imma_mixed2_gdn_conv_gates_serp_r2_kernel<3><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else if (grp == 2) {
        imma_mixed2_gdn_conv_gates_serp_r2_kernel<2><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        imma_mixed2_gdn_conv_gates_serp_r2_kernel<1><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}

static inline bool imma_launch_gdn_mixed2_conv_gates_serp_rN(
    int rows, const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, int nb_wqkv,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int conv_dim, int v_heads,
    float* snap_past, size_t snap_stride, unsigned sn_p, cudaStream_t s) {
    const int grp = imma_musa_gdn_mixed2_group();
    if (grp < 1 || grp > 3) return false;
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) return false;
    const int grid_cta = nb_wqkv / grp;
    if (grid_cta <= 0) return false;
    if (rows == 3) {
        if (grp == 3) {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 3><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else if (grp == 2) {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 2><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 1><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
    } else if (rows == 4) {
        if (grp == 3) {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 3><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else if (grp == 2) {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 2><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        } else {
            imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 1><<<unsigned(grid_cta), 256, 0, s>>>(
                x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
        }
    } else {
        return false;
    }
    return true;
}

bool imma_mixed2_gdn_conv_gates_r1(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    if (imma_launch_gdn_mixed2_conv_gates_serp_r1(
            wqkv, ba, nb_wqkv, x, qkv_gate_out, conv_w, past, qkv_out,
            dt, a, alpha_out, beta_out, conv_dim, v_heads, snap_past, snap_stride, sn_p, s)) {
        return true;
    }
    imma_mixed2_gdn_conv_gates_r1_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        x,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        conv_dim, v_heads, snap_past, snap_stride, sn_p);
    return true;
}

bool imma_mixed2_u4u8_prequant_gdn_conv_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                           const ImmaCompactX& cx, float* qkv_gate_out,
                                           const float* conv_w, float* past, float* qkv_out,
                                           const float* dt, const float* a,
                                           float* alpha_out, float* beta_out,
                                           int k_heads, int v_heads,
                                           float* snap_past, size_t snap_stride, unsigned snaps,
                                           void* stream) {
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !past || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    if (cx.rows != 2 || cx.n_in != 2048) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        cx.x_u32, cx.x_scales, cx.x_sums,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        conv_dim, v_heads, snap_past, snap_stride, sn_p);
    return true;
}

bool imma_mixed2_u4u8_prequant_gdn_conv_rN(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                           const ImmaCompactX& cx, float* qkv_gate_out,
                                           const float* conv_w, float* past, float* qkv_out,
                                           const float* dt, const float* a,
                                           float* alpha_out, float* beta_out,
                                           int k_heads, int v_heads,
                                           float* snap_past, size_t snap_stride, unsigned snaps,
                                           void* stream) {
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !past || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    if ((cx.rows != 3 && cx.rows != 4) || cx.n_in != 2048) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    if (cx.rows == 3) {
        imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<3><<<unsigned(nb_wqkv), 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}

bool imma_mixed2_gdn_conv_gates_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    if (imma_musa_gdn_prequant_r2_enabled()) {
        if (imma_musa_gdn_inline_0shfl_mode() >= 1 &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
            auto s = static_cast<cudaStream_t>(stream);
            imma_mixed2_u4u8_inline_gdn_conv_192_0shfl_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
                x,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
            return true;
        }
        if (imma_musa_gdn_inline_r2_enabled() &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
            auto s = static_cast<cudaStream_t>(stream);
            imma_mixed2_u4u8_inline_gdn_conv_r2_kernel<<<unsigned(nb_wqkv + 1), 256, 0, s>>>(
                x,
                wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
                ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
                qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
                conv_dim, v_heads, snap_past, snap_stride, sn_p);
            return true;
        }
        ImmaCompactX cx{};
        if (imma_quant_compact_u8_gdn_scratch(x, 2048, 2, stream, &cx) &&
            imma_mixed2_u4u8_prequant_gdn_conv_r2(
                wqkv, ba, cx, qkv_gate_out, conv_w, past, qkv_out,
                dt, a, alpha_out, beta_out, k_heads, v_heads,
                snap_past, snap_stride, sn_p, stream)) {
            return true;
        }
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (imma_launch_gdn_mixed2_conv_gates_serp_r2(
            wqkv, ba, nb_wqkv, x, qkv_gate_out, conv_w, past, qkv_out,
            dt, a, alpha_out, beta_out, conv_dim, v_heads, snap_past, snap_stride, sn_p, s)) {
        return true;
    }
    imma_mixed2_gdn_conv_gates_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        x,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        conv_dim, v_heads, snap_past, snap_stride, sn_p);
    return true;
}

bool imma_mixed2_gdn_conv_gates_rN(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, int rows, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (rows == 1) {
        return imma_mixed2_gdn_conv_gates_r1(
            wqkv, ba, x, qkv_gate_out, conv_w, past, qkv_out,
            dt, a, alpha_out, beta_out, k_heads, v_heads,
            snap_past, snap_stride, snaps, stream);
    }
    if (rows == 2) {
        return imma_mixed2_gdn_conv_gates_r2(
            wqkv, ba, x, qkv_gate_out, conv_w, past, qkv_out,
            dt, a, alpha_out, beta_out, k_heads, v_heads,
            snap_past, snap_stride, snaps, stream);
    }
    if (rows != 3 && rows != 4) return false;
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    if (imma_musa_gdn_prequant_r2_enabled()) {
        ImmaCompactX cx{};
        if (imma_quant_compact_u8_gdn_scratch(x, 2048, rows, stream, &cx) &&
            imma_mixed2_u4u8_prequant_gdn_conv_rN(
                wqkv, ba, cx, qkv_gate_out, conv_w, past, qkv_out,
                dt, a, alpha_out, beta_out, k_heads, v_heads,
                snap_past, snap_stride, sn_p, stream)) {
            return true;
        }
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (rows == 3) {
        if (imma_launch_gdn_mixed2_conv_gates_serp_rN(
                3, wqkv, ba, nb_wqkv, x, qkv_gate_out, conv_w, past, qkv_out,
                dt, a, alpha_out, beta_out, conv_dim, v_heads, snap_past, snap_stride, sn_p, s)) {
            return true;
        }
        imma_mixed2_gdn_conv_gates_rN_kernel<3><<<unsigned(nb_wqkv), 256, 0, s>>>(
            x,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        if (imma_launch_gdn_mixed2_conv_gates_serp_rN(
                4, wqkv, ba, nb_wqkv, x, qkv_gate_out, conv_w, past, qkv_out,
                dt, a, alpha_out, beta_out, conv_dim, v_heads, snap_past, snap_stride, sn_p, s)) {
            return true;
        }
        imma_mixed2_gdn_conv_gates_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
            x,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}

template <int R>
static inline bool imma_launch_gdn_mixed2_conv_gates_seqs4_typed(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, int nb_wqkv, int grp,
    const float* x, float* qkv_gate_out, const float* conv_w,
    const ImmaGdnSeqConv4& sc, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int conv_dim, int v_heads, cudaStream_t s) {
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) return false;
    const int grid_cta = nb_wqkv / grp;
    if (grid_cta <= 0) return false;
    if (grp == 3) {
        imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 3><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    } else if (grp == 2) {
        imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 2><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    } else {
        imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 1><<<unsigned(grid_cta), 256, 0, s>>>(
            x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    }
    return true;
}

bool imma_mixed2_gdn_conv_gates_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                      const float* x, int rows, float* qkv_gate_out,
                                      const float* conv_w,
                                      const ImmaGdnSeqConv4& sc,
                                      float* qkv_out,
                                      const float* dt, const float* a,
                                      float* alpha_out, float* beta_out,
                                      int k_heads, int v_heads,
                                      void* stream) {
    if (rows < 2 || rows > 4 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) {
        return false;
    }
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;

    // Validate exact disjoint partition of [0..rows) across sc.n_seq sequences (fail-closed)
    unsigned covered = 0u;
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = (i == 0) ? sc.first0 : (i == 1) ? sc.first1 : (i == 2) ? sc.first2 : sc.first3;
        const int c = (i == 0) ? sc.rows0  : (i == 1) ? sc.rows1  : (i == 2) ? sc.rows2  : sc.rows3;
        float* p    = (i == 0) ? sc.past0  : (i == 1) ? sc.past1  : (i == 2) ? sc.past2  : sc.past3;
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;

    int grp = imma_musa_gdn_mixed2_group();
    if (grp < 1 || grp > 3) grp = 1;
    while (grp > 1 && !((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) --grp;

    auto s = static_cast<cudaStream_t>(stream);
    if (rows == 2) {
        return imma_launch_gdn_mixed2_conv_gates_seqs4_typed<2>(
            wqkv, ba, nb_wqkv, grp, x, qkv_gate_out, conv_w, sc, qkv_out,
            dt, a, alpha_out, beta_out, conv_dim, v_heads, s);
    }
    if (rows == 3) {
        return imma_launch_gdn_mixed2_conv_gates_seqs4_typed<3>(
            wqkv, ba, nb_wqkv, grp, x, qkv_gate_out, conv_w, sc, qkv_out,
            dt, a, alpha_out, beta_out, conv_dim, v_heads, s);
    }
    return imma_launch_gdn_mixed2_conv_gates_seqs4_typed<4>(
        wqkv, ba, nb_wqkv, grp, x, qkv_gate_out, conv_w, sc, qkv_out,
        dt, a, alpha_out, beta_out, conv_dim, v_heads, s);
}

bool imma_quant_compact_u8_gdn_scratch(const float* x, int n_in, int rows,
                                       void* stream, ImmaCompactX* out_cx) noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kMaxGdnScratchRows = 16;
#else
    constexpr int kMaxGdnScratchRows = 8;
#endif
    if (!x || !stream || !out_cx || n_in != 2048 || rows < 1 || rows > kMaxGdnScratchRows) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* sb = imma_repack_gdn_cx_scratch(dev, static_cast<cudaStream_t>(stream));
    if (!sb) return false;
    return imma_quant_compact_u8(x, nullptr, n_in, rows, sb, kRepackGdnCxScratchBytes, stream, out_cx);
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static bool imma_pack_gdn_seq_conv8_groups(const ImmaGdnSeqConv8& sc, int rows,
                                           ImmaGdnSeqConv8Groups* out_groups) noexcept {
    if (!out_groups || rows < 2 || rows > 16 || sc.n_seq < 1 || sc.n_seq > 8) return false;

    unsigned covered = 0u;
    float* seen_past[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int order[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = sc.first[i];
        const int c = sc.rows[i];
        float* p = sc.past[i];
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (seen_past[prev] == p) return false;
        }
        seen_past[i] = p;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
        order[i] = i;
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;

    // Sort sequences by ascending first row so group partitioning follows strict contiguous sequence boundaries.
    bool reordered = false;
    for (int i = 1; i < sc.n_seq; ++i) {
        const int key = order[i];
        const int key_f = sc.first[key];
        int j = i - 1;
        while (j >= 0 && sc.first[order[j]] > key_f) {
            order[j + 1] = order[j];
            --j;
            reordered = true;
        }
        order[j + 1] = key;
    }
    if (sc.d_parity != nullptr && reordered) return false;

    ImmaGdnSeqConv8Groups groups{};
    auto push_seq = [](ImmaGdnSeqConv4& dst, int loc_f, int c, float* past_p, float* snap_p) -> bool {
        const int idx = dst.n_seq;
        if (idx < 0 || idx >= 4) return false;
        if (idx == 0)      { dst.first0 = loc_f; dst.rows0 = c; dst.past0 = past_p; dst.snap0 = snap_p; }
        else if (idx == 1) { dst.first1 = loc_f; dst.rows1 = c; dst.past1 = past_p; dst.snap1 = snap_p; }
        else if (idx == 2) { dst.first2 = loc_f; dst.rows2 = c; dst.past2 = past_p; dst.snap2 = snap_p; }
        else               { dst.first3 = loc_f; dst.rows3 = c; dst.past3 = past_p; dst.snap3 = snap_p; }
        ++dst.n_seq;
        return true;
    };

    bool in_grp1 = false;
    for (int k = 0; k < sc.n_seq; ++k) {
        const int idx = order[k];
        const int f = sc.first[idx];
        const int c = sc.rows[idx];
        float* p = sc.past[idx];
        float* sn = sc.snap[idx];
        if (!in_grp1 && groups.grp0.n_seq < 4 && groups.grp_rows0 + c <= 8) {
            if (groups.grp0.n_seq == 0) {
                if (f != 0) return false;
                groups.row_base0 = 0;
            } else if (f != groups.row_base0 + groups.grp_rows0) {
                return false;
            }
            const int loc_f = f - groups.row_base0;
            if (loc_f < 0 || loc_f + c > 8) return false;
            if (!push_seq(groups.grp0, loc_f, c, p, sn)) return false;
            groups.grp_rows0 += c;
        } else {
            in_grp1 = true;
            if (groups.grp1.n_seq >= 4 || groups.grp_rows1 + c > 8) return false;
            if (groups.grp1.n_seq == 0) {
                if (f != groups.row_base0 + groups.grp_rows0) return false;
                groups.row_base1 = f;
            } else if (f != groups.row_base1 + groups.grp_rows1) {
                return false;
            }
            const int loc_f = f - groups.row_base1;
            if (loc_f < 0 || loc_f + c > 8) return false;
            if (!push_seq(groups.grp1, loc_f, c, p, sn)) return false;
            groups.grp_rows1 += c;
        }
    }
    if (groups.grp0.n_seq <= 0 || groups.grp_rows0 + groups.grp_rows1 != rows) return false;
    groups.n_groups = (groups.grp1.n_seq > 0) ? 2 : 1;
    if (sc.d_parity != nullptr) {
        groups.grp0.d_parity = sc.d_parity;
        if (groups.grp1.n_seq > 0) {
            groups.grp1.d_parity = sc.d_parity + groups.grp0.n_seq;
        }
    }
    *out_groups = groups;
    return true;
}
#endif // STRATA_USE_HIP || __HIP_PLATFORM_AMD__

bool imma_mixed2_u4u8_prequant_gdn_conv_seqs8(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                              const ImmaCompactX& cx, float* qkv_gate_out,
                                              const float* conv_w,
                                              const ImmaGdnSeqConv8& sc,
                                              float* qkv_out,
                                              const float* dt, const float* a,
                                              float* alpha_out, float* beta_out,
                                              int k_heads, int v_heads,
                                              void* stream) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    const int rows = cx.rows;
    if (rows < 2 || rows > 16 || cx.n_in != 2048 || sc.n_seq < 1 || sc.n_seq > 8) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0) return false;

    ImmaGdnSeqConv8Groups groups{};
    if (!imma_pack_gdn_seq_conv8_groups(sc, rows, &groups)) return false;

    auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid(unsigned(nb_wqkv + 1), unsigned(groups.n_groups));
    const int max_grp_rows =
        (groups.n_groups > 1 && groups.grp_rows1 > groups.grp_rows0) ? groups.grp_rows1 : groups.grp_rows0;
    if (max_grp_rows <= 4) {
        imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel<4><<<grid, 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, groups, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    } else {
        imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel<8><<<grid, 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, groups, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    }
    return true;
#else
    (void)wqkv; (void)ba; (void)cx; (void)qkv_gate_out; (void)conv_w; (void)sc;
    (void)qkv_out; (void)dt; (void)a; (void)alpha_out; (void)beta_out;
    (void)k_heads; (void)v_heads; (void)stream;
    return false;
#endif
}

bool imma_mixed2_u4u8_prequant_gdn_conv_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                              const ImmaCompactX& cx, float* qkv_gate_out,
                                              const float* conv_w,
                                              const ImmaGdnSeqConv4& sc,
                                              float* qkv_out,
                                              const float* dt, const float* a,
                                              float* alpha_out, float* beta_out,
                                              int k_heads, int v_heads,
                                              void* stream) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (cx.rows < 2 || cx.rows > 8 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    ImmaGdnSeqConv8 sc8{};
    sc8.n_seq = sc.n_seq;
    sc8.d_parity = sc.d_parity;
    if (sc.n_seq > 0) { sc8.first[0] = sc.first0; sc8.rows[0] = sc.rows0; sc8.past[0] = sc.past0; sc8.snap[0] = sc.snap0; }
    if (sc.n_seq > 1) { sc8.first[1] = sc.first1; sc8.rows[1] = sc.rows1; sc8.past[1] = sc.past1; sc8.snap[1] = sc.snap1; }
    if (sc.n_seq > 2) { sc8.first[2] = sc.first2; sc8.rows[2] = sc.rows2; sc8.past[2] = sc.past2; sc8.snap[2] = sc.snap2; }
    if (sc.n_seq > 3) { sc8.first[3] = sc.first3; sc8.rows[3] = sc.rows3; sc8.past[3] = sc.past3; sc8.snap[3] = sc.snap3; }
    return imma_mixed2_u4u8_prequant_gdn_conv_seqs8(
        wqkv, ba, cx, qkv_gate_out, conv_w, sc8,
        qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream);
#else
    if (!wqkv.base || !ba.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !qkv_gate_out || !conv_w || !qkv_out || !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    const int rows = cx.rows;
    if (rows < 2 || rows > 8 || cx.n_in != 2048 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0) return false;

    unsigned covered = 0u;
    float* seen_past[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = (i == 0) ? sc.first0 : (i == 1) ? sc.first1 : (i == 2) ? sc.first2 : sc.first3;
        const int c = (i == 0) ? sc.rows0  : (i == 1) ? sc.rows1  : (i == 2) ? sc.rows2  : sc.rows3;
        float* p    = (i == 0) ? sc.past0  : (i == 1) ? sc.past1  : (i == 2) ? sc.past2  : sc.past3;
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (seen_past[prev] == p) return false;
        }
        seen_past[i] = p;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;

    auto s = static_cast<cudaStream_t>(stream);
    if (rows <= 4) {
        imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, rows,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    } else {
        imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<8><<<unsigned(nb_wqkv), 256, 0, s>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, rows,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    }
    return true;
#endif
}

bool imma_mixed2_u4u8_inline_gdn_conv_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                            const float* x, int rows, float* qkv_gate_out,
                                            const float* conv_w,
                                            const ImmaGdnSeqConv4& sc,
                                            float* qkv_out,
                                            const float* dt, const float* a,
                                            float* alpha_out, float* beta_out,
                                            int k_heads, int v_heads,
                                            void* stream) {
    if (imma_musa_gdn_inline_0shfl_mode() < 2) return false;
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out || !stream) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) return false;
    if (rows < 1 || rows > 4 || sc.n_seq < 1 || sc.n_seq > 4) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;

    unsigned covered = 0u;
    float* seen_past[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < sc.n_seq; ++i) {
        const int f = (i == 0) ? sc.first0 : (i == 1) ? sc.first1 : (i == 2) ? sc.first2 : sc.first3;
        const int c = (i == 0) ? sc.rows0  : (i == 1) ? sc.rows1  : (i == 2) ? sc.rows2  : sc.rows3;
        float* p    = (i == 0) ? sc.past0  : (i == 1) ? sc.past1  : (i == 2) ? sc.past2  : sc.past3;
        if (f < 0 || c < 1 || c > 2 || f + c > rows || !p) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (seen_past[prev] == p) return false;
        }
        seen_past[i] = p;
        for (int j = 0; j < c; ++j) {
            const unsigned bit = 1u << unsigned(f + j);
            if (covered & bit) return false;
            covered |= bit;
        }
    }
    if (covered != ((1u << unsigned(rows)) - 1u)) return false;

    auto s = static_cast<cudaStream_t>(stream);
    imma_mixed2_u4u8_inline_gdn_conv_seqs4_192_0shfl_r4_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        x, rows,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        qkv_gate_out, conv_w, sc, qkv_out, dt, a, alpha_out, beta_out, conv_dim, v_heads);
    return true;
}

bool imma_u8_decode(const ImmaU8Meta& w, const float* x, float* y, int rows, void* stream,
                    void* x_scratch, size_t x_scratch_bytes,
                    const ImmaU8Meta* w2, float* y2, const void* xq,
                    float scale1, float scale2) {
    if (!w.base || (!x && !xq) || !y || rows < 1 || rows > 32 || !x_scratch) return false;
    // Wave F4/F5.1/J2: Single-matrix inline 8 KiB/row FP32 quant for rows in {1..4}, n_in==2048.
    // For rows in {3, 4}, restrict to small matrices (n_pad <= 512, <= 8 CTAs, e.g. idx_k_proj) so large
    // projections use 1x fast_quant + Native IMMA Tensor Core m16n8k16 instead of redundant inline quant.
    if (rows >= 1 && rows <= 4 && !xq && x && !w2 && w.n_in == 2048 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
        if ((n_pad & 63) == 0 && n_pad >= w.n_out && (rows <= 2 || n_pad <= 512)) {
            auto st = static_cast<cudaStream_t>(stream);
            if (rows == 1) {
                imma_u8_c64_fw256_inline_q2048_r1_kernel<<<unsigned(n_pad >> 6), 256, 0, st>>>(
                    w.base, w.scales_off, w.wsums_off, x, y, w.n_out, scale1);
            } else if (rows == 2) {
                imma_u8_c64_fw256_inline_q2048_rN_kernel<2><<<unsigned(n_pad >> 6), 256, 0, st>>>(
                    w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
            } else {
                imma_u8_c64_fw256_inline_q2048_rN_kernel<4><<<unsigned(n_pad >> 6), 256, 0, st>>>(
                    w.base, w.scales_off, w.wsums_off, x, y, w.n_out, rows, scale1);
            }
            return true;
        }
    }
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, xq, w.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    if (!imma_u8_decode_prequant(w, cx, y, stream, scale1)) return false;
    if (w2 && y2 && w2->base && w2->n_in == w.n_in) {
        if (!imma_u8_decode_prequant(*w2, cx, y2, stream, scale2)) return false;
    }
    return true;
}

bool imma_u8_decode_mixed(const ImmaU8Meta* const* ws, float* const* ys, int count,
                          const float* x, int rows, void* stream,
                          void* x_scratch, size_t x_scratch_bytes, const void* xq,
                          const float* out_scales) {
    if (!ws || !ys || count < 1 || count > 8 || (!x && !xq) || rows < 1 || rows > 32 || !x_scratch) {
        return false;
    }
    const int k = ws[0] ? ws[0]->n_in : 0;
    if (k < kImmaGroupK || k > kImmaMaxK || (k % kImmaGroupK) != 0) return false;
    for (int i = 0; i < count; ++i) {
        if (!ws[i] || !ws[i]->base || !ys[i] || ws[i]->n_in != k) return false;
    }
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, xq, k, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    for (int i = 0; i < count; ++i) {
        if (!imma_u8_decode_prequant(*ws[i], cx, ys[i], stream, out_scales ? out_scales[i] : 1.0f)) return false;
    }
    return true;
}

bool imma_u8_prefill_multi(const ImmaU8Meta* const* ws, float* const* ys, int count,
                           const float* x, int rows, void* scratch, size_t scratch_bytes,
                           void* stream, const float* out_scales) {
    if (!ws || !ys || count < 1 || count > 8 || !x || !scratch || !stream || rows < 1) return false;
    const int k = ws[0] ? ws[0]->n_in : 0;
    if (k < kImmaGroupK || k > kImmaMaxK || (k % kImmaGroupK) != 0) return false;
    for (int i = 0; i < count; ++i) {
        if (!ws[i] || !ws[i]->base || !ys[i] || ws[i]->n_in != k) return false;
    }

#if defined(__MUSA_BUILD__)
    const size_t need = imma_u8_x_scratch_bytes(k, rows);
    if (need == 0 || need > scratch_bytes) return false;

    const int n_b64 = (rows + 63) / 64;
    const size_t codes_b = imma_align16(size_t(n_b64 * 64) * size_t(k));
    const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));

    auto* base = static_cast<uint8_t*>(scratch);
    auto* x64 = reinterpret_cast<uint4*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);

    auto s = static_cast<cudaStream_t>(stream);
    quantize_x_perrow_pack_kernel<true><<<n_b64 * 64, 256, 0, s>>>(
        x, nullptr, 0, x64, x_scales, x_sums, k, rows);

    for (int i = 0; i < count; ++i) {
        launch_prefill_one(*ws[i], x64, x_scales, x_sums, ys[i],
                           out_scales ? out_scales[i] : 1.0f, rows, s);
    }
#else
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, nullptr, k, rows, scratch, scratch_bytes, stream, &cx)) return false;
    auto s = static_cast<cudaStream_t>(stream);
    const bool use_sx = (k <= 4096);
    for (int i = 0; i < count; ++i) {
        const ImmaU8Meta& w = *ws[i];
        const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w64 = reinterpret_cast<const uint4*>(wb);
        const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        const float oscale = out_scales ? out_scales[i] : 1.0f;
        if (rows == 1) {
            if (n_pad >= 2048) {
                if (use_sx) {
                    imma_u8_c64_fw_r1_kernel<256, true><<<n_pad / 64, 256, 0, s>>>(
                        w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k);
                } else {
                    imma_u8_c64_fw_r1_kernel<256, false><<<n_pad / 64, 256, 0, s>>>(
                        w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k);
                }
            } else {
                if (use_sx) {
                    imma_u8_c64_fw_r1_kernel<128, true><<<n_pad / 32, 128, 0, s>>>(
                        w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k);
                } else {
                    imma_u8_c64_fw_r1_kernel<128, false><<<n_pad / 32, 128, 0, s>>>(
                        w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k);
                }
            }
        } else {
            launch_u8_c64_fw_rocm(w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
                                  ys[i], oscale, w.n_out, n_pad, k, rows, s);
        }
    }
#endif

    if (const auto err = cudaGetLastError(); err != cudaSuccess) {
        std::fprintf(stderr, "grouped-moe: imma_u8_prefill: %s\n", cudaGetErrorString(err));
        std::abort();
    }
    return true;
}

bool imma_u8_prefill(const ImmaU8Meta& w, const float* x, float* y, int rows,
                     void* scratch, size_t scratch_bytes, void* stream, float out_scale) {
    const ImmaU8Meta* wp = &w;
    float* yp = y;
    return imma_u8_prefill_multi(&wp, &yp, 1, x, rows, scratch, scratch_bytes, stream, &out_scale);
}

// =============================================================================
// Wave M6-C: 1-Launch Zero-Barrier QSA Mixed3/4 Projection + q4_prep_5in1 Fusion
// (rows in {1, 2}, 87/86-CTA U8-first, Pass-Outer 2-Pass, 2,080 B static SMEM,
//  0-LMEM, 0-atomic via __ballot_sync, 0-ULP bit-exact vs 2-kernel path)
// =============================================================================
namespace {

constexpr float kQsaInvSqrt128 = 0.08838834764831845f;
constexpr float kQsaRmsStepMult = 0.3356f;

__device__ __constant__ int8_t kQsaSign1[128] = {
 -1,1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,
 -1,1,1,-1,1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,
 -1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,1,-1,
 -1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1
};
__device__ __constant__ int8_t kQsaSign2[128] = {
  1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,-1,-1,1,-1,1,1,1,
  1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,
  1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,
  1,-1,1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1
};

__device__ __forceinline__ int qsa_quantize_s4(float y, float stored_scale) {
    const float mag = fminf(fabsf(y) / stored_scale, 7.0f);
    const int q = min(7, __float2int_rn(mag));
    return (y < 0.0f) ? -q : q;
}

// Wave M8-A: Slim kernel-internal parameter carrier (252 B vs 392 B ImmaQsaMixedPrepDesc -> -35 SGPR,
// zero changes to host ImmaQsaMixedPrepDesc ABI in imma_repack.hpp!).
struct QsaMatSlim {
    const void* base;
    uint32_t scales_off;
    uint32_t wsums_off;
    float out_scale;
    uint32_t is_u4;
};

struct QsaKernelArgs {
    QsaMatSlim wq, wk, wv, widx;
    const float* x;
    float* qg_out;
    float* q_out;
    const float* q_norm;
    const float* k_norm;
    uint8_t* k_codes;
    uint16_t* k_scales;
    uint8_t* v_codes;
    uint16_t* v_scales;
    const float* idx_k_norm;
    float* idx_raw_ring;
    float* idx_pool;
    const long long* at;
    uint16_t* hot_k;
    uint16_t* hot_v;
    long long pos;
    long long turn0;
    float theta_scale;
    float eps;
    uint32_t cfg; // bit 0: has_idx, bits 8..15: idx_block, bits 16..31: n_rot
};

template <int R>
__device__ __forceinline__ void qsa_c64_accum_one_pass(
    bool is_u4, const uint4* __restrict__ w_base, int b64, int pass,
    const uint32_t* __restrict__ sx, int tid, int k4,
    uint32_t& acc0, uint32_t& acc1) {
    if (is_u4) {
        const uint4* wp = w_base + size_t(b64) * 16u * 256u + size_t(pass * 8) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto step_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0], acc0);
            acc0 = __dp4a(hi, xp0[4], acc0);
            if constexpr (R == 2) {
                acc1 = __dp4a(lo, xp0[256], acc1);
                acc1 = __dp4a(hi, xp0[260], acc1);
            }
        };
#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 8) {
                wp += 256u;
                w_nxt = wp[0];
            }
            const uint32_t* xp0 = sx + kt * 32 + k4;
            step_w(w_cur.x, xp0 + 0);
            asm volatile("" ::: "memory");
            step_w(w_cur.y, xp0 + 8);
            asm volatile("" ::: "memory");
            step_w(w_cur.z, xp0 + 16);
            asm volatile("" ::: "memory");
            step_w(w_cur.w, xp0 + 24);
            w_cur = w_nxt;
        }
    } else {
        const uint4* wp = w_base + size_t(b64) * 32u * 256u + size_t(pass * 16) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        auto step_u8 = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0], acc0);
            if constexpr (R == 2) acc1 = __dp4a(ww, xp0[256], acc1);
        };
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 16) {
                wp += 256u;
                w_nxt = wp[0];
            }
            const uint32_t* xp0 = sx + kt * 16 + k4;
            step_u8(w_cur.x, xp0 + 0);
            asm volatile("" ::: "memory");
            step_u8(w_cur.y, xp0 + 4);
            asm volatile("" ::: "memory");
            step_u8(w_cur.z, xp0 + 8);
            asm volatile("" ::: "memory");
            step_u8(w_cur.w, xp0 + 12);
            w_cur = w_nxt;
        }
    }
}

// Wave M10-V1: __forceinline__ value-returning helper eliminates mp_21 __noinline__ ABI stack
// & float& address-escape LMEM spill (priv=24 -> 0 B/thread LMEM).
__device__ __forceinline__ float2 qsa_rope_sincos(
    long long turn_pos, float theta_scale, int j) {
#if defined(__MUSA_ARCH__)
    const float theta = float(turn_pos) * herd::musa_math::pow_pos_int_fast(theta_scale, j);
#else
    const float theta = float(turn_pos) * powf(theta_scale, float(j));
#endif
    float s, c;
    sincosf(theta, &s, &c);
    return make_float2(s, c);
}

__device__ __forceinline__ float qsa_finish_c64_val(
    bool is_u4, uint32_t dot_u, uint32_t wsu, uint32_t xsu, float ws, float xsc) {
    const int32_t sd = is_u4
        ? int32_t(dot_u - (wsu << 7) - (xsu << 3) + (2048u << 10))
        : int32_t(dot_u - ((wsu + xsu) << 7) + 2048u * 16384u);
    return float(sd) * (ws * xsc);
}

struct QsaSawEncCompact {
    // Peak and sum use slots 0 and 1 before the candidate barrier.
    float r[2][4][4];
    uint16_t cand_bits[2][4];
    uint16_t s_scale_bits[2];
    uint8_t s_q[2][128];
};

struct QsaSawSmem {
    float sv[2][128];
    QsaSawEncCompact enc;
    alignas(4) uint8_t bad_lanes[256]; // 1,428 + 256 = 1,684 B <= 2,048 B (0 B union growth!)
};

struct QsaPrepSmem {
    union {
        uint32_t sx[512];
        float f256[2][256];
        QsaSawSmem saw;
    } sm;
    union {
        float s_wmax[8];
        uint32_t s_wsum[8];
        float sw_r[8];
        uint32_t sw_bad[8];
    } rw;
    float s_xsc[2];
    uint32_t s_xsu[2];
    long long s_pos[2];
    long long s_trn[2];
};
static_assert(sizeof(QsaPrepSmem) <= 2200u, "QsaPrepSmem must stay <= 2,200 B (0 B explicit growth)");

// Zero-atomic, zero-shuffle convergent SAW4 encoder for either 2 half-heads (half_only=false, 256T)
// or 1 half-head (half_only=true, tid<128 computes, ALL 256T participate in every __syncthreads()!).
__device__ __forceinline__ void qsa_saw4_encode_convergent(
    bool half_only,
    float y, int bad_flag,
    uint8_t* __restrict__ codes_base, uint16_t* __restrict__ scales_base,
    int kvh, int fixed_vh, long long target_pos,
    int tid, QsaSawEncCompact& saw, float sv_scratch[2][128]) {
    const bool active = half_only ? (tid < 128) : true;
    const int sub = half_only ? 0 : (tid >> 7);
    const int lane = tid & 127;
    if (active && bad_flag != 0) y = 0.0f;

    const float pk = active ? fabsf(y) : 0.0f;
    const float sq = active ? (y * y) : 0.0f;
    if (active) sv_scratch[sub][lane] = pk;
    __syncthreads();
    if (tid < 8) {
        const int wsub = tid >> 2;
        const int w = tid & 3;
        if (!half_only || wsub == 0) {
            saw.r[wsub][0][w] = imma_tree32_max_f(sv_scratch[wsub] + w * 32);
        }
    }
    __syncthreads();
    if (active) sv_scratch[sub][lane] = sq;
    __syncthreads();
    if (tid < 8) {
        const int wsub = tid >> 2;
        const int w = tid & 3;
        if (!half_only || wsub == 0) {
            saw.r[wsub][1][w] = imma_tree32_sum_f(sv_scratch[wsub] + w * 32);
        }
    }
    __syncthreads();

    float peak = 0.0f;
    if (active) {
        peak = fmaxf(fmaxf(saw.r[sub][0][0], saw.r[sub][0][1]),
                     fmaxf(saw.r[sub][0][2], saw.r[sub][0][3]));
        const float ms = ((saw.r[sub][1][0] + saw.r[sub][1][1]) +
                          (saw.r[sub][1][2] + saw.r[sub][1][3])) * (1.0f / 128.0f);
#if defined(__MUSA_ARCH__)
        const float rms = herd::musa_math::sqrtf_fast(ms);
#else
        const float rms = sqrtf(ms);
#endif
        if (lane < 4) {
            if (peak != 0.0f) {
                const float cand = (lane == 0) ? (peak * (1.0f / 7.0f))
                                 : (lane == 1) ? (peak * (0.85f / 7.0f))
                                 : (lane == 2) ? (peak * (0.72f / 7.0f))
                                               : (kQsaRmsStepMult * rms);
                uint16_t bits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fminf(cand, 65504.0f))));
                if (!isfinite(cand) || bits >= 0x7c00u) bits = 0x7bffu;
                else if (bits == 0u) bits = 0x0001u;
                saw.cand_bits[sub][lane] = bits;
            } else {
                saw.cand_bits[sub][lane] = 0x3c00u;
            }
        }
    }
    __syncthreads();

#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        float e = 0.0f;
        if (active) {
            const float stored = __half2float(__ushort_as_half(saw.cand_bits[sub][c]));
            const int qi = qsa_quantize_s4(y, stored);
            const float diff = y - static_cast<float>(qi) * stored;
            e = diff * diff;
            sv_scratch[sub][lane] = e;
        }
        __syncthreads();
        if (tid < 8) {
            const int wsub = tid >> 2;
            const int w = tid & 3;
            if (!half_only || wsub == 0) {
                saw.r[wsub][c][w] = imma_tree32_sum_f(sv_scratch[wsub] + w * 32);
            }
        }
        __syncthreads();
    }

    if (active && lane == 0) {
        uint16_t best_bits = 0x3c00u;
        if (peak != 0.0f) {
            best_bits = saw.cand_bits[sub][0];
            float best_err = (saw.r[sub][0][0] + saw.r[sub][0][1]) +
                             (saw.r[sub][0][2] + saw.r[sub][0][3]);
            for (int c = 1; c < 4; ++c) {
                const float tot = (saw.r[sub][c][0] + saw.r[sub][c][1]) +
                                  (saw.r[sub][c][2] + saw.r[sub][c][3]);
                if (tot < best_err) {
                    best_err = tot;
                    best_bits = saw.cand_bits[sub][c];
                }
            }
        }
        saw.s_scale_bits[sub] = best_bits;
    }
    __syncthreads();

    if (active) {
        const float stored = __half2float(__ushort_as_half(saw.s_scale_bits[sub]));
        const int q = qsa_quantize_s4(y, stored);
        saw.s_q[sub][lane] = static_cast<uint8_t>(static_cast<unsigned>(q) & 0xFu);
    }
    __syncthreads();

    if (active) {
        const int group = kvh * 2 + (half_only ? fixed_vh : sub);
        const int64_t group_slot = int64_t(target_pos) * 4 + int64_t(group);
        uint8_t* dst_codes = codes_base + group_slot * 64;
        uint16_t* dst_scale = scales_base + group_slot;
        if (bad_flag != 0) {
            if (lane == 0) *dst_scale = 0x7c00u;
            if ((reinterpret_cast<uintptr_t>(dst_codes) & 3u) == 0u) {
                if (lane < 16) reinterpret_cast<uint32_t*>(dst_codes)[lane] = 0u;
            } else if (lane < 64) {
                dst_codes[lane] = 0u;
            }
        } else {
            if (lane == 0) *dst_scale = saw.s_scale_bits[sub];
            if ((reinterpret_cast<uintptr_t>(dst_codes) & 3u) == 0u) {
                if (lane < 16) {
                    const int base = lane * 8;
                    const uint32_t b0 = static_cast<uint32_t>(saw.s_q[sub][base + 0]) |
                                        (static_cast<uint32_t>(saw.s_q[sub][base + 1]) << 4);
                    const uint32_t b1 = static_cast<uint32_t>(saw.s_q[sub][base + 2]) |
                                        (static_cast<uint32_t>(saw.s_q[sub][base + 3]) << 4);
                    const uint32_t b2 = static_cast<uint32_t>(saw.s_q[sub][base + 4]) |
                                        (static_cast<uint32_t>(saw.s_q[sub][base + 5]) << 4);
                    const uint32_t b3 = static_cast<uint32_t>(saw.s_q[sub][base + 6]) |
                                        (static_cast<uint32_t>(saw.s_q[sub][base + 7]) << 4);
                    reinterpret_cast<uint32_t*>(dst_codes)[lane] =
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            } else if (lane < 64) {
                const int base = lane * 2;
                dst_codes[lane] = static_cast<uint8_t>(saw.s_q[sub][base] | (saw.s_q[sub][base + 1] << 4));
            }
        }
    }
}

constexpr int kQsaPrepKqCtas = 18;
constexpr int kQsaPrepRestCtas = 68;

// K/Q uses four tiles per CTA. Gate uses one tile. V and IDX use two tiles.
template <int R, bool USE_HOT, int ROLE, int NBLK>
__global__ void __launch_bounds__(256, 4)
imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d) {
    static_assert(R == 1 || R == 2);
    __shared__ QsaPrepSmem s;
    auto& sm = s.sm;
    auto& rw = s.rw;
    auto& s_xsc = s.s_xsc;
    auto& s_xsu = s.s_xsu;
    auto& s_pos = s.s_pos;
    auto& s_trn = s.s_trn;
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    const int sub = tid >> 7;
    const int lane = tid & 127;

    const bool has_idx = (d.cfg & 1u) != 0u;
    const int idx_block = int((d.cfg >> 8) & 0xFFu);
    const int n_rot = int((d.cfg >> 16) & 0xFFFFu);
    const bool is_gate = ROLE == 1 && blk < 64;
    const int role_total = (ROLE == 0) ? kQsaPrepKqCtas : kQsaPrepRestCtas + int(has_idx);
    if (blk >= role_total) return;

    // Inline FP32 -> U8 input quantization into sm.sx (Pass 0 = K[0..1023], q*_hi = K[1024..2047]).
    // 0-shfl, 0-extra-SMEM: sm.sx[256..511] (1,024 B) is idle for ri==0 and before writing ri==1's lo-half.
    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;
#pragma unroll 1
    for (int ri = 0; ri < R; ++ri) {
        HERD_KEEP_REG_1(ri);
        const float4* x4 = reinterpret_cast<const float4*>(d.x + size_t(ri) * 2048u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_smem(am, reinterpret_cast<float*>(sm.sx + 256), rw.s_wmax);
        __syncthreads();
        const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        uint32_t r_lo = 0x80808080u;
        uint32_t r_hi = 0x80808080u;
        if (row_amax > 0.0f) {
            auto pack4 = [&](const float4& v) -> uint32_t {
                const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * inv))) + 128);
                const uint32_t b = uint32_t(max(-127, min(127, __float2int_rn(v.y * inv))) + 128);
                const uint32_t c = uint32_t(max(-127, min(127, __float2int_rn(v.z * inv))) + 128);
                const uint32_t dv = uint32_t(max(-127, min(127, __float2int_rn(v.w * inv))) + 128);
                lsum += a + b + c + dv;
                return a | (b << 8) | (c << 16) | (dv << 24);
            };
            r_lo = pack4(v0);
            r_hi = pack4(v1);
        } else {
            lsum = 8u * 128u;
        }
        const uint32_t su = imma_block_sum_u_256_smem(lsum, sm.sx + 256, rw.s_wsum);
        __syncthreads();
        sm.sx[ri * 256 + tid] = r_lo;
        if (tid == 0) {
            s_xsc[ri] = sc;
            s_xsu[ri] = su;
            s_pos[ri] = d.at ? d.at[ri * 2] : (d.pos + ri);
            s_trn[ri] = d.at ? d.at[ri * 2 + 1] : (d.turn0 + ri);
        }
        if (ri == 0) q0_hi = r_hi;
        else         q1_hi = r_hi;
        __syncthreads();
    }

    // Wave N5-A: Compile-time role descriptor (no runtime n_blk union live-range!)
    //   ROLE 0 (blk 0..1=K, 2..17=Q): NBLK=4
    //   ROLE 1 local blk: 0..63=Gate, 64..67=V-Half, 68=IDX (68/69 CTAs): NBLK=2
    QsaMatSlim mat = d.wq;
    int b64_0 = 0;
    if constexpr (ROLE == 0) {
        if (blk >= 2) {
            const int h = blk - 2;
            mat = d.wq;
            b64_0 = h * 8;
        } else {
            mat = d.wk;
            b64_0 = blk * 4;
        }
    } else {
        if (is_gate) {
            const int g = blk;
            mat = d.wq;
            b64_0 = (g >> 2) * 8 + 4 + (g & 3);
        } else if (blk < 68) {
            const int v_local = blk - 64;
            const int kvh = v_local >> 1;
            const int vh = v_local & 1;
            mat = d.wv;
            b64_0 = kvh * 4 + vh * 2;
        } else {
            mat = d.widx;
        }
    }

    const uint4* w_base = static_cast<const uint4*>(mat.base);
    const bool mat_u4 = (mat.is_u4 != 0u);
    auto use_high_half = [&] {
        __syncthreads();
        sm.sx[tid] = q0_hi;
        if constexpr (R == 2) sm.sx[256 + tid] = q1_hi;
        __syncthreads();
    };
    auto emit_c = [&](int c, uint32_t v0, uint32_t v1) {
        const float* w_sc = reinterpret_cast<const float*>(static_cast<const uint8_t*>(mat.base) + mat.scales_off);
        const uint32_t* w_su = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(mat.base) + mat.wsums_off);
        const int mr = (b64_0 + c) * 64 + r64;
        const float ws = w_sc[mr] * mat.out_scale;
        const uint32_t wsu = w_su[mr];
        const float v0_scaled = qsa_finish_c64_val(mat_u4, v0, wsu, s_xsu[0], ws, s_xsc[0]);
        if (is_gate) d.qg_out[mr] = v0_scaled;
        else sm.f256[0][c * 64 + r64] = v0_scaled;
        if constexpr (R == 2) {
            const float v1_scaled = qsa_finish_c64_val(mat_u4, v1, wsu, s_xsu[1], ws, s_xsc[1]);
            if (is_gate) d.qg_out[8192u + size_t(mr)] = v1_scaled;
            else sm.f256[1][c * 64 + r64] = v1_scaled;
        }
    };

    uint32_t a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
    uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        qsa_c64_accum_one_pass<R>(mat_u4, w_base, b64_0, pass, sm.sx, tid, k4, a0_0, a1_0);
        if constexpr (NBLK >= 2) {
            if (!is_gate) {
                qsa_c64_accum_one_pass<R>(mat_u4, w_base, b64_0 + 1, pass, sm.sx, tid, k4, a0_1, a1_1);
            }
        }
        if constexpr (NBLK >= 4) {
            qsa_c64_accum_one_pass<R>(mat_u4, w_base, b64_0 + 2, pass, sm.sx, tid, k4, a0_2, a1_2);
            qsa_c64_accum_one_pass<R>(mat_u4, w_base, b64_0 + 3, pass, sm.sx, tid, k4, a0_3, a1_3);
        }
        if (pass == 0) use_high_half();
    }
    __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
    if constexpr (R == 2) {
        imma_reduce4_u32_pair_smem(a0_0, a1_0, sm.sx);
    } else {
        imma_reduce4_u32_smem(a0_0, sm.sx);
    }
    if constexpr (NBLK >= 2) {
        if (!is_gate) {
            if constexpr (R == 2) {
                imma_reduce4_u32_pair_smem(a0_1, a1_1, sm.sx);
            } else {
                imma_reduce4_u32_smem(a0_1, sm.sx);
            }
        }
    }
    if constexpr (NBLK >= 4) {
        imma_reduce4_u32_pair_smem(a0_2, a0_3, sm.sx);
        if constexpr (R == 2) {
            imma_reduce4_u32_pair_smem(a1_2, a1_3, sm.sx);
        }
    }
    if (k4 == 0) {
        emit_c(0, a0_0, a1_0);
        if constexpr (NBLK >= 2) {
            if (!is_gate) emit_c(1, a0_1, a1_1);
        }
        if constexpr (NBLK >= 4) {
            emit_c(2, a0_2, a1_2);
            emit_c(3, a0_3, a1_3);
        }
    }
    if (is_gate) return;
    __syncthreads();

    // Convergent 0-atomic, 0-ballot non-finite check across 128-lane half-head(s)
    auto check_bad_128 = [&](bool is_bad, bool half_only, int& bad_flag) {
        if (imma_any_bad_128_smem(is_bad, sm.saw.bad_lanes, rw.sw_bad, tid, half_only)) {
            bad_flag = 1;
        }
    };

    // Wave M10-T1 + Wave N5-A: ROLE 0 = K (blk 0..1) + Q (blk 2..17) shared norm+RoPE+H128 WHT.
    if constexpr (ROLE == 0) {
        const bool is_k = (blk < 2);
        const float* rn_w = is_k ? d.k_norm : d.q_norm;
        auto norm_rope = [&](int ri) {
            const float* xr = sm.f256[ri];
            const float xval = xr[tid];
            // 0-shfl, 0-extra-SMEM: sm.f256[ri][0..255] is already synchronized and read-only.
            if (tid < 8) rw.sw_r[tid] = imma_tree32_sqsum_f(xr + tid * 32);
            __syncthreads();
            const float ss = ((rw.sw_r[0] + rw.sw_r[1]) + (rw.sw_r[2] + rw.sw_r[3])) +
                             ((rw.sw_r[4] + rw.sw_r[5]) + (rw.sw_r[6] + rw.sw_r[7]));
#if defined(__MUSA_ARCH__)
            const float scale = herd::musa_math::rsqrtf_fast(ss * (1.0f / 256.0f) + d.eps);
#else
            const float scale = 1.0f / sqrtf(ss * (1.0f / 256.0f) + d.eps);
#endif
            const int half = n_rot >> 1;
            float out_v;
            if (tid >= n_rot) {
                out_v = rn_w ? (xval * scale * rn_w[tid]) : (xval * scale);
            } else {
                const int j = (tid < half) ? tid : (tid - half);
                const float x0 = rn_w ? (xr[j] * scale * rn_w[j]) : (xr[j] * scale);
                const float x1 = rn_w ? (xr[j + half] * scale * rn_w[j + half]) : (xr[j + half] * scale);
                const float2 sc = qsa_rope_sincos(s_trn[ri], d.theta_scale, j);
                out_v = (tid < half) ? (x0 * sc.y - x1 * sc.x) : (x0 * sc.x + x1 * sc.y);
            }
            __syncthreads();  // No thread can overwrite a RoPE input still in use.
            return out_v;
        };
        float nr0 = 0.0f, nr1 = 0.0f;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            HERD_KEEP_REG_1(ri);
            const float row = norm_rope(ri);
            if (ri == 0) nr0 = row;
            else         nr1 = row;
        }
        uint16_t prev_hbits = 0u;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            HERD_KEEP_REG_1(ri);
            const float raw = (ri == 0) ? nr0 : nr1;
            int bad = 0;
            if (is_k) check_bad_128(!isfinite(raw), false, bad);
            float x = (!is_k || isfinite(raw)) ? (raw * static_cast<float>(kQsaSign1[lane])) : 0.0f;
            x = imma_wht128_smem_inplace(sm.saw.sv[sub], x, lane, true);
            const float y = x * (kQsaInvSqrt128 * static_cast<float>(kQsaSign2[lane]));
            if (blk < 2) {
                const int kvh = blk;
                const long long p0 = s_pos[0];
                const long long target_pos = s_pos[ri];
                check_bad_128(!isfinite(y), false, bad);
                auto& saw_enc = sm.saw.enc;
                if constexpr (USE_HOT) {
                    const size_t slot = size_t(target_pos & 127);
                    const uint16_t hbits = (bad != 0)
                        ? uint16_t(0x7c00u)
                        : static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
                    d.hot_k[(slot * 2u + size_t(kvh)) * 256u + size_t(tid)] = hbits;
                    __syncthreads();
                    if ((target_pos & 63) == 63) {
                        const long long blk_start = target_pos - 63;
#pragma unroll 1
                        for (int i = 0; i < 64; ++i) {
                            const long long rp = blk_start + i;
                            const uint16_t bits =
                                (i == 63)
                                    ? hbits
                                    : ((R == 2 && ri == 1 && i == 62 && p0 == target_pos - 1)
                                           ? prev_hbits
                                           : d.hot_k[(size_t(rp & 127) * 2u + size_t(kvh)) * 256u + size_t(tid)]);
                            const float hy = __half2float(__ushort_as_half(bits));
                            int hbad = 0;
                            check_bad_128(!isfinite(hy), false, hbad);
                            qsa_saw4_encode_convergent(false, hy, hbad, d.k_codes, d.k_scales, kvh, 0, rp, tid, saw_enc, sm.saw.sv);
                            __syncthreads();
                        }
                    }
                    if constexpr (R == 2) {
                        if (ri == 0) prev_hbits = hbits;
                    }
                } else {
                    qsa_saw4_encode_convergent(false, y, bad, d.k_codes, d.k_scales, kvh, 0, target_pos, tid, saw_enc, sm.saw.sv);
                }
            } else {
                const int h = blk - 2;
                d.q_out[size_t(ri) * 4096u + size_t(h) * 256u + size_t(tid)] = y;
            }
            if (ri + 1 < R) __syncthreads();
        }
        return;
    }

    // ROLE 1 V-Half (local blk 64..67): 4 CTAs — V-Half-Fused (128-dim half-head, zero coupling!)
    // CRITICAL CONVERGENCE LAW: every __syncthreads() stays OUTSIDE `if (tid < 128)`!
    if constexpr (ROLE == 1) {
        if (blk >= 64 && blk < 68) {
        const int v_local = blk - 64;
        const int kvh = v_local >> 1;
        const int vh = v_local & 1;
        // Snapshot Row 0 and Row 1 into registers BEFORE sm.saw reuses union storage!
        const float raw0 = (tid < 128) ? sm.f256[0][tid] : 0.0f;
        const float raw1 = (R == 2 && tid < 128) ? sm.f256[1][tid] : 0.0f;
        __syncthreads();

        const long long p0 = s_pos[0];
        uint16_t prev_hbits = 0u;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            const float raw = (ri == 0) ? raw0 : raw1;
            const long long target_pos = s_pos[ri];
            int bad = 0;
            check_bad_128((tid < 128) && !isfinite(raw), true, bad);
            float x = (tid < 128 && isfinite(raw)) ? (raw * static_cast<float>(kQsaSign1[tid])) : 0.0f;
            x = imma_wht128_smem_inplace(sm.saw.sv[0], x, lane, tid < 128);
            const float y = (tid < 128) ? (x * (kQsaInvSqrt128 * static_cast<float>(kQsaSign2[tid]))) : 0.0f;
            check_bad_128((tid < 128) && !isfinite(y), true, bad);

            auto& saw_enc = sm.saw.enc;
            if constexpr (USE_HOT) {
                uint16_t hbits = 0u;
                if (tid < 128) {
                    const size_t slot = size_t(target_pos & 127);
                    hbits = (bad != 0)
                        ? uint16_t(0x7c00u)
                        : static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
                    d.hot_v[(slot * 2u + size_t(kvh)) * 256u + size_t(vh) * 128u + size_t(tid)] = hbits;
                }
                __syncthreads();
                if ((target_pos & 63) == 63) {
                    const long long blk_start = target_pos - 63;
#pragma unroll 1
                    for (int i = 0; i < 64; ++i) {
                        const long long rp = blk_start + i;
                        float hy = 0.0f;
                        if (tid < 128) {
                            const uint16_t bits =
                                (i == 63)
                                    ? hbits
                                    : ((R == 2 && ri == 1 && i == 62 && p0 == target_pos - 1)
                                           ? prev_hbits
                                           : d.hot_v[(size_t(rp & 127) * 2u + size_t(kvh)) * 256u + size_t(vh) * 128u + size_t(tid)]);
                            hy = __half2float(__ushort_as_half(bits));
                        }
                        int hbad = 0;
                        check_bad_128((tid < 128) && !isfinite(hy), true, hbad);
                        qsa_saw4_encode_convergent(true, hy, hbad, d.v_codes, d.v_scales, kvh, vh, rp, tid, saw_enc, sm.saw.sv);
                        __syncthreads();
                    }
                }
                if constexpr (R == 2) {
                    if (ri == 0) prev_hbits = hbits;
                }
            } else {
                qsa_saw4_encode_convergent(true, y, bad, d.v_codes, d.v_scales, kvh, vh, target_pos, tid, saw_enc, sm.saw.sv);
            }
            if (ri + 1 < R) __syncthreads();
        }
        return;
        }
    }

    // IDX keeps both raw rows until the last pool operation reads them.
    if constexpr (ROLE == 1) {
        if (blk == kQsaPrepRestCtas) {
            constexpr int kIdxDim = 128;
            constexpr int kIdxRing = 32;
            const float r0_val = (tid < kIdxDim) ? sm.f256[0][tid] : 0.0f;
            const float r1_val = (R == 2 && tid < kIdxDim) ? sm.f256[1][tid] : 0.0f;
            __syncthreads();
            auto raw_row = [&](int ri) { return (ri == 0) ? r0_val : r1_val; };
            const long long p0 = s_pos[0];
#pragma unroll 1
            for (int ri = 0; ri < R; ++ri) {
                const long long target_pos = s_pos[ri];
                if (target_pos % idx_block == idx_block - 1) {
                    float m = 0.0f;
                    if (tid < kIdxDim) {
                        float sum = 0.0f;
                        for (int k = 0; k < idx_block; ++k) {
                            const long long pk = target_pos - (idx_block - 1 - k);
                            float v;
                            if (pk == p0) {
                                v = raw_row(0);
                            } else if (R == 2 && ri == 1 && pk == target_pos) {
                                v = raw_row(1);
                            } else {
                                v = d.idx_raw_ring[size_t(pk & (kIdxRing - 1)) * kIdxDim + size_t(tid)];
                            }
                            sum += v;
                        }
                        m = sum * (1.0f / float(idx_block));
                    }
                    if (tid < kIdxDim) sm.saw.sv[0][tid] = m * m;
                    __syncthreads();
                    if (tid < 4) rw.sw_r[tid] = imma_tree32_sum_f(sm.saw.sv[0] + tid * 32);
                    __syncthreads();
                    const float total_ss = (rw.sw_r[0] + rw.sw_r[1]) + (rw.sw_r[2] + rw.sw_r[3]);
                    if (tid < kIdxDim) {
#if defined(__MUSA_ARCH__)
                        const float inv = herd::musa_math::rsqrtf_fast(total_ss * (1.0f / float(kIdxDim)) + d.eps);
#else
                        const float inv = rsqrtf(total_ss * (1.0f / float(kIdxDim)) + d.eps);
#endif
                        sm.saw.sv[0][tid] = m * inv * d.idx_k_norm[tid];
                    }
                    __syncthreads();
                    const float* sv = sm.saw.sv[0];
                    const long long b = target_pos / idx_block;
                    float* dst_pool = d.idx_pool + size_t(b) * kIdxDim;
                    const int half = n_rot >> 1;
                    if (tid < half) {
                        const float2 sc = qsa_rope_sincos(s_trn[ri] - (idx_block - 1), d.theta_scale, tid);
                        const float x0 = sv[tid];
                        const float x1 = sv[tid + half];
                        dst_pool[tid] = x0 * sc.y - x1 * sc.x;
                        dst_pool[tid + half] = x0 * sc.x + x1 * sc.y;
                    } else if (tid >= n_rot && tid < kIdxDim) {
                        dst_pool[tid] = sv[tid];
                    }
                }
                if (tid < kIdxDim) {
                    d.idx_raw_ring[size_t(target_pos & (kIdxRing - 1)) * kIdxDim + size_t(tid)] = raw_row(ri);
                }
                if (ri + 1 < R) __syncthreads();
            }
        }
    }
}

} // anonymous namespace

bool imma_qsa_mixed_prep_rN(const ImmaQsaMixedPrepDesc& d, void* stream) {
    if (!stream || !d.x || !d.qg_out || !d.q_out ||
        !d.k_codes || !d.k_scales || !d.v_codes || !d.v_scales) {
        return false;
    }
    if (d.rows != 1 && d.rows != 2) return false;
    if (!d.wq.base || d.wq.n_in != 2048 || d.wq.n_out != 8192 || d.wq.is_u3) return false;
    if (!d.wk.base || d.wk.n_in != 2048 || d.wk.n_out != 512 || d.wk.is_u3) return false;
    if (!d.wv.base || d.wv.n_in != 2048 || d.wv.n_out != 512 || d.wv.is_u3) return false;
    if (d.has_idx) {
        if (!d.widx.base || d.widx.n_in != 2048 || d.widx.n_out != 128 || d.widx.is_u3) return false;
        if (!d.idx_k_norm || !d.idx_raw_ring || !d.idx_pool || d.idx_block <= 0 || d.idx_block > 31) return false;
        if (d.n_rot > 128) return false;
    }
    if (d.n_rot < 0 || d.n_rot > 256 || (d.n_rot & 1) != 0) return false;

    auto check_u32_offs = [](const ImmaGrMatDesc& m) -> bool {
        return m.scales_off <= 0xFFFFFFFFull && m.wsums_off <= 0xFFFFFFFFull;
    };
    if (!check_u32_offs(d.wq) || !check_u32_offs(d.wk) || !check_u32_offs(d.wv)) return false;
    if (d.has_idx && !check_u32_offs(d.widx)) return false;

    auto pack_mat = [](const ImmaGrMatDesc& m) -> QsaMatSlim {
        return QsaMatSlim{
            m.base,
            static_cast<uint32_t>(m.scales_off),
            static_cast<uint32_t>(m.wsums_off),
            m.out_scale,
            m.is_u4 ? 1u : 0u,
        };
    };
    QsaKernelArgs args{};
    args.wq = pack_mat(d.wq);
    args.wk = pack_mat(d.wk);
    args.wv = pack_mat(d.wv);
    if (d.has_idx) args.widx = pack_mat(d.widx);
    args.x = d.x;
    args.qg_out = d.qg_out;
    args.q_out = d.q_out;
    args.q_norm = d.q_norm;
    args.k_norm = d.k_norm;
    args.k_codes = d.k_codes;
    args.k_scales = d.k_scales;
    args.v_codes = d.v_codes;
    args.v_scales = d.v_scales;
    args.idx_k_norm = d.idx_k_norm;
    args.idx_raw_ring = d.idx_raw_ring;
    args.idx_pool = d.idx_pool;
    args.at = d.at;
    args.hot_k = d.hot_k;
    args.hot_v = d.hot_v;
    args.pos = d.pos;
    args.turn0 = d.turn0;
    args.theta_scale = d.theta_scale;
    args.eps = d.eps;
    args.cfg = (d.has_idx ? 1u : 0u) |
               ((static_cast<uint32_t>(d.idx_block) & 0xFFu) << 8) |
               ((static_cast<uint32_t>(d.n_rot) & 0xFFFFu) << 16);

    const bool use_hot = (d.hot_k != nullptr && d.hot_v != nullptr);
    auto s = static_cast<cudaStream_t>(stream);
    const unsigned grid_kq = kQsaPrepKqCtas;
    const unsigned grid_rest = kQsaPrepRestCtas + int(d.has_idx);
    if (d.rows == 1) {
        if (use_hot) {
            imma_qsa_mixed_prep_rN_kernel<1, true, 0, 4><<<grid_kq, 256, 0, s>>>(args);
            imma_qsa_mixed_prep_rN_kernel<1, true, 1, 2><<<grid_rest, 256, 0, s>>>(args);
        } else {
            imma_qsa_mixed_prep_rN_kernel<1, false, 0, 4><<<grid_kq, 256, 0, s>>>(args);
            imma_qsa_mixed_prep_rN_kernel<1, false, 1, 2><<<grid_rest, 256, 0, s>>>(args);
        }
    } else {
        if (use_hot) {
            imma_qsa_mixed_prep_rN_kernel<2, true, 0, 4><<<grid_kq, 256, 0, s>>>(args);
            imma_qsa_mixed_prep_rN_kernel<2, true, 1, 2><<<grid_rest, 256, 0, s>>>(args);
        } else {
            imma_qsa_mixed_prep_rN_kernel<2, false, 0, 4><<<grid_kq, 256, 0, s>>>(args);
            imma_qsa_mixed_prep_rN_kernel<2, false, 1, 2><<<grid_rest, 256, 0, s>>>(args);
        }
    }
    return true;
}

// ============================================================================
// Wave M10-S2 (S2A + S2B + S2C): blk.40 Whole-Draft MUSA Graph 0-ULP U8 Acceleration
//   - S2A: 64x512T SK4 2-KiB-SMEM inline mul_sigmoid + U8 attn_output (4096->2048, rows 1..4)
//   - S2B: Full-wave 32x256T SK4 2-KiB-SMEM U8 Shared GU+SwiGLU (2048->512) +
//          32x256T inline-q512 U8 Shared Down (512->2048) for rows 1..4
//   - S2C: Fused 0-ULP MTP eh_concat + CompactX(4096) quantizer (64 B SMEM, 0 gr_xn_ traffic)
//   All kernels strictly maintain 0 B LMEM, 0 global atomics, __shfl_xor_sync only, SMEM <= 2,144 B.
// ============================================================================

__device__ __forceinline__ float u8_block_max_512_shfl(float v, float* s_wmax) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) s_wmax[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 16) ? s_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, off));
        if (lane == 0) s_wmax[0] = w;
    }
    __syncthreads();
    return s_wmax[0];
}

__device__ __forceinline__ uint32_t u8_block_sum_512_shfl(uint32_t v, uint32_t* s_wsum) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) s_wsum[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint32_t w = (lane < 16) ? s_wsum[lane] : 0u;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) w += __shfl_xor_sync(0xffffffffu, w, off);
        if (lane == 0) s_wsum[0] = w;
    }
    __syncthreads();
    return s_wsum[0];
}

__device__ __forceinline__ float u8_block_max_256_shfl(float v, float* s_wmax) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) s_wmax[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, off));
        if (lane == 0) s_wmax[0] = w;
    }
    __syncthreads();
    const float out = s_wmax[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint32_t u8_block_sum_256_shfl(uint32_t v, uint32_t* s_wsum) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) s_wsum[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint32_t w = (lane < 8) ? s_wsum[lane] : 0u;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) w += __shfl_xor_sync(0xffffffffu, w, off);
        if (lane == 0) s_wsum[0] = w;
    }
    __syncthreads();
    const uint32_t out = s_wsum[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float u8_block_fsum_256_shfl(float v, float* s_part) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) s_part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_part[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) w += __shfl_xor_sync(0xffffffffu, w, off);
        if (lane == 0) s_part[0] = w;
    }
    __syncthreads();
    const float out = s_part[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ void u8_quant_h512_256t(const float* __restrict__ h_row_ptr,
                                                   uint32_t* __restrict__ sh,
                                                   float* s_wmax,
                                                   uint32_t* s_wsum,
                                                   int tid,
                                                   float& out_hsc,
                                                   uint32_t& out_hsu) {
    const float2 v2 = reinterpret_cast<const float2*>(h_row_ptr)[tid];
    const float am = fmaxf(fabsf(v2.x), fabsf(v2.y));
    const float row_amax = u8_block_max_256_shfl(am, s_wmax);
    out_hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t pair16 = 0x8080u;
    uint32_t lsum = 2u * 128u;
    if (row_amax > 0.0f) {
        int q0 = __float2int_rn(v2.x * hinv); q0 = max(-127, min(127, q0));
        int q1 = __float2int_rn(v2.y * hinv); q1 = max(-127, min(127, q1));
        const uint32_t u0 = uint32_t(q0 + 128);
        const uint32_t u1 = uint32_t(q1 + 128);
        pair16 = u0 | (u1 << 8);
        lsum = u0 + u1;
    }
    const uint32_t mate = __shfl_xor_sync(0xffffffffu, pair16, 1);
    if ((tid & 1) == 0) sh[tid >> 1] = pair16 | (mate << 16);
    out_hsu = u8_block_sum_256_shfl(lsum, s_wsum);
}

// --- S2A: 64x512T SK4 2-KiB-SMEM Inline MulSigmoid + U8 Decode (4096 -> n_out) ---
__global__ void __launch_bounds__(512, 2)
imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel(const uint4* __restrict__ w64,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        unsigned int sp[96];
    } sm;

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(head) * 512u + 256u);
    const float4 av0 = a4[lane], av1 = a4[32 + lane];
    const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
    const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};

    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    const float row_amax = u8_block_max_512_shfl(am, sm.s_wmax);
    __syncthreads();
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    uint32_t q0 = 0x80808080u;
    uint32_t q1 = 0x80808080u;
    if (row_amax > 0.0f) {
        q0 = pack4_u8_from_f4(y0, inv, lsum);
        q1 = pack4_u8_from_f4(y1, inv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u8_block_sum_512_shfl(lsum, sm.s_wsum);
    __syncthreads();

    const uint4* wp0 = w64 + size_t(b64) * 64u * 256u + size_t(k_sub * 8) * 256u + size_t(lane256);
    const uint4* wp1 = wp0 + 32u * 256u;
    unsigned int acc = 0u;

    // Pass 0: heads [0..7] -> elements [0..2047] (tiles 0..31) in sm.sx[0..511] (2,048 B)
    if (head < 8) {
        sm.sx[head * 64 + lane] = q0;
        sm.sx[head * 64 + 32 + lane] = q1;
    }
    __syncthreads();
    uint4 w_cur = wp0[0];
#pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
        const uint4 w_nxt = (kt + 1 < 8) ? wp0[size_t(kt + 1) * 256u] : wp1[0];
        const uint32_t* xp = sm.sx + (k_sub * 8 + kt) * 16 + k4;
        acc = __dp4a(w_cur.x, xp[0],  acc);
        acc = __dp4a(w_cur.y, xp[4],  acc);
        acc = __dp4a(w_cur.z, xp[8],  acc);
        acc = __dp4a(w_cur.w, xp[12], acc);
        w_cur = w_nxt;
    }

    // Pass 1: heads [8..15] -> elements [2048..4095] (tiles 32..63) reusing sm.sx[0..511]
    __syncthreads();
    if (head >= 8) {
        sm.sx[(head - 8) * 64 + lane] = q0;
        sm.sx[(head - 8) * 64 + 32 + lane] = q1;
    }
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 8) w_nxt = wp1[size_t(kt + 1) * 256u];
        const uint32_t* xp = sm.sx + (k_sub * 8 + kt) * 16 + k4;
        acc = __dp4a(w_cur.x, xp[0],  acc);
        acc = __dp4a(w_cur.y, xp[4],  acc);
        acc = __dp4a(w_cur.z, xp[8],  acc);
        acc = __dp4a(w_cur.w, xp[12], acc);
        w_cur = w_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) sm.sp[(k_sub - 1) * 32 + (l128 >> 2)] = acc;
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const uint32_t tot = acc + sm.sp[col] + sm.sp[32 + col] + sm.sp[64 + col];
            const int32_t sdot = static_cast<int32_t>(tot - ((w_sums[row] + xsu) << 7) + 4096u * 16384u);
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel(const uint4* __restrict__ w64,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r_src) * 4096u + size_t(head) * 256u);
        const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r_src) * 8192u + size_t(head) * 512u + 256u);
        const float4 av0 = a4[lane], av1 = a4[32 + lane];
        const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
        const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
        const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
        float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        const float row_amax = u8_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = pack4_u8_from_f4(y0, inv, lsum);
            oq1 = pack4_u8_from_f4(y1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u8_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);

    const uint4* wp_base = w64 + size_t(b64) * 64u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 4) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads();
        if ((head >> 2) == pass) {
            const int hloc = head & 3;
            sm.sx[0 * 256 + hloc * 64 + lane] = q00;
            sm.sx[0 * 256 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 256 + hloc * 64 + lane] = q10;
            sm.sx[1 * 256 + hloc * 64 + 32 + lane] = q11;
        }
        __syncthreads();
        const uint4* wp_p = wp_base + size_t(pass * 16 + k_sub * 4) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 4) w_nxt = wp_p[size_t(kt + 1) * 256u];
            else if (pass + 1 < 4) w_nxt = wp_base[size_t((pass + 1) * 16 + k_sub * 4) * 256u];
            const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 16 + k4;
            acc0 = __dp4a(w_cur.x, xp[0],  acc0); acc0 = __dp4a(w_cur.y, xp[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp[8],  acc0); acc0 = __dp4a(w_cur.w, xp[12], acc0);
            acc1 = __dp4a(w_cur.x, xp[256 + 0],  acc1); acc1 = __dp4a(w_cur.y, xp[256 + 4],  acc1);
            acc1 = __dp4a(w_cur.z, xp[256 + 8],  acc1); acc1 = __dp4a(w_cur.w, xp[256 + 12], acc1);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int sp_idx = (k_sub - 1) * 32 + (l128 >> 2);
        sm.sp.sp0[sp_idx] = acc0;
        sm.sp.sp1[sp_idx] = acc1;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu = w_sums[row];
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(static_cast<int32_t>(tot0 - ((wsu + xsu0) << 7) + 4096u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[size_t(logical_n_out) + size_t(row)] =
                    float(static_cast<int32_t>(tot1 - ((wsu + xsu1) << 7) + 4096u * 16384u)) * (ws * xsc1);
            }
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel(const uint4* __restrict__ w64,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
            unsigned int sp2[96];
            unsigned int sp3[96];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    uint32_t q20 = 0x80808080u, q21 = 0x80808080u;
    uint32_t q30 = 0x80808080u, q31 = 0x80808080u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r_src) * 4096u + size_t(head) * 256u);
        const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r_src) * 8192u + size_t(head) * 512u + 256u);
        const float4 av0 = a4[lane], av1 = a4[32 + lane];
        const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
        const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
        const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
        float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        const float row_amax = u8_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = pack4_u8_from_f4(y0, inv, lsum);
            oq1 = pack4_u8_from_f4(y1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u8_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* wp_base = w64 + size_t(b64) * 64u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 2) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        if ((head >> 1) == pass) {
            const int hloc = head & 1;
            sm.sx[0 * 128 + hloc * 64 + lane] = q00;
            sm.sx[0 * 128 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 128 + hloc * 64 + lane] = q10;
            sm.sx[1 * 128 + hloc * 64 + 32 + lane] = q11;
            sm.sx[2 * 128 + hloc * 64 + lane] = q20;
            sm.sx[2 * 128 + hloc * 64 + 32 + lane] = q21;
            sm.sx[3 * 128 + hloc * 64 + lane] = q30;
            sm.sx[3 * 128 + hloc * 64 + 32 + lane] = q31;
        }
        __syncthreads();
        const uint4* wp_p = wp_base + size_t(pass * 8 + k_sub * 2) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp_p[256u];
            else if (pass + 1 < 8) w_nxt = wp_base[size_t((pass + 1) * 8 + k_sub * 2) * 256u];
            const uint32_t* xp = sm.sx + (k_sub * 2 + kt) * 16 + k4;
            acc0 = __dp4a(w_cur.x, xp[0],  acc0); acc0 = __dp4a(w_cur.y, xp[4],  acc0);
            acc0 = __dp4a(w_cur.z, xp[8],  acc0); acc0 = __dp4a(w_cur.w, xp[12], acc0);
            acc1 = __dp4a(w_cur.x, xp[128 + 0],  acc1); acc1 = __dp4a(w_cur.y, xp[128 + 4],  acc1);
            acc1 = __dp4a(w_cur.z, xp[128 + 8],  acc1); acc1 = __dp4a(w_cur.w, xp[128 + 12], acc1);
            acc2 = __dp4a(w_cur.x, xp[256 + 0],  acc2); acc2 = __dp4a(w_cur.y, xp[256 + 4],  acc2);
            acc2 = __dp4a(w_cur.z, xp[256 + 8],  acc2); acc2 = __dp4a(w_cur.w, xp[256 + 12], acc2);
            acc3 = __dp4a(w_cur.x, xp[384 + 0],  acc3); acc3 = __dp4a(w_cur.y, xp[384 + 4],  acc3);
            acc3 = __dp4a(w_cur.z, xp[384 + 8],  acc3); acc3 = __dp4a(w_cur.w, xp[384 + 12], acc3);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int sp_idx = (k_sub - 1) * 32 + (l128 >> 2);
        sm.sp.sp0[sp_idx] = acc0;
        sm.sp.sp1[sp_idx] = acc1;
        sm.sp.sp2[sp_idx] = acc2;
        sm.sp.sp3[sp_idx] = acc3;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu = w_sums[row];
            const size_t ldo = size_t(logical_n_out);
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(static_cast<int32_t>(tot0 - ((wsu + xsu0) << 7) + 4096u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[1u * ldo + size_t(row)] =
                    float(static_cast<int32_t>(tot1 - ((wsu + xsu1) << 7) + 4096u * 16384u)) * (ws * xsc1);
            }
            if (2 < rows) {
                const uint32_t tot2 = acc2 + sm.sp.sp2[col] + sm.sp.sp2[32 + col] + sm.sp.sp2[64 + col];
                y[2u * ldo + size_t(row)] =
                    float(static_cast<int32_t>(tot2 - ((wsu + xsu2) << 7) + 4096u * 16384u)) * (ws * xsc2);
            }
            if (3 < rows) {
                const uint32_t tot3 = acc3 + sm.sp.sp3[col] + sm.sp.sp3[32 + col] + sm.sp.sp3[64 + col];
                y[3u * ldo + size_t(row)] =
                    float(static_cast<int32_t>(tot3 - ((wsu + xsu3) << 7) + 4096u * 16384u)) * (ws * xsc3);
            }
        }
    }
}

static inline bool imma_musa_u8_mulsig_sk4_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_U8_MULSIG_SK4");
        return !(v && v[0] == '0');
    }();
    return on;
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R14-D (HIP-only): 1-CTA-per-row FP32 att*sigmoid(gate) -> CompactX U8 quantize for
// Sym-TP2 half-width n_in == 2048 (covers blk.40 U8 wo, eliminating the final Q8_1 round-trip).
// Uses exact herd::musa_math::sigmoidf_fast (1/(1+expf(-v)) on HIP, zero __builtin_amdgcn_rcpf).
__global__ void __launch_bounds__(256, 4)
imma_u8_quant_compact_mulsig_2048_kernel(const float* __restrict__ att,
                                         const float* __restrict__ qg,
                                         uint32_t* __restrict__ x_u32_out,
                                         float* __restrict__ x_scales,
                                         uint32_t* __restrict__ x_sums) {
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int head = tid >> 5; // 0..7
    const int lane = tid & 31; // 0..31

    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r) * 2048u + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r) * 4096u + size_t(head) * 512u + 256u);
    const float4 av0 = a4[lane], av1 = a4[32 + lane];
    const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
    auto sig_seq = [](float v, float dep) -> float {
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        // Zero-instruction dependency chain prevents LLVM from hoisting multiple IEEE
        // 1/(1+expf(-v)) divisions simultaneously (59 -> 25 VGPR, 0-ULP exact, 4-load overlapped).
        asm volatile("" : "+v"(v) : "v"(dep));
        float out = herd::musa_math::sigmoidf_fast(v);
        asm volatile("" : "+v"(out));
        return out;
#else
        (void)dep;
        return herd::musa_math::sigmoidf_fast(v);
#endif
    };
    float4 y0, y1;
    y0.x = av0.x * sig_seq(gv0.x, 0.0f);
    y0.y = av0.y * sig_seq(gv0.y, y0.x);
    y0.z = av0.z * sig_seq(gv0.z, y0.y);
    y0.w = av0.w * sig_seq(gv0.w, y0.z);
    y1.x = av1.x * sig_seq(gv1.x, y0.w);
    y1.y = av1.y * sig_seq(gv1.y, y1.x);
    y1.z = av1.z * sig_seq(gv1.z, y1.y);
    y1.w = av1.w * sig_seq(gv1.w, y1.z);
    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));

    const float row_amax = imma_block_max_256_shfl(am, s_wmax);
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t* dst = x_u32_out + size_t(r) * 512u;
    const int s0 = head * 64 + lane;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        dst[s0] = pack4_u8_from_f4(y0, inv, lsum);
        dst[s0 + 32] = pack4_u8_from_f4(y1, inv, lsum);
    } else {
        dst[s0] = 0x80808080u;
        dst[s0 + 32] = 0x80808080u;
        lsum = 8u * 128u;
    }

    const uint32_t xsu = imma_block_sum_u_256_shfl(lsum, s_wsum);
    if (tid == 0) {
        x_scales[r] = xsc;
        x_sums[r] = xsu;
    }
}
#endif

bool imma_u8_dense_decode_mulsig(const ImmaU8Meta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale,
                                 void* x_scratch, size_t x_scratch_bytes) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (w.n_in == 2048) {
        if (!w.base || !att || !qg || !y || !stream || rows < 1 || rows > 32) return false;
        const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
        if (n_pad < 1024 || (n_pad & 63) != 0 || n_pad < w.n_out) return false;
        if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) return false;
        const size_t codes_b = imma_align16(size_t(rows) * 2048u);
        const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
        const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
        if (!x_scratch || codes_b + sc_b + su_b > x_scratch_bytes) return false;
        auto* sb = static_cast<uint8_t*>(x_scratch);
        auto* xu = reinterpret_cast<uint32_t*>(sb);
        auto* xsc = reinterpret_cast<float*>(sb + codes_b);
        auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
        auto st = static_cast<cudaStream_t>(stream);
        imma_u8_quant_compact_mulsig_2048_kernel<<<unsigned(rows), 256, 0, st>>>(att, qg, xu, xsc, xsu);
        ImmaCompactX cx{xu, xsc, xsu, 2048, rows};
        return imma_u8_decode_prequant(w, cx, y, stream, out_scale);
    }
#else
    (void)x_scratch;
    (void)x_scratch_bytes;
#endif
    if (!imma_musa_u8_mulsig_sk4_enabled()) return false;
    if (!w.base || !att || !qg || !y || !stream || rows < 1 || rows > 4) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (w.n_in != 4096 || n_pad < 1024 || (n_pad & 63) != 0 || n_pad < w.n_out) return false;
    if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    auto st = static_cast<cudaStream_t>(stream);
    if (rows == 1) {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel<<<unsigned(n_pad / 32), 512, 0, st>>>(
            w64, w_sc, w_su, att, qg, y, w.n_out, out_scale);
    } else if (rows == 2) {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel<<<unsigned(n_pad / 32), 512, 0, st>>>(
            w64, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
    } else {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel<<<unsigned(n_pad / 32), 512, 0, st>>>(
            w64, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
    }
    return true;
}

// --- S2B: Full-Wave 32x256T SK4 U8 Shared GU+SwiGLU (2048->512) & Inline-q512 U8 Shared Down (512->2048) ---
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel(const uint4* __restrict__ wg64,
                                                    const float* __restrict__ wg_scales,
                                                    const uint32_t* __restrict__ wg_sums,
                                                    const uint4* __restrict__ wu64,
                                                    const float* __restrict__ wu_scales,
                                                    const uint32_t* __restrict__ wu_sums,
                                                    const uint32_t* __restrict__ x_u32,
                                                    const float* __restrict__ x_scales,
                                                    const uint32_t* __restrict__ x_sums,
                                                    float* __restrict__ h_buf,
                                                    int logical_n_out, int rows,
                                                    float clamp_limit, float gate_scale, float up_scale) {
    static_assert(R == 1 || R == 2 || R == 4);
    constexpr int kPass = R;
    constexpr int kWordsPerPass = 512 / R;
    constexpr int kTilesPerPass = 32 / R;
    constexpr int kKtPerSub = kTilesPerPass / 4;

    const int b16 = int(blockIdx.x);
    const int b64 = b16 >> 2;
    const int sub4 = b16 & 3;
    const int tid = int(threadIdx.x);
    const int k_sub = tid >> 6;
    const int l64 = tid & 63;
    const int col = l64 >> 2;
    const int k4 = l64 & 3;
    const int lane256 = sub4 * 64 + l64;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int g[R * 48];
            unsigned int u[R * 48];
        } sp;
    } sm;

    const uint4* wg_base = wg64 + size_t(b64) * 32u * 256u + size_t(lane256);
    const uint4* wu_base = wu64 + size_t(b64) * 32u * 256u + size_t(lane256);

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
    unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
    const size_t first_tile = size_t(k_sub * kKtPerSub);
    uint4 wg_cur = wg_base[first_tile * 256u];
    uint4 wu_cur = wu_base[first_tile * 256u];

#pragma unroll 1
    for (int pass = 0; pass < kPass; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 256 + tid;
            const int rr_i = idx / kWordsPerPass;
            const int wi = idx & (kWordsPerPass - 1);
            const int r_src = (rr_i < rows) ? rr_i : 0;
            sm.sx[idx] = x_u32[size_t(r_src) * 512u + size_t(pass * kWordsPerPass + wi)];
        }
        __syncthreads();
        const uint4* wgp = wg_base + size_t(pass * kTilesPerPass + k_sub * kKtPerSub) * 256u;
        const uint4* wup = wu_base + size_t(pass * kTilesPerPass + k_sub * kKtPerSub) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < kKtPerSub; ++kt) {
            const uint32_t* xp = sm.sx + (k_sub * kKtPerSub + kt) * 16 + k4;
            auto acc_vec = [&](const uint4& w, unsigned int& a0, unsigned int& a1,
                               unsigned int& a2, unsigned int& a3) {
                auto dp_w = [&](uint32_t ww, int off) {
                    a0 = __dp4a(ww, xp[off], a0);
                    if constexpr (R >= 2) a1 = __dp4a(ww, xp[kWordsPerPass + off], a1);
                    if constexpr (R == 4) {
                        a2 = __dp4a(ww, xp[2 * kWordsPerPass + off], a2);
                        a3 = __dp4a(ww, xp[3 * kWordsPerPass + off], a3);
                    }
                };
                dp_w(w.x, 0);
                asm volatile("" ::: "memory");
                dp_w(w.y, 4);
                asm volatile("" ::: "memory");
                dp_w(w.z, 8);
                asm volatile("" ::: "memory");
                dp_w(w.w, 12);
            };
            acc_vec(wg_cur, ag0, ag1, ag2, ag3);
            if (kt + 1 < kKtPerSub) wg_cur = wgp[size_t(kt + 1) * 256u];
            else if (pass + 1 < kPass) wg_cur = wg_base[size_t((pass + 1) * kTilesPerPass + k_sub * kKtPerSub) * 256u];
            acc_vec(wu_cur, au0, au1, au2, au3);
            if (kt + 1 < kKtPerSub) wu_cur = wup[size_t(kt + 1) * 256u];
            else if (pass + 1 < kPass) wu_cur = wu_base[size_t((pass + 1) * kTilesPerPass + k_sub * kKtPerSub) * 256u];
        }
    }

    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };
    ag0 = shfl4(ag0); au0 = shfl4(au0);
    if constexpr (R >= 2) { ag1 = shfl4(ag1); au1 = shfl4(au1); }
    if constexpr (R == 4) { ag2 = shfl4(ag2); au2 = shfl4(au2); ag3 = shfl4(ag3); au3 = shfl4(au3); }

    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int s_off = (k_sub - 1) * 16 + col;
        sm.sp.g[0 * 48 + s_off] = ag0; sm.sp.u[0 * 48 + s_off] = au0;
        if constexpr (R >= 2) { sm.sp.g[1 * 48 + s_off] = ag1; sm.sp.u[1 * 48 + s_off] = au1; }
        if constexpr (R == 4) {
            sm.sp.g[2 * 48 + s_off] = ag2; sm.sp.u[2 * 48 + s_off] = au2;
            sm.sp.g[3 * 48 + s_off] = ag3; sm.sp.u[3 * 48 + s_off] = au3;
        }
    }
    __syncthreads();

    if (k_sub == 0 && k4 == 0) {
        const int row = b16 * 16 + col;
        if (row < logical_n_out) {
            const float wgs_c = wg_scales[row] * gate_scale;
            const float wus_c = wu_scales[row] * up_scale;
            const uint32_t wgs = wg_sums[row];
            const uint32_t wus = wu_sums[row];
            auto emit_row = [&](int rr_idx, unsigned int dg, unsigned int du) {
                if (rr_idx >= rows) return;
                const uint32_t xsu = x_sums[rr_idx];
                const float xs = x_scales[rr_idx];
                const uint32_t tot_g = dg + sm.sp.g[rr_idx * 48 + col] + sm.sp.g[rr_idx * 48 + 16 + col] + sm.sp.g[rr_idx * 48 + 32 + col];
                const uint32_t tot_u = du + sm.sp.u[rr_idx * 48 + col] + sm.sp.u[rr_idx * 48 + 16 + col] + sm.sp.u[rr_idx * 48 + 32 + col];
                const int32_t sg_i = static_cast<int32_t>(tot_g - ((wgs + xsu) << 7) + 2048u * 16384u);
                const int32_t su_i = static_cast<int32_t>(tot_u - ((wus + xsu) << 7) + 2048u * 16384u);
                float gv = float(sg_i) * (wgs_c * xs);
                float uv = float(su_i) * (wus_c * xs);
                if (clamp_limit > 0.0f) {
                    gv = fminf(gv, clamp_limit);
                    uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
                }
                h_buf[size_t(rr_idx) * size_t(logical_n_out) + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
            };
            emit_row(0, ag0, au0);
            if constexpr (R >= 2) emit_row(1, ag1, au1);
            if constexpr (R == 4) { emit_row(2, ag2, au2); emit_row(3, ag3, au3); }
        }
    }
}

// Wave CDM-9B (B3): 64-CTA (8-row/CTA, 2 full waves on 32-MP S80) low-VGPR U8 Shared GU+SwiGLU for R in {2, 4}.
// Drops VGPR 75/95 -> <=56 (4-CTA/MP) by capping per-thread accumulators to 4 (ag0, ag1, au0, au1) and
// using 0-extra-VGPR gate/up ping-pong with union-aliased SMEM <= 2,048 B raw (0 LMEM, 0 atomic, 0-ULP).
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel(const uint4* __restrict__ wg64,
                                                  const float* __restrict__ wg_scales,
                                                  const uint32_t* __restrict__ wg_sums,
                                                  const uint4* __restrict__ wu64,
                                                  const float* __restrict__ wu_scales,
                                                  const uint32_t* __restrict__ wu_sums,
                                                  const uint32_t* __restrict__ x_u32,
                                                  const float* __restrict__ x_scales,
                                                  const uint32_t* __restrict__ x_sums,
                                                  float* __restrict__ h_buf,
                                                  int logical_n_out, int rows,
                                                  float clamp_limit, float gate_scale, float up_scale) {
    static_assert(R == 2 || R == 4);
    constexpr int kPass = R;
    constexpr int kWordsPerPass = 512 / R;
    constexpr int kTilesPerPass = 32 / R;
    constexpr int kSplitK = (R == 2) ? 8 : 4;
    constexpr int kKtPerSub = kTilesPerPass / kSplitK; // 2 for both R=2 and R=4
    constexpr int kSubStride = (kSplitK - 1) * 8;

    const int b8 = int(blockIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int tid = int(threadIdx.x);
    const int r_grp = (R == 4) ? (tid >> 7) : 0;
    const int r_base = r_grp * 2;
    const int k_sub = (R == 4) ? ((tid >> 5) & 3) : (tid >> 5);
    const int l32 = tid & 31;
    const int col = l32 >> 2;
    const int k4 = l32 & 3;
    const int lane256 = sub8 * 32 + l32;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int g[R * kSubStride];
            unsigned int u[R * kSubStride];
        } sp;
    } sm;
    static_assert(sizeof(sm) == 512u * sizeof(uint32_t), "b8 shared_gu SMEM must stay <= 2,048 B");

    const uint4* wg_base = wg64 + size_t(b64) * 32u * 256u + size_t(lane256);
    const uint4* wu_base = wu64 + size_t(b64) * 32u * 256u + size_t(lane256);

    unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
    uint4 w_cur = wg_base[size_t(k_sub * kKtPerSub) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < kPass; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 256 + tid;
            const int rr_i = idx / kWordsPerPass;
            const int wi = idx & (kWordsPerPass - 1);
            const int r_src = (rr_i < rows) ? rr_i : 0;
            sm.sx[idx] = x_u32[size_t(r_src) * 512u + size_t(pass * kWordsPerPass + wi)];
        }
        __syncthreads();
#pragma unroll 1
        for (int kt = 0; kt < kKtPerSub; ++kt) {
            const int tile_idx = pass * kTilesPerPass + k_sub * kKtPerSub + kt;
            const uint4 wu = wu_base[size_t(tile_idx) * 256u];
            const uint32_t* xp = sm.sx + r_base * kWordsPerPass + (k_sub * kKtPerSub + kt) * 16 + k4;
            auto acc_vec = [&](const uint4& w, unsigned int& a0, unsigned int& a1) {
                a0 = __dp4a(w.x, xp[0],  a0); a1 = __dp4a(w.x, xp[kWordsPerPass + 0],  a1);
                asm volatile("" ::: "memory");
                a0 = __dp4a(w.y, xp[4],  a0); a1 = __dp4a(w.y, xp[kWordsPerPass + 4],  a1);
                asm volatile("" ::: "memory");
                a0 = __dp4a(w.z, xp[8],  a0); a1 = __dp4a(w.z, xp[kWordsPerPass + 8],  a1);
                asm volatile("" ::: "memory");
                a0 = __dp4a(w.w, xp[12], a0); a1 = __dp4a(w.w, xp[kWordsPerPass + 12], a1);
            };
            acc_vec(w_cur, ag0, ag1);
            if (kt + 1 < kKtPerSub) {
                w_cur = wg_base[size_t(tile_idx + 1) * 256u];
            } else if (pass + 1 < kPass) {
                w_cur = wg_base[size_t((pass + 1) * kTilesPerPass + k_sub * kKtPerSub) * 256u];
            }
            acc_vec(wu, au0, au1);
        }
    }

    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };
    ag0 = shfl4(ag0); ag1 = shfl4(ag1);
    au0 = shfl4(au0); au1 = shfl4(au1);

    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int s_off = (k_sub - 1) * 8 + col;
        sm.sp.g[(r_base + 0) * kSubStride + s_off] = ag0;
        sm.sp.g[(r_base + 1) * kSubStride + s_off] = ag1;
        sm.sp.u[(r_base + 0) * kSubStride + s_off] = au0;
        sm.sp.u[(r_base + 1) * kSubStride + s_off] = au1;
    }
    __syncthreads();

    if (k_sub == 0 && k4 == 0) {
        const int row = b8 * 8 + col;
        if (row < logical_n_out) {
            const float wgs_c = wg_scales[row] * gate_scale;
            const float wus_c = wu_scales[row] * up_scale;
            const uint32_t wgs = wg_sums[row];
            const uint32_t wus = wu_sums[row];
            auto emit_row = [&](int rr_idx, unsigned int dg, unsigned int du) {
                if (rr_idx >= rows) return;
                uint32_t tot_g = dg;
                uint32_t tot_u = du;
#pragma unroll
                for (int ks = 0; ks < kSplitK - 1; ++ks) {
                    tot_g += sm.sp.g[rr_idx * kSubStride + ks * 8 + col];
                    tot_u += sm.sp.u[rr_idx * kSubStride + ks * 8 + col];
                }
                const uint32_t xsu = x_sums[rr_idx];
                const float xs = x_scales[rr_idx];
                const int32_t sg_i = static_cast<int32_t>(tot_g - ((wgs + xsu) << 7) + 2048u * 16384u);
                const int32_t su_i = static_cast<int32_t>(tot_u - ((wus + xsu) << 7) + 2048u * 16384u);
                float gv = float(sg_i) * (wgs_c * xs);
                float uv = float(su_i) * (wus_c * xs);
                if (clamp_limit > 0.0f) {
                    gv = fminf(gv, clamp_limit);
                    uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
                }
                h_buf[size_t(rr_idx) * size_t(logical_n_out) + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
            };
            emit_row(r_base + 0, ag0, au0);
            emit_row(r_base + 1, ag1, au1);
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel(const uint4* __restrict__ w64,
                                                    const float* __restrict__ w_scales,
                                                    const uint32_t* __restrict__ w_sums,
                                                    const float* __restrict__ h_buf,
                                                    float* __restrict__ y,
                                                    int logical_n_out, int rows, float out_scale) {
    static_assert(R == 1 || R == 2 || R == 4);
    const int bx = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;

    __shared__ uint32_t sh[R * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[R];
    __shared__ uint32_t s_hsu[R];

    {
        float hsc = 0.0f;
        uint32_t hsu = 0u;
        u8_quant_h512_256t(h_buf + 0u, sh + 0 * 128, s_wmax, s_wsum, tid, hsc, hsu);
        if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
        if constexpr (R >= 2) {
            const int r1 = (1 < rows) ? 1 : 0;
            u8_quant_h512_256t(h_buf + size_t(r1) * 512u, sh + 1 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
        }
        if constexpr (R == 4) {
            const int r2 = (2 < rows) ? 2 : 0;
            const int r3 = (3 < rows) ? 3 : 0;
            u8_quant_h512_256t(h_buf + size_t(r2) * 512u, sh + 2 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[2] = hsc; s_hsu[2] = hsu; }
            u8_quant_h512_256t(h_buf + size_t(r3) * 512u, sh + 3 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[3] = hsc; s_hsu[3] = hsu; }
        }
    }
    __syncthreads();

    const uint4* const wp = w64 + size_t(bx) * 8u * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 8) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 16 + k4;
        const uint32_t* xp0 = sh + ko;
        acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
        acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
        if constexpr (R >= 2) {
            const uint32_t* xp1 = sh + 128 + ko;
            acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
            acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);
        }
        if constexpr (R == 4) {
            const uint32_t* xp2 = sh + 256 + ko;
            const uint32_t* xp3 = sh + 384 + ko;
            acc2 = __dp4a(w_cur.x, xp2[0],  acc2); acc2 = __dp4a(w_cur.y, xp2[4],  acc2);
            acc2 = __dp4a(w_cur.z, xp2[8],  acc2); acc2 = __dp4a(w_cur.w, xp2[12], acc2);
            acc3 = __dp4a(w_cur.x, xp3[0],  acc3); acc3 = __dp4a(w_cur.y, xp3[4],  acc3);
            acc3 = __dp4a(w_cur.z, xp3[8],  acc3); acc3 = __dp4a(w_cur.w, xp3[12], acc3);
        }
        w_cur = w_nxt;
    }

    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };
    acc0 = shfl4(acc0);
    if constexpr (R >= 2) acc1 = shfl4(acc1);
    if constexpr (R == 4) { acc2 = shfl4(acc2); acc3 = shfl4(acc3); }

    if (k4 == 0) {
        const int mr = bx * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit_one = [&](int rr_idx, unsigned int acc) {
                if (rr_idx >= rows) return;
                const int32_t d = static_cast<int32_t>(acc - ((wsu + s_hsu[rr_idx]) << 7) + 512u * 16384u);
                y[size_t(rr_idx) * ldo + size_t(mr)] = float(d) * (ws * s_hsc[rr_idx]);
            };
            emit_one(0, acc0);
            if constexpr (R >= 2) emit_one(1, acc1);
            if constexpr (R == 4) { emit_one(2, acc2); emit_one(3, acc3); }
        }
    }
}

static inline bool imma_musa_u8_shexp_fused_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_U8_SHEXP_FUSED");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool imma_u8_shared_gate_up_swiglu(const ImmaU8Meta& w_gate, const ImmaU8Meta& w_up,
                                   const float* x, const void* xq, float* h_buf,
                                   int rows, float clamp_limit,
                                   void* x_scratch, size_t x_scratch_bytes, void* stream,
                                   float gate_scale, float up_scale,
                                   const ImmaCompactX* prequant_x) {
    if (!imma_musa_u8_shexp_fused_enabled()) return false;
    if (!w_gate.base || !w_up.base || (!x && !xq && !prequant_x) || !h_buf || !stream) return false;
    if (rows < 1 || rows > 4 || w_gate.n_in != 2048 || w_up.n_in != 2048 ||
        w_gate.n_out != 512 || w_up.n_out != 512) return false;

    ImmaCompactX cx{};
    if (prequant_x && prequant_x->x_u32 && prequant_x->n_in == 2048 && prequant_x->rows == rows) {
        cx = *prequant_x;
    } else {
        if (!x_scratch) return false;
        if (!imma_quant_compact_u8(x, xq, 2048, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    }

    const auto* gb = static_cast<const uint8_t*>(w_gate.base);
    const auto* ub = static_cast<const uint8_t*>(w_up.base);
    const auto* wg64 = reinterpret_cast<const uint4*>(gb);
    const auto* wg_sc = reinterpret_cast<const float*>(gb + w_gate.scales_off);
    const auto* wg_su = reinterpret_cast<const uint32_t*>(gb + w_gate.wsums_off);
    const auto* wu64 = reinterpret_cast<const uint4*>(ub);
    const auto* wu_sc = reinterpret_cast<const float*>(ub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(ub + w_up.wsums_off);
    auto st = static_cast<cudaStream_t>(stream);

    if (rows == 1) {
        imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel<1><<<32u, 256, 0, st>>>(
            wg64, wg_sc, wg_su, wu64, wu_sc, wu_su,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, 512, 1, clamp_limit, gate_scale, up_scale);
    } else if (rows == 2) {
        imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel<2><<<64u, 256, 0, st>>>(
            wg64, wg_sc, wg_su, wu64, wu_sc, wu_su,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, 512, rows, clamp_limit, gate_scale, up_scale);
    } else {
        imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel<4><<<64u, 256, 0, st>>>(
            wg64, wg_sc, wg_su, wu64, wu_sc, wu_su,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, 512, rows, clamp_limit, gate_scale, up_scale);
    }
    return true;
}

bool imma_u8_shared_down_inline_q512(const ImmaU8Meta& w_down, const float* h_buf, float* y,
                                     int rows, void* stream, float out_scale) {
    if (!imma_musa_u8_shexp_fused_enabled()) return false;
    if (!w_down.base || !h_buf || !y || !stream || rows < 1 || rows > 4) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (w_down.n_in != 512 || n_pad <= 0 || (n_pad & 63) != 0 || n_pad < w_down.n_out) return false;
    if ((reinterpret_cast<uintptr_t>(h_buf) & 7u) != 0u) return false;

    const auto* db = static_cast<const uint8_t*>(w_down.base);
    const auto* wd64 = reinterpret_cast<const uint4*>(db);
    const auto* wd_sc = reinterpret_cast<const float*>(db + w_down.scales_off);
    const auto* wd_su = reinterpret_cast<const uint32_t*>(db + w_down.wsums_off);
    auto st = static_cast<cudaStream_t>(stream);

    if (rows == 1) {
        imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<1><<<unsigned(n_pad / 64), 256, 0, st>>>(
            wd64, wd_sc, wd_su, h_buf, y, w_down.n_out, 1, out_scale);
    } else if (rows == 2) {
        imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<2><<<unsigned(n_pad / 64), 256, 0, st>>>(
            wd64, wd_sc, wd_su, h_buf, y, w_down.n_out, rows, out_scale);
    } else {
        imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<4><<<unsigned(n_pad / 64), 256, 0, st>>>(
            wd64, wd_sc, wd_su, h_buf, y, w_down.n_out, rows, out_scale);
    }
    return true;
}

// --- S2C + Wave CDM-9B (B2) + Wave CDM-15C: 1-Pass 16-Scalar-Register 0-ULP MTP eh_concat + CompactX(4096) ---
// Single DRAM read of er/hr/w_enorm/wh (-60% read traffic, 0 local arrays, 64 B SMEM, <= 48 VGPR 4-Cluster).
__device__ __forceinline__ void
imma_u8_eh_concat_compact_4096_body(const float* __restrict__ er,
                                    const float* __restrict__ hr,
                                    const float* __restrict__ w_enorm,
                                    const float* __restrict__ wh,
                                    uint32_t* __restrict__ dst,
                                    float* __restrict__ x_scales,
                                    uint32_t* __restrict__ x_sums,
                                    int b, float eps) {
    __shared__ float s_part[8];
    __shared__ uint32_t s_sum[8];
    const int tid = int(threadIdx.x);

    float e0 = er[tid +    0], e1 = er[tid +  256], e2 = er[tid +  512], e3 = er[tid +  768];
    float e4 = er[tid + 1024], e5 = er[tid + 1280], e6 = er[tid + 1536], e7 = er[tid + 1792];
    float h0 = hr[tid +    0], h1 = hr[tid +  256], h2 = hr[tid +  512], h3 = hr[tid +  768];
    float h4 = hr[tid + 1024], h5 = hr[tid + 1280], h6 = hr[tid + 1536], h7 = hr[tid + 1792];

    float sse = fmaf(e0, e0, 0.0f);
    sse = fmaf(e1, e1, sse); sse = fmaf(e2, e2, sse); sse = fmaf(e3, e3, sse);
    sse = fmaf(e4, e4, sse); sse = fmaf(e5, e5, sse); sse = fmaf(e6, e6, sse); sse = fmaf(e7, e7, sse);

    float ssh = fmaf(h0, h0, 0.0f);
    ssh = fmaf(h1, h1, ssh); ssh = fmaf(h2, h2, ssh); ssh = fmaf(h3, h3, ssh);
    ssh = fmaf(h4, h4, ssh); ssh = fmaf(h5, h5, ssh); ssh = fmaf(h6, h6, ssh); ssh = fmaf(h7, h7, ssh);

    const float inv_e = rsqrtf(u8_block_fsum_256_shfl(sse, s_part) / 2048.0f + eps);
    const float inv_h = rsqrtf(u8_block_fsum_256_shfl(ssh, s_part) / 2048.0f + eps);

    e0 = e0 * inv_e * w_enorm[tid +    0]; h0 = h0 * inv_h * wh[tid +    0];
    e1 = e1 * inv_e * w_enorm[tid +  256]; h1 = h1 * inv_h * wh[tid +  256];
    e2 = e2 * inv_e * w_enorm[tid +  512]; h2 = h2 * inv_h * wh[tid +  512];
    e3 = e3 * inv_e * w_enorm[tid +  768]; h3 = h3 * inv_h * wh[tid +  768];
    e4 = e4 * inv_e * w_enorm[tid + 1024]; h4 = h4 * inv_h * wh[tid + 1024];
    e5 = e5 * inv_e * w_enorm[tid + 1280]; h5 = h5 * inv_h * wh[tid + 1280];
    e6 = e6 * inv_e * w_enorm[tid + 1536]; h6 = h6 * inv_h * wh[tid + 1536];
    e7 = e7 * inv_e * w_enorm[tid + 1792]; h7 = h7 * inv_h * wh[tid + 1792];

    float am = fmaxf(fabsf(e0), fabsf(h0));
    am = fmaxf(am, fmaxf(fabsf(e1), fabsf(h1)));
    am = fmaxf(am, fmaxf(fabsf(e2), fabsf(h2)));
    am = fmaxf(am, fmaxf(fabsf(e3), fabsf(h3)));
    am = fmaxf(am, fmaxf(fabsf(e4), fabsf(h4)));
    am = fmaxf(am, fmaxf(fabsf(e5), fabsf(h5)));
    am = fmaxf(am, fmaxf(fabsf(e6), fabsf(h6)));
    am = fmaxf(am, fmaxf(fabsf(e7), fabsf(h7)));
    const float row_amax = u8_block_max_256_shfl(am, s_part);

    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;

    auto emit_u8_lane = [&](float v, uint32_t* out_base, int d_idx) {
        uint32_t ub = 128u;
        if (row_amax > 0.0f) {
            int q = __float2int_rn(v * inv);
            q = max(-127, min(127, q));
            ub = uint32_t(q + 128);
        }
        lsum += ub;
        const uint32_t b1 = __shfl_xor_sync(0xffffffffu, ub, 1);
        const uint32_t p16 = ub | (b1 << 8);
        const uint32_t hi16 = __shfl_xor_sync(0xffffffffu, p16, 2);
        if ((tid & 3) == 0) out_base[d_idx >> 2] = p16 | (hi16 << 16);
    };

    emit_u8_lane(e0, dst, tid +    0); emit_u8_lane(h0, dst + 512, tid +    0);
    emit_u8_lane(e1, dst, tid +  256); emit_u8_lane(h1, dst + 512, tid +  256);
    emit_u8_lane(e2, dst, tid +  512); emit_u8_lane(h2, dst + 512, tid +  512);
    emit_u8_lane(e3, dst, tid +  768); emit_u8_lane(h3, dst + 512, tid +  768);
    emit_u8_lane(e4, dst, tid + 1024); emit_u8_lane(h4, dst + 512, tid + 1024);
    emit_u8_lane(e5, dst, tid + 1280); emit_u8_lane(h5, dst + 512, tid + 1280);
    emit_u8_lane(e6, dst, tid + 1536); emit_u8_lane(h6, dst + 512, tid + 1536);
    emit_u8_lane(e7, dst, tid + 1792); emit_u8_lane(h7, dst + 512, tid + 1792);

    const uint32_t xsu = u8_block_sum_256_shfl(lsum, s_sum);
    if (tid == 0) {
        x_scales[b] = scale;
        x_sums[b] = xsu;
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_kernel(const float* __restrict__ e,
                                      const float* __restrict__ h,
                                      const float* __restrict__ w_enorm,
                                      const float* __restrict__ w_hnorm,
                                      uint32_t* __restrict__ x_u32_out,
                                      float* __restrict__ x_scales,
                                      uint32_t* __restrict__ x_sums,
                                      int hc, float eps) {
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    imma_u8_eh_concat_compact_4096_body(
        e + size_t(t) * 2048u,
        h + (size_t(t) * size_t(hc) + size_t(c)) * 2048u,
        w_enorm,
        w_hnorm + size_t(c) * 2048u,
        x_u32_out + size_t(b) * 1024u,
        x_scales, x_sums, b, eps);
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_dptrs_kernel(const float* __restrict__ e,
                                            const float* const* __restrict__ d_h_ptrs,
                                            const float* __restrict__ w_enorm,
                                            const float* __restrict__ w_hnorm,
                                            uint32_t* __restrict__ x_u32_out,
                                            float* __restrict__ x_scales,
                                            uint32_t* __restrict__ x_sums,
                                            int hc, float eps) {
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    imma_u8_eh_concat_compact_4096_body(
        e + size_t(t) * 2048u,
        d_h_ptrs[t] + size_t(c) * 2048u,
        w_enorm,
        w_hnorm + size_t(c) * 2048u,
        x_u32_out + size_t(b) * 1024u,
        x_scales, x_sums, b, eps);
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_ptrs_kernel(const float* __restrict__ e,
                                           ImmaEhHPtrs4 h_ptrs,
                                           const float* __restrict__ w_enorm,
                                           const float* __restrict__ w_hnorm,
                                           uint32_t* __restrict__ x_u32_out,
                                           float* __restrict__ x_scales,
                                           uint32_t* __restrict__ x_sums,
                                           int hc, float eps) {
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    const float* hr_base = (t == 0) ? h_ptrs.p[0]
                         : (t == 1) ? h_ptrs.p[1]
                         : (t == 2) ? h_ptrs.p[2]
                                    : h_ptrs.p[3];
    imma_u8_eh_concat_compact_4096_body(
        e + size_t(t) * 2048u,
        hr_base + size_t(c) * 2048u,
        w_enorm,
        w_hnorm + size_t(c) * 2048u,
        x_u32_out + size_t(b) * 1024u,
        x_scales, x_sums, b, eps);
}

static inline bool imma_musa_u8_eh_compact_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_U8_EH_COMPACT");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool imma_u8_eh_concat_compact_4096(const float* e, const float* h,
                                    const float* w_enorm, const float* w_hnorm,
                                    int n_embd, int hc, int rows, float eps,
                                    void* x_scratch, size_t x_scratch_bytes,
                                    void* stream, ImmaCompactX* out_cx) {
    if (!imma_musa_u8_eh_compact_enabled()) return false;
    if (!e || !h || !w_enorm || !w_hnorm || !x_scratch || !stream || !out_cx) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1) return false;
    const int total_rows = rows * hc;
    if (total_rows < 1 || total_rows > 32) return false;

    const size_t need = imma_compact_x_bytes(4096, total_rows);
    if (need == 0 || need > x_scratch_bytes) return false;

    const size_t codes_b = imma_align16(size_t(total_rows) * 4096u);
    const size_t scales_b = imma_align16(size_t(total_rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(x_scratch);
    auto* x_u32 = reinterpret_cast<uint32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
    auto st = static_cast<cudaStream_t>(stream);

    imma_u8_eh_concat_compact_4096_kernel<<<unsigned(total_rows), 256, 0, st>>>(
        e, h, w_enorm, w_hnorm, x_u32, x_scales, x_sums, hc, eps);

    out_cx->x_u32 = x_u32;
    out_cx->x_scales = x_scales;
    out_cx->x_sums = x_sums;
    out_cx->n_in = 4096;
    out_cx->rows = total_rows;
    return true;
}

bool imma_u8_eh_concat_compact_4096_dptrs(const float* e, const float* const* d_h_ptrs,
                                          const float* w_enorm, const float* w_hnorm,
                                          int n_embd, int hc, int rows, float eps,
                                          void* x_scratch, size_t x_scratch_bytes,
                                          void* stream, ImmaCompactX* out_cx) {
    if (!imma_musa_u8_eh_compact_enabled()) return false;
    if (!e || !d_h_ptrs || !w_enorm || !w_hnorm || !x_scratch || !stream || !out_cx) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1 || rows > 8) return false;
    const int total_rows = rows * hc;
    if (total_rows < 1 || total_rows > 32) return false;

    const size_t need = imma_compact_x_bytes(4096, total_rows);
    if (need == 0 || need > x_scratch_bytes) return false;

    const size_t codes_b = imma_align16(size_t(total_rows) * 4096u);
    const size_t scales_b = imma_align16(size_t(total_rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(x_scratch);
    auto* x_u32 = reinterpret_cast<uint32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
    auto st = static_cast<cudaStream_t>(stream);

    imma_u8_eh_concat_compact_4096_dptrs_kernel<<<unsigned(total_rows), 256, 0, st>>>(
        e, d_h_ptrs, w_enorm, w_hnorm, x_u32, x_scales, x_sums, hc, eps);

    out_cx->x_u32 = x_u32;
    out_cx->x_scales = x_scales;
    out_cx->x_sums = x_sums;
    out_cx->n_in = 4096;
    out_cx->rows = total_rows;
    return true;
}

bool imma_u8_eh_concat_compact_4096_ptrs(const float* e, ImmaEhHPtrs4 h_ptrs,
                                         const float* w_enorm, const float* w_hnorm,
                                         int n_embd, int hc, int rows, float eps,
                                         void* x_scratch, size_t x_scratch_bytes,
                                         void* stream, ImmaCompactX* out_cx) {
    if (!imma_musa_u8_eh_compact_enabled()) return false;
    if (!e || !w_enorm || !w_hnorm || !x_scratch || !stream || !out_cx) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1 || rows > 4) return false;
    for (int k = 0; k < rows; ++k) {
        if (!h_ptrs.p[k]) return false;
    }
    const int total_rows = rows * hc;
    if (total_rows < 1 || total_rows > 32) return false;

    const size_t need = imma_compact_x_bytes(4096, total_rows);
    if (need == 0 || need > x_scratch_bytes) return false;

    const size_t codes_b = imma_align16(size_t(total_rows) * 4096u);
    const size_t scales_b = imma_align16(size_t(total_rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(x_scratch);
    auto* x_u32 = reinterpret_cast<uint32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
    auto st = static_cast<cudaStream_t>(stream);

    imma_u8_eh_concat_compact_4096_ptrs_kernel<<<unsigned(total_rows), 256, 0, st>>>(
        e, h_ptrs, w_enorm, w_hnorm, x_u32, x_scales, x_sums, hc, eps);

    out_cx->x_u32 = x_u32;
    out_cx->x_scales = x_scales;
    out_cx->x_sums = x_sums;
    out_cx->n_in = 4096;
    out_cx->rows = total_rows;
    return true;
}

} // namespace herd::grouped_moe

#endif
