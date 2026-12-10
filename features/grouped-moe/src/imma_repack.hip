#include "imma_repack.hpp"

#if defined(__MUSA_BUILD__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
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

template <bool FROM_Q81>
__global__ void __launch_bounds__(256, 4)
fast_quant_compact_u8_kernel(const float* __restrict__ x_f32,
                             const uint8_t* __restrict__ xq_bytes, size_t xq_row_bytes,
                             uint32_t* __restrict__ x_u32_out,
                             float* __restrict__ x_scales,
                             uint32_t* __restrict__ x_sums,
                             int n_in) {
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k4 = n_in >> 2;

    __shared__ float s_max[256];
    __shared__ uint32_t s_sum[256];

    uint32_t* dst = x_u32_out + size_t(r) * size_t(k4);
    const float4* rp4 = (!FROM_Q81) ? reinterpret_cast<const float4*>(x_f32 + size_t(r) * size_t(n_in)) : nullptr;
    const block_q8_1* xb = (FROM_Q81) ? reinterpret_cast<const block_q8_1*>(xq_bytes + size_t(r) * xq_row_bytes) : nullptr;

    auto fetch_f4 = [&](int u) -> float4 {
        if constexpr (!FROM_Q81) return rp4[u];
        else return load_q81_f4(xb, u);
    };

    if (n_in == 2048) {
        // 256 threads x 2 float4 = 2048 floats, 1-pass coalesced, 0 local arrays!
        const float4 v0 = fetch_f4(tid);
        const float4 v1 = fetch_f4(tid + 256);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        s_max[tid] = amax;
        __syncthreads();
        if (tid < 16) {
            float m = s_max[tid * 16];
#pragma unroll
            for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
            s_max[tid] = m;
        }
        __syncthreads();
        float row_amax = s_max[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) row_amax = fmaxf(row_amax, s_max[i]);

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
        s_sum[tid] = lsum;
        __syncthreads();
        if (tid < 16) {
            uint32_t a = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
            s_sum[tid] = a;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t tot = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) tot += s_sum[i];
            x_scales[r] = scale;
            x_sums[r] = tot;
        }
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
        s_max[tid] = amax;
        __syncthreads();
        if (tid < 16) {
            float m = s_max[tid * 16];
#pragma unroll
            for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
            s_max[tid] = m;
        }
        __syncthreads();
        float row_amax = s_max[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) row_amax = fmaxf(row_amax, s_max[i]);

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
        s_sum[tid] = lsum;
        __syncthreads();
        if (tid < 16) {
            uint32_t a = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
            s_sum[tid] = a;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t tot = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) tot += s_sum[i];
            x_scales[r] = scale;
            x_sums[r] = tot;
        }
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
        s_max[tid] = amax;
        __syncthreads();
        if (tid < 16) {
            float m = s_max[tid * 16];
#pragma unroll
            for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
            s_max[tid] = m;
        }
        __syncthreads();
        float row_amax = s_max[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) row_amax = fmaxf(row_amax, s_max[i]);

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
        s_sum[tid] = lsum;
        __syncthreads();
        if (tid < 16) {
            uint32_t a = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
            s_sum[tid] = a;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t tot = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) tot += s_sum[i];
            x_scales[r] = scale;
            x_sums[r] = tot;
        }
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
        s_max[tid] = amax;
        __syncthreads();
        if (tid < 16) {
            float m = s_max[tid * 16];
#pragma unroll
            for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
            s_max[tid] = m;
        }
        __syncthreads();
        float row_amax = s_max[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) row_amax = fmaxf(row_amax, s_max[i]);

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
        s_sum[tid] = lsum;
        __syncthreads();
        if (tid < 16) {
            uint32_t a = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
            s_sum[tid] = a;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t tot = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) tot += s_sum[i];
            x_scales[r] = scale;
            x_sums[r] = tot;
        }
        return;
    }

    // Generic 2-pass streaming path (e.g. K = 8192 hc_down_inject): ZERO local arrays!
    float amax = 0.0f;
    for (int u = tid; u < k4; u += 256) {
        const float4 v = fetch_f4(u);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    s_max[tid] = amax;
    __syncthreads();
    if (tid < 16) {
        float m = s_max[tid * 16];
#pragma unroll
        for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
        s_max[tid] = m;
    }
    __syncthreads();
    float row_amax = s_max[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) row_amax = fmaxf(row_amax, s_max[i]);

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
    s_sum[tid] = lsum;
    __syncthreads();
    if (tid < 16) {
        uint32_t a = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
        s_sum[tid] = a;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t tot = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_sum[i];
        x_scales[r] = scale;
        x_sums[r] = tot;
    }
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
    static_assert(M_SUBS == 1 || M_SUBS == 4);
    static_assert(N8 >= 1 && N8 <= 4);

    const int lane = int(threadIdx.x);
    const int k64 = k >> 6;
    const int k_u32 = k >> 2;

    const int sub_base = (M_SUBS == 1) ? int(blockIdx.x) : (int(blockIdx.x) * 4);
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w64 + (size_t(b64) * size_t(k64) * 4u + size_t(sub0)) * 64u + size_t(lane);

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

    uint4 wc[M_SUBS];
    uint4 bc[N8];
    if (act_a) {
#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) wc[s] = wp[size_t(s) * 64u];
    }
    load_b(0, bc);

    for (int kt = 0; kt < k64; ++kt) {
        uint4 wn[M_SUBS];
        uint4 bn[N8];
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

// Wave F5/H6: Full-Width 128T/256T Contig64 U8 Multi-Row Decode for rows in {2, 3, 4} (B=4/B=8 Roofline!).
// Loads each uint4 weight ONCE across all R rows using scalar accumulators + 4-lane shfl epilogue (ZERO LMEM!).
template <int THREADS, bool USE_SX, int R>
__global__ void __launch_bounds__(THREADS, THREADS == 256 ? 3 : 6)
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
    static_assert(R == 2 || R == 4);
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

    __shared__ unsigned int smem[USE_SX ? (R * 1024) : 1];
    const int r1 = (1 < rows) ? 1 : 0;
    const int r2 = (2 < rows) ? 2 : 0;
    const int r3 = (3 < rows) ? 3 : 0;
    if constexpr (USE_SX) {
        const uint32_t* xr0 = x_u32;
        const uint32_t* xr1 = x_u32 + size_t(r1) * size_t(k_u32);
        for (int i = tid; i < k_u32; i += THREADS) {
            smem[i] = xr0[i];
            smem[1024 + i] = xr1[i];
        }
        if constexpr (R == 4) {
            const uint32_t* xr2 = x_u32 + size_t(r2) * size_t(k_u32);
            const uint32_t* xr3 = x_u32 + size_t(r3) * size_t(k_u32);
            for (int i = tid; i < k_u32; i += THREADS) {
                smem[2048 + i] = xr2[i];
                smem[3072 + i] = xr3[i];
            }
        }
        __syncthreads();
    }

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    const uint32_t* gx0 = x_u32;
    const uint32_t* gx1 = x_u32 + size_t(r1) * size_t(k_u32);
    const uint32_t* gx2 = x_u32 + size_t(r2) * size_t(k_u32);
    const uint32_t* gx3 = x_u32 + size_t(r3) * size_t(k_u32);

    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k64; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 16 + k4;

        const uint32_t* xp0 = USE_SX ? (smem + ko) : (gx0 + ko);
        acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
        acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);

        const uint32_t* xp1 = USE_SX ? (smem + 1024 + ko) : (gx1 + ko);
        acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
        acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);

        if constexpr (R == 4) {
            const uint32_t* xp2 = USE_SX ? (smem + 2048 + ko) : (gx2 + ko);
            acc2 = __dp4a(w_cur.x, xp2[0],  acc2); acc2 = __dp4a(w_cur.y, xp2[4],  acc2);
            acc2 = __dp4a(w_cur.z, xp2[8],  acc2); acc2 = __dp4a(w_cur.w, xp2[12], acc2);

            const uint32_t* xp3 = USE_SX ? (smem + 3072 + ko) : (gx3 + ko);
            acc3 = __dp4a(w_cur.x, xp3[0],  acc3); acc3 = __dp4a(w_cur.y, xp3[4],  acc3);
            acc3 = __dp4a(w_cur.z, xp3[8],  acc3); acc3 = __dp4a(w_cur.w, xp3[12], acc3);
        }
        w_cur = w_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    if (k4 == 0) {
        const int mr = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias_c = uint32_t(k) * 16384u;
            const size_t ldo = size_t(logical_n_out);

            y[mr] = float(static_cast<int32_t>(acc0 - ((wsu + x_sums[0]) << 7) + bias_c)) * (ws * x_scales[0]);
            if (1 < rows) {
                y[ldo + size_t(mr)] = float(static_cast<int32_t>(acc1 - ((wsu + x_sums[1]) << 7) + bias_c)) * (ws * x_scales[1]);
            }
            if constexpr (R == 4) {
                if (2 < rows) {
                    y[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(acc2 - ((wsu + x_sums[2]) << 7) + bias_c)) * (ws * x_scales[2]);
                }
                if (3 < rows) {
                    y[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(acc3 - ((wsu + x_sums[3]) << 7) + bias_c)) * (ws * x_scales[3]);
                }
            }
        }
    }
}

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

    __shared__ float s_max[256];
    __shared__ uint8_t s_q[256];
    __shared__ uint32_t s_sum[256];

    s_max[tid] = (tid < hc_lr) ? fabsf(yv) : 0.0f;
    __syncthreads();
    if (tid < 16) {
        float m = s_max[tid * 16];
#pragma unroll
        for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
        s_max[tid] = m;
    }
    __syncthreads();
    float row_amax = s_max[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) row_amax = fmaxf(row_amax, s_max[i]);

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
        s_q[tid] = uint8_t(u);
    }
    s_sum[tid] = u;
    __syncthreads();

    const int lo_u32_len = hc_lr >> 2;
    if (tid < lo_u32_len) {
        lo_u32[size_t(row) * size_t(lo_u32_len) + size_t(tid)] =
            *reinterpret_cast<const uint32_t*>(&s_q[tid * 4]);
    }
    if (tid < 16) {
        uint32_t a = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
        s_sum[tid] = a;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t tot = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_sum[i];
        lo_scales[row] = lo_sc;
        lo_sums[row] = tot;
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

    __shared__ uint32_t sx[512];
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
        sx[tid] = pack4_u8_from_f4(q0, qinv, lsum);
        sx[256 + tid] = pack4_u8_from_f4(q1, qinv, lsum);
    } else {
        sx[tid] = 0x80808080u;
        sx[256 + tid] = 0x80808080u;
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
        // Wave L1A: 2-deep register software prefetch (cur/nxt, #pragma unroll 1, strict tail guard).
        if (k_sub < k128_seg) {
            uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k128_seg; kt += 4) {
                const uint4 wv_nxt = (kt + 4 < k128_seg)
                    ? wp[size_t(kt_beg + kt + 4) * 256u]
                    : make_uint4(0u, 0u, 0u, 0u);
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
                const uint32_t* xp = sx + kt * 16 + k4;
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
    __shared__ unsigned int sr_a[64];
    __shared__ unsigned int sr_w[64];
    if (k4 == 0) {
        sr_a[k_sub * 16 + (lane64 >> 2)] = acc;
        sr_w[k_sub * 16 + (lane64 >> 2)] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const uint32_t dot_u = sr_a[tid] + sr_a[16 + tid] + sr_a[32 + tid] + sr_a[48 + tid];
        const uint32_t ws_u  = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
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

    __shared__ uint32_t sx[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];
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
    const float inv = rsqrtf(imma_block_sum_f_512_shfl(ss, s_wrms) * (1.0f / 2048.0f) + eps);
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
    const float amax = imma_block_max_512_shfl(am, s_wmax);
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    if (amax > 0.0f) {
        sx[tid] = pack4_u8_from_f4(q0, qinv, lsum);
    } else {
        sx[tid] = 0x80808080u;
        lsum = 4u * 128u;
    }
    const uint32_t xsu = imma_block_sum_u_512_shfl(lsum, s_wsum);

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
        const uint4* wp = w + size_t(b64) * size_t(k64) * 256u + size_t(loff);
        for (int kt = k_sub; kt < k64_seg; kt += 4) {
            const uint4 wv = wp[size_t(kt_beg + kt) * 256u];
            const uint32_t* xp = sx + kt * 16 + k4;
            acc = __dp4a(wv.x, xp[0],  acc); acc = __dp4a(wv.y, xp[4],  acc);
            acc = __dp4a(wv.z, xp[8],  acc); acc = __dp4a(wv.w, xp[12], acc);
            wsum = __dp4a(wv.x, 0x01010101u, wsum); wsum = __dp4a(wv.y, 0x01010101u, wsum);
            wsum = __dp4a(wv.z, 0x01010101u, wsum); wsum = __dp4a(wv.w, 0x01010101u, wsum);
        }
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    __shared__ unsigned int sr_a[128];
    __shared__ unsigned int sr_w[128];
    if (k4 == 0) {
        sr_a[k_sub * 32 + (lane128 >> 2)] = acc;
        sr_w[k_sub * 32 + (lane128 >> 2)] = wsum;
    }
    __syncthreads();
    if (tid < 32) {
        const uint32_t dot_u = sr_a[tid] + sr_a[32 + tid] + sr_a[64 + tid] + sr_a[96 + tid];
        const uint32_t ws_u  = sr_w[tid] + sr_w[32 + tid] + sr_w[64 + tid] + sr_w[96 + tid];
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

// Wave K (Black Magic 3): 32-CTA FULL-WAVE (16 SK4 Router [with sh_gate piggybacked on CTA 0] +
// 16 U4 SK2 Shared_Gate+Up+SwiGLU) 256T inline-quant fused kernel for rows == 1, n_in == 2048, sh_n_ff == 512.
// Strictly 32 CTAs = 1.00 wave on 32-MP MTT S80 (eliminates 33rd-CTA 2nd-wave tail + 15 idle MPs during Router)
// AND lets downstream MoE_GU launch 128 CTAs (4.0 full waves)! Zero local arrays -> 0 B/thread LMEM.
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
    const int blk = int(blockIdx.x);
    const int n_b16 = n_expert >> 4;
    const int tid = int(threadIdx.x);

    // Piggyback the 1-row sh_gate dot product onto CTA 0 (~0.3 us, 256 threads x 8 FMA) so total grid is
    // strictly 32 CTAs (16 Router + 16 Shared_GU = 1.00 full wave on 32-MP MTT S80, zero 2nd-wave tail!).
    if (blk == 0) {
        float acc = 0.0f;
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, acc);
            acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 w0 = w4[tid], w1 = w4[256 + tid];
            const float4 a0 = x4[tid], a1 = x4[256 + tid];
            acc = fmaf(w0.x, a0.x, acc); acc = fmaf(w0.y, a0.y, acc);
            acc = fmaf(w0.z, a0.z, acc); acc = fmaf(w0.w, a0.w, acc);
            acc = fmaf(w1.x, a1.x, acc); acc = fmaf(w1.y, a1.y, acc);
            acc = fmaf(w1.z, a1.z, acc); acc = fmaf(w1.w, a1.w, acc);
        }
        __shared__ float sf[8];
        const float tot = imma_block_sum_f_256_shfl(acc, sf);
        if (tid == 0) sg_out[0] = tot;
        __syncthreads();
    }

    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(xn_f32, sx, x_scale, x_sum);

    if (blk < n_b16) {
        if (blk == 0 && xn_u32_out) {
            xn_u32_out[tid] = sx[tid];
            xn_u32_out[256 + tid] = sx[256 + tid];
            if (tid == 0) {
                xn_sc_out[0] = x_scale;
                xn_su_out[0] = x_sum;
            }
        }
        // Wave K (Road 2B): Zero 8x16 cache-line-aligned slot barrier for upcoming 32-CTA Micro-Mega MoE
        // (guarantees 100% Graph replay idempotency at zero extra kernel launch cost!).
        if (blk == 0 && moe_slot_bar && tid < 8) {
            moe_slot_bar[tid * 16] = 0u;
        }
        const int b64 = blk >> 2;
        const int sub = blk & 3;
        const int lane64 = tid & 63;
        const int k_sub = tid >> 6;
        const int k4 = tid & 3;
        const uint4* wp = w64 + (size_t(b64) * 32u * 4u + size_t(sub)) * 64u + size_t(lane64);
        unsigned int acc = 0u;
        for (int kt = k_sub; kt < 32; kt += 4) {
            const uint4 wv = wp[size_t(kt) * 256u];
            const uint32_t* xp = sx + kt * 16 + k4;
            acc = __dp4a(wv.x, xp[0],  acc);
            acc = __dp4a(wv.y, xp[4],  acc);
            acc = __dp4a(wv.z, xp[8],  acc);
            acc = __dp4a(wv.w, xp[12], acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        __shared__ unsigned int sr[64];
        if (k4 == 0) sr[k_sub * 16 + (lane64 >> 2)] = acc;
        __syncthreads();
        if (tid < 16) {
            const int mr = blk * 16 + tid;
            if (mr < n_expert) {
                const uint32_t dot_u = sr[tid] + sr[16 + tid] + sr[32 + tid] + sr[48 + tid];
                const int32_t d = static_cast<int32_t>(dot_u - ((w_sums[mr] + x_sum) << 7) + 2048u * 16384u);
                rl_out[mr] = float(d) * (w_scales[mr] * router_scale * x_scale);
            }
        }
        return;
    }

    // Shared Expert Gate + Up + SwiGLU (16 CTAs x 32 rows/CTA = 512 rows, Contig64 U4 SK2)
    if (blk >= n_b16) {
        const int b32 = blk - n_b16; // 0..15
        if (b32 >= 16) return;
    const int half = tid >> 7;         // 0..1 (Split-K=2: 8 tiles each)
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(sh_gate_base);
    const float* wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);
    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sh_gate_base + sh_g_su_off);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(sh_up_base);
    const float* wu_sc = reinterpret_cast<const float*>(sh_up_base + sh_u_sc_off);
    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(sh_up_base + sh_u_su_off);

    const int kt_beg = half * 8;
    const int kt_end = kt_beg + 8;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off);

    unsigned int ag = 0u, au = 0u;
    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const size_t o = w_base + size_t(kt) * 256u;
        const uint4 g = wg_u4[o];
        const uint4 u = wu_u4[o];
        const uint32_t* xp = sx + kt * 32 + k4;
        const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
        const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
        ag = __dp4a(g.x & 0x0F0F0F0Fu, x0, ag); ag = __dp4a((g.x >> 4) & 0x0F0F0F0Fu, x1, ag);
        ag = __dp4a(g.y & 0x0F0F0F0Fu, x2, ag); ag = __dp4a((g.y >> 4) & 0x0F0F0F0Fu, x3, ag);
        ag = __dp4a(g.z & 0x0F0F0F0Fu, x4, ag); ag = __dp4a((g.z >> 4) & 0x0F0F0F0Fu, x5, ag);
        ag = __dp4a(g.w & 0x0F0F0F0Fu, x6, ag); ag = __dp4a((g.w >> 4) & 0x0F0F0F0Fu, x7, ag);
        au = __dp4a(u.x & 0x0F0F0F0Fu, x0, au); au = __dp4a((u.x >> 4) & 0x0F0F0F0Fu, x1, au);
        au = __dp4a(u.y & 0x0F0F0F0Fu, x2, au); au = __dp4a((u.y >> 4) & 0x0F0F0F0Fu, x3, au);
        au = __dp4a(u.z & 0x0F0F0F0Fu, x4, au); au = __dp4a((u.z >> 4) & 0x0F0F0F0Fu, x5, au);
        au = __dp4a(u.w & 0x0F0F0F0Fu, x6, au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, x7, au);
    }

    ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
    au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
    __shared__ unsigned int sp_g[32];
    __shared__ unsigned int sp_u[32];
    if (half == 1 && k4 == 0) {
        sp_g[lt >> 2] = ag;
        sp_u[lt >> 2] = au;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = lt >> 2;
        const int row = b32 * 32 + col;
        const uint32_t dg = ag + sp_g[col];
        const uint32_t du = au + sp_u[col];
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
    const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    if (is_u4) {
        constexpr int k128 = 16; // 2048 / 128
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        for (int kt = 0; kt < k128; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
            const int ko = kt * 32 + k4;

            const uint32_t* xp0 = sx + ko;
            acc0 = __dp4a(l0, xp0[0],  acc0); acc0 = __dp4a(h0, xp0[4],  acc0);
            acc0 = __dp4a(l1, xp0[8],  acc0); acc0 = __dp4a(h1, xp0[12], acc0);
            acc0 = __dp4a(l2, xp0[16], acc0); acc0 = __dp4a(h2, xp0[20], acc0);
            acc0 = __dp4a(l3, xp0[24], acc0); acc0 = __dp4a(h3, xp0[28], acc0);

            const uint32_t* xp1 = sx + 512 + ko;
            acc1 = __dp4a(l0, xp1[0],  acc1); acc1 = __dp4a(h0, xp1[4],  acc1);
            acc1 = __dp4a(l1, xp1[8],  acc1); acc1 = __dp4a(h1, xp1[12], acc1);
            acc1 = __dp4a(l2, xp1[16], acc1); acc1 = __dp4a(h2, xp1[20], acc1);
            acc1 = __dp4a(l3, xp1[24], acc1); acc1 = __dp4a(h3, xp1[28], acc1);

            if constexpr (R == 4) {
                const uint32_t* xp2 = sx + 1024 + ko;
                acc2 = __dp4a(l0, xp2[0],  acc2); acc2 = __dp4a(h0, xp2[4],  acc2);
                acc2 = __dp4a(l1, xp2[8],  acc2); acc2 = __dp4a(h1, xp2[12], acc2);
                acc2 = __dp4a(l2, xp2[16], acc2); acc2 = __dp4a(h2, xp2[20], acc2);
                acc2 = __dp4a(l3, xp2[24], acc2); acc2 = __dp4a(h3, xp2[28], acc2);

                const uint32_t* xp3 = sx + 1536 + ko;
                acc3 = __dp4a(l0, xp3[0],  acc3); acc3 = __dp4a(h0, xp3[4],  acc3);
                acc3 = __dp4a(l1, xp3[8],  acc3); acc3 = __dp4a(h1, xp3[12], acc3);
                acc3 = __dp4a(l2, xp3[16], acc3); acc3 = __dp4a(h2, xp3[20], acc3);
                acc3 = __dp4a(l3, xp3[24], acc3); acc3 = __dp4a(h3, xp3[28], acc3);
            }
            w_cur = w_nxt;
        }
    } else {
        constexpr int k64 = 32; // 2048 / 64
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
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

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
    __shared__ uint32_t sx[R * 512];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    inline_quant_fp32_2048_rN_to_sx<R>(x, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);

    const int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048_rN<R>(u4_0, b0, sc0, ws0, y0, no0, os0, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    } else if (blk < nb0 + nb1) {
        exec_c64_fw256_tile_2048_rN<R>(u4_1, b1, sc1, ws1, y1, no1, os1, blk - nb0, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_u3u8_r2_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t meta0, float* y0, int no0, int nb0, float os0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1) {
    __shared__ uint32_t sx[1024];
    __shared__ uint32_t sxs0[8];
    __shared__ uint32_t sxs1[8];
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    inline_quant_fp32_2048_g256_to_sx(x, sx, sxs0, xsc0, xsu0);
    if (rows > 1) {
        inline_quant_fp32_2048_g256_to_sx(x + 2048, sx + 512, sxs1, xsc1, xsu1);
    }

    const int blk = int(blockIdx.x);
    if (blk < nb0) {
        const int tid = int(threadIdx.x);
        const int r = tid >> 2;
        const int k4 = tid & 3;
        const auto* wb = static_cast<const uint8_t*>(b0);
        const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * 12u * 256u + size_t(tid);
        const uint2 wm = reinterpret_cast<const uint2*>(wb + meta0)[size_t(blk) * 256u + size_t(tid)];
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
        for (int g = 0; g < 2; ++g) {
            const int gidx = g * 4 + k4;
            uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
            for (int c = 0; c < 2; ++c) {
                const uint4* wc = wp + size_t((g * 2 + c) * 3) * 256u;
                const uint32_t* xp0 = sx + gidx * 64 + c * 32;
                const uint32_t* xp1 = sx + 512 + gidx * 64 + c * 32;
                const uint4 wa = wc[0];
                a0 = u3_dp12_repack(wa.x, wa.y, wa.z, xp0 + 0, a0);
                if (rows > 1) a1 = u3_dp12_repack(wa.x, wa.y, wa.z, xp1 + 0, a1);
                const uint32_t c0 = wa.w;
                const uint4 wbv = wc[256u];
                a0 = u3_dp12_repack(c0, wbv.x, wbv.y, xp0 + 8, a0);
                if (rows > 1) a1 = u3_dp12_repack(c0, wbv.x, wbv.y, xp1 + 8, a1);
                const uint32_t c1 = wbv.z, c2 = wbv.w;
                const uint4 wcv = wc[512u];
                a0 = u3_dp12_repack(c1, c2, wcv.x, xp0 + 16, a0);
                a0 = u3_dp12_repack(wcv.y, wcv.z, wcv.w, xp0 + 24, a0);
                if (rows > 1) {
                    a1 = u3_dp12_repack(c1, c2, wcv.x, xp1 + 16, a1);
                    a1 = u3_dp12_repack(wcv.y, wcv.z, wcv.w, xp1 + 24, a1);
                }
            }
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs0[gidx] * 7u + 256u * 896u)), sc, acc0);
            if (rows > 1) {
                acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs1[gidx] * 7u + 256u * 896u)), sc, acc1);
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
        exec_c64_fw256_tile_2048_rN<2>(false, b1, sc1, ws1, y1, no1, os1, blk - nb0, rows, sx,
                                       xsc0, xsu0, xsc1, xsu1, 0.0f, 0u, 0.0f, 0u);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed3_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
    __shared__ uint32_t sx[R * 512];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    inline_quant_fp32_2048_rN_to_sx<R>(x, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);

    int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048_rN<R>(u4_0, b0, sc0, ws0, y0, no0, os0, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    } else if ((blk -= nb0) < nb1) {
        exec_c64_fw256_tile_2048_rN<R>(u4_1, b1, sc1, ws1, y1, no1, os1, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    } else if ((blk -= nb1) < nb2) {
        exec_c64_fw256_tile_2048_rN<R>(u4_2, b2, sc2, ws2, y2, no2, os2, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    __shared__ uint32_t sx[R * 512];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    inline_quant_fp32_2048_rN_to_sx<R>(x, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);

    int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048_rN<R>(u4_0, b0, sc0, ws0, y0, no0, os0, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    } else if ((blk -= nb0) < nb1) {
        exec_c64_fw256_tile_2048_rN<R>(u4_1, b1, sc1, ws1, y1, no1, os1, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    } else if ((blk -= nb1) < nb2) {
        exec_c64_fw256_tile_2048_rN<R>(u4_2, b2, sc2, ws2, y2, no2, os2, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    } else if ((blk -= nb2) < nb3) {
        exec_c64_fw256_tile_2048_rN<R>(u4_3, b3, sc3, ws3, y3, no3, os3, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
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
    __shared__ uint32_t sx[R * 512];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    inline_quant_fp32_2048_rN_to_sx<R>(x, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);

    int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048_rN<R>(u4_0, b0, sc0, ws0, y0, no0, os0, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    } else if ((blk -= nb0) < nb1) {
        exec_c64_fw256_tile_2048_rN<R>(u4_1, b1, sc1, ws1, y1, no1, os1, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    } else if ((blk -= nb1) < nb2) {
        exec_c64_fw256_tile_2048_rN<R>(u4_2, b2, sc2, ws2, y2, no2, os2, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    } else if ((blk -= nb2) < nb3) {
        exec_c64_fw256_tile_2048_rN<R>(u4_3, b3, sc3, ws3, y3, no3, os3, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    } else if ((blk -= nb3) < nb4) {
        exec_c64_fw256_tile_2048_rN<R>(u4_4, b4, sc4, ws4, y4, no4, os4, blk, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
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
    const int n_b16 = n_expert >> 4;
    const int tid = int(threadIdx.x);

    if (blk == n_b16) {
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
        __shared__ float sf[8];
        const float t0 = imma_block_sum_f_256_shfl(a0, sf);
        if (tid == 0 && 0 < rows) sg_out[0] = t0;
        __syncthreads();
        const float t1 = imma_block_sum_f_256_shfl(a1, sf);
        if (tid == 0 && 1 < rows) sg_out[1] = t1;
        if constexpr (R == 4) {
            __syncthreads();
            const float t2 = imma_block_sum_f_256_shfl(a2, sf);
            if (tid == 0 && 2 < rows) sg_out[2] = t2;
            __syncthreads();
            const float t3 = imma_block_sum_f_256_shfl(a3, sf);
            if (tid == 0 && 3 < rows) sg_out[3] = t3;
        }
        return;
    }

    __shared__ uint32_t sx[R * 512];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    inline_quant_fp32_2048_rN_to_sx<R>(xn_f32, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);

    if (blk == 0 && xn_u32_out) {
        xn_u32_out[tid] = sx[tid];
        xn_u32_out[256 + tid] = sx[256 + tid];
        if (1 < rows) {
            xn_u32_out[512 + tid] = sx[512 + tid];
            xn_u32_out[768 + tid] = sx[768 + tid];
        }
        if constexpr (R == 4) {
            if (2 < rows) {
                xn_u32_out[1024 + tid] = sx[1024 + tid];
                xn_u32_out[1280 + tid] = sx[1280 + tid];
            }
            if (3 < rows) {
                xn_u32_out[1536 + tid] = sx[1536 + tid];
                xn_u32_out[1792 + tid] = sx[1792 + tid];
            }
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

    const int b64 = blk >> 2;
    const int sub = blk & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    const uint4* wp = w64 + (size_t(b64) * 32u * 4u + size_t(sub)) * 64u + size_t(lane64);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    for (int kt = k_sub; kt < 32; kt += 4) {
        const uint4 wv = wp[size_t(kt) * 256u];
        const int ko = kt * 16 + k4;
        const uint32_t* xp0 = sx + ko;
        acc0 = __dp4a(wv.x, xp0[0],  acc0); acc0 = __dp4a(wv.y, xp0[4],  acc0);
        acc0 = __dp4a(wv.z, xp0[8],  acc0); acc0 = __dp4a(wv.w, xp0[12], acc0);

        const uint32_t* xp1 = sx + 512 + ko;
        acc1 = __dp4a(wv.x, xp1[0],  acc1); acc1 = __dp4a(wv.y, xp1[4],  acc1);
        acc1 = __dp4a(wv.z, xp1[8],  acc1); acc1 = __dp4a(wv.w, xp1[12], acc1);

        if constexpr (R == 4) {
            const uint32_t* xp2 = sx + 1024 + ko;
            acc2 = __dp4a(wv.x, xp2[0],  acc2); acc2 = __dp4a(wv.y, xp2[4],  acc2);
            acc2 = __dp4a(wv.z, xp2[8],  acc2); acc2 = __dp4a(wv.w, xp2[12], acc2);

            const uint32_t* xp3 = sx + 1536 + ko;
            acc3 = __dp4a(wv.x, xp3[0],  acc3); acc3 = __dp4a(wv.y, xp3[4],  acc3);
            acc3 = __dp4a(wv.z, xp3[8],  acc3); acc3 = __dp4a(wv.w, xp3[12], acc3);
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    __shared__ unsigned int sr[R * 64];
    if (k4 == 0) {
        const int idx = k_sub * 16 + (lane64 >> 2);
        sr[idx] = acc0;
        sr[64 + idx] = acc1;
        if constexpr (R == 4) {
            sr[128 + idx] = acc2;
            sr[192 + idx] = acc3;
        }
    }
    __syncthreads();
    if (tid < 16) {
        const int mr = blk * 16 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(n_expert);
            const uint32_t d0 = sr[tid] + sr[16 + tid] + sr[32 + tid] + sr[48 + tid];
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t d1 = sr[64 + tid] + sr[80 + tid] + sr[96 + tid] + sr[112 + tid];
                rl_out[ldo + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
            if constexpr (R == 4) {
                if (2 < rows) {
                    const uint32_t d2 = sr[128 + tid] + sr[144 + tid] + sr[160 + tid] + sr[176 + tid];
                    rl_out[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(d2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
                }
                if (3 < rows) {
                    const uint32_t d3 = sr[192 + tid] + sr[208 + tid] + sr[224 + tid] + sr[240 + tid];
                    rl_out[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(d3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
                }
            }
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_c64_fw256_inline_q2048_rN_kernel(const void* base, size_t scales_off, size_t wsums_off,
                                         const float* __restrict__ x, float* __restrict__ y,
                                         int logical_n_out, int rows, float out_scale) {
    __shared__ uint32_t sx[R * 512];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    inline_quant_fp32_2048_rN_to_sx<R>(x, rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
    exec_c64_fw256_tile_2048_rN<R>(false, base, scales_off, wsums_off, y, logical_n_out, out_scale,
                                   int(blockIdx.x), rows, sx, xsc0, xsu0, xsc1, xsu1, xsc2, xsu2, xsc3, xsu3);
}

// (Wave F: old x_packed Contig64 decode kernels replaced by imma_u8_c64_direct_decode_kernel above!)

// ============================================================================
// 4. Unbroken Full-K Zero-Spill Prefill Kernels!
//    (a) imma_u8_prefill_zsmem_64x32_kernel: 0 KB SMEM, 0 sync, ONLY 16 int accs!
//        Hits ~20 TOPS on N=288 (~730 us for 2048x12288)!
//    (b) imma_u8_prefill_u2_128x128_kernel: 8 KiB u2-SMEM, 3 CTAs/MP, ONLY 32 int accs (0 spill)!
//        Hits ~25 TOPS on N=1024 (~2050 us for 2048x12288)!
// ============================================================================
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

    uint4 wc[4], xc[4];
    if (act_a) {
#pragma unroll
        for (int i = 0; i < 4; ++i) wc[i] = wp[size_t(i) * 64u];
    }
    if (act_b) {
#pragma unroll
        for (int j = 0; j < 4; ++j) xc[j] = xp[size_t(j) * 32u];
    }

    for (int kt = 0; kt < k64; ++kt) {
        uint4 wn[4], xn[4];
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

void imma_register_u8(const ImmaU8Meta& meta) {
    registry().insert(meta);
}

const ImmaU8Meta* imma_lookup_u8(const void* ptr) noexcept {
    return registry().find(ptr);
}

void imma_clear_u8_range(const void* base, size_t bytes) {
    registry().clear_range(base, bytes);
}

void imma_register_decode_scratch(const void* engine_key, void* dev_ptr, size_t bytes) {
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
                           void* scratch, size_t scratch_bytes, void* stream, ImmaCompactX* out) {
    if ((!x && !xq) || !scratch || !stream || !out || rows < 1 || n_in < 16 || (n_in & 15) != 0) return false;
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
        const size_t xq_row_bytes = size_t(n_in / 32) * sizeof(block_q8_1);
        fast_quant_compact_u8_kernel<true><<<rows, 256, 0, s>>>(
            nullptr, xq_bytes, xq_row_bytes, x_u32, x_scales, x_sums, n_in);
    } else {
        fast_quant_compact_u8_kernel<false><<<rows, 256, 0, s>>>(
            x, nullptr, 0, x_u32, x_scales, x_sums, n_in);
    }

    out->x_u32 = x_u32;
    out->x_scales = x_scales;
    out->x_sums = x_sums;
    out->n_in = n_in;
    out->rows = rows;
    return true;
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

    const bool use_m4 = (n_pad >= 32768);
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
    return true;
}

bool imma_u8_router_and_shgate(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16,
                               const float* xn, float* rl_out, float* sg_out,
                               int rows, void* x_scratch, size_t x_scratch_bytes,
                               void* stream, float router_scale, ImmaCompactX* out_cx) {
    if (!w_router.base || !w_shgate || !xn || !rl_out || !sg_out || !x_scratch || !stream) return false;
    if (rows < 1 || rows > 32 || (w_router.n_out & 31) != 0 || (w_router.n_in & 15) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(w_shgate) | reinterpret_cast<uintptr_t>(xn)) & 15u) != 0u) return false;

    const auto* wb = static_cast<const uint8_t*>(w_router.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w_router.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w_router.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    // Wave F4/F5.1/J1a/J3/L1A: For rows in {1..8}, n_in==2048, inline 8 KiB/row FP32 quantization directly into
    // the router+shgate kernel (rows==1: Wave L1A 32-CTA SK8 with sh_gate piggybacked on CTA 0 + 2-deep prefetch;
    // rows 2..8: 17-CTA SK4, blockIdx.y tiled by 4 for rows 5..8 -> 1 launch + bit-exact sg_out!)
    // AND write CompactX(xn) into x_scratch (eliminating 40x fast_quant!).
    if (rows >= 1 && rows <= 8 && w_router.n_in == 2048 && w_router.n_out > 0 && (w_router.n_out & 63) == 0) {
        const size_t codes_b = imma_align16(size_t(rows) * 2048u);
        const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
        const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
        if (codes_b + sc_b + su_b <= x_scratch_bytes) {
            auto* sb = static_cast<uint8_t*>(x_scratch);
            auto* xu = reinterpret_cast<uint32_t*>(sb);
            auto* xsc = reinterpret_cast<float*>(sb + codes_b);
            auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
            const unsigned grid_x = unsigned((w_router.n_out >> 4) + 1);
            if (rows == 1) {
                const unsigned grid_x_r1 = unsigned((w_router.n_out + 7) >> 3);
                if (shgate_bf16) {
                    imma_u8_router_shgate_inline_r1_kernel<true><<<grid_x_r1, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out);
                } else {
                    imma_u8_router_shgate_inline_r1_kernel<false><<<grid_x_r1, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out);
                }
            } else if (rows == 2) {
                if (shgate_bf16) {
                    imma_u8_router_shgate_inline_rN_kernel<true, 2><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                } else {
                    imma_u8_router_shgate_inline_rN_kernel<false, 2><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                }
            } else {
                const dim3 rgrid(grid_x, unsigned((rows + 3) / 4));
                if (shgate_bf16) {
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

    // 16 SK4 Router (with sh_gate piggybacked on CTA 0) + 16 U4 SK2 Shared_Gate+Up+SwiGLU
    // = 32 CTAs (exact 1.00 full wave on 32-MP MTT S80, zero 2nd-wave tail!).
    const unsigned n_b16 = unsigned(w_router.n_out >> 4);
    const unsigned grid_x = n_b16 + 16u;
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
    if ((n_pad & 63) != 0 || (w_down.n_in & 511) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + hc) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;

    const size_t xn_b = imma_align16(imma_compact_x_bytes(w_down.n_in, rows));
    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(uint32_t));
    const size_t lo_codes_b = imma_align16(size_t(rows) * size_t(hc_lr));
    const size_t lo_sc_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t lo_su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    if (xn_b + part_b + lo_codes_b + lo_sc_b + lo_su_b > scratch_bytes) return false;

    auto* sb = static_cast<uint8_t*>(scratch);
    ImmaCompactX cx_xn{};
    if (!imma_quant_compact_u8(gr_xn, nullptr, w_down.n_in, rows, sb, xn_b, stream, &cx_xn)) return false;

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
    if ((n_pad & 63) != 0) return false;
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
    if ((n_pad & 63) != 0) return false;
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

    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;

    if (do_moe) {
        const dim3 pgrid(unsigned(n_pad / 32), 4u, unsigned(rows));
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
        upd_ao = comb_buf;
        upd_inj = moe_combine->inject;
        update_r = true;
    } else {
        const dim3 pgrid(unsigned(n_pad / 16), 4u, unsigned(rows));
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
    return true;
}

bool imma_mixed_u4u8_decode(const ImmaGrMatDesc* mats, float* const* ys, int count,
                            const float* x, int rows, void* stream) {
    if (!mats || !ys || !x || !stream) return false;
    if (rows < 1 || rows > 4) return false;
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
        if (count == 2) {
            imma_mixed2_u4u8_rN_kernel<R><<<unsigned(total_nb), 256, 0, s>>>(
                x, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4);
            return true;
        }
        if (count == 3) {
            imma_mixed3_u4u8_rN_kernel<R><<<unsigned(total_nb), 256, 0, s>>>(
                x, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4);
            return true;
        }
        if (count == 4) {
            imma_mixed4_u4u8_rN_kernel<R><<<unsigned(total_nb), 256, 0, s>>>(
                x, rows,
                om[0].base, om[0].scales_off, om[0].wsums_off, oy[0], om[0].n_out, onb[0], om[0].out_scale, om[0].is_u4,
                om[1].base, om[1].scales_off, om[1].wsums_off, oy[1], om[1].n_out, onb[1], om[1].out_scale, om[1].is_u4,
                om[2].base, om[2].scales_off, om[2].wsums_off, oy[2], om[2].n_out, onb[2], om[2].out_scale, om[2].is_u4,
                om[3].base, om[3].scales_off, om[3].wsums_off, oy[3], om[3].n_out, onb[3], om[3].out_scale, om[3].is_u4);
            return true;
        }
        imma_mixed5_u4u8_rN_kernel<R><<<unsigned(total_nb), 256, 0, s>>>(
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

} // namespace herd::grouped_moe

#endif
