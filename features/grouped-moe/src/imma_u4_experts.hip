#include "imma_u4_experts.hpp"

#if defined(__MUSA_BUILD__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include "herd_musa_fast_math.cuh"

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
#include <type_traits>
#include <vector>

namespace herd::grouped_moe {
namespace {

__device__ __forceinline__ uint32_t u4_route_float_to_sortable_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void imma_u8_m16n8k16(uint32_t a, uint32_t b, int32_t& c) {
    int32_t ai = static_cast<int32_t>(a);
    int32_t bi = static_cast<int32_t>(b);
    __musa_imma_m16n8k16_mma(&c, &ai, &bi, &c, 0, 0, 0, false, 0, 1);
}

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
}

__device__ __forceinline__ uint32_t u4_block_sum_128_smem(uint32_t v, U4Red128Smem& red, uint32_t* sw4) {
    const int tid = int(threadIdx.x);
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
}

__device__ __forceinline__ float u4_block_max_256_smem128(float v, U4Red128Smem& red, float* sw8) {
    const int tid = int(threadIdx.x);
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
}

__device__ __forceinline__ uint32_t u4_block_sum_256_smem128(uint32_t v, U4Red128Smem& red, uint32_t* sw8) {
    const int tid = int(threadIdx.x);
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
    const int tid = int(threadIdx.x);
    if ((tid & 1) == 0) red.u[tid >> 1] = v;
    __syncthreads();
    if ((tid & 1) == 1) red.u[tid >> 1] += v;
    __syncthreads();
    if ((tid & 3) == 0) v = red.u[tid >> 1] + red.u[(tid >> 1) + 1];
    __syncthreads();
    return v;
}

__device__ __forceinline__ float u4_reduce4_f32_smem128(float v, U4Red128Smem& red) {
    const int tid = int(threadIdx.x);
    if ((tid & 1) == 0) red.f[tid >> 1] = v;
    __syncthreads();
    if ((tid & 1) == 1) red.f[tid >> 1] += v;
    __syncthreads();
    if ((tid & 3) == 0) v = red.f[tid >> 1] + red.f[(tid >> 1) + 1];
    __syncthreads();
    return v;
}

__device__ __forceinline__ void u4_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, uint32_t* s512) {
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
        b = (s512[256 + tid] + s512[256 + tid + 1]) + (s512[256 + tid + 2] + s512[256 + tid + 3]);
    }
    __syncthreads();
}

// ============================================================================
// 1. Lock-free / spin-guarded registries for U4 routed expert layers & U4 dense
// ============================================================================

struct U4ExpertRegistry {
    static constexpr int kMaxEngines = 32;
    std::atomic<bool> lock{false};
    ImmaU4ExpertLayer entries[kMaxEngines]{};
    std::atomic<int> count{0};

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    void insert(const ImmaU4ExpertLayer& info) noexcept {
        if (!info.engine_key) return;
        acq();
        const int n = count.load(std::memory_order_relaxed);
        int same_idx = -1;
        int free_idx = -1;
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == info.engine_key) {
                if (entries[i].is_u3 == info.is_u3) {
                    same_idx = i;
                } else {
                    // Zero-overlap invariant: strip any layer bits claimed by the incoming
                    // format from the opposite-format entry for the same engine_key.
                    entries[i].layer_mask &= ~info.layer_mask;
                }
            }
            if (entries[i].layer_mask == 0 && free_idx < 0 && i != same_idx) {
                free_idx = i;
            }
        }
        if (same_idx >= 0) {
            entries[same_idx] = info;
            rel();
            return;
        }
        if (info.layer_mask == 0) {
            rel();
            return;
        }
        if (free_idx >= 0) {
            entries[free_idx] = info;
            rel();
            return;
        }
        if (n < kMaxEngines) {
            entries[n] = info;
            count.store(n + 1, std::memory_order_release);
        }
        rel();
    }

    const ImmaU4ExpertLayer* find(const void* engine_key, int il) const noexcept {
        if (!engine_key || il < 0 || il >= 64) return nullptr;
        const int n = count.load(std::memory_order_acquire);
        const uint64_t bit = uint64_t(1) << unsigned(il);
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == engine_key && (entries[i].layer_mask & bit)) {
                return &entries[i];
            }
        }
        return nullptr;
    }

    void clear_engine(const void* engine_key) noexcept {
        acq();
        const int n = count.load(std::memory_order_relaxed);
        int dst = 0;
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key != engine_key) {
                if (dst != i) entries[dst] = entries[i];
                ++dst;
            }
        }
        count.store(dst, std::memory_order_release);
        for (int i = dst; i < n; ++i) {
            entries[i] = {};
        }
        rel();
    }
};

U4ExpertRegistry& u4_expert_registry() noexcept {
    static U4ExpertRegistry reg;
    return reg;
}

struct U4DenseRegistry {
    static constexpr int kMaxEntries = 4096;
    std::atomic<bool> lock{false};
    ImmaU4DenseMeta entries[kMaxEntries]{};
    std::atomic<int> count{0};

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    void insert(const ImmaU4DenseMeta& meta) noexcept {
        acq();
        const int n = count.load(std::memory_order_relaxed);
        for (int i = 0; i < n; ++i) {
            if (entries[i].base == meta.base) {
                entries[i] = meta;
                rel();
                return;
            }
        }
        if (n < kMaxEntries) {
            entries[n] = meta;
            count.store(n + 1, std::memory_order_release);
        }
        rel();
    }

    const ImmaU4DenseMeta* find(const void* ptr) const noexcept {
        if (!ptr) return nullptr;
        const int n = count.load(std::memory_order_acquire);
        for (int i = 0; i < n; ++i) {
            if (entries[i].base == ptr) return &entries[i];
        }
        return nullptr;
    }

    void clear_range(const void* base, size_t bytes) noexcept {
        if (!base || bytes == 0) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        const uintptr_t hi = lo + bytes;
        acq();
        int n = count.load(std::memory_order_relaxed);
        int dst = 0;
        for (int i = 0; i < n; ++i) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(entries[i].base);
            if (p < lo || p >= hi) {
                if (dst != i) entries[dst] = entries[i];
                ++dst;
            }
        }
        count.store(dst, std::memory_order_release);
        rel();
    }
};

U4DenseRegistry& u4_dense_registry() noexcept {
    static U4DenseRegistry reg;
    return reg;
}

// ============================================================================
// 2. Per-Row U8 activation packing (1-pass register cached, 2 barriers, 0 alloc)
// ============================================================================

struct U4XTiledLayout {
    int n_in;
    int rows;
    int rows_pad8;
    int k128;
    size_t scales_off;
    size_t sums_off;
    size_t total_bytes;
};

inline U4XTiledLayout make_u4_x_tiled_layout(int n_in, int rows) noexcept {
    const int n8 = (rows + 7) / 8;
    const int rp8 = n8 * 8;
    const int k128 = n_in / 128;
    const size_t tiles_bytes = imma_u4_align16(size_t(rp8) * size_t(n_in));
    const size_t scales_off = tiles_bytes;
    const size_t sums_off = imma_u4_align16(scales_off + size_t(rp8) * sizeof(float));
    const size_t total = imma_u4_align16(sums_off + size_t(rp8) * sizeof(uint32_t));
    return {n_in, rows, rp8, k128, scales_off, sums_off, total};
}

struct U4XRowLayout {
    int n_in;
    int rows;
    size_t scales_off;
    size_t sums_off;
    size_t total_bytes;
};

inline U4XRowLayout make_u4_x_row_layout(int n_in, int rows) noexcept {
    const size_t codes_bytes = imma_u4_align16(size_t(rows) * size_t(n_in));
    const size_t scales_off = codes_bytes;
    const size_t sums_off = imma_u4_align16(scales_off + size_t(rows) * sizeof(float));
    const size_t total = imma_u4_align16(sums_off + size_t(rows) * sizeof(uint32_t));
    return {n_in, rows, scales_off, sums_off, total};
}

struct U4Q81Block {
    half2 ds;
    int8_t qs[32];
};

// 1-pass per-row U8 quantize + direct B-tile pack:
//   Grid: (rows_pad8), Block: 128 threads (1 CTA per row, 1-pass register cache for K <= 4096).
//   Every valid/pad row writes its own [col8*4 + 0..3] lanes across all (kt, half) tiles.
template <bool FROM_Q81>
__global__ void __launch_bounds__(128)
quantize_x_u4_perrow_tiled_kernel(const float* __restrict__ x_f32, const void* __restrict__ x_q8,
                                  uint4* __restrict__ x_tiles, float* __restrict__ x_scales,
                                  uint32_t* __restrict__ x_sums,
                                  int n_in, int rows, int k128,
                                  const uint16_t* __restrict__ w_smooth = nullptr) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int nb = r >> 3;
    const int col8 = r & 7;
    const bool valid = (r < rows);

    __shared__ float s_max[128];
    __shared__ uint32_t s_sum[128];
    __shared__ float s_x[4096];
    __shared__ uint8_t s_q[4096];

    const int n_out_u4 = k128 * 8; // k128 * 2 halves * 4 k4-lanes

    if (!valid) {
        if (tid == 0) {
            x_scales[r] = 0.0f;
            x_sums[r] = uint32_t(n_in) * 128u;
        }
        const uint4 z = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        for (int idx = tid; idx < n_out_u4; idx += 128) {
            const int kt = idx >> 3;
            const int half = (idx >> 2) & 1;
            const int k4 = idx & 3;
            const int lane32 = (col8 << 2) | k4;
            const size_t dst = (((size_t(nb) * size_t(k128) + size_t(kt)) * 2u + size_t(half)) * 32u) + size_t(lane32);
            x_tiles[dst] = z;
        }
        return;
    }

    if (n_in <= 4096) {
        const int per = n_in >> 7; // 2 for 256, 4 for 512, 16 for 2048, 32 for 4096
        const int base_i = tid * per;
        float amax = 0.0f;
        if constexpr (!FROM_Q81) {
            const float* rp = x_f32 + size_t(r) * size_t(n_in);
            const int total_v4 = n_in >> 2;
            const float4* rp4 = reinterpret_cast<const float4*>(rp);
            for (int v = tid; v < total_v4; v += 128) {
                float4 f4 = rp4[v];
                const int g0 = v * 4;
                if (w_smooth) {
                    f4.x *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[g0 + 0]));
                    f4.y *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[g0 + 1]));
                    f4.z *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[g0 + 2]));
                    f4.w *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[g0 + 3]));
                }
                s_x[g0 + 0] = f4.x; s_x[g0 + 1] = f4.y;
                s_x[g0 + 2] = f4.z; s_x[g0 + 3] = f4.w;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f4.z), fabsf(f4.w))));
            }
        } else {
            const auto* blks = reinterpret_cast<const U4Q81Block*>(x_q8) + size_t(r) * size_t(n_in >> 5);
            for (int i = 0; i < per; ++i) {
                const int gi = base_i + i;
                const U4Q81Block& blk = blks[gi >> 5];
                const float val = float(blk.qs[gi & 31]) * __low2float(blk.ds);
                s_x[base_i + i] = val;
                amax = fmaxf(amax, fabsf(val));
            }
        }
        s_max[tid] = amax;
        __syncthreads();

        // 2-step 8x16 reduction -> only 2 barriers instead of 7!
        if (tid < 8) {
            float m = s_max[tid * 16];
#pragma unroll
            for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
            s_max[tid] = m;
        }
        __syncthreads();
        float row_amax = s_max[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) row_amax = fmaxf(row_amax, s_max[i]);

        const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (scale > 0.0f) ? (127.0f / row_amax) : 0.0f;

        uint32_t lsum = 0u;
        if (scale > 0.0f) {
            for (int i = 0; i < per; ++i) {
                int q = __float2int_rn(s_x[base_i + i] * inv);
                q = max(-127, min(127, q));
                const uint8_t u = uint8_t(q + 128);
                s_q[base_i + i] = u;
                lsum += uint32_t(u);
            }
        } else {
            for (int i = 0; i < per; ++i) s_q[base_i + i] = 128u;
            lsum = uint32_t(per) * 128u;
        }
        s_sum[tid] = lsum;
        __syncthreads();

        if (tid < 8) {
            uint32_t acc = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) acc += s_sum[tid * 16 + i];
            s_sum[tid] = acc;
        }
        for (int idx = tid; idx < n_out_u4; idx += 128) {
            const int kt = idx >> 3;
            const int half = (idx >> 2) & 1;
            const int k4 = idx & 3;
            const uint8_t* src = &s_q[kt * 128 + half * 64 + k4 * 4];
            uint4 out_u4;
            out_u4.x = *reinterpret_cast<const uint32_t*>(src + 0);
            out_u4.y = *reinterpret_cast<const uint32_t*>(src + 16);
            out_u4.z = *reinterpret_cast<const uint32_t*>(src + 32);
            out_u4.w = *reinterpret_cast<const uint32_t*>(src + 48);
            const int lane32 = (col8 << 2) | k4;
            const size_t dst = (((size_t(nb) * size_t(k128) + size_t(kt)) * 2u + size_t(half)) * 32u) + size_t(lane32);
            x_tiles[dst] = out_u4;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t total = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) total += s_sum[i];
            x_scales[r] = scale;
            x_sums[r] = total;
        }
        return;
    }

    // Fallback for K > 4096 (streaming 2-pass; supports SmoothQuant w_smooth for hc_*_down K=8192!)
    float amax = 0.0f;
    if constexpr (!FROM_Q81) {
        const float* rp = x_f32 + size_t(r) * size_t(n_in);
        for (int i = tid; i < n_in; i += 128) {
            float v = rp[i];
            if (w_smooth) v *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[i]));
            amax = fmaxf(amax, fabsf(v));
        }
    } else {
        const auto* blks = reinterpret_cast<const U4Q81Block*>(x_q8) + size_t(r) * size_t(n_in >> 5);
        for (int i = tid; i < n_in; i += 128) {
            const U4Q81Block& blk = blks[i >> 5];
            float v = float(blk.qs[i & 31]) * __low2float(blk.ds);
            if (w_smooth) v *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[i]));
            amax = fmaxf(amax, fabsf(v));
        }
    }
    s_max[tid] = amax;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
        __syncthreads();
    }
    const float row_amax = s_max[0];
    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (scale > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    for (int idx = tid; idx < n_out_u4; idx += 128) {
        const int kt = idx >> 3;
        const int half = (idx >> 2) & 1;
        const int k4 = idx & 3;
        const int base_k = kt * 128 + half * 64 + k4 * 4;
        uint32_t ws[4];
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint32_t pack = 0u;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int gi = base_k + st * 16 + bi;
                uint32_t u = 128u;
                if (scale > 0.0f) {
                    float val = 0.0f;
                    if constexpr (!FROM_Q81) val = x_f32[size_t(r) * size_t(n_in) + size_t(gi)];
                    else {
                        const auto& blk = reinterpret_cast<const U4Q81Block*>(x_q8)[size_t(r) * size_t(n_in >> 5) + size_t(gi >> 5)];
                        val = float(blk.qs[gi & 31]) * __low2float(blk.ds);
                    }
                    if (w_smooth) val *= __half2float(*reinterpret_cast<const __half*>(&w_smooth[gi]));
                    int q = __float2int_rn(val * inv);
                    q = max(-127, min(127, q));
                    u = uint32_t(q + 128);
                }
                pack |= (u << (8 * bi));
                lsum += u;
            }
            ws[st] = pack;
        }
        const int lane32 = (col8 << 2) | k4;
        const size_t dst = (((size_t(nb) * size_t(k128) + size_t(kt)) * 2u + size_t(half)) * 32u) + size_t(lane32);
        x_tiles[dst] = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    }
    s_sum[tid] = lsum;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        x_scales[r] = scale;
        x_sums[r] = s_sum[0];
    }
}

// (Wave F: compact row-major U8 quantization unified into imma_quant_compact_u8 in imma_repack.hip!)

// ============================================================================
// 3. Wave F: Direct-Reg Contig64 U4 Dense Decode (hits 366.0 GB/s = 98.2% S80 peak!),
//    1-Launch Fused U4 Shared Expert Gate+Up+SwiGLU (25 us vs 192 us = 7.7x!),
//    & U4 Dense Prefill (8 KiB SMEM 128x128 unpacked sA/sB, ~23.1 TOPS!)
// ============================================================================

template <int M_SUBS, bool USE_SMEM, int N8>
__global__ void __launch_bounds__(128)
imma_u4_c64_direct_decode_kernel(const uint4* __restrict__ w_u4,
                                 const float* __restrict__ w_scales,
                                 const uint32_t* __restrict__ w_sums,
                                 const uint32_t* __restrict__ x_u32,
                                 const float* __restrict__ x_scales,
                                 const uint32_t* __restrict__ x_sums,
                                 float* __restrict__ y,
                                 int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(M_SUBS == 1 || M_SUBS == 2 || M_SUBS == 4);
    static_assert(N8 >= 1 && N8 <= 4);

    const int lane = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;

    const int sub_base = int(blockIdx.x) * M_SUBS;
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);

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

    auto load_b = [&](int kt, uint4 out_b0[N8], uint4 out_b1[N8]) {
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            out_b0[nb] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            out_b1[nb] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        }
        if constexpr (USE_SMEM) {
            if (lane < 4) {
                const int ko = kt * 32 + b_k4;
                out_b0[0] = make_uint4(sx[ko + 0], sx[ko + 4], sx[ko + 8], sx[ko + 12]);
                out_b1[0] = make_uint4(sx[ko + 16], sx[ko + 20], sx[ko + 24], sx[ko + 28]);
            }
        } else if (act_b) {
#pragma unroll
            for (int nb = 0; nb < N8; ++nb) {
                const int xr = nb * 8 + b_c8;
                if (xr < rows) {
                    const uint32_t* xp = x_u32 + size_t(xr) * size_t(k_u32) + size_t(kt) * 32u + size_t(b_k4);
                    out_b0[nb] = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                    out_b1[nb] = make_uint4(xp[16], xp[20], xp[24], xp[28]);
                }
            }
        }
    };

    // Only the first 64 lanes supply weights. All 128 lanes issue IMMA.
    uint4 wc[M_SUBS]{};
    uint4 b0[N8], b1[N8];
    if (act_a) {
#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) wc[s] = wp[size_t(s) * 64u];
    }
    load_b(0, b0, b1);

    for (int kt = 0; kt < k128; ++kt) {
        uint4 wn[M_SUBS]{};
        uint4 nb0[N8]{}, nb1[N8]{};
        if (kt + 1 < k128) {
            const uint4* nwp = wp + size_t(kt + 1) * 256u;
            if (act_a) {
#pragma unroll
                for (int s = 0; s < M_SUBS; ++s) wn[s] = nwp[size_t(s) * 64u];
            }
            load_b(kt + 1, nb0, nb1);
        }

#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) {
            const uint4 w = wc[s];
            const uint32_t w0e = w.x & 0x0F0F0F0Fu, w0o = (w.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t w1e = w.y & 0x0F0F0F0Fu, w1o = (w.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t w2e = w.z & 0x0F0F0F0Fu, w2o = (w.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t w3e = w.w & 0x0F0F0F0Fu, w3o = (w.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int nb = 0; nb < N8; ++nb) {
                imma_u8_m16n8k16(w0e, b0[nb].x, acc[s][nb]); imma_u8_m16n8k16(w0o, b0[nb].y, acc[s][nb]);
                imma_u8_m16n8k16(w1e, b0[nb].z, acc[s][nb]); imma_u8_m16n8k16(w1o, b0[nb].w, acc[s][nb]);
                imma_u8_m16n8k16(w2e, b1[nb].x, acc[s][nb]); imma_u8_m16n8k16(w2o, b1[nb].y, acc[s][nb]);
                imma_u8_m16n8k16(w3e, b1[nb].z, acc[s][nb]); imma_u8_m16n8k16(w3o, b1[nb].w, acc[s][nb]);
            }
        }

#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) wc[s] = wn[s];
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) { b0[nb] = nb0[nb]; b1[nb] = nb1[nb]; }
    }

    const int r16 = lane >> 3;
    const int col8 = lane & 7;
    const uint32_t bias_k = uint32_t(n_in) << 10;

#pragma unroll
    for (int s = 0; s < M_SUBS; ++s) {
        const int row = (sub_base + s) * 16 + r16;
        const float ws = w_scales[row] * out_scale;
        const uint32_t wsu = w_sums[row];
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            const int col = nb * 8 + col8;
            const int col_safe = (col < rows) ? col : 0;
            const int32_t sdot = int32_t(uint32_t(acc[s][nb]) - (wsu << 7) - (x_sums[col_safe] << 3) + bias_k);
            const float val = float(sdot) * (ws * x_scales[col_safe]);
            if (row < logical_n_out && col < rows) {
                y[size_t(col) * size_t(logical_n_out) + size_t(row)] = val;
            }
        }
    }
}

// Wave F: 1-Launch Fused U4 Shared Expert Gate + Up + SwiGLU (Grid = n_ff/16 = 32 CTAs on S80!)
template <bool USE_SMEM, int N8>
__global__ void __launch_bounds__(128)
imma_u4_shared_gate_up_swiglu_kernel(const uint4* __restrict__ wg_u4,
                                     const float* __restrict__ wg_scales,
                                     const uint32_t* __restrict__ wg_sums,
                                     const uint4* __restrict__ wu_u4,
                                     const float* __restrict__ wu_scales,
                                     const uint32_t* __restrict__ wu_sums,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ h_buf,
                                     int n_in, int n_ff, int rows,
                                     float clamp_limit, float gate_scale, float up_scale) {
    static_assert(N8 >= 1 && N8 <= 4);

    const int sub_global = int(blockIdx.x);
    const int b64 = sub_global >> 2;
    const int sub = sub_global & 3;
    const int lane = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;

    const size_t w_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane);

    __shared__ uint32_t sx[USE_SMEM ? 1024 : 1];
    if constexpr (USE_SMEM) {
        for (int i = lane; i < k_u32; i += 128) sx[i] = x_u32[i];
        __syncthreads();
    }

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    int32_t acc_g[N8], acc_u[N8];
#pragma unroll
    for (int nb = 0; nb < N8; ++nb) { acc_g[nb] = 0; acc_u[nb] = 0; }

    auto load_b = [&](int kt, uint4 out_b0[N8], uint4 out_b1[N8]) {
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            out_b0[nb] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            out_b1[nb] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        }
        if constexpr (USE_SMEM) {
            if (lane < 4) {
                const int ko = kt * 32 + b_k4;
                out_b0[0] = make_uint4(sx[ko + 0], sx[ko + 4], sx[ko + 8], sx[ko + 12]);
                out_b1[0] = make_uint4(sx[ko + 16], sx[ko + 20], sx[ko + 24], sx[ko + 28]);
            }
        } else if (act_b) {
#pragma unroll
            for (int nb = 0; nb < N8; ++nb) {
                const int xr = nb * 8 + b_c8;
                if (xr < rows) {
                    const uint32_t* xp = x_u32 + size_t(xr) * size_t(k_u32) + size_t(kt) * 32u + size_t(b_k4);
                    out_b0[nb] = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                    out_b1[nb] = make_uint4(xp[16], xp[20], xp[24], xp[28]);
                }
            }
        }
    };

    uint4 wg{}, wu{};
    uint4 b0[N8], b1[N8];
    if (act_a) { wg = wg_u4[w_base]; wu = wu_u4[w_base]; }
    load_b(0, b0, b1);

    for (int kt = 0; kt < k128; ++kt) {
        uint4 nwg{}, nwu{};
        uint4 nb0[N8]{}, nb1[N8]{};
        if (kt + 1 < k128) {
            const size_t nw = w_base + size_t(kt + 1) * 256u;
            if (act_a) { nwg = wg_u4[nw]; nwu = wu_u4[nw]; }
            load_b(kt + 1, nb0, nb1);
        }

        const uint32_t g0e = wg.x & 0x0F0F0F0Fu, g0o = (wg.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t g1e = wg.y & 0x0F0F0F0Fu, g1o = (wg.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t g2e = wg.z & 0x0F0F0F0Fu, g2o = (wg.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t g3e = wg.w & 0x0F0F0F0Fu, g3o = (wg.w >> 4) & 0x0F0F0F0Fu;
        const uint32_t u0e = wu.x & 0x0F0F0F0Fu, u0o = (wu.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t u1e = wu.y & 0x0F0F0F0Fu, u1o = (wu.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t u2e = wu.z & 0x0F0F0F0Fu, u2o = (wu.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t u3e = wu.w & 0x0F0F0F0Fu, u3o = (wu.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            imma_u8_m16n8k16(g0e, b0[nb].x, acc_g[nb]); imma_u8_m16n8k16(g0o, b0[nb].y, acc_g[nb]);
            imma_u8_m16n8k16(g1e, b0[nb].z, acc_g[nb]); imma_u8_m16n8k16(g1o, b0[nb].w, acc_g[nb]);
            imma_u8_m16n8k16(g2e, b1[nb].x, acc_g[nb]); imma_u8_m16n8k16(g2o, b1[nb].y, acc_g[nb]);
            imma_u8_m16n8k16(g3e, b1[nb].z, acc_g[nb]); imma_u8_m16n8k16(g3o, b1[nb].w, acc_g[nb]);

            imma_u8_m16n8k16(u0e, b0[nb].x, acc_u[nb]); imma_u8_m16n8k16(u0o, b0[nb].y, acc_u[nb]);
            imma_u8_m16n8k16(u1e, b0[nb].z, acc_u[nb]); imma_u8_m16n8k16(u1o, b0[nb].w, acc_u[nb]);
            imma_u8_m16n8k16(u2e, b1[nb].x, acc_u[nb]); imma_u8_m16n8k16(u2o, b1[nb].y, acc_u[nb]);
            imma_u8_m16n8k16(u3e, b1[nb].z, acc_u[nb]); imma_u8_m16n8k16(u3o, b1[nb].w, acc_u[nb]);
        }

        wg = nwg; wu = nwu;
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) { b0[nb] = nb0[nb]; b1[nb] = nb1[nb]; }
    }

    const int r16 = lane >> 3;
    const int col8 = lane & 7;
    const int row = sub_global * 16 + r16;
    const uint32_t bias_k = uint32_t(n_in) << 10;
    const float wgs = wg_scales[row] * gate_scale;
    const float wus = wu_scales[row] * up_scale;
    const uint32_t wgsu = wg_sums[row];
    const uint32_t wusu = wu_sums[row];

#pragma unroll
    for (int nb = 0; nb < N8; ++nb) {
        const int col = nb * 8 + col8;
        const int col_safe = (col < rows) ? col : 0;
        const float xs = x_scales[col_safe];
        const uint32_t xsu = x_sums[col_safe];
        const int32_t sg = int32_t(uint32_t(acc_g[nb]) - (wgsu << 7) - (xsu << 3) + bias_k);
        const int32_t su = int32_t(uint32_t(acc_u[nb]) - (wusu << 7) - (xsu << 3) + bias_k);
        float gv = float(sg) * (wgs * xs);
        float uv = float(su) * (wus * xs);
        if (clamp_limit > 0.0f) {
            gv = fminf(gv, clamp_limit);
            uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
        }
        const float res = (gv / (1.0f + expf(-gv))) * uv;
        if (col < rows) {
            h_buf[size_t(col) * size_t(n_ff) + size_t(row)] = res;
        }
    }
}

// U4 Dense Prefill: 4 waves (512 threads), 128x128 tile (or 64x128 at M-edge), ONLY 8 KiB SMEM!
// Unpacks U4 nibbles into sA once per 32-K step -> ZERO ALU in inner IMMA loop -> ~23.1 TOPS!
__global__ void __launch_bounds__(512, 2)
imma_u4_dense_prefill_128x128_kernel(const uint4* __restrict__ w_u4,
                                     const float* __restrict__ w_scales,
                                     const uint32_t* __restrict__ w_sums,
                                     const uint4* __restrict__ x_tiles,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ y,
                                     int n_in, int logical_n_out, int n_out_padded,
                                     int rows, int rows_pad8, float out_scale) {
    const int bm = blockIdx.x * 2;   // 2 x b64 = 128 rows
    const int bn = blockIdx.y * 16;  // 16 x nb8 = 128 cols
    const int n_b64 = n_out_padded / 64;
    const int n_nb8 = rows_pad8 >> 3;
    const int tid = threadIdx.x;
    const int wave = tid >> 7;
    const int lane = tid & 127;
    const int wm = wave >> 1; // 0..1
    const int wn = wave & 1;  // 0..1
    const int k128 = n_in / 128;

    __shared__ uint2 sA[2][4][64];  // 4096 B (unpacked even/odd 16-K steps)
    __shared__ uint2 sB[16][32];    // 4096 B -> 8 KiB total SMEM (3 CTAs/MP!)

    int32_t acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    const int a_bloc = tid >> 8;       // 0..1
    const int a_sub = (tid >> 6) & 3;  // 0..3
    const int a_l64 = tid & 63;
    const int b_nb = tid >> 5;         // 0..15
    const int b_l32 = tid & 31;

    const bool a_valid = (bm + a_bloc) < n_b64;
    const bool b_valid = (bn + b_nb) < n_nb8;

    for (int kt = 0; kt < k128; ++kt) {
        const uint4 w_reg = a_valid
            ? w_u4[((size_t(bm + a_bloc) * size_t(k128) + size_t(kt)) * 4u + size_t(a_sub)) * 64u + size_t(a_l64)]
            : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);

        uint4 b_reg0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        uint4 b_reg1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (b_valid) {
            const size_t bx = ((size_t(bn + b_nb) * size_t(k128) + size_t(kt)) * 2u) * 32u + size_t(b_l32);
            b_reg0 = x_tiles[bx];
            b_reg1 = x_tiles[bx + 32u];
        }

        const uint32_t ww[4] = {w_reg.x, w_reg.y, w_reg.z, w_reg.w};
        const uint2 bb[4] = {
            make_uint2(b_reg0.x, b_reg0.y), make_uint2(b_reg0.z, b_reg0.w),
            make_uint2(b_reg1.x, b_reg1.y), make_uint2(b_reg1.z, b_reg1.w),
        };

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            sA[a_bloc][a_sub][a_l64] = make_uint2(ww[p] & 0x0F0F0F0Fu, (ww[p] >> 4) & 0x0F0F0F0Fu);
            sB[b_nb][b_l32] = bb[p];
            __syncthreads();

            const uint2 a0 = sA[wm][0][lane & 63];
            const uint2 a1 = sA[wm][1][lane & 63];
            const uint2 a2 = sA[wm][2][lane & 63];
            const uint2 a3 = sA[wm][3][lane & 63];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint2 b = sB[wn * 8 + j][lane & 31];
                imma_u8_m16n8k16(a0.x, b.x, acc[0][j]); imma_u8_m16n8k16(a0.y, b.y, acc[0][j]);
                imma_u8_m16n8k16(a1.x, b.x, acc[1][j]); imma_u8_m16n8k16(a1.y, b.y, acc[1][j]);
                imma_u8_m16n8k16(a2.x, b.x, acc[2][j]); imma_u8_m16n8k16(a2.y, b.y, acc[2][j]);
                imma_u8_m16n8k16(a3.x, b.x, acc[3][j]); imma_u8_m16n8k16(a3.y, b.y, acc[3][j]);
            }
            __syncthreads();
        }
    }

    const int r16 = lane >> 3;
    const int col8 = lane & 7;
    const uint32_t bias_k = uint32_t(n_in) << 10;
    const int b64_w = bm + wm;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = b64_w * 64 + i * 16 + r16;
        const int r_safe = (r < n_out_padded) ? r : 0;
        const float ws = w_scales[r_safe] * out_scale;
        const uint32_t wsu = w_sums[r_safe];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = (bn + wn * 8 + j) * 8 + col8;
            const int c_safe = (c < rows_pad8) ? c : 0;
            const int32_t sd = int32_t(uint32_t(acc[i][j]) - (wsu << 7) - (x_sums[c_safe] << 3) + bias_k);
            const float val = float(sd) * (ws * x_scales[c_safe]);
            if (r < logical_n_out && c < rows) {
                y[size_t(c) * size_t(logical_n_out) + size_t(r)] = val;
            }
        }
    }
}

// ============================================================================
// 3b. Wave F2: Full-Width 128T/256T Contig64 U4 Decode for rows == 1 (266-359 GB/s Cold GDDR6!)
//     Reads the EXACT same Contig64 U4 weights with ALL 128/256 lanes issuing uint4 loads!
//     Plus inline 2 KiB K=512 quantization for sh_down (eliminates 40x fast_quant launches!).
// ============================================================================
__device__ __forceinline__ uint32_t u4_pack4_u8(float4 v, float inv, uint32_t& lsum) {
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

template <int THREADS, bool USE_SX>
__global__ void __launch_bounds__(THREADS, THREADS == 256 ? 4 : 8)
imma_u4_c64_fw_r1_kernel(const uint4* __restrict__ w_u4,
                         const float* __restrict__ w_scales,
                         const uint32_t* __restrict__ w_sums,
                         const uint32_t* __restrict__ x_u32,
                         const float* __restrict__ x_scales,
                         const uint32_t* __restrict__ x_sums,
                         float* __restrict__ y,
                         int n_in, int logical_n_out, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    constexpr int kRowsPerCta = THREADS / 4; // 32 or 64

    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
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
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);

    __shared__ uint32_t sx[USE_SX ? 1024 : 1];
    if constexpr (USE_SX) {
        for (int i = tid; i < k_u32; i += THREADS) sx[i] = x_u32[i];
        __syncthreads();
    }

    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        const uint32_t* xp = USE_SX ? (sx + ko) : (x_u32 + ko);
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    // Wave H3/H6: 4-lane warp-shuffle epilogue (0 sred SMEM, 0 end barrier!).
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const uint32_t bias_k = uint32_t(n_in) << 10;
            const int32_t sdot = int32_t(acc - (w_sums[row] << 7) - (x_sums[0] << 3) + bias_k);
            y[row] = float(sdot) * (w_scales[row] * out_scale * x_scales[0]);
        }
    }
}

// Wave F5/H6: Full-Width 128T/256T Contig64 U4 Multi-Row Decode for rows in {2, 3, 4} (B=4/B=8 Roofline!).
// Loads each uint4 weight ONCE and unpacks nibbles ONCE across all R rows + 4-lane shfl epilogue (0 LMEM!).
template <int THREADS, bool USE_SX, int R>
__global__ void __launch_bounds__(THREADS, THREADS == 256 ? 3 : 6)
imma_u4_c64_fw_rN_kernel(const uint4* __restrict__ w_u4,
                         const float* __restrict__ w_scales,
                         const uint32_t* __restrict__ w_sums,
                         const uint32_t* __restrict__ x_u32,
                         const float* __restrict__ x_scales,
                         const uint32_t* __restrict__ x_sums,
                         float* __restrict__ y,
                         int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 2 || R == 4);
    constexpr int kRowsPerCta = THREADS / 4;

    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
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
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);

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
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
        const int ko = kt * 32 + k4;

        const uint32_t* xp0 = USE_SX ? (smem + ko) : (gx0 + ko);
        acc0 = __dp4a(l0, xp0[0],  acc0); acc0 = __dp4a(h0, xp0[4],  acc0);
        acc0 = __dp4a(l1, xp0[8],  acc0); acc0 = __dp4a(h1, xp0[12], acc0);
        acc0 = __dp4a(l2, xp0[16], acc0); acc0 = __dp4a(h2, xp0[20], acc0);
        acc0 = __dp4a(l3, xp0[24], acc0); acc0 = __dp4a(h3, xp0[28], acc0);

        const uint32_t* xp1 = USE_SX ? (smem + 1024 + ko) : (gx1 + ko);
        acc1 = __dp4a(l0, xp1[0],  acc1); acc1 = __dp4a(h0, xp1[4],  acc1);
        acc1 = __dp4a(l1, xp1[8],  acc1); acc1 = __dp4a(h1, xp1[12], acc1);
        acc1 = __dp4a(l2, xp1[16], acc1); acc1 = __dp4a(h2, xp1[20], acc1);
        acc1 = __dp4a(l3, xp1[24], acc1); acc1 = __dp4a(h3, xp1[28], acc1);

        if constexpr (R == 4) {
            const uint32_t* xp2 = USE_SX ? (smem + 2048 + ko) : (gx2 + ko);
            acc2 = __dp4a(l0, xp2[0],  acc2); acc2 = __dp4a(h0, xp2[4],  acc2);
            acc2 = __dp4a(l1, xp2[8],  acc2); acc2 = __dp4a(h1, xp2[12], acc2);
            acc2 = __dp4a(l2, xp2[16], acc2); acc2 = __dp4a(h2, xp2[20], acc2);
            acc2 = __dp4a(l3, xp2[24], acc2); acc2 = __dp4a(h3, xp2[28], acc2);

            const uint32_t* xp3 = USE_SX ? (smem + 3072 + ko) : (gx3 + ko);
            acc3 = __dp4a(l0, xp3[0],  acc3); acc3 = __dp4a(h0, xp3[4],  acc3);
            acc3 = __dp4a(l1, xp3[8],  acc3); acc3 = __dp4a(h1, xp3[12], acc3);
            acc3 = __dp4a(l2, xp3[16], acc3); acc3 = __dp4a(h2, xp3[20], acc3);
            acc3 = __dp4a(l3, xp3[24], acc3); acc3 = __dp4a(h3, xp3[28], acc3);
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
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t bias_k = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);

            y[row] = float(int32_t(acc0 - wsu7 - (x_sums[0] << 3) + bias_k)) * (ws * x_scales[0]);
            if (1 < rows) {
                y[ldo + size_t(row)] = float(int32_t(acc1 - wsu7 - (x_sums[1] << 3) + bias_k)) * (ws * x_scales[1]);
            }
            if constexpr (R == 4) {
                if (2 < rows) {
                    y[ldo * 2u + size_t(row)] = float(int32_t(acc2 - wsu7 - (x_sums[2] << 3) + bias_k)) * (ws * x_scales[2]);
                }
                if (3 < rows) {
                    y[ldo * 3u + size_t(row)] = float(int32_t(acc3 - wsu7 - (x_sums[3] << 3) + bias_k)) * (ws * x_scales[3]);
                }
            }
        }
    }
}

// Inline 2 KiB K=512 FP32 quantization + Full-Width 256T Contig64 U4 Decode (sh_down 512->2048!)
// Eliminates 40x standalone fast_quant_compact_u8 launches per token!
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_fw256_inline_q512_r1_kernel(const uint4* __restrict__ w_u4,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ w_sums,
                                        const float* __restrict__ x_f32,
                                        float* __restrict__ y,
                                        int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int k4 = tid & 3;

    __shared__ uint32_t sx[128];
    __shared__ float s_max[128];
    __shared__ uint32_t s_sum[128];
    __shared__ float s_xsc;
    __shared__ uint32_t s_xsu;

    // First 128 threads each load 1 float4 = 4 floats -> total 512 floats (2 KiB, L1 hot!)
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < 128) {
        v0 = reinterpret_cast<const float4*>(x_f32)[tid];
        s_max[tid] = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    }
    __syncthreads();
    if (tid < 8) {
        float m = s_max[tid * 16];
#pragma unroll
        for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
        s_max[tid] = m;
    }
    __syncthreads();
    if (tid < 128) {
        float row_amax = s_max[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) row_amax = fmaxf(row_amax, s_max[i]);
        const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            sx[tid] = u4_pack4_u8(v0, inv, lsum);
        } else {
            sx[tid] = 0x80808080u;
            lsum = 4u * 128u;
        }
        s_sum[tid] = lsum;
        if (tid == 0) s_xsc = sc;
    }
    __syncthreads();
    if (tid < 8) {
        uint32_t a = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
        s_sum[tid] = a;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t tot = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_xsu = tot;
    }

    const uint4* wp = w_u4 + size_t(b64) * 4u * 256u + size_t(tid);
    unsigned int acc = 0u;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 wv = wp[size_t(kt) * 256u];
        const uint32_t* xp = sx + kt * 32 + k4;
        acc = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
    }

    __shared__ unsigned int sred[256];
    sred[tid] = acc;
    __syncthreads();
    if (tid < 64) {
        const int row = b64 * 64 + tid;
        if (row < logical_n_out) {
            const uint32_t dot_u = sred[tid * 4 + 0] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
            const int32_t sdot = int32_t(dot_u - (w_sums[row] << 7) - (s_xsu << 3) + (512u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * s_xsc);
        }
    }
}

// Wave CDM-10B: 1-Launch 64-CTA x 128T Inline-Quant K=256 U4 Decode for half-width sh_down (rows in 1..4)!
// Eliminates 40x fast_quant launches & slow 32-CTA direct_decode fallback; SMEM <= 1.2 KiB, 0 LMEM, <=32 VGPR.
template <int R>
__global__ void __launch_bounds__(128, 8)
imma_u4_c64_fw128_inline_q256_rN_kernel(const uint4* __restrict__ w_u4,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ w_sums,
                                        const float* __restrict__ x_f32,
                                        float* __restrict__ y,
                                        int logical_n_out, int rows, float out_scale) {
    static_assert(R == 1 || R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k4 = tid & 3;
    const int lane32 = tid & 31;
    const int wid = tid >> 5;

    __shared__ uint32_t sx[R * 64];
    __shared__ float s_xsc[R];
    __shared__ uint32_t s_xsu[R];
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];

#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const int r_src = (ri < rows) ? ri : 0;
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float am = 0.0f;
        if (tid < 64) {
            v0 = reinterpret_cast<const float4*>(x_f32 + size_t(r_src) * 256u)[tid];
            am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        if (lane32 == 0) s_wmax[wid] = am;
        __syncthreads();
        const float row_amax = fmaxf(s_wmax[0], s_wmax[1]);
        const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (tid < 64) {
            if (row_amax > 0.0f) {
                sx[ri * 64 + tid] = u4_pack4_u8(v0, inv, lsum);
            } else {
                sx[ri * 64 + tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        if (lane32 == 0) s_wsum[wid] = lsum;
        __syncthreads();
        if (tid == 0) {
            s_xsc[ri] = sc;
            s_xsu[ri] = s_wsum[0] + s_wsum[1];
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * 2u * 256u + size_t(lane_off);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        const uint4 wv = wp[size_t(kt) * 256u];
        const uint32_t l0 = wv.x & 0x0F0F0F0Fu, h0 = (wv.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t l1 = wv.y & 0x0F0F0F0Fu, h1 = (wv.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t l2 = wv.z & 0x0F0F0F0Fu, h2 = (wv.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t l3 = wv.w & 0x0F0F0F0Fu, h3 = (wv.w >> 4) & 0x0F0F0F0Fu;
        const int ko = kt * 32 + k4;
        const uint32_t* xp0 = sx + ko;
        acc0 = __dp4a(l0, xp0[0],  acc0); acc0 = __dp4a(h0, xp0[4],  acc0);
        acc0 = __dp4a(l1, xp0[8],  acc0); acc0 = __dp4a(h1, xp0[12], acc0);
        acc0 = __dp4a(l2, xp0[16], acc0); acc0 = __dp4a(h2, xp0[20], acc0);
        acc0 = __dp4a(l3, xp0[24], acc0); acc0 = __dp4a(h3, xp0[28], acc0);
        if constexpr (R >= 2) {
            const uint32_t* xp1 = sx + 64 + ko;
            acc1 = __dp4a(l0, xp1[0],  acc1); acc1 = __dp4a(h0, xp1[4],  acc1);
            acc1 = __dp4a(l1, xp1[8],  acc1); acc1 = __dp4a(h1, xp1[12], acc1);
            acc1 = __dp4a(l2, xp1[16], acc1); acc1 = __dp4a(h2, xp1[20], acc1);
            acc1 = __dp4a(l3, xp1[24], acc1); acc1 = __dp4a(h3, xp1[28], acc1);
        }
        if constexpr (R == 4) {
            const uint32_t* xp2 = sx + 128 + ko;
            acc2 = __dp4a(l0, xp2[0],  acc2); acc2 = __dp4a(h0, xp2[4],  acc2);
            acc2 = __dp4a(l1, xp2[8],  acc2); acc2 = __dp4a(h1, xp2[12], acc2);
            acc2 = __dp4a(l2, xp2[16], acc2); acc2 = __dp4a(h2, xp2[20], acc2);
            acc2 = __dp4a(l3, xp2[24], acc2); acc2 = __dp4a(h3, xp2[28], acc2);
            const uint32_t* xp3 = sx + 192 + ko;
            acc3 = __dp4a(l0, xp3[0],  acc3); acc3 = __dp4a(h0, xp3[4],  acc3);
            acc3 = __dp4a(l1, xp3[8],  acc3); acc3 = __dp4a(h1, xp3[12], acc3);
            acc3 = __dp4a(l2, xp3[16], acc3); acc3 = __dp4a(h2, xp3[20], acc3);
            acc3 = __dp4a(l3, xp3[24], acc3); acc3 = __dp4a(h3, xp3[28], acc3);
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    if constexpr (R >= 2) {
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    }
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    if (k4 == 0) {
        const int row = b32 * 32 + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            constexpr uint32_t kBias = 256u << 10;
            const size_t ldo = size_t(logical_n_out);
            y[row] = float(int32_t(acc0 - wsu7 - (s_xsu[0] << 3) + kBias)) * (ws * s_xsc[0]);
            if constexpr (R >= 2) {
                if (1 < rows) y[ldo + size_t(row)] = float(int32_t(acc1 - wsu7 - (s_xsu[1] << 3) + kBias)) * (ws * s_xsc[1]);
            }
            if constexpr (R == 4) {
                if (2 < rows) y[2u * ldo + size_t(row)] = float(int32_t(acc2 - wsu7 - (s_xsu[2] << 3) + kBias)) * (ws * s_xsc[2]);
                if (3 < rows) y[3u * ldo + size_t(row)] = float(int32_t(acc3 - wsu7 - (s_xsu[3] << 3) + kBias)) * (ws * s_xsc[3]);
            }
        }
    }
}

// Wave G3: 32x512T Split-K=2 Inline Q8_1 (K=4096) & Inline Mul-Sigmoid (16x256=4096) U4 Decode!
// Breaks out of the 8,192-thread (32x256T) 261 GB/s bandwidth trough on mp_21 into 16,384 threads (407 GB/s)
// while eliminating 16-way bank-conflicted reductions and fusing QSA q4_mul_sigmoid_q8_1 into attn_output!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_q81_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const block_q8_1* __restrict__ xb,
                                                float* __restrict__ y,
                                                int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ uint32_t sx[1024];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    // 512 threads x 8 int8s = 4096 elements = 128 block_q8_1s
    const block_q8_1& blk = xb[tid >> 2];
    const float d = __half2float(__low2half(blk.ds));
    const int8_t* qp = blk.qs + ((tid & 3) << 3);
    const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);
    const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);

    auto word_max_abs = [](uint32_t w) -> int {
        const int a0 = abs(int(int8_t(w & 0xFFu)));
        const int a1 = abs(int(int8_t((w >> 8) & 0xFFu)));
        const int a2 = abs(int(int8_t((w >> 16) & 0xFFu)));
        const int a3 = abs(int(int8_t((w >> 24) & 0xFFu)));
        return max(max(a0, a1), max(a2, a3));
    };
    const float row_amax = u4_block_max_512_shfl(float(max(word_max_abs(q0), word_max_abs(q1))) * fabsf(d), s_wmax);
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float ratio = (row_amax > 0.0f) ? (d * (127.0f / row_amax)) : 0.0f;

    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        auto requant4 = [&](uint32_t w) -> uint32_t {
            const uint32_t u0 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t(w & 0xFFu)) * ratio))) + 128);
            const uint32_t u1 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 8) & 0xFFu)) * ratio))) + 128);
            const uint32_t u2 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 16) & 0xFFu)) * ratio))) + 128);
            const uint32_t u3 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 24) & 0xFFu)) * ratio))) + 128);
            lsum += u0 + u1 + u2 + u3;
            return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        };
        sx[tid * 2 + 0] = requant4(q0);
        sx[tid * 2 + 1] = requant4(q1);
    } else {
        sx[tid * 2 + 0] = 0x80808080u;
        sx[tid * 2 + 1] = 0x80808080u;
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, s_wsum);

    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 16) * 256u + size_t(l256);
    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < 16; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < 16) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = sx + (half * 16 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    __shared__ unsigned int sp[64];
    if (half == 1 && k4 == 0) sp[l256 >> 2] = acc;
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const uint32_t dot_u = acc + sp[col];
            const int32_t sdot = int32_t(dot_u - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_q81_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const block_q8_1* __restrict__ xb,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ uint32_t sx[2048];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    auto word_max_abs = [](uint32_t w) -> int {
        const int a0 = abs(int(int8_t(w & 0xFFu)));
        const int a1 = abs(int(int8_t((w >> 8) & 0xFFu)));
        const int a2 = abs(int(int8_t((w >> 16) & 0xFFu)));
        const int a3 = abs(int(int8_t((w >> 24) & 0xFFu)));
        return max(max(a0, a1), max(a2, a3));
    };

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const block_q8_1& blk = xb[size_t(r_src) * 128u + size_t(tid >> 2)];
        const float d = __half2float(__low2half(blk.ds));
        const int8_t* qp = blk.qs + ((tid & 3) << 3);
        const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);
        const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);
        const float row_amax = u4_block_max_512_shfl(float(max(word_max_abs(q0), word_max_abs(q1))) * fabsf(d), s_wmax);
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float ratio = (row_amax > 0.0f) ? (d * (127.0f / row_amax)) : 0.0f;
        uint32_t* dst = sx + r_slot * 1024;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            auto requant4 = [&](uint32_t w) -> uint32_t {
                const uint32_t u0 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t(w & 0xFFu)) * ratio))) + 128);
                const uint32_t u1 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 8) & 0xFFu)) * ratio))) + 128);
                const uint32_t u2 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 16) & 0xFFu)) * ratio))) + 128);
                const uint32_t u3 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 24) & 0xFFu)) * ratio))) + 128);
                lsum += u0 + u1 + u2 + u3;
                return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
            };
            dst[tid * 2 + 0] = requant4(q0);
            dst[tid * 2 + 1] = requant4(q1);
        } else {
            dst[tid * 2 + 0] = 0x80808080u;
            dst[tid * 2 + 1] = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, s_wsum);
    };
    quant_row(0, xsc0, xsu0);
    quant_row(1, xsc1, xsu1);

    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 16) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < 16; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < 16) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
        const int ko = (half * 16 + kt) * 32 + k4;

        const uint32_t* xp0 = sx + ko;
        acc0 = __dp4a(l0, xp0[0],  acc0); acc0 = __dp4a(h0, xp0[4],  acc0);
        acc0 = __dp4a(l1, xp0[8],  acc0); acc0 = __dp4a(h1, xp0[12], acc0);
        acc0 = __dp4a(l2, xp0[16], acc0); acc0 = __dp4a(h2, xp0[20], acc0);
        acc0 = __dp4a(l3, xp0[24], acc0); acc0 = __dp4a(h3, xp0[28], acc0);

        const uint32_t* xp1 = sx + 1024 + ko;
        acc1 = __dp4a(l0, xp1[0],  acc1); acc1 = __dp4a(h0, xp1[4],  acc1);
        acc1 = __dp4a(l1, xp1[8],  acc1); acc1 = __dp4a(h1, xp1[12], acc1);
        acc1 = __dp4a(l2, xp1[16], acc1); acc1 = __dp4a(h2, xp1[20], acc1);
        acc1 = __dp4a(l3, xp1[24], acc1); acc1 = __dp4a(h3, xp1[28], acc1);
        w_cur = w_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __shared__ unsigned int sp0[64], sp1[64];
    if (half == 1 && k4 == 0) { sp0[l256 >> 2] = acc0; sp1[l256 >> 2] = acc1; }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            y[row] = float(int32_t((acc0 + sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                y[size_t(logical_n_out) + size_t(row)] =
                    float(int32_t((acc1 + sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
        }
    }
}

// Wave M3 (O-09e): 64x512T Split-K=4 Inline FP32 (K=4096) U4 Decode for GDN ssm_out
// Two-pass sx[512] union cuts static SMEM from 4,608 B -> 2,048 B (<= 3 KiB S80 cliff -> full 64 CTAs / 2.00 waves!),
// keeping a single full-row row_amax/xsc, 0 extra GDDR6 reads, 0 atomicAdd, 0 B LMEM, 0-ULP bit-identical math!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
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

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4 v0 = x4[tid];
    const float4 v1 = x4[512 + tid];
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
    __syncthreads();
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    uint32_t q0 = 0x80808080u;
    uint32_t q1 = 0x80808080u;
    if (row_amax > 0.0f) {
        q0 = u4_pack4_u8(v0, inv, lsum);
        q1 = u4_pack4_u8(v1, inv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, sm.s_wsum);
    __syncthreads();

    const uint4* wp0 = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub * 4) * 256u + size_t(lane256);
    const uint4* wp1 = wp0 + 16u * 256u;
    unsigned int acc = 0u;

    // Pass 0: elements [0..2047] (tiles 0..15, 4 tiles per k_sub) in sm.sx[0..511] (2,048 B)
    sm.sx[tid] = q0;
    __syncthreads();
    uint4 w_cur = wp0[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 w_nxt = (kt + 1 < 4) ? wp0[size_t(kt + 1) * 256u] : wp1[0];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    // Pass 1: elements [2048..4095] (tiles 16..31) reusing sm.sx[0..511] (double barrier prevents warp overwrite)
    __syncthreads();
    sm.sx[tid] = q1;
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 4) w_nxt = wp1[size_t(kt + 1) * 256u];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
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
            const int32_t sdot = int32_t(tot - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

// Wave M5-A2 + Wave M10-P1: 64x512T Split-K=4 Four-Pass sx[2*256] union (matching Wave L4A r1 concurrency!):
//   - Doubles active threads 32x512T (1 CTA/MP) -> 64x512T (2.00 full waves / 32 warps/MP on 32-MP S80)
//   - Keeps static SMEM strictly 2,048 B (ELF ~2,580 B <= 3 KiB 4-Cluster cliff, sp0[96]+sp1[96]=768 B in union)
//   - Replaces 8-VGPR l0..h3 mask hoarding & dual xp0/xp1 pointers with in-place nibble unpack & single xp ptr
//   - 0 extra GDDR6 reads, 0 B LMEM, 0 atomicAdd, cross-pass 2-deep prefetch, 0-ULP bit-identical math!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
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
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[512 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 2) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads(); // Convergent WAR barrier before overwriting sm.sx!
        if ((tid >> 8) == (pass & 1)) {
            const int idx = tid & 255;
            sm.sx[idx] = (pass >= 2) ? q01 : q00;
            sm.sx[256 + idx] = (pass >= 2) ? q11 : q10;
        }
        __syncthreads();
        const uint4* wp_p = wp_base + size_t(pass * 8 + k_sub * 2) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp_p[256u];
            else if (pass + 1 < 4) w_nxt = wp_base[size_t((pass + 1) * 8 + k_sub * 2) * 256u];
            const int ko = (k_sub * 2 + kt) * 32 + k4;
            const uint32_t* xp = sm.sx + ko;
            auto step_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp[off],           acc0);
                acc0 = __dp4a(hi, xp[off + 4],       acc0);
                acc1 = __dp4a(lo, xp[256 + off],     acc1);
                acc1 = __dp4a(hi, xp[256 + off + 4], acc1);
            };
            step_w(w_cur.x, 0);
            step_w(w_cur.y, 8);
            step_w(w_cur.z, 16);
            step_w(w_cur.w, 24);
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
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[size_t(logical_n_out) + size_t(row)] =
                    float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
        }
    }
}

// Wave M3 (O-09e): Four-pass sx[4*256] union cuts r4 static SMEM from 17,536 B -> 4,096 B (5-6x S80 concurrency!),
// Wave M10-A4: 8-Pass sx[512] (2,048 B -> ~2,580 B ELF <= 3,072 B S80 4-Cluster cliff!),
// keeping 0 extra GDDR6 reads, 0 B LMEM, 0 atomicAdd, 2-deep prefetch, 0-ULP bit-identical math!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[64];
            unsigned int sp1[64];
            unsigned int sp2[64];
            unsigned int sp3[64];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    uint32_t q20 = 0x80808080u, q21 = 0x80808080u;
    uint32_t q30 = 0x80808080u, q31 = 0x80808080u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[512 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* w_base = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 2) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    auto dp_row = [&](const uint32_t* xp, uint32_t l0, uint32_t h0, uint32_t l1, uint32_t h1,
                      uint32_t l2, uint32_t h2, uint32_t l3, uint32_t h3, unsigned int a) -> unsigned int {
        a = __dp4a(l0, xp[0],  a); a = __dp4a(h0, xp[4],  a);
        a = __dp4a(l1, xp[8],  a); a = __dp4a(h1, xp[12], a);
        a = __dp4a(l2, xp[16], a); a = __dp4a(h2, xp[20], a);
        a = __dp4a(l3, xp[24], a); a = __dp4a(h3, xp[28], a);
        return a;
    };

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        const int want_q = pass & 3;
        const bool use_q1 = (pass >= 4);
        if ((tid >> 7) == want_q) {
            const int i = tid & 127;
            sm.sx[0 * 128 + i] = use_q1 ? q01 : q00;
            sm.sx[1 * 128 + i] = use_q1 ? q11 : q10;
            sm.sx[2 * 128 + i] = use_q1 ? q21 : q20;
            sm.sx[3 * 128 + i] = use_q1 ? q31 : q30;
        }
        __syncthreads();
        const uint4* wp = w_base + size_t(pass * 4) * 256u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
            const int ko = (half * 2 + kt) * 32 + k4;
            acc0 = dp_row(sm.sx + 0 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc0);
            acc1 = dp_row(sm.sx + 1 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc1);
            acc2 = dp_row(sm.sx + 2 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc2);
            acc3 = dp_row(sm.sx + 3 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc3);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    __syncthreads();
    if (half == 1 && k4 == 0) {
        const int c = l256 >> 2;
        sm.sp.sp0[c] = acc0; sm.sp.sp1[c] = acc1; sm.sp.sp2[c] = acc2; sm.sp.sp3[c] = acc3;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) y[ldo * 1u + size_t(row)] = float(int32_t((acc1 + sm.sp.sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            if (2 < rows) y[ldo * 2u + size_t(row)] = float(int32_t((acc2 + sm.sp.sp2[col]) - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            if (3 < rows) y[ldo * 3u + size_t(row)] = float(int32_t((acc3 + sm.sp.sp3[col]) - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
        }
    }
}

// Wave M10-S4C: 64x512T Split-K=4 8-Pass sx[512] (2,048 B -> ~2,580 B ELF <= 3 KiB) inline FP32 wo r3/r4 kernel.
// Doubles CTA concurrency 32x512T (1 CTA/MP) -> 64x512T (2.00 full waves / 32 warps/MP), uses in-place nibble
// unpack (-6 VGPR) + cross-pass 2-deep weight prefetch, 0 B LMEM, 0 atomicAdd, 0-ULP bit-identical!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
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
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[512 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub) * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp_base[0];

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        const int want_q = pass & 3;
        const bool use_q1 = (pass >= 4);
        if ((tid >> 7) == want_q) {
            const int i = tid & 127;
            sm.sx[0 * 128 + i] = use_q1 ? q01 : q00;
            sm.sx[1 * 128 + i] = use_q1 ? q11 : q10;
            sm.sx[2 * 128 + i] = use_q1 ? q21 : q20;
            sm.sx[3 * 128 + i] = use_q1 ? q31 : q30;
        }
        __syncthreads();
        uint4 w_nxt{};
        if (pass + 1 < 8) w_nxt = wp_base[size_t((pass + 1) * 4) * 256u];
        const uint32_t* xp = sm.sx + k_sub * 32 + k4;
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp[off],           acc0); acc0 = __dp4a(hi, xp[off + 4],       acc0);
            acc1 = __dp4a(lo, xp[128 + off],     acc1); acc1 = __dp4a(hi, xp[128 + off + 4], acc1);
            acc2 = __dp4a(lo, xp[256 + off],     acc2); acc2 = __dp4a(hi, xp[256 + off + 4], acc2);
            acc3 = __dp4a(lo, xp[384 + off],     acc3); acc3 = __dp4a(hi, xp[384 + off + 4], acc3);
        };
        step_w(w_cur.x, 0);
        step_w(w_cur.y, 8);
        step_w(w_cur.z, 16);
        step_w(w_cur.w, 24);
        w_cur = w_nxt;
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
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[ldo * 1u + size_t(row)] = float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
            if (2 < rows) {
                const uint32_t tot2 = acc2 + sm.sp.sp2[col] + sm.sp.sp2[32 + col] + sm.sp.sp2[64 + col];
                y[ldo * 2u + size_t(row)] = float(int32_t(tot2 - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            }
            if (3 < rows) {
                const uint32_t tot3 = acc3 + sm.sp.sp3[col] + sm.sp.sp3[32 + col] + sm.sp.sp3[64 + col];
                y[ldo * 3u + size_t(row)] = float(int32_t(tot3 - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
            }
        }
    }
}

// Wave M10-S4C verdict: 2x MTT S80 A/B showed S4C=0 slightly faster than S4C=1
// (b4_mix 131.09 vs 130.94, b8_mix 172.69 vs 172.15) due to 2x L2=0 FP32 input read.
// Default OFF; explicit =1 opt-in for A/B testing.
static inline bool imma_musa_wo_r4_sk4_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_WO_R4_SK4");
        return v && v[0] == '1';
    }();
    return on;
}

static inline bool imma_launch_u4_f32_4096_r4_sk4(const uint4* w_u4, const float* w_sc,
                                                  const uint32_t* w_su, const float* x,
                                                  float* y, int n_pad, int logical_n_out,
                                                  int rows, float out_scale, cudaStream_t st) {
    if (!imma_musa_wo_r4_sk4_enabled() || (n_pad & 63) != 0 || n_pad < 1024) return false;
    imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>(
        w_u4, w_sc, w_su, x, y, logical_n_out, rows, out_scale);
    return true;
}

// Wave M10-Q3: 64x512T SK4 (r1/r2) & 32x512T SK2 (r4) Inline GDN per-head inv_rms scaling + U4 Decode (K=4096).
// Pairs with leap_q4_gdn_fp16_splitv_scaled_musa_kernel: reads pre-scaled `x_scaled = o * o_norm * gate(z)`
// and compact 512 B/row `ss[rows, 32, 4]`, applies scalar `inv_rms = rsqrtf(((s.x+s.y)+(s.z+s.w))*(1/128)+eps)`
// in quant_row (0 redundant z/o_norm/expf, 0 extra SMEM = 2,048 B, 0 LMEM, 0 atomic, 0 extra K-loop VGPR!).
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                      const float* __restrict__ w_scales,
                                                      const uint32_t* __restrict__ w_sums,
                                                      const float* __restrict__ x,
                                                      const float* __restrict__ ss,
                                                      float* __restrict__ y,
                                                      int logical_n_out, float out_scale, float eps) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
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

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* ss4 = reinterpret_cast<const float4*>(ss);
    const int h0 = tid >> 5;
    const float4 s0 = ss4[h0];
    const float inv0 = rsqrtf(((s0.x + s0.y) + (s0.z + s0.w)) * (1.0f / 128.0f) + eps);
    const float4 s1 = ss4[16 + h0];
    const float inv1 = rsqrtf(((s1.x + s1.y) + (s1.z + s1.w)) * (1.0f / 128.0f) + eps);
    const float4 r0 = x4[tid];
    const float4 r1 = x4[512 + tid];
    const float4 v0 = {r0.x * inv0, r0.y * inv0, r0.z * inv0, r0.w * inv0};
    const float4 v1 = {r1.x * inv1, r1.y * inv1, r1.z * inv1, r1.w * inv1};
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
    __syncthreads();
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    uint32_t q0 = 0x80808080u;
    uint32_t q1 = 0x80808080u;
    if (row_amax > 0.0f) {
        q0 = u4_pack4_u8(v0, inv, lsum);
        q1 = u4_pack4_u8(v1, inv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, sm.s_wsum);
    __syncthreads();

    const uint4* wp0 = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub * 4) * 256u + size_t(lane256);
    const uint4* wp1 = wp0 + 16u * 256u;
    unsigned int acc = 0u;

    sm.sx[tid] = q0;
    __syncthreads();
    uint4 w_cur = wp0[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 w_nxt = (kt + 1 < 4) ? wp0[size_t(kt + 1) * 256u] : wp1[0];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    __syncthreads();
    sm.sx[tid] = q1;
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 4) w_nxt = wp1[size_t(kt + 1) * 256u];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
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
            const int32_t sdot = int32_t(tot - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                      const float* __restrict__ w_scales,
                                                      const uint32_t* __restrict__ w_sums,
                                                      const float* __restrict__ x,
                                                      const float* __restrict__ ss,
                                                      float* __restrict__ y,
                                                      int logical_n_out, int rows, float out_scale, float eps) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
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
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4* ss4 = reinterpret_cast<const float4*>(ss + size_t(r_src) * 128u);
        const int h0 = tid >> 5;
        const float4 s0 = ss4[h0];
        const float inv0 = rsqrtf(((s0.x + s0.y) + (s0.z + s0.w)) * (1.0f / 128.0f) + eps);
        const float4 s1 = ss4[16 + h0];
        const float inv1 = rsqrtf(((s1.x + s1.y) + (s1.z + s1.w)) * (1.0f / 128.0f) + eps);
        const float4 r0 = x4[tid];
        const float4 r1 = x4[512 + tid];
        const float4 v0 = {r0.x * inv0, r0.y * inv0, r0.z * inv0, r0.w * inv0};
        const float4 v1 = {r1.x * inv1, r1.y * inv1, r1.z * inv1, r1.w * inv1};
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 2) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads();
        if ((tid >> 8) == (pass & 1)) {
            const int idx = tid & 255;
            sm.sx[idx] = (pass >= 2) ? q01 : q00;
            sm.sx[256 + idx] = (pass >= 2) ? q11 : q10;
        }
        __syncthreads();
        const uint4* wp_p = wp_base + size_t(pass * 8 + k_sub * 2) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp_p[256u];
            else if (pass + 1 < 4) w_nxt = wp_base[size_t((pass + 1) * 8 + k_sub * 2) * 256u];
            const int ko = (k_sub * 2 + kt) * 32 + k4;
            const uint32_t* xp = sm.sx + ko;
            auto step_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp[off],           acc0);
                acc0 = __dp4a(hi, xp[off + 4],       acc0);
                acc1 = __dp4a(lo, xp[256 + off],     acc1);
                acc1 = __dp4a(hi, xp[256 + off + 4], acc1);
            };
            step_w(w_cur.x, 0);
            step_w(w_cur.y, 8);
            step_w(w_cur.z, 16);
            step_w(w_cur.w, 24);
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
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[size_t(logical_n_out) + size_t(row)] =
                    float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                      const float* __restrict__ w_scales,
                                                      const uint32_t* __restrict__ w_sums,
                                                      const float* __restrict__ x,
                                                      const float* __restrict__ ss,
                                                      float* __restrict__ y,
                                                      int logical_n_out, int rows, float out_scale, float eps) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[64];
            unsigned int sp1[64];
            unsigned int sp2[64];
            unsigned int sp3[64];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    uint32_t q20 = 0x80808080u, q21 = 0x80808080u;
    uint32_t q30 = 0x80808080u, q31 = 0x80808080u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4* ss4 = reinterpret_cast<const float4*>(ss + size_t(r_src) * 128u);
        const int h0 = tid >> 5;
        const float4 s0 = ss4[h0];
        const float inv0 = rsqrtf(((s0.x + s0.y) + (s0.z + s0.w)) * (1.0f / 128.0f) + eps);
        const float4 s1 = ss4[16 + h0];
        const float inv1 = rsqrtf(((s1.x + s1.y) + (s1.z + s1.w)) * (1.0f / 128.0f) + eps);
        const float4 r0 = x4[tid];
        const float4 r1 = x4[512 + tid];
        const float4 v0 = {r0.x * inv0, r0.y * inv0, r0.z * inv0, r0.w * inv0};
        const float4 v1 = {r1.x * inv1, r1.y * inv1, r1.z * inv1, r1.w * inv1};
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* w_base = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 2) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    auto dp_row = [&](const uint32_t* xp, uint32_t l0, uint32_t h0, uint32_t l1, uint32_t h1,
                      uint32_t l2, uint32_t h2, uint32_t l3, uint32_t h3, unsigned int a) -> unsigned int {
        a = __dp4a(l0, xp[0],  a); a = __dp4a(h0, xp[4],  a);
        a = __dp4a(l1, xp[8],  a); a = __dp4a(h1, xp[12], a);
        a = __dp4a(l2, xp[16], a); a = __dp4a(h2, xp[20], a);
        a = __dp4a(l3, xp[24], a); a = __dp4a(h3, xp[28], a);
        return a;
    };

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        const int want_q = pass & 3;
        const bool use_q1 = (pass >= 4);
        if ((tid >> 7) == want_q) {
            const int i = tid & 127;
            sm.sx[0 * 128 + i] = use_q1 ? q01 : q00;
            sm.sx[1 * 128 + i] = use_q1 ? q11 : q10;
            sm.sx[2 * 128 + i] = use_q1 ? q21 : q20;
            sm.sx[3 * 128 + i] = use_q1 ? q31 : q30;
        }
        __syncthreads();
        const uint4* wp = w_base + size_t(pass * 4) * 256u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
            const int ko = (half * 2 + kt) * 32 + k4;
            acc0 = dp_row(sm.sx + 0 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc0);
            acc1 = dp_row(sm.sx + 1 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc1);
            acc2 = dp_row(sm.sx + 2 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc2);
            acc3 = dp_row(sm.sx + 3 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc3);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    __syncthreads();
    if (half == 1 && k4 == 0) {
        const int c = l256 >> 2;
        sm.sp.sp0[c] = acc0; sm.sp.sp1[c] = acc1; sm.sp.sp2[c] = acc2; sm.sp.sp3[c] = acc3;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) y[ldo * 1u + size_t(row)] = float(int32_t((acc1 + sm.sp.sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            if (2 < rows) y[ldo * 2u + size_t(row)] = float(int32_t((acc2 + sm.sp.sp2[col]) - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            if (3 < rows) y[ldo * 3u + size_t(row)] = float(int32_t((acc3 + sm.sp.sp3[col]) - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
        }
    }
}

// Wave M3 (O-09e): 64x512T Split-K=4 Inline mulsig (K=4096) U4 Decode for QSA attn_output
// Two-pass sx[512] union cuts static SMEM from 4,608 B -> 2,048 B (<= 3 KiB S80 cliff -> full 64 CTAs / 2.00 waves!),
// keeping a single full-row row_amax/xsc, 0 extra GDDR6 reads, 0 extra expf, 0 atomicAdd, 0 B LMEM, 0-ULP bit-identical!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, float out_scale) {
    // 16 heads x 256 dim = 4096. 512 threads = 16 warps (1 warp per head, 2x float4 per lane).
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
    const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
    __syncthreads();
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    uint32_t q0 = 0x80808080u;
    uint32_t q1 = 0x80808080u;
    if (row_amax > 0.0f) {
        q0 = u4_pack4_u8(y0, inv, lsum);
        q1 = u4_pack4_u8(y1, inv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, sm.s_wsum);
    __syncthreads();

    const uint4* wp0 = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub * 4) * 256u + size_t(lane256);
    const uint4* wp1 = wp0 + 16u * 256u;
    unsigned int acc = 0u;

    // Pass 0: heads [0..7] -> elements [0..2047] (tiles 0..15) in sm.sx[0..511] (2,048 B)
    if (head < 8) {
        sm.sx[head * 64 + lane] = q0;
        sm.sx[head * 64 + 32 + lane] = q1;
    }
    __syncthreads();
    uint4 w_cur = wp0[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 w_nxt = (kt + 1 < 4) ? wp0[size_t(kt + 1) * 256u] : wp1[0];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    // Pass 1: heads [8..15] -> elements [2048..4095] (tiles 16..31) reusing sm.sx[0..511]
    __syncthreads();
    if (head >= 8) {
        sm.sx[(head - 8) * 64 + lane] = q0;
        sm.sx[(head - 8) * 64 + 32 + lane] = q1;
    }
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 4) w_nxt = wp1[size_t(kt + 1) * 256u];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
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
            const int32_t sdot = int32_t(tot - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

// Wave M5-A2 + Wave M10-P1: 64x512T Split-K=4 Four-Pass sx[2*256] union (matching Wave L4A r1 concurrency!):
//   - Doubles active threads 32x512T (1 CTA/MP) -> 64x512T (2.00 full waves / 32 warps/MP on 32-MP S80)
//   - Keeps static SMEM strictly 2,048 B (ELF ~2,580 B <= 3 KiB 4-Cluster cliff, sp0[96]+sp1[96]=768 B in union)
//   - Replaces 8-VGPR l0..h3 mask hoarding & dual xp0/xp1 pointers with in-place nibble unpack & single xp ptr
//   - 0 extra GDDR6 reads, 0 extra expf, 0 B LMEM, 0 atomicAdd, cross-pass 2-deep prefetch, 0-ULP bit-identical!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel(const uint4* __restrict__ w_u4,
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
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(y0, inv, lsum);
            oq1 = u4_pack4_u8(y1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 2) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads(); // Convergent WAR barrier before overwriting sm.sx!
        if ((head >> 2) == pass) {
            const int hloc = head & 3;
            sm.sx[0 * 256 + hloc * 64 + lane] = q00;
            sm.sx[0 * 256 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 256 + hloc * 64 + lane] = q10;
            sm.sx[1 * 256 + hloc * 64 + 32 + lane] = q11;
        }
        __syncthreads();
        const uint4* wp_p = wp_base + size_t(pass * 8 + k_sub * 2) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp_p[256u];
            else if (pass + 1 < 4) w_nxt = wp_base[size_t((pass + 1) * 8 + k_sub * 2) * 256u];
            const int ko = (k_sub * 2 + kt) * 32 + k4;
            const uint32_t* xp = sm.sx + ko;
            auto step_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp[off],           acc0);
                acc0 = __dp4a(hi, xp[off + 4],       acc0);
                acc1 = __dp4a(lo, xp[256 + off],     acc1);
                acc1 = __dp4a(hi, xp[256 + off + 4], acc1);
            };
            step_w(w_cur.x, 0);
            step_w(w_cur.y, 8);
            step_w(w_cur.z, 16);
            step_w(w_cur.w, 24);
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
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[size_t(logical_n_out) + size_t(row)] =
                    float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
        }
    }
}

// Wave M3 (O-09e): Four-pass sx[4*256] union cuts mulsig r4 static SMEM from 17,536 B -> 4,096 B (5-6x S80 concurrency!),
// Wave M10-A4: 8-Pass sx[512] (2,048 B -> ~2,580 B ELF <= 3,072 B S80 4-Cluster cliff!),
// keeping 0 extra GDDR6 reads, 0 extra expf, 0 B LMEM, 0 atomicAdd, 2-deep prefetch, 0-ULP bit-identical math!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[64];
            unsigned int sp1[64];
            unsigned int sp2[64];
            unsigned int sp3[64];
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
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(y0, inv, lsum);
            oq1 = u4_pack4_u8(y1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* w_base = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 2) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    auto dp_row = [&](const uint32_t* xp, uint32_t l0, uint32_t h0, uint32_t l1, uint32_t h1,
                      uint32_t l2, uint32_t h2, uint32_t l3, uint32_t h3, unsigned int a) -> unsigned int {
        a = __dp4a(l0, xp[0],  a); a = __dp4a(h0, xp[4],  a);
        a = __dp4a(l1, xp[8],  a); a = __dp4a(h1, xp[12], a);
        a = __dp4a(l2, xp[16], a); a = __dp4a(h2, xp[20], a);
        a = __dp4a(l3, xp[24], a); a = __dp4a(h3, xp[28], a);
        return a;
    };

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
        const uint4* wp = w_base + size_t(pass * 4) * 256u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
            const int ko = (half * 2 + kt) * 32 + k4;
            acc0 = dp_row(sm.sx + 0 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc0);
            acc1 = dp_row(sm.sx + 1 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc1);
            acc2 = dp_row(sm.sx + 2 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc2);
            acc3 = dp_row(sm.sx + 3 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc3);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    __syncthreads();
    if (half == 1 && k4 == 0) {
        const int c = l256 >> 2;
        sm.sp.sp0[c] = acc0; sm.sp.sp1[c] = acc1; sm.sp.sp2[c] = acc2; sm.sp.sp3[c] = acc3;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) y[ldo * 1u + size_t(row)] = float(int32_t((acc1 + sm.sp.sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            if (2 < rows) y[ldo * 2u + size_t(row)] = float(int32_t((acc2 + sm.sp.sp2[col]) - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            if (3 < rows) y[ldo * 3u + size_t(row)] = float(int32_t((acc3 + sm.sp.sp3[col]) - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
        }
    }
}

// Wave M10-T3b: 64x512T SK4 (32-row/CTA, 2.00 full waves on 10L Full-Attn wo n_pad=2048)
// 8-Pass sx[512] union (2,048 B -> ~2,580 B ELF <= 3,072 B cliff, 0 LMEM, 0 atomic, 0 mask hoarding).
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel(const uint4* __restrict__ w_u4,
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
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(y0, inv, lsum);
            oq1 = u4_pack4_u8(y1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub) * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp_base[0];

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        if ((head >> 1) == pass) {
            const int hloc = head & 1;
            sm.sx[0 * 128 + hloc * 64 + lane]      = q00;
            sm.sx[0 * 128 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 128 + hloc * 64 + lane]      = q10;
            sm.sx[1 * 128 + hloc * 64 + 32 + lane] = q11;
            sm.sx[2 * 128 + hloc * 64 + lane]      = q20;
            sm.sx[2 * 128 + hloc * 64 + 32 + lane] = q21;
            sm.sx[3 * 128 + hloc * 64 + lane]      = q30;
            sm.sx[3 * 128 + hloc * 64 + 32 + lane] = q31;
        }
        __syncthreads();
        uint4 w_nxt{};
        if (pass + 1 < 8) w_nxt = wp_base[size_t((pass + 1) * 4) * 256u];
        const uint32_t* xp = sm.sx + k_sub * 32 + k4;
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp[off],           acc0); acc0 = __dp4a(hi, xp[off + 4],       acc0);
            acc1 = __dp4a(lo, xp[128 + off],     acc1); acc1 = __dp4a(hi, xp[128 + off + 4], acc1);
            acc2 = __dp4a(lo, xp[256 + off],     acc2); acc2 = __dp4a(hi, xp[256 + off + 4], acc2);
            acc3 = __dp4a(lo, xp[384 + off],     acc3); acc3 = __dp4a(hi, xp[384 + off + 4], acc3);
        };
        step_w(w_cur.x, 0);
        step_w(w_cur.y, 8);
        step_w(w_cur.z, 16);
        step_w(w_cur.w, 24);
        w_cur = w_nxt;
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
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[ldo * 1u + size_t(row)] = float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
            if (2 < rows) {
                const uint32_t tot2 = acc2 + sm.sp.sp2[col] + sm.sp.sp2[32 + col] + sm.sp.sp2[64 + col];
                y[ldo * 2u + size_t(row)] = float(int32_t(tot2 - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            }
            if (3 < rows) {
                const uint32_t tot3 = acc3 + sm.sp.sp3[col] + sm.sp.sp3[32 + col] + sm.sp.sp3[64 + col];
                y[ldo * 3u + size_t(row)] = float(int32_t(tot3 - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
            }
        }
    }
}

static inline bool imma_launch_u4_mulsig_4096_r4_sk4(const uint4* w_u4, const float* w_sc,
                                                     const uint32_t* w_su, const float* att,
                                                     const float* qg, float* y, int n_pad,
                                                     int logical_n_out, int rows, float out_scale,
                                                     cudaStream_t st) {
    if (!imma_musa_wo_r4_sk4_enabled() || (n_pad & 63) != 0 || n_pad < 1024) return false;
    imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>(
        w_u4, w_sc, w_su, att, qg, y, logical_n_out, rows, out_scale);
    return true;
}

// Wave F3: Inline 4.5 KiB K=4096 Q8_1 -> SMEM sx[1024] + Full-Width 256T Contig64 U4 Decode
// (30L GDN ssm_out + 10L QSA attn_output -> eliminates ALL 40x fast_quant_compact_u8<true> launches!).
// Uses only 4x uint32_t registers (zero local arrays -> 0 LMEM!).
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_fw256_inline_q81_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ w_sums,
                                            const block_q8_1* __restrict__ xb,
                                            float* __restrict__ y,
                                            int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int k4 = tid & 3;

    __shared__ uint32_t sx[1024];
    __shared__ float s_max[256];
    __shared__ uint32_t s_sum[256];

    // 256 threads x 16 int8s = 4096 elements = 128 block_q8_1s (each 36B: 4B ds + 32B qs -> 4B aligned!).
    const block_q8_1& blk = xb[tid >> 1];
    const float d = __half2float(__low2half(blk.ds));
    const int8_t* qp = blk.qs + ((tid & 1) << 4);
    const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);
    const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);
    const uint32_t q2 = *reinterpret_cast<const uint32_t*>(qp + 8);
    const uint32_t q3 = *reinterpret_cast<const uint32_t*>(qp + 12);

    auto word_max_abs = [](uint32_t w) -> int {
        int a0 = abs(int(int8_t(w & 0xFFu)));
        int a1 = abs(int(int8_t((w >> 8) & 0xFFu)));
        int a2 = abs(int(int8_t((w >> 16) & 0xFFu)));
        int a3 = abs(int(int8_t((w >> 24) & 0xFFu)));
        return max(max(a0, a1), max(a2, a3));
    };
    const int imax = max(max(word_max_abs(q0), word_max_abs(q1)),
                         max(word_max_abs(q2), word_max_abs(q3)));
    s_max[tid] = float(imax) * fabsf(d);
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

    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float ratio = (row_amax > 0.0f) ? (d * (127.0f / row_amax)) : 0.0f;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        auto requant4 = [&](uint32_t w) -> uint32_t {
            const uint32_t u0 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t(w & 0xFFu)) * ratio))) + 128);
            const uint32_t u1 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 8) & 0xFFu)) * ratio))) + 128);
            const uint32_t u2 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 16) & 0xFFu)) * ratio))) + 128);
            const uint32_t u3 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 24) & 0xFFu)) * ratio))) + 128);
            lsum += u0 + u1 + u2 + u3;
            return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        };
        sx[tid * 4 + 0] = requant4(q0);
        sx[tid * 4 + 1] = requant4(q1);
        sx[tid * 4 + 2] = requant4(q2);
        sx[tid * 4 + 3] = requant4(q3);
    } else {
        sx[tid * 4 + 0] = 0x80808080u;
        sx[tid * 4 + 1] = 0x80808080u;
        sx[tid * 4 + 2] = 0x80808080u;
        sx[tid * 4 + 3] = 0x80808080u;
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
    uint32_t xsu = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) xsu += s_sum[i];

    constexpr int k128 = 32; // 4096 / 128
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc = 0u;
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

    __shared__ unsigned int sred[256];
    sred[tid] = acc;
    __syncthreads();
    if (tid < 64) {
        const int row = b64 * 64 + tid;
        if (row < logical_n_out) {
            const uint32_t dot_u = sred[tid * 4 + 0] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
            const int32_t sdot = int32_t(dot_u - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

// Wave F5: Multi-Row (R in {2, 4}) Inline 4.5 KiB/row K=4096 Q8_1 -> SMEM sx[R*1024] + Full-Width 256T U4 Decode
// Eliminates all 40x fast_quant_compact_u8<true> launches AND doubles bandwidth on B=4/B=8 ssm_out + attn_output!
template <int R>
__global__ void __launch_bounds__(256, R == 2 ? 3 : 2)
imma_u4_c64_fw256_inline_q81_4096_rN_kernel(const uint4* __restrict__ w_u4,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ w_sums,
                                            const block_q8_1* __restrict__ xb,
                                            float* __restrict__ y,
                                            int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int k4 = tid & 3;

    __shared__ uint32_t sx[R * 1024]; // R=2 -> 8 KiB, R=4 -> 16 KiB; reused as sred[R*256] after K-loop!
    __shared__ float s_max[256];
    __shared__ uint32_t s_sum[256];

    auto word_max_abs = [](uint32_t w) -> int {
        int a0 = abs(int(int8_t(w & 0xFFu)));
        int a1 = abs(int(int8_t((w >> 8) & 0xFFu)));
        int a2 = abs(int(int8_t((w >> 16) & 0xFFu)));
        int a3 = abs(int(int8_t((w >> 24) & 0xFFu)));
        return max(max(a0, a1), max(a2, a3));
    };

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;

    auto quant_row_q81 = [&](int r_slot, float& out_sc, uint32_t& out_su) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const block_q8_1& blk = xb[size_t(r_src) * 128u + size_t(tid >> 1)];
        const float d = __half2float(__low2half(blk.ds));
        const int8_t* qp = blk.qs + ((tid & 1) << 4);
        const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);
        const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);
        const uint32_t q2 = *reinterpret_cast<const uint32_t*>(qp + 8);
        const uint32_t q3 = *reinterpret_cast<const uint32_t*>(qp + 12);

        const int imax = max(max(word_max_abs(q0), word_max_abs(q1)),
                             max(word_max_abs(q2), word_max_abs(q3)));
        s_max[tid] = float(imax) * fabsf(d);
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

        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float ratio = (row_amax > 0.0f) ? (d * (127.0f / row_amax)) : 0.0f;
        uint32_t* dst = sx + r_slot * 1024;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            auto requant4 = [&](uint32_t w) -> uint32_t {
                const uint32_t u0 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t(w & 0xFFu)) * ratio))) + 128);
                const uint32_t u1 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 8) & 0xFFu)) * ratio))) + 128);
                const uint32_t u2 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 16) & 0xFFu)) * ratio))) + 128);
                const uint32_t u3 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 24) & 0xFFu)) * ratio))) + 128);
                lsum += u0 + u1 + u2 + u3;
                return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
            };
            dst[tid * 4 + 0] = requant4(q0);
            dst[tid * 4 + 1] = requant4(q1);
            dst[tid * 4 + 2] = requant4(q2);
            dst[tid * 4 + 3] = requant4(q3);
        } else {
            dst[tid * 4 + 0] = 0x80808080u;
            dst[tid * 4 + 1] = 0x80808080u;
            dst[tid * 4 + 2] = 0x80808080u;
            dst[tid * 4 + 3] = 0x80808080u;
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
        uint32_t tot = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_sum[i];
        out_su = tot;
        __syncthreads();
    };

    quant_row_q81(0, xsc0, xsu0);
    quant_row_q81(1, xsc1, xsu1);
    if constexpr (R == 4) {
        quant_row_q81(2, xsc2, xsu2);
        quant_row_q81(3, xsc3, xsu3);
    }

    constexpr int k128 = 32; // 4096 / 128
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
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

        const uint32_t* xp1 = sx + 1024 + ko;
        acc1 = __dp4a(l0, xp1[0],  acc1); acc1 = __dp4a(h0, xp1[4],  acc1);
        acc1 = __dp4a(l1, xp1[8],  acc1); acc1 = __dp4a(h1, xp1[12], acc1);
        acc1 = __dp4a(l2, xp1[16], acc1); acc1 = __dp4a(h2, xp1[20], acc1);
        acc1 = __dp4a(l3, xp1[24], acc1); acc1 = __dp4a(h3, xp1[28], acc1);

        if constexpr (R == 4) {
            const uint32_t* xp2 = sx + 2048 + ko;
            acc2 = __dp4a(l0, xp2[0],  acc2); acc2 = __dp4a(h0, xp2[4],  acc2);
            acc2 = __dp4a(l1, xp2[8],  acc2); acc2 = __dp4a(h1, xp2[12], acc2);
            acc2 = __dp4a(l2, xp2[16], acc2); acc2 = __dp4a(h2, xp2[20], acc2);
            acc2 = __dp4a(l3, xp2[24], acc2); acc2 = __dp4a(h3, xp2[28], acc2);

            const uint32_t* xp3 = sx + 3072 + ko;
            acc3 = __dp4a(l0, xp3[0],  acc3); acc3 = __dp4a(h0, xp3[4],  acc3);
            acc3 = __dp4a(l1, xp3[8],  acc3); acc3 = __dp4a(h1, xp3[12], acc3);
            acc3 = __dp4a(l2, xp3[16], acc3); acc3 = __dp4a(h2, xp3[20], acc3);
            acc3 = __dp4a(l3, xp3[24], acc3); acc3 = __dp4a(h3, xp3[28], acc3);
        }
        w_cur = w_nxt;
    }

    __syncthreads();
    sx[tid] = acc0;
    sx[256 + tid] = acc1;
    if constexpr (R == 4) {
        sx[512 + tid] = acc2;
        sx[768 + tid] = acc3;
    }
    __syncthreads();
    if (tid < 64) {
        const int row = b64 * 64 + tid;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);

            const uint32_t d0 = sx[tid * 4 + 0] + sx[tid * 4 + 1] + sx[tid * 4 + 2] + sx[tid * 4 + 3];
            y[row] = float(int32_t(d0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t d1 = sx[256 + tid * 4 + 0] + sx[256 + tid * 4 + 1] +
                                    sx[256 + tid * 4 + 2] + sx[256 + tid * 4 + 3];
                y[ldo + size_t(row)] = float(int32_t(d1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
            if constexpr (R == 4) {
                if (2 < rows) {
                    const uint32_t d2 = sx[512 + tid * 4 + 0] + sx[512 + tid * 4 + 1] +
                                        sx[512 + tid * 4 + 2] + sx[512 + tid * 4 + 3];
                    y[ldo * 2u + size_t(row)] = float(int32_t(d2 - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
                }
                if (3 < rows) {
                    const uint32_t d3 = sx[768 + tid * 4 + 0] + sx[768 + tid * 4 + 1] +
                                        sx[768 + tid * 4 + 2] + sx[768 + tid * 4 + 3];
                    y[ldo * 3u + size_t(row)] = float(int32_t(d3 - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
                }
            }
        }
    }
}

// Wave F2: Full-Width 128T U4 Shared Expert Gate + Up + SwiGLU for rows == 1 (16 CTAs x 128T, 100% lane util!)
__global__ void __launch_bounds__(128, 8)
imma_u4_shared_gu_swiglu_fw128_r1_kernel(const uint4* __restrict__ wg_u4,
                                         const float* __restrict__ wg_scales,
                                         const uint32_t* __restrict__ wg_sums,
                                         const uint4* __restrict__ wu_u4,
                                         const float* __restrict__ wu_scales,
                                         const uint32_t* __restrict__ wu_sums,
                                         const uint32_t* __restrict__ x_u32,
                                         const float* __restrict__ x_scales,
                                         const uint32_t* __restrict__ x_sums,
                                         float* __restrict__ h_buf,
                                         int n_in, int /*n_ff*/,
                                         float clamp_limit, float gate_scale, float up_scale) {
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + int(threadIdx.x);
    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;

    __shared__ uint32_t sx[1024];
    for (int i = tid; i < k_u32; i += 128) sx[i] = x_u32[i];
    __syncthreads();

    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    unsigned int ag = 0u, au = 0u;
    uint4 g_cur = wg_u4[w_base], u_cur = wu_u4[w_base];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 g_nxt, u_nxt;
        if (kt + 1 < k128) {
            const size_t nw = w_base + size_t(kt + 1) * 256u;
            g_nxt = wg_u4[nw]; u_nxt = wu_u4[nw];
        }
        const uint32_t* xp = sx + kt * 32 + k4;
        const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
        const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
        ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, x0, ag); ag = __dp4a((g_cur.x >> 4) & 0x0F0F0F0Fu, x1, ag);
        ag = __dp4a(g_cur.y & 0x0F0F0F0Fu, x2, ag); ag = __dp4a((g_cur.y >> 4) & 0x0F0F0F0Fu, x3, ag);
        ag = __dp4a(g_cur.z & 0x0F0F0F0Fu, x4, ag); ag = __dp4a((g_cur.z >> 4) & 0x0F0F0F0Fu, x5, ag);
        ag = __dp4a(g_cur.w & 0x0F0F0F0Fu, x6, ag); ag = __dp4a((g_cur.w >> 4) & 0x0F0F0F0Fu, x7, ag);
        au = __dp4a(u_cur.x & 0x0F0F0F0Fu, x0, au); au = __dp4a((u_cur.x >> 4) & 0x0F0F0F0Fu, x1, au);
        au = __dp4a(u_cur.y & 0x0F0F0F0Fu, x2, au); au = __dp4a((u_cur.y >> 4) & 0x0F0F0F0Fu, x3, au);
        au = __dp4a(u_cur.z & 0x0F0F0F0Fu, x4, au); au = __dp4a((u_cur.z >> 4) & 0x0F0F0F0Fu, x5, au);
        au = __dp4a(u_cur.w & 0x0F0F0F0Fu, x6, au); au = __dp4a((u_cur.w >> 4) & 0x0F0F0F0Fu, x7, au);
        g_cur = g_nxt; u_cur = u_nxt;
    }

    __shared__ unsigned int sg[128], su[128];
    sg[tid] = ag; su[tid] = au;
    __syncthreads();
    if (tid < 32) {
        const int row = b32 * 32 + tid;
        const uint32_t dg = sg[tid * 4] + sg[tid * 4 + 1] + sg[tid * 4 + 2] + sg[tid * 4 + 3];
        const uint32_t du = su[tid * 4] + su[tid * 4 + 1] + su[tid * 4 + 2] + su[tid * 4 + 3];
        const uint32_t bias_k = uint32_t(n_in) << 10;
        const uint32_t xsu = x_sums[0];
        const float xs = x_scales[0];
        const int32_t sg_i = int32_t(dg - (wg_sums[row] << 7) - (xsu << 3) + bias_k);
        const int32_t su_i = int32_t(du - (wu_sums[row] << 7) - (xsu << 3) + bias_k);
        float gv = float(sg_i) * (wg_scales[row] * gate_scale * xs);
        float uv = float(su_i) * (wu_scales[row] * up_scale * xs);
        if (clamp_limit > 0.0f) {
            gv = fminf(gv, clamp_limit);
            uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
        }
        h_buf[row] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

// ============================================================================
// 4. Wave F/F2 MoE Decode Kernels (Full-Width 128T Contig64 + Inline 2 KiB h_buf quant)
// ============================================================================

// 1 wave (128 threads) per 16-row sub-tile x assignment (a): ZERO SMEM, compact h_u32!
__global__ void __launch_bounds__(128)
imma_u4_moe_decode_down_compact_kernel(const void* const* __restrict__ d_slots_layer,
                                       const int32_t* __restrict__ d_ids,
                                       const uint32_t* __restrict__ h_u32,
                                       const float* __restrict__ h_scales,
                                       const uint32_t* __restrict__ h_sums,
                                       float* __restrict__ d_buf,
                                       size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                       int n_ff, int n_embd) {
    const int sub_global = int(blockIdx.x); // 0 .. n_embd/16 - 1
    const int b64 = sub_global >> 2;
    const int sub = sub_global & 3;
    const int a = int(blockIdx.y); // 0 .. rr - 1
    const int eid = d_ids[a];
    if (eid < 0) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;

    const int lane = int(threadIdx.x);

    const uint8_t* d_ptr = exp_base + down_off;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + d_scales_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + d_wsums_off);

    const int k128 = n_ff >> 7;
    const int k_u32 = n_ff >> 2;
    const size_t w_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane);
    const uint32_t* h_row = h_u32 + size_t(a) * size_t(k_u32);

    int32_t acc = 0;

    uint4 wd;
    uint4 b0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    uint4 b1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    if (lane < 64) wd = wd_u4[w_base];
    if (lane < 4) {
        b0 = make_uint4(h_row[lane + 0], h_row[lane + 4], h_row[lane + 8], h_row[lane + 12]);
        b1 = make_uint4(h_row[lane + 16], h_row[lane + 20], h_row[lane + 24], h_row[lane + 28]);
    }

    for (int kt = 0; kt < k128; ++kt) {
        uint4 nwd;
        uint4 nb0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        uint4 nb1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (kt + 1 < k128) {
            if (lane < 64) nwd = wd_u4[w_base + size_t(kt + 1) * 256u];
            if (lane < 4) {
                const uint32_t* nh = h_row + size_t(kt + 1) * 32u + size_t(lane);
                nb0 = make_uint4(nh[0], nh[4], nh[8], nh[12]);
                nb1 = make_uint4(nh[16], nh[20], nh[24], nh[28]);
            }
        }

        imma_u8_m16n8k16(wd.x & 0x0F0F0F0Fu, b0.x, acc); imma_u8_m16n8k16((wd.x >> 4) & 0x0F0F0F0Fu, b0.y, acc);
        imma_u8_m16n8k16(wd.y & 0x0F0F0F0Fu, b0.z, acc); imma_u8_m16n8k16((wd.y >> 4) & 0x0F0F0F0Fu, b0.w, acc);
        imma_u8_m16n8k16(wd.z & 0x0F0F0F0Fu, b1.x, acc); imma_u8_m16n8k16((wd.z >> 4) & 0x0F0F0F0Fu, b1.y, acc);
        imma_u8_m16n8k16(wd.w & 0x0F0F0F0Fu, b1.z, acc); imma_u8_m16n8k16((wd.w >> 4) & 0x0F0F0F0Fu, b1.w, acc);

        wd = nwd; b0 = nb0; b1 = nb1;
    }

    const int r16 = lane >> 3;
    const int col8 = lane & 7;
    const float hs = h_scales[a];
    const uint32_t hsu = h_sums[a];
    const uint32_t bias_k = uint32_t(n_ff) << 10;
    const int row = sub_global * 16 + r16;

    const int32_t sd = int32_t(uint32_t(acc) - (wd_sum[row] << 7) - (hsu << 3) + bias_k);
    const float res = float(sd) * (wd_sc[row] * hs);

    if (col8 == 0) {
        d_buf[size_t(a) * size_t(n_embd) + size_t(row)] = res;
    }
}

// Wave F2/F4: Full-Width 128T Contig64 Routed (+ optional Shared) MoE Gate+Up+SwiGLU!
// When HAS_SHARED=true, blockIdx.y in [rr .. rr + n - 1] computes the Shared Expert into sh_h_buf!
template <bool HAS_SHARED, bool SMEM_X512 = true>
__global__ void __launch_bounds__(128, 8)
imma_u4_moe_decode_gu_fw128_kernel(const void* const* __restrict__ d_slots_layer,
                                   const int32_t* __restrict__ d_ids,
                                   const uint32_t* __restrict__ x_u32,
                                   const float* __restrict__ x_scales,
                                   const uint32_t* __restrict__ x_sums,
                                   float* __restrict__ h_buf,
                                   size_t gate_off, size_t up_off,
                                   size_t gu_scales_off, size_t gu_wsums_off,
                                   int n_embd, int n_ff, int n_used, int rr, float clamp_limit,
                                   const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                   const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                   float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x); // 0 .. n_ff/32 - 1
    const int b64 = b32 >> 1;
    const int a = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (a >= rr);

    int tok = 0;
    const uint8_t* g_ptr = nullptr;
    const uint8_t* u_ptr = nullptr;
    size_t g_sc_off = gu_scales_off, g_su_off = gu_wsums_off;
    size_t u_sc_off = gu_scales_off, u_su_off = gu_wsums_off;
    float g_oscale = 1.0f, u_oscale = 1.0f, cl = clamp_limit;
    float* out_row_ptr = nullptr;

    if (is_sh) {
        tok = a - rr;
        g_ptr = sh_gate_base;
        u_ptr = sh_up_base;
        g_sc_off = sh_g_sc_off; g_su_off = sh_g_su_off;
        u_sc_off = sh_u_sc_off; u_su_off = sh_u_su_off;
        g_oscale = sh_g_scale; u_oscale = sh_u_scale; cl = sh_clamp;
        out_row_ptr = sh_h_buf + size_t(tok) * size_t(n_ff);
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        tok = a / n_used;
        g_ptr = exp_base + gate_off;
        u_ptr = exp_base + up_off;
        out_row_ptr = h_buf + size_t(a) * size_t(n_ff);
    }

    const int tid = int(threadIdx.x);
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k128 = n_embd >> 7;
    const int k_u32 = n_embd >> 2;
    const int k4 = tid & 3;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);

    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    const uint32_t* x_row = x_u32 + size_t(tok) * size_t(k_u32);

    // Wave G2: Cache 2 KiB x_row in SMEM (1 coalesced uint4/thread!) -> cuts 48.17 us -> 35.52 us on L2=0 mp_21!
    __shared__ uint32_t sx[SMEM_X512 ? 512 : 1];
    if constexpr (SMEM_X512) {
        reinterpret_cast<uint4*>(sx)[tid] = reinterpret_cast<const uint4*>(x_row)[tid];
        __syncthreads();
    }
    const uint32_t* x_src = SMEM_X512 ? sx : x_row;

    unsigned int ag = 0u, au = 0u;
    uint4 g_cur = wg_u4[w_base], u_cur = wu_u4[w_base];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 g_nxt, u_nxt;
        if (kt + 1 < k128) {
            const size_t nw = w_base + size_t(kt + 1) * 256u;
            g_nxt = wg_u4[nw]; u_nxt = wu_u4[nw];
        }
        const uint32_t* xp = x_src + size_t(kt) * 32u + size_t(k4);
        const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
        const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
        ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, x0, ag); ag = __dp4a((g_cur.x >> 4) & 0x0F0F0F0Fu, x1, ag);
        ag = __dp4a(g_cur.y & 0x0F0F0F0Fu, x2, ag); ag = __dp4a((g_cur.y >> 4) & 0x0F0F0F0Fu, x3, ag);
        ag = __dp4a(g_cur.z & 0x0F0F0F0Fu, x4, ag); ag = __dp4a((g_cur.z >> 4) & 0x0F0F0F0Fu, x5, ag);
        ag = __dp4a(g_cur.w & 0x0F0F0F0Fu, x6, ag); ag = __dp4a((g_cur.w >> 4) & 0x0F0F0F0Fu, x7, ag);
        au = __dp4a(u_cur.x & 0x0F0F0F0Fu, x0, au); au = __dp4a((u_cur.x >> 4) & 0x0F0F0F0Fu, x1, au);
        au = __dp4a(u_cur.y & 0x0F0F0F0Fu, x2, au); au = __dp4a((u_cur.y >> 4) & 0x0F0F0F0Fu, x3, au);
        au = __dp4a(u_cur.z & 0x0F0F0F0Fu, x4, au); au = __dp4a((u_cur.z >> 4) & 0x0F0F0F0Fu, x5, au);
        au = __dp4a(u_cur.w & 0x0F0F0F0Fu, x6, au); au = __dp4a((u_cur.w >> 4) & 0x0F0F0F0Fu, x7, au);
        g_cur = g_nxt; u_cur = u_nxt;
    }

    __shared__ unsigned int sg[128], su[128];
    sg[tid] = ag; su[tid] = au;
    __syncthreads();
    if (tid < 32) {
        const int row = b32 * 32 + tid;
        const uint32_t dg = sg[tid * 4] + sg[tid * 4 + 1] + sg[tid * 4 + 2] + sg[tid * 4 + 3];
        const uint32_t du = su[tid * 4] + su[tid * 4 + 1] + su[tid * 4 + 2] + su[tid * 4 + 3];
        const uint32_t bias_k = uint32_t(n_embd) << 10;
        const uint32_t xsu = x_sums[tok];
        const float xs = x_scales[tok];
        const int32_t sg_i = int32_t(dg - (wg_sum[row] << 7) - (xsu << 3) + bias_k);
        const int32_t su_i = int32_t(du - (wu_sum[row] << 7) - (xsu << 3) + bias_k);
        float gv = float(sg_i) * (wg_sc[row] * g_oscale * xs);
        float uv = float(su_i) * (wu_sc[row] * u_oscale * xs);
        if (cl > 0.0f) {
            gv = fminf(gv, cl);
            uv = fminf(fmaxf(uv, -cl), cl);
        }
        out_row_ptr[row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

// Wave F2/F4/G2: Inline 2 KiB K=512 h_buf quant (warp-shuffle) + Full-Width 128T Contig64 Routed (+ Shared) MoE Down!
template <bool HAS_SHARED>
__global__ void __launch_bounds__(128, 6)
imma_u4_moe_decode_down_fw128_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                 const int32_t* __restrict__ d_ids,
                                                 const float* __restrict__ h_buf,
                                                 float* __restrict__ d_buf,
                                                 size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                 int n_embd, int rr,
                                                 const uint8_t* __restrict__ sh_down_base,
                                                 size_t sh_d_sc_off, size_t sh_d_su_off,
                                                 const float* __restrict__ sh_h_buf,
                                                 float* __restrict__ sh_out, float sh_d_scale) {
    const int b32 = int(blockIdx.x); // 0 .. n_embd/32 - 1 (64 CTAs x (rr+n)!)
    const int b64 = b32 >> 1;
    const int a = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const uint8_t* d_ptr = nullptr;
    size_t sc_off = d_scales_off, su_off = d_wsums_off;
    const float* h_row_ptr = nullptr;
    float* out_row_ptr = nullptr;
    float d_oscale = 1.0f;

    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        sc_off = sh_d_sc_off; su_off = sh_d_su_off;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
        out_row_ptr = sh_out + size_t(tok) * size_t(n_embd);
        d_oscale = sh_d_scale;
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
        out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
    }

    const int tid = int(threadIdx.x);
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k4 = tid & 3;

    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];

    // 128 threads x 1 float4 = 512 floats (2 KiB)
    const float4 v0 = reinterpret_cast<const float4*>(h_row_ptr)[tid];
    const float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    const float row_amax = u4_block_max_128_shfl(am, s_wmax);
    const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        sh[tid] = u4_pack4_u8(v0, hinv, lsum);
    } else {
        sh[tid] = 0x80808080u;
        lsum = 4u * 128u;
    }
    const uint32_t hsu = u4_block_sum_128_shfl(lsum, s_wsum);

    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
    const uint4* wp = wd_u4 + size_t(b64) * 4u * 256u + size_t(lane_off);

    unsigned int acc = 0u;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 wv = wp[size_t(kt) * 256u];
        const uint32_t* xp = sh + kt * 32 + k4;
        acc = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
    }

    __shared__ unsigned int sred[128];
    sred[tid] = acc;
    __syncthreads();
    if (tid < 32) {
        const int row = b32 * 32 + tid;
        const uint32_t dot_u = sred[tid * 4] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
        const int32_t sd = int32_t(dot_u - (wd_sum[row] << 7) - (hsu << 3) + (512u << 10));
        out_row_ptr[row] = float(sd) * (wd_sc[row] * d_oscale * hsc);
    }
}

// ============================================================================
// 4b. Wave H1a: Fused Inline-Top8 + Split-K=2 256T MoE Gate+Up+SwiGLU (16x(rr+n)x256T)
//     & 8x(rr+n)x512T (256 rows/CTA, 8x fewer h_buf reads) MoE Down!
//     Eliminates ALL 40x standalone 1-CTA musa_route_top8 launches (61.25 -> 33.05 us,
//     -28.20 us/layer = -1.13 ms/tok!) with 4-lane shuffle epilogues and 0 LMEM!
// ============================================================================
template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_256_kernel(const void* const* __restrict__ d_slots_layer,
                                     const float* __restrict__ rl, int n_expert,
                                     int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ h_buf,
                                     size_t gate_off, size_t up_off,
                                     size_t gu_scales_off, size_t gu_wsums_off,
                                     int rr, float clamp_limit,
                                     const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                     const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                     float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    // Requires n_embd == 2048 (k128 == 16), n_ff == 512 (grid.x == 16), n_used == 8.
    const int b32 = int(blockIdx.x); // 0..15 (32 rows/CTA)
    const int a = int(blockIdx.y);   // 0..rr-1 routed, rr..rr+n-1 shared
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);
    const int tok = is_sh ? (a - rr) : (a >> 3);
    const int slot = a & 7;

    __shared__ union {
        struct {
            uint64_t sk[128];
            float s_tv[8];
            float s_e[8];
            int32_t s_ti[8];
        } top8;
        uint32_t sx[512];
        struct {
            unsigned int sp_g[32];
            unsigned int sp_u[32];
        } red;
    } sm;
    __shared__ int32_t s_eid;

    if constexpr (INLINE_TOP8) {
        // Wave M3 (O-09c): Union mutually-exclusive top8 / sx / sp_g,sp_u -> 3,428 B -> 2,052 B <= 3 KiB S80 cliff!
        if (!is_sh) {
            const float* lg = rl + size_t(tok) * size_t(n_expert);
            float v0 = -3.4e38f, v1 = -3.4e38f;
            uint64_t k0 = 0ULL, k1 = 0ULL;
            if (tid < 128) {
                if (tid < n_expert) {
                    v0 = lg[tid];
                    k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
                }
                if (tid + 128 < n_expert) {
                    v1 = lg[tid + 128];
                    k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128));
                }
            }
            auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
            for (int j = 0; j < 8; ++j) {
                if (tid < 128) sm.top8.sk[tid] = mx2(k0, k1);
                __syncthreads();
                if (tid < 32) sm.top8.sk[tid] = mx2(mx2(sm.top8.sk[tid], sm.top8.sk[tid + 32]), mx2(sm.top8.sk[tid + 64], sm.top8.sk[tid + 96]));
                __syncthreads();
                if (tid < 8)  sm.top8.sk[tid] = mx2(mx2(sm.top8.sk[tid], sm.top8.sk[tid + 8]),  mx2(sm.top8.sk[tid + 16], sm.top8.sk[tid + 24]));
                __syncthreads();
                if (tid < 2)  sm.top8.sk[tid] = mx2(mx2(sm.top8.sk[tid], sm.top8.sk[tid + 2]),  mx2(sm.top8.sk[tid + 4],  sm.top8.sk[tid + 6]));
                __syncthreads();
                const uint64_t win = mx2(sm.top8.sk[0], sm.top8.sk[1]);
                const int win_id = 255 - int(win & 0xFFu);
                if (tid == 0) sm.top8.s_ti[j] = win_id;
                if (tid < 128) {
                    if (tid == win_id) { sm.top8.s_tv[j] = v0; k0 = 0ULL; }
                    if (tid + 128 == win_id) { sm.top8.s_tv[j] = v1; k1 = 0ULL; }
                }
                __syncthreads();
            }
            if (b32 == 0 && slot == 0) {
                if (tid < 8) sm.top8.s_e[tid] = __expf(sm.top8.s_tv[tid] - sm.top8.s_tv[0]);
                __syncthreads();
                if (tid < 8) {
                    const float sum = ((sm.top8.s_e[0] + sm.top8.s_e[1]) + (sm.top8.s_e[2] + sm.top8.s_e[3])) +
                                      ((sm.top8.s_e[4] + sm.top8.s_e[5]) + (sm.top8.s_e[6] + sm.top8.s_e[7]));
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    d_ids[size_t(tok) * 8u + size_t(tid)] = sm.top8.s_ti[tid];
                    d_wts[size_t(tok) * 8u + size_t(tid)] = sm.top8.s_e[tid] / denom;
                }
            }
            if (tid == 0) s_eid = sm.top8.s_ti[slot];
            __syncthreads();
        } else {
            __syncthreads();
        }
    } else {
        if (!is_sh && tid == 0) s_eid = d_ids[a];
        __syncthreads();
    }

    // Wave M2 (O-09b): Keep ONLY wg_u4 & wu_u4 live across K-loop; sink ALL 12 epilogue pointers/scalars
    // into `if (half == 0 && k4 == 0)` below to drop VGPRs from 54 -> <=48 (restoring 4 CTA/MP, 0 B LMEM!).
    const uint4* wg_u4 = nullptr;
    const uint4* wu_u4 = nullptr;
    if (is_sh) {
        wg_u4 = reinterpret_cast<const uint4*>(sh_gate_base);
        wu_u4 = reinterpret_cast<const uint4*>(sh_up_base);
    } else {
        if (s_eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);
        if (!exp_base) return;
        wg_u4 = reinterpret_cast<const uint4*>(exp_base + gate_off);
        wu_u4 = reinterpret_cast<const uint4*>(exp_base + up_off);
    }

    // Load sx[512] strictly AFTER top8 completion and uniform !exp_base early exit (zero aliasing, saves 2 KiB on miss).
    uint32_t* const sx = sm.sx;
    const uint32_t* x_row = x_u32 + size_t(tok) * 512u;
    reinterpret_cast<uint2*>(sx)[tid] = reinterpret_cast<const uint2*>(x_row)[tid];
    __syncthreads();

    const int half = tid >> 7; // 0..1 (Split-K=2: 8 tiles each)
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;

    const int kt_beg = half * 8;
    const int kt_end = kt_beg + 8;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off);

    // Wave M1 (O-09): 0-extra-VGPR (-6 VGPR!) Gate/Up ping-pong 2-deep prefetch (regs<=47, 0 B LMEM!).
    // Pre-loads initial `g`, overlaps `wu_u4[o]` with `ag` and next-iter `wg_u4[o+256]` with `au`,
    // avoiding both 8x pinned `x0..x7` VGPRs and a 3rd `uint4` (`g_nxt`) to stay under mp_21 48-reg cliff.
    unsigned int ag = 0u, au = 0u;
    uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];
#pragma unroll 1
    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const size_t o = w_base + size_t(kt) * 256u;
        const uint4 u = wu_u4[o];
        const uint32_t* xp = sx + kt * 32 + k4;
        ag = __dp4a(g.x & 0x0F0F0F0Fu, xp[0],  ag); ag = __dp4a((g.x >> 4) & 0x0F0F0F0Fu, xp[4],  ag);
        ag = __dp4a(g.y & 0x0F0F0F0Fu, xp[8],  ag); ag = __dp4a((g.y >> 4) & 0x0F0F0F0Fu, xp[12], ag);
        ag = __dp4a(g.z & 0x0F0F0F0Fu, xp[16], ag); ag = __dp4a((g.z >> 4) & 0x0F0F0F0Fu, xp[20], ag);
        ag = __dp4a(g.w & 0x0F0F0F0Fu, xp[24], ag); ag = __dp4a((g.w >> 4) & 0x0F0F0F0Fu, xp[28], ag);
        if (kt + 1 < kt_end) g = wg_u4[o + 256u];
        au = __dp4a(u.x & 0x0F0F0F0Fu, xp[0],  au); au = __dp4a((u.x >> 4) & 0x0F0F0F0Fu, xp[4],  au);
        au = __dp4a(u.y & 0x0F0F0F0Fu, xp[8],  au); au = __dp4a((u.y >> 4) & 0x0F0F0F0Fu, xp[12], au);
        au = __dp4a(u.z & 0x0F0F0F0Fu, xp[16], au); au = __dp4a((u.z >> 4) & 0x0F0F0F0Fu, xp[20], au);
        au = __dp4a(u.w & 0x0F0F0F0Fu, xp[24], au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);
    }

    ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
    au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
    // Barrier before aliasing sm.sx with sm.red.sp_g/sp_u so no warp still reads sm.sx!
    __syncthreads();
    if (half == 1 && k4 == 0) {
        sm.red.sp_g[lt >> 2] = ag;
        sm.red.sp_u[lt >> 2] = au;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int e_b32 = int(blockIdx.x);
        const int e_a = int(blockIdx.y);
        const bool e_is_sh = HAS_SHARED && (e_a >= rr);
        const int e_tok = e_is_sh ? (e_a - rr) : (e_a >> 3);
        const int col = lt >> 2;
        const int row = e_b32 * 32 + col;
        const uint32_t dg = ag + sm.red.sp_g[col];
        const uint32_t du = au + sm.red.sp_u[col];
        const uint32_t xsu = x_sums[e_tok];
        const float xs = x_scales[e_tok];
        const float* wg_sc;
        const uint32_t* wg_sum;
        const float* wu_sc;
        const uint32_t* wu_sum;
        float g_oscale, u_oscale, cl;
        float* out_row_ptr;
        if (e_is_sh) {
            wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);
            wg_sum = reinterpret_cast<const uint32_t*>(sh_gate_base + sh_g_su_off);
            wu_sc = reinterpret_cast<const float*>(sh_up_base + sh_u_sc_off);
            wu_sum = reinterpret_cast<const uint32_t*>(sh_up_base + sh_u_su_off);
            g_oscale = sh_g_scale;
            u_oscale = sh_u_scale;
            cl = sh_clamp;
            out_row_ptr = sh_h_buf + size_t(e_tok) * 512u;
        } else {
            const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);
            const uint8_t* g_ptr = exp_base + gate_off;
            const uint8_t* u_ptr = exp_base + up_off;
            wg_sc = reinterpret_cast<const float*>(g_ptr + gu_scales_off);
            wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + gu_wsums_off);
            wu_sc = reinterpret_cast<const float*>(u_ptr + gu_scales_off);
            wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + gu_wsums_off);
            g_oscale = 1.0f;
            u_oscale = 1.0f;
            cl = clamp_limit;
            out_row_ptr = h_buf + size_t(e_a) * 512u;
        }
        const int32_t sg_i = int32_t(dg - (wg_sum[row] << 7) - (xsu << 3) + (2048u << 10));
        const int32_t su_i = int32_t(du - (wu_sum[row] << 7) - (xsu << 3) + (2048u << 10));
        float gv = float(sg_i) * (wg_sc[row] * g_oscale * xs);
        float uv = float(su_i) * (wu_sc[row] * u_oscale * xs);
        if (cl > 0.0f) {
            gv = fminf(gv, cl);
            uv = fminf(fmaxf(uv, -cl), cl);
        }
        out_row_ptr[row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(512, 2)
imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                      const int32_t* __restrict__ d_ids,
                                                      const float* __restrict__ h_buf,
                                                      float* __restrict__ d_buf,
                                                      size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                      int n_embd, int rr,
                                                      const uint8_t* __restrict__ sh_down_base,
                                                      size_t sh_d_sc_off, size_t sh_d_su_off,
                                                      const float* __restrict__ sh_h_buf,
                                                      float* __restrict__ sh_out, float sh_d_scale) {
    // Grid: (n_embd / 256, y_cnt), Block: 512. Cuts h_buf reads by 8x (576 -> 72 CTAs) + 4-lane shfl epilogue!
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const uint8_t* d_ptr = nullptr;
    size_t sc_off = d_scales_off, su_off = d_wsums_off;
    const float* h_row_ptr = nullptr;
    float* out_row_ptr = nullptr;
    float d_oscale = 1.0f;

    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        sc_off = sh_d_sc_off; su_off = sh_d_su_off;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
        out_row_ptr = sh_out + size_t(tok) * size_t(n_embd);
        d_oscale = sh_d_scale;
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
        out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
    }

    const int tid = int(threadIdx.x);
    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    float4 v0 = {0.0f, 0.0f, 0.0f, 0.0f};
    float am = 0.0f;
    if (tid < 128) {
        v0 = reinterpret_cast<const float4*>(h_row_ptr)[tid];
        am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    }
    const float row_amax = u4_block_max_512_shfl(am, s_wmax);
    const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;
    if (tid < 128) {
        if (row_amax > 0.0f) {
            sh[tid] = u4_pack4_u8(v0, hinv, lsum);
        } else {
            sh[tid] = 0x80808080u;
            lsum = 4u * 128u;
        }
    }
    const uint32_t hsu = u4_block_sum_512_shfl(lsum, s_wsum);

    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;
    const int b64_0 = bx * 4 + half * 2;
    const int b64_1 = b64_0 + 1;

    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
    const uint4* wp0 = wd_u4 + size_t(b64_0) * 4u * 256u + size_t(l256);
    const uint4* wp1 = wd_u4 + size_t(b64_1) * 4u * 256u + size_t(l256);

    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w0_cur = wp0[0];
    uint4 w1_cur = wp1[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w0_nxt{};
        uint4 w1_nxt{};
        if (kt + 1 < 4) {
            const size_t ko_nxt = size_t(kt + 1) * 256u;
            w0_nxt = wp0[ko_nxt];
            w1_nxt = wp1[ko_nxt];
        }
        const uint32_t* xp = sh + kt * 32 + k4;
        const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
        const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
        acc0 = __dp4a(w0_cur.x & 0x0F0F0F0Fu, x0, acc0); acc0 = __dp4a((w0_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc0);
        acc0 = __dp4a(w0_cur.y & 0x0F0F0F0Fu, x2, acc0); acc0 = __dp4a((w0_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc0);
        acc0 = __dp4a(w0_cur.z & 0x0F0F0F0Fu, x4, acc0); acc0 = __dp4a((w0_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc0);
        acc0 = __dp4a(w0_cur.w & 0x0F0F0F0Fu, x6, acc0); acc0 = __dp4a((w0_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc0);
        acc1 = __dp4a(w1_cur.x & 0x0F0F0F0Fu, x0, acc1); acc1 = __dp4a((w1_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc1);
        acc1 = __dp4a(w1_cur.y & 0x0F0F0F0Fu, x2, acc1); acc1 = __dp4a((w1_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc1);
        acc1 = __dp4a(w1_cur.z & 0x0F0F0F0Fu, x4, acc1); acc1 = __dp4a((w1_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc1);
        acc1 = __dp4a(w1_cur.w & 0x0F0F0F0Fu, x6, acc1); acc1 = __dp4a((w1_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc1);
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int r0 = b64_0 * 64 + (l256 >> 2);
        const int r1 = b64_1 * 64 + (l256 >> 2);
        const int32_t sd0 = int32_t(acc0 - (wd_sum[r0] << 7) - (hsu << 3) + (512u << 10));
        const int32_t sd1 = int32_t(acc1 - (wd_sum[r1] << 7) - (hsu << 3) + (512u << 10));
        out_row_ptr[r0] = float(sd0) * (wd_sc[r0] * d_oscale * hsc);
        out_row_ptr[r1] = float(sd1) * (wd_sc[r1] * d_oscale * hsc);
    }
}

// ============================================================================
// Wave L4D-Down: 144-CTA x 256T Ping-Pong 2-Deep MoE Down (8 VGPR vs 16 VGPR,
//   targets <= 48 VGPR / 3-4 CTAs/MP, 256T full float2 h_buf quant, 0 B LMEM!)
//   + optional 288-CTA x 256T (64 rows/CTA) A/B variant.
// ============================================================================
inline int imma_musa_moe_down_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_MODE");
        if (!v || !v[0]) return 1; // default: 144-CTA fw256_r128 ping-pong 2-deep
        if (v[0] == '0') return 0; // legacy 72-CTA fw512_r256
        if (v[0] == '2') return 2; // 288-CTA fw256_r64 A/B
        return 1;
    }();
    return mode;
}

inline bool imma_musa_moe_dedup_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP");
        return !v || v[0] != '0';
    }();
    return enabled;
}

__device__ __forceinline__ void u4_quant_h512_256t(const float* __restrict__ h_row_ptr,
                                                   uint32_t* __restrict__ sh,
                                                   float* __restrict__ s_wmax,
                                                   uint32_t* __restrict__ s_wsum,
                                                   int tid,
                                                   float& out_hsc,
                                                   uint32_t& out_hsu) {
    const float2 v2 = reinterpret_cast<const float2*>(h_row_ptr)[tid];
    const float am = fmaxf(fabsf(v2.x), fabsf(v2.y));
    const float row_amax = u4_block_max_256_shfl(am, s_wmax);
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
    out_hsu = u4_block_sum_256_shfl(lsum, s_wsum);
}

// Wave X2: Zero-shuffle 256-thread float2 quantizer for 512-element h_buf row (0-ULP bit-exact, 512 B scratch).
__device__ __forceinline__ void u4_quant_h512_256t_smem128(const float* __restrict__ h_row_ptr,
                                                           uint32_t* __restrict__ sh,
                                                           float* s_wmax,
                                                           uint32_t* s_wsum,
                                                           U4Red128Smem& s_red,
                                                           int tid,
                                                           float& out_hsc,
                                                           uint32_t& out_hsu) {
    const float2 v2 = reinterpret_cast<const float2*>(h_row_ptr)[tid];
    const float am = fmaxf(fabsf(v2.x), fabsf(v2.y));
    const float row_amax = u4_block_max_256_smem128(am, s_red, s_wmax);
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
    s_red.u16[tid] = static_cast<uint16_t>(pair16);
    __syncthreads();
    if ((tid & 1) == 0) {
        sh[tid >> 1] = uint32_t(s_red.u16[tid]) | (uint32_t(s_red.u16[tid + 1]) << 16);
    }
    __syncthreads();
    out_hsu = u4_block_sum_256_smem128(lsum, s_red, s_wsum);
    __syncthreads();
}

// Wave M10-B2B + Wave M10-M3: 256-thread float2 inline quantizer for 512-element h_buf row.
// Computes per-256-group sums (out_shs0 = K[0..255], out_shs1 = K[256..511]) for U3_g256 down
// (pad65=true -> 130-word bank-conflict-free layout) or U4 shared down (pad65=false -> 128 words,
// hsu = out_shs0 + out_shs1). s_wmax and s_wsum MUST be separate non-aliased shared arrays (never
// union members under __restrict__, which caused C99 §6.7.3.1 NoAlias UB under mcc -O3 reading
// float bit-patterns into shs0/shs1); keep convergent WAR barriers after u4_block_max_256_shfl
// and after reading s_wsum[7].
// Wave X4-B (CF-06): 0-shfl +0 B SMEM row-512 quantization reusing sh[0..127] before final pack.
__device__ __forceinline__ void u3_quant_h512_256t(const float* __restrict__ h_row_ptr,
                                                   uint32_t* sh,
                                                   float* s_wmax,
                                                   uint32_t* s_wsum,
                                                   int tid,
                                                   bool pad65,
                                                   float& out_hsc,
                                                   uint32_t& out_shs0,
                                                   uint32_t& out_shs1) {
    const float2 v2 = reinterpret_cast<const float2*>(h_row_ptr)[tid];
    const float am = fmaxf(fabsf(v2.x), fabsf(v2.y));
    float* rf = reinterpret_cast<float*>(sh);
    if (tid < 128) rf[tid] = am;
    __syncthreads();
    if (tid >= 128) {
        const int i = tid - 128;
        rf[i] = fmaxf(rf[i], am);
    }
    __syncthreads();
    if (tid < 4) {
        const float* p = rf + tid * 32;
        float m0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) {
            m0 = fmaxf(m0, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
        }
        s_wmax[tid] = m0;
    }
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    // Convergent WAR barrier: all warps finish reading s_wmax/sh before writing s_wsum/sh.
    __syncthreads();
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
    if (tid < 128) sh[tid] = lsum;
    __syncthreads();
    if (tid < 4) {
        uint32_t* p = sh + tid * 32;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) sum += p[k];
        s_wsum[tid] = sum;
    }
    __syncthreads();
    if (tid >= 128) sh[tid - 128] = lsum;
    __syncthreads();
    if (tid < 4) {
        uint32_t* p = sh + tid * 32;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) sum += p[k];
        s_wsum[4 + tid] = sum;
    }
    __syncthreads();
    out_shs0 = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
    out_shs1 = (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);
    // Convergent WAR barrier: all reads of sh/s_wsum done before publishing packed uint16 pairs.
    __syncthreads();
    if (pad65) {
        const int dst_half = (tid >> 7) * 65;
        reinterpret_cast<uint16_t*>(sh + dst_half)[tid & 127] = static_cast<uint16_t>(pair16);
    } else {
        const int word_idx = tid >> 1;
        reinterpret_cast<uint16_t*>(sh)[(word_idx << 1) | (tid & 1)] = static_cast<uint16_t>(pair16);
    }
    __syncthreads();
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 3)
imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                      const int32_t* __restrict__ d_ids,
                                                      const float* __restrict__ h_buf,
                                                      float* __restrict__ d_buf,
                                                      size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                      int n_embd, int rr,
                                                      const uint8_t* __restrict__ sh_down_base,
                                                      size_t sh_d_sc_off, size_t sh_d_su_off,
                                                      const float* __restrict__ sh_h_buf,
                                                      float* __restrict__ sh_out, float sh_d_scale) {
    // Grid: (n_embd / 128, y_cnt), Block: 256. 144 CTAs for B=1 (vs 72 CTAs in fw512),
    // ping-pong 2-deep uses ONLY 2x uint4 (8 VGPR) + midpoint w0 reload hiding GDDR6 latency behind w1,
    // with epilogue pointers sunk into k4 == 0; 0 B LMEM!
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const uint8_t* d_ptr = nullptr;
    const float* h_row_ptr = nullptr;
    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
    }

    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    float hsc = 0.0f;
    uint32_t hsu = 0u;
    u4_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, hsc, hsu);

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const int b64_1 = b64_0 + 1;

    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const uint4* wp0 = wd_u4 + size_t(b64_0) * 4u * 256u + size_t(tid);
    const uint4* wp1 = wd_u4 + size_t(b64_1) * 4u * 256u + size_t(tid);

    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w0 = wp0[0];
    uint4 w1 = wp1[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        const uint32_t* xp = sh + kt * 32 + k4;
        const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
        const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
        acc0 = __dp4a(w0.x & 0x0F0F0F0Fu, x0, acc0); acc0 = __dp4a((w0.x >> 4) & 0x0F0F0F0Fu, x1, acc0);
        acc0 = __dp4a(w0.y & 0x0F0F0F0Fu, x2, acc0); acc0 = __dp4a((w0.y >> 4) & 0x0F0F0F0Fu, x3, acc0);
        acc0 = __dp4a(w0.z & 0x0F0F0F0Fu, x4, acc0); acc0 = __dp4a((w0.z >> 4) & 0x0F0F0F0Fu, x5, acc0);
        acc0 = __dp4a(w0.w & 0x0F0F0F0Fu, x6, acc0); acc0 = __dp4a((w0.w >> 4) & 0x0F0F0F0Fu, x7, acc0);
        if (kt + 1 < 4) w0 = wp0[size_t(kt + 1) * 256u];
        acc1 = __dp4a(w1.x & 0x0F0F0F0Fu, x0, acc1); acc1 = __dp4a((w1.x >> 4) & 0x0F0F0F0Fu, x1, acc1);
        acc1 = __dp4a(w1.y & 0x0F0F0F0Fu, x2, acc1); acc1 = __dp4a((w1.y >> 4) & 0x0F0F0F0Fu, x3, acc1);
        acc1 = __dp4a(w1.z & 0x0F0F0F0Fu, x4, acc1); acc1 = __dp4a((w1.z >> 4) & 0x0F0F0F0Fu, x5, acc1);
        acc1 = __dp4a(w1.w & 0x0F0F0F0Fu, x6, acc1); acc1 = __dp4a((w1.w >> 4) & 0x0F0F0F0Fu, x7, acc1);
        if (kt + 1 < 4) w1 = wp1[size_t(kt + 1) * 256u];
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const size_t sc_off = is_sh ? sh_d_sc_off : d_scales_off;
        const size_t su_off = is_sh ? sh_d_su_off : d_wsums_off;
        const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
        const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
        float* out_row_ptr = is_sh ? (sh_out + size_t(a - rr) * size_t(n_embd))
                                   : (d_buf + size_t(a) * size_t(n_embd));
        const float d_oscale = is_sh ? sh_d_scale : 1.0f;
        const int r0 = b64_0 * 64 + (tid >> 2);
        const int r1 = b64_1 * 64 + (tid >> 2);
        const int32_t sd0 = int32_t(acc0 - (wd_sum[r0] << 7) - (hsu << 3) + (512u << 10));
        const int32_t sd1 = int32_t(acc1 - (wd_sum[r1] << 7) - (hsu << 3) + (512u << 10));
        out_row_ptr[r0] = float(sd0) * (wd_sc[r0] * d_oscale * hsc);
        out_row_ptr[r1] = float(sd1) * (wd_sc[r1] * d_oscale * hsc);
    }
}

// Quantize once per expert. A lane reads eight words of one K stripe.
__global__ void __launch_bounds__(128, 8)
imma_u4_quant_h512_batch_kernel(const float* __restrict__ sh_h_buf,
                                const float* __restrict__ h_buf,
                                uint32_t* __restrict__ h_u32_out,
                                float* __restrict__ h_sc_out,
                                uint32_t* __restrict__ h_su_out) {
    __shared__ float maxima[4];
    __shared__ uint32_t sums[4];
    __shared__ U4Red128Smem s_red;
    const int slot = int(blockIdx.x);
    const int row = slot / 9;
    const int e = slot % 9;
    const int tid = int(threadIdx.x);
    const float* src = e ? h_buf + (row * 8 + e - 1) * 512 : sh_h_buf + row * 512;
    const float4 v = reinterpret_cast<const float4*>(src)[tid];
    const float amax = u4_block_max_128_smem(
        fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))), s_red, maxima);
    uint32_t sum = 0;
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    const uint32_t packed = u4_pack4_u8(v, inv, sum);
    const int stripe = (tid >> 5) * 4 + (tid & 3);
    h_u32_out[slot * 128 + stripe * 8 + ((tid >> 2) & 7)] = packed;
    const uint32_t total = u4_block_sum_128_smem(sum, s_red, sums);
    if (tid == 0) {
        h_sc_out[slot] = amax * (1.f / 127.f);
        h_su_out[slot] = total;
    }
}

// A warp owns two columns. Bit 2 selects the column; the other four
// lane bits select the sixteen disjoint 32-element stripes of its dot.
// Wave X2 (CF-06): 0-shfl convergent SMEM reduction (eliminates 4x cluster mutex per call).
__device__ __forceinline__ uint32_t u4_down_warp_dot(uint4 w, const uint4* x,
                                                     uint32_t* s_dot, int tid) {
    const uint4 lo = x[0];
    const uint4 hi = x[1];
    constexpr uint32_t mask = 0x0f0f0f0fu;
    uint32_t a = __dp4a(w.x & mask, lo.x, 0u);
    a = __dp4a((w.x >> 4) & mask, lo.y, a);
    a = __dp4a(w.y & mask, lo.z, a);
    a = __dp4a((w.y >> 4) & mask, lo.w, a);
    a = __dp4a(w.z & mask, hi.x, a);
    a = __dp4a((w.z >> 4) & mask, hi.y, a);
    a = __dp4a(w.w & mask, hi.z, a);
    a = __dp4a((w.w >> 4) & mask, hi.w, a);
    s_dot[tid] = a;
    __syncthreads();
    uint32_t res = 0u;
    if ((tid & 27) == 0) {
        const int base = (tid & ~31) + (tid & 4);
        const uint32_t s0 = (s_dot[base + 0] + s_dot[base + 1]) + (s_dot[base + 2] + s_dot[base + 3]);
        const uint32_t s1 = (s_dot[base + 8] + s_dot[base + 9]) + (s_dot[base + 10] + s_dot[base + 11]);
        const uint32_t s2 = (s_dot[base + 16] + s_dot[base + 17]) + (s_dot[base + 18] + s_dot[base + 19]);
        const uint32_t s3 = (s_dot[base + 24] + s_dot[base + 25]) + (s_dot[base + 26] + s_dot[base + 27]);
        res = (s0 + s1) + (s2 + s3);
    }
    __syncthreads();
    return res;
}

template <int Rows>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_zerosync_combine_kernel(
    const void* const* __restrict__ d_slots_layer, const int32_t* __restrict__ d_ids,
    const uint32_t* __restrict__ h_u32, const float* __restrict__ h_sc, const uint32_t* __restrict__ h_su,
    size_t down_off, size_t d_scales_off, size_t d_wsums_off,
    const uint8_t* __restrict__ sh_down_base, size_t sh_d_sc_off, size_t sh_d_su_off, float sh_d_scale,
    float* __restrict__ r_io, const float* __restrict__ sg, const float* __restrict__ d_wts,
    const float* __restrict__ prev_inj) {
    static_assert(Rows == 1 || Rows == 2);
    const int tid = int(threadIdx.x);
    const int bx = int(blockIdx.x);
    const int kt = (tid >> 3) & 3;
    const int k4 = tid & 3;
    const int local = (tid >> 5) * 2 + ((tid >> 2) & 1);
    const int col = bx * 16 + local;
    const int wi = ((bx & ~3) + kt) * 256 + ((bx & 3) * 16 + local) * 4 + k4;
    const int xi = (kt * 4 + k4) * 2;
    const auto* x = reinterpret_cast<const uint4*>(h_u32) + xi;
    const bool writer = kt == 0 && k4 == 0;
    __shared__ const uint8_t* weights[Rows * 8];
    __shared__ float shared_gate[Rows];
    __shared__ float inject[Rows * 4];
    __shared__ int match[8];
    __shared__ unsigned used;
    __shared__ float saved[8][16];
    __shared__ uint32_t s_dot[256]; // 1,024 B (total static 1,740 B; -512 B reclaimed shfl -> ELF ~1,760 B <= 3,072 B)
    if (tid < Rows * 8) {
        const int id = d_ids[tid];
        const auto* p = id < 0 ? nullptr : static_cast<const uint8_t*>(d_slots_layer[id]);
        weights[tid] = p ? p + down_off : nullptr;
    }
#if defined(__MUSA_ARCH__)
    if (tid < Rows) shared_gate[tid] = herd::musa_math::sigmoidf_fast(sg[tid]);
    if (tid < Rows * 4) inject[tid] = 2.f * herd::musa_math::sigmoidf_fast(prev_inj[tid] * 0.25f);
#else
    if (tid < Rows) shared_gate[tid] = 1.f / (1.f + expf(-sg[tid]));
    if (tid < Rows * 4) inject[tid] = 2.f * (1.f / (1.f + expf(-prev_inj[tid] * 0.25f)));
#endif
    if constexpr (Rows == 2) {
        // Match slots, not probabilities: overlapping routes can have different
        // activations and must be accumulated in the second row's own order.
        if (tid == 0) {
            unsigned mask = 0;
            for (int i = 0; i < 8; ++i) {
                int peer = -1;
                for (int j = 0; j < 8; ++j) {
                    if (!(mask & (1u << j)) && d_ids[i] >= 0 && d_ids[i] == d_ids[8 + j]) {
                        peer = j;
                        mask |= 1u << j;
                        break;
                    }
                }
                match[i] = peer;
            }
            used = mask;
        }
    }
    __syncthreads();

    auto dequant = [&](uint32_t dot, uint32_t wsum, float scale, int slot) {
        const int32_t centered = int32_t(dot - (wsum << 7) - (h_su[slot] << 3) + (512u << 10));
        return float(centered) * (scale * h_sc[slot]);
    };
    float comb0 = 0.f, comb1 = 0.f;
    const uint4 shared = reinterpret_cast<const uint4*>(sh_down_base)[wi];
    const unsigned sh0 = u4_down_warp_dot(shared, x, s_dot, tid);
    unsigned sh1 = 0;
    if constexpr (Rows == 2) sh1 = u4_down_warp_dot(shared, x + 9 * 32, s_dot, tid);
    if (writer) {
        const uint32_t sum = reinterpret_cast<const uint32_t*>(sh_down_base + sh_d_su_off)[col];
        const float sc = reinterpret_cast<const float*>(sh_down_base + sh_d_sc_off)[col] * sh_d_scale;
        comb0 = shared_gate[0] * dequant(sh0, sum, sc, 0);
        if constexpr (Rows == 2) comb1 = shared_gate[1] * dequant(sh1, sum, sc, 9);
    }
    // Each saved element has one writer, which also consumes it.
    // All weights[k] / used / match[k] conditions are CTA-uniform -> 0-shfl s_dot stays strictly convergent.
#pragma unroll 1
    for (int k = 0; k < Rows * 8; ++k) {
        const uint8_t* dp = weights[k];
        if (!dp) continue;
        if constexpr (Rows == 2) {
            if (k >= 8 && (used & (1u << (k - 8)))) {
                if (writer) comb1 = fmaf(d_wts[k], saved[k - 8][local], comb1);
                continue;
            }
        }
        const int slot = k + 1 + (k >> 3);
        const uint4 w = reinterpret_cast<const uint4*>(dp)[wi];
        const uint32_t dot = u4_down_warp_dot(w, x + slot * 32, s_dot, tid);
        int peer = -1;
        uint32_t other = 0;
        if constexpr (Rows == 2) {
            if (k < 8) peer = match[k];
            if (peer >= 0) other = u4_down_warp_dot(w, x + (10 + peer) * 32, s_dot, tid);
        }
        if (writer) {
            const uint32_t sum = reinterpret_cast<const uint32_t*>(dp + d_wsums_off)[col];
            const float sc = reinterpret_cast<const float*>(dp + d_scales_off)[col];
            const float value = dequant(dot, sum, sc, slot);
            if (k < 8) comb0 = fmaf(d_wts[k], value, comb0);
            else comb1 = fmaf(d_wts[k], value, comb1);
            if constexpr (Rows == 2) {
                if (peer >= 0) saved[peer][local] = dequant(other, sum, sc, 10 + peer);
            }
        }
    }
    if (writer) {
#pragma unroll
        for (int c = 0; c < Rows * 4; ++c) {
            const int pos = c * 2048 + col;
            r_io[pos] = fmaf(c < 4 ? comb0 : comb1, inject[c], r_io[pos]);
        }
    }
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_r64_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                     const int32_t* __restrict__ d_ids,
                                                     const float* __restrict__ h_buf,
                                                     float* __restrict__ d_buf,
                                                     size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                     int n_embd, int rr,
                                                     const uint8_t* __restrict__ sh_down_base,
                                                     size_t sh_d_sc_off, size_t sh_d_su_off,
                                                     const float* __restrict__ sh_h_buf,
                                                     float* __restrict__ sh_out, float sh_d_scale) {
    // Grid: (n_embd / 64, y_cnt), Block: 256. 288 CTAs (9.0 exact waves on 32 MPs), 2-deep 8 VGPR, 0 B LMEM.
    const int b64 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const uint8_t* d_ptr = nullptr;
    size_t sc_off = d_scales_off, su_off = d_wsums_off;
    const float* h_row_ptr = nullptr;
    float* out_row_ptr = nullptr;
    float d_oscale = 1.0f;

    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        sc_off = sh_d_sc_off; su_off = sh_d_su_off;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
        out_row_ptr = sh_out + size_t(tok) * size_t(n_embd);
        d_oscale = sh_d_scale;
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
        out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
    }

    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    float hsc = 0.0f;
    uint32_t hsu = 0u;
    u4_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, hsc, hsu);

    const int k4 = tid & 3;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
    const uint4* wp = wd_u4 + size_t(b64) * 4u * 256u + size_t(tid);

    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w_nxt = w_cur;
        if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = sh + kt * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0], acc);  acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4], acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8], acc);  acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1); acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int r0 = b64 * 64 + (tid >> 2);
        const int32_t sd0 = int32_t(acc - (wd_sum[r0] << 7) - (hsu << 3) + (512u << 10));
        out_row_ptr[r0] = float(sd0) * (wd_sc[r0] * d_oscale * hsc);
    }
}

// ============================================================================
// Wave L5: Lightweight Pre-Route Top-8 Kernel for Dedup MoE (n CTAs x 256T, 0 B LMEM)
//   - Runs BEFORE dedup_gu (launched with INLINE_TOP8 = false) so 272..528 CTAs skip
//     16x __syncthreads() + Top-8 VGPR pressure and duplicate CTAs early-exit after 64B read!
//   - Bit-identical tie-breaking (`u4_route_float_to_sortable_u32` + `255 - tid`) and
//     softmax normalization (`6.103515625e-5f` floor) to inline Top-8.
// ============================================================================
// Wave X7-A: 3-barrier 256T full-parallel 32-bit Rank-Count + 8T parallel SFU Softmax
// (0-shfl, 0-ballot, 0-atomic, 0-LMEM, 0 64-bit math, 0 Stage-3 global reload, 1,120 B SMEM <= 1,536 B).
// Exact 0-ULP equivalence on all 2^32 IEEE-754 float32 bit patterns & n_expert in [1..256]:
//   For tid < n_expert, sortable u32 key u0 = u4_route_float_to_sortable_u32(v0) preserves total float
//   bit-order (+0.0 > -0.0, +qNaN > +Inf > ... > -Inf > -qNaN); ties break strictly toward smaller index:
//     j < tid  ==> K(j) > K(tid) iff s_u[j] >= u0
//     j > tid  ==> K(j) > K(tid) iff s_u[j] >  u0  (OOB j >= n_expert has s_u[j] == 0u, and 0u > u0 is always false!)
//   Hence rank(tid) is a strict bijection on [0, n_expert) with zero ties and zero WAW races.
__global__ void __launch_bounds__(256, 4)
imma_u4_route_top8_batch_kernel(const float* __restrict__ rl, int n_expert,
                                int32_t* __restrict__ d_ids, float* __restrict__ d_wts) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* lg = rl + size_t(tok) * size_t(n_expert);

    __shared__ uint32_t s_u[256];     // 1,024 B: 32-bit sortable keys
    __shared__ int32_t  s_top_id[8];  //    32 B
    __shared__ float    s_top_val[8]; //    32 B
    __shared__ float    s_e[8];       //    32 B (1,120 B total static SMEM)

    // Phase 1: Coalesced load of raw float32 value & 32-bit sortable key (OOB slots initialized to 0u).
    float v0 = -3.4e38f;
    uint32_t u0 = 0u;
    if (tid < n_expert) {
        v0 = lg[tid];
        u0 = u4_route_float_to_sortable_u32(v0);
    }
    s_u[tid] = u0;
    __syncthreads(); // Barrier #1: all 256 sortable keys ready in s_u[0..255].

    // Phase 2: 256-thread full-parallel 32-bit rank count with warp-uniform 32-element tiling & early exit.
    int rank = 0;
    if (tid < n_expert) {
        const int warp_base = tid & ~31;
#pragma unroll 1
        for (int b = 0; b < 256; b += 32) {
            if (rank >= 8) break;
            if (b < warp_base) {
#pragma unroll 1
                for (int k = 0; k < 32; k += 4) {
                    rank += int(s_u[b + k + 0] >= u0)
                          + int(s_u[b + k + 1] >= u0)
                          + int(s_u[b + k + 2] >= u0)
                          + int(s_u[b + k + 3] >= u0);
                }
            } else if (b > warp_base) {
#pragma unroll 1
                for (int k = 0; k < 32; k += 4) {
                    rank += int(s_u[b + k + 0] > u0)
                          + int(s_u[b + k + 1] > u0)
                          + int(s_u[b + k + 2] > u0)
                          + int(s_u[b + k + 3] > u0);
                }
            } else {
#pragma unroll 1
                for (int k = 0; k < 32; k += 4) {
                    const uint32_t a0 = s_u[b + k + 0];
                    const uint32_t a1 = s_u[b + k + 1];
                    const uint32_t a2 = s_u[b + k + 2];
                    const uint32_t a3 = s_u[b + k + 3];
                    rank += int((a0 > u0) || (a0 == u0 && (b + k + 0) < tid))
                          + int((a1 > u0) || (a1 == u0 && (b + k + 1) < tid))
                          + int((a2 > u0) || (a2 == u0 && (b + k + 2) < tid))
                          + int((a3 > u0) || (a3 == u0 && (b + k + 3) < tid));
                }
            }
        }
        if (rank < 8) {
            s_top_id[rank] = tid;
            s_top_val[rank] = v0;
        }
    } else if (tid < 8) {
        // Fallback for n_expert < 8: matches reference sentinel (id=255, val=-3.4e38f), zero uninit SMEM reads.
        s_top_id[tid] = 255;
        s_top_val[tid] = -3.4e38f;
    }
    __syncthreads(); // Barrier #2: exact Top-8 indices & raw float32 values ready (0 global reload).

    // Phase 3: 8-thread parallel SFU softmax with exact 6.103515625e-5f floor & 0-ULP addition tree.
    if (tid < 8) {
#if defined(__MUSA_ARCH__)
        s_e[tid] = herd::musa_math::expf_fast(s_top_val[tid] - s_top_val[0]);
#else
        s_e[tid] = expf(s_top_val[tid] - s_top_val[0]);
#endif
    }
    __syncthreads(); // Barrier #3: all 8 exponentials ready.

    if (tid < 8) {
        const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3]))
                        + ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
        const float denom = fmaxf(sum, 6.103515625e-5f);
        const size_t base_out = size_t(tok) * 8u;
        d_ids[base_out + size_t(tid)] = s_top_id[tid];
        d_wts[base_out + size_t(tid)] = s_e[tid] / denom;
    }
}

// ============================================================================
// Wave X12-B2: Fused Top-8 + Compact LPT Deduplication Plan (0 extra VRAM, 0 extra launch)
//   - Placed at tail 1,536 B (offset 64,000 B) of 64 KiB imma_moe_h_preq_scratch (disjoint from
//     37,440 B subr2 prequant and 46,080 B per32 scratch).
//   - Sorts active unique experts descending by cnt (ties broken by original slot ascending),
//     packing all empty duplicate expert slots to the tail with cnt==0 for 1-instruction 0-SMEM/
//     0-barrier early exit in GU/DOWN consumers.
// ============================================================================
struct alignas(16) ImmaCompactDedupPlan {
    int32_t  eid[64];
    int32_t  cnt[64];
    uint64_t dst_pack[64];
    uint64_t tok_pack[64];
};
static_assert(sizeof(ImmaCompactDedupPlan) == 1536u, "ImmaCompactDedupPlan must stay exact 1536 B");
static constexpr size_t kImmaCompactDedupPlanOffset = (size_t(64) << 10) - sizeof(ImmaCompactDedupPlan); // 64000 B

__global__ void __launch_bounds__(256, 4)
imma_u4_route_top8_and_compact_dedup_kernel(const float* __restrict__ rl,
                                            int n_expert, int n,
                                            int32_t* __restrict__ d_ids,
                                            float* __restrict__ d_wts,
                                            ImmaCompactDedupPlan* __restrict__ plan) {
    const int tid = int(threadIdx.x);
    const int rr = n * 8;

    alignas(8) __shared__ union {
        struct {
            uint32_t s_u[256];
            int32_t  s_top_id[8];
            float    s_top_val[8];
            float    s_e[8];
        } rt;
        struct {
            uint64_t dst_pack[64];
            uint64_t tok_pack[64];
        } pl;
    } sm;
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_u_eid[64];
    __shared__ int32_t s_u_cnt[64];
    __shared__ int32_t s_out_slot[64];

    // Phase 1: Exact 0-ULP Top-8 + SFU softmax for tok in [0..n-1], caching ids in s_ids[0..rr-1].
#pragma unroll 1
    for (int tok = 0; tok < n; ++tok) {
        const float* lg = rl + size_t(tok) * size_t(n_expert);
        float v0 = -3.4e38f;
        uint32_t u0 = 0u;
        if (tid < n_expert) {
            v0 = lg[tid];
            u0 = u4_route_float_to_sortable_u32(v0);
        }
        sm.rt.s_u[tid] = u0;
        __syncthreads();

        int rank = 0;
        if (tid < n_expert) {
            const int warp_base = tid & ~31;
#pragma unroll 1
            for (int b = 0; b < 256; b += 32) {
                if (rank >= 8) break;
                if (b < warp_base) {
#pragma unroll 1
                    for (int k = 0; k < 32; k += 4) {
                        rank += int(sm.rt.s_u[b + k + 0] >= u0)
                              + int(sm.rt.s_u[b + k + 1] >= u0)
                              + int(sm.rt.s_u[b + k + 2] >= u0)
                              + int(sm.rt.s_u[b + k + 3] >= u0);
                    }
                } else if (b > warp_base) {
#pragma unroll 1
                    for (int k = 0; k < 32; k += 4) {
                        rank += int(sm.rt.s_u[b + k + 0] > u0)
                              + int(sm.rt.s_u[b + k + 1] > u0)
                              + int(sm.rt.s_u[b + k + 2] > u0)
                              + int(sm.rt.s_u[b + k + 3] > u0);
                    }
                } else {
#pragma unroll 1
                    for (int k = 0; k < 32; k += 4) {
                        const uint32_t a0 = sm.rt.s_u[b + k + 0];
                        const uint32_t a1 = sm.rt.s_u[b + k + 1];
                        const uint32_t a2 = sm.rt.s_u[b + k + 2];
                        const uint32_t a3 = sm.rt.s_u[b + k + 3];
                        rank += int((a0 > u0) || (a0 == u0 && (b + k + 0) < tid))
                              + int((a1 > u0) || (a1 == u0 && (b + k + 1) < tid))
                              + int((a2 > u0) || (a2 == u0 && (b + k + 2) < tid))
                              + int((a3 > u0) || (a3 == u0 && (b + k + 3) < tid));
                    }
                }
            }
            if (rank < 8) {
                sm.rt.s_top_id[rank] = tid;
                sm.rt.s_top_val[rank] = v0;
            }
        } else if (tid < 8) {
            sm.rt.s_top_id[tid] = 255;
            sm.rt.s_top_val[tid] = -3.4e38f;
        }
        __syncthreads();

        if (tid < 8) {
#if defined(__MUSA_ARCH__)
            sm.rt.s_e[tid] = herd::musa_math::expf_fast(sm.rt.s_top_val[tid] - sm.rt.s_top_val[0]);
#else
            sm.rt.s_e[tid] = expf(sm.rt.s_top_val[tid] - sm.rt.s_top_val[0]);
#endif
        }
        __syncthreads();

        if (tid < 8) {
            const float sum = ((sm.rt.s_e[0] + sm.rt.s_e[1]) + (sm.rt.s_e[2] + sm.rt.s_e[3]))
                            + ((sm.rt.s_e[4] + sm.rt.s_e[5]) + (sm.rt.s_e[6] + sm.rt.s_e[7]));
            const float denom = fmaxf(sum, 6.103515625e-5f);
            const size_t base_out = size_t(tok) * 8u;
            const int32_t chosen_id = sm.rt.s_top_id[tid];
            d_ids[base_out + size_t(tid)] = chosen_id;
            d_wts[base_out + size_t(tid)] = sm.rt.s_e[tid] / denom;
            s_ids[tok * 8 + tid] = chosen_id;
        }
        __syncthreads();
    }

    // Phase 2A: Parallel deduplication preserving exact first_in_tok semantics (supports cnt up to 8).
    if (tid < 64) {
        s_out_slot[tid] = -1;
    }
    if (tid < rr) {
        const int tok = tid >> 3;
        const int slot = tid & 7;
        const int eid = s_ids[tid];
        int c = 0;
        uint64_t dp = 0ULL;
        uint64_t tp = 0ULL;
        if (eid >= 0) {
            bool first_in_tok = true;
            for (int s = 0; s < slot; ++s) {
                if (s_ids[tok * 8 + s] == eid) first_in_tok = false;
            }
            if (first_in_tok) {
                bool seen_prev = false;
                for (int idx = 0; idx < tok * 8; ++idx) {
                    if (s_ids[idx] == eid) {
                        seen_prev = true;
                        break;
                    }
                }
                if (!seen_prev) {
                    c = 1;
                    dp = uint64_t(tid);
                    tp = uint64_t(tok);
                    for (int tn = tok + 1; tn < n; ++tn) {
                        for (int s = 0; s < 8; ++s) {
                            if (s_ids[tn * 8 + s] == eid) {
                                const int da = tn * 8 + s;
                                dp |= uint64_t(da) << (c * 8);
                                tp |= uint64_t(tn) << (c * 8);
                                ++c;
                                break;
                            }
                        }
                    }
                }
            } else {
                c = 1;
                dp = uint64_t(tid);
                tp = uint64_t(tok);
            }
        }
        s_u_eid[tid] = (c > 0) ? eid : -1;
        s_u_cnt[tid] = c;
        sm.pl.dst_pack[tid] = dp;
        sm.pl.tok_pack[tid] = tp;
    }
    __syncthreads();

    // Phase 2B: Lock-free descending LPT rank-count (strict bijection [0..U-1], ties by slot ascending).
    if (tid < rr) {
        const int c = s_u_cnt[tid];
        if (c > 0) {
            int pos = 0;
#pragma unroll 1
            for (int b = 0; b < rr; ++b) {
                const int cb = s_u_cnt[b];
                if (cb > c || (cb == c && b < tid)) ++pos;
            }
            s_out_slot[pos] = tid;
        }
    }
    __syncthreads();

    // Phase 2C: Coalesced plan writeback (empty slots [U..63] zeroed with eid=-1, cnt=0).
    if (tid < 64) {
        const int src = (tid < rr) ? s_out_slot[tid] : -1;
        if (src >= 0) {
            plan->eid[tid] = s_u_eid[src];
            plan->cnt[tid] = s_u_cnt[src];
            plan->dst_pack[tid] = sm.pl.dst_pack[src];
            plan->tok_pack[tid] = sm.pl.tok_pack[src];
        } else {
            plan->eid[tid] = -1;
            plan->cnt[tid] = 0;
            plan->dst_pack[tid] = 0ULL;
            plan->tok_pack[tid] = 0ULL;
        }
    }
}

// ============================================================================
// Wave L4B + Wave L5 + Wave M4-E2: Static MUSA-Graph, 0-LMEM, 0-ULP-Diff, 2-Deep Ping-Pong
//   In-Place Global Physical Expert Deduplication + Shared Expert Merge for n in {2..8}
//   - Grid.y shrinks to rr + (HAS_SHARED ? 1 : 0): single Shared slot a == rr writes rows 0..n-1.
//   - Production path pre-routes via `imma_u4_route_top8_batch_kernel` then launches INLINE_TOP8=false;
//     INLINE_TOP8=true branch kept intact for R <= 4 (R=2: 2x128T k0..k1; R=4: 4x64T k0..k3).
//   - R == 8 lifts dedup to all 64 slots (`s_ti[R * 8]`, `uint64_t` dst/tok pack, 4-row chunking
//     with `m_sub` sub-row gating, SMEM union `sx` <-> `sp` <= 8,448 B <= 8,704 B, 0-atomic, 0-LMEM).
//   - CTA-uniform first_in_tok + earlier-token early-exit (0 weight DRAM traffic for duplicate CTAs).
//   - Ping-pong 2-deep weight prefetch (strictly 2x uint4 = 8 VGPR) + packed dst/tok -> <= 48 VGPR, 0 B LMEM!
// ============================================================================
template <int R, bool HAS_SHARED, bool INLINE_TOP8, bool SPLIT_PROJ = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                              const float* __restrict__ rl, int n_expert,
                                              int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                              const uint32_t* __restrict__ x_u32,
                                              const float* __restrict__ x_scales,
                                              const uint32_t* __restrict__ x_sums,
                                              float* __restrict__ h_buf,
                                              size_t gate_off, size_t up_off,
                                              size_t gu_scales_off, size_t gu_wsums_off,
                                              int n, int rr, float clamp_limit,
                                              const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                              const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                              float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    static_assert(!SPLIT_PROJ || R == 2);
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kSxWords = 512;
    constexpr int kMaxSlots = R * 8;
    const int b32 = int(blockIdx.x); // 0..15 (32 rows/CTA)
    // Wave M10-R1a (Shared-First LPT): map Shared to blockIdx.y == 0 so multi-row Shared dispatches
    // at wave 0 instead of straggling as the last wave tail! Routed slots shift to by - 1 in [0..rr-1].
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by; // 0..rr-1 routed, rr single merged shared slot
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
        // Wave M5-B2 + Wave X2: 0-shfl INLINE_TOP8 half-fold scratch inside sm union
        // (<= 1,664 B <= 2,048 B -> 0 B static SMEM increase; R==2 stays strictly 2,112 B!).
        struct {
            uint64_t kb[128];
            uint64_t wb8[16];
            float tv[kMaxSlots];
            float ew[kMaxSlots];
        } rt;
    } sm;
    alignas(8) __shared__ union {
        int32_t ids[kMaxSlots];
        struct {
            const float* wg_sc;
            const uint32_t* wg_sum;
            const float* wu_sc;
            const uint32_t* wu_sum;
            float* out_base;
            uint32_t dt;
            int count;
            float g_oscale;
            float u_oscale;
            float clamp;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots, "GU routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;

    if (!is_sh) {
        if constexpr (INLINE_TOP8) {
            if constexpr (R <= 4) {
                if (tid < kMaxSlots) s_ti[tid] = -1;
                auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
                if constexpr (R == 2) {
                    const int grp = tid >> 7;
                    const int lt = tid & 127;
                    float v0 = -3.4e38f, v1 = -3.4e38f;
                    uint64_t k0 = 0ULL, k1 = 0ULL;
                    if (grp < n) {
                        const float* lg = rl + size_t(grp) * size_t(n_expert);
                        if (lt < n_expert) {
                            v0 = lg[lt];
                            k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - lt);
                        }
                        if (lt + 128 < n_expert) {
                            v1 = lg[lt + 128];
                            k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (lt + 128));
                        }
                    }
#pragma unroll 1
                    for (int j = 0; j < 8; ++j) {
                        const uint64_t best = mx2(k0, k1);
                        if (lt < 64) sm.rt.kb[grp * 64 + lt] = best;
                        __syncthreads();
                        if (lt >= 64) {
                            const int p = grp * 64 + (lt - 64);
                            sm.rt.kb[p] = mx2(sm.rt.kb[p], best);
                        }
                        __syncthreads();
                        if (lt < 8) {
                            const int b = grp * 64 + lt * 8;
                            uint64_t m = mx2(mx2(sm.rt.kb[b + 0], sm.rt.kb[b + 1]), mx2(sm.rt.kb[b + 2], sm.rt.kb[b + 3]));
                            m = mx2(m, mx2(mx2(sm.rt.kb[b + 4], sm.rt.kb[b + 5]), mx2(sm.rt.kb[b + 6], sm.rt.kb[b + 7])));
                            sm.rt.wb8[grp * 8 + lt] = m;
                        }
                        __syncthreads();
                        if (grp < n) {
                            const uint64_t* wb = sm.rt.wb8 + grp * 8;
                            const uint64_t win = mx2(
                                mx2(mx2(wb[0], wb[1]), mx2(wb[2], wb[3])),
                                mx2(mx2(wb[4], wb[5]), mx2(wb[6], wb[7])));
                            const int win_id = 255 - int(win & 0xFFu);
                            if (lt == 0) s_ti[grp * 8 + j] = win_id;
                            if (lt == win_id) { sm.rt.tv[grp * 8 + j] = v0; k0 = 0ULL; }
                            if (lt + 128 == win_id) { sm.rt.tv[grp * 8 + j] = v1; k1 = 0ULL; }
                        }
                        __syncthreads();
                    }
                    if (b32 == 0 && a == 0) {
                        if (grp < n && lt < 8) {
                            sm.rt.ew[grp * 8 + lt] = herd::musa_math::expf_fast(
                                sm.rt.tv[grp * 8 + lt] - sm.rt.tv[grp * 8]);
                        }
                        __syncthreads();
                        if (grp < n && lt < 8) {
                            const float* ew = sm.rt.ew + grp * 8;
                            const float s = ((ew[0] + ew[1]) + (ew[2] + ew[3])) +
                                            ((ew[4] + ew[5]) + (ew[6] + ew[7]));
                            const float denom = fmaxf(s, 6.103515625e-5f);
                            d_ids[grp * 8 + lt] = s_ti[grp * 8 + lt];
                            d_wts[grp * 8 + lt] = ew[lt] / denom;
                        }
                        __syncthreads(); // Convergent WAR guard: finish sm.rt reads before writing sm.sx!
                    }
                } else {
                    const int grp = tid >> 6;
                    const int lt = tid & 63;
                    float v0 = -3.4e38f, v1 = -3.4e38f, v2 = -3.4e38f, v3 = -3.4e38f;
                    uint64_t k0 = 0ULL, k1 = 0ULL, k2 = 0ULL, k3 = 0ULL;
                    if (grp < n) {
                        const float* lg = rl + size_t(grp) * size_t(n_expert);
                        if (lt < n_expert) {
                            v0 = lg[lt];
                            k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - lt);
                        }
                        if (lt + 64 < n_expert) {
                            v1 = lg[lt + 64];
                            k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (lt + 64));
                        }
                        if (lt + 128 < n_expert) {
                            v2 = lg[lt + 128];
                            k2 = (uint64_t(u4_route_float_to_sortable_u32(v2)) << 32) | uint32_t(255 - (lt + 128));
                        }
                        if (lt + 192 < n_expert) {
                            v3 = lg[lt + 192];
                            k3 = (uint64_t(u4_route_float_to_sortable_u32(v3)) << 32) | uint32_t(255 - (lt + 192));
                        }
                    }
#pragma unroll 1
                    for (int j = 0; j < 8; ++j) {
                        const uint64_t best = mx2(mx2(k0, k1), mx2(k2, k3));
                        if (lt < 32) sm.rt.kb[grp * 32 + lt] = best;
                        __syncthreads();
                        if (lt >= 32) {
                            const int p = grp * 32 + (lt - 32);
                            sm.rt.kb[p] = mx2(sm.rt.kb[p], best);
                        }
                        __syncthreads();
                        if (lt < 4) {
                            const int b = grp * 32 + lt * 8;
                            uint64_t m = mx2(mx2(sm.rt.kb[b + 0], sm.rt.kb[b + 1]), mx2(sm.rt.kb[b + 2], sm.rt.kb[b + 3]));
                            m = mx2(m, mx2(mx2(sm.rt.kb[b + 4], sm.rt.kb[b + 5]), mx2(sm.rt.kb[b + 6], sm.rt.kb[b + 7])));
                            sm.rt.wb8[grp * 4 + lt] = m;
                        }
                        __syncthreads();
                        if (grp < n) {
                            const uint64_t* wb = sm.rt.wb8 + grp * 4;
                            const uint64_t win = mx2(mx2(wb[0], wb[1]), mx2(wb[2], wb[3]));
                            const int win_id = 255 - int(win & 0xFFu);
                            if (lt == 0) s_ti[grp * 8 + j] = win_id;
                            if (lt == win_id) { sm.rt.tv[grp * 8 + j] = v0; k0 = 0ULL; }
                            if (lt + 64 == win_id) { sm.rt.tv[grp * 8 + j] = v1; k1 = 0ULL; }
                            if (lt + 128 == win_id) { sm.rt.tv[grp * 8 + j] = v2; k2 = 0ULL; }
                            if (lt + 192 == win_id) { sm.rt.tv[grp * 8 + j] = v3; k3 = 0ULL; }
                        }
                        __syncthreads();
                    }
                    if (b32 == 0 && a == 0) {
                        if (grp < n && lt < 8) {
                            sm.rt.ew[grp * 8 + lt] = herd::musa_math::expf_fast(
                                sm.rt.tv[grp * 8 + lt] - sm.rt.tv[grp * 8]);
                        }
                        __syncthreads();
                        if (grp < n && lt < 8) {
                            const float* ew = sm.rt.ew + grp * 8;
                            const float s = ((ew[0] + ew[1]) + (ew[2] + ew[3])) +
                                            ((ew[4] + ew[5]) + (ew[6] + ew[7]));
                            const float denom = fmaxf(s, 6.103515625e-5f);
                            d_ids[grp * 8 + lt] = s_ti[grp * 8 + lt];
                            d_wts[grp * 8 + lt] = ew[lt] / denom;
                        }
                        __syncthreads(); // Convergent WAR guard: finish sm.rt reads before writing sm.sx!
                    }
                }
            }
        } else {
            if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
            __syncthreads();
        }
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;

    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
        tok_pack = 0x0706050403020100ULL;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        tok_pack |= uint64_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;
    const int kt_beg = SPLIT_PROJ ? 0 : (R == 2 ? half * 4 : half * 8);
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    const uint4* wgp = reinterpret_cast<const uint4*>(SPLIT_PROJ && half == 1 ? u_ptr0 : g_ptr0) + w_base;
    const uint4* wup = SPLIT_PROJ ? nullptr : reinterpret_cast<const uint4*>(u_ptr0) + w_base;

    // Wave M7-A + Wave M10-O1: Per-uint32 in-place nibble unpack with single SMEM base pointer
    // (eliminates redundant xp1 pointer VGPR across K-loop -> all 4 R==2 instantiations <= 64 VGPR!).
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off],     a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sx_base, int ko, int m_sub,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sx_base[0 * 64 + ko + off],     a0);
            a0 = __dp4a(hi, sx_base[0 * 64 + ko + off + 4], a0);
            if (m_sub >= 2) {
                a1 = __dp4a(lo, sx_base[1 * 64 + ko + off],     a1);
                a1 = __dp4a(hi, sx_base[1 * 64 + ko + off + 4], a1);
            }
            if (m_sub >= 3) {
                a2 = __dp4a(lo, sx_base[2 * 64 + ko + off],     a2);
                a2 = __dp4a(hi, sx_base[2 * 64 + ko + off + 4], a2);
            }
            if (m_sub >= 4) {
                a3 = __dp4a(lo, sx_base[3 * 64 + ko + off],     a3);
                a3 = __dp4a(hi, sx_base[3 * 64 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    // Wave M4-E2 + Wave M5-A2 + Wave M7-A + Wave M9-B2 + Wave X2 (0-shfl sm.sx reuse + SFU SiLU):
    //   - R == 2: Single-iteration Zero-Reload 2-Pass K-Half (eliminates outer loop + wgp1/wup1 + keeps
    //     packed dt_sub in 1 VGPR + sinks g_ptr/u_ptr/epilogue metadata inside `if (half == 0 && k4 == 0)`!)
    //   - R in {4, 8}: 4-row chunking + Zero-Reload 4-Pass Split-K=2 K-Quarter (kSxWords == 512 -> SMEM <= 2,304 B!),
    //     1 weight read for cnt<=4, ceil(cnt/4) for 5..8!
    if constexpr (R == 2) {
        const int m_sub = min(2, cnt);
        const uint32_t dt_sub = uint32_t(dst_pack & 0xFFFFu) | (uint32_t(tok_pack & 0xFFFFu) << 16);
        const uint32_t* x0 = x_u32 + size_t((dt_sub >> 16) & 0xFFu) * 512u;
        sm.sx[tid] = x0[tid];
        const uint32_t q0_hi = x0[256 + tid];
        uint32_t q1_hi = 0u;
        if (m_sub >= 2) {
            const uint32_t* x1 = x_u32 + size_t((dt_sub >> 24) & 0xFFu) * 512u;
            sm.sx[256 + tid] = x1[tid];
            q1_hi = x1[256 + tid];
        }
        __syncthreads();
        // This barrier retires every ID read, including the tile leader's publication.
        // The pass swap publishes the descriptor before the epilogue reads it.
        if (tid == 0) {
            if constexpr (SPLIT_PROJ) {
                s_ti_u.selected = {
                    reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
                    reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
                    reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
                    reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
                    is_sh ? sh_h_buf : h_buf, dt_sub, m_sub,
                    is_sh ? sh_g_scale : 1.0f, is_sh ? sh_u_scale : 1.0f,
                    is_sh ? sh_clamp : clamp_limit,
                };
            } else {
                s_ti[0] = eid;
                s_ti[1] = int32_t(dt_sub);
                s_ti[2] = m_sub;
            }
        }

        const int ko_base = kt_beg * 32 + k4;
        unsigned int ag0 = 0u, ag1 = 0u;
        unsigned int au0 = 0u, au1 = 0u;
        uint4 g = wgp[0];
        // Each pass stages 1024 inputs. For split projections, each half scans all eight stripes.
        constexpr int stripes = SPLIT_PROJ ? 8 : 4;
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < stripes; ++k) {
                const int ko = ko_base + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, m_sub >= 2);
                if (k + 1 < stripes) { wgp += 256u; g = wgp[0]; }
                else if (pass == 0) { wgp += (9u - stripes) * 256u; g = wgp[0]; }
                asm volatile("" ::: "memory");
                if constexpr (!SPLIT_PROJ) {
                    const uint4 u = wup[0];
                    dp_u4_r2(u, sm.sx + ko, au0, au1, m_sub >= 2);
                    if (k + 1 < 4) { wup += 256u; }
                    else if (pass == 0) { wup += 5u * 256u; }
                }
            }
            if (pass == 0) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (m_sub >= 2) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        }

        // Retire K-loop sm.sx reads before reusing sm.sx[512] as 0-byte 4-lane reduction scratch.
        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
        } else {
            u4_reduce4_u32_pair_smem(ag0, au0, sm.sx);
            if (m_sub >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sm.sx);
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) sm.sp.sp_g[0 * 32 + col] = ag0;
                sm.sp.sp_u[0 * 32 + col] = SPLIT_PROJ ? ag0 : au0;
                if (m_sub >= 2) {
                    if constexpr (!SPLIT_PROJ) sm.sp.sp_g[1 * 32 + col] = ag1;
                    sm.sp.sp_u[1 * 32 + col] = SPLIT_PROJ ? ag1 : au1;
                }
            }
            __syncthreads();

            // Wave M5-A2 + Wave M7-A + Wave M8-A + Wave M10-O1 + Wave M10-P2: Sink epilogue pointers/scalars,
            // recompute ep_is_sh locally, and read back s_ti[0..2] with LICM barrier (all 4 R==2 <= 64 VGPR!).
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = b32 * 32 + col;
                const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);
                bool ep_has1;
                uint32_t ep_dt, wgs7, wus7;
                float wgs_c, wus_c, cl;
                float* out_base;
                if constexpr (SPLIT_PROJ) {
                    const volatile auto& sel = s_ti_u.selected;
                    ep_has1 = sel.count >= 2;
                    ep_dt = sel.dt;
                    wgs7 = sel.wg_sum[row] << 7;
                    wus7 = sel.wu_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    cl = sel.clamp;
                    out_base = sel.out_base;
                } else {
                    ep_has1 = (s_ti[2] >= 2);
                    int ep_eid = s_ti[0];
                    asm volatile("" : "+R"(ep_eid) :: "memory");
                    ep_dt = uint32_t(s_ti[1]);
                    const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
                    const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
                    const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
                    const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
                    const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
                    const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
                    const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
                    const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
                    const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
                    cl = ep_is_sh ? sh_clamp : clamp_limit;
                    out_base = ep_is_sh ? sh_h_buf : h_buf;
                    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
                    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
                    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
                    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
                    wgs7 = wg_sum[row] << 7;
                    wus7 = wu_sum[row] << 7;
                    wgs_c = wg_sc[row] * g_oscale;
                    wus_c = wu_sc[row] * u_oscale;
                }

                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = x_sums[tk];
                    const float xs = x_scales[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                emit_row(int(ep_dt & 0xFFu), int((ep_dt >> 16) & 0xFFu),
                         ag0 + (SPLIT_PROJ ? 0u : sm.sp.sp_g[0 * 32 + col]), au0 + sm.sp.sp_u[0 * 32 + col]);
                if (ep_has1) {
                    emit_row(int((ep_dt >> 8) & 0xFFu), int((ep_dt >> 24) & 0xFFu),
                             ag1 + (SPLIT_PROJ ? 0u : sm.sp.sp_g[1 * 32 + col]), au1 + sm.sp.sp_u[1 * 32 + col]);
                }
            }
        }
    } else {
        const int qg = tid >> 6;
        const int l64 = tid & 63;
        const uint32_t* const sx_half = sm.sx + half * 256;
        for (int off = 0; off < cnt; off += kSubR) {
            const int m_sub = min(kSubR, cnt - off);
            const uint64_t d_sub = dst_pack >> (off * 8);
            const uint64_t t_sub = tok_pack >> (off * 8);

            // Wave M9-B2: Zero-Reload 4-Pass Split-K=2 K-Quarter (kSxWords == 512 -> <= 2,840 B SMEM <= 3 KiB!).
            // sm.sx[0..255] holds half==0 (K[0..1023], 4 rows x 64 words = seg p in 0..3),
            // sm.sx[256..511] holds half==1 (K[1024..2047], 4 rows x 64 words = seg 4+p in 4..7).
            // Four 64-thread groups (qg = tid >> 6, l64 = tid & 63) coalesce-load all 4 quarters once
            // into 8 explicit scalar VGPRs (0-LMEM), write Pass 0 directly, and swap Passes 1..3 convergently.
            const uint32_t* const xr0 = x_u32 + size_t(t_sub & 0xFFu) * 512u;
            const uint32_t q0_0 = xr0[qg * 64 + l64];
            const uint32_t q1_0 = xr0[256 + qg * 64 + l64];
            uint32_t q0_1 = 0u, q1_1 = 0u;
            uint32_t q0_2 = 0u, q1_2 = 0u;
            uint32_t q0_3 = 0u, q1_3 = 0u;
            if (m_sub >= 2) {
                const uint32_t* const xr1 = x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u;
                q0_1 = xr1[qg * 64 + l64];
                q1_1 = xr1[256 + qg * 64 + l64];
            }
            if (m_sub >= 3) {
                const uint32_t* const xr2 = x_u32 + size_t((t_sub >> 16) & 0xFFu) * 512u;
                q0_2 = xr2[qg * 64 + l64];
                q1_2 = xr2[256 + qg * 64 + l64];
            }
            if (m_sub >= 4) {
                const uint32_t* const xr3 = x_u32 + size_t((t_sub >> 24) & 0xFFu) * 512u;
                q0_3 = xr3[qg * 64 + l64];
                q1_3 = xr3[256 + qg * 64 + l64];
            }
            if (qg == 0) {
                sm.sx[0 * 64 + l64] = q0_0; sm.sx[256 + 0 * 64 + l64] = q1_0;
                if (m_sub >= 2) { sm.sx[1 * 64 + l64] = q0_1; sm.sx[256 + 1 * 64 + l64] = q1_1; }
                if (m_sub >= 3) { sm.sx[2 * 64 + l64] = q0_2; sm.sx[256 + 2 * 64 + l64] = q1_2; }
                if (m_sub >= 4) { sm.sx[3 * 64 + l64] = q0_3; sm.sx[256 + 3 * 64 + l64] = q1_3; }
            }
            __syncthreads();

            unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
            unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;

            // Wave L5 + Wave M9-B2: Ping-pong 2-deep weight prefetch (strictly 2x uint4 = 8 VGPR)
            // with local advancing pointers (preserves outer wgp/wup across R==8 chunks) + g->u SMEM GVN break.
            const uint4* wg_it = wgp;
            const uint4* wu_it = wup;
            uint4 g = wgp[0];
            uint4 u = wup[0];
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
#pragma unroll 1
                for (int k = 0; k < 2; ++k) {
                    const int ko = k * 32 + k4;
                    dp_u4_r4(g, sx_half, ko, m_sub, ag0, ag1, ag2, ag3);
                    if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }
                    asm volatile("" ::: "memory");
                    dp_u4_r4(u, sx_half, ko, m_sub, au0, au1, au2, au3);
                    if (k + 1 < 2 || p < 3) { wu_it += 256u; u = wu_it[0]; }
                }
                if (p < 3) {
                    __syncthreads();
                    if (qg == p + 1) {
                        sm.sx[0 * 64 + l64] = q0_0; sm.sx[256 + 0 * 64 + l64] = q1_0;
                        if (m_sub >= 2) { sm.sx[1 * 64 + l64] = q0_1; sm.sx[256 + 1 * 64 + l64] = q1_1; }
                        if (m_sub >= 3) { sm.sx[2 * 64 + l64] = q0_2; sm.sx[256 + 2 * 64 + l64] = q1_2; }
                        if (m_sub >= 4) { sm.sx[3 * 64 + l64] = q0_3; sm.sx[256 + 3 * 64 + l64] = q1_3; }
                    }
                    __syncthreads();
                }
            }

            // Retire K-loop sm.sx reads before reusing sm.sx[512] as 0-byte 4-lane reduction scratch.
            __syncthreads();
            u4_reduce4_u32_pair_smem(ag0, au0, sm.sx);
            if (m_sub >= 2) u4_reduce4_u32_pair_smem(ag1, au1, sm.sx);
            if (m_sub >= 3) u4_reduce4_u32_pair_smem(ag2, au2, sm.sx);
            if (m_sub >= 4) u4_reduce4_u32_pair_smem(ag3, au3, sm.sx);

            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                sm.sp.sp_g[0 * 32 + col] = ag0; sm.sp.sp_u[0 * 32 + col] = au0;
                if (m_sub >= 2) { sm.sp.sp_g[1 * 32 + col] = ag1; sm.sp.sp_u[1 * 32 + col] = au1; }
                if (m_sub >= 3) { sm.sp.sp_g[2 * 32 + col] = ag2; sm.sp.sp_u[2 * 32 + col] = au2; }
                if (m_sub >= 4) { sm.sp.sp_g[3 * 32 + col] = ag3; sm.sp.sp_u[3 * 32 + col] = au3; }
            }
            __syncthreads();

            // Wave M5-A2 + Wave M7-A: Sink epilogue metadata pointers/scalars inside `if (half == 0 && k4 == 0)`!
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = b32 * 32 + col;
                const uint8_t* ep_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[eid]);
                const uint8_t* g_ptr = is_sh ? sh_gate_base : (ep_base + gate_off);
                const uint8_t* u_ptr = is_sh ? sh_up_base : (ep_base + up_off);
                const size_t g_sc_off = is_sh ? sh_g_sc_off : gu_scales_off;
                const size_t g_su_off = is_sh ? sh_g_su_off : gu_wsums_off;
                const size_t u_sc_off = is_sh ? sh_u_sc_off : gu_scales_off;
                const size_t u_su_off = is_sh ? sh_u_su_off : gu_wsums_off;
                const float g_oscale = is_sh ? sh_g_scale : 1.0f;
                const float u_oscale = is_sh ? sh_u_scale : 1.0f;
                const float cl = is_sh ? sh_clamp : clamp_limit;
                float* const out_base = is_sh ? sh_h_buf : h_buf;
                const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
                const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
                const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
                const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
                const uint32_t wgs7 = wg_sum[row] << 7;
                const uint32_t wus7 = wu_sum[row] << 7;
                const float wgs_c = wg_sc[row] * g_oscale;
                const float wus_c = wu_sc[row] * u_oscale;

                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = x_sums[tk];
                    const float xs = x_scales[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                emit_row(int(d_sub & 0xFFu), int(t_sub & 0xFFu),
                         ag0 + sm.sp.sp_g[0 * 32 + col], au0 + sm.sp.sp_u[0 * 32 + col]);
                if (m_sub >= 2) {
                    emit_row(int((d_sub >> 8) & 0xFFu), int((t_sub >> 8) & 0xFFu),
                             ag1 + sm.sp.sp_g[1 * 32 + col], au1 + sm.sp.sp_u[1 * 32 + col]);
                }
                if (m_sub >= 3) {
                    emit_row(int((d_sub >> 16) & 0xFFu), int((t_sub >> 16) & 0xFFu),
                             ag2 + sm.sp.sp_g[2 * 32 + col], au2 + sm.sp.sp_u[2 * 32 + col]);
                }
                if (m_sub >= 4) {
                    emit_row(int((d_sub >> 24) & 0xFFu), int((t_sub >> 24) & 0xFFu),
                             ag3 + sm.sp.sp_g[3 * 32 + col], au3 + sm.sp.sp_u[3 * 32 + col]);
                }
            }
            // Convergent inter-chunk WAR barrier: half==0 finishes reading sm.sp before next chunk writes sm.sx!
            if (off + kSubR < cnt) __syncthreads();
        }
    }
}

// Wave CDM-8A + Wave X8-B1: 1-CTA-per-row (128T float4, 0-shfl) batch pre-quantizer for MoE h_buf + sh_h_buf.
// 128-bit coalesced float4 load + direct linear u4_pack4_u8 writeback eliminates sh_tmp[128], cuts 9 -> 4
// barriers, and removes 36-CTA tail wave via __launch_bounds__(128, 8) (0-ULP bit-identical!).
__global__ void __launch_bounds__(128, 8)
imma_u4_quant_h512_batch_kernel(const float* __restrict__ h_buf,
                                const float* __restrict__ sh_h_buf,
                                int rr, int n_sh,
                                uint32_t* __restrict__ h_u32_out,
                                float* __restrict__ h_sc_out,
                                uint32_t* __restrict__ h_su_out) {
    (void)n_sh;
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];
    __shared__ U4Red128Smem s_red;
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const bool is_sh = (b >= rr);
    const float* src = is_sh ? (sh_h_buf + size_t(b - rr) * 512u) : (h_buf + size_t(b) * 512u);
    const float4 v = reinterpret_cast<const float4*>(src)[tid];
    const float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    const float row_amax = u4_block_max_128_smem(am, s_red, s_wmax);
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (row_amax > 0.0f) {
        const float hinv = 127.0f / row_amax;
        packed = u4_pack4_u8(v, hinv, lsum);
    } else {
        lsum = 4u * 128u;
    }
    h_u32_out[size_t(b) * 128u + size_t(tid)] = packed;
    const uint32_t hsu = u4_block_sum_128_smem(lsum, s_red, s_wsum);
    if (tid == 0) {
        h_sc_out[b] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        h_su_out[b] = hsu;
    }
}

static void* g_moe_h_preq_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static void* g_gdn_scale_cx_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static void* g_u3_r8_16row_buf[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
constexpr size_t kU3R8_16RowScratchBytes = size_t(2) << 20;

static uint8_t* imma_moe_h_preq_scratch(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_moe_h_preq_buf[dev]) return static_cast<uint8_t*>(g_moe_h_preq_buf[dev]);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, size_t(64) << 10) == cudaSuccess && p) {
        g_moe_h_preq_buf[dev] = p;
        return static_cast<uint8_t*>(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

static uint8_t* imma_u3_r8_16row_scratch(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_u3_r8_16row_buf[dev]) return static_cast<uint8_t*>(g_u3_r8_16row_buf[dev]);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, kU3R8_16RowScratchBytes) == cudaSuccess && p) {
        g_u3_r8_16row_buf[dev] = p;
        return static_cast<uint8_t*>(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

static inline bool imma_musa_moe_down_prequant_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_PREQUANT");
        return !(v && v[0] == '0');
    }();
    return on;
}

static inline bool imma_musa_moe_down_prequant_r2_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_PREQUANT");
        // Wave X8: Default ON (=2/unset); X8 11-arm S80 ablation: b2_288 -135 us, b2_2200 -133 us, g1 +3.88 tok/s!
        return !(v && (v[0] == '0' || v[0] == '1'));
    }();
    return on;
}

// Wave X10-B1: Fail-closed toggle for PerGroup32 MoE gu -> down fusion (eliminates 40x/beat quant_h512_batch,
// 0 weight repack, 0 extra VRAM via 64 KiB imma_moe_h_preq_scratch). Default OFF until S80 A/B verified.
static inline bool imma_musa_moe_per32_h_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_PER32_H");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_PER32_H='%s' (expected 0|1)\n",
                     v);
        std::abort();
    }();
    return on;
}

// Wave X12-B1: Fail-closed toggle for 32-CTA/expert single-64-row-tile PerGroup32 MoE down kernel
// (eliminates SERIAL_TILE 2-tile loop, halves epilogue barriers, drops VGPR <= 44-48V, eliminates b2 272-CTA half-wave).
static inline bool imma_musa_moe_per32_down_r64_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_PER32_DOWN_R64");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_PER32_DOWN_R64='%s' (expected 0|1)\n",
                     v);
        std::abort();
    }();
    return on;
}

// Wave X12-B2: Fail-closed toggle for compact LPT deduplication plan (subr2 backend, R in {4, 8}).
static inline bool imma_musa_moe_compact_dedup_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MOE_COMPACT_DEDUP");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_MOE_COMPACT_DEDUP='%s' (expected 0|1)\n",
                     v);
        std::abort();
    }();
    return on;
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                          const int32_t* __restrict__ d_ids,
                                                          const float* __restrict__ h_buf,
                                                          float* __restrict__ d_buf,
                                                          size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                          int n_embd, int n, int rr,
                                                          const uint8_t* __restrict__ sh_down_base,
                                                          size_t sh_d_sc_off, size_t sh_d_su_off,
                                                          const float* __restrict__ sh_h_buf,
                                                          float* __restrict__ sh_out, float sh_d_scale,
                                                          const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                          const float* __restrict__ h_sc_preq = nullptr,
                                                          const uint32_t* __restrict__ h_su_preq = nullptr) {
    // Grid: (n_embd / 128, HAS_SHARED ? rr + 1 : rr), Block: 256.
    // Wave L5 + Wave M4-E2 + Wave M7-A: Ping-pong 2-deep (strictly 2x uint4 = 8 VGPR: w0/w1 across b64_0 & b64_1) +
    //   SMEM s_hsc/s_hsu + uint64_t dst_pack + 4-row chunking + epilogue pointer/scalar sinking +
    //   per-uint32 in-place nibble unpack + R==2 single-iteration path + __launch_bounds__(256, R==2 ? 4 : 3)!
    static_assert(R == 2 || R == 4 || R == 8);
    static_assert(!SERIAL_TILE || R == 2);
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    // Wave M10-R1a (Shared-First LPT): map Shared to blockIdx.y == 0, routed to by - 1 in [0..rr-1].
    const int by = int(blockIdx.y);
    const int a = HAS_SHARED ? ((by == 0) ? rr : (by - 1)) : by;
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);

    alignas(8) __shared__ union {
        int32_t ids[kMaxSlots];
        struct {
            struct {
                const float* wd_sc;
                const uint32_t* wd_sum;
                float* out_base;
                uint32_t dst;
                bool has1;
                float d_oscale;
            } selected;
            float hsc[kSubR];
            uint32_t hsu[kSubR];
        } ep;
    } route;
    static_assert(sizeof(route) == sizeof(int32_t) * kMaxSlots, "DOWN routing scratch must not grow");
    auto& s_ti = route.ids;
    // The first quantizer barrier retires the IDs before lane zero publishes
    // scales and sums. Keep them outside selected so its assignment preserves them.
    auto& s_ti_u = route.ep;
    auto& s_hsc = route.ep.hsc;
    auto& s_hsu = route.ep.hsu;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ U4Red128Smem s_red;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* wp0 = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * 4u * 256u + size_t(tid);

    // Both rows share the same K index in the 128-word activation slabs.
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp0[128 + off],     a1);
                a1 = __dp4a(hi, xp0[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sh_base, int ko, int m_sub,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, sh_base[0 * 128 + ko + off],     a0);
            a0 = __dp4a(hi, sh_base[0 * 128 + ko + off + 4], a0);
            if (m_sub >= 2) {
                a1 = __dp4a(lo, sh_base[1 * 128 + ko + off],     a1);
                a1 = __dp4a(hi, sh_base[1 * 128 + ko + off + 4], a1);
            }
            if (m_sub >= 3) {
                a2 = __dp4a(lo, sh_base[2 * 128 + ko + off],     a2);
                a2 = __dp4a(hi, sh_base[2 * 128 + ko + off + 4], a2);
            }
            if (m_sub >= 4) {
                a3 = __dp4a(lo, sh_base[3 * 128 + ko + off],     a3);
                a3 = __dp4a(hi, sh_base[3 * 128 + ko + off + 4], a3);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    if constexpr (R == 2) {
        const int m_sub = min(2, cnt);
        const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
        if constexpr (PREQUANT_H) {
            const int base_off = is_sh ? rr : 0;
            const int idx0 = base_off + int(d_sub & 0xFFu);
            const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
            if (tid < 128) {
                sh[tid] = h_u32_preq[size_t(idx0) * 128u + size_t(tid)];
            } else if (m_sub >= 2) {
                sh[tid] = h_u32_preq[size_t(idx1) * 128u + size_t(tid - 128)];
            }
            if (tid == 0) {
                s_hsc[0] = h_sc_preq[idx0];
                s_hsu[0] = h_su_preq[idx0];
                if (m_sub >= 2) {
                    s_hsc[1] = h_sc_preq[idx1];
                    s_hsu[1] = h_su_preq[idx1];
                }
            }
            __syncthreads(); // Retire s_ti reads before s_ti_u.selected write below!
        } else {
            const float* h_base = is_sh ? sh_h_buf : h_buf;
            float hsc = 0.0f;
            uint32_t hsu = 0u;
            u4_quant_h512_256t_smem128(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
            if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
            if (m_sub >= 2) {
                u4_quant_h512_256t_smem128(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
            }
        }
        // Resolve the epilogue once. The quantizer's reduction barrier retires
        // the routing table before it is reused, in both tile schedules.
        if (tid == 0) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf, d_sub, m_sub >= 2, is_sh ? sh_d_scale : 1.0f,
            };
        }
        __syncthreads();

        auto project = [&](int tile) {
            const bool has1 = s_ti_u.selected.has1;
            unsigned int a0_0 = 0u, a0_1 = 0u;
            unsigned int a1_0 = 0u, a1_1 = 0u;
            const uint4* wp = wp0 + size_t(tile) * 4u * 256u;
            uint4 w0 = wp[0];
            uint4 w1 = SERIAL_TILE ? uint4{} : wp[1024];
#pragma unroll 1
            for (int step = 0; step < (SERIAL_TILE ? 4 : 8); ++step) {
                const int kt = SERIAL_TILE ? step : step / 2;
                dp_u4_r2(w0, sh + kt * 32 + k4, a0_0, a0_1, has1);
                if constexpr (SERIAL_TILE) {
                    if (kt + 1 < 4) w0 = wp[(kt + 1) * 256];
                } else {
                    // Rotate weights and sums together. Eight swaps restore
                    // column order. The last two stripes require no refill.
                    w0 = w1;
                    if (kt + 1 < 4) w1 = wp[((step & 1) * 4 + kt + 1) * 256];
                    const unsigned int sum0 = a0_0, sum1 = a0_1;
                    a0_0 = a1_0; a0_1 = a1_1;
                    a1_0 = sum0; a1_1 = sum1;
                }
            }

            if constexpr (!SERIAL_TILE) {
                // Single-pass project(0): sh[256] is retired after K-loop -> reuse 256-slot sh
                // to cut 4-lane reductions from 6/12 barriers down to 3/7 barriers (0 extra SMEM, 0-ULP!).
                __syncthreads();
                sh[tid] = a0_0;
                __syncthreads();
                if ((tid & 3) == 0) a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                __syncthreads();
                sh[tid] = a1_0;
                __syncthreads();
                if ((tid & 3) == 0) a1_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                if (has1) {
                    __syncthreads();
                    sh[tid] = a0_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    __syncthreads();
                    sh[tid] = a1_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a1_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                }
            } else {
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
            }

            if (k4 == 0) {
                const volatile auto& sel = s_ti_u.selected;
                const float* wd_sc = sel.wd_sc;
                const uint32_t* wd_sum = sel.wd_sum;
                float* out_base = sel.out_base;
                const float d_oscale = sel.d_oscale;
                const uint32_t ep_d = sel.dst;
                // Stream one column's metadata at a time. Both weight tiles
                // remain in flight together in the dot-product loop above.
#pragma unroll 1
                for (int i = 0; i < (SERIAL_TILE ? 1 : 2); ++i) {
                    const int row = (b64_0 + tile + i) * 64 + (tid >> 2);
                    const uint32_t bias = wd_sum[row] << 7;
                    const float scale = wd_sc[row] * d_oscale;
                    auto emit = [&](int mi, unsigned int acc) {
                        const int dst = int((ep_d >> (8 * mi)) & 0xFFu);
                        const int32_t dot = int32_t(acc - bias - (s_hsu[mi] << 3) + (512u << 10));
                        out_base[size_t(dst) * size_t(n_embd) + row] = float(dot) * (scale * s_hsc[mi]);
                    };
                    emit(0, i == 0 ? a0_0 : a1_0);
                    if (has1) emit(1, i == 0 ? a0_1 : a1_1);
                }
            }
        };
        project(0);
        if constexpr (SERIAL_TILE) project(1);
    } else {
        const uint4* wp1 = wp0 + 4u * 256u;
        for (int off = 0; off < cnt; off += kSubR) {
            const int m_sub = min(kSubR, cnt - off);
            const uint64_t d_sub = dst_pack >> (off * 8);
            {
                const float* h_base = is_sh ? sh_h_buf : h_buf;
                float hsc = 0.0f;
                uint32_t hsu = 0u;
                u4_quant_h512_256t_smem128(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
                if (m_sub >= 2) {
                    u4_quant_h512_256t_smem128(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
                }
                if (m_sub >= 3) {
                    u4_quant_h512_256t_smem128(h_base + size_t((d_sub >> 16) & 0xFFu) * 512u, sh + 2 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[2] = hsc; s_hsu[2] = hsu; }
                }
                if (m_sub >= 4) {
                    u4_quant_h512_256t_smem128(h_base + size_t((d_sub >> 24) & 0xFFu) * 512u, sh + 3 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[3] = hsc; s_hsu[3] = hsu; }
                }
            }
            __syncthreads();

            unsigned int a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
            unsigned int a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
            uint4 w0 = wp0[0];
            uint4 w1 = wp1[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const int ko = kt * 32 + k4;
                dp_u4_r4(w0, sh, ko, m_sub, a0_0, a0_1, a0_2, a0_3);
                if (kt + 1 < 4) w0 = wp0[size_t(kt + 1) * 256u];

                dp_u4_r4(w1, sh, ko, m_sub, a1_0, a1_1, a1_2, a1_3);
                if (kt + 1 < 4) w1 = wp1[size_t(kt + 1) * 256u];
            }

            a0_0 = u4_reduce4_u32_smem128(a0_0, s_red); a1_0 = u4_reduce4_u32_smem128(a1_0, s_red);
            if (m_sub >= 2) { a0_1 = u4_reduce4_u32_smem128(a0_1, s_red); a1_1 = u4_reduce4_u32_smem128(a1_1, s_red); }
            if (m_sub >= 3) { a0_2 = u4_reduce4_u32_smem128(a0_2, s_red); a1_2 = u4_reduce4_u32_smem128(a1_2, s_red); }
            if (m_sub >= 4) { a0_3 = u4_reduce4_u32_smem128(a0_3, s_red); a1_3 = u4_reduce4_u32_smem128(a1_3, s_red); }

            if (k4 == 0) {
                const uint8_t* d_ptr = is_sh ? sh_down_base
                                             : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
                const size_t sc_off = is_sh ? sh_d_sc_off : d_scales_off;
                const size_t su_off = is_sh ? sh_d_su_off : d_wsums_off;
                float* const out_base = is_sh ? sh_out : d_buf;
                const float d_oscale = is_sh ? sh_d_scale : 1.0f;
                const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
                const int r0 = b64_0 * 64 + (tid >> 2);
                const int r1 = (b64_0 + 1) * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const uint32_t wds7_1 = wd_sum[r1] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + (512u << 10));
                    const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + (512u << 10));
                    float* out_r = out_base + size_t(dst_idx) * size_t(n_embd);
                    out_r[r0] = float(sd0) * (wds_c0 * hsc);
                    out_r[r1] = float(sd1) * (wds_c1 * hsc);
                };

                emit_pair(int(d_sub & 0xFFu), 0, a0_0, a1_0);
                if (m_sub >= 2) emit_pair(int((d_sub >> 8) & 0xFFu), 1, a0_1, a1_1);
                if (m_sub >= 3) emit_pair(int((d_sub >> 16) & 0xFFu), 2, a0_2, a1_2);
                if (m_sub >= 4) emit_pair(int((d_sub >> 24) & 0xFFu), 3, a0_3, a1_3);
            }
            // Convergent inter-chunk WAR barrier: epilogue finishes reading s_hsc/s_hsu & K-loop finishes reading sh!
            if (off + kSubR < cnt) __syncthreads();
        }
    }
}

// ============================================================================
// Wave M10-O2: Standalone SubR=2 U4 MoE Dedup Kernels for B=4/8 (R in {4, 8})
//   - On Qwen4 (256 experts, top-8), B=4/8 routed experts have mean cnt ~= 1.07..1.14
//     (>98% of routed CTAs have cnt <= 2). The kSubR=4 kernels hold 8 accumulators +
//     8 K-quarter staging VGPRs -> ~80+ VGPRs (1-Cluster on mp_21!).
//   - Keeping kSubR=2 strictly halves live accumulators & staging to <= 62 VGPR (2-Cluster!)
//     with <= 2,304 B static SMEM (<= 3 KiB 4-Cluster cliff), 0 LMEM, 0 atomics, and
//     0-ULP exact multi-chunk support for arbitrary cnt in 1..R via local wg_it/wu_it pointers!
//   - Zero changes to existing kSubR=4 kernels; opt-in via HERD_MUSA_MOE_DEDUP_SUBR2=1 for S80 A/B.
// ============================================================================
template <int R, bool HAS_SHARED, bool SPLIT_PROJ = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const int32_t* __restrict__ d_ids,
                                                    const uint32_t* __restrict__ x_u32,
                                                    const float* __restrict__ x_scales,
                                                    const uint32_t* __restrict__ x_sums,
                                                    float* __restrict__ h_buf,
                                                    size_t gate_off, size_t up_off,
                                                    size_t gu_scales_off, size_t gu_wsums_off,
                                                    int n, int rr, float clamp_limit,
                                                    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                    float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kSxWords = 512;
    constexpr int kMaxSlots = R * 8;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
    } sm;
    alignas(8) __shared__ union {
        int32_t ids[kMaxSlots];
        struct {
            const float* wg_sc;
            const uint32_t* wg_sum;
            const float* wu_sc;
            const uint32_t* wu_sum;
            float* out_base;
            const uint32_t* x_u32;
            const float* x_scales;
            const uint32_t* x_sums;
            const uint8_t* g_ptr0;
            const uint8_t* u_ptr0;
            uint64_t dst_pack;
            uint64_t tok_pack;
            float g_oscale;
            float u_oscale;
            float cl;
            int cnt;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots, "GU routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;

    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
        tok_pack = dst_pack;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        tok_pack |= uint64_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt0;
    // In the split layout each half owns one projection, not half of K.
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    const uint4* const wgp = reinterpret_cast<const uint4*>(SPLIT_PROJ && half0 == 1 ? u_ptr0 : g_ptr0) + w_base;
    const uint4* const wup = SPLIT_PROJ ? nullptr : reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    const int ko_base = kt_beg * 32 + k4_0;

    // Wait for all dedup reads before reusing the routing scratch.
    __syncthreads();
    if (tid == 0) {
        if constexpr (SPLIT_PROJ) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
                reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
                is_sh ? sh_h_buf : h_buf,
                x_u32,
                x_scales,
                x_sums,
                g_ptr0,
                u_ptr0,
                dst_pack, tok_pack,
                is_sh ? sh_g_scale : 1.0f,
                is_sh ? sh_u_scale : 1.0f,
                is_sh ? sh_clamp : clamp_limit,
                cnt,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
            s_ti[4] = int32_t(uint32_t(tok_pack & 0xFFFFFFFFULL));
            s_ti[5] = int32_t(uint32_t(tok_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off],     a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) {
            const volatile auto& sel = s_ti_u.selected;
            cnt_cur = sel.cnt;
        }
        const bool has1 = (off + 1 < cnt_cur);
        auto token_pair = [&] {
            uint64_t pack;
            if constexpr (SPLIT_PROJ) {
                const volatile auto& sel = s_ti_u.selected;
                pack = sel.tok_pack;
            } else {
                pack = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
            }
            return uint32_t((pack >> (off * 8)) & 0xFFFFu);
        };
        // Wave X9-A: In SPLIT_PROJ, defer high-half x_u32 loads until pass==0 swap (-2 VGPR: 49V -> <=46V, 0-ULP!).
        uint32_t q0_hi = 0u, q1_hi = 0u;
        {
            const uint32_t t_sub = token_pair();
            const uint32_t* x_cur = x_u32;
            if constexpr (SPLIT_PROJ) {
                const volatile auto& sel = s_ti_u.selected;
                x_cur = sel.x_u32;
            }
            const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[tid] = x0[tid];
            if constexpr (!SPLIT_PROJ) q0_hi = x0[256 + tid];
            if (has1) {
                const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[256 + tid] = x1[tid];
                if constexpr (!SPLIT_PROJ) q1_hi = x1[256 + tid];
            }
        }
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u;
        auto au = []() {
            if constexpr (SPLIT_PROJ) {
                struct EmptyAcc {};
                return EmptyAcc{};
            } else {
                struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                return PairAcc{};
            }
        }();
        // Start each chunk at the same weights.
        const uint4* wg_it = wgp;
        const uint4* wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            const volatile auto& sel = s_ti_u.selected;
            const int bx_it = int(blockIdx.x);
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = reinterpret_cast<const uint4*>(((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < kTiles; ++k) {
                const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);
                if (k + 1 < kTiles) { wg_it += 256u; g = wg_it[0]; }
                else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g = wg_it[0]; }
                if constexpr (!SPLIT_PROJ) {
                    asm volatile("" ::: "memory");
                    dp_u4_r2(u, sm.sx + ko, au.v0, au.v1, has1);
                    if (k + 1 < kTiles) { wu_it += 256u; u = wu_it[0]; }
                    else if (pass == 0) { wu_it += (9u - kTiles) * 256u; u = wu_it[0]; }
                }
            }
            if (pass == 0) {
                __syncthreads();
                if constexpr (SPLIT_PROJ) {
                    const uint32_t t_sub = token_pair();
                    const volatile auto& sel = s_ti_u.selected;
                    const uint32_t* x_cur = sel.x_u32;
                    const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
                    sm.sx[tid] = x0[256 + tid];
                    if (has1) {
                        const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                        sm.sx[256 + tid] = x1[256 + tid];
                    }
                } else {
                    sm.sx[tid] = q0_hi;
                    if (has1) sm.sx[256 + tid] = q1_hi;
                }
                __syncthreads();
            }
        }

        // Retire K-loop sm.sx reads before reusing sm.sx[512] as 0-byte 4-lane reduction scratch.
        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
        } else {
            u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx);
            if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx);
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) {
                    sm.sp.sp_g[col] = ag0;
                    sm.sp.sp_u[col] = au.v0;
                } else {
                    sm.sp.sp_u[col] = ag0;
                }
                if (has1) {
                    if constexpr (!SPLIT_PROJ) {
                        sm.sp.sp_g[32 + col] = ag1;
                        sm.sp.sp_u[32 + col] = au.v1;
                    } else {
                        sm.sp.sp_u[32 + col] = ag1;
                    }
                }
            }
            __syncthreads();

            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = (SPLIT_PROJ ? int(blockIdx.x) : b32) * 32 + col;
                uint32_t wgs7, wus7, ep_d, ep_t;
                float wgs_c, wus_c, cl;
                float* out_base;
                const uint32_t* x_sums_ep = x_sums;
                const float* x_scales_ep = x_scales;
                if constexpr (SPLIT_PROJ) {
                    const volatile auto& sel = s_ti_u.selected;
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_d = uint32_t((sel.dst_pack >> (off * 8)) & 0xFFFFu);
                    ep_t = uint32_t((sel.tok_pack >> (off * 8)) & 0xFFFFu);
                    cl = sel.cl;
                    out_base = sel.out_base;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                } else {
                    // Keep the legacy metadata loads out of the K loop.
                    int ep_eid = s_ti[0];
                    int ep_a = int(blockIdx.y);
                    asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    const uint64_t ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint64_t ep_tp = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
                    ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                    ep_t = uint32_t((ep_tp >> (off * 8)) & 0xFFFFu);
                    const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
                    const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
                    const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
                    const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
                    const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
                    const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
                    const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
                    const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
                    const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
                    cl = ep_is_sh ? sh_clamp : clamp_limit;
                    out_base = ep_is_sh ? sh_h_buf : h_buf;
                    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
                    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
                    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
                    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
                    wgs7 = wg_sum[row] << 7;
                    wus7 = wu_sum[row] << 7;
                    wgs_c = wg_sc[row] * g_oscale;
                    wus_c = wu_sc[row] * u_oscale;
                }

                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                if constexpr (SPLIT_PROJ) {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                    }
                } else {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                             ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                                 ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                    }
                }
            }
        }
        if constexpr (SPLIT_PROJ) {
            const volatile auto& sel = s_ti_u.selected;
            cnt = sel.cnt;
        }
        // Convergent inter-chunk WAR barrier: half==0 finishes reading sm.sp before next chunk writes sm.sx!
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                                const int32_t* __restrict__ d_ids,
                                                                const float* __restrict__ h_buf,
                                                                float* __restrict__ d_buf,
                                                                size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                                int n_embd, int n, int rr,
                                                                const uint8_t* __restrict__ sh_down_base,
                                                                size_t sh_d_sc_off, size_t sh_d_su_off,
                                                                const float* __restrict__ sh_h_buf,
                                                                float* __restrict__ sh_out, float sh_d_scale,
                                                                const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                                const float* __restrict__ h_sc_preq = nullptr,
                                                                const uint32_t* __restrict__ h_su_preq = nullptr) {
    static_assert(R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    // Wave M10-R1a (Shared-First LPT + 2-row Shared split): map Shared onto blockIdx.y in [0..sh_slots-1],
    // each owning <=2 rows [r0, r0+cnt) (<=1 chunk = identical work to 2-row routed dedup!); routed shifts by -sh_slots.
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    alignas(8) __shared__ union {
        int32_t ids[kMaxSlots];
        struct {
            const float* h_base;
            const float* wd_sc;
            const uint32_t* wd_sum;
            float* out_base;
            const uint8_t* d_ptr0;
            const uint32_t* h_u32_preq;
            const float* h_sc_preq;
            const uint32_t* h_su_preq;
            uint64_t dst_pack;
            float d_oscale;
            int cnt;
            int n_embd;
            int base_off;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots, "DOWN routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* const wp0 = SERIAL_TILE ? nullptr
                                         : (reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * 4u * 256u + size_t(tid));
    const uint4* const wp1 = SERIAL_TILE ? nullptr : (wp0 + 4u * 256u);

    // Wait for all dedup reads before reusing the routing scratch.
    __syncthreads();
    if (tid == 0) {
        if constexpr (SERIAL_TILE) {
            s_ti_u.selected = {
                is_sh ? sh_h_buf : h_buf,
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf,
                d_ptr0,
                h_u32_preq,
                h_sc_preq,
                h_su_preq,
                dst_pack,
                is_sh ? sh_d_scale : 1.0f,
                cnt,
                n_embd,
                is_sh ? rr : 0,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[128 + off],     a1);
                a1 = __dp4a(hi, xp[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SERIAL_TILE) {
            const volatile auto& sel = s_ti_u.selected;
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        {
            uint64_t dp_cur;
            const float* h_base;
            if constexpr (SERIAL_TILE) {
                const volatile auto& sel = s_ti_u.selected;
                dp_cur = sel.dst_pack;
                h_base = sel.h_base;
            } else {
                dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1));
                h_base = q_is_sh ? sh_h_buf : h_buf;
            }
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            if constexpr (PREQUANT_H) {
                int base_off;
                const uint32_t* hu_p;
                const float* hs_p;
                const uint32_t* hsu_p;
                if constexpr (SERIAL_TILE) {
                    const volatile auto& sel = s_ti_u.selected;
                    base_off = sel.base_off;
                    hu_p = sel.h_u32_preq;
                    hs_p = sel.h_sc_preq;
                    hsu_p = sel.h_su_preq;
                } else {
                    base_off = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                    hu_p = h_u32_preq;
                    hs_p = h_sc_preq;
                    hsu_p = h_su_preq;
                }
                const int idx0 = base_off + int(d_sub & 0xFFu);
                const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
                if (tid < 128) {
                    sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
                } else if (has1) {
                    sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
                }
                if (tid == 0) {
                    s_hsc[0] = hs_p[idx0];
                    s_hsu[0] = hsu_p[idx0];
                    if (has1) {
                        s_hsc[1] = hs_p[idx1];
                        s_hsu[1] = hsu_p[idx1];
                    }
                }
            } else {
                float hsc = 0.0f;
                uint32_t hsu = 0u;
                u4_quant_h512_256t_smem128(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
                if (has1) {
                    u4_quant_h512_256t_smem128(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
                }
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            unsigned int a0_0 = 0u, a0_1 = 0u;
            auto a1 = []() {
                if constexpr (SERIAL_TILE) {
                    struct EmptyAcc {};
                    return EmptyAcc{};
                } else {
                    struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                    return PairAcc{};
                }
            }();
            const uint4* wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                const volatile auto& sel = s_ti_u.selected;
                wp_cur = reinterpret_cast<const uint4*>(sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * 4u * 256u + size_t(tid);
            }
            const uint4* wp = wp_cur + size_t(tile) * 4u * 256u;
            const uint4* wp1_it = wp1;
            const int k4 = tid & 3;
            uint4 w0 = wp[0];
            uint4 w1;
            if constexpr (!SERIAL_TILE) w1 = wp1_it[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const int ko = kt * 32 + k4;
                const uint4 w0_next = (kt + 1 < 4) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                dp_u4_r2(w0, sh + ko, a0_0, a0_1, has1);
                w0 = w0_next;
                if constexpr (!SERIAL_TILE) {
                    const uint4 w1_next = (kt + 1 < 4) ? wp1_it[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                    dp_u4_r2(w1, sh + ko, a1.v0, a1.v1, has1);
                    w1 = w1_next;
                }
            }

            if constexpr (SERIAL_TILE) {
                if (tile == 1) {
                    // Wave X8-B1 + Wave X9-A: tile==1 is the final consumer of sh[256] in this kSubR chunk;
                    // retire sh[256] immediately after barrier #2 before completing s_red (a0_1) to cut
                    // concurrent sh/s_red live-range (49V -> <=46V, 6->3 / 3->2 barriers, +0 B SMEM, 0-ULP!).
                    __syncthreads();
                    sh[tid] = a0_0;
                    if (has1 && (tid & 1) == 0) s_red.u[tid >> 1] = a0_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    if (has1) {
                        if ((tid & 1) == 1) s_red.u[tid >> 1] += a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 1];
                    }
                } else {
                    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                    if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                }
            } else {
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                a1.v0 = u4_reduce4_u32_smem128(a1.v0, s_red);
                if (has1) a1.v1 = u4_reduce4_u32_smem128(a1.v1, s_red);
            }

            if (k4 == 0) {
                // Load the tile's scales and destination after its dot product.
                uint64_t ep_dp;
                float* out_base;
                float d_oscale;
                const float* wd_sc;
                const uint32_t* wd_sum;
                int ep_n_embd = n_embd;
                if constexpr (SERIAL_TILE) {
                    const volatile auto& sel = s_ti_u.selected;
                    ep_dp = sel.dst_pack;
                    out_base = sel.out_base;
                    d_oscale = sel.d_oscale;
                    wd_sc = sel.wd_sc;
                    wd_sum = sel.wd_sum;
                    ep_n_embd = sel.n_embd;
                } else {
                    int ep_eid = s_ti[0];
                    int ep_a = int(blockIdx.y);
                    asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint8_t* d_ptr = SERIAL_TILE ? d_ptr0 : (ep_is_sh ? sh_down_base
                                                    : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off));
                    const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
                    const size_t su_off = ep_is_sh ? sh_d_su_off : d_wsums_off;
                    out_base = ep_is_sh ? sh_out : d_buf;
                    d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                    wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                    wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
                }
                const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                const int b64_ep = SERIAL_TILE ? (int(blockIdx.x) * 2) : b64_0;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const uint32_t wds7_1 = SERIAL_TILE ? 0u : wd_sum[r1] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + (512u << 10));
                    float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = float(sd0) * (wds_c0 * hsc);
                    if constexpr (!SERIAL_TILE) {
                        const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + (512u << 10));
                        out_r[r1] = float(sd1) * (wds_c1 * hsc);
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, 0u);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, 0u);
                } else {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, a1.v0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, a1.v1);
                }
            }
        };
        if constexpr (SERIAL_TILE) {
            // Both tiles reuse the already-quantized rows.
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
                asm volatile("" : "+R"(tile) :: "memory");
                project(tile);
            }
            const volatile auto& sel = s_ti_u.selected;
            cnt = sel.cnt;
        } else {
            project(0);
        }
        // Convergent inter-chunk WAR barrier: epilogue finishes reading s_hsc/s_hsu & K-loop finishes reading sh!
        if (off + kSubR < cnt) __syncthreads();
    }
}

// ============================================================================
// Wave X12-B2: Compact LPT Plan Consumers for SubR=2 Backend (R in {4, 8})
//   - Empty duplicate slots exit via `if (cnt <= 0) return;` BEFORE any SMEM write or __syncthreads().
//   - Active slots skip d_ids -> s_ti copy + O(rr) scan + 2 initial barriers; 0-ULP vs legacy subr2.
// ============================================================================
template <int R, bool HAS_SHARED, bool SPLIT_PROJ = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                   const ImmaCompactDedupPlan* __restrict__ plan,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ h_buf,
                                                   size_t gate_off, size_t up_off,
                                                   size_t gu_scales_off, size_t gu_wsums_off,
                                                   int n, int rr, float clamp_limit,
                                                   const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                   const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                   float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kSxWords = 512;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;

    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
        tok_pack = dst_pack;
    } else {
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_pack = plan->dst_pack[a];
        tok_pack = plan->tok_pack[a];
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
    } sm;
    alignas(8) __shared__ union {
        int32_t ids[32];
        struct {
            const float* wg_sc;
            const uint32_t* wg_sum;
            const float* wu_sc;
            const uint32_t* wu_sum;
            float* out_base;
            const uint32_t* x_u32;
            const float* x_scales;
            const uint32_t* x_sums;
            const uint8_t* g_ptr0;
            const uint8_t* u_ptr0;
            uint64_t dst_pack;
            uint64_t tok_pack;
            float g_oscale;
            float u_oscale;
            float cl;
            int cnt;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * 32u, "GU plan selected scratch must stay 128 B");
    auto& s_ti = s_ti_u.ids;

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt0;
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    const uint4* const wgp = reinterpret_cast<const uint4*>(SPLIT_PROJ && half0 == 1 ? u_ptr0 : g_ptr0) + w_base;
    const uint4* const wup = SPLIT_PROJ ? nullptr : reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    const int ko_base = kt_beg * 32 + k4_0;

    if (tid == 0) {
        if constexpr (SPLIT_PROJ) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
                reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
                is_sh ? sh_h_buf : h_buf,
                x_u32,
                x_scales,
                x_sums,
                g_ptr0,
                u_ptr0,
                dst_pack, tok_pack,
                is_sh ? sh_g_scale : 1.0f,
                is_sh ? sh_u_scale : 1.0f,
                is_sh ? sh_clamp : clamp_limit,
                cnt,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
            s_ti[4] = int32_t(uint32_t(tok_pack & 0xFFFFFFFFULL));
            s_ti[5] = int32_t(uint32_t(tok_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off],     a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) {
            const volatile auto& sel = s_ti_u.selected;
            cnt_cur = sel.cnt;
        }
        const bool has1 = (off + 1 < cnt_cur);
        auto token_pair = [&] {
            uint64_t pack;
            if constexpr (SPLIT_PROJ) {
                const volatile auto& sel = s_ti_u.selected;
                pack = sel.tok_pack;
            } else {
                pack = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
            }
            return uint32_t((pack >> (off * 8)) & 0xFFFFu);
        };
        uint32_t q0_hi = 0u, q1_hi = 0u;
        {
            const uint32_t t_sub = token_pair();
            const uint32_t* x_cur = x_u32;
            if constexpr (SPLIT_PROJ) {
                const volatile auto& sel = s_ti_u.selected;
                x_cur = sel.x_u32;
            }
            const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[tid] = x0[tid];
            if constexpr (!SPLIT_PROJ) q0_hi = x0[256 + tid];
            if (has1) {
                const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[256 + tid] = x1[tid];
                if constexpr (!SPLIT_PROJ) q1_hi = x1[256 + tid];
            }
        }
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u;
        auto au = []() {
            if constexpr (SPLIT_PROJ) {
                struct EmptyAcc {};
                return EmptyAcc{};
            } else {
                struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                return PairAcc{};
            }
        }();
        const uint4* wg_it = wgp;
        const uint4* wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            const volatile auto& sel = s_ti_u.selected;
            const int bx_it = int(blockIdx.x);
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = reinterpret_cast<const uint4*>(((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < kTiles; ++k) {
                const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);
                if (k + 1 < kTiles) { wg_it += 256u; g = wg_it[0]; }
                else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g = wg_it[0]; }
                if constexpr (!SPLIT_PROJ) {
                    asm volatile("" ::: "memory");
                    dp_u4_r2(u, sm.sx + ko, au.v0, au.v1, has1);
                    if (k + 1 < kTiles) { wu_it += 256u; u = wu_it[0]; }
                    else if (pass == 0) { wu_it += (9u - kTiles) * 256u; u = wu_it[0]; }
                }
            }
            if (pass == 0) {
                __syncthreads();
                if constexpr (SPLIT_PROJ) {
                    const uint32_t t_sub = token_pair();
                    const volatile auto& sel = s_ti_u.selected;
                    const uint32_t* x_cur = sel.x_u32;
                    const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
                    sm.sx[tid] = x0[256 + tid];
                    if (has1) {
                        const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                        sm.sx[256 + tid] = x1[256 + tid];
                    }
                } else {
                    sm.sx[tid] = q0_hi;
                    if (has1) sm.sx[256 + tid] = q1_hi;
                }
                __syncthreads();
            }
        }

        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
        } else {
            u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx);
            if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx);
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) {
                    sm.sp.sp_g[col] = ag0;
                    sm.sp.sp_u[col] = au.v0;
                } else {
                    sm.sp.sp_u[col] = ag0;
                }
                if (has1) {
                    if constexpr (!SPLIT_PROJ) {
                        sm.sp.sp_g[32 + col] = ag1;
                        sm.sp.sp_u[32 + col] = au.v1;
                    } else {
                        sm.sp.sp_u[32 + col] = ag1;
                    }
                }
            }
            __syncthreads();

            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = (SPLIT_PROJ ? int(blockIdx.x) : b32) * 32 + col;
                uint32_t wgs7, wus7, ep_d, ep_t;
                float wgs_c, wus_c, cl;
                float* out_base;
                const uint32_t* x_sums_ep = x_sums;
                const float* x_scales_ep = x_scales;
                if constexpr (SPLIT_PROJ) {
                    const volatile auto& sel = s_ti_u.selected;
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_d = uint32_t((sel.dst_pack >> (off * 8)) & 0xFFFFu);
                    ep_t = uint32_t((sel.tok_pack >> (off * 8)) & 0xFFFFu);
                    cl = sel.cl;
                    out_base = sel.out_base;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                } else {
                    int ep_eid = s_ti[0];
                    int ep_a = int(blockIdx.y);
#if defined(__MUSA_ARCH__)
                    asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");
#endif
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    const uint64_t ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint64_t ep_tp = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
                    ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                    ep_t = uint32_t((ep_tp >> (off * 8)) & 0xFFFFu);
                    const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
                    const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
                    const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
                    const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
                    const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
                    const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
                    const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
                    const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
                    const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
                    cl = ep_is_sh ? sh_clamp : clamp_limit;
                    out_base = ep_is_sh ? sh_h_buf : h_buf;
                    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
                    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
                    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
                    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
                    wgs7 = wg_sum[row] << 7;
                    wus7 = wu_sum[row] << 7;
                    wgs_c = wg_sc[row] * g_oscale;
                    wus_c = wu_sc[row] * u_oscale;
                }

                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    out_base[size_t(slot_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                if constexpr (SPLIT_PROJ) {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                    }
                } else {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu),
                             ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) {
                        emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu),
                                 ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                    }
                }
            }
        }
        if constexpr (SPLIT_PROJ) {
            const volatile auto& sel = s_ti_u.selected;
            cnt = sel.cnt;
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                               const ImmaCompactDedupPlan* __restrict__ plan,
                                                               const float* __restrict__ h_buf,
                                                               float* __restrict__ d_buf,
                                                               size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                               int n_embd, int n, int rr,
                                                               const uint8_t* __restrict__ sh_down_base,
                                                               size_t sh_d_sc_off, size_t sh_d_su_off,
                                                               const float* __restrict__ sh_h_buf,
                                                               float* __restrict__ sh_out, float sh_d_scale,
                                                               const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                               const float* __restrict__ h_sc_preq = nullptr,
                                                               const uint32_t* __restrict__ h_su_preq = nullptr) {
    static_assert(R == 4 || R == 8);
    constexpr int kSubR = 2;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        cnt = plan->cnt[a];
        if (cnt <= 0) return;
        eid = plan->eid[a];
        if (eid < 0) return;
        dst_pack = plan->dst_pack[a];
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    alignas(8) __shared__ union {
        int32_t ids[32];
        struct {
            const float* h_base;
            const float* wd_sc;
            const uint32_t* wd_sum;
            float* out_base;
            const uint8_t* d_ptr0;
            const uint32_t* h_u32_preq;
            const float* h_sc_preq;
            const uint32_t* h_su_preq;
            uint64_t dst_pack;
            float d_oscale;
            int cnt;
            int n_embd;
            int base_off;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * 32u, "DOWN plan selected scratch must stay 128 B");
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    __shared__ U4Red128Smem s_red;

    const int b64_0 = bx * 2;
    const uint4* const wp0 = SERIAL_TILE ? nullptr
                                         : (reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * 4u * 256u + size_t(tid));
    const uint4* const wp1 = SERIAL_TILE ? nullptr : (wp0 + 4u * 256u);

    if (tid == 0) {
        if constexpr (SERIAL_TILE) {
            s_ti_u.selected = {
                is_sh ? sh_h_buf : h_buf,
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                reinterpret_cast<const uint32_t*>(d_ptr0 + (is_sh ? sh_d_su_off : d_wsums_off)),
                is_sh ? sh_out : d_buf,
                d_ptr0,
                h_u32_preq,
                h_sc_preq,
                h_su_preq,
                dst_pack,
                is_sh ? sh_d_scale : 1.0f,
                cnt,
                n_embd,
                is_sh ? rr : 0,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[128 + off],     a1);
                a1 = __dp4a(hi, xp[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SERIAL_TILE) {
            const volatile auto& sel = s_ti_u.selected;
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const int m_sub = min(kSubR, cnt_cur - off);
        const bool has1 = (m_sub >= 2);
        {
            uint64_t dp_cur;
            const float* h_base;
            if constexpr (SERIAL_TILE) {
                const volatile auto& sel = s_ti_u.selected;
                dp_cur = sel.dst_pack;
                h_base = sel.h_base;
            } else {
                dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1));
                h_base = q_is_sh ? sh_h_buf : h_buf;
            }
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            if constexpr (PREQUANT_H) {
                int base_off;
                const uint32_t* hu_p;
                const float* hs_p;
                const uint32_t* hsu_p;
                if constexpr (SERIAL_TILE) {
                    const volatile auto& sel = s_ti_u.selected;
                    base_off = sel.base_off;
                    hu_p = sel.h_u32_preq;
                    hs_p = sel.h_sc_preq;
                    hsu_p = sel.h_su_preq;
                } else {
                    base_off = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                    hu_p = h_u32_preq;
                    hs_p = h_sc_preq;
                    hsu_p = h_su_preq;
                }
                const int idx0 = base_off + int(d_sub & 0xFFu);
                const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
                if (tid < 128) {
                    sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
                } else if (has1) {
                    sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
                }
                if (tid == 0) {
                    s_hsc[0] = hs_p[idx0];
                    s_hsu[0] = hsu_p[idx0];
                    if (has1) {
                        s_hsc[1] = hs_p[idx1];
                        s_hsu[1] = hsu_p[idx1];
                    }
                }
            } else {
                float hsc = 0.0f;
                uint32_t hsu = 0u;
                u4_quant_h512_256t_smem128(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
                if (has1) {
                    u4_quant_h512_256t_smem128(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, s_red, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
                }
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            unsigned int a0_0 = 0u, a0_1 = 0u;
            auto a1 = []() {
                if constexpr (SERIAL_TILE) {
                    struct EmptyAcc {};
                    return EmptyAcc{};
                } else {
                    struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                    return PairAcc{};
                }
            }();
            const uint4* wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                const volatile auto& sel = s_ti_u.selected;
                wp_cur = reinterpret_cast<const uint4*>(sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * 4u * 256u + size_t(tid);
            }
            const uint4* wp = wp_cur + size_t(tile) * 4u * 256u;
            const uint4* wp1_it = wp1;
            const int k4 = tid & 3;
            uint4 w0 = wp[0];
            uint4 w1;
            if constexpr (!SERIAL_TILE) w1 = wp1_it[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const int ko = kt * 32 + k4;
                const uint4 w0_next = (kt + 1 < 4) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                dp_u4_r2(w0, sh + ko, a0_0, a0_1, has1);
                w0 = w0_next;
                if constexpr (!SERIAL_TILE) {
                    const uint4 w1_next = (kt + 1 < 4) ? wp1_it[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                    dp_u4_r2(w1, sh + ko, a1.v0, a1.v1, has1);
                    w1 = w1_next;
                }
            }

            if constexpr (SERIAL_TILE) {
                if (tile == 1) {
                    __syncthreads();
                    sh[tid] = a0_0;
                    if (has1 && (tid & 1) == 0) s_red.u[tid >> 1] = a0_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
                    if (has1) {
                        if ((tid & 1) == 1) s_red.u[tid >> 1] += a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 1];
                    }
                } else {
                    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                    if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                }
            } else {
                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);
                a1.v0 = u4_reduce4_u32_smem128(a1.v0, s_red);
                if (has1) a1.v1 = u4_reduce4_u32_smem128(a1.v1, s_red);
            }

            if (k4 == 0) {
                uint64_t ep_dp;
                float* out_base;
                float d_oscale;
                const float* wd_sc;
                const uint32_t* wd_sum;
                int ep_n_embd = n_embd;
                if constexpr (SERIAL_TILE) {
                    const volatile auto& sel = s_ti_u.selected;
                    ep_dp = sel.dst_pack;
                    out_base = sel.out_base;
                    d_oscale = sel.d_oscale;
                    wd_sc = sel.wd_sc;
                    wd_sum = sel.wd_sum;
                    ep_n_embd = sel.n_embd;
                } else {
                    int ep_eid = s_ti[0];
                    int ep_a = int(blockIdx.y);
#if defined(__MUSA_ARCH__)
                    asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");
#endif
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                                    : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
                    const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
                    const size_t su_off = ep_is_sh ? sh_d_su_off : d_wsums_off;
                    out_base = ep_is_sh ? sh_out : d_buf;
                    d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                    wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                    wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
                }
                const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                const int b64_ep = SERIAL_TILE ? (int(blockIdx.x) * 2) : b64_0;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const uint32_t wds7_1 = SERIAL_TILE ? 0u : wd_sum[r1] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, int mi, unsigned int acc0, unsigned int acc1) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + (512u << 10));
                    float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = float(sd0) * (wds_c0 * hsc);
                    if constexpr (!SERIAL_TILE) {
                        const int32_t sd1 = int32_t(acc1 - wds7_1 - (hsu << 3) + (512u << 10));
                        out_r[r1] = float(sd1) * (wds_c1 * hsc);
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, 0u);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, 0u);
                } else {
                    emit_pair(int(ep_d & 0xFFu), 0, a0_0, a1.v0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), 1, a0_1, a1.v1);
                }
            }
        };
        if constexpr (SERIAL_TILE) {
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
#if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(tile) :: "memory");
#endif
                project(tile);
            }
            const volatile auto& sel = s_ti_u.selected;
            cnt = sel.cnt;
        } else {
            project(0);
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

// ============================================================================
// Wave X10-B1: PerGroup32 MoE GU -> DOWN Fusion (R in {2, 4, 8}, 0 weight repack, 0 extra VRAM)
//   - GU emits 1 self-contained 32-elem group per CTA (b32 in [0..15]) directly into 64 KiB h_preq scratch:
//       h_u32[slot*128 + b32*8 + 0..7], h_sc[slot*16 + b32], h_bi[slot*16 + b32] = int32_t(32768 - (hsu_g << 3))
//     (+0 B SMEM via retired sm.p32 union, 0-shfl, 0-atomic, 0-LMEM, <=48 VGPR).
//   - DOWN aligns each step_w(w0.{x,y,z,w}) across k4 in [0..3] with exact 32-elem group g = kt*4 + {0..3},
//     computing on-the-fly wsu_g = __dp4a(lo/hi, 0x01010101u) without reading wd_sum, eliminating 40x/beat quant_h512_batch!
// ============================================================================
template <int R, bool HAS_SHARED, bool SPLIT_PROJ = true>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const int32_t* __restrict__ d_ids,
                                                    const uint32_t* __restrict__ x_u32,
                                                    const float* __restrict__ x_scales,
                                                    const uint32_t* __restrict__ x_sums,
                                                    uint32_t* __restrict__ h_u32_out,
                                                    float* __restrict__ h_sc_out,
                                                    int32_t* __restrict__ h_bi_out,
                                                    size_t gate_off, size_t up_off,
                                                    size_t gu_scales_off, size_t gu_wsums_off,
                                                    int n, int rr, float clamp_limit,
                                                    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                    float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kSxWords = 512;
    constexpr int kMaxSlots = R * 8;
    constexpr int kTiWords = (R * 8 > 32) ? (R * 8) : 32;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
        struct {
            float hf[kSubR][32];
            float hm[kSubR][8];
            uint32_t hsu[kSubR][8];
        } p32;
    } sm;
    static_assert(sizeof(sm) == kSxWords * sizeof(uint32_t), "GU per32 sm union must stay 2048 B");

    alignas(8) __shared__ union {
        int32_t ids[kTiWords];
        struct {
            const float* wg_sc;
            const uint32_t* wg_sum;
            const float* wu_sc;
            const uint32_t* wu_sum;
            const uint32_t* x_u32;
            const float* x_scales;
            const uint32_t* x_sums;
            const uint8_t* g_ptr0;
            const uint8_t* u_ptr0;
            uint32_t* h_u32_out;
            float* h_sc_out;
            int32_t* h_bi_out;
            uint64_t dst_pack;
            uint64_t tok_pack;
            float g_oscale;
            float u_oscale;
            float cl;
            uint32_t cnt_base;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kTiWords, "GU per32 routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;

    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
        tok_pack = dst_pack;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        tok_pack |= uint64_t(tn) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
            tok_pack = uint64_t(tok);
        }
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off;
        u_ptr0 = exp_base + up_off;
    }

    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt0;
    constexpr int kTiles = SPLIT_PROJ ? 8 : 4;
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    const uint4* const wgp = SPLIT_PROJ ? nullptr : (reinterpret_cast<const uint4*>(g_ptr0) + w_base);
    const uint4* const wup = SPLIT_PROJ ? nullptr : (reinterpret_cast<const uint4*>(u_ptr0) + w_base);
    const int ko_base = kt_beg * 32 + k4_0;

    __syncthreads();
    if (tid == 0) {
        if constexpr (SPLIT_PROJ) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off)),
                reinterpret_cast<const float*>(u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off)),
                reinterpret_cast<const uint32_t*>(u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off)),
                x_u32,
                x_scales,
                x_sums,
                g_ptr0,
                u_ptr0,
                h_u32_out,
                h_sc_out,
                h_bi_out,
                dst_pack, tok_pack,
                is_sh ? sh_g_scale : 1.0f,
                is_sh ? sh_u_scale : 1.0f,
                is_sh ? sh_clamp : clamp_limit,
                uint32_t(cnt) | (uint32_t(is_sh ? rr : 0) << 16),
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
            s_ti[4] = int32_t(uint32_t(tok_pack & 0xFFFFFFFFULL));
            s_ti[5] = int32_t(uint32_t(tok_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off],     a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        asm volatile("" ::: "memory");
        step_w(w.y, 8);
        asm volatile("" ::: "memory");
        step_w(w.z, 16);
        asm volatile("" ::: "memory");
        step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SPLIT_PROJ) {
            const volatile auto& sel = s_ti_u.selected;
            cnt_cur = int(sel.cnt_base & 0xFFFFu);
        }
        if (off >= cnt_cur) break;
        const bool has1 = (off + 1 < cnt_cur);
        auto token_pair = [&] {
            uint64_t pack;
            if constexpr (SPLIT_PROJ) {
                const volatile auto& sel = s_ti_u.selected;
                pack = sel.tok_pack;
            } else {
                pack = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
            }
            return uint32_t((pack >> (off * 8)) & 0xFFFFu);
        };
        uint32_t q0_hi = 0u, q1_hi = 0u;
        {
            const uint32_t t_sub = token_pair();
            const uint32_t* x_cur = x_u32;
            if constexpr (SPLIT_PROJ) {
                const volatile auto& sel = s_ti_u.selected;
                x_cur = sel.x_u32;
            }
            const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[tid] = x0[tid];
            if constexpr (!SPLIT_PROJ) q0_hi = x0[256 + tid];
            if (has1) {
                const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[256 + tid] = x1[tid];
                if constexpr (!SPLIT_PROJ) q1_hi = x1[256 + tid];
            }
        }
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u;
        auto au = []() {
            if constexpr (SPLIT_PROJ) {
                struct EmptyAcc {};
                return EmptyAcc{};
            } else {
                struct PairAcc { unsigned int v0 = 0u, v1 = 0u; };
                return PairAcc{};
            }
        }();
        const uint4* wg_it = wgp;
        const uint4* wu_it = wup;
        if constexpr (SPLIT_PROJ) {
            const volatile auto& sel = s_ti_u.selected;
            const int bx_it = int(blockIdx.x);
            const int lane_it = (bx_it & 1) * 128 + (tid & 127);
            const size_t wb_it = size_t(bx_it >> 1) * 16u * 256u + size_t(lane_it);
            wg_it = reinterpret_cast<const uint4*>(((tid >> 7) == 1) ? sel.u_ptr0 : sel.g_ptr0) + wb_it;
        }
        uint4 g = wg_it[0];
        uint4 u;
        if constexpr (!SPLIT_PROJ) u = wu_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < kTiles; ++k) {
                const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);
                if (k + 1 < kTiles) { wg_it += 256u; g = wg_it[0]; }
                else if (pass == 0) { wg_it += (9u - kTiles) * 256u; g = wg_it[0]; }
                if constexpr (!SPLIT_PROJ) {
                    asm volatile("" ::: "memory");
                    dp_u4_r2(u, sm.sx + ko, au.v0, au.v1, has1);
                    if (k + 1 < kTiles) { wu_it += 256u; u = wu_it[0]; }
                    else if (pass == 0) { wu_it += (9u - kTiles) * 256u; u = wu_it[0]; }
                }
            }
            if (pass == 0) {
                __syncthreads();
                if constexpr (SPLIT_PROJ) {
                    const uint32_t t_sub = token_pair();
                    const volatile auto& sel = s_ti_u.selected;
                    const uint32_t* x_cur = sel.x_u32;
                    const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
                    sm.sx[tid] = x0[256 + tid];
                    if (has1) {
                        const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                        sm.sx[256 + tid] = x1[256 + tid];
                    }
                } else {
                    sm.sx[tid] = q0_hi;
                    if (has1) sm.sx[256 + tid] = q1_hi;
                }
                __syncthreads();
            }
        }

        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
        } else {
            u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx);
            if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx);
        }

        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) {
                    sm.sp.sp_g[col] = ag0;
                    sm.sp.sp_u[col] = au.v0;
                } else {
                    sm.sp.sp_u[col] = ag0;
                }
                if (has1) {
                    if constexpr (!SPLIT_PROJ) {
                        sm.sp.sp_g[32 + col] = ag1;
                        sm.sp.sp_u[32 + col] = au.v1;
                    } else {
                        sm.sp.sp_u[32 + col] = ag1;
                    }
                }
            }
            __syncthreads();

            float v0 = 0.0f;
            float v1 = 0.0f;
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = (SPLIT_PROJ ? int(blockIdx.x) : b32) * 32 + col;
                uint32_t wgs7, wus7, ep_t;
                float wgs_c, wus_c, cl;
                const uint32_t* x_sums_ep = x_sums;
                const float* x_scales_ep = x_scales;
                if constexpr (SPLIT_PROJ) {
                    const volatile auto& sel = s_ti_u.selected;
                    wgs7 = sel.wg_sum[row] << 7;
                    wgs_c = sel.wg_sc[row] * sel.g_oscale;
                    wus7 = sel.wu_sum[row] << 7;
                    wus_c = sel.wu_sc[row] * sel.u_oscale;
                    ep_t = uint32_t((sel.tok_pack >> (off * 8)) & 0xFFFFu);
                    cl = sel.cl;
                    x_sums_ep = sel.x_sums;
                    x_scales_ep = sel.x_scales;
                } else {
                    const int ep_eid = s_ti[0];
                    const int ep_a = int(blockIdx.y);
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    const uint64_t ep_tp = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);
                    ep_t = uint32_t((ep_tp >> (off * 8)) & 0xFFFFu);
                    const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
                    const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
                    const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
                    const size_t g_sc_off = ep_is_sh ? sh_g_sc_off : gu_scales_off;
                    const size_t g_su_off = ep_is_sh ? sh_g_su_off : gu_wsums_off;
                    const size_t u_sc_off = ep_is_sh ? sh_u_sc_off : gu_scales_off;
                    const size_t u_su_off = ep_is_sh ? sh_u_su_off : gu_wsums_off;
                    const float g_oscale = ep_is_sh ? sh_g_scale : 1.0f;
                    const float u_oscale = ep_is_sh ? sh_u_scale : 1.0f;
                    cl = ep_is_sh ? sh_clamp : clamp_limit;
                    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
                    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
                    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
                    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);
                    wgs7 = wg_sum[row] << 7;
                    wus7 = wu_sum[row] << 7;
                    wgs_c = wg_sc[row] * g_oscale;
                    wus_c = wu_sc[row] * u_oscale;
                }

                auto eval_swiglu = [&](int tk, unsigned int dg, unsigned int du) -> float {
                    const uint32_t xsu = x_sums_ep[tk];
                    const float xs = x_scales_ep[tk];
                    const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10));
                    const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + (2048u << 10));
                    float gv = float(sg_i) * (wgs_c * xs);
                    float uv = float(su_i) * (wus_c * xs);
                    if (cl > 0.0f) {
                        gv = fminf(gv, cl);
                        uv = fminf(fmaxf(uv, -cl), cl);
                    }
                    return (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };

                if constexpr (SPLIT_PROJ) {
                    v0 = eval_swiglu(int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) v1 = eval_swiglu(int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                } else {
                    v0 = eval_swiglu(int(ep_t & 0xFFu), ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) v1 = eval_swiglu(int((ep_t >> 8) & 0xFFu), ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                }
            }

            // Retire sm.sp reads before writing sm.p32 (same union, +0 B SMEM, 0 WAR!).
            __syncthreads();
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                sm.p32.hf[0][col] = v0;
                if (has1) sm.p32.hf[1][col] = v1;
            }
            __syncthreads();

            const int n_q = has1 ? 16 : 8;
            if (tid < n_q) {
                const int mi = tid >> 3;
                const int w8 = tid & 7;
                const float* pf = &sm.p32.hf[mi][w8 * 4];
                sm.p32.hm[mi][w8] = fmaxf(fmaxf(fabsf(pf[0]), fabsf(pf[1])),
                                          fmaxf(fabsf(pf[2]), fabsf(pf[3])));
            }
            __syncthreads();

            if (tid < n_q) {
                const int mi = tid >> 3;
                const int w8 = tid & 7;
                const float* hm = sm.p32.hm[mi];
                const float amax = fmaxf(fmaxf(fmaxf(hm[0], hm[1]), fmaxf(hm[2], hm[3])),
                                         fmaxf(fmaxf(hm[4], hm[5]), fmaxf(hm[6], hm[7])));
                uint32_t qword = 0x80808080u;
                uint32_t lsum = 512u;
                if (amax > 0.0f) {
                    const float* pf = &sm.p32.hf[mi][w8 * 4];
                    lsum = 0u;
                    qword = u4_pack4_u8(float4{pf[0], pf[1], pf[2], pf[3]}, 127.0f / amax, lsum);
                }
                uint64_t dp_w;
                int base_w;
                uint32_t* hu_out = h_u32_out;
                if constexpr (SPLIT_PROJ) {
                    const volatile auto& sel = s_ti_u.selected;
                    dp_w = sel.dst_pack;
                    base_w = int(sel.cnt_base >> 16);
                    hu_out = sel.h_u32_out;
                } else {
                    dp_w = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    base_w = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                }
                const int slot = base_w + int((dp_w >> ((off + mi) * 8)) & 0xFFu);
                hu_out[size_t(slot) * 128u + size_t(int(blockIdx.x)) * 8u + size_t(w8)] = qword;
                sm.p32.hsu[mi][w8] = lsum;
            }
            __syncthreads();

            if (tid < (has1 ? 2 : 1)) {
                const int mi = tid;
                const float* hm = sm.p32.hm[mi];
                const float amax = fmaxf(fmaxf(fmaxf(hm[0], hm[1]), fmaxf(hm[2], hm[3])),
                                         fmaxf(fmaxf(hm[4], hm[5]), fmaxf(hm[6], hm[7])));
                const uint32_t* hs = sm.p32.hsu[mi];
                const uint32_t hsu_g = ((hs[0] + hs[1]) + (hs[2] + hs[3])) +
                                       ((hs[4] + hs[5]) + (hs[6] + hs[7]));
                uint64_t dp_w;
                int base_w;
                float* hsc_out = h_sc_out;
                int32_t* hbi_out = h_bi_out;
                if constexpr (SPLIT_PROJ) {
                    const volatile auto& sel = s_ti_u.selected;
                    dp_w = sel.dst_pack;
                    base_w = int(sel.cnt_base >> 16);
                    hsc_out = sel.h_sc_out;
                    hbi_out = sel.h_bi_out;
                } else {
                    dp_w = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    base_w = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                }
                const int slot = base_w + int((dp_w >> ((off + mi) * 8)) & 0xFFu);
                hsc_out[size_t(slot) * 16u + size_t(int(blockIdx.x))] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                hbi_out[size_t(slot) * 16u + size_t(int(blockIdx.x))] = int32_t(32768u - (hsu_g << 3));
            }
        }
        if constexpr (SPLIT_PROJ) {
            const volatile auto& sel = s_ti_u.selected;
            cnt = int(sel.cnt_base & 0xFFFFu);
        }
        // Convergent inter-chunk WAR barrier: epilogue finishes reading sm.p32 before next chunk writes sm.sx!
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = true>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const int32_t* __restrict__ d_ids,
                                                    const uint32_t* __restrict__ h_u32_in,
                                                    const float* __restrict__ h_sc_in,
                                                    const int32_t* __restrict__ h_bi_in,
                                                    float* __restrict__ d_buf,
                                                    size_t down_off, size_t d_scales_off,
                                                    int n_embd, int n, int rr,
                                                    const uint8_t* __restrict__ sh_down_base,
                                                    size_t sh_d_sc_off,
                                                    float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    constexpr int kTiWords = (R * 8 > 32) ? (R * 8) : 32;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    alignas(8) __shared__ union {
        int32_t ids[kTiWords];
        struct {
            const float* wd_sc;
            float* out_base;
            const uint8_t* d_ptr0;
            const uint32_t* h_u32_in;
            const float* h_sc_in;
            const int32_t* h_bi_in;
            uint64_t dst_pack;
            float d_oscale;
            int cnt;
            int n_embd;
            int base_off;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kTiWords, "DOWN per32 routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_hsc[kSubR][16];
    __shared__ int32_t s_hbi[kSubR][16];
    __shared__ U4Red128Smem s_red;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* const wp0 = SERIAL_TILE ? nullptr
                                         : (reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * 4u * 256u + size_t(tid));
    const uint4* const wp1 = SERIAL_TILE ? nullptr : (wp0 + 4u * 256u);

    __syncthreads();
    if (tid == 0) {
        if constexpr (SERIAL_TILE) {
            s_ti_u.selected = {
                reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
                is_sh ? sh_out : d_buf,
                d_ptr0,
                h_u32_in,
                h_sc_in,
                h_bi_in,
                dst_pack,
                is_sh ? sh_d_scale : 1.0f,
                cnt,
                n_embd,
                is_sh ? rr : 0,
            };
        } else {
            s_ti_u.ids[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
    }
    __syncthreads();

    auto dp_u4_per32 = [&](const uint4& w, const uint32_t* xp, int g_base,
                           float& f0, float& f1, bool has1, int lane_k4) {
        auto step_w = [&](uint32_t ww, int off, int g) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            uint32_t wsu_g = __dp4a(lo, 0x01010101u, 0u);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            const uint32_t wsu7 = wsu_g << 7;
            uint32_t d0 = __dp4a(lo, xp[off], 0u);
            d0 = __dp4a(hi, xp[off + 4], d0);
            const int32_t c0 = int32_t(d0 - wsu7) + ((lane_k4 == 0) ? s_hbi[0][g] : 0);
            f0 = fmaf(float(c0), s_hsc[0][g], f0);
            if (has1) {
                uint32_t d1 = __dp4a(lo, xp[128 + off], 0u);
                d1 = __dp4a(hi, xp[128 + off + 4], d1);
                const int32_t c1 = int32_t(d1 - wsu7) + ((lane_k4 == 0) ? s_hbi[1][g] : 0);
                f1 = fmaf(float(c1), s_hsc[1][g], f1);
            }
        };
        step_w(w.x, 0, g_base + 0);
        asm volatile("" ::: "memory");
        step_w(w.y, 8, g_base + 1);
        asm volatile("" ::: "memory");
        step_w(w.z, 16, g_base + 2);
        asm volatile("" ::: "memory");
        step_w(w.w, 24, g_base + 3);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur = cnt;
        if constexpr (SERIAL_TILE) {
            const volatile auto& sel = s_ti_u.selected;
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const bool has1 = (off + 1 < cnt_cur);
        {
            uint64_t dp_cur;
            int base_off;
            const uint32_t* hu_p;
            const float* hs_p;
            const int32_t* hb_p;
            if constexpr (SERIAL_TILE) {
                const volatile auto& sel = s_ti_u.selected;
                dp_cur = sel.dst_pack;
                base_off = sel.base_off;
                hu_p = sel.h_u32_in;
                hs_p = sel.h_sc_in;
                hb_p = sel.h_bi_in;
            } else {
                dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                base_off = (HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1))) ? rr : 0;
                hu_p = h_u32_in;
                hs_p = h_sc_in;
                hb_p = h_bi_in;
            }
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            const int idx0 = base_off + int(d_sub & 0xFFu);
            const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
            if (tid < 128) {
                sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
            } else if (has1) {
                sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
            }
            if (tid < 16) {
                s_hsc[0][tid] = hs_p[size_t(idx0) * 16u + size_t(tid)];
                s_hbi[0][tid] = hb_p[size_t(idx0) * 16u + size_t(tid)];
            } else if (has1 && tid < 32) {
                const int g = tid - 16;
                s_hsc[1][g] = hs_p[size_t(idx1) * 16u + size_t(g)];
                s_hbi[1][g] = hb_p[size_t(idx1) * 16u + size_t(g)];
            }
        }
        __syncthreads();

        auto project = [&](int tile) {
            float a0_0 = 0.0f, a0_1 = 0.0f;
            auto a1 = []() {
                if constexpr (SERIAL_TILE) {
                    struct EmptyAcc {};
                    return EmptyAcc{};
                } else {
                    struct PairAcc { float v0 = 0.0f, v1 = 0.0f; };
                    return PairAcc{};
                }
            }();
            const uint4* wp_cur = wp0;
            if constexpr (SERIAL_TILE) {
                const volatile auto& sel = s_ti_u.selected;
                wp_cur = reinterpret_cast<const uint4*>(sel.d_ptr0) +
                         size_t(int(blockIdx.x) * 2) * 4u * 256u + size_t(tid);
            }
            const uint4* wp = wp_cur + size_t(tile) * 4u * 256u;
            const uint4* wp1_it = wp1;
            const int lane_k4 = tid & 3;
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const int ko = kt * 32 + lane_k4;
                const int g_base = kt * 4;
                const uint4 w0 = wp[0];
                wp += 256u;
                dp_u4_per32(w0, sh + ko, g_base, a0_0, a0_1, has1, lane_k4);
                if constexpr (!SERIAL_TILE) {
                    const uint4 w1 = wp1_it[0];
                    wp1_it += 256u;
                    dp_u4_per32(w1, sh + ko, g_base, a1.v0, a1.v1, has1, lane_k4);
                }
            }

            if constexpr (SERIAL_TILE) {
                if (tile == 1) {
                    __syncthreads();
                    float* sh_f = reinterpret_cast<float*>(sh);
                    sh_f[tid] = a0_0;
                    if (has1 && (tid & 1) == 0) s_red.f[tid >> 1] = a0_1;
                    __syncthreads();
                    if ((tid & 3) == 0) a0_0 = (sh_f[tid] + sh_f[tid + 1]) + (sh_f[tid + 2] + sh_f[tid + 3]);
                    if (has1) {
                        if ((tid & 1) == 1) s_red.f[tid >> 1] += a0_1;
                        __syncthreads();
                        if ((tid & 3) == 0) a0_1 = s_red.f[tid >> 1] + s_red.f[(tid >> 1) + 1];
                    }
                } else {
                    a0_0 = u4_reduce4_f32_smem128(a0_0, s_red);
                    if (has1) a0_1 = u4_reduce4_f32_smem128(a0_1, s_red);
                }
            } else {
                a0_0 = u4_reduce4_f32_smem128(a0_0, s_red);
                if (has1) a0_1 = u4_reduce4_f32_smem128(a0_1, s_red);
                a1.v0 = u4_reduce4_f32_smem128(a1.v0, s_red);
                if (has1) a1.v1 = u4_reduce4_f32_smem128(a1.v1, s_red);
            }

            if (lane_k4 == 0) {
                uint64_t ep_dp;
                float* out_base;
                float d_oscale;
                const float* wd_sc;
                int ep_n_embd = n_embd;
                if constexpr (SERIAL_TILE) {
                    const volatile auto& sel = s_ti_u.selected;
                    ep_dp = sel.dst_pack;
                    out_base = sel.out_base;
                    d_oscale = sel.d_oscale;
                    wd_sc = sel.wd_sc;
                    ep_n_embd = sel.n_embd;
                } else {
                    const int ep_eid = s_ti[0];
                    const int ep_a = int(blockIdx.y);
                    const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                    ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                    const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                                    : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
                    const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
                    out_base = ep_is_sh ? sh_out : d_buf;
                    d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                    wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                }
                const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                const int b64_ep = SERIAL_TILE ? (int(blockIdx.x) * 2) : b64_0;
                const int r0 = (b64_ep + tile) * 64 + (tid >> 2);
                const int r1 = (b64_ep + 1) * 64 + (tid >> 2);
                const float wds_c0 = wd_sc[r0] * d_oscale;
                const float wds_c1 = SERIAL_TILE ? 0.0f : wd_sc[r1] * d_oscale;

                auto emit_pair = [&](int dst_idx, float acc0, float acc1) {
                    float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                    out_r[r0] = acc0 * wds_c0;
                    if constexpr (!SERIAL_TILE) {
                        out_r[r1] = acc1 * wds_c1;
                    }
                };

                if constexpr (SERIAL_TILE) {
                    emit_pair(int(ep_d & 0xFFu), a0_0, 0.0f);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), a0_1, 0.0f);
                } else {
                    emit_pair(int(ep_d & 0xFFu), a0_0, a1.v0);
                    if (has1) emit_pair(int((ep_d >> 8) & 0xFFu), a0_1, a1.v1);
                }
            }
        };
        if constexpr (SERIAL_TILE) {
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
#if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(tile) :: "memory");
#endif
                project(tile);
            }
            const volatile auto& sel = s_ti_u.selected;
            cnt = sel.cnt;
        } else {
            project(0);
        }
        // Convergent inter-chunk WAR barrier: K-loop/epilogue finishes reading sh/s_hsc/s_hbi before next chunk!
        if (off + kSubR < cnt) __syncthreads();
    }
}

// Wave X12-B1: 32-CTA/expert single-64-row-tile PerGroup32 MoE dedup Down kernel (0 SERIAL_TILE,
// 2 FP32 accumulators, 1,920/2,048 B SMEM, 0-shfl/0-atomic/0-LMEM, b2=544 CTAs=17.00 exact full waves).
template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel(const void* const* __restrict__ d_slots_layer,
                                                  const int32_t* __restrict__ d_ids,
                                                  const uint32_t* __restrict__ h_u32_in,
                                                  const float* __restrict__ h_sc_in,
                                                  const int32_t* __restrict__ h_bi_in,
                                                  float* __restrict__ d_buf,
                                                  size_t down_off, size_t d_scales_off,
                                                  int n_embd, int n, int rr,
                                                  const uint8_t* __restrict__ sh_down_base,
                                                  size_t sh_d_sc_off,
                                                  float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    constexpr int kTiWords = (R * 8 > 32) ? (R * 8) : 32;
    const int bx = int(blockIdx.x);
    const int b64 = bx;
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    alignas(8) __shared__ union {
        int32_t ids[kTiWords];
        struct {
            const float* wd_sc;
            float* out_base;
            const uint8_t* d_ptr0;
            const uint32_t* h_u32_in;
            const float* h_sc_in;
            const int32_t* h_bi_in;
            uint64_t dst_pack;
            float d_oscale;
            int cnt;
            int n_embd;
            int base_off;
        } selected;
    } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kTiWords, "DOWN per32 r64 routing scratch must not grow");
    auto& s_ti = s_ti_u.ids;
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_hsc[kSubR][16];
    __shared__ int32_t s_hbi[kSubR][16];
    __shared__ U4Red128Smem s_red;

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti_u.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    __syncthreads();
    if (tid == 0) {
        s_ti_u.selected = {
            reinterpret_cast<const float*>(d_ptr0 + (is_sh ? sh_d_sc_off : d_scales_off)),
            is_sh ? sh_out : d_buf,
            d_ptr0,
            h_u32_in,
            h_sc_in,
            h_bi_in,
            dst_pack,
            is_sh ? sh_d_scale : 1.0f,
            cnt,
            n_embd,
            is_sh ? rr : 0,
        };
    }
    __syncthreads();

    auto dp_u4_per32 = [&](const uint4& w, const uint32_t* xp, int g_base,
                           float& f0, float& f1, bool has1, int lane_k4) {
        auto step_w = [&](uint32_t ww, int off, int g) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            uint32_t wsu_g = __dp4a(lo, 0x01010101u, 0u);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            const uint32_t wsu7 = wsu_g << 7;
            uint32_t d0 = __dp4a(lo, xp[off], 0u);
            d0 = __dp4a(hi, xp[off + 4], d0);
            const int32_t c0 = int32_t(d0 - wsu7) + ((lane_k4 == 0) ? s_hbi[0][g] : 0);
            f0 = fmaf(float(c0), s_hsc[0][g], f0);
            if (has1) {
                uint32_t d1 = __dp4a(lo, xp[128 + off], 0u);
                d1 = __dp4a(hi, xp[128 + off + 4], d1);
                const int32_t c1 = int32_t(d1 - wsu7) + ((lane_k4 == 0) ? s_hbi[1][g] : 0);
                f1 = fmaf(float(c1), s_hsc[1][g], f1);
            }
        };
        step_w(w.x, 0, g_base + 0);
        asm volatile("" ::: "memory");
        step_w(w.y, 8, g_base + 1);
        asm volatile("" ::: "memory");
        step_w(w.z, 16, g_base + 2);
        asm volatile("" ::: "memory");
        step_w(w.w, 24, g_base + 3);
    };

#pragma unroll 1
    for (int off = 0; ; off += kSubR) {
        int cnt_cur;
        {
            const volatile auto& sel = s_ti_u.selected;
            cnt_cur = sel.cnt;
        }
        if (off >= cnt_cur) break;
        const bool has1 = (off + 1 < cnt_cur);
        {
            const volatile auto& sel = s_ti_u.selected;
            const uint64_t dp_cur = sel.dst_pack;
            const int base_off = sel.base_off;
            const uint32_t* hu_p = sel.h_u32_in;
            const float* hs_p = sel.h_sc_in;
            const int32_t* hb_p = sel.h_bi_in;
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            const int idx0 = base_off + int(d_sub & 0xFFu);
            const int idx1 = base_off + int((d_sub >> 8) & 0xFFu);
            if (tid < 128) {
                sh[tid] = hu_p[size_t(idx0) * 128u + size_t(tid)];
            } else if (has1) {
                sh[tid] = hu_p[size_t(idx1) * 128u + size_t(tid - 128)];
            }
            if (tid < 16) {
                s_hsc[0][tid] = hs_p[size_t(idx0) * 16u + size_t(tid)];
                s_hbi[0][tid] = hb_p[size_t(idx0) * 16u + size_t(tid)];
            } else if (has1 && tid < 32) {
                const int g = tid - 16;
                s_hsc[1][g] = hs_p[size_t(idx1) * 16u + size_t(g)];
                s_hbi[1][g] = hb_p[size_t(idx1) * 16u + size_t(g)];
            }
        }
        __syncthreads();

        float a0_0 = 0.0f, a0_1 = 0.0f;
        const uint4* wp;
        {
            const volatile auto& sel = s_ti_u.selected;
            wp = reinterpret_cast<const uint4*>(sel.d_ptr0) +
                 size_t(b64) * 4u * 256u + size_t(tid);
        }
        const int lane_k4 = tid & 3;
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int ko = kt * 32 + lane_k4;
            const int g_base = kt * 4;
            const uint4 w0 = wp[0];
            wp += 256u;
            dp_u4_per32(w0, sh + ko, g_base, a0_0, a0_1, has1, lane_k4);
        }

        __syncthreads();
        float* sh_f = reinterpret_cast<float*>(sh);
        sh_f[tid] = a0_0;
        if (has1 && (tid & 1) == 0) s_red.f[tid >> 1] = a0_1;
        __syncthreads();
        if ((tid & 3) == 0) a0_0 = (sh_f[tid] + sh_f[tid + 1]) + (sh_f[tid + 2] + sh_f[tid + 3]);
        if (has1) {
            if ((tid & 1) == 1) s_red.f[tid >> 1] += a0_1;
            __syncthreads();
            if ((tid & 3) == 0) a0_1 = s_red.f[tid >> 1] + s_red.f[(tid >> 1) + 1];
        }

        if (lane_k4 == 0) {
            const volatile auto& sel = s_ti_u.selected;
            const uint64_t ep_dp = sel.dst_pack;
            float* const out_base = sel.out_base;
            const float d_oscale = sel.d_oscale;
            const float* const wd_sc = sel.wd_sc;
            const int ep_n_embd = sel.n_embd;
            const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
            const int r0 = b64 * 64 + (tid >> 2);
            const float wds_c0 = wd_sc[r0] * d_oscale;

            auto emit_row = [&](int dst_idx, float acc0) {
                float* out_r = out_base + size_t(dst_idx) * size_t(ep_n_embd);
                out_r[r0] = acc0 * wds_c0;
            };
            emit_row(int(ep_d & 0xFFu), a0_0);
            if (has1) emit_row(int((ep_d >> 8) & 0xFFu), a0_1);
        }
        // Note: When a next chunk exists (off + 2 < cnt_cur), has1 is strictly true and the convergent
        // __syncthreads() inside `if (has1)` already separates all sh/s_hsc/s_hbi reads from next chunk writes,
        // while s_red.f is separated by two syncs before its next write -> 0 WAR/RAW/WAW without an extra sync!
    }
}

// Wave M10-S3: Unified 64-row Full-Wave U4 MoE Dedup Down Kernel (R in {2, 4, 8}, 16 -> 32 CTAs/expert).
//   - Grid: (n_embd / 64, y_dn_r64) x 256T:
//       B=2 (n=2, rr=16, sh_slots=1): y=17 -> 32*17 =  544 CTAs = 17.00 exact waves (eliminates 17th-expert half-wave!)
//       B=4 (n=4, rr=32, sh_slots=2): y=34 -> 32*34 = 1088 CTAs = 34.00 exact waves
//       B=8 (n=8, rr=64, sh_slots=4): y=68 -> 32*68 = 2176 CTAs = 68.00 exact waves
//   - Single b64 = blockIdx.x (no wp1/a1_0/a1_1/r1), 2-deep weight ping-pong (w_cur/w_nxt),
//     Shared-First LPT + 2-row Shared split, kSubR=2, 0 B LMEM, 0 atomics, SMEM <= 1,360 B (+meta <= 1.9 KiB).
//   - R==2 takes single-pass fast path (targets <=48 VGPR, 4-Cluster full residency);
//     R==4/8 parks eid/cnt/dst_pack in retired s_ti[0..3] + "+R" anti-LICM barrier (targets <=64 VGPR).
template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                        const int32_t* __restrict__ d_ids,
                                                        const float* __restrict__ h_buf,
                                                        float* __restrict__ d_buf,
                                                        size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                        int n_embd, int n, int rr,
                                                        const uint8_t* __restrict__ sh_down_base,
                                                        size_t sh_d_sc_off, size_t sh_d_su_off,
                                                        const float* __restrict__ sh_h_buf,
                                                        float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ int32_t s_ti[kMaxSlots];
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int r0_sh = by * 2;
        cnt = min(2, n - r0_sh);
        if (cnt <= 0) return;
        dst_pack = uint64_t(r0_sh) | (uint64_t(r0_sh + 1) << 8);
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) {
            if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        }
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
            cnt = 1;
            dst_pack = uint64_t(a);
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (s_ti[tn * 8 + s] == eid) {
                        const int da = tn * 8 + s;
                        dst_pack |= uint64_t(da) << (cnt * 8);
                        ++cnt;
                        break;
                    }
                }
            }
        } else {
            cnt = 1;
            dst_pack = uint64_t(a);
        }
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr0 = exp_base + down_off;
    }

    const int k4 = tid & 3;
    const uint4* const wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(bx) * 4u * 256u + size_t(tid);

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off],     a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[128 + off],     a1);
                a1 = __dp4a(hi, xp[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };

    if constexpr (R == 2) {
        const int m_sub = min(kSubR, cnt);
        const bool has1 = (m_sub >= 2);
        const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
        {
            const float* h_base = is_sh ? sh_h_buf : h_buf;
            float hsc = 0.0f;
            uint32_t hsu = 0u;
            u4_quant_h512_256t(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
            if (has1) {
                u4_quant_h512_256t(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, tid, hsc, hsu);
                if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
            }
        }
        __syncthreads();

        unsigned int a0_0 = 0u, a0_1 = 0u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
            dp_u4_r2(w_cur, sh + kt * 32 + k4, a0_0, a0_1, has1);
            w_cur = w_nxt;
        }

        a0_0 = shfl4(a0_0);
        if (has1) a0_1 = shfl4(a0_1);

        if (k4 == 0) {
            const uint8_t* d_ptr = is_sh ? sh_down_base
                                         : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
            const size_t sc_off = is_sh ? sh_d_sc_off : d_scales_off;
            const size_t su_off = is_sh ? sh_d_su_off : d_wsums_off;
            float* const out_base = is_sh ? sh_out : d_buf;
            const float d_oscale = is_sh ? sh_d_scale : 1.0f;
            const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
            const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
            const int r0 = bx * 64 + (tid >> 2);
            const uint32_t wds7_0 = wd_sum[r0] << 7;
            const float wds_c0 = wd_sc[r0] * d_oscale;

            auto emit_one = [&](int dst_idx, int mi, unsigned int acc0) {
                const uint32_t hsu = s_hsu[mi];
                const float hsc = s_hsc[mi];
                const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + (512u << 10));
                out_base[size_t(dst_idx) * size_t(n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * hsc);
            };

            emit_one(int(d_sub & 0xFFu), 0, a0_0);
            if (has1) emit_one(int((d_sub >> 8) & 0xFFu), 1, a0_1);
        }
    } else {
        // Park CTA-uniform eid/cnt/dst_pack into retired s_ti[0..3] across multi-chunk loop.
        __syncthreads();
        if (tid == 0) {
            s_ti[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
        __syncthreads();

#pragma unroll 1
        for (int off = 0; off < cnt; off += kSubR) {
            const int m_sub = min(kSubR, cnt - off);
            const bool has1 = (m_sub >= 2);
            {
                const uint64_t dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
                const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1));
                const float* h_base = q_is_sh ? sh_h_buf : h_buf;
                float hsc = 0.0f;
                uint32_t hsu = 0u;
                u4_quant_h512_256t(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, tid, hsc, hsu);
                if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
                if (has1) {
                    u4_quant_h512_256t(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, tid, hsc, hsu);
                    if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
                }
            }
            __syncthreads();

            unsigned int a0_0 = 0u, a0_1 = 0u;
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                uint4 w_nxt{};
                if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
                dp_u4_r2(w_cur, sh + kt * 32 + k4, a0_0, a0_1, has1);
                w_cur = w_nxt;
            }

            a0_0 = shfl4(a0_0);
            if (has1) a0_1 = shfl4(a0_1);

            if (k4 == 0) {
                int ep_eid = s_ti[0];
                int ep_a = int(blockIdx.y);
                asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");
                const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                const uint64_t ep_dp = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
                const uint32_t ep_d = uint32_t((ep_dp >> (off * 8)) & 0xFFFFu);
                const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                                : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
                const size_t sc_off = ep_is_sh ? sh_d_sc_off : d_scales_off;
                const size_t su_off = ep_is_sh ? sh_d_su_off : d_wsums_off;
                float* const out_base = ep_is_sh ? sh_out : d_buf;
                const float d_oscale = ep_is_sh ? sh_d_scale : 1.0f;
                const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sc_off);
                const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + su_off);
                const int r0 = bx * 64 + (tid >> 2);
                const uint32_t wds7_0 = wd_sum[r0] << 7;
                const float wds_c0 = wd_sc[r0] * d_oscale;

                auto emit_one = [&](int dst_idx, int mi, unsigned int acc0) {
                    const uint32_t hsu = s_hsu[mi];
                    const float hsc = s_hsc[mi];
                    const int32_t sd0 = int32_t(acc0 - wds7_0 - (hsu << 3) + (512u << 10));
                    out_base[size_t(dst_idx) * size_t(n_embd) + size_t(r0)] = float(sd0) * (wds_c0 * hsc);
                };

                emit_one(int(ep_d & 0xFFu), 0, a0_0);
                if (has1) emit_one(int((ep_d >> 8) & 0xFFu), 1, a0_1);
            }
            if (off + kSubR < cnt) __syncthreads();
        }
    }
}

// Wave M10-S3: Full-wave 64-row MoE dedup Down toggle.
// 2x MTT S80 verified A/B (wm10s3_verified_ab.json): splitting 16->32 CTAs/expert doubles L2=0 h_buf cold reads
// & inline q512 quant (-0.79%..-2.08% across all 8 cases despite -17..-18 VGPR). Default OFF (opt-in via =1).
static inline bool imma_musa_moe_dedup_down_r64_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP_DOWN_R64");
        return v && v[0] == '1';
    }();
    return on;
}

// Wave M10-S3: Standalone 64-row MoE dedup Down dispatcher (kept outside imma_launch_moe_dedup_rN
// so legacy launch-set audits stay 100% undisturbed).
template <int R>
static inline bool imma_launch_moe_dedup_down_r64(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const int32_t* ids_use,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    const float* h_buf,
    float* d_buf,
    int n,
    int rr,
    cudaStream_t st) {
    static_assert(R == 2 || R == 4 || R == 8);
    if ((info.n_embd & 63) != 0 || info.n_embd <= 0) return false;
    const int sh_slots = (n + 1) >> 1;
    const int y_dn_r64 = append_sh ? (rr + sh_slots) : rr;
    if (append_sh) {
        imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, true>
            <<<dim3(info.n_embd / 64, y_dn_r64), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
    } else {
        imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, false>
            <<<dim3(info.n_embd / 64, y_dn_r64), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
    }
    return true;
}

// Wave M10-O2 + M10-P2: SubR=2 U4 MoE dedup default ON for B=4/8 (proven +6.0%/+6.1% & 12/12 0-ULP EXACT on 2x S80!).
// Set HERD_MUSA_MOE_DEDUP_SUBR2=0 to fall back to legacy kSubR=4 path.
static inline bool imma_musa_moe_dedup_subr2_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP_SUBR2");
        return !(v && v[0] == '0');
    }();
    return on;
}

static inline unsigned imma_musa_moe_layout_value(const char* v) noexcept {
    if (!v || !*v) return 0;
    if (std::strcmp(v, "gu") == 0) return 1;
    if (std::strcmp(v, "down") == 0) return 2;
    if (std::strcmp(v, "both") == 0) return 3;
    if (std::strcmp(v, "off") == 0 || std::strcmp(v, "0") == 0 || std::strcmp(v, "1") == 0) return 0;
    std::fprintf(stderr,
                 "[herd-musa] invalid MoE layout value '%s' "
                 "(expected gu|down|both|off|0); refusing to guess\n",
                 v);
    std::abort();
}

static inline unsigned imma_musa_moe_subr2_layout() noexcept {
    static const unsigned layout = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_SUBR2_LAYOUT");
        return v ? imma_musa_moe_layout_value(v) : 3u; // Wave CDM-6C: GU split_proj (52 VGPR) + DOWN serial_tile (55-64 VGPR, 4-CTA/MP!)
    }();
    return layout;
}

static inline unsigned imma_musa_moe_r2_layout() noexcept {
    // Split gate/up across half CTAs. Keep DOWN interleaved unless explicitly requested.
    static const unsigned layout = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_R2_LAYOUT");
        return v ? imma_musa_moe_layout_value(v) : 1u;
    }();
    return layout;
}

// Wave M10-O2: Standalone SubR=2 compute dispatcher (intentionally kept outside imma_launch_moe_dedup_rN
// so legacy launch-set audits on imma_launch_moe_dedup_rN stay 100% undisturbed).
template <int R>
static inline void imma_launch_moe_dedup_subr2_compute(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    int y_gu,
    int y_dn,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st) {
    static_assert(R == 4 || R == 8);
    (void)y_gu;
    (void)y_dn;
    // Wave M10-R1a: Split Shared into (n+1)>>1 2-row slots placed first (blockIdx.y in [0, sh_slots)):
    //   B=4 (n=4, rr=32): y=34 -> 544 CTAs = exact 17.00 waves (0 tail, 0 2-round Shared straggler!)
    //   B=8 (n=8, rr=64): y=68 -> 1,088 CTAs = exact 34.00 waves (0 tail, 0 4-round Shared straggler!)
    const int sh_slots = (n + 1) >> 1;
    const int y_gu_lpt = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn_lpt = append_sh ? (rr + sh_slots) : rr;
    const unsigned layout = imma_musa_moe_subr2_layout();
    auto launch_gu = [&](auto tag) {
        constexpr bool split_proj = decltype(tag)::value;
        if (run_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, true, split_proj><<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                d_slots_layer, ids_use,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, false, split_proj><<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                d_slots_layer, ids_use,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
    };
    if (layout & 1u) launch_gu(std::true_type{});
    else launch_gu(std::false_type{});
    if (imma_musa_moe_dedup_down_r64_enabled() &&
        imma_launch_moe_dedup_down_r64<R>(
            d_slots_layer, info, ids_use, shared_append, append_sh,
            h_buf, d_buf, n, rr, st)) {
        return;
    }
    int dev_preq = 0;
    uint8_t* h_preq_sb = (imma_musa_moe_down_prequant_enabled() && cudaGetDevice(&dev_preq) == cudaSuccess)
        ? imma_moe_h_preq_scratch(dev_preq, st) : nullptr;
    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_su_preq = nullptr;
    if (h_preq_sb) {
        const int tot_h = rr + (append_sh ? n : 0);
        const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
        const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
        h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
        h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
        h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
        imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
            h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
            h_u32_preq, h_sc_preq, h_su_preq);
    }
    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if (h_u32_preq) {
            if (append_sh) {
                imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        h_u32_preq, h_sc_preq, h_su_preq);
            } else {
                imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, false, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        h_u32_preq, h_sc_preq, h_su_preq);
            }
        } else if (append_sh) {
            imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    nullptr, nullptr, nullptr);
        } else {
            imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, false, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr);
        }
    };
    if (layout & 2u) launch_down(std::true_type{});
    else launch_down(std::false_type{});
}

// Wave M5-B2: Opt-in inline Top-8 inside dedup_gu<R=2> (0 B SMEM increase via sm.rt union + double-buffered wb[2][8]).
// Default OFF to preserve Wave L5 pre-router baseline until A/B proven faster on 2x MTT S80!
static inline bool imma_musa_moe_dedup_inline_route_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP_INLINE_ROUTE");
        return v && v[0] == '1';
    }();
    return on;
}

static inline void imma_launch_moe_dedup_gu_inline_r2(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const ImmaU4InlineRoute* inline_route,
    bool run_sh_gu,
    float* h_buf,
    int n, int rr, int y_gu, float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st,
    bool split_proj = false) {
    auto launch_inline = [&](auto tag) {
        constexpr bool sp = decltype(tag)::value;
        if (run_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, true, true, sp><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, inline_route->rl, inline_route->n_expert,
                inline_route->d_ids, inline_route->d_wts,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true, sp><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, inline_route->rl, inline_route->n_expert,
                inline_route->d_ids, inline_route->d_wts,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
    };
    if (split_proj) launch_inline(std::true_type{});
    else launch_inline(std::false_type{});
}

static inline bool imma_maybe_prequant_h512_r2(const float* h_buf, const ImmaU4SharedAppend* shared_append,
                                               bool append_sh, int n, int rr, cudaStream_t st,
                                               uint32_t** out_u32, float** out_sc, uint32_t** out_su) noexcept {
    int dev_preq_r2 = 0;
    uint8_t* h_preq_sb_r2 = (imma_musa_moe_down_prequant_r2_enabled() && cudaGetDevice(&dev_preq_r2) == cudaSuccess)
        ? imma_moe_h_preq_scratch(dev_preq_r2, st) : nullptr;
    if (!h_preq_sb_r2) return false;
    const int tot_h = rr + (append_sh ? n : 0);
    const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
    const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
    *out_u32 = reinterpret_cast<uint32_t*>(h_preq_sb_r2);
    *out_sc = reinterpret_cast<float*>(h_preq_sb_r2 + u32_b);
    *out_su = reinterpret_cast<uint32_t*>(h_preq_sb_r2 + u32_b + sc_b);
    imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
        h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
        *out_u32, *out_sc, *out_su);
    return true;
}

// Wave X12-B2: Standalone compact LPT dedup dispatcher (R in {4, 8}, 0 extra VRAM, subr2 backend).
// Kept outside imma_launch_moe_dedup_rN so legacy launch-set audits stay 100% undisturbed.
template <int R>
static inline bool imma_try_launch_moe_compact_dedup(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const ImmaU4InlineRoute* inline_route,
    bool do_inline_route,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st,
    bool gu_only = false) {
    static_assert(R == 4 || R == 8);
    if (!imma_musa_moe_compact_dedup_enabled()) return false;
    if (imma_musa_moe_per32_h_enabled() || imma_musa_moe_dedup_down_r64_enabled() ||
        !imma_musa_moe_dedup_subr2_enabled()) return false;
    if (gu_only || !do_inline_route || !inline_route || !inline_route->rl ||
        !inline_route->d_ids || !inline_route->d_wts) return false;
    if (inline_route->n_expert <= 0 || inline_route->n_expert > 256) return false;
    if (info.n_ff != 512 || (info.n_embd & 127) != 0 || info.n_embd <= 0) return false;
    if (n < 3 || n > R || rr != n * 8) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || !shared_append->sh_out)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    auto* plan = reinterpret_cast<ImmaCompactDedupPlan*>(h_preq_sb + kImmaCompactDedupPlanOffset);
    imma_u4_route_top8_and_compact_dedup_kernel<<<1, 256, 0, st>>>(
        inline_route->rl, inline_route->n_expert, n,
        inline_route->d_ids, inline_route->d_wts, plan);

    const int sh_slots = (n + 1) >> 1;
    const int y_gu_lpt = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn_lpt = append_sh ? (rr + sh_slots) : rr;
    const unsigned layout = imma_musa_moe_subr2_layout();

    auto launch_gu = [&](auto tag) {
        constexpr bool split_proj = decltype(tag)::value;
        if (run_sh_gu) {
            imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel<R, true, split_proj>
                <<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                    d_slots_layer, plan,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
        } else {
            imma_u4_moe_decode_gu_sk2_plan_subr2_rN_256_kernel<R, false, split_proj>
                <<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                    d_slots_layer, plan,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
    };
    if (layout & 1u) launch_gu(std::true_type{});
    else launch_gu(std::false_type{});

    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_su_preq = nullptr;
    if (imma_musa_moe_down_prequant_enabled()) {
        const int tot_h = rr + (append_sh ? n : 0);
        const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
        const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
        const size_t su_b = imma_align16(size_t(tot_h) * sizeof(uint32_t));
        if (tot_h > 0 && (u32_b + sc_b + su_b) <= kImmaCompactDedupPlanOffset) {
            h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
            h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
            h_su_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
            imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
                h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
                h_u32_preq, h_sc_preq, h_su_preq);
        }
    }

    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if (h_u32_preq) {
            if (append_sh) {
                imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, true, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                        d_slots_layer, plan, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                        h_u32_preq, h_sc_preq, h_su_preq);
            } else {
                imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, false, serial_tile, true>
                    <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                        d_slots_layer, plan, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        h_u32_preq, h_sc_preq, h_su_preq);
            }
        } else if (append_sh) {
            imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, true, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, plan, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    nullptr, nullptr, nullptr);
        } else {
            imma_u4_moe_decode_down_fw256_plan_subr2_rN_inline_q512_kernel<R, false, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, plan, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr);
        }
    };
    if (layout & 2u) launch_down(std::true_type{});
    else launch_down(std::false_type{});
    return true;
}

// Wave X10-B1: Standalone PerGroup32 MoE GU -> DOWN dispatcher (eliminates 40x/beat quant_h512_batch,
// reuses 64 KiB imma_moe_h_preq_scratch with 0 extra VRAM, returns false for lossless fallback).
template <int R>
static inline bool imma_try_launch_moe_dedup_per32(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float sh_cl, float sh_gs, float sh_us,
    unsigned r2_layout,
    bool gu_only,
    cudaStream_t st) {
    if (!imma_musa_moe_per32_h_enabled()) return false;
    if (gu_only || info.n_ff != 512 || (info.n_embd & 127) != 0 || info.n_embd <= 0) return false;
    if (imma_musa_moe_dedup_down_r64_enabled()) return false;
    if (append_sh && !run_sh_gu) return false;
    if (append_sh && (!shared_append || !shared_append->w_down || !shared_append->sh_out)) return false;
    if (n <= 0 || n > R || rr <= 0 || rr > R * 8) return false;

    const int tot_h = rr + ((run_sh_gu || append_sh) ? n : 0);
    const size_t u32_b = imma_align16(size_t(tot_h) * 128u * sizeof(uint32_t));
    const size_t sc_b = imma_align16(size_t(tot_h) * 16u * sizeof(float));
    const size_t bi_b = imma_align16(size_t(tot_h) * 16u * sizeof(int32_t));
    if (tot_h <= 0 || u32_b + sc_b + bi_b > (size_t(64) << 10)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    auto* h_u32_p = reinterpret_cast<uint32_t*>(h_preq_sb);
    auto* h_sc_p = reinterpret_cast<float*>(h_preq_sb + u32_b);
    auto* h_bi_p = reinterpret_cast<int32_t*>(h_preq_sb + u32_b + sc_b);

    const int sh_slots = (n + 1) >> 1;
    const int y_gu_lpt = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn_lpt = append_sh ? (rr + sh_slots) : rr;
    const unsigned layout = (R == 2) ? r2_layout : imma_musa_moe_subr2_layout();

    auto launch_gu = [&](auto tag) {
        constexpr bool split_proj = decltype(tag)::value;
        if (run_sh_gu) {
            imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel<R, true, split_proj><<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                d_slots_layer, ids_use,
                cx.x_u32, cx.x_scales, cx.x_sums,
                h_u32_p, h_sc_p, h_bi_p,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit,
                sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_cl, sh_gs, sh_us);
        } else {
            imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel<R, false, split_proj><<<dim3(16, y_gu_lpt), 256, 0, st>>>(
                d_slots_layer, ids_use,
                cx.x_u32, cx.x_scales, cx.x_sums,
                h_u32_p, h_sc_p, h_bi_p,
                info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                n, rr, clamp_limit,
                nullptr, 0, 0, nullptr, 0, 0,
                0.0f, 1.0f, 1.0f);
        }
    };
    if (layout & 1u) launch_gu(std::true_type{});
    else launch_gu(std::false_type{});

    if (imma_musa_moe_per32_down_r64_enabled()) {
        if (append_sh) {
            imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel<R, true>
                <<<dim3(info.n_embd / 64, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                    info.down_off, info.d_scales_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off,
                    shared_append->sh_out, shared_append->down_scale);
        } else {
            imma_u4_moe_decode_down_r64_dedup_per32_rN_kernel<R, false>
                <<<dim3(info.n_embd / 64, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                    info.down_off, info.d_scales_off, info.n_embd, n, rr,
                    nullptr, 0, nullptr, 1.0f);
        }
        return true;
    }

    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if (append_sh) {
            imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel<R, true, serial_tile>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                    info.down_off, info.d_scales_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off,
                    shared_append->sh_out, shared_append->down_scale);
        } else {
            imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel<R, false, serial_tile>
                <<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_u32_p, h_sc_p, h_bi_p, d_buf,
                    info.down_off, info.d_scales_off, info.n_embd, n, rr,
                    nullptr, 0, nullptr, 1.0f);
        }
    };
    if (layout & 2u) launch_down(std::true_type{});
    else launch_down(std::false_type{});
    return true;
}

template <int R>
static inline void imma_launch_moe_dedup_rN(const void* const* d_slots_layer,
                                            const ImmaU4ExpertLayer& info,
                                            const ImmaCompactX& cx,
                                            const int32_t* ids_use,
                                            const ImmaU4InlineRoute* inline_route,
                                            bool do_inline_route,
                                            const ImmaU4SharedAppend* shared_append,
                                            bool append_sh,
                                            bool run_sh_gu,
                                            float* h_buf,
                                            float* d_buf,
                                            int n,
                                            int rr,
                                            float clamp_limit,
                                            const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
                                            const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
                                            float* sh_h, float sh_cl, float sh_gs, float sh_us,
                                            cudaStream_t st, bool gu_only = false) {
    const int y_gu = run_sh_gu ? (rr + 1) : rr;
    const int y_dn = append_sh ? (rr + 1) : rr;
    // Wave L5: Pre-route Top-8 in lightweight n-CTA kernel, then run dedup_gu with INLINE_TOP8 = false
    // so duplicate CTAs early-exit immediately on 64B d_ids without 16x __syncthreads() or Top-8 VGPR bloat!
    // Wave M5-B2: Opt-in HERD_MUSA_MOE_DEDUP_INLINE_ROUTE=1 tests 0-extra-SMEM double-buffered inline Top-8 for R==2.
    const unsigned r2_layout = R == 2 && n == 2 && rr == 16 && info.n_embd == 2048 && info.n_ff == 512
        ? imma_musa_moe_r2_layout() : 0u;
    if (R == 2 && do_inline_route && imma_musa_moe_dedup_inline_route_enabled()) {
        if constexpr (R == 2) {
            imma_launch_moe_dedup_gu_inline_r2(
                d_slots_layer, info, cx, inline_route, run_sh_gu, h_buf,
                n, rr, y_gu, clamp_limit,
                sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us, st, (r2_layout & 1u) != 0u);
        }
    } else {
        if (do_inline_route) {
            imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
                inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts);
        }
        if (imma_try_launch_moe_dedup_per32<R>(
                d_slots_layer, info, cx, ids_use, shared_append, append_sh, run_sh_gu,
                d_buf, n, rr, clamp_limit,
                sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_cl, sh_gs, sh_us, r2_layout, gu_only, st)) {
            return;
        }
        if constexpr (R >= 4) {
            if (imma_musa_moe_dedup_subr2_enabled()) {
                imma_launch_moe_dedup_subr2_compute<R>(
                    d_slots_layer, info, cx, ids_use, shared_append, append_sh, run_sh_gu,
                    h_buf, d_buf, n, rr, y_gu, y_dn, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, st);
                return;
            }
        }
        auto launch_gu = [&](auto tag) {
            constexpr bool split_proj = decltype(tag)::value;
            if (run_sh_gu) {
                imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false, split_proj><<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
            } else {
                imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false, split_proj><<<dim3(16, y_gu), 256, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }
        };
        if constexpr (R == 2) {
            if (r2_layout & 1u) launch_gu(std::true_type{});
            else launch_gu(std::false_type{});
        } else {
            launch_gu(std::false_type{});
        }
    }
    if constexpr (R == 2) {
        if (gu_only) return;
    }
    if (imma_musa_moe_dedup_down_r64_enabled() &&
        imma_launch_moe_dedup_down_r64<R>(
            d_slots_layer, info, ids_use, shared_append, append_sh,
            h_buf, d_buf, n, rr, st)) {
        return;
    }
    uint32_t* h_u32_preq_r2 = nullptr;
    float* h_sc_preq_r2 = nullptr;
    uint32_t* h_su_preq_r2 = nullptr;
    if constexpr (R == 2) {
        (void)imma_maybe_prequant_h512_r2(
            h_buf, shared_append, append_sh, n, rr, st,
            &h_u32_preq_r2, &h_sc_preq_r2, &h_su_preq_r2);
    }
    auto launch_down = [&](auto tag) {
        constexpr bool serial_tile = decltype(tag)::value;
        if constexpr (R == 2) {
            if (h_u32_preq_r2) {
                if (append_sh) {
                    imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, serial_tile, true>
                        <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                            d_slots_layer, ids_use, h_buf, d_buf,
                            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                            static_cast<const uint8_t*>(shared_append->w_down->base),
                            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                            shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                            h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2);
                } else {
                    imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, serial_tile, true>
                        <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                            d_slots_layer, ids_use, h_buf, d_buf,
                            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                            nullptr, 0, 0, nullptr, nullptr, 1.0f,
                            h_u32_preq_r2, h_sc_preq_r2, h_su_preq_r2);
                }
                return;
            }
        }
        if (append_sh) {
            imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    nullptr, nullptr, nullptr);
        } else {
            imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, serial_tile, false>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    nullptr, nullptr, nullptr);
        }
    };
    if constexpr (R == 2) {
        if (r2_layout & 2u) launch_down(std::true_type{});
        else launch_down(std::false_type{});
    } else {
        launch_down(std::false_type{});
    }
}

// ============================================================================
// Wave K (Roads 2B + 3 + 4B): 32-CTA x 512T Single-Launch Micro-Mega U4 MoE
//   - Strictly grid == 32 (16,384 threads -> saturates all 32 mp_21 MPs, deadlock-free!)
//   - slot = blockIdx.x >> 2 (8 routed experts), sub = blockIdx.x & 3 (4 CTAs/expert)
//   - Phase 0: Inline Top-8 softmax routing + load sx[512]
//   - Phase 1: 4 CTAs x 128 rows/CTA Gate + Up + SwiGLU (2x uint4 double-buffer) -> h_buf[slot]
//   - Barrier: 4-CTA cache-line-aligned slot_bar[slot * 16] atomicAdd (1.97 us on mp_21;
//              pre-cleared by 33-CTA Router CTA 0 for 100% MUSA Graph replay idempotency!)
//   - Phase 2A: 4 CTAs x 512 rows/CTA Routed Down (inline q512 + 2x uint4 double-buffer) -> d_buf[slot]
//   - Phase 2B: 32 CTAs x 64 rows/CTA Shared_DOWN (b64 = blockIdx.x, Split-K=2) -> sh_out
//   - Zero local arrays -> 0 B/thread LMEM!
// ============================================================================
__global__ void __launch_bounds__(512)
imma_u4_moe_micro_mega_32cta_512_kernel(const void* const* __restrict__ d_slots_layer,
                                        const float* __restrict__ rl, int n_expert,
                                        int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                        const uint32_t* __restrict__ x_u32,
                                        const float* __restrict__ x_scales,
                                        const uint32_t* __restrict__ x_sums,
                                        float* __restrict__ h_buf,
                                        float* __restrict__ d_buf,
                                        size_t gate_off, size_t up_off,
                                        size_t gu_scales_off, size_t gu_wsums_off,
                                        size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                        float clamp_limit,
                                        const uint8_t* __restrict__ sh_down_base,
                                        size_t sh_d_sc_off, size_t sh_d_su_off,
                                        const float* __restrict__ sh_h_buf,
                                        float* __restrict__ sh_out, float sh_d_scale,
                                        uint32_t* __restrict__ slot_bar) {
    // Strictly requires gridDim.x == 32, blockDim.x == 512, n_embd == 2048, n_ff == 512, n_used == 8.
    const int blk = int(blockIdx.x);
    const int slot = blk >> 2;  // 0..7
    const int sub = blk & 3;    // 0..3
    const int tid = int(threadIdx.x);

    __shared__ uint32_t sx[512];
    __shared__ uint64_t sk[128];
    __shared__ float s_tv[8];
    __shared__ float s_e[8];
    __shared__ int32_t s_ti[8];
    __shared__ int32_t s_eid;

    // Phase 0: 512T coalesced sx[512] load + exact inline Top-8 softmax routing
    sx[tid] = x_u32[tid];
    {
        float v0 = -3.4e38f, v1 = -3.4e38f;
        uint64_t k0 = 0ULL, k1 = 0ULL;
        if (tid < 128) {
            if (tid < n_expert) {
                v0 = rl[tid];
                k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
            }
            if (tid + 128 < n_expert) {
                v1 = rl[tid + 128];
                k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128));
            }
        }
        auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
        for (int j = 0; j < 8; ++j) {
            if (tid < 128) sk[tid] = mx2(k0, k1);
            __syncthreads();
            if (tid < 32) sk[tid] = mx2(mx2(sk[tid], sk[tid + 32]), mx2(sk[tid + 64], sk[tid + 96]));
            __syncthreads();
            if (tid < 8)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 8]),  mx2(sk[tid + 16], sk[tid + 24]));
            __syncthreads();
            if (tid < 2)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 2]),  mx2(sk[tid + 4],  sk[tid + 6]));
            __syncthreads();
            const uint64_t win = mx2(sk[0], sk[1]);
            const int win_id = 255 - int(win & 0xFFu);
            if (tid == 0) s_ti[j] = win_id;
            if (tid < 128) {
                if (tid == win_id) { s_tv[j] = v0; k0 = 0ULL; }
                if (tid + 128 == win_id) { s_tv[j] = v1; k1 = 0ULL; }
            }
            __syncthreads();
        }
        if (blk == 0) {
            if (tid < 8) s_e[tid] = __expf(s_tv[tid] - s_tv[0]);
            __syncthreads();
            if (tid < 8) {
                const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                                  ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
                const float denom = fmaxf(sum, 6.103515625e-5f);
                d_ids[tid] = s_ti[tid];
                d_wts[tid] = s_e[tid] / denom;
            }
        }
        if (tid == 0) s_eid = s_ti[slot];
        __syncthreads();
    }

    const int eid = s_eid;
    if (eid < 0) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;
    float* h_row_ptr = h_buf + size_t(slot) * 512u;
    float* d_row_ptr = d_buf + size_t(slot) * 2048u;

    const int half = tid >> 8;     // 0..1
    const int l256 = tid & 255;    // 0..255
    const int k4 = l256 & 3;       // 0..3

    // Phase 1: Routed Gate + Up + SwiGLU (each CTA computes 2 b64 blocks = 128 rows of this expert)
    if (exp_base) {
        const uint8_t* g_ptr = exp_base + gate_off;
        const uint8_t* u_ptr = exp_base + up_off;
        const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
        const float* wg_sc = reinterpret_cast<const float*>(g_ptr + gu_scales_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + gu_wsums_off);
        const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
        const float* wu_sc = reinterpret_cast<const float*>(u_ptr + gu_scales_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + gu_wsums_off);

        const int b64_gu = sub * 2 + half; // 0..7 -> 512 rows across 4 CTAs
        const size_t w_base = size_t(b64_gu) * 16u * 256u + size_t(l256);

        unsigned int ag = 0u, au = 0u;
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            const size_t o = w_base + size_t(kt) * 256u;
            const uint4 g_cur = wg_u4[o];
            const uint4 u_cur = wu_u4[o];
            const uint32_t* xp = sx + kt * 32 + k4;
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, x0, ag); ag = __dp4a((g_cur.x >> 4) & 0x0F0F0F0Fu, x1, ag);
            ag = __dp4a(g_cur.y & 0x0F0F0F0Fu, x2, ag); ag = __dp4a((g_cur.y >> 4) & 0x0F0F0F0Fu, x3, ag);
            ag = __dp4a(g_cur.z & 0x0F0F0F0Fu, x4, ag); ag = __dp4a((g_cur.z >> 4) & 0x0F0F0F0Fu, x5, ag);
            ag = __dp4a(g_cur.w & 0x0F0F0F0Fu, x6, ag); ag = __dp4a((g_cur.w >> 4) & 0x0F0F0F0Fu, x7, ag);
            au = __dp4a(u_cur.x & 0x0F0F0F0Fu, x0, au); au = __dp4a((u_cur.x >> 4) & 0x0F0F0F0Fu, x1, au);
            au = __dp4a(u_cur.y & 0x0F0F0F0Fu, x2, au); au = __dp4a((u_cur.y >> 4) & 0x0F0F0F0Fu, x3, au);
            au = __dp4a(u_cur.z & 0x0F0F0F0Fu, x4, au); au = __dp4a((u_cur.z >> 4) & 0x0F0F0F0Fu, x5, au);
            au = __dp4a(u_cur.w & 0x0F0F0F0Fu, x6, au); au = __dp4a((u_cur.w >> 4) & 0x0F0F0F0Fu, x7, au);
        }
        ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
        au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
        if (k4 == 0) {
            const int row = b64_gu * 64 + (l256 >> 2);
            const uint32_t xsu = x_sums[0];
            const float xs = x_scales[0];
            const int32_t sg_i = int32_t(ag - (wg_sum[row] << 7) - (xsu << 3) + (2048u << 10));
            const int32_t su_i = int32_t(au - (wu_sum[row] << 7) - (xsu << 3) + (2048u << 10));
            float gv = float(sg_i) * (wg_sc[row] * xs);
            float uv = float(su_i) * (wu_sc[row] * xs);
            if (clamp_limit > 0.0f) {
                gv = fminf(gv, clamp_limit);
                uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
            }
            h_row_ptr[row] = (gv / (1.0f + __expf(-gv))) * uv;
        }
    }

    // 4-CTA local slot micro-barrier (64B cache-line aligned slot_bar[slot * 16]).
    // Verified on mp_21: single-thread (tid == 0) enter+exit __musa_barrier_slc() + atomicAdd is 3.92 us
    // (putting __musa_barrier_slc() outside tid==0 issued 32,768 flushes/layer and cost +516 us!).
    // Adding 8-tick (~0.64 us) clock64() backoff inside the L2 spin prevents atomic storms stalling slow peers.
    __syncthreads();
    if (tid == 0) {
#if defined(__MUSA_BUILD__)
        __musa_barrier_slc();
#else
        __threadfence();
#endif
        atomicAdd(&slot_bar[slot * 16], 1u);
        while (atomicAdd(&slot_bar[slot * 16], 0u) < 4u) {
#if defined(__MUSA_BUILD__)
            const long long t0 = clock64();
            while (clock64() - t0 < 8LL) { asm volatile("" ::: "memory"); }
#endif
        }
#if defined(__MUSA_BUILD__)
        __musa_barrier_slc();
#else
        __threadfence();
#endif
    }
    __syncthreads();

    __shared__ uint32_t sh[128];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    // Phase 2A: Routed Down (each CTA quantizes h_buf[slot] once and computes 512 rows = 4 rounds x 128 rows)
    if (exp_base) {
        float4 v0 = {0.0f, 0.0f, 0.0f, 0.0f};
        float am = 0.0f;
        if (tid < 128) {
            const volatile float* vh = h_row_ptr + tid * 4;
            v0.x = vh[0];
            v0.y = vh[1];
            v0.z = vh[2];
            v0.w = vh[3];
            am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        }
        const float row_amax = u4_block_max_512_shfl(am, s_wmax);
        const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (tid < 128) {
            if (row_amax > 0.0f) {
                sh[tid] = u4_pack4_u8(v0, hinv, lsum);
            } else {
                sh[tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
        }
        const uint32_t hsu = u4_block_sum_512_shfl(lsum, s_wsum);

        const uint8_t* d_ptr = exp_base + down_off;
        const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
        const float* wd_sc = reinterpret_cast<const float*>(d_ptr + d_scales_off);
        const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + d_wsums_off);

#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int b64_dn = sub * 8 + p * 2 + half; // 32 b64 blocks total across 4 CTAs = 2048 rows
            const uint4* wp = wd_u4 + size_t(b64_dn) * 4u * 256u + size_t(l256);
            unsigned int acc = 0u;
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                uint4 w_nxt{};
                if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
                const uint32_t* xp = sh + kt * 32 + k4;
                const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
                const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
                acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, x0, acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc);
                acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, x2, acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc);
                acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, x4, acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc);
                acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, x6, acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc);
                w_cur = w_nxt;
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            if (k4 == 0) {
                const int row = b64_dn * 64 + (l256 >> 2);
                const int32_t sd = int32_t(acc - (wd_sum[row] << 7) - (hsu << 3) + (512u << 10));
                d_row_ptr[row] = float(sd) * (wd_sc[row] * hsc);
            }
        }
    }

    // Phase 2B: Piggybacked Shared_DOWN (32 CTAs x 64 rows/CTA = 2048 rows, Split-K=2 -> 0 extra launch!)
    __syncthreads();
    {
        float4 sv0 = {0.0f, 0.0f, 0.0f, 0.0f};
        float sam = 0.0f;
        if (tid < 128) {
            sv0 = reinterpret_cast<const float4*>(sh_h_buf)[tid];
            sam = fmaxf(fmaxf(fabsf(sv0.x), fabsf(sv0.y)), fmaxf(fabsf(sv0.z), fabsf(sv0.w)));
        }
        const float sh_amax = u4_block_max_512_shfl(sam, s_wmax);
        const float sh_sc = (sh_amax > 0.0f) ? (sh_amax * (1.0f / 127.0f)) : 0.0f;
        const float sh_inv = (sh_amax > 0.0f) ? (127.0f / sh_amax) : 0.0f;
        uint32_t slsum = 0u;
        if (tid < 128) {
            if (sh_amax > 0.0f) {
                sh[tid] = u4_pack4_u8(sv0, sh_inv, slsum);
            } else {
                sh[tid] = 0x80808080u;
                slsum = 4u * 128u;
            }
        }
        const uint32_t sh_su = u4_block_sum_512_shfl(slsum, s_wsum);

        const uint4* wsd = reinterpret_cast<const uint4*>(sh_down_base);
        const float* wsd_sc = reinterpret_cast<const float*>(sh_down_base + sh_d_sc_off);
        const uint32_t* wsd_sum = reinterpret_cast<const uint32_t*>(sh_down_base + sh_d_su_off);
        const uint4* wp = wsd + size_t(blk) * 4u * 256u + size_t(l256);

        const int kt_beg = half * 2;
        const int kt_end = kt_beg + 2;
        unsigned int acc = 0u;
        uint4 w_cur = wp[size_t(kt_beg) * 256u];
#pragma unroll 1
        for (int kt = kt_beg; kt < kt_end; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < kt_end) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp = sh + kt * 32 + k4;
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, x0, acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc);
            acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, x2, acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc);
            acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, x4, acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc);
            acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, x6, acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc);
            w_cur = w_nxt;
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        __shared__ unsigned int sp_sh[64];
        if (half == 1 && k4 == 0) sp_sh[l256 >> 2] = acc;
        __syncthreads();
        if (half == 0 && k4 == 0) {
            const int col = l256 >> 2;
            const int row = blk * 64 + col;
            const uint32_t tot = acc + sp_sh[col];
            const int32_t sd = int32_t(tot - (wsd_sum[row] << 7) - (sh_su << 3) + (512u << 10));
            sh_out[row] = float(sd) * (wsd_sc[row] * sh_d_scale * sh_sc);
        }
    }
}

// ============================================================================
// Wave K (Road 2B Full): Zero-Barrier 1-CTA-per-(tok,slot) Fused U4 MoE Kernel
//   for n in 2..4 (W2/W4 speculative verify & B=4/8 Tik-Tok beats, 18..36 CTAs):
//   - Each CTA owns 1 complete routed expert (or 1 shared expert when blk >= rr):
//     Gate + Up + SwiGLU (512 rows -> SMEM s_h[512]) -> inline q512 (SMEM sh[128])
//     -> complete Down (2048 rows -> d_buf[blk] or sh_out[tok]) in ONE launch!
//   - ZERO inter-CTA barriers, ZERO atomics, ZERO h_buf/sh_h_buf DRAM traffic, 0 B/thread LMEM!
// ============================================================================
template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(512)
imma_u4_moe_zero_bar_fused_512_kernel(const void* const* __restrict__ d_slots_layer,
                                      const float* __restrict__ rl, int n_expert,
                                      int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ d_buf,
                                      size_t gate_off, size_t up_off,
                                      size_t gu_scales_off, size_t gu_wsums_off,
                                      size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                      int rr, float clamp_limit,
                                      const uint8_t* __restrict__ sh_g_base,
                                      size_t sh_g_sc_off, size_t sh_g_su_off,
                                      const uint8_t* __restrict__ sh_u_base,
                                      size_t sh_u_sc_off, size_t sh_u_su_off,
                                      const uint8_t* __restrict__ sh_d_base,
                                      size_t sh_d_sc_off, size_t sh_d_su_off,
                                      float* __restrict__ sh_out,
                                      float sh_cl, float sh_gs, float sh_us, float sh_ds) {
    // Strictly requires blockDim.x == 512, n_embd == 2048, n_ff == 512, n_used == 8.
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (blk >= rr);
    const int tok = is_sh ? (blk - rr) : (blk >> 3);
    const int slot = is_sh ? 0 : (blk & 7);

    __shared__ uint32_t sx[512];
    __shared__ float s_h[512];
    __shared__ uint32_t sh[128];
    __shared__ uint64_t sk[128];
    __shared__ float s_tv[8];
    __shared__ float s_e[8];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];
    __shared__ int32_t s_ti[8];
    __shared__ int32_t s_eid;

    // Phase 0: Coalesced 512T load of tok's compact U8 input + optional exact inline Top-8 routing
    sx[tid] = x_u32[size_t(tok) * 512u + size_t(tid)];
    if constexpr (INLINE_TOP8) {
        if (!is_sh) {
            const float* rl_row = rl + size_t(tok) * size_t(n_expert);
            float v0 = -3.4e38f, v1 = -3.4e38f;
            uint64_t k0 = 0ULL, k1 = 0ULL;
            if (tid < 128) {
                if (tid < n_expert) {
                    v0 = rl_row[tid];
                    k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
                }
                if (tid + 128 < n_expert) {
                    v1 = rl_row[tid + 128];
                    k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128));
                }
            }
            auto mx2 = [](uint64_t a, uint64_t b) { return (a > b) ? a : b; };
            for (int j = 0; j < 8; ++j) {
                if (tid < 128) sk[tid] = mx2(k0, k1);
                __syncthreads();
                if (tid < 32) sk[tid] = mx2(mx2(sk[tid], sk[tid + 32]), mx2(sk[tid + 64], sk[tid + 96]));
                __syncthreads();
                if (tid < 8)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 8]),  mx2(sk[tid + 16], sk[tid + 24]));
                __syncthreads();
                if (tid < 2)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 2]),  mx2(sk[tid + 4],  sk[tid + 6]));
                __syncthreads();
                const uint64_t win = mx2(sk[0], sk[1]);
                const int win_id = 255 - int(win & 0xFFu);
                if (tid == 0) s_ti[j] = win_id;
                if (tid < 128) {
                    if (tid == win_id) { s_tv[j] = v0; k0 = 0ULL; }
                    if (tid + 128 == win_id) { s_tv[j] = v1; k1 = 0ULL; }
                }
                __syncthreads();
            }
            if (slot == 0) {
                if (tid < 8) s_e[tid] = __expf(s_tv[tid] - s_tv[0]);
                __syncthreads();
                if (tid < 8) {
                    const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                                      ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    d_ids[tok * 8 + tid] = s_ti[tid];
                    d_wts[tok * 8 + tid] = s_e[tid] / denom;
                }
            }
            if (tid == 0) s_eid = s_ti[slot];
        }
    } else {
        if (!is_sh && tid == 0) s_eid = d_ids[blk];
    }
    __syncthreads();

    const uint8_t *g_ptr = nullptr, *u_ptr = nullptr, *d_ptr = nullptr;
    size_t g_sc_off = 0u, g_su_off = 0u, u_sc_off = 0u, u_su_off = 0u, dn_sc_off = 0u, dn_su_off = 0u;
    float gs = 1.0f, us = 1.0f, ds = 1.0f, cl = clamp_limit;
    float* out_ptr = nullptr;
    if (is_sh) {
        g_ptr = sh_g_base; g_sc_off = sh_g_sc_off; g_su_off = sh_g_su_off;
        u_ptr = sh_u_base; u_sc_off = sh_u_sc_off; u_su_off = sh_u_su_off;
        d_ptr = sh_d_base; dn_sc_off = sh_d_sc_off; dn_su_off = sh_d_su_off;
        gs = sh_gs; us = sh_us; ds = sh_ds; cl = sh_cl;
        out_ptr = sh_out + size_t(tok) * 2048u;
    } else {
        if (s_eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);
        if (!exp_base) return;
        g_ptr = exp_base + gate_off; g_sc_off = gu_scales_off; g_su_off = gu_wsums_off;
        u_ptr = exp_base + up_off;   u_sc_off = gu_scales_off; u_su_off = gu_wsums_off;
        d_ptr = exp_base + down_off; dn_sc_off = d_scales_off; dn_su_off = d_wsums_off;
        out_ptr = d_buf + size_t(blk) * 2048u;
    }

    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;
    const float xs = x_scales[tok];
    const uint32_t xsu = x_sums[tok];

    // Phase 1: Complete Gate + Up + SwiGLU (512 rows = 4 rounds x 2 halves x 64 rows -> SMEM s_h[512])
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);

#pragma unroll 1
    for (int round = 0; round < 4; ++round) {
        const int b64_gu = round * 2 + half;
        const size_t w_base = size_t(b64_gu) * 16u * 256u + size_t(l256);
        unsigned int ag = 0u, au = 0u;
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            const size_t o = w_base + size_t(kt) * 256u;
            const uint4 g_cur = wg_u4[o];
            const uint4 u_cur = wu_u4[o];
            const uint32_t* xp = sx + kt * 32 + k4;
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, x0, ag); ag = __dp4a((g_cur.x >> 4) & 0x0F0F0F0Fu, x1, ag);
            ag = __dp4a(g_cur.y & 0x0F0F0F0Fu, x2, ag); ag = __dp4a((g_cur.y >> 4) & 0x0F0F0F0Fu, x3, ag);
            ag = __dp4a(g_cur.z & 0x0F0F0F0Fu, x4, ag); ag = __dp4a((g_cur.z >> 4) & 0x0F0F0F0Fu, x5, ag);
            ag = __dp4a(g_cur.w & 0x0F0F0F0Fu, x6, ag); ag = __dp4a((g_cur.w >> 4) & 0x0F0F0F0Fu, x7, ag);
            au = __dp4a(u_cur.x & 0x0F0F0F0Fu, x0, au); au = __dp4a((u_cur.x >> 4) & 0x0F0F0F0Fu, x1, au);
            au = __dp4a(u_cur.y & 0x0F0F0F0Fu, x2, au); au = __dp4a((u_cur.y >> 4) & 0x0F0F0F0Fu, x3, au);
            au = __dp4a(u_cur.z & 0x0F0F0F0Fu, x4, au); au = __dp4a((u_cur.z >> 4) & 0x0F0F0F0Fu, x5, au);
            au = __dp4a(u_cur.w & 0x0F0F0F0Fu, x6, au); au = __dp4a((u_cur.w >> 4) & 0x0F0F0F0Fu, x7, au);
        }
        ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
        au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
        if (k4 == 0) {
            const int row = b64_gu * 64 + (l256 >> 2);
            const int32_t sg_i = int32_t(ag - (wg_sum[row] << 7) - (xsu << 3) + (2048u << 10));
            const int32_t su_i = int32_t(au - (wu_sum[row] << 7) - (xsu << 3) + (2048u << 10));
            float gv = float(sg_i) * (wg_sc[row] * gs * xs);
            float uv = float(su_i) * (wu_sc[row] * us * xs);
            if (cl > 0.0f) {
                gv = fminf(gv, cl);
                uv = fminf(fmaxf(uv, -cl), cl);
            }
            s_h[row] = (gv / (1.0f + __expf(-gv))) * uv;
        }
    }
    __syncthreads();

    // Phase 2: In-SMEM quantization of s_h[512] -> sh[128] + Complete Down (2048 rows, 2x uint4 double-buffer)
    float4 hv0 = {0.0f, 0.0f, 0.0f, 0.0f};
    float ham = 0.0f;
    if (tid < 128) {
        hv0 = reinterpret_cast<const float4*>(s_h)[tid];
        ham = fmaxf(fmaxf(fabsf(hv0.x), fabsf(hv0.y)), fmaxf(fabsf(hv0.z), fabsf(hv0.w)));
    }
    const float row_amax = u4_block_max_512_shfl(ham, s_wmax);
    const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;
    if (tid < 128) {
        if (row_amax > 0.0f) {
            sh[tid] = u4_pack4_u8(hv0, hinv, lsum);
        } else {
            sh[tid] = 0x80808080u;
            lsum = 4u * 128u;
        }
    }
    const uint32_t hsu = u4_block_sum_512_shfl(lsum, s_wsum);

    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + dn_sc_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + dn_su_off);

#pragma unroll 1
    for (int round = 0; round < 16; ++round) {
        const int b64_dn = round * 2 + half;
        const uint4* wp = wd_u4 + size_t(b64_dn) * 4u * 256u + size_t(l256);
        unsigned int acc = 0u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp = sh + kt * 32 + k4;
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, x0, acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, x1, acc);
            acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, x2, acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, x3, acc);
            acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, x4, acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, x5, acc);
            acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, x6, acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, x7, acc);
            w_cur = w_nxt;
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        if (k4 == 0) {
            const int row = b64_dn * 64 + (l256 >> 2);
            const int32_t sd = int32_t(acc - (wd_sum[row] << 7) - (hsu << 3) + (512u << 10));
            out_ptr[row] = float(sd) * (wd_sc[row] * ds * hsc);
        }
    }
}

// ============================================================================
// 4b. Wave I: Zero-LUT 3-Bit Symmetric Odd (2*u - 7) Per-256 Group (U3_g256)
//     0.391 B/param, 1-cycle unsigned __dp4a, 0 B LMEM!
//     (lm_head 505.9 us @ 392.6 GB/s, MoE_GU 34.3 us, MoE_DOWN 33.8 us, -3.6 GiB VRAM!)
// ============================================================================

__device__ __forceinline__ uint32_t u3_dp12_u4(uint32_t w0, uint32_t w1, uint32_t w2,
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

__device__ __forceinline__ uint32_t u3_stream128_u4(const uint4* __restrict__ wp, size_t stride,
                                                    const uint32_t* __restrict__ xp, uint32_t acc) {
    // Wave L1B + Wave N3: 2-deep uint4 software prefetch with 2-register ping-pong (8 VGPR vs 12 VGPR!).
    uint4 a = wp[0];
    const uint4 b = wp[stride];
    acc = u3_dp12_u4(a.x, a.y, a.z, xp + 0, acc);
    const uint32_t c0 = a.w;
    a = wp[stride * 2u];
    acc = u3_dp12_u4(c0, b.x, b.y, xp + 8, acc);
    acc = u3_dp12_u4(b.z, b.w, a.x, xp + 16, acc);
    acc = u3_dp12_u4(a.y, a.z, a.w, xp + 24, acc);
    return acc;
}

// Dense K=2048 U3_g256 Decode rows==1 (lm_head 3880x256T: 505.9 us @ 392.6 GB/s, 0 LMEM!).
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r1_prequant_kernel(const uint4* __restrict__ w_u4,
                                      const uint2* __restrict__ w_meta,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      float* __restrict__ y,
                                      int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int r = tid >> 2;
    const int k4 = tid & 3;

    __shared__ uint32_t sx[512];
    __shared__ uint32_t sxs[8];
    const uint32_t p0 = x_u32[tid * 2 + 0];
    const uint32_t p1 = x_u32[tid * 2 + 1];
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

    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        const int gidx = g * 4 + k4;
        uint32_t a = u3_stream128_u4(wp + size_t(g * 6 + 0) * 256u, 256u, sx + gidx * 64 + 0,  0u);
        a =          u3_stream128_u4(wp + size_t(g * 6 + 3) * 256u, 256u, sx + gidx * 64 + 32, a);
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        acc = fmaf(float(int32_t((a << 1) - ((m >> 16) << 8) - sxs[gidx] * 7u + 256u * 896u)),
                   __half2float(*reinterpret_cast<const __half*>(&hh)), acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int row = b64 * 64 + r;
        if (row < logical_n_out) y[row] = acc * (x_scales[0] * out_scale);
    }
}

// ============================================================================
// Wave K (Road 1): Fused U3_g256 lm_head + Online Softmax Argmax (64-row block -> 1-CTA final)
//   Eliminates 1 MiB logits write + 1 MiB likeliest read + 64-CTA likeliest_p1 node!
//   Tie-breaking strictly picks smallest token id (matching upstream likeliest_rows).
// ============================================================================
struct U3LikeliestOut {
    int32_t token;
    float prob;
};


__device__ __forceinline__ void u3_merge_online_argmax(float& m0, int32_t& i0, float& s0,
                                                       float m1, int32_t i1, float s1) {
#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float x) { return herd::musa_math::expf_fast(x); };
#else
    auto u3_exp = [](float x) { return __expf(x); };
#endif
    if (m1 > m0) {
        s0 = s1 + ((m0 > -INFINITY && m0 > m1 - 20.0f) ? s0 * u3_exp(m0 - m1) : 0.0f);
        m0 = m1;
        i0 = i1;
    } else if (m1 == m0) {
        if (m0 > -INFINITY) {
            s0 += s1;
            i0 = min(i0, i1);
        }
    } else if (m1 > -INFINITY && m1 > m0 - 20.0f) {
        s0 += s1 * u3_exp(m1 - m0);
    }
}

__device__ __forceinline__ void u3_reduce64_online_argmax(float* sm, int32_t* si, float* ss,
                                                          int tid, float* out_m, int32_t* out_i, float* out_s) {
    __syncthreads();
    if (tid < 32) {
        float m = sm[tid];
        int32_t idx = si[tid];
        float s = ss[tid];
        u3_merge_online_argmax(m, idx, s, sm[tid + 32], si[tid + 32], ss[tid + 32]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            const float os = __shfl_xor_sync(0xffffffffu, s, off);
            u3_merge_online_argmax(m, idx, s, om, oi, os);
        }
        if (tid == 0) {
            *out_m = m;
            *out_i = idx;
            *out_s = s;
        }
    }
}

// Wave L5: Inline 256T FP32 -> U8 quantization for K=2048 U3 lm_head argmax (0-ULP parity with fast_quant_compact_u8!).
// Computes sx[512] (or padded65 sx[520]) and per-256-group sxs[8] directly in SMEM with zero extra kernel launch.
// Wave X4-B (CF-06): 0-shfl +0 B SMEM inline f32->u8 quantization reusing sx_dst[0..255].
// Guards zero/NaN/Inf/subnormal-overflow rows via valid_scale -> xsc = 0.0f, 0x80808080u, sxs = 256*128 (0 NaN, 0 LMEM).
template <bool PADDED65>
__device__ __forceinline__ float u3_inline_quant_f32_2048_256t(const float* __restrict__ x_row,
                                                               uint32_t* sx_dst,
                                                               uint32_t* sxs_dst,
                                                               float* s_wmax,
                                                               int tid) {
    float4 v0, v1;
    if ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        v0 = x4[tid * 2 + 0];
        v1 = x4[tid * 2 + 1];
    } else {
        const float* xr = x_row + tid * 8;
        v0 = make_float4(xr[0], xr[1], xr[2], xr[3]);
        v1 = make_float4(xr[4], xr[5], xr[6], xr[7]);
    }
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    float* red_f = reinterpret_cast<float*>(sx_dst);
    red_f[tid] = am;
    __syncthreads();
    if (tid < 8) {
        const float* p = red_f + tid * 32;
        float m0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) {
            m0 = fmaxf(m0, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
        }
        s_wmax[tid] = m0;
    }
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                                 fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
    const float inv_raw = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    const bool valid_scale = (row_amax > 0.0f) && isfinite(row_amax) && isfinite(inv_raw);
    const float xsc = valid_scale ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = valid_scale ? inv_raw : 0.0f;
    uint32_t ls = 0u;
    uint32_t p0 = 0x80808080u;
    uint32_t p1 = 0x80808080u;
    if (valid_scale) {
        p0 = u4_pack4_u8(v0, inv, ls);
        p1 = u4_pack4_u8(v1, inv, ls);
    } else {
        ls = 8u * 128u;
    }
    // Convergent WAR before reusing sx_dst[0..255] for 0-shfl 32-lane group sums.
    __syncthreads();
    sx_dst[tid] = ls;
    __syncthreads();
    if (tid < 8) {
        uint32_t* p = sx_dst + tid * 32;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) sum += p[k];
        sxs_dst[tid] = sum;
    }
    __syncthreads();
    const int w0 = tid * 2;
    if constexpr (PADDED65) {
        const int pad_off = (w0 >> 6) * 65 + (w0 & 63);
        sx_dst[pad_off + 0] = p0;
        sx_dst[pad_off + 1] = p1;
    } else {
        sx_dst[w0 + 0] = p0;
        sx_dst[w0 + 1] = p1;
    }
    return xsc;
}

__device__ __forceinline__ float u3_g256_gemv_r1(const uint4* __restrict__ w_u4,
                                                 const uint2* __restrict__ w_meta,
                                                 const uint32_t* sx,
                                                 const uint32_t* sxs,
                                                 int b64, int tid, int k4) {
    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        const int gidx = g * 4 + k4;
        uint32_t a = u3_stream128_u4(wp + size_t(g * 6 + 0) * 256u, 256u, sx + gidx * 64 + 0,  0u);
        a =          u3_stream128_u4(wp + size_t(g * 6 + 3) * 256u, 256u, sx + gidx * 64 + 32, a);
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        acc = fmaf(float(int32_t((a << 1) - ((m >> 16) << 8) - sxs[gidx] * 7u + 256u * 896u)),
                   __half2float(*reinterpret_cast<const __half*>(&hh)), acc);
    }
    return acc;
}

// Wave J1b/J2 + Wave M7-A + Wave M8-A: 2-word sliding-window 3-bit unpack across R rows with
// mid-block scheduling barrier (cuts 64-word SMEM load hoist storm -> <=64 VGPR, 0-ULP!).
template <int R, int RowStride = 520, bool CHECK_REM = true>
__device__ __forceinline__ void u3_dp12_u4_rN(uint32_t w0, uint32_t w1, uint32_t w2,
                                              const uint32_t* __restrict__ sx, int xoff, int rem,
                                              uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        auto do_row = [&](int r_idx, uint32_t& acc) {
            const uint32_t* p = sx + r_idx * RowStride + xoff + off;
            acc = __dp4a(ka, p[0], acc);
            acc = __dp4a(kb, p[1], acc);
        };
        do_row(0, a0);
        if constexpr (R >= 2) { if constexpr (!CHECK_REM) do_row(1, a1); else if (1 < rem) do_row(1, a1); }
        if constexpr (R >= 3) { if constexpr (!CHECK_REM) do_row(2, a2); else if (2 < rem) do_row(2, a2); }
        if constexpr (R >= 4) { if constexpr (!CHECK_REM) do_row(3, a3); else if (3 < rem) do_row(3, a3); }
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

// Wave N3 (Bomb 1): Unified 2-deep 128-bit uint4 streaming U3_g256 multi-row helper (8 VGPR ping-pong,
// 4x fewer LDGs than legacy 32-bit scalar loads, strictly 0-ULP identical accumulation order!).
template <int R, int RowStride, bool CHECK_REM = true>
__device__ __forceinline__ void u3_stream128_u4_rN(const uint4* __restrict__ wp, size_t stride,
                                                   const uint32_t* __restrict__ sx, int xoff, int rem,
                                                   uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    uint4 a = wp[0];
    uint4 b = wp[stride];
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        asm volatile("" : "+R"(c) :: "memory");
        uint32_t w0, w1, w2;
        if (c == 0) {
            w0 = a.x; w1 = a.y; w2 = a.z;
        } else if (c == 1) {
            w0 = a.w; w1 = b.x; w2 = b.y;
            a = wp[stride * 2u];
        } else if (c == 2) {
            w0 = b.z; w1 = b.w; w2 = a.x;
        } else {
            w0 = a.y; w1 = a.z; w2 = a.w;
        }
        // Decode eight activation words at one call site for each packed triplet.
        const int xo = c * 8;
        u3_dp12_u4_rN<R, RowStride, CHECK_REM>(w0, w1, w2, sx, xoff + xo, rem, a0, a1, a2, a3);
        asm volatile("" ::: "memory");
    }
}

// Wave X16-B: Straight-line 2-row U3_g256 lean helpers (strictly 0-ULP identical accumulation order
// to u3_stream128_u4_rN<2>, eliminating loop-carried uint4 PHI and 32x runtime `1 < rem` checks).
template <int RowStride, bool HAS1>
__device__ __forceinline__ void u3_dp12_u4_r2(uint32_t w0, uint32_t w1, uint32_t w2,
                                              const uint32_t* __restrict__ sx, int xoff,
                                              uint32_t& a0, uint32_t& a1) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        const uint32_t* p0 = sx + xoff + off;
        a0 = __dp4a(ka, p0[0], a0);
        a0 = __dp4a(kb, p0[1], a0);
        if constexpr (HAS1) {
            const uint32_t* p1 = p0 + RowStride;
            a1 = __dp4a(ka, p1[0], a1);
            a1 = __dp4a(kb, p1[1], a1);
        }
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

template <int RowStride, bool HAS1>
__device__ __forceinline__ void u3_stream128_u4_r2_lean(const uint4* __restrict__ wp, size_t stride,
                                                        const uint32_t* __restrict__ sx, int xoff,
                                                        uint32_t& a0, uint32_t& a1) {
    uint4 a = wp[0];
    const uint4 b = wp[stride];
    u3_dp12_u4_r2<RowStride, HAS1>(a.x, a.y, a.z, sx, xoff + 0, a0, a1);
    const uint32_t a0_w = a.w;
    a = wp[stride * 2u];
    u3_dp12_u4_r2<RowStride, HAS1>(a0_w, b.x, b.y, sx, xoff + 8, a0, a1);
    u3_dp12_u4_r2<RowStride, HAS1>(b.z, b.w, a.x, sx, xoff + 16, a0, a1);
    u3_dp12_u4_r2<RowStride, HAS1>(a.y, a.z, a.w, sx, xoff + 24, a0, a1);
}

// Wave O-1A + Wave X2: 0-shfl + native SFU + 0 B extra SMEM (reclaims 512 B implicit shfl SMEM!).
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r1_argmax_kernel(const uint4* __restrict__ w_u4,
                                    const uint2* __restrict__ w_meta,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx,
                                    float* __restrict__ bsum,
                                    int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int r = tid >> 2;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[8];
    __shared__ int32_t s_ep[2]; // [0]=b64, [1]=logical_n_out
    static_assert(sizeof(u) == 2048u && sizeof(u) + sizeof(sxs) + sizeof(s_ep) <= 2540u,
                  "U3 r1 argmax must fit the mp_21 shared-memory budget");
    if (tid == 0) {
        s_ep[0] = b64;
        s_ep[1] = logical_n_out;
    }

    // Wave X3.5: 256T parallel DP4A + 2-level tree (64T x 4 -> 8T x 8 = 12 steps, cuts 64-step serial DP4A!).
    const uint32_t x0 = x_u32[tid * 2 + 0];
    const uint32_t x1 = x_u32[tid * 2 + 1];
    u.sx[tid] = __dp4a(x0, 0x01010101u, __dp4a(x1, 0x01010101u, 0u));
    __syncthreads();
    if (tid < 64) {
        const int b = tid * 4;
        u.sx[256 + tid] = (u.sx[b] + u.sx[b + 1]) + (u.sx[b + 2] + u.sx[b + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const uint32_t* p = u.sx + 256 + tid * 8;
        sxs[tid] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    }
    __syncthreads();
    u.sx[tid * 2 + 0] = x0;
    u.sx[tid * 2 + 1] = x1;
    __syncthreads();

    int k_b64 = s_ep[0];
    asm volatile("" : "+R"(k_b64) :: "memory");
    const uint4* wp = w_u4 + size_t(k_b64) * 12u * 256u + size_t(tid);
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        asm volatile("" : "+R"(g) :: "memory");
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        const int gidx = g * 4 + k4;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            asm volatile("" : "+R"(seg) :: "memory");
            u3_stream128_u4_rN<1, 512>(wp + size_t(g * 6 + seg * 3) * 256u, 256u,
                                       u.sx, gidx * 64 + seg * 32, 1, a0, d1, d2, d3);
        }
        const uint2 wm = w_meta[size_t(k_b64) * 256u + size_t(tid)];
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
        const uint32_t wsu8 = (m >> 16) << 8;
        acc = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc);
    }

    // Convergent WAR barrier: all warps finish reading u.sx before writing union-aliased u.ep!
    __syncthreads();
    u.ep.sr[tid] = acc;
    __syncthreads();
    int e_b64 = s_ep[0];
    int e_n_out = s_ep[1];
    asm volatile("" : "+R"(e_b64), "+R"(e_n_out) :: "memory");
    if (k4 == 0) {
        const float a = (u.ep.sr[tid] + u.ep.sr[tid + 1]) + (u.ep.sr[tid + 2] + u.ep.sr[tid + 3]);
        const int row = e_b64 * 64 + r;
        const float v = a * (x_scales[0] * out_scale);
        u.ep.sm[r] = (row < e_n_out && !isnan(v)) ? v : -INFINITY;
    }
    __syncthreads();
    // Wave X3.5: 4-barrier parallel 8-way argmax + warp-0 broadcast m + 0-array staged e32 tree!
    if (tid < 8) {
        const int base8 = tid * 8;
        float m = u.ep.sm[base8];
        int32_t idx = (m > -INFINITY) ? (e_b64 * 64 + base8) : e_n_out;
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float ov = u.ep.sm[base8 + k];
            const int32_t oi = (ov > -INFINITY) ? (e_b64 * 64 + base8 + k) : e_n_out;
            if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
        }
        u.ep.m32[tid] = m;
        u.ep.i32[tid] = idx;
    }
    __syncthreads();
    if (tid < 32) {
        float m = u.ep.m32[0];
        int32_t idx = u.ep.i32[0];
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float om = u.ep.m32[k];
            const int32_t oi = u.ep.i32[k];
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        if (tid == 0) {
            u.ep.m_all = m;
            u.ep.i_all = idx;
        }
        const float v0 = u.ep.sm[tid];
        const float v1 = u.ep.sm[tid + 32];
        float e = 0.0f;
        if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
            if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
            if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
        }
        u.ep.e32[tid] = e;
    }
    __syncthreads();
    if (tid == 0) {
        const float* p = u.ep.e32;
        auto g4 = [p](int j) -> float {
            return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
        };
        const float e0 = g4(0) + g4(4);
        asm volatile("" ::: "memory");
        const float e1 = g4(2) + g4(6);
        const float even = e0 + e1;
        asm volatile("" ::: "memory");
        const float o0 = g4(1) + g4(5);
        asm volatile("" ::: "memory");
        const float o1 = g4(3) + g4(7);
        bmax[e_b64] = u.ep.m_all;
        bidx[e_b64] = u.ep.i_all;
        bsum[e_b64] = even + (o0 + o1);
    }
}

// Wave X4-B (CF-06/CF-08) + Wave X7-C: 0-shfl + native SFU + union SMEM (2,112 B <= 2,200 B) +
// u3_stream128_u4_rN<1, 512> + retired rw.wmax/ep scalar parking (V=83 -> <=48 VGPR, 0-ULP!).
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r1_inline_f32_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const float* __restrict__ x_f32,
                                               float* __restrict__ bmax,
                                               int32_t* __restrict__ bidx,
                                               float* __restrict__ bsum,
                                               int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int r = tid >> 2;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[8];
    __shared__ union {
        float wmax[8];
        int32_t ep[8];
    } rw;
    static_assert(sizeof(u) == 2048u && sizeof(u) + sizeof(sxs) + sizeof(rw) <= 2200u,
                  "U3 r1 inline f32 argmax must stay within <=2200 B SMEM");

    const float xsc = u3_inline_quant_f32_2048_256t<false>(x_f32, u.sx, sxs, rw.wmax, tid);
    if (tid == 0) {
        rw.wmax[0] = xsc;
        rw.ep[1] = b64;
        rw.ep[2] = logical_n_out;
    }
    __syncthreads();

    int k_b64 = b64;
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(k_b64) :: "memory");
#endif
    const uint4* wp = w_u4 + size_t(k_b64) * 12u * 256u + size_t(tid);
    float acc_lane = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(g) :: "memory");
#endif
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        const int gidx = g * 4 + k4;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
#if defined(__MUSA_ARCH__)
            asm volatile("" : "+R"(seg) :: "memory");
#endif
            u3_stream128_u4_rN<1, 512>(wp + size_t(g * 6 + seg * 3) * 256u, 256u,
                                       u.sx, gidx * 64 + seg * 32, 1, a0, d1, d2, d3);
        }
        const uint2 wm = w_meta[size_t(k_b64) * 256u + size_t(tid)];
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
        const uint32_t wsu8 = (m >> 16) << 8;
        acc_lane = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc_lane);
    }

    // Convergent WAR barrier: all warps finish reading u.sx before writing union-aliased u.ep!
    __syncthreads();
    u.ep.sr[tid] = acc_lane;
    __syncthreads();
    const float e_xsc = rw.wmax[0];
    int e_b64 = rw.ep[1];
    int e_n_out = rw.ep[2];
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(e_b64), "+R"(e_n_out) :: "memory");
#endif
    if (k4 == 0) {
        const float acc = (u.ep.sr[tid] + u.ep.sr[tid + 1]) + (u.ep.sr[tid + 2] + u.ep.sr[tid + 3]);
        const int row = e_b64 * 64 + r;
        const float v = acc * (e_xsc * out_scale);
        u.ep.sm[r] = (row < e_n_out && !isnan(v)) ? v : -INFINITY;
    }
    __syncthreads();
    if (tid < 8) {
        const int base8 = tid * 8;
        float m = u.ep.sm[base8];
        int32_t idx = (m > -INFINITY) ? (e_b64 * 64 + base8) : e_n_out;
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float ov = u.ep.sm[base8 + k];
            const int32_t oi = (ov > -INFINITY) ? (e_b64 * 64 + base8 + k) : e_n_out;
            if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
        }
        u.ep.m32[tid] = m;
        u.ep.i32[tid] = idx;
    }
    __syncthreads();
    if (tid < 32) {
        float m = u.ep.m32[0];
        int32_t idx = u.ep.i32[0];
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float om = u.ep.m32[k];
            const int32_t oi = u.ep.i32[k];
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        if (tid == 0) {
            u.ep.m_all = m;
            u.ep.i_all = idx;
        }
        const float v0 = u.ep.sm[tid];
        const float v1 = u.ep.sm[tid + 32];
        float e = 0.0f;
        if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
            if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
            if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
        }
        u.ep.e32[tid] = e;
    }
    __syncthreads();
    if (tid == 0) {
        const float* p = u.ep.e32;
        auto g4 = [p](int j) -> float {
            return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
        };
        const float e0 = g4(0) + g4(4);
        asm volatile("" ::: "memory");
        const float e1 = g4(2) + g4(6);
        const float even = e0 + e1;
        asm volatile("" ::: "memory");
        const float o0 = g4(1) + g4(5);
        asm volatile("" ::: "memory");
        const float o1 = g4(3) + g4(7);
        bmax[e_b64] = u.ep.m_all;
        bidx[e_b64] = u.ep.i_all;
        bsum[e_b64] = even + (o0 + o1);
    }
}

__global__ void __launch_bounds__(512)
imma_u3_argmax_final_kernel(const float* __restrict__ bmax,
                            const int32_t* __restrict__ bidx,
                            const float* __restrict__ bsum,
                            int num_blocks, int n_vocab,
                            U3LikeliestOut* __restrict__ out) {
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const size_t base = size_t(row) * size_t(num_blocks);

    float m = -INFINITY;
    int32_t at = n_vocab;
    float s = 0.0f;
    for (int b = tid; b < num_blocks; b += 512) {
        u3_merge_online_argmax(m, at, s, bmax[base + b], bidx[base + b], bsum[base + b]);
    }
    // Wave X2 (CF-06): 0-shfl 128-slot staged SMEM reduction (1,536 B <= 2,500 B).
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ float ss[128];
    if (tid < 128) { sm[tid] = m; si[tid] = at; ss[tid] = s; }
    __syncthreads();
    if (tid >= 128 && tid < 256) {
        const int i = tid - 128;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
    if (tid >= 256 && tid < 384) {
        const int i = tid - 256;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
    if (tid >= 384) {
        const int i = tid - 384;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
#pragma unroll
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) {
            float m0 = sm[tid], s0 = ss[tid]; int32_t i0 = si[tid];
            u3_merge_online_argmax(m0, i0, s0, sm[tid + st], si[tid + st], ss[tid + st]);
            sm[tid] = m0; si[tid] = i0; ss[tid] = s0;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int32_t i0 = si[0];
        const float s0 = ss[0];
        out[row].token = (i0 < n_vocab) ? i0 : 0;
        out[row].prob = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    }
}

// Wave M10-G: 8-row scalar 2-word sliding-window 3-bit unpack (0 local arrays -> 0 B LMEM, 0-ULP).
template <int RowStride = 66>
__device__ __forceinline__ void u3_dp12_u4_r8(uint32_t w0, uint32_t w1, uint32_t w2,
                                              const uint32_t* __restrict__ sx, int xoff, int rem,
                                              uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                              uint32_t& a4, uint32_t& a5, uint32_t& a6, uint32_t& a7) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        const uint32_t* p0 = sx + 0 * RowStride + xoff + off;
        a0 = __dp4a(ka, p0[0], a0); a0 = __dp4a(kb, p0[1], a0);
        if (1 < rem) { const uint32_t* p1 = sx + 1 * RowStride + xoff + off; a1 = __dp4a(ka, p1[0], a1); a1 = __dp4a(kb, p1[1], a1); }
        if (2 < rem) { const uint32_t* p2 = sx + 2 * RowStride + xoff + off; a2 = __dp4a(ka, p2[0], a2); a2 = __dp4a(kb, p2[1], a2); }
        if (3 < rem) { const uint32_t* p3 = sx + 3 * RowStride + xoff + off; a3 = __dp4a(ka, p3[0], a3); a3 = __dp4a(kb, p3[1], a3); }
        if (4 < rem) { const uint32_t* p4 = sx + 4 * RowStride + xoff + off; a4 = __dp4a(ka, p4[0], a4); a4 = __dp4a(kb, p4[1], a4); }
        if (5 < rem) { const uint32_t* p5 = sx + 5 * RowStride + xoff + off; a5 = __dp4a(ka, p5[0], a5); a5 = __dp4a(kb, p5[1], a5); }
        if (6 < rem) { const uint32_t* p6 = sx + 6 * RowStride + xoff + off; a6 = __dp4a(ka, p6[0], a6); a6 = __dp4a(kb, p6[1], a6); }
        if (7 < rem) { const uint32_t* p7 = sx + 7 * RowStride + xoff + off; a7 = __dp4a(ka, p7[0], a7); a7 = __dp4a(kb, p7[1], a7); }
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

// Wave M5-A2 + Wave M8-A + Wave X2: 0-shfl zero-reload 2-Pass (g=0/g=1) SMEM<=2,176 B helpers (+0 B SMEM, 0-ULP).
__device__ __forceinline__ void
u3_load_prequant_r2_g0(const uint32_t* __restrict__ x_u32, int row_base, int rem,
                       uint32_t* sx, uint32_t* sxs,
                       uint32_t& q_hi0, uint32_t& q_hi1) {
    const int tid = int(threadIdx.x);
    const int row_half = tid >> 7; // 0 -> row 0, 1 -> row 1
    const int lt = tid & 127;      // 4 warps x 32 threads = 4 groups x 64 words
    const int grp = lt >> 5;
    const int dst_pad = grp * 65 + (lt & 31) * 2;
    uint32_t lo0 = 0x80808080u, lo1 = 0x80808080u;
    q_hi0 = 0x80808080u;
    q_hi1 = 0x80808080u;
    uint32_t ls_lo = 0u, ls_hi = 0u;
    if (row_half < rem) {
        const uint32_t* xr = x_u32 + size_t(row_base + row_half) * 512u;
        lo0 = xr[lt * 2 + 0];
        lo1 = xr[lt * 2 + 1];
        ls_lo = __dp4a(lo0, 0x01010101u, __dp4a(lo1, 0x01010101u, 0u));
        q_hi0 = xr[256 + lt * 2 + 0];
        q_hi1 = xr[256 + lt * 2 + 1];
        ls_hi = __dp4a(q_hi0, 0x01010101u, __dp4a(q_hi1, 0x01010101u, 0u));
    }
    // Wave X3.5: 2-level parallel 0-shfl group-sum tree in sx[0..511] (128T x 4 -> 16T x 8, cuts 32-step serial loop).
    sx[tid] = ls_lo;
    sx[256 + tid] = ls_hi;
    __syncthreads();
    if (tid < 128) {
        const int b = tid * 4;
        sx[b] = (sx[b] + sx[b + 1]) + (sx[b + 2] + sx[b + 3]);
    }
    __syncthreads();
    if (tid < rem * 8) {
        const int ri = tid >> 3;
        const int g8 = tid & 7;
        const uint32_t* sp = (g8 < 4) ? (sx + (ri * 4 + g8) * 32)
                                      : (sx + 256 + (ri * 4 + (g8 - 4)) * 32);
        sxs[ri * 8 + g8] = ((sp[0] + sp[4]) + (sp[8] + sp[12])) +
                           ((sp[16] + sp[20]) + (sp[24] + sp[28]));
    }
    __syncthreads();
    if (row_half < rem) {
        sx[row_half * 260 + dst_pad + 0] = lo0;
        sx[row_half * 260 + dst_pad + 1] = lo1;
    }
    __syncthreads();
}

__device__ __forceinline__ void
u3_quant_f32_r2_g0(const float* __restrict__ x_f32, int row_base, int rem,
                   uint32_t* sx, uint32_t* sxs, float* s_wmax, uint32_t* s_wsum,
                   uint32_t& q0_hi, uint32_t& q1_hi) {
    (void)s_wsum;
    const int tid = int(threadIdx.x);
    const int pad_t = (tid >> 6) * 65 + (tid & 63);
    float sc0 = 0.0f, sc1 = 0.0f;
    q0_hi = 0x80808080u; q1_hi = 0x80808080u;
    // Upper half sx[260..515] is strictly disjoint from row-0 sx[0..259] across both ri=0 and ri=1!
    uint32_t* red_u = sx + 260;
    float* red_f = reinterpret_cast<float*>(red_u);
#pragma unroll 1
    for (int ri = 0; ri < rem; ++ri) {
        const float4* x4 = reinterpret_cast<const float4*>(x_f32 + size_t(row_base + ri) * 2048u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        red_f[tid] = am;
        __syncthreads();
        if (tid < 8) {
            const float* p = red_f + tid * 32;
            float m0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
            for (int j = 1; j < 8; ++j) {
                m0 = fmaxf(m0, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
            }
            s_wmax[tid] = m0;
        }
        __syncthreads();
        const float row_amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                                     fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
        const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        if (ri == 0) sc0 = sc; else sc1 = sc;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t p0 = 0x80808080u, p1 = 0x80808080u;
        uint32_t ls0 = 4u * 128u, ls1 = 4u * 128u;
        if (row_amax > 0.0f) {
            ls0 = 0u; ls1 = 0u;
            p0 = u4_pack4_u8(v0, inv, ls0);
            p1 = u4_pack4_u8(v1, inv, ls1);
        }
        if (ri == 0) q0_hi = p1; else q1_hi = p1;
        // 0-shfl 64-lane group-sum reductions in red_u[0..255] before publishing p0 to sx[ri*260..].
        red_u[tid] = ls0;
        __syncthreads();
        if (tid < 4) {
            uint32_t* p = red_u + tid * 64;
            uint32_t sum = 0u;
#pragma unroll 1
            for (int k = 0; k < 64; ++k) sum += p[k];
            sxs[ri * 8 + tid] = sum;
        }
        __syncthreads();
        red_u[tid] = ls1;
        __syncthreads();
        if (tid < 4) {
            uint32_t* p = red_u + tid * 64;
            uint32_t sum = 0u;
#pragma unroll 1
            for (int k = 0; k < 64; ++k) sum += p[k];
            sxs[ri * 8 + 4 + tid] = sum;
        }
        __syncthreads();
        sx[ri * 260 + pad_t] = p0;
        __syncthreads();
    }
    // Wave M8-A: Park CTA-uniform row scales in retired s_wmax[0..1] (kills cross-4-step xsc0/xsc1 live VGPRs!).
    if (tid == 0) {
        s_wmax[0] = sc0;
        s_wmax[1] = sc1;
    }
    __syncthreads();
}

// Wave M10-A4 + Wave X2: 0-shfl zero-reload 4-Pass (step=0..3) helpers for R==4 U3_g256 dense/argmax kernels (+0 B SMEM).
__device__ __forceinline__ void
u3_load_prequant_r4_step0(const uint32_t* __restrict__ x_u32, int row_base, int rem,
                          uint32_t* sx, uint32_t* sxs,
                          uint32_t& p0_0, uint32_t& p0_1, uint32_t& p1_0, uint32_t& p1_1,
                          uint32_t& p2_0, uint32_t& p2_1, uint32_t& p3_0, uint32_t& p3_1) {
    const int tid = int(threadIdx.x);
    const int w0 = tid * 2;
    const int grp = tid >> 5;                            // 0..7 (1 warp = 64 words = 256 elems)
    const int in_g = (tid & 31) * 2;                     // 0, 2, ..., 62
    const int my_step = ((grp >> 2) << 1) | (in_g >> 5); // 0..3 = g*2 + c
    const int dst_off = (grp & 3) * 33 + (in_g & 31);    // 0..129 (+1 <= 130 < 132)
    auto load_row = [&](int ri, uint32_t& o0, uint32_t& o1) {
        o0 = 0x80808080u;
        o1 = 0x80808080u;
        uint32_t ls = 0u;
        if (ri < rem) {
            const uint32_t* xr = x_u32 + size_t(row_base + ri) * 512u;
            o0 = xr[w0 + 0];
            o1 = xr[w0 + 1];
            ls = __dp4a(o0, 0x01010101u, __dp4a(o1, 0x01010101u, 0u));
        }
        sx[tid] = ls;
        __syncthreads();
        if (ri < rem && tid < 8) {
            uint32_t* p = sx + tid * 32;
            uint32_t sum = 0u;
#pragma unroll 1
            for (int k = 0; k < 32; ++k) sum += p[k];
            sxs[ri * 8 + tid] = sum;
        }
        __syncthreads();
    };
    load_row(0, p0_0, p0_1);
    load_row(1, p1_0, p1_1);
    load_row(2, p2_0, p2_1);
    load_row(3, p3_0, p3_1);
    if (my_step == 0) {
        sx[0 * 132 + dst_off + 0] = p0_0; sx[0 * 132 + dst_off + 1] = p0_1;
        if (1 < rem) { sx[1 * 132 + dst_off + 0] = p1_0; sx[1 * 132 + dst_off + 1] = p1_1; }
        if (2 < rem) { sx[2 * 132 + dst_off + 0] = p2_0; sx[2 * 132 + dst_off + 1] = p2_1; }
        if (3 < rem) { sx[3 * 132 + dst_off + 0] = p3_0; sx[3 * 132 + dst_off + 1] = p3_1; }
    }
    __syncthreads();
}

__device__ __forceinline__ void
u3_swap_prequant_r4_step(int next_step, int rem, uint32_t* sx,
                         uint32_t p0_0, uint32_t p0_1, uint32_t p1_0, uint32_t p1_1,
                         uint32_t p2_0, uint32_t p2_1, uint32_t p3_0, uint32_t p3_1) {
    const int tid = int(threadIdx.x);
    const int grp = tid >> 5;
    const int in_g = (tid & 31) * 2;
    const int my_step = ((grp >> 2) << 1) | (in_g >> 5);
    const int dst_off = (grp & 3) * 33 + (in_g & 31);
    __syncthreads(); // Convergent WAR barrier: all warps finish reading current step sx!
    if (my_step == next_step) {
        sx[0 * 132 + dst_off + 0] = p0_0; sx[0 * 132 + dst_off + 1] = p0_1;
        if (1 < rem) { sx[1 * 132 + dst_off + 0] = p1_0; sx[1 * 132 + dst_off + 1] = p1_1; }
        if (2 < rem) { sx[2 * 132 + dst_off + 0] = p2_0; sx[2 * 132 + dst_off + 1] = p2_1; }
        if (3 < rem) { sx[3 * 132 + dst_off + 0] = p3_0; sx[3 * 132 + dst_off + 1] = p3_1; }
    }
    __syncthreads(); // Convergent RAW barrier: next step sx ready!
}

__device__ __forceinline__ void
u3_quant_f32_r4_step0(const float* __restrict__ x_f32, int row_base, int rem,
                      uint32_t* sx, uint32_t* sxs, float* s_wmax, uint32_t* s_wsum,
                      uint32_t& p0_0, uint32_t& p0_1, uint32_t& p1_0, uint32_t& p1_1,
                      uint32_t& p2_0, uint32_t& p2_1, uint32_t& p3_0, uint32_t& p3_1) {
    (void)s_wsum;
    const int tid = int(threadIdx.x);
    const int g4 = tid >> 6;                  // 0..3
    const int my_c = (tid >> 5) & 1;          // 0 -> step 0/2, 1 -> step 1/3
    const int dst_off = g4 * 33 + (tid & 31); // 0..130 < 132
    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
    p0_0 = p0_1 = p1_0 = p1_1 = p2_0 = p2_1 = p3_0 = p3_1 = 0x80808080u;
    float* red_f = reinterpret_cast<float*>(sx);
#pragma unroll 1
    for (int ri = 0; ri < rem; ++ri) {
        const float4* x4 = reinterpret_cast<const float4*>(x_f32 + size_t(row_base + ri) * 2048u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        red_f[tid] = am;
        __syncthreads();
        if (tid < 8) {
            const float* p = red_f + tid * 32;
            float m0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
            for (int j = 1; j < 8; ++j) {
                m0 = fmaxf(m0, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
            }
            s_wmax[tid] = m0;
        }
        __syncthreads();
        const float row_amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                                     fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
        const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        if (ri == 0) sc0 = sc; else if (ri == 1) sc1 = sc; else if (ri == 2) sc2 = sc; else sc3 = sc;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t q0 = 0x80808080u, q1 = 0x80808080u;
        uint32_t ls0 = 4u * 128u, ls1 = 4u * 128u;
        if (row_amax > 0.0f) {
            ls0 = 0u; ls1 = 0u;
            q0 = u4_pack4_u8(v0, inv, ls0);
            q1 = u4_pack4_u8(v1, inv, ls1);
        }
        if (ri == 0) { p0_0 = q0; p0_1 = q1; }
        else if (ri == 1) { p1_0 = q0; p1_1 = q1; }
        else if (ri == 2) { p2_0 = q0; p2_1 = q1; }
        else { p3_0 = q0; p3_1 = q1; }
        sx[tid] = ls0;
        __syncthreads();
        if (tid < 4) {
            uint32_t* p = sx + tid * 64;
            uint32_t sum = 0u;
#pragma unroll 1
            for (int k = 0; k < 64; ++k) sum += p[k];
            sxs[ri * 8 + tid] = sum;
        }
        __syncthreads();
        sx[tid] = ls1;
        __syncthreads();
        if (tid < 4) {
            uint32_t* p = sx + tid * 64;
            uint32_t sum = 0u;
#pragma unroll 1
            for (int k = 0; k < 64; ++k) sum += p[k];
            sxs[ri * 8 + 4 + tid] = sum;
        }
        __syncthreads();
    }
    // Deferred step-0 write after all 0-shfl reductions retire sx[0..255].
    // Inactive rows hold 0x80808080u in p1..p3 and sxs=0u so R==4 K-loop is 100% branchless!
    if (tid < 32 && (tid >> 3) >= rem) sxs[tid] = 0u;
    if (my_c == 0) {
        sx[0 * 132 + dst_off] = p0_0;
        sx[1 * 132 + dst_off] = p1_0;
        sx[2 * 132 + dst_off] = p2_0;
        sx[3 * 132 + dst_off] = p3_0;
    }
    // Park CTA-uniform row scales in retired s_wmax[0..3] (0 extra SMEM, kills cross-loop xsc0..3 VGPRs!).
    if (tid == 0) {
        s_wmax[0] = sc0; s_wmax[1] = sc1; s_wmax[2] = sc2; s_wmax[3] = sc3;
    }
    __syncthreads();
}

__device__ __forceinline__ void
u3_swap_f32_r4_step(int next_step, int rem, uint32_t* sx,
                    uint32_t p0_0, uint32_t p0_1, uint32_t p1_0, uint32_t p1_1,
                    uint32_t p2_0, uint32_t p2_1, uint32_t p3_0, uint32_t p3_1) {
    (void)rem;
    const int tid = int(threadIdx.x);
    const int g4 = tid >> 6;
    const int my_c = (tid >> 5) & 1;
    const int dst_off = g4 * 33 + (tid & 31);
    const int want_c = next_step & 1;
    const bool use_hi = (next_step >= 2);
    __syncthreads(); // Convergent WAR barrier: all warps finish reading current step sx!
    if (my_c == want_c) {
        sx[0 * 132 + dst_off] = use_hi ? p0_1 : p0_0;
        sx[1 * 132 + dst_off] = use_hi ? p1_1 : p1_0;
        sx[2 * 132 + dst_off] = use_hi ? p2_1 : p2_0;
        sx[3 * 132 + dst_off] = use_hi ? p3_1 : p3_0;
    }
    __syncthreads(); // Convergent RAW barrier: next step sx ready!
}

// Dense K=2048 U3_g256 Multi-Row Decode & Prefill (R in {2, 4}; R==2 2-Pass 2,144 B & R==4 4-Pass 2,240 B <= 3 KiB!).
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_rN_prequant_kernel(const uint4* __restrict__ w_u4,
                                      const uint2* __restrict__ w_meta,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      float* __restrict__ y,
                                      int logical_n_out, int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;

    const int r = tid >> 2;
    const int k4 = tid & 3;
    constexpr int kRowStride = (R == 2) ? 260 : 132;

    __shared__ uint32_t sx[R * kRowStride];
    __shared__ uint32_t sxs[R * 8];
    uint32_t q_hi0 = 0x80808080u, q_hi1 = 0x80808080u;
    uint32_t p0_0 = 0x80808080u, p0_1 = 0x80808080u, p1_0 = 0x80808080u, p1_1 = 0x80808080u;
    uint32_t p2_0 = 0x80808080u, p2_1 = 0x80808080u, p3_0 = 0x80808080u, p3_1 = 0x80808080u;

    if constexpr (R == 2) {
        u3_load_prequant_r2_g0(x_u32, row_base, rem, sx, sxs, q_hi0, q_hi1);
    } else {
        u3_load_prequant_r4_step0(x_u32, row_base, rem, sx, sxs,
                                  p0_0, p0_1, p1_0, p1_1, p2_0, p2_1, p3_0, p3_1);
    }

    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Wave M2 (O-10b) + Wave M5-A2 + Wave M7-A + Wave M8-A + Wave M10-A4: Flattened 4-step advancing wp += 768u +
    // post-prefetch scheduling barriers + R==4 4-Pass kRowStride=132 (<= 2,772 B ELF SMEM <= 3 KiB, 0-ULP!).
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint4 wa = wp[0];
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        const int gidx = g * 4 + k4;
        const int xoff = (R == 2) ? (k4 * 65 + c * 32) : (k4 * 33);
        const uint4* wc = wp;
        const uint4 wbv = wc[256u];
        u3_dp12_u4_rN<R, kRowStride>(wa.x, wa.y, wa.z, sx, xoff + 0, rem, a0, a1, a2, a3);
        asm volatile("" ::: "memory");
        const uint32_t c0 = wa.w;
        const uint4 wcv = wc[512u];
        u3_dp12_u4_rN<R, kRowStride>(c0, wbv.x, wbv.y, sx, xoff + 8, rem, a0, a1, a2, a3);
        asm volatile("" ::: "memory");
        u3_dp12_u4_rN<R, kRowStride>(wbv.z, wbv.w, wcv.x, sx, xoff + 16, rem, a0, a1, a2, a3);
        if (step + 1 < 4) wa = wc[768u];
        asm volatile("" ::: "memory");
        u3_dp12_u4_rN<R, kRowStride>(wcv.y, wcv.z, wcv.w, sx, xoff + 24, rem, a0, a1, a2, a3);
        wp += 768u;
        if (c == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 8 + gidx] * 7u + 256u * 896u)), sc, acc0);
            if constexpr (R >= 2) if (1 < rem) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 8 + gidx] * 7u + 256u * 896u)), sc, acc1);
            if constexpr (R >= 3) if (2 < rem) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 8 + gidx] * 7u + 256u * 896u)), sc, acc2);
            if constexpr (R >= 4) if (3 < rem) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 8 + gidx] * 7u + 256u * 896u)), sc, acc3);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            if constexpr (R == 2) {
                if (g == 0) {
                    __syncthreads(); // Convergent WAR barrier before swapping g=1 into sx!
                    const int rh = tid >> 7;
                    const int lt = tid & 127;
                    const int dp = (lt >> 5) * 65 + (lt & 31) * 2;
                    if (rh < rem) {
                        sx[rh * 260 + dp + 0] = q_hi0;
                        sx[rh * 260 + dp + 1] = q_hi1;
                    }
                    __syncthreads();
                }
            }
        }
        if constexpr (R == 4) {
            if (step + 1 < 4) {
                u3_swap_prequant_r4_step(step + 1, rem, sx,
                                         p0_0, p0_1, p1_0, p1_1, p2_0, p2_1, p3_0, p3_1);
            }
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    if constexpr (R >= 2) { acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2); }
    if constexpr (R >= 3) { acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2); }
    if constexpr (R >= 4) { acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2); }
    if (k4 == 0) {
        const int row = b64 * 64 + r;
        if (row < logical_n_out) {
            y[size_t(row_base + 0) * size_t(logical_n_out) + size_t(row)] = acc0 * (x_scales[row_base + 0] * out_scale);
            if constexpr (R >= 2) if (1 < rem) y[size_t(row_base + 1) * size_t(logical_n_out) + size_t(row)] = acc1 * (x_scales[row_base + 1] * out_scale);
            if constexpr (R >= 3) if (2 < rem) y[size_t(row_base + 2) * size_t(logical_n_out) + size_t(row)] = acc2 * (x_scales[row_base + 2] * out_scale);
            if constexpr (R >= 4) if (3 < rem) y[size_t(row_base + 3) * size_t(logical_n_out) + size_t(row)] = acc3 * (x_scales[row_base + 3] * out_scale);
        }
    }
}

// One 16-lane group supplies 128 activations of one row. Each step
// reads a different quarter; only the 256-element group sum survives (Wave X2/X8-B1: 0-shfl, +0 B SMEM,
// inactive rows deterministically zero-filled to 0x80808080u / sxs=0u for branchless R==4 K-loop).
__device__ __forceinline__ void
u3_load_prequant_r4_tile(const uint32_t* __restrict__ x_u32, int row_base, int rem,
                         int step, uint32_t* sx, uint32_t* sxs) {
    const int tid = int(threadIdx.x);
    const int ri = tid >> 6;
    const int group = ((step >> 1) * 4) + ((tid >> 4) & 3);
    const int pair = (tid & 15) * 2;
    const int dst = ri * 132 + (group & 3) * 33 + pair;
    if (ri < rem) {
        const int src = group * 64 + (step & 1) * 32 + pair;
        const uint32_t* row = x_u32 + size_t(row_base + ri) * 512u;
        sx[dst] = row[src];
        sx[dst + 1] = row[src + 1];
    } else {
        sx[dst] = 0x80808080u;
        sx[dst + 1] = 0x80808080u;
    }
    __syncthreads();
    if (tid < 16) {
        const int rr = tid >> 2;
        const int g4 = tid & 3;
        const int i = rr * 8 + ((step >> 1) * 4 + g4);
        if (rr < rem) {
            uint32_t* gp = sx + rr * 132 + g4 * 33;
            uint32_t sum = 0u;
#pragma unroll 1
            for (int k = 0; k < 32; k += 4) {
                sum = __dp4a(gp[k + 0], 0x01010101u, sum);
                sum = __dp4a(gp[k + 1], 0x01010101u, sum);
                sum = __dp4a(gp[k + 2], 0x01010101u, sum);
                sum = __dp4a(gp[k + 3], 0x01010101u, sum);
            }
            sxs[i] = (step & 1) ? (sxs[i] + sum) : sum;
        } else {
            sxs[i] = 0u;
        }
    }
    __syncthreads();
}

// Stream one weight tile for all rows, with per-row online softmax and argmax (Wave X2: 0-shfl + SFU + 0 B SMEM growth).
template <int R, bool INLINE_F32 = false>
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_rN_argmax_kernel(const uint4* __restrict__ w_u4,
                                    const uint2* __restrict__ w_meta,
                                    const float* __restrict__ x_f32,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx,
                                    float* __restrict__ bsum,
                                    int num_blocks, int logical_n_out,
                                    int total_rows, float out_scale) {
    static_assert(R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;

    const int k4 = tid & 3;
    constexpr int kRowStride = (R == 2) ? 260 : 132;
    constexpr bool kCheckRem = (R != 4);

    __shared__ union {
        uint32_t sx[R * kRowStride];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[R * 8];
    __shared__ union {
        float s_wmax[8];
        uint32_t s_wsum[8];
        int32_t s_ep[8];
    } rw;
    __shared__ uint64_t s_ptrs[2]; // Wave X8-B1: +16 B SMEM (R=2: 2192<=2208 B, R=4: 2288<=2304 B), parks x_u32/w_meta!
    uint32_t q_hi0 = 0x80808080u, q_hi1 = 0x80808080u;
    uint32_t p0_0 = 0x80808080u, p0_1 = 0x80808080u, p1_0 = 0x80808080u, p1_1 = 0x80808080u;
    uint32_t p2_0 = 0x80808080u, p2_1 = 0x80808080u, p3_0 = 0x80808080u, p3_1 = 0x80808080u;

    // Park 64-bit pointers BEFORE quant/load barriers (+0 barriers, 0 RAW race!).
    if (tid == 0) {
        s_ptrs[0] = reinterpret_cast<uint64_t>(x_u32);
        s_ptrs[1] = reinterpret_cast<uint64_t>(w_meta);
    }

    if constexpr (R == 2) {
        if constexpr (INLINE_F32) {
            u3_quant_f32_r2_g0(x_f32, row_base, rem, u.sx, sxs, rw.s_wmax, rw.s_wsum, q_hi0, q_hi1);
        } else {
            u3_load_prequant_r2_g0(x_u32, row_base, rem, u.sx, sxs, q_hi0, q_hi1);
        }
    } else {
        if constexpr (INLINE_F32) {
            u3_quant_f32_r4_step0(x_f32, row_base, rem, u.sx, sxs, rw.s_wmax, rw.s_wsum,
                                  p0_0, p0_1, p1_0, p1_1, p2_0, p2_1, p3_0, p3_1);
        } else {
            u3_load_prequant_r4_tile(x_u32, row_base, rem, 0, u.sx, sxs);
        }
    }
    // Wave X7-C/X8-B1: Park epilogue-only scalars + rem in rw.s_ep[4..7] AFTER quant/load
    // (disjoint from rw.s_wmax[0..3]; visible after step-0/epilogue __syncthreads(), +0 barriers, 0 RAW race!).
    if constexpr (INLINE_F32) {
        if (tid == 0) {
            rw.s_ep[4] = b64;
            rw.s_ep[5] = num_blocks;
            rw.s_ep[6] = logical_n_out;
            rw.s_ep[7] = (row_base << 3) | (rem & 7);
        }
    } else {
        if (tid == 0) {
            rw.s_ep[4] = b64;
            rw.s_ep[5] = num_blocks;
            rw.s_ep[6] = logical_n_out;
            rw.s_ep[7] = (row_base << 3) | (rem & 7);
        }
    }

    int k_b64 = b64;
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(k_b64) :: "memory");
#endif
    const uint4* wp = w_u4 + size_t(k_b64) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Each step consumes three uint4 vectors per lane. Keep one triplet
    // decoder live and share the weights across all active rows.
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        const int gidx = g * 4 + k4;
        const int xoff = (R == 2) ? (k4 * 65 + c * 32) : (k4 * 33);
        u3_stream128_u4_rN<R, kRowStride, kCheckRem>(wp, 256u, u.sx, xoff, kCheckRem ? rem : R, a0, a1, a2, a3);
        wp += 768u;
        if (c == 1) {
            const uint2* wm_p = reinterpret_cast<const uint2*>(s_ptrs[1]);
            const uint2 wm = wm_p[size_t(k_b64) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 8 + gidx] * 7u + 256u * 896u)), sc, acc0);
            if constexpr (R >= 2) if (R == 4 || 1 < rem) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 8 + gidx] * 7u + 256u * 896u)), sc, acc1);
            if constexpr (R >= 3) if (R == 4 || 2 < rem) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 8 + gidx] * 7u + 256u * 896u)), sc, acc2);
            if constexpr (R >= 4) if (R == 4 || 3 < rem) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 8 + gidx] * 7u + 256u * 896u)), sc, acc3);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            if constexpr (R == 2) {
                if (g == 0) {
                    __syncthreads(); // Convergent WAR barrier before swapping g=1 into u.sx!
                    if constexpr (INLINE_F32) {
                        const int pad_t = (tid >> 6) * 65 + (tid & 63);
                        u.sx[0 * 260 + pad_t] = q_hi0;
                        if (1 < rem) u.sx[1 * 260 + pad_t] = q_hi1;
                    } else {
                        const int rh = tid >> 7;
                        const int lt = tid & 127;
                        const int dp = (lt >> 5) * 65 + (lt & 31) * 2;
                        if (rh < rem) {
                            u.sx[rh * 260 + dp + 0] = q_hi0;
                            u.sx[rh * 260 + dp + 1] = q_hi1;
                        }
                    }
                    __syncthreads();
                }
            }
        }
        if constexpr (R == 4) {
            if (step + 1 < 4) {
                if constexpr (INLINE_F32) {
                    u3_swap_f32_r4_step(step + 1, R, u.sx,
                                        p0_0, p0_1, p1_0, p1_1, p2_0, p2_1, p3_0, p3_1);
                } else {
                    __syncthreads();
                    const int p7 = rw.s_ep[7];
                    u3_load_prequant_r4_tile(reinterpret_cast<decltype(x_u32)>(s_ptrs[0]),
                                             p7 >> 3, p7 & 7, step + 1, u.sx, sxs);
                }
            }
        }
    }
    // Convergent WAR barrier: all warps finish reading u.sx before emit_row writes union-aliased u.ep!
    // Also serves as RAW barrier for rw.s_ep[4..7].
    __syncthreads();
    int e_b64 = rw.s_ep[4];
    int e_nblk = rw.s_ep[5];
    int e_nout = rw.s_ep[6];
    int e_p7 = rw.s_ep[7];
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(e_b64), "+R"(e_nblk), "+R"(e_nout), "+R"(e_p7) :: "memory");
#endif
    const int e_rbase = e_p7 >> 3;
    const int e_rem = e_p7 & 7;
    auto emit_row = [&](int ri, float acc_v, float row_xsc, bool need_end_sync) {
        const int etid = int(threadIdx.x);
        const int er = etid >> 2;
        const int ek4 = etid & 3;
        u.ep.sr[etid] = acc_v;
        __syncthreads();
        if (ek4 == 0) {
            const float a = (u.ep.sr[etid] + u.ep.sr[etid + 1]) + (u.ep.sr[etid + 2] + u.ep.sr[etid + 3]);
            const int row = e_b64 * 64 + er;
            const float v = a * (row_xsc * out_scale);
            u.ep.sm[er] = (row < e_nout && !isnan(v)) ? v : -INFINITY;
        }
        __syncthreads();
        if (tid < 8) {
            const int base8 = tid * 8;
            float m = u.ep.sm[base8];
            int32_t idx = (m > -INFINITY) ? (e_b64 * 64 + base8) : e_nout;
#pragma unroll 1
            for (int k = 1; k < 8; ++k) {
                const float ov = u.ep.sm[base8 + k];
                const int32_t oi = (ov > -INFINITY) ? (e_b64 * 64 + base8 + k) : e_nout;
                if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
            }
            u.ep.m32[tid] = m;
            u.ep.i32[tid] = idx;
        }
        __syncthreads();
        if (tid < 32) {
            float m = u.ep.m32[0];
            int32_t idx = u.ep.i32[0];
#pragma unroll 1
            for (int k = 1; k < 8; ++k) {
                const float om = u.ep.m32[k];
                const int32_t oi = u.ep.i32[k];
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            if (tid == 0) {
                u.ep.m_all = m;
                u.ep.i_all = idx;
            }
            const float v0 = u.ep.sm[tid];
            const float v1 = u.ep.sm[tid + 32];
            float e = 0.0f;
            if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
                if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
            }
            u.ep.e32[tid] = e;
        }
        __syncthreads();
        if (tid == 0) {
            const float* p = u.ep.e32;
            auto g4 = [p](int j) -> float {
                return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
            };
            const float e0 = g4(0) + g4(4);
            asm volatile("" ::: "memory");
            const float e1 = g4(2) + g4(6);
            const float even = e0 + e1;
            asm volatile("" ::: "memory");
            const float o0 = g4(1) + g4(5);
            asm volatile("" ::: "memory");
            const float o1 = g4(3) + g4(7);
            const size_t o = size_t(e_rbase + ri) * size_t(e_nblk) + size_t(e_b64);
            bmax[o] = u.ep.m_all;
            bidx[o] = u.ep.i_all;
            bsum[o] = even + (o0 + o1);
        }
        if (need_end_sync) __syncthreads();
    };
#pragma unroll 1
    for (int ri = 0; ri < e_rem; ++ri) {
        float acc_v = (ri == 0) ? acc0 : acc1;
        if constexpr (R == 4) {
            if (ri == 2) acc_v = acc2;
            else if (ri == 3) acc_v = acc3;
        }
        const float row_xsc = INLINE_F32 ? rw.s_wmax[ri] : x_scales[e_rbase + ri];
        emit_row(ri, acc_v, row_xsc, ri + 1 < e_rem);
    }
}

// Wave CDM-9C1-v2: Single-pass 32-row/CTA, Warp-Shuffle 2-group x 4-row U3_g256 r8 lm_head argmax.
// 7,760 CTAs (same as split4!), 1x 198.5 MiB weight read (half of split4!), ZERO s_w SMEM traffic
// (warp-local __shfl_sync broadcasts uint4 weight slices between r_grp=0 and r_grp=1), 2-deep weight
// prefetch, 2,240 B raw SMEM (~2,772 B ELF <= 3,072 B cliff), <= 64 VGPR, 0 LMEM, 0 ATOM, 0-ULP!
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_32row_argmax_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int num_blocks, int logical_n_out,
                                          int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int half32 = b32 & 1;
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    if (rem <= 0) return;

    const int warp = tid >> 5;   // 0..7 (each warp owns 4 output rows x 4 k4 = 16 weight slots)
    const int lane = tid & 31;   // 0..31
    const int r_grp = lane >> 4; // 0 -> rows 0..3, 1 -> rows 4..7
    const int lt16 = lane & 15;  // r4*4 + k4
    const int r4 = lt16 >> 2;    // 0..3
    const int k4 = lt16 & 3;     // 0..3
    const int w_slot = half32 * 128 + warp * 16 + lt16;

    constexpr int kRowStride = 66; // [0..15]=g0, [16..31]=g1, [32]=pad, [33..48]=g2, [49..64]=g3, [65]=pad
    __shared__ union {
        uint32_t sx[8 * kRowStride]; // 2,112 B
        float sm[8][32];             // 1,024 B (epilogue: 8 rows x 32 output cols)
    } u;
    __shared__ uint32_t sxs[8 * 4];  //   128 B -> 2,240 B total raw SMEM (~2,772 B ELF <= 3,072 B!)
    static_assert(sizeof(u) + sizeof(sxs) == 2240u, "r8_32row raw SMEM must stay 2,240 B");

    const int my_r0 = r_grp * 4;
    const int rem_g = (my_r0 < rem) ? min(4, rem - my_r0) : 0;
    const int xoff = (k4 >> 1) * 33 + (k4 & 1) * 16;

    auto load_sub = [&](int g, int q) {
        const int load_row = tid >> 5;
        if (load_row < rem) {
            const int load_grp4 = (tid & 31) >> 3;
            const int load_l8 = tid & 7;
            const int load_dst = (load_grp4 >> 1) * 33 + (load_grp4 & 1) * 16 + load_l8 * 2;
            const uint32_t* xr = x_u32 + size_t(row_base + load_row) * 512u;
            const int x_idx = (g * 4 + load_grp4) * 64 + q * 16 + load_l8 * 2;
            const uint32_t lo0 = xr[x_idx + 0];
            const uint32_t lo1 = xr[x_idx + 1];
            u.sx[load_row * kRowStride + load_dst + 0] = lo0;
            u.sx[load_row * kRowStride + load_dst + 1] = lo1;
            uint32_t ls = __dp4a(lo0, 0x01010101u, __dp4a(lo1, 0x01010101u, 0u));
            ls += __shfl_xor_sync(0xffffffffu, ls, 4);
            ls += __shfl_xor_sync(0xffffffffu, ls, 2);
            ls += __shfl_xor_sync(0xffffffffu, ls, 1);
            if (load_l8 == 0) {
                const int sidx = load_row * 4 + load_grp4;
                if (q == 0) sxs[sidx] = ls;
                else sxs[sidx] += ls;
            }
        }
        __syncthreads();
    };

    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(w_slot);
    // r_grp==0 holds wa (wp[0]), r_grp==1 holds wb (wp[256u]).
    uint4 w_cur = wp[size_t(r_grp) * 256u];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    auto from0 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 0) ? v : peer;
    };
    auto from1 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 1) ? v : peer;
    };

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;

        // Unconditional barrier structure (no "+R" on barrier-containing loops) + single-site triplet decoder
        // + zero-SMEM __shfl_xor_sync(16) + zero-extra-VGPR in-place 2-deep prefetch!
#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            load_sub(g, c * 2 + sub);
            if (sub == 1) wp += 768u;
#pragma unroll 1
            for (int t = 0; t < 2; ++t) {
                const int idx = sub * 2 + t;
                uint32_t w0, w1, w2;
                if (idx == 0) {
                    w0 = from0(w_cur.x);
                    w1 = from0(w_cur.y);
                    w2 = from0(w_cur.z);
                } else if (idx == 1) {
                    w0 = from0(w_cur.w);
                    w1 = from1(w_cur.x);
                    w2 = from1(w_cur.y);
                    if (r_grp == 0) w_cur = wp[512u];
                } else if (idx == 2) {
                    w0 = from1(w_cur.z);
                    w1 = from1(w_cur.w);
                    w2 = from0(w_cur.x);
                    if (r_grp == 1 && step + 1 < 4) w_cur = wp[256u];
                } else {
                    w0 = from0(w_cur.y);
                    w1 = from0(w_cur.z);
                    w2 = from0(w_cur.w);
                    if (r_grp == 0 && step + 1 < 4) w_cur = wp[0];
                }
                if (rem_g > 0) {
                    u3_dp12_u4_rN<4, kRowStride>(w0, w1, w2, u.sx + my_r0 * kRowStride, xoff + (t << 3), rem_g, a0, a1, a2, a3);
                }
                asm volatile("" ::: "memory");
            }
            if (sub == 0) __syncthreads();
        }

        if (c == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(w_slot)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            if (rem_g >= 1) acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[(my_r0 + 0) * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
            if (rem_g >= 2) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[(my_r0 + 1) * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
            if (rem_g >= 3) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[(my_r0 + 2) * 4 + k4] * 7u + 256u * 896u)), sc, acc2);
            if (rem_g >= 4) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[(my_r0 + 3) * 4 + k4] * 7u + 256u * 896u)), sc, acc3);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
        }
        if (step < 3) __syncthreads();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);

    // Convergent WAR barrier before union-aliased u.sm write!
    __syncthreads();
    if (k4 == 0) {
        const int col32 = warp * 4 + r4;
        const int row_out = b32 * 32 + col32;
        auto store_sm = [&](int ri, float a_v) {
            const float v = a_v * (x_scales[row_base + ri] * out_scale);
            u.sm[ri][col32] = (row_out < logical_n_out && !isnan(v)) ? v : -INFINITY;
        };
        if (rem_g >= 1) store_sm(my_r0 + 0, acc0);
        if (rem_g >= 2) store_sm(my_r0 + 1, acc1);
        if (rem_g >= 3) store_sm(my_r0 + 2, acc2);
        if (rem_g >= 4) store_sm(my_r0 + 3, acc3);
    }
    __syncthreads();

    // All 8 warps reduce all 8 rows in parallel (warp w owns row w, 32 lanes = 32 output cols).
    if (warp < rem) {
        const float v = u.sm[warp][lane];
        const int32_t row_out = b32 * 32 + lane;
        int32_t idx = (v > -INFINITY) ? row_out : logical_n_out;
        float m = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
        if (lane == 0) {
            const size_t o = size_t(row_base + warp) * size_t(num_blocks) + size_t(b32);
            bmax[o] = m;
            bidx[o] = idx;
            bsum[o] = e;
        }
    }
}

// Wave CDM-9C1: Single-pass 16-row/CTA, 4-group x 64T U3_g256 r8 lm_head argmax.
// Eliminates 2x 198.5 MiB vocab rescan on B=8 while holding <= 2,048 B raw SMEM, <= 64 VGPR, 0 LMEM, 0 ATOM, 0-ULP!
// Thread mapping (256T): grp = tid >> 6 in {0..3} owns rows [grp*2, grp*2+1]; lt64 = tid & 63 = r16*4 + k4.
// Front 192 threads (grp < 3) load all 3 x 64 uint4 weight slices for the 16-row tile once per step,
// publishing one triplet at a time through u.work.s_w[3][64] (768 B) while u.work.sx[8 * 36] (1,152 B) streams 8 words/k4.
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_16row_argmax_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int num_blocks, int logical_n_out,
                                          int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b16 = int(blockIdx.x);
    const int b64 = b16 >> 2;
    const int sub4 = b16 & 3;
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    if (rem <= 0) return;

    const int grp = tid >> 6;  // 0..3: weight-slice loader (0..2) AND row-pair worker (rows grp*2, grp*2+1)
    const int lt64 = tid & 63; // r16 * 4 + k4
    const int r16 = lt64 >> 2; // 0..15
    const int k4 = lt64 & 3;   // 0..3

    constexpr int kRowStride = 36; // 4 k4 groups x 9 words (8 active + 1 pad -> 0 bank conflict)
    __shared__ union {
        struct {
            uint32_t sx[8 * kRowStride]; // 1,152 B
            uint32_t s_w[3][64];         //   768 B -> 1,920 B
        } work;
        float sm[8][16];                 //   512 B
    } u;
    __shared__ uint32_t sxs[8 * 4];      //   128 B -> 2,048 B total raw SMEM (<= 3,072 B cliff!)
    static_assert(sizeof(u) + sizeof(sxs) == 2048u, "r8_16row raw SMEM must stay exactly 2,048 B");

    const uint4* const wp_base = w_u4 + size_t(b64) * 12u * 256u + size_t(sub4 * 64 + lt64);
    uint4 w_ld = (grp < 3) ? wp_base[size_t(grp) * 256u] : make_uint4(0u, 0u, 0u, 0u);

    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u;
    const int my_r0 = grp * 2;
    const int rem_g = (my_r0 < rem) ? min(2, rem - my_r0) : 0;

    const int load_row = tid >> 5;       // 0..7
    const int load_k4 = (tid >> 3) & 3;  // 0..3
    const int load_w8 = tid & 7;         // 0..7
    const int sx_dst = load_row * kRowStride + load_k4 * 9 + load_w8;

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int seg = step & 1;
#pragma unroll 1
        for (int c_idx = 0; c_idx < 4; ++c_idx) {
            if (step > 0 || c_idx > 0) __syncthreads();
            if (load_row < rem) {
                const int x_idx = (g * 4 + load_k4) * 64 + seg * 32 + c_idx * 8 + load_w8;
                const uint32_t xv = x_u32[size_t(row_base + load_row) * 512u + size_t(x_idx)];
                u.work.sx[sx_dst] = xv;
                uint32_t ls = __dp4a(xv, 0x01010101u, 0u);
                ls += __shfl_xor_sync(0xffffffffu, ls, 4);
                ls += __shfl_xor_sync(0xffffffffu, ls, 2);
                ls += __shfl_xor_sync(0xffffffffu, ls, 1);
                if (load_w8 == 0) {
                    const int sidx = load_row * 4 + load_k4;
                    if (seg == 0 && c_idx == 0) sxs[sidx] = ls;
                    else sxs[sidx] += ls;
                }
            }
            if (c_idx == 0) {
                if (grp == 0) {
                    u.work.s_w[0][lt64] = w_ld.x;
                    u.work.s_w[1][lt64] = w_ld.y;
                    u.work.s_w[2][lt64] = w_ld.z;
                }
            } else if (c_idx == 1) {
                if (grp == 0) {
                    u.work.s_w[0][lt64] = w_ld.w;
                } else if (grp == 1) {
                    u.work.s_w[1][lt64] = w_ld.x;
                    u.work.s_w[2][lt64] = w_ld.y;
                }
            } else if (c_idx == 2) {
                if (grp == 1) {
                    u.work.s_w[0][lt64] = w_ld.z;
                    u.work.s_w[1][lt64] = w_ld.w;
                } else if (grp == 2) {
                    u.work.s_w[2][lt64] = w_ld.x;
                }
            } else {
                if (grp == 2) {
                    u.work.s_w[0][lt64] = w_ld.y;
                    u.work.s_w[1][lt64] = w_ld.z;
                    u.work.s_w[2][lt64] = w_ld.w;
                }
            }
            __syncthreads();
            if (c_idx == 3 && step + 1 < 4 && grp < 3) {
                w_ld = wp_base[size_t((step + 1) * 3 + grp) * 256u];
            }
            if (rem_g > 0) {
                const uint32_t w0 = u.work.s_w[0][lt64];
                const uint32_t w1 = u.work.s_w[1][lt64];
                const uint32_t w2 = u.work.s_w[2][lt64];
                uint32_t d2 = 0u, d3 = 0u;
                u3_dp12_u4_rN<2, kRowStride>(w0, w1, w2, u.work.sx + my_r0 * kRowStride, k4 * 9, rem_g, a0, a1, d2, d3);
            }
        }
        if (seg == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(sub4 * 64 + lt64)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            if (rem_g >= 1) {
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[my_r0 * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
            }
            if (rem_g >= 2) {
                acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[(my_r0 + 1) * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
            }
            a0 = 0u;
            a1 = 0u;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    // Convergent WAR barrier before union-aliased u.sm write!
    __syncthreads();
    if (k4 == 0) {
        const int row_out = b16 * 16 + r16;
        if (rem_g >= 1) {
            const float v0 = acc0 * (x_scales[row_base + my_r0] * out_scale);
            u.sm[my_r0][r16] = (row_out < logical_n_out && !isnan(v0)) ? v0 : -INFINITY;
        }
        if (rem_g >= 2) {
            const float v1 = acc1 * (x_scales[row_base + my_r0 + 1] * out_scale);
            u.sm[my_r0 + 1][r16] = (row_out < logical_n_out && !isnan(v1)) ? v1 : -INFINITY;
        }
    }
    __syncthreads();
    if (tid < 128) {
        const int ri = tid >> 4;
        const int l16 = tid & 15;
        const float v = (ri < rem) ? u.sm[ri][l16] : -INFINITY;
        const int32_t row_out = b16 * 16 + l16;
        int32_t idx = (v > -INFINITY) ? row_out : logical_n_out;
        float m = v;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
        if (l16 == 0 && ri < rem) {
            const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b16);
            bmax[o] = m;
            bidx[o] = idx;
            bsum[o] = e;
        }
    }
}

// Wave M10-G: Single-pass 8-row U3_g256 lm_head argmax (eliminates 2x 198.7 MB vocab rescan on B=8!).
// 8-Pass L1/SLC streaming load (kRowStride=66, 0 bank conflict, 0-reload total X traffic, 0 staging VGPRs)
// + half-reused sxs[32] -> 2,240 B raw SMEM (~2,772 B ELF <= 3,072 B 4-Cluster cliff), 0 LMEM, 0 ATOM, 0-ULP!
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_argmax_kernel(const uint4* __restrict__ w_u4,
                                    const uint2* __restrict__ w_meta,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx,
                                    float* __restrict__ bsum,
                                    int num_blocks, int logical_n_out,
                                    int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    if (rem <= 0) return;

    const int r = tid >> 2;
    const int k4 = tid & 3;
    constexpr int kRowStride = 66; // [0..15]=g0, [16..31]=g1, [32]=pad, [33..48]=g2, [49..64]=g3, [65]=pad

    __shared__ union {
        uint32_t sx[8 * kRowStride]; // 2,112 B
        float sm[64];
    } u;
    __shared__ uint32_t sxs[8 * 4];  // 128 B (half-reused across g=0 and g=1) -> 2,240 B total raw SMEM!

    const int xoff = (k4 >> 1) * 33 + (k4 & 1) * 16;

    auto load_sub = [&](int g, int q) {
        const int load_row = tid >> 5;
        if (load_row < rem) {
            const int load_grp4 = (tid & 31) >> 3;
            const int load_l8 = tid & 7;
            const int load_dst = (load_grp4 >> 1) * 33 + (load_grp4 & 1) * 16 + load_l8 * 2;
            const uint32_t* xr = x_u32 + size_t(row_base + load_row) * 512u;
            const int x_idx = (g * 4 + load_grp4) * 64 + q * 16 + load_l8 * 2;
            const uint32_t lo0 = xr[x_idx + 0];
            const uint32_t lo1 = xr[x_idx + 1];
            u.sx[load_row * kRowStride + load_dst + 0] = lo0;
            u.sx[load_row * kRowStride + load_dst + 1] = lo1;
            uint32_t ls = __dp4a(lo0, 0x01010101u, __dp4a(lo1, 0x01010101u, 0u));
            ls += __shfl_xor_sync(0xffffffffu, ls, 4);
            ls += __shfl_xor_sync(0xffffffffu, ls, 2);
            ls += __shfl_xor_sync(0xffffffffu, ls, 1);
            if (load_l8 == 0) {
                const int sidx = load_row * 4 + load_grp4;
                if (q == 0) sxs[sidx] = ls;
                else sxs[sidx] += ls;
            }
        }
        __syncthreads();
    };

    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint32_t a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    // Wave M10-U2: 2-deep weight prefetch overlapping load_sub() SMEM staging & __syncthreads()!
    uint4 wa_cur = wp[0];

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;

        // Sub-pass 0: q = 2*c (words 0..15 of each of the 4 active groups)
        load_sub(g, c * 2);
        const uint4 wbv = wp[256u];
        u3_dp12_u4_r8<kRowStride>(wa_cur.x, wa_cur.y, wa_cur.z, u.sx, xoff + 0, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        asm volatile("" ::: "memory");
        u3_dp12_u4_r8<kRowStride>(wa_cur.w, wbv.x, wbv.y, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        const uint32_t wbv_z = wbv.z;
        const uint32_t wbv_w = wbv.w;
        const uint4 wcv = wp[512u];
        // Convergent WAR barrier before sub-pass 1 overwrites u.sx!
        __syncthreads();

        // Sub-pass 1: q = 2*c + 1 (words 16..31 of each of the 4 active groups)
        load_sub(g, c * 2 + 1);
        wp += 768u;
        u3_dp12_u4_r8<kRowStride>(wbv_z, wbv_w, wcv.x, u.sx, xoff + 0, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        if (step + 1 < 4) wa_cur = wp[0];
        asm volatile("" ::: "memory");
        u3_dp12_u4_r8<kRowStride>(wcv.y, wcv.z, wcv.w, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);

        if (c == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
            if (1 < rem) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
            if (2 < rem) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 4 + k4] * 7u + 256u * 896u)), sc, acc2);
            if (3 < rem) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 4 + k4] * 7u + 256u * 896u)), sc, acc3);
            if (4 < rem) acc4 = fmaf(float(int32_t((a4 << 1) - wsu8 - sxs[4 * 4 + k4] * 7u + 256u * 896u)), sc, acc4);
            if (5 < rem) acc5 = fmaf(float(int32_t((a5 << 1) - wsu8 - sxs[5 * 4 + k4] * 7u + 256u * 896u)), sc, acc5);
            if (6 < rem) acc6 = fmaf(float(int32_t((a6 << 1) - wsu8 - sxs[6 * 4 + k4] * 7u + 256u * 896u)), sc, acc6);
            if (7 < rem) acc7 = fmaf(float(int32_t((a7 << 1) - wsu8 - sxs[7 * 4 + k4] * 7u + 256u * 896u)), sc, acc7);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            a4 = 0u; a5 = 0u; a6 = 0u; a7 = 0u;
        }
        // Convergent WAR barrier before next step overwrites u.sx (and sxs when advancing g=0 -> g=1)!
        if (step < 3) __syncthreads();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    acc4 += __shfl_xor_sync(0xffffffffu, acc4, 1); acc4 += __shfl_xor_sync(0xffffffffu, acc4, 2);
    acc5 += __shfl_xor_sync(0xffffffffu, acc5, 1); acc5 += __shfl_xor_sync(0xffffffffu, acc5, 2);
    acc6 += __shfl_xor_sync(0xffffffffu, acc6, 1); acc6 += __shfl_xor_sync(0xffffffffu, acc6, 2);
    acc7 += __shfl_xor_sync(0xffffffffu, acc7, 1); acc7 += __shfl_xor_sync(0xffffffffu, acc7, 2);

    // Convergent WAR barrier before union-aliased u.sm[64] reuse!
    __syncthreads();
    auto emit_row = [&](int ri, float acc_v, float row_xsc, bool need_end_sync) {
        if (k4 == 0) {
            const int row = b64 * 64 + r;
            const float v = acc_v * (row_xsc * out_scale);
            u.sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY;
        }
        __syncthreads();
        if (tid < 32) {
            const float v0 = u.sm[tid];
            const float v1 = u.sm[tid + 32];
            const int32_t i0 = (v0 > -INFINITY) ? (b64 * 64 + tid) : logical_n_out;
            const int32_t i1 = (v1 > -INFINITY) ? (b64 * 64 + tid + 32) : logical_n_out;
            float m = (v1 > v0) ? v1 : v0;
            int32_t idx = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, m, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            float e = 0.0f;
            if (m > -INFINITY) {
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
            if (tid == 0) {
                const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b64);
                bmax[o] = m;
                bidx[o] = idx;
                bsum[o] = e;
            }
        }
        if (need_end_sync) __syncthreads();
    };
#pragma unroll 1
    for (int ri = 0; ri < rem; ++ri) {
        float acc_v = acc0;
        if (ri == 1) acc_v = acc1;
        else if (ri == 2) acc_v = acc2;
        else if (ri == 3) acc_v = acc3;
        else if (ri == 4) acc_v = acc4;
        else if (ri == 5) acc_v = acc5;
        else if (ri == 6) acc_v = acc6;
        else if (ri == 7) acc_v = acc7;
        emit_row(ri, acc_v, x_scales[row_base + ri], ri + 1 < rem);
    }
}

// ============================================================================
// Wave M1B (O-22): Single-Stream Dual-S80 Split U3_g256 lm_head
//   GPU0 computes blocks [0, half_blocks) on its 99.5 MiB half mirror;
//   GPU1 computes blocks [half_blocks, total_blocks) in-place on its full 199 MiB weight,
//   then a SINGLE CTA (512T) merges both halves with strict smallest-id tie-break (0 race, 0 LMEM!).
// ============================================================================
// Wave O-1B + Wave X2: 0-shfl + native SFU + 0 B extra SMEM (reclaims 512 B implicit shfl SMEM!).
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r1_argmax_range_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int block_start, int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int local_b = int(blockIdx.x);
    const int glob_b64 = block_start + local_b;
    const int r = tid >> 2;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[8];
    __shared__ int32_t s_ep[3]; // [0]=local_b, [1]=glob_b64, [2]=logical_n_out
    static_assert(sizeof(u) == 2048u && sizeof(u) + sizeof(sxs) + sizeof(s_ep) <= 2540u,
                  "U3 r1 range argmax must fit the mp_21 shared-memory budget");
    if (tid == 0) {
        s_ep[0] = local_b;
        s_ep[1] = glob_b64;
        s_ep[2] = logical_n_out;
    }

    // Wave X3.5: 256T parallel DP4A + 2-level tree (64T x 4 -> 8T x 8 = 12 steps, cuts 64-step serial DP4A!).
    const uint32_t x0 = x_u32[tid * 2 + 0];
    const uint32_t x1 = x_u32[tid * 2 + 1];
    u.sx[tid] = __dp4a(x0, 0x01010101u, __dp4a(x1, 0x01010101u, 0u));
    __syncthreads();
    if (tid < 64) {
        const int b = tid * 4;
        u.sx[256 + tid] = (u.sx[b] + u.sx[b + 1]) + (u.sx[b + 2] + u.sx[b + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const uint32_t* p = u.sx + 256 + tid * 8;
        sxs[tid] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    }
    __syncthreads();
    u.sx[tid * 2 + 0] = x0;
    u.sx[tid * 2 + 1] = x1;
    __syncthreads();

    int k_local_b = s_ep[0];
    asm volatile("" : "+R"(k_local_b) :: "memory");
    const uint4* wp = w_u4 + size_t(k_local_b) * 12u * 256u + size_t(tid);
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        asm volatile("" : "+R"(g) :: "memory");
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        const int gidx = g * 4 + k4;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            asm volatile("" : "+R"(seg) :: "memory");
            u3_stream128_u4_rN<1, 512>(wp + size_t(g * 6 + seg * 3) * 256u, 256u,
                                       u.sx, gidx * 64 + seg * 32, 1, a0, d1, d2, d3);
        }
        const uint2 wm = w_meta[size_t(k_local_b) * 256u + size_t(tid)];
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
        const uint32_t wsu8 = (m >> 16) << 8;
        acc = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc);
    }

    // Convergent WAR barrier: all warps finish reading u.sx before writing union-aliased u.ep!
    __syncthreads();
    u.ep.sr[tid] = acc;
    __syncthreads();
    int e_local_b = s_ep[0];
    int e_glob_b64 = s_ep[1];
    int e_n_out = s_ep[2];
    asm volatile("" : "+R"(e_local_b), "+R"(e_glob_b64), "+R"(e_n_out) :: "memory");
    if (k4 == 0) {
        const float a = (u.ep.sr[tid] + u.ep.sr[tid + 1]) + (u.ep.sr[tid + 2] + u.ep.sr[tid + 3]);
        const int row = e_glob_b64 * 64 + r;
        const float v = a * (x_scales[0] * out_scale);
        u.ep.sm[r] = (row < e_n_out && !isnan(v)) ? v : -INFINITY;
    }
    __syncthreads();
    if (tid < 8) {
        const int base8 = tid * 8;
        float m = u.ep.sm[base8];
        int32_t idx = (m > -INFINITY) ? (e_glob_b64 * 64 + base8) : e_n_out;
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float ov = u.ep.sm[base8 + k];
            const int32_t oi = (ov > -INFINITY) ? (e_glob_b64 * 64 + base8 + k) : e_n_out;
            if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
        }
        u.ep.m32[tid] = m;
        u.ep.i32[tid] = idx;
    }
    __syncthreads();
    if (tid < 32) {
        float m = u.ep.m32[0];
        int32_t idx = u.ep.i32[0];
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float om = u.ep.m32[k];
            const int32_t oi = u.ep.i32[k];
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        if (tid == 0) {
            u.ep.m_all = m;
            u.ep.i_all = idx;
        }
        const float v0 = u.ep.sm[tid];
        const float v1 = u.ep.sm[tid + 32];
        float e = 0.0f;
        if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
            if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
            if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
        }
        u.ep.e32[tid] = e;
    }
    __syncthreads();
    if (tid == 0) {
        const float* p = u.ep.e32;
        auto g4 = [p](int j) -> float {
            return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
        };
        const float e0 = g4(0) + g4(4);
        asm volatile("" ::: "memory");
        const float e1 = g4(2) + g4(6);
        const float even = e0 + e1;
        asm volatile("" ::: "memory");
        const float o0 = g4(1) + g4(5);
        asm volatile("" ::: "memory");
        const float o1 = g4(3) + g4(7);
        bmax[e_local_b] = u.ep.m_all;
        bidx[e_local_b] = u.ep.i_all;
        bsum[e_local_b] = even + (o0 + o1);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_rN_argmax_range_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int block_start, int num_blocks,
                                          int logical_n_out, int total_rows, float out_scale) {
    static_assert(R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int local_b = int(blockIdx.x);
    const int glob_b64 = block_start + local_b;
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;

    const int k4 = tid & 3;
    // Wave M10-A4 + Wave X2: 0-shfl + SFU + 0 B SMEM growth (reclaims 512 B implicit shfl SMEM!).
    constexpr int kRowStride = (R == 2) ? 260 : 132;
    constexpr bool kCheckRem = (R != 4);

    __shared__ union {
        uint32_t sx[R * kRowStride];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[R * 8];
    __shared__ int32_t s_ep[6]; // Wave X7-C: +24 B SMEM
    __shared__ uint64_t s_ptrs[2]; // Wave X8-B1: +16 B SMEM (R=2: 2184<=2208 B, R=4: 2280<=2304 B), parks x_u32/w_meta!
    uint32_t q_hi0 = 0x80808080u, q_hi1 = 0x80808080u;
    if (tid == 0) {
        s_ptrs[0] = reinterpret_cast<uint64_t>(x_u32);
        s_ptrs[1] = reinterpret_cast<uint64_t>(w_meta);
    }
    if constexpr (R == 2) {
        u3_load_prequant_r2_g0(x_u32, row_base, rem, u.sx, sxs, q_hi0, q_hi1);
    } else {
        u3_load_prequant_r4_tile(x_u32, row_base, rem, 0, u.sx, sxs);
    }
    if (tid == 0) {
        s_ep[0] = local_b;
        s_ep[1] = glob_b64;
        s_ep[2] = num_blocks;
        s_ep[3] = logical_n_out;
        s_ep[4] = row_base;
        s_ep[5] = rem;
    }

    int k_lb = local_b;
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(k_lb) :: "memory");
#endif
    const uint4* wp = w_u4 + size_t(k_lb) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Each step consumes three uint4 vectors per lane. Keep one triplet
    // decoder live and share the weights across all active rows.
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        const int gidx = g * 4 + k4;
        const int xoff = (R == 2) ? (k4 * 65 + c * 32) : (k4 * 33);
        u3_stream128_u4_rN<R, kRowStride, kCheckRem>(wp, 256u, u.sx, xoff, kCheckRem ? rem : R, a0, a1, a2, a3);
        wp += 768u;
        if (c == 1) {
            const uint2* wm_p = reinterpret_cast<const uint2*>(s_ptrs[1]);
            const uint2 wm = wm_p[size_t(k_lb) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 8 + gidx] * 7u + 256u * 896u)), sc, acc0);
            if constexpr (R >= 2) if (R == 4 || 1 < rem) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 8 + gidx] * 7u + 256u * 896u)), sc, acc1);
            if constexpr (R >= 3) if (R == 4 || 2 < rem) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 8 + gidx] * 7u + 256u * 896u)), sc, acc2);
            if constexpr (R >= 4) if (R == 4 || 3 < rem) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 8 + gidx] * 7u + 256u * 896u)), sc, acc3);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            if constexpr (R == 2) {
                if (g == 0) {
                    __syncthreads(); // Convergent WAR barrier before swapping g=1 into u.sx!
                    const int rh = tid >> 7;
                    const int lt = tid & 127;
                    const int dp = (lt >> 5) * 65 + (lt & 31) * 2;
                    if (rh < rem) {
                        u.sx[rh * 260 + dp + 0] = q_hi0;
                        u.sx[rh * 260 + dp + 1] = q_hi1;
                    }
                    __syncthreads();
                }
            }
        }
        if constexpr (R == 4) {
            if (step + 1 < 4) {
                __syncthreads();
                u3_load_prequant_r4_tile(reinterpret_cast<decltype(x_u32)>(s_ptrs[0]),
                                         s_ep[4], s_ep[5], step + 1, u.sx, sxs);
            }
        }
    }
    // Convergent WAR barrier before reusing union-aliased u.ep! Also RAW barrier for s_ep[0..5].
    __syncthreads();
    int e_lb = s_ep[0];
    int e_gb64 = s_ep[1];
    int e_nblk = s_ep[2];
    int e_nout = s_ep[3];
    int e_rbase = s_ep[4];
    int e_rem = s_ep[5];
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(e_lb), "+R"(e_gb64), "+R"(e_nblk), "+R"(e_nout), "+R"(e_rbase), "+R"(e_rem) :: "memory");
#endif
    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {
        const int etid = int(threadIdx.x);
        const int er = etid >> 2;
        const int ek4 = etid & 3;
        u.ep.sr[etid] = acc_v;
        __syncthreads();
        if (ek4 == 0) {
            const float a = (u.ep.sr[etid] + u.ep.sr[etid + 1]) + (u.ep.sr[etid + 2] + u.ep.sr[etid + 3]);
            const int row = e_gb64 * 64 + er;
            const float v = a * (x_scales[e_rbase + ri] * out_scale);
            u.ep.sm[er] = (row < e_nout && !isnan(v)) ? v : -INFINITY;
        }
        __syncthreads();
        if (tid < 8) {
            const int base8 = tid * 8;
            float m = u.ep.sm[base8];
            int32_t idx = (m > -INFINITY) ? (e_gb64 * 64 + base8) : e_nout;
#pragma unroll 1
            for (int k = 1; k < 8; ++k) {
                const float ov = u.ep.sm[base8 + k];
                const int32_t oi = (ov > -INFINITY) ? (e_gb64 * 64 + base8 + k) : e_nout;
                if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
            }
            u.ep.m32[tid] = m;
            u.ep.i32[tid] = idx;
        }
        __syncthreads();
        if (tid < 32) {
            float m = u.ep.m32[0];
            int32_t idx = u.ep.i32[0];
#pragma unroll 1
            for (int k = 1; k < 8; ++k) {
                const float om = u.ep.m32[k];
                const int32_t oi = u.ep.i32[k];
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            if (tid == 0) {
                u.ep.m_all = m;
                u.ep.i_all = idx;
            }
            const float v0 = u.ep.sm[tid];
            const float v1 = u.ep.sm[tid + 32];
            float e = 0.0f;
            if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
                if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
            }
            u.ep.e32[tid] = e;
        }
        __syncthreads();
        if (tid == 0) {
            const float* p = u.ep.e32;
            auto g4 = [p](int j) -> float {
                return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
            };
            const float e0 = g4(0) + g4(4);
            asm volatile("" ::: "memory");
            const float e1 = g4(2) + g4(6);
            const float even = e0 + e1;
            asm volatile("" ::: "memory");
            const float o0 = g4(1) + g4(5);
            asm volatile("" ::: "memory");
            const float o1 = g4(3) + g4(7);
            const size_t o = size_t(e_rbase + ri) * size_t(e_nblk) + size_t(e_lb);
            bmax[o] = u.ep.m_all;
            bidx[o] = u.ep.i_all;
            bsum[o] = even + (o0 + o1);
        }
        if (need_end_sync) __syncthreads();
    };
#pragma unroll 1
    for (int ri = 0; ri < e_rem; ++ri) {
        float acc_v = acc0;
        if constexpr (R >= 2) { if (ri == 1) acc_v = acc1; }
        if constexpr (R >= 3) { if (ri == 2) acc_v = acc2; }
        if constexpr (R >= 4) { if (ri == 3) acc_v = acc3; }
        emit_row(ri, acc_v, ri + 1 < e_rem);
    }
}

// O-06a (lm_head last-arriver) result type: defined locally so the finish
// helper below is self-contained for host-extraction witnesses; the
// dispatcher passes the same-layout rows of U3LikeliestOut storage.



// Wave X4-B (CF-06): DRY 0-shfl 512T -> 128-slot staged SMEM online-argmax reducer (1,536 B <= 2,500 B).
__device__ __forceinline__ void u3_reduce512_online_argmax_smem(
    float m, int32_t at, float s,
    float* sm, int32_t* si, float* ss, int tid) {
    if (tid < 128) { sm[tid] = m; si[tid] = at; ss[tid] = s; }
    __syncthreads();
    if (tid >= 128 && tid < 256) {
        const int i = tid - 128;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
    if (tid >= 256 && tid < 384) {
        const int i = tid - 256;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
    if (tid >= 384) {
        const int i = tid - 384;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
#pragma unroll
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) {
            float m0 = sm[tid], s0 = ss[tid]; int32_t i0 = si[tid];
            u3_merge_online_argmax(m0, i0, s0, sm[tid + st], si[tid + st], ss[tid + st]);
            sm[tid] = m0; si[tid] = i0; ss[tid] = s0;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(512)
imma_u3_argmax_partial_kernel(const float* __restrict__ bmax,
                              const int32_t* __restrict__ bidx,
                              const float* __restrict__ bsum,
                              int num_blocks, int n_vocab,
                              U3SplitPartial* __restrict__ out_partial) {
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const size_t base = size_t(row) * size_t(num_blocks);

    float m = -INFINITY;
    int32_t at = n_vocab;
    float s = 0.0f;
    for (int b = tid; b < num_blocks; b += 512) {
        u3_merge_online_argmax(m, at, s, bmax[base + b], bidx[base + b], bsum[base + b]);
    }
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ float ss[128];
    u3_reduce512_online_argmax_smem(m, at, s, sm, si, ss, tid);
    if (tid == 0) {
        out_partial[row] = U3SplitPartial{sm[0], si[0], ss[0], 0u};
    }
}

// Wave M3 (O-22c) + Wave X4-B: 0-shfl Single-CTA (grid=1, 512T, 0 atomicAdd, 0 B LMEM) fused GPU0 partial argmax + BAR2 push!
__global__ void __launch_bounds__(512)
imma_u3_argmax_partial_and_bar2_push_kernel(const float* __restrict__ bmax,
                                            const int32_t* __restrict__ bidx,
                                            const float* __restrict__ bsum,
                                            int num_blocks, int n_vocab, int rows,
                                            U3SplitPartial* __restrict__ out_partial,
                                            U3SplitPartial* __restrict__ peer_partial,
                                            uint32_t* __restrict__ local_seq_tx,
                                            volatile uint32_t* __restrict__ peer_flag) {
    const int tid = int(threadIdx.x);
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ float ss[128];

    for (int row = 0; row < rows; ++row) {
        const size_t base = size_t(row) * size_t(num_blocks);
        float m = -INFINITY;
        int32_t at = n_vocab;
        float s = 0.0f;
        for (int b = tid; b < num_blocks; b += 512) {
            u3_merge_online_argmax(m, at, s, bmax[base + b], bidx[base + b], bsum[base + b]);
        }
        u3_reduce512_online_argmax_smem(m, at, s, sm, si, ss, tid);
        if (tid == 0) {
            const U3SplitPartial res{sm[0], si[0], ss[0], 0u};
            out_partial[row] = res;
            peer_partial[row] = res;
        }
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence_system();
        const uint32_t nxt = local_seq_tx[0] + 1u;
        local_seq_tx[0] = nxt;
        peer_flag[0] = nxt;
    }
}

// Single-CTA (grid=1, 512T) 0-shfl final reducer + peer merge for rows in [1..8] (1,664 B <= 2,500 B).
__global__ void __launch_bounds__(512)
imma_u3_argmax_final_merge_peer_kernel(const float* __restrict__ bmax,
                                       const int32_t* __restrict__ bidx,
                                       const float* __restrict__ bsum,
                                       int num_blocks, int n_vocab, int rows,
                                       volatile uint32_t* __restrict__ my_flag,
                                       uint32_t* __restrict__ local_seq_rx,
                                       const U3SplitPartial* __restrict__ peer_partial,
                                       U3LikeliestOut* __restrict__ out) {
    const int tid = int(threadIdx.x);
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ float ss[128];
    __shared__ U3SplitPartial s_loc[8];

    for (int row = 0; row < rows; ++row) {
        const size_t base = size_t(row) * size_t(num_blocks);
        float m = -INFINITY;
        int32_t at = n_vocab;
        float s = 0.0f;
        for (int b = tid; b < num_blocks; b += 512) {
            u3_merge_online_argmax(m, at, s, bmax[base + b], bidx[base + b], bsum[base + b]);
        }
        u3_reduce512_online_argmax_smem(m, at, s, sm, si, ss, tid);
        if (tid == 0) {
            s_loc[row] = U3SplitPartial{sm[0], si[0], ss[0], 0u};
        }
        __syncthreads();
    }

    if (tid == 0) {
        const uint32_t want = local_seq_rx[0] + 1u;
        uint32_t polls = 0u;
        while (my_flag[0] < want) {
            const long long t0 = clock64();
            while ((clock64() - t0) < 8LL) {}
            if (++polls > 20000000u) break;
        }
        __threadfence_system();
        local_seq_rx[0] = want;

        for (int row = 0; row < rows; ++row) {
            float m = s_loc[row].max_val;
            int32_t at = s_loc[row].idx;
            float s = s_loc[row].sum_exp;
            const U3SplitPartial p = peer_partial[row];
            u3_merge_online_argmax(m, at, s, p.max_val, p.idx, p.sum_exp);
            out[row].token = (at < n_vocab) ? at : 0;
            out[row].prob = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
    }
}

// Wave X4-B (CF-06): Pure per-lane U3 group scaling (0 __shfl); callers reduce 4 lanes via SMEM after h-loop.
__device__ __forceinline__ float u3_gu_half_sum(uint32_t acc, uint32_t meta, uint32_t xsum) {
    const uint16_t bits = uint16_t(meta);
    __half scale;
    static_assert(sizeof(scale) == sizeof(bits));
    __builtin_memcpy(&scale, &bits, sizeof(bits));
    return float(int32_t((acc << 1) - ((meta >> 16) << 8) - xsum * 7u + 256u * 896u)) * __half2float(scale);
}

// One half of the CTA computes Gate, the other Up. Both use the same staged input.
template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 2)
imma_u3_moe_decode_gu_sk2_256_kernel(const void* const* __restrict__ d_slots_layer,
                                     const float* __restrict__ rl, int n_expert,
                                     int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ h_buf,
                                     size_t gate_off, size_t up_off, size_t gu_meta_off,
                                     int rr, float clamp_limit,
                                     const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                     const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                     float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x); // 0..15 (32 rows/CTA)
    const int a = int(blockIdx.y);   // 0..rr-1 routed U3, rr..rr+n-1 shared U4
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);
    const int tok = is_sh ? (a - rr) : (a >> 3);
    const int slot = a & 7;

    __shared__ union {
        struct {
            uint64_t sk[128];
            float s_tv[8];
            float s_e[8];
            int32_t s_ti[8];
        } rt;
        uint32_t sx[520];
        struct {
            unsigned int sp_u[32];
        } sp_u4;
        struct {
            float sfu[32];
        } sp_f;
    } sm;
    __shared__ uint32_t sxs[8];
    __shared__ int32_t s_eid;

    int eid = 0;
    if (!is_sh) {
        if constexpr (INLINE_TOP8) {
            const float* lg = rl + size_t(tok) * size_t(n_expert);
            float v0 = -3.4e38f, v1 = -3.4e38f;
            uint64_t k0 = 0ULL, k1 = 0ULL;
            if (tid < 128) {
                if (tid < n_expert) {
                    v0 = lg[tid];
                    k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
                }
                if (tid + 128 < n_expert) {
                    v1 = lg[tid + 128];
                    k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128));
                }
            }
            auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
            for (int j = 0; j < 8; ++j) {
                if (tid < 128) sm.rt.sk[tid] = mx2(k0, k1);
                __syncthreads();
                if (tid < 32) sm.rt.sk[tid] = mx2(mx2(sm.rt.sk[tid], sm.rt.sk[tid + 32]), mx2(sm.rt.sk[tid + 64], sm.rt.sk[tid + 96]));
                __syncthreads();
                if (tid < 8)  sm.rt.sk[tid] = mx2(mx2(sm.rt.sk[tid], sm.rt.sk[tid + 8]),  mx2(sm.rt.sk[tid + 16], sm.rt.sk[tid + 24]));
                __syncthreads();
                if (tid < 2)  sm.rt.sk[tid] = mx2(mx2(sm.rt.sk[tid], sm.rt.sk[tid + 2]),  mx2(sm.rt.sk[tid + 4],  sm.rt.sk[tid + 6]));
                __syncthreads();
                const uint64_t win = mx2(sm.rt.sk[0], sm.rt.sk[1]);
                const int win_id = 255 - int(win & 0xFFu);
                if (tid == 0) sm.rt.s_ti[j] = win_id;
                if (tid < 128) {
                    if (tid == win_id) { sm.rt.s_tv[j] = v0; k0 = 0ULL; }
                    if (tid + 128 == win_id) { sm.rt.s_tv[j] = v1; k1 = 0ULL; }
                }
                __syncthreads();
            }
            if (b32 == 0 && slot == 0) {
#if defined(__MUSA_ARCH__)
                if (tid < 8) sm.rt.s_e[tid] = herd::musa_math::expf_fast(sm.rt.s_tv[tid] - sm.rt.s_tv[0]);
#else
                if (tid < 8) sm.rt.s_e[tid] = __expf(sm.rt.s_tv[tid] - sm.rt.s_tv[0]);
#endif
                __syncthreads();
                if (tid < 8) {
                    const float sum = ((sm.rt.s_e[0] + sm.rt.s_e[1]) + (sm.rt.s_e[2] + sm.rt.s_e[3])) +
                                      ((sm.rt.s_e[4] + sm.rt.s_e[5]) + (sm.rt.s_e[6] + sm.rt.s_e[7]));
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    d_ids[size_t(tok) * 8u + size_t(tid)] = sm.rt.s_ti[tid];
                    d_wts[size_t(tok) * 8u + size_t(tid)] = sm.rt.s_e[tid] / denom;
                }
            }
            if (tid == 0) s_eid = sm.rt.s_ti[slot];
            // Convergent WAR barrier: all warps finish reading sm.rt before Phase 1 writes union-aliased sm.sx!
            __syncthreads();
            eid = s_eid;
        } else {
            eid = d_ids[a];
        }
    }

    const uint32_t* x_row = x_u32 + size_t(tok) * 512u;
    const int w0 = tid * 2;
    const uint32_t p0 = x_row[w0 + 0];
    const uint32_t p1 = x_row[w0 + 1];
    const uint32_t ls = __dp4a(p0, 0x01010101u, __dp4a(p1, 0x01010101u, 0u));
    sm.sx[tid] = ls;
    __syncthreads();
    if (tid < 8) {
        const uint32_t* p = sm.sx + tid * 32;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) sum += p[k];
        sxs[tid] = sum;
    }
    __syncthreads();
    const int s_off = is_sh ? w0 : ((w0 >> 6) * 65 + (w0 & 63));
    sm.sx[s_off + 0] = p0;
    sm.sx[s_off + 1] = p1;
    __syncthreads();

    const int proj = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 2;
    const int k4 = l128 & 3;

    if constexpr (HAS_SHARED) {
        if (is_sh) {
            // Wave CDM-15D + X4-B: SPLIT_PROJ (proj=0 Gate, proj=1 Up) + 0-shfl +0 B SMEM reduction.
            const int b64 = b32 >> 1;
            const int lane_off = (b32 & 1) * 128 + l128;
            const uint4* wp = reinterpret_cast<const uint4*>(proj ? sh_up_base : sh_gate_base) +
                              size_t(b64) * 16u * 256u + size_t(lane_off);
            unsigned int acc = 0u;
#pragma unroll 1
            for (int kt = 0; kt < 16; ++kt) {
                asm volatile("" : "+R"(kt) :: "memory");
                const uint4 w = wp[size_t(kt) * 256u];
                const uint32_t* xp = sm.sx + kt * 32 + k4;
                acc = __dp4a(w.x & 0x0F0F0F0Fu, xp[0],  acc);
                acc = __dp4a((w.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
                acc = __dp4a(w.y & 0x0F0F0F0Fu, xp[8],  acc);
                acc = __dp4a((w.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
                acc = __dp4a(w.z & 0x0F0F0F0Fu, xp[16], acc);
                acc = __dp4a((w.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
                acc = __dp4a(w.w & 0x0F0F0F0Fu, xp[24], acc);
                acc = __dp4a((w.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
            }
            // Convergent WAR barrier: finish sm.sx reads before 0-shfl 4-lane reduction in sm.sx[0..255].
            __syncthreads();
            sm.sx[tid] = acc;
            __syncthreads();
            if (k4 == 0) acc = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
            __syncthreads();
            if (proj == 1 && k4 == 0) sm.sp_u4.sp_u[r] = acc;
            __syncthreads();
            if (proj == 0 && k4 == 0) {
                const int row = b32 * 32 + r;
                const uint32_t xsu = x_sums[tok];
                const float xs = x_scales[tok];
                const float* wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);
                const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sh_gate_base + sh_g_su_off);
                const float* wu_sc = reinterpret_cast<const float*>(sh_up_base + sh_u_sc_off);
                const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(sh_up_base + sh_u_su_off);
                float gv = float(int32_t(acc - (wg_sum[row] << 7) - (xsu << 3) + (2048u << 10))) * (wg_sc[row] * sh_g_scale * xs);
                float uv = float(int32_t(sm.sp_u4.sp_u[r] - (wu_sum[row] << 7) - (xsu << 3) + (2048u << 10))) * (wu_sc[row] * sh_u_scale * xs);
                if (sh_clamp > 0.0f) { gv = fminf(gv, sh_clamp); uv = fminf(fmaxf(uv, -sh_clamp), sh_clamp); }
#if defined(__MUSA_ARCH__)
                sh_h_buf[size_t(tok) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                sh_h_buf[size_t(tok) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
            }
            return;
        }
    }

    if (eid < 0) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;
    const uint8_t* p_base = exp_base + (proj ? up_off : gate_off);
    const uint4* weight = reinterpret_cast<const uint4*>(p_base) + size_t(b32) * 12u * 128u + size_t(l128);
    const auto* meta = reinterpret_cast<const uint32_t*>(p_base + gu_meta_off) + size_t(b32) * 256u + size_t(l128);
    float f_h0 = 0.0f, f_h1 = 0.0f;
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        asm volatile("" : "+R"(h) :: "memory");
        const int group = h * 4 + k4;
        const uint32_t* xp = sm.sx + group * 65;
        const uint4* wp = weight + size_t(h) * 6u * 128u;
        uint32_t acc = 0u;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            asm volatile("" : "+R"(seg) :: "memory");
            acc = u3_stream128_u4(wp + size_t(seg) * 3u * 128u, 128u, xp + seg * 32, acc);
        }
        const float f = u3_gu_half_sum(acc, meta[h * 128], sxs[group]);
        if (h == 0) f_h0 = f; else f_h1 = f;
    }

    // Exact 0-ULP per-half binary32 4-lane reduction reusing retired sm.sx[0..511] (+0 B SMEM, 0-shfl).
    __syncthreads();
    float* sf = reinterpret_cast<float*>(sm.sx);
    sf[tid] = f_h0;
    sf[256 + tid] = f_h1;
    __syncthreads();
    float f_tot = 0.0f;
    if (k4 == 0) {
        const float h0 = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
        const float h1 = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
        f_tot = h0 + h1;
    }
    __syncthreads();
    if (proj == 1 && k4 == 0) sm.sp_f.sfu[r] = f_tot;
    __syncthreads();
    if (proj == 0 && k4 == 0) {
        const float xsc = x_scales[tok];
        float gv = f_tot * xsc;
        float uv = sm.sp_f.sfu[r] * xsc;
        if (clamp_limit > 0.0f) { gv = fminf(gv, clamp_limit); uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit); }
#if defined(__MUSA_ARCH__)
        h_buf[size_t(a) * 512u + size_t(b32 * 32 + r)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
        h_buf[size_t(a) * 512u + size_t(b32 * 32 + r)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
    }
}

// Wave I MoE_DOWN U3_g256 (8x(rr+n)x512T with inline q512 + optional U4 Shared Expert, 0 B LMEM!).
template <bool HAS_SHARED>
__global__ void __launch_bounds__(512, 2)
imma_u3_moe_decode_down_fw512_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                 const int32_t* __restrict__ d_ids,
                                                 const float* __restrict__ h_buf,
                                                 float* __restrict__ d_buf,
                                                 size_t down_off, size_t d_meta_off,
                                                 int n_embd, int rr,
                                                 const uint8_t* __restrict__ sh_down_base,
                                                 size_t sh_d_sc_off, size_t sh_d_su_off,
                                                 const float* __restrict__ sh_h_buf,
                                                 float* __restrict__ sh_out, float sh_d_scale) {
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const float* h_row_ptr = nullptr;
    float* out_row_ptr = nullptr;
    const uint8_t* d_ptr = nullptr;
    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
        out_row_ptr = sh_out + size_t(tok) * size_t(n_embd);
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
        out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
    }

    const int tid = int(threadIdx.x);
    __shared__ uint32_t sh[130];
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_sub4[4];
    __shared__ uint32_t s_red[256]; // 1,024 B (total 1,576 B <= 2,500 B, 0-shfl)

    float4 v0 = {0.0f, 0.0f, 0.0f, 0.0f};
    float am = 0.0f;
    if (tid < 128) {
        v0 = reinterpret_cast<const float4*>(h_row_ptr)[tid];
        am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        reinterpret_cast<float*>(s_red)[tid] = am;
    }
    __syncthreads();
    if (tid < 4) {
        const float* p = reinterpret_cast<const float*>(s_red) + tid * 32;
        float m0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) {
            m0 = fmaxf(m0, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
        }
        s_wmax[tid] = m0;
    }
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    __syncthreads();
    const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid < 128) {
        uint32_t lsum = 0u;
        uint32_t packed = 0x80808080u;
        if (row_amax > 0.0f) {
            packed = u4_pack4_u8(v0, hinv, lsum);
        } else {
            lsum = 4u * 128u;
        }
        sh[is_sh ? tid : ((tid >> 6) * 65 + (tid & 63))] = packed;
        s_red[tid] = lsum;
    }
    __syncthreads();
    if (tid < 4) {
        const uint32_t* p = s_red + tid * 32;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) sum += p[k];
        s_sub4[tid] = sum;
    }
    __syncthreads();
    const uint32_t shs0 = s_sub4[0] + s_sub4[1];
    const uint32_t shs1 = s_sub4[2] + s_sub4[3];

    if constexpr (HAS_SHARED) {
        if (is_sh) {
            const uint32_t hsu = shs0 + shs1;
            const int half = tid >> 8;
            const int l256 = tid & 255;
            const int k4 = l256 & 3;
            const int b64_0 = bx * 4 + half * 2;
            const int b64_1 = b64_0 + 1;
            const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
            const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sh_d_sc_off);
            const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + sh_d_su_off);
            const uint4* wp0 = wd_u4 + size_t(b64_0) * 4u * 256u + size_t(l256);
            const uint4* wp1 = wd_u4 + size_t(b64_1) * 4u * 256u + size_t(l256);
            unsigned int acc0 = 0u, acc1 = 0u;
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const uint4 w0 = wp0[size_t(kt) * 256u];
                const uint4 w1 = wp1[size_t(kt) * 256u];
                const uint32_t* xp = sh + kt * 32 + k4;
                const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
                const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
                acc0 = __dp4a(w0.x & 0x0F0F0F0Fu, x0, acc0); acc0 = __dp4a((w0.x >> 4) & 0x0F0F0F0Fu, x1, acc0);
                acc0 = __dp4a(w0.y & 0x0F0F0F0Fu, x2, acc0); acc0 = __dp4a((w0.y >> 4) & 0x0F0F0F0Fu, x3, acc0);
                acc0 = __dp4a(w0.z & 0x0F0F0F0Fu, x4, acc0); acc0 = __dp4a((w0.z >> 4) & 0x0F0F0F0Fu, x5, acc0);
                acc0 = __dp4a(w0.w & 0x0F0F0F0Fu, x6, acc0); acc0 = __dp4a((w0.w >> 4) & 0x0F0F0F0Fu, x7, acc0);
                acc1 = __dp4a(w1.x & 0x0F0F0F0Fu, x0, acc1); acc1 = __dp4a((w1.x >> 4) & 0x0F0F0F0Fu, x1, acc1);
                acc1 = __dp4a(w1.y & 0x0F0F0F0Fu, x2, acc1); acc1 = __dp4a((w1.y >> 4) & 0x0F0F0F0Fu, x3, acc1);
                acc1 = __dp4a(w1.z & 0x0F0F0F0Fu, x4, acc1); acc1 = __dp4a((w1.z >> 4) & 0x0F0F0F0Fu, x5, acc1);
                acc1 = __dp4a(w1.w & 0x0F0F0F0Fu, x6, acc1); acc1 = __dp4a((w1.w >> 4) & 0x0F0F0F0Fu, x7, acc1);
            }
            auto reduce4_512 = [&](unsigned int& v) {
                if (half == 0) s_red[l256] = v;
                __syncthreads();
                if (half == 0 && k4 == 0) v = (s_red[l256] + s_red[l256 + 1]) + (s_red[l256 + 2] + s_red[l256 + 3]);
                __syncthreads();
                if (half == 1) s_red[l256] = v;
                __syncthreads();
                if (half == 1 && k4 == 0) v = (s_red[l256] + s_red[l256 + 1]) + (s_red[l256 + 2] + s_red[l256 + 3]);
                __syncthreads();
            };
            reduce4_512(acc0);
            reduce4_512(acc1);
            if (k4 == 0) {
                const int r0 = b64_0 * 64 + (l256 >> 2);
                const int r1 = b64_1 * 64 + (l256 >> 2);
                out_row_ptr[r0] = float(int32_t(acc0 - (wd_sum[r0] << 7) - (hsu << 3) + (512u << 10))) * (wd_sc[r0] * sh_d_scale * hsc);
                out_row_ptr[r1] = float(int32_t(acc1 - (wd_sum[r1] << 7) - (hsu << 3) + (512u << 10))) * (wd_sc[r1] * sh_d_scale * hsc);
            }
            return;
        }
    }

    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;
    const int b64 = bx * 4 + sub;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr) + size_t(b64) * 6u * 128u + size_t(l128);
    uint32_t acc = 0u;
#pragma unroll 1
    for (int seg = 0; seg < 2; ++seg) {
        asm volatile("" : "+R"(seg) :: "memory");
        acc = u3_stream128_u4(wp + size_t(seg) * 3u * 128u, 128u, sh + k2 * 65 + seg * 32, acc);
    }
    const uint32_t m = reinterpret_cast<const uint32_t*>(d_ptr + d_meta_off)[size_t(b64) * 128u + size_t(l128)];
    const uint16_t hh = uint16_t(m & 0xffffu);
    const uint32_t shs_k = (k2 == 0) ? shs0 : shs1;
    const float f = float(int32_t((acc << 1) - ((m >> 16) << 8) - shs_k * 7u + 256u * 896u)) * __half2float(*reinterpret_cast<const __half*>(&hh));
    if (k2 == 1) reinterpret_cast<float*>(s_red)[tid >> 1] = f;
    __syncthreads();
    if (k2 == 0) out_row_ptr[b64 * 64 + r] = (f + reinterpret_cast<const float*>(s_red)[tid >> 1]) * hsc;
}

struct U4DownRow {
    float* out;
    float scale;
    uint32_t sum;
};

// Wave X4-B (CF-06): 0-shfl +0 B SMEM two-tile U4 down projection.
// Both tiles finish reading quantized `sh[0..127]` (or `sh[0..255]` if has1) in strict tile order,
// then retire `sh` to perform 0-shfl 4-lane reduction in place (0 extra SMEM!).
__device__ __forceinline__ void u4_down_two_tiles(const uint8_t* weights, size_t scale_off, size_t sum_off,
                                                  uint32_t* sh, U4DownRow row0, U4DownRow row1,
                                                  float dscale, int first_tile, int tid) {
    const int k4 = tid & 3;
    const bool has1 = row1.out != nullptr;
    uint32_t a0_t0 = 0u, a1_t0 = 0u, a0_t1 = 0u, a1_t1 = 0u;
#pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
        asm volatile("" : "+R"(tile) :: "memory");
        const int b64 = first_tile + tile;
        const auto* wp = reinterpret_cast<const uint4*>(weights) + size_t(b64) * 4u * 256u + size_t(tid);
        uint32_t a0 = 0u, a1 = 0u;
        uint4 w = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t* xp = sh + kt * 32 + k4;
            auto dot = [&](uint32_t word, int off) {
                const uint32_t lo = word & 0x0F0F0F0Fu;
                const uint32_t hi = (word >> 4) & 0x0F0F0F0Fu;
                a0 = __dp4a(lo, xp[off], a0);
                a0 = __dp4a(hi, xp[off + 4], a0);
                if (has1) {
                    a1 = __dp4a(lo, xp[128 + off], a1);
                    a1 = __dp4a(hi, xp[128 + off + 4], a1);
                }
            };
            dot(w.x, 0); dot(w.y, 8); dot(w.z, 16); dot(w.w, 24);
            if (kt + 1 < 4) w = wp[size_t(kt + 1) * 256u];
        }
        if (tile == 0) { a0_t0 = a0; a1_t0 = a1; }
        else { a0_t1 = a0; a1_t1 = a1; }
    }
    // Convergent WAR barrier: all warps finish reading `sh` before reusing `sh[0..127]` for 0-shfl reduction!
    __syncthreads();
    auto reduce4_sh128 = [&](uint32_t& v) {
        if (tid < 128) sh[tid] = v;
        __syncthreads();
        if (tid < 128 && k4 == 0) v = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
        __syncthreads();
        if (tid >= 128) sh[tid - 128] = v;
        __syncthreads();
        if (tid >= 128 && k4 == 0) v = (sh[tid - 128] + sh[tid - 127]) + (sh[tid - 126] + sh[tid - 125]);
        __syncthreads();
    };
    reduce4_sh128(a0_t0);
    reduce4_sh128(a0_t1);
    if (has1) {
        reduce4_sh128(a1_t0);
        reduce4_sh128(a1_t1);
    }
    if (k4 == 0) {
        auto emit_tile = [&](int tile, uint32_t a0, uint32_t a1) {
            const int b64 = first_tile + tile;
            const int col = b64 * 64 + (tid >> 2);
            const float scale = reinterpret_cast<const float*>(weights + scale_off)[col] * dscale;
            const uint32_t bias = reinterpret_cast<const uint32_t*>(weights + sum_off)[col] << 7;
            auto emit = [&](U4DownRow row, uint32_t a) {
                const int32_t centered = int32_t(a - bias - (row.sum << 3) + (512u << 10));
                row.out[col] = float(centered) * (scale * row.scale);
            };
            emit(row0, a0);
            if (has1) emit(row1, a1);
        };
        emit_tile(0, a0_t0, a1_t0);
        emit_tile(1, a0_t1, a1_t1);
    }
}

// U3 down projection. Each CTA writes two tiles of 64 output columns (strict 584 B SMEM, 0-shfl).
template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                      const int32_t* __restrict__ d_ids,
                                                      const float* __restrict__ h_buf,
                                                      float* __restrict__ d_buf,
                                                      size_t down_off, size_t d_meta_off,
                                                      int n_embd, int rr,
                                                      const uint8_t* __restrict__ sh_down_base,
                                                      size_t sh_d_sc_off, size_t sh_d_su_off,
                                                      const float* __restrict__ sh_h_buf,
                                                      float* __restrict__ sh_out, float sh_d_scale) {
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const uint8_t* d_ptr = nullptr;
    const float* h_row_ptr = nullptr;
    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
    }

    __shared__ uint32_t sh[130];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    float hsc = 0.0f;
    uint32_t shs0 = 0u, shs1 = 0u;
    u3_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, !is_sh, hsc, shs0, shs1);

    if constexpr (HAS_SHARED) {
        if (is_sh) {
            const U4DownRow row0{sh_out + size_t(a - rr) * size_t(n_embd), hsc, shs0 + shs1};
            u4_down_two_tiles(d_ptr, sh_d_sc_off, sh_d_su_off, sh, row0, {}, sh_d_scale, bx * 2, tid);
            return;
        }
    }

    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;
    const int b64 = bx * 2 + sub;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr) + size_t(b64) * 6u * 128u + size_t(l128);
    uint32_t acc = 0u;
#pragma unroll 1
    for (int seg = 0; seg < 2; ++seg) {
        asm volatile("" : "+R"(seg) :: "memory");
        acc = u3_stream128_u4(wp + size_t(seg) * 3u * 128u, 128u, sh + k2 * 65 + seg * 32, acc);
    }
    const uint32_t m = reinterpret_cast<const uint32_t*>(d_ptr + d_meta_off)[size_t(b64) * 128u + size_t(l128)];
    const uint16_t hh = uint16_t(m & 0xffffu);
    const uint32_t shs_k = (k2 == 0) ? shs0 : shs1;
    const float f = float(int32_t((acc << 1) - ((m >> 16) << 8) - shs_k * 7u + 256u * 896u)) * __half2float(*reinterpret_cast<const __half*>(&hh));
    // Convergent WAR barrier: retire sh[0..129] to perform 0-shfl 2-lane reduction (128 floats <= 130 slots).
    __syncthreads();
    if (k2 == 1) reinterpret_cast<float*>(sh)[tid >> 1] = f;
    __syncthreads();
    if (k2 == 0) {
        float* out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
        out_row_ptr[b64 * 64 + r] = (f + reinterpret_cast<const float*>(sh)[tid >> 1]) * hsc;
    }
}

// U3 gated projection with cross-token expert deduplication (R=2,4,8).
// The first slots handle two-row U4 Shared experts. Each routed chunk stages one
// K half at a time for use by both projections (2,128 B raw shared memory).
template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                              const int32_t* __restrict__ d_ids,
                                              const uint32_t* __restrict__ x_u32,
                                              const float* __restrict__ x_scales,
                                              const uint32_t* __restrict__ x_sums,
                                              float* __restrict__ h_buf,
                                              size_t gate_off, size_t up_off, size_t gu_meta_off,
                                              int n, int rr, float clamp_limit,
                                              const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                              const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                              float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    constexpr int kHalfStride = 4 * 65;
    const int b32 = int(blockIdx.x);   // 0..15 (32 rows/CTA)
    const int by = int(blockIdx.y);
    const int sh_slots = (n + 1) >> 1;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = HAS_SHARED ? (by - sh_slots) : by;
    const int tid = int(threadIdx.x);

    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sx[kSubR * kHalfStride];
            uint32_t sxs[kSubR * 4];
        } work;
        struct {
            float sfu[kSubR * 32];
        } sp;
        struct {
            unsigned int sp_u[kSubR * 32];
        } sp_u4;
    } sm;
    // Wave CDM-15D: 64 B scalar-only parking (zero raw T* members -> blocks LLVM LICM across loops,
    // total raw SMEM = 2,112 + 64 = 2,176 B <= 2,500 B budget, ELF ~2,708 B << 3,072 B cliff!).
    __shared__ union {
        struct {
            uint64_t x_u32_addr;
            uint64_t x_sc_addr;
            uint64_t h_buf_addr;
            uint64_t gate_base_addr;
            uint64_t up_base_addr;
            uint64_t gu_meta_off;
            uint32_t cnt;
            uint32_t dst[2];
            float clamp_limit;
        } rt;
        struct {
            uint64_t x_sc_addr;
            uint64_t x_su_addr;
            uint64_t sh_h_addr;
            uint64_t sh_gate_addr;
            uint64_t sh_up_addr;
            uint32_t sh_g_sc_off;
            uint32_t sh_g_su_off;
            uint32_t sh_u_sc_off;
            uint32_t sh_u_su_off;
            float sh_clamp;
            float sh_g_scale;
        } sh;
    } s_park;

    // Mutually exclusive Shared-First LPT U4 Shared Expert early-exit (SPLIT_PROJ: 1 ptr + 2 accumulators -> <=64 VGPR!).
    if constexpr (HAS_SHARED) {
        if (is_sh) {
            const int tk_base = by * 2;
            const int m_sub = min(2, n - tk_base);
            if (m_sub <= 0) return;

            if (tid == 0) {
                s_park.sh.x_sc_addr = reinterpret_cast<uintptr_t>(x_scales);
                s_park.sh.x_su_addr = reinterpret_cast<uintptr_t>(x_sums);
                s_park.sh.sh_h_addr = reinterpret_cast<uintptr_t>(sh_h_buf);
                s_park.sh.sh_gate_addr = reinterpret_cast<uintptr_t>(sh_gate_base);
                s_park.sh.sh_up_addr = reinterpret_cast<uintptr_t>(sh_up_base);
                s_park.sh.sh_g_sc_off = uint32_t(sh_g_sc_off);
                s_park.sh.sh_g_su_off = uint32_t(sh_g_su_off);
                s_park.sh.sh_u_sc_off = uint32_t(sh_u_sc_off);
                s_park.sh.sh_u_su_off = uint32_t(sh_u_su_off);
                s_park.sh.sh_clamp = sh_clamp;
                s_park.sh.sh_g_scale = sh_g_scale;
            }
            sm.work.sx[tid] = x_u32[size_t(tk_base + 0) * 512u + tid];
            if (m_sub >= 2) {
                sm.work.sx[256 + tid] = x_u32[size_t(tk_base + 1) * 512u + tid];
            }
            __syncthreads();

            const int proj = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            const int b64 = b32 >> 1;
            const int lane_off = (b32 & 1) * 128 + lt;
            const volatile auto& pks = s_park.sh;
            const uint4* wp = reinterpret_cast<const uint4*>(
                uintptr_t(proj ? pks.sh_up_addr : pks.sh_gate_addr)) +
                size_t(b64) * 16u * 256u + size_t(lane_off);

            auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0, const uint32_t* xp1,
                               unsigned int& a0, unsigned int& a1, bool has1) {
                auto step_w = [&](uint32_t ww, int off) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    a0 = __dp4a(lo, xp0[off],     a0);
                    a0 = __dp4a(hi, xp0[off + 4], a0);
                    if (has1) {
                        a1 = __dp4a(lo, xp1[off],     a1);
                        a1 = __dp4a(hi, xp1[off + 4], a1);
                    }
                };
                step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
            };

            unsigned int a0 = 0u, a1 = 0u;
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                asm volatile("" : "+R"(pass) :: "memory");
                const size_t p_off = size_t(pass) * 8u * 256u;
#pragma unroll 1
                for (int k = 0; k < 8; ++k) {
                    asm volatile("" : "+R"(k) :: "memory");
                    const int ko = k * 32 + k4;
                    const uint4 w = wp[p_off + size_t(k) * 256u];
                    dp_u4_r2(w, sm.work.sx + ko, sm.work.sx + 256 + ko, a0, a1, m_sub >= 2);
                }
                if (pass == 0) {
                    __syncthreads();
                    sm.work.sx[tid] = x_u32[size_t(tk_base + 0) * 512u + 256u + tid];
                    if (m_sub >= 2) sm.work.sx[256 + tid] = x_u32[size_t(tk_base + 1) * 512u + 256u + tid];
                    __syncthreads();
                }
            }
            // Wave X4-B (CF-06): 0-shfl +0 B SMEM 4-lane reduction reusing retired sm.work.sx[0..511].
            __syncthreads();
            sm.work.sx[tid] = a0;
            if (m_sub >= 2) sm.work.sx[256 + tid] = a1;
            __syncthreads();
            if (k4 == 0) {
                a0 = (sm.work.sx[tid] + sm.work.sx[tid + 1]) + (sm.work.sx[tid + 2] + sm.work.sx[tid + 3]);
                if (m_sub >= 2) {
                    a1 = (sm.work.sx[256 + tid] + sm.work.sx[256 + tid + 1]) +
                         (sm.work.sx[256 + tid + 2] + sm.work.sx[256 + tid + 3]);
                }
            }
            __syncthreads();
            if (proj == 1 && k4 == 0) {
                const int col = lt >> 2;
                sm.sp_u4.sp_u[0 * 32 + col] = a0;
                if (m_sub >= 2) sm.sp_u4.sp_u[1 * 32 + col] = a1;
            }
            __syncthreads();
            if (proj == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = b32 * 32 + col;
                const uint8_t* sg_base = reinterpret_cast<const uint8_t*>(uintptr_t(pks.sh_gate_addr));
                const uint8_t* su_base = reinterpret_cast<const uint8_t*>(uintptr_t(pks.sh_up_addr));
                const float* wg_sc = reinterpret_cast<const float*>(sg_base + size_t(pks.sh_g_sc_off));
                const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sg_base + size_t(pks.sh_g_su_off));
                const float* wu_sc = reinterpret_cast<const float*>(su_base + size_t(pks.sh_u_sc_off));
                const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(su_base + size_t(pks.sh_u_su_off));
                const uint32_t* xsu_ptr = reinterpret_cast<const uint32_t*>(uintptr_t(pks.x_su_addr));
                const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(pks.x_sc_addr));
                float* sh_out_h = reinterpret_cast<float*>(uintptr_t(pks.sh_h_addr));
                const float cl = pks.sh_clamp;
                const uint32_t wgs7 = wg_sum[row] << 7;
                const uint32_t wus7 = wu_sum[row] << 7;
                const float wgs_c = wg_sc[row] * pks.sh_g_scale;
                const float wus_c = wu_sc[row] * sh_u_scale;
                auto emit_sh = [&](int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = xsu_ptr[tk];
                    const float xs = xsc_ptr[tk];
                    float gv = float(int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10))) * (wgs_c * xs);
                    float uv = float(int32_t(du - wus7 - (xsu << 3) + (2048u << 10))) * (wus_c * xs);
                    if (cl > 0.0f) { gv = fminf(gv, cl); uv = fminf(fmaxf(uv, -cl), cl); }
#if defined(__MUSA_ARCH__)
                    sh_out_h[size_t(tk) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                    sh_out_h[size_t(tk) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
                };
                emit_sh(tk_base + 0, a0, sm.sp_u4.sp_u[0 * 32 + col]);
                if (m_sub >= 2) emit_sh(tk_base + 1, a1, sm.sp_u4.sp_u[1 * 32 + col]);
            }
            return;
        }
    }

    // Routed cross-token deduplication (identical algorithm across R={2,4,8}).
    if (tid < rr) sm.s_ti[tid] = d_ids[tid];
    __syncthreads();
    const int tok = a >> 3;
    const int slot = a & 7;
    const int eid = sm.s_ti[a];
    if (eid < 0) return;
    bool first_in_tok = true;
    for (int s = 0; s < slot; ++s) {
        if (sm.s_ti[tok * 8 + s] == eid) first_in_tok = false;
    }
    int cnt = 1;
    uint64_t dst_pack = uint64_t(a);
    if (first_in_tok) {
        for (int idx = 0; idx < tok * 8; ++idx) {
            if (sm.s_ti[idx] == eid) return;
        }
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (sm.s_ti[tn * 8 + s] == eid) {
                    const int da = tn * 8 + s;
                    dst_pack |= uint64_t(da) << (cnt * 8);
                    ++cnt;
                    break;
                }
            }
        }
    }
    const uint8_t* exp_base0 = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base0) return;
    if (tid == 0) {
        s_park.rt.x_u32_addr = reinterpret_cast<uintptr_t>(x_u32);
        s_park.rt.x_sc_addr = reinterpret_cast<uintptr_t>(x_scales);
        s_park.rt.h_buf_addr = reinterpret_cast<uintptr_t>(h_buf);
        s_park.rt.gate_base_addr = reinterpret_cast<uintptr_t>(exp_base0 + gate_off);
        s_park.rt.up_base_addr = reinterpret_cast<uintptr_t>(exp_base0 + up_off);
        s_park.rt.gu_meta_off = uint64_t(gu_meta_off);
        s_park.rt.cnt = uint32_t(cnt);
        s_park.rt.dst[0] = uint32_t(dst_pack);
        s_park.rt.dst[1] = uint32_t(dst_pack >> 32);
        s_park.rt.clamp_limit = clamp_limit;
    }
    // Finish reading the routes before reusing the union.
    __syncthreads();

    const volatile auto& pk = s_park.rt;
    const int tot_cnt = int(pk.cnt);

    auto project_chunk = [&](uint32_t d_sub, int m_sub) {
        float f0 = 0.0f, f1 = 0.0f;
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            asm volatile("" : "+R"(h) :: "memory");
            const int load_row = tid >> 7;
            if (load_row < m_sub) {
                const int l128_l = tid & 127;
                const int group_l = l128_l >> 5;
                const int l32_l = l128_l & 31;
                const int dst_idx = int((d_sub >> (load_row * 8)) & 0xFFu);
                const int tk = dst_idx >> 3;
                const uint32_t* x_base = reinterpret_cast<const uint32_t*>(uintptr_t(pk.x_u32_addr));
                const uint32_t* x = x_base + size_t(tk) * 512u + (h * 4 + group_l) * 64 + l32_l;
                const uint32_t lo = x[0], hi = x[32];
                const int to = load_row * kHalfStride + group_l * 65 + l32_l;
                sm.work.sx[to] = lo;
                sm.work.sx[to + 32] = hi;
            }
            __syncthreads();
            // Wave X4-B (CF-06): 0-shfl +0-VGPR group sums directly over staged sm.work.sx.
            if (tid < m_sub * 4) {
                const int lr = tid >> 2;
                const int gr = tid & 3;
                const uint32_t* xp_g = sm.work.sx + lr * kHalfStride + gr * 65;
                uint32_t sum = 0u;
#pragma unroll 1
                for (int k = 0; k < 32; ++k) {
                    sum = __dp4a(0x01010101u, xp_g[k], __dp4a(0x01010101u, xp_g[k + 32], sum));
                }
                sm.work.sxs[tid] = sum;
            }
            __syncthreads();

            const int proj_w = tid >> 7;
            const int l128 = tid & 127;
            const int k4 = l128 & 3;
            const uint8_t* p_base = reinterpret_cast<const uint8_t*>(
                uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr));
            const uint4* wp = reinterpret_cast<const uint4*>(p_base) +
                              size_t(b32) * 12u * 128u + size_t(l128) + size_t(h) * 6u * 128u;
            uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
            for (int seg = 0; seg < 2; ++seg) {
                asm volatile("" : "+R"(seg) :: "memory");
                const uint4* wseg = wp + size_t(seg) * 3u * 128u;
                if (m_sub >= 2) {
                    u3_stream128_u4_r2_lean<kHalfStride, true>(wseg, 128u, sm.work.sx,
                                                               k4 * 65 + seg * 32, a0, a1);
                } else {
                    u3_stream128_u4_r2_lean<kHalfStride, false>(wseg, 128u, sm.work.sx,
                                                                k4 * 65 + seg * 32, a0, a1);
                }
            }
            const uint8_t* p_meta_base = reinterpret_cast<const uint8_t*>(
                uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr));
            const uint32_t m = reinterpret_cast<const uint32_t*>(
                p_meta_base + size_t(pk.gu_meta_off))[size_t(b32) * 256u + size_t(l128) + size_t(h) * 128u];
            const float v0 = u3_gu_half_sum(a0, m, sm.work.sxs[k4]);
            const float v1 = (m_sub >= 2) ? u3_gu_half_sum(a1, m, sm.work.sxs[4 + k4]) : 0.0f;
            // Exact 0-ULP per-half binary32 4-lane reduction reusing retired sm.work.sx[0..511] (+0 B SMEM, 0-shfl).
            __syncthreads();
            float* sf = reinterpret_cast<float*>(sm.work.sx);
            sf[tid] = v0;
            if (m_sub >= 2) sf[256 + tid] = v1;
            __syncthreads();
            if (k4 == 0) {
                const float h0_sum = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
                f0 = (h == 0) ? h0_sum : (f0 + h0_sum);
                if (m_sub >= 2) {
                    const float h1_sum = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
                    f1 = (h == 0) ? h1_sum : (f1 + h1_sum);
                }
            }
            // The next K half reuses the activation storage.
            if (h == 0) __syncthreads();
        }

        __syncthreads();
        const int proj_e = tid >> 7;
        const int l128_e = tid & 127;
        const int k4_e = l128_e & 3;
        const int r_e = l128_e >> 2;
        if (proj_e == 1 && k4_e == 0) {
            sm.sp.sfu[r_e] = f0;
            if (m_sub >= 2) sm.sp.sfu[32 + r_e] = f1;
        }
        __syncthreads();

        if (proj_e == 0 && k4_e == 0) {
            const int row = b32 * 32 + r_e;
            const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(pk.x_sc_addr));
            float* h_out = reinterpret_cast<float*>(uintptr_t(pk.h_buf_addr));
            const float cl = pk.clamp_limit;
            auto emit_u3 = [&](int dst_idx, float fg_sum, float fu_sum) {
                const int tk = dst_idx >> 3;
                const float xsc = xsc_ptr[tk];
                float gv = fg_sum * xsc;
                float uv = fu_sum * xsc;
                if (cl > 0.0f) {
                    gv = fminf(gv, cl);
                    uv = fminf(fmaxf(uv, -cl), cl);
                }
#if defined(__MUSA_ARCH__)
                h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
            };
            emit_u3(int(d_sub & 0xFFu), f0, sm.sp.sfu[r_e]);
            if (m_sub >= 2) emit_u3(int((d_sub >> 8) & 0xFFu), f1, sm.sp.sfu[32 + r_e]);
        }
    };

    if constexpr (R == 2) {
        // Deduplication adds at most one row from the other token.
        project_chunk(pk.dst[0], tot_cnt);
    } else {
#pragma unroll 1
        for (int off = 0; off < tot_cnt; off += kSubR) {
            // 32-bit packed destination lookup (eliminates 64-bit shift VGPR pair).
            const uint32_t d_sub = pk.dst[off >> 2] >> ((off & 2) * 8);
            project_chunk(d_sub, min(kSubR, tot_cnt - off));
            // Finish reading the Up result before staging the next chunk.
            if (off + kSubR < tot_cnt) __syncthreads();
        }
    }
}

// Wave M10-B2B + Wave M10-M3 + Wave N3 (Bomb 1): Cross-Token Deduplicated U3_g256 MoE_DOWN fw256_r128 + Shared-First LPT.
//   - Unified kSubR=2 + 128-bit uint4 2-deep streaming (u3_stream128_u4_rN<2, 130>) across ALL R in {2, 4, 8}!
//   - Keeps s_wmax/s_wsum strictly disjoint (M10-M3 NoAlias UB guard); raw SMEM = 1,144 B (~1,676 B ELF <= 3 KiB!).
//   - Shared-First LPT; both output tiles reuse the same quantized rows.
template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                          const int32_t* __restrict__ d_ids,
                                                          const float* __restrict__ h_buf,
                                                          float* __restrict__ d_buf,
                                                          uint32_t down_off, uint32_t d_meta_off,
                                                          int n_embd, int n, int rr,
                                                          const uint8_t* __restrict__ sh_down_base,
                                                          uint32_t sh_d_sc_off, uint32_t sh_d_su_off,
                                                          const float* __restrict__ sh_h_buf,
                                                          float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x); // 0..n_embd/128-1 (128 rows/CTA = 2 x b64)
    const int by = int(blockIdx.y);
    const int sh_slots = (n + 1) >> 1;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = HAS_SHARED ? (by - sh_slots) : by;
    const int tid = int(threadIdx.x);

    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sh[kSubR * 130];
            float s_wmax[8];
            uint32_t s_wsum[8];
            float hsc[kSubR];
            uint32_t shs[kSubR * 2];
        } w;
    } sm;
    // Wave CDM-15D: <=48 B scalar-only parking (R=2 raw SMEM = 1,128 + 48 = 1,176 B <= 1,200 B M10-M3 cap!).
    __shared__ union {
        struct {
            uint64_t d_ptr_addr;
            uint64_t h_buf_addr;
            uint64_t d_buf_addr;
            uint32_t d_meta_off;
            int n_embd;
            uint32_t cnt;
            uint32_t dst[2];
            int bx;
        } rt;
        struct {
            uint64_t sh_down_addr;
            uint64_t sh_out_addr;
            uint32_t sh_d_sc_off;
            uint32_t sh_d_su_off;
            float sh_d_scale;
            int n_embd;
            int bx;
            int tk_base;
        } sh;
    } s_park;

    // The first slots handle one or two rows of the U4 Shared expert.
    if constexpr (HAS_SHARED) {
        if (is_sh) {
            const int tk_base = by * 2;
            const int m_sub = min(2, n - tk_base);
            if (m_sub <= 0) return;

            if (tid == 0) {
                s_park.sh.sh_down_addr = reinterpret_cast<uintptr_t>(sh_down_base);
                s_park.sh.sh_out_addr = reinterpret_cast<uintptr_t>(sh_out);
                s_park.sh.sh_d_sc_off = sh_d_sc_off;
                s_park.sh.sh_d_su_off = sh_d_su_off;
                s_park.sh.sh_d_scale = sh_d_scale;
                s_park.sh.n_embd = n_embd;
                s_park.sh.bx = bx;
                s_park.sh.tk_base = tk_base;
            }
            for (int mi = 0; mi < m_sub; ++mi) {
                float hsc = 0.0f;
                uint32_t shs0 = 0u, shs1 = 0u;
                u3_quant_h512_256t(sh_h_buf + size_t(tk_base + mi) * 512u,
                                   sm.w.sh + mi * 128, sm.w.s_wmax, sm.w.s_wsum,
                                   tid, /*pad65=*/false, hsc, shs0, shs1);
                if (tid == 0) {
                    sm.w.hsc[mi] = hsc;
                    sm.w.shs[mi] = shs0 + shs1;
                }
            }
            __syncthreads();

            const volatile auto& pks = s_park.sh;
            const int k4 = tid & 3;
            const bool has1 = (m_sub >= 2);
            uint32_t a0_t0 = 0u, a1_t0 = 0u, a0_t1 = 0u, a1_t1 = 0u;
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
                asm volatile("" : "+R"(tile) :: "memory");
                const int b64 = pks.bx * 2 + tile;
                const uint8_t* sh_d_ptr = reinterpret_cast<const uint8_t*>(uintptr_t(pks.sh_down_addr));
                const auto* wp = reinterpret_cast<const uint4*>(sh_d_ptr) + size_t(b64) * 4u * 256u + size_t(tid);
                uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
                    asm volatile("" : "+R"(kt) :: "memory");
                    const uint4 w = wp[size_t(kt) * 256u];
                    const uint32_t* xp = sm.w.sh + kt * 32 + k4;
                    auto dot = [&](uint32_t word, int off) {
                        const uint32_t lo = word & 0x0F0F0F0Fu;
                        a0 = __dp4a(lo, xp[off], a0);
                        if (has1) a1 = __dp4a(lo, xp[128 + off], a1);
                        asm volatile("" ::: "memory");
                        const uint32_t hi = (word >> 4) & 0x0F0F0F0Fu;
                        a0 = __dp4a(hi, xp[off + 4], a0);
                        if (has1) a1 = __dp4a(hi, xp[128 + off + 4], a1);
                    };
                    dot(w.x, 0);
                    asm volatile("" ::: "memory");
                    dot(w.y, 8);
                    asm volatile("" ::: "memory");
                    dot(w.z, 16);
                    asm volatile("" ::: "memory");
                    dot(w.w, 24);
                }
                if (tile == 0) { a0_t0 = a0; a1_t0 = a1; }
                else { a0_t1 = a0; a1_t1 = a1; }
            }
            // Wave X4-B (CF-06): 0-shfl +0 B SMEM 4-lane reduction reusing retired sm.w.sh[0..255].
            __syncthreads();
            auto reduce4_sh256 = [&](uint32_t& v) {
                sm.w.sh[tid] = v;
                __syncthreads();
                if (k4 == 0) v = (sm.w.sh[tid] + sm.w.sh[tid + 1]) + (sm.w.sh[tid + 2] + sm.w.sh[tid + 3]);
                __syncthreads();
            };
            reduce4_sh256(a0_t0);
            reduce4_sh256(a0_t1);
            if (has1) {
                reduce4_sh256(a1_t0);
                reduce4_sh256(a1_t1);
            }
            if (k4 == 0) {
                auto emit_sh_tile = [&](int tile, uint32_t a0, uint32_t a1) {
                    const int b64 = pks.bx * 2 + tile;
                    const int col = b64 * 64 + (tid >> 2);
                    const uint8_t* sh_ep = reinterpret_cast<const uint8_t*>(uintptr_t(pks.sh_down_addr));
                    const float scale = reinterpret_cast<const float*>(sh_ep + pks.sh_d_sc_off)[col] * pks.sh_d_scale;
                    const uint32_t bias = reinterpret_cast<const uint32_t*>(sh_ep + pks.sh_d_su_off)[col] << 7;
                    const int ne = pks.n_embd;
                    float* out0 = reinterpret_cast<float*>(uintptr_t(pks.sh_out_addr)) + size_t(pks.tk_base) * size_t(ne);
                    out0[col] = float(int32_t(a0 - bias - (sm.w.shs[0] << 3) + (512u << 10))) * (scale * sm.w.hsc[0]);
                    if (has1) {
                        out0[size_t(ne) + col] = float(int32_t(a1 - bias - (sm.w.shs[1] << 3) + (512u << 10))) * (scale * sm.w.hsc[1]);
                    }
                };
                emit_sh_tile(0, a0_t0, a1_t0);
                emit_sh_tile(1, a0_t1, a1_t1);
            }
            return;
        }
    }

    // Routed cross-token deduplication.
    if (tid < rr) sm.s_ti[tid] = d_ids[tid];
    __syncthreads();
    const int tok = a >> 3;
    const int slot = a & 7;
    const int eid = sm.s_ti[a];
    if (eid < 0) return;
    bool first_in_tok = true;
    for (int s = 0; s < slot; ++s) {
        if (sm.s_ti[tok * 8 + s] == eid) first_in_tok = false;
    }
    int cnt = 1;
    uint64_t dst_pack = uint64_t(a);
    if (first_in_tok) {
        for (int idx = 0; idx < tok * 8; ++idx) {
            if (sm.s_ti[idx] == eid) return;
        }
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (sm.s_ti[tn * 8 + s] == eid) {
                    const int da = tn * 8 + s;
                    dst_pack |= uint64_t(da) << (cnt * 8);
                    ++cnt;
                    break;
                }
            }
        }
    }
    const uint8_t* exp_base_dn = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base_dn) return;
    if (tid == 0) {
        s_park.rt.d_ptr_addr = reinterpret_cast<uintptr_t>(exp_base_dn + down_off);
        s_park.rt.h_buf_addr = reinterpret_cast<uintptr_t>(h_buf);
        s_park.rt.d_buf_addr = reinterpret_cast<uintptr_t>(d_buf);
        s_park.rt.d_meta_off = d_meta_off;
        s_park.rt.n_embd = n_embd;
        s_park.rt.cnt = uint32_t(cnt);
        s_park.rt.dst[0] = uint32_t(dst_pack & 0xFFFFFFFFULL);
        s_park.rt.dst[1] = uint32_t(dst_pack >> 32);
        s_park.rt.bx = bx;
    }
    // Convergent WAR barrier #1: all warps finish reading sm.s_ti before Phase 2 writes sm.w!
    __syncthreads();

    // U3_g256 Routed Deduplicated Path (128-lane warp -> 1 b64 = 64 output rows, m_inv sunk after for(seg)!).
    const volatile auto& pk = s_park.rt;
    const int tot_cnt = int(pk.cnt);
    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;

#pragma unroll 1
    for (int off = 0; off < tot_cnt; off += kSubR) {
        const int m_sub = min(kSubR, tot_cnt - off);
        const uint32_t d_sub = pk.dst[off >> 2] >> ((off & 2) * 8);

        for (int mi = 0; mi < m_sub; ++mi) {
            const int dst_mi = int((d_sub >> (mi * 8)) & 0xFFu);
            const float* h_base = reinterpret_cast<const float*>(uintptr_t(pk.h_buf_addr));
            float hsc = 0.0f;
            uint32_t shs0 = 0u, shs1 = 0u;
            u3_quant_h512_256t(h_base + size_t(dst_mi) * 512u,
                               sm.w.sh + mi * 130, sm.w.s_wmax, sm.w.s_wsum,
                               tid, /*pad65=*/true, hsc, shs0, shs1);
            if (tid == 0) {
                sm.w.hsc[mi] = hsc;
                sm.w.shs[mi * 2 + 0] = shs0;
                sm.w.shs[mi * 2 + 1] = shs1;
            }
        }
        __syncthreads();

        const int b64 = pk.bx * 2 + sub;
        const uint8_t* d_ptr0 = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
        const uint4* wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64) * 6u * 128u + size_t(l128);
        uint32_t a0 = 0u, a1 = 0u;
        // Both segments use the same group scale, loaded AFTER the integer dot loop completes.
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            asm volatile("" : "+R"(seg) :: "memory");
            const uint4* wseg = wp + size_t(seg) * 3u * 128u;
            if (m_sub >= 2) {
                u3_stream128_u4_r2_lean<130, true>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1);
            } else {
                u3_stream128_u4_r2_lean<130, false>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1);
            }
        }

        // Wave CDM-15D: Sink m_inv load strictly after for(seg) so scale/bias VGPRs never live across inner dot!
        const uint8_t* d_ptr_ep = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
        const uint32_t m_inv = reinterpret_cast<const uint32_t*>(d_ptr_ep + pk.d_meta_off)[size_t(b64) * 128u + size_t(l128)];
        const uint16_t hh = uint16_t(m_inv & 0xffffu);
        const float wsc = __half2float(*reinterpret_cast<const __half*>(&hh));
        const uint32_t w_bias = (m_inv >> 16) << 8;
        const int out_col = b64 * 64 + r;
        const int ne = pk.n_embd;
        float* out_r = reinterpret_cast<float*>(uintptr_t(pk.d_buf_addr));

        // Wave X4-B (CF-06): 0-shfl +0 B SMEM 2-lane reduction reusing retired sm.w.sh[0..255] (128 floats/row!).
        const float f0 = float(int32_t((a0 << 1) - w_bias - sm.w.shs[0 * 2 + k2] * 7u + 256u * 896u)) * wsc;
        const float f1 = (m_sub >= 2)
            ? (float(int32_t((a1 << 1) - w_bias - sm.w.shs[1 * 2 + k2] * 7u + 256u * 896u)) * wsc)
            : 0.0f;
        __syncthreads();
        float* rf = reinterpret_cast<float*>(sm.w.sh);
        if (k2 == 1) {
            rf[tid >> 1] = f0;
            if (m_sub >= 2) rf[128 + (tid >> 1)] = f1;
        }
        __syncthreads();
        if (k2 == 0) {
            const int dst0 = int(d_sub & 0xFFu);
            out_r[size_t(dst0) * size_t(ne) + size_t(out_col)] = (f0 + rf[tid >> 1]) * sm.w.hsc[0];
            if (m_sub >= 2) {
                const int dst1 = int((d_sub >> 8) & 0xFFu);
                out_r[size_t(dst1) * size_t(ne) + size_t(out_col)] = (f1 + rf[128 + (tid >> 1)]) * sm.w.hsc[1];
            }
        }

        if constexpr (R > 2) {
            // Convergent WAR barrier: finish reading sm.w.{sh,hsc,shs} before next chunk re-quantizes into sm.w!
            if (off + kSubR < tot_cnt) __syncthreads();
        }
    }
}

// Wave CDM-3 (O-03 + O-20): Dedicated <=48-VGPR Shared-ONLY GU & DOWN kernels so Routed
// <R, false> runs at full 4-CTA/MP (64 VGPR) residency instead of 2-CTA/MP (67-69 VGPR),
// and can execute as a concurrent O-03 no-edge MUSA Graph sibling branch!
__global__ void __launch_bounds__(256, 4)
imma_u4_shared_gu_only_r2_kernel(const uint32_t* __restrict__ x_u32,
                                 const float* __restrict__ x_scales,
                                 const uint32_t* __restrict__ x_sums,
                                 int n,
                                 const uint8_t* __restrict__ sh_gate_base, uint32_t sh_g_sc_off, uint32_t sh_g_su_off,
                                 const uint8_t* __restrict__ sh_up_base, uint32_t sh_u_sc_off, uint32_t sh_u_su_off,
                                 float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int tk_base = by * 2;
    const int m_sub = min(2, n - tk_base);
    if (m_sub <= 0) return;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sp_u[64];
        } sp_u4;
    } sm;
    // Wave CDM-15D: 64 B scalar-only parking + SPLIT_PROJ (1 ptr + 2 accumulators -> <= 48 VGPR 4-Cluster!).
    __shared__ struct {
        uint64_t x_sc_addr;
        uint64_t x_su_addr;
        uint64_t sh_h_addr;
        uint64_t sh_gate_addr;
        uint64_t sh_up_addr;
        uint32_t sh_g_sc_off;
        uint32_t sh_g_su_off;
        uint32_t sh_u_sc_off;
        uint32_t sh_u_su_off;
        float sh_clamp;
        float sh_g_scale;
    } s_ep;

    if (tid == 0) {
        s_ep.x_sc_addr = reinterpret_cast<uintptr_t>(x_scales);
        s_ep.x_su_addr = reinterpret_cast<uintptr_t>(x_sums);
        s_ep.sh_h_addr = reinterpret_cast<uintptr_t>(sh_h_buf);
        s_ep.sh_gate_addr = reinterpret_cast<uintptr_t>(sh_gate_base);
        s_ep.sh_up_addr = reinterpret_cast<uintptr_t>(sh_up_base);
        s_ep.sh_g_sc_off = sh_g_sc_off;
        s_ep.sh_g_su_off = sh_g_su_off;
        s_ep.sh_u_sc_off = sh_u_sc_off;
        s_ep.sh_u_su_off = sh_u_su_off;
        s_ep.sh_clamp = sh_clamp;
        s_ep.sh_g_scale = sh_g_scale;
    }
    sm.sx[tid] = x_u32[size_t(tk_base + 0) * 512u + tid];
    if (m_sub >= 2) sm.sx[256 + tid] = x_u32[size_t(tk_base + 1) * 512u + tid];
    __syncthreads();

    const int proj = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;
    const volatile auto& ep = s_ep;
    const uint4* wp = reinterpret_cast<const uint4*>(
        uintptr_t(proj ? ep.sh_up_addr : ep.sh_gate_addr)) +
        size_t(b64) * 16u * 256u + size_t(lane_off);

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0, const uint32_t* xp1,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp1[off],     a1);
                a1 = __dp4a(hi, xp1[off + 4], a1);
            }
        };
        step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
    };

    unsigned int a0 = 0u, a1 = 0u;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        asm volatile("" : "+R"(pass) :: "memory");
        const size_t p_off = size_t(pass) * 8u * 256u;
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            asm volatile("" : "+R"(k) :: "memory");
            const int ko = k * 32 + k4;
            const uint4 w = wp[p_off + size_t(k) * 256u];
            dp_u4_r2(w, sm.sx + ko, sm.sx + 256 + ko, a0, a1, m_sub >= 2);
        }
        if (pass == 0) {
            __syncthreads();
            sm.sx[tid] = x_u32[size_t(tk_base + 0) * 512u + 256u + tid];
            if (m_sub >= 2) sm.sx[256 + tid] = x_u32[size_t(tk_base + 1) * 512u + 256u + tid];
            __syncthreads();
        }
    }
    // Wave X4-B (CF-06): 0-shfl +0 B SMEM 4-lane reduction reusing retired sm.sx[0..511].
    __syncthreads();
    sm.sx[tid] = a0;
    if (m_sub >= 2) sm.sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        a0 = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
        if (m_sub >= 2) {
            a1 = (sm.sx[256 + tid] + sm.sx[256 + tid + 1]) + (sm.sx[256 + tid + 2] + sm.sx[256 + tid + 3]);
        }
    }
    __syncthreads();
    if (proj == 1 && k4 == 0) {
        const int col = lt >> 2;
        sm.sp_u4.sp_u[0 * 32 + col] = a0;
        if (m_sub >= 2) sm.sp_u4.sp_u[1 * 32 + col] = a1;
    }
    __syncthreads();
    if (proj == 0 && k4 == 0) {
        const int col = lt >> 2;
        const int row = b32 * 32 + col;
        const uint8_t* sg_base = reinterpret_cast<const uint8_t*>(uintptr_t(ep.sh_gate_addr));
        const uint8_t* su_base = reinterpret_cast<const uint8_t*>(uintptr_t(ep.sh_up_addr));
        const float* wg_sc = reinterpret_cast<const float*>(sg_base + size_t(ep.sh_g_sc_off));
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sg_base + size_t(ep.sh_g_su_off));
        const float* wu_sc = reinterpret_cast<const float*>(su_base + size_t(ep.sh_u_sc_off));
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(su_base + size_t(ep.sh_u_su_off));
        const uint32_t* xsu_ptr = reinterpret_cast<const uint32_t*>(uintptr_t(ep.x_su_addr));
        const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(ep.x_sc_addr));
        float* sh_out_h = reinterpret_cast<float*>(uintptr_t(ep.sh_h_addr));
        const float cl = ep.sh_clamp;
        const uint32_t wgs7 = wg_sum[row] << 7;
        const uint32_t wus7 = wu_sum[row] << 7;
        const float wgs_c = wg_sc[row] * ep.sh_g_scale;
        const float wus_c = wu_sc[row] * sh_u_scale;
        auto emit_sh = [&](int tk, unsigned int dg, unsigned int du) {
            const uint32_t xsu = xsu_ptr[tk];
            const float xs = xsc_ptr[tk];
            float gv = float(int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10))) * (wgs_c * xs);
            float uv = float(int32_t(du - wus7 - (xsu << 3) + (2048u << 10))) * (wus_c * xs);
            if (cl > 0.0f) { gv = fminf(gv, cl); uv = fminf(fmaxf(uv, -cl), cl); }
#if defined(__MUSA_ARCH__)
            sh_out_h[size_t(tk) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
            sh_out_h[size_t(tk) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
        };
        emit_sh(tk_base + 0, a0, sm.sp_u4.sp_u[0 * 32 + col]);
        if (m_sub >= 2) emit_sh(tk_base + 1, a1, sm.sp_u4.sp_u[1 * 32 + col]);
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u4_shared_down_only_r2_kernel(int n_embd, int n,
                                   const uint8_t* __restrict__ sh_down_base,
                                   uint32_t sh_d_sc_off, uint32_t sh_d_su_off,
                                   const float* __restrict__ sh_h_buf,
                                   float* __restrict__ sh_out, float sh_d_scale) {
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int tk_base = by * 2;
    const int m_sub = min(2, n - tk_base);
    if (m_sub <= 0) return;

    __shared__ struct {
        uint32_t sh[256];
        float s_wmax[8];
        uint32_t s_wsum[8];
        float hsc[2];
        uint32_t shs[2];
    } sm;

    for (int mi = 0; mi < m_sub; ++mi) {
        float hsc = 0.0f;
        uint32_t shs0 = 0u, shs1 = 0u;
        u3_quant_h512_256t(sh_h_buf + size_t(tk_base + mi) * 512u,
                           sm.sh + mi * 128, sm.s_wmax, sm.s_wsum,
                           tid, /*pad65=*/false, hsc, shs0, shs1);
        if (tid == 0) {
            sm.hsc[mi] = hsc;
            sm.shs[mi] = shs0 + shs1;
        }
    }
    __syncthreads();

    const int k4 = tid & 3;
    const bool has1 = (m_sub >= 2);
    uint32_t a0_t0 = 0u, a1_t0 = 0u, a0_t1 = 0u, a1_t1 = 0u;
#pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
        asm volatile("" : "+R"(tile) :: "memory");
        const int b64 = bx * 2 + tile;
        const auto* wp = reinterpret_cast<const uint4*>(sh_down_base) + size_t(b64) * 4u * 256u + size_t(tid);
        uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            asm volatile("" : "+R"(kt) :: "memory");
            const uint4 w = wp[size_t(kt) * 256u];
            const uint32_t* xp = sm.sh + kt * 32 + k4;
            auto dot = [&](uint32_t word, int off) {
                const uint32_t lo = word & 0x0F0F0F0Fu;
                const uint32_t hi = (word >> 4) & 0x0F0F0F0Fu;
                a0 = __dp4a(lo, xp[off], a0);
                a0 = __dp4a(hi, xp[off + 4], a0);
                if (has1) {
                    a1 = __dp4a(lo, xp[128 + off], a1);
                    a1 = __dp4a(hi, xp[128 + off + 4], a1);
                }
            };
            dot(w.x, 0); dot(w.y, 8); dot(w.z, 16); dot(w.w, 24);
        }
        if (tile == 0) { a0_t0 = a0; a1_t0 = a1; }
        else { a0_t1 = a0; a1_t1 = a1; }
    }
    __syncthreads();
    auto reduce4_sh256 = [&](uint32_t& v) {
        sm.sh[tid] = v;
        __syncthreads();
        if (k4 == 0) v = (sm.sh[tid] + sm.sh[tid + 1]) + (sm.sh[tid + 2] + sm.sh[tid + 3]);
        __syncthreads();
    };
    reduce4_sh256(a0_t0);
    reduce4_sh256(a0_t1);
    if (has1) {
        reduce4_sh256(a1_t0);
        reduce4_sh256(a1_t1);
    }
    if (k4 == 0) {
        auto emit_tile = [&](int tile, uint32_t a0, uint32_t a1) {
            const int b64 = bx * 2 + tile;
            const int col = b64 * 64 + (tid >> 2);
            const float scale = reinterpret_cast<const float*>(sh_down_base + sh_d_sc_off)[col] * sh_d_scale;
            const uint32_t bias = reinterpret_cast<const uint32_t*>(sh_down_base + sh_d_su_off)[col] << 7;
            float* out0 = sh_out + size_t(tk_base) * size_t(n_embd);
            out0[col] = float(int32_t(a0 - bias - (sm.shs[0] << 3) + (512u << 10))) * (scale * sm.hsc[0]);
            if (has1) {
                out0[size_t(n_embd) + col] = float(int32_t(a1 - bias - (sm.shs[1] << 3) + (512u << 10))) * (scale * sm.hsc[1]);
            }
        };
        emit_tile(0, a0_t0, a1_t0);
        emit_tile(1, a0_t1, a1_t1);
    }
}

struct U3SplitShStreamPool {
    cudaStream_t st_sh[8]{};
    cudaEvent_t ev_fork[8]{};
    cudaEvent_t ev_join[8]{};
    bool init[8]{};
    bool ready(cudaStream_t main_st, cudaStream_t& out_st, cudaEvent_t& out_fork, cudaEvent_t& out_join) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) return false;
        if (!init[dev]) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(main_st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
                return false;
            }
            if (cudaStreamCreateWithFlags(&st_sh[dev], cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev_fork[dev], cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev_join[dev], cudaEventDisableTiming) == cudaSuccess) {
                init[dev] = true;
            } else {
                (void)cudaGetLastError();
                return false;
            }
        }
        out_st = st_sh[dev];
        out_fork = ev_fork[dev];
        out_join = ev_join[dev];
        return true;
    }
};

static inline U3SplitShStreamPool& u3_split_sh_pool() {
    static U3SplitShStreamPool pool;
    return pool;
}

template <int R>
static inline void imma_launch_u3_moe_dedup_rN(const void* const* d_slots_layer,
                                               const ImmaU4ExpertLayer& info,
                                               const ImmaCompactX& cx,
                                               const int32_t* ids_use,
                                               const ImmaU4InlineRoute* inline_route,
                                               bool do_inline_route,
                                               const ImmaU4SharedAppend* shared_append,
                                               bool append_sh,
                                               bool run_sh_gu,
                                               float* h_buf,
                                               float* d_buf,
                                               int n,
                                               int rr,
                                               float clamp_limit,
                                               const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
                                               const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
                                               float* sh_h, float sh_cl, float sh_gs, float sh_us,
                                               cudaStream_t st) {
    // Wave N3 (Bomb 1): Shared-First LPT 2-row slots (matches U4 SUBR2: B=4 -> y=34=17.0 waves, B=8 -> y=68=34.0 waves!).
    const int sh_slots = (n + 1) >> 1;
    const int y_gu = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn = append_sh ? (rr + sh_slots) : rr;
    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts);
    }
    static const int split_sh_mode = []() {
        const char* v = std::getenv("HERD_MUSA_U3_SPLIT_SH");
        if (!v || !v[0]) return 1;
        if (v[1] == '\0' && v[0] >= '0' && v[0] <= '3') return int(v[0] - '0');
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_U3_SPLIT_SH='%s' (expected '0', '1', '2', or '3')\n", v);
        std::abort();
    }();
    if (split_sh_mode == 2 && run_sh_gu && append_sh) {
        cudaStream_t st_sh = nullptr;
        cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
        if (u3_split_sh_pool().ready(st, st_sh, ev_fork, ev_join)) {
            // TRUE O-03 + O-20: Fork Shared GU+DOWN (<=48 VGPR) as concurrent no-edge Graph sibling
            // while Routed GU+DOWN (<R, false>, 64 VGPR = 4-CTA/MP!) runs at 2x hardware residency!
            (void)cudaEventRecord(ev_fork, st);
            (void)cudaStreamWaitEvent(st_sh, ev_fork, 0);
            imma_u4_shared_gu_only_r2_kernel<<<dim3(16, sh_slots), 256, 0, st_sh>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, n,
                sh_g, uint32_t(sh_g_sc), uint32_t(sh_g_su),
                sh_u, uint32_t(sh_u_sc), uint32_t(sh_u_su),
                sh_h, sh_cl, sh_gs, sh_us);
            imma_u4_shared_down_only_r2_kernel<<<dim3(info.n_embd / 128, sh_slots), 256, 0, st_sh>>>(
                info.n_embd, n,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
            (void)cudaEventRecord(ev_join, st_sh);

            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false><<<dim3(16, rr), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false>
                <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f);
            (void)cudaStreamWaitEvent(st, ev_join, 0);
            return;
        }
    }
    const bool split_gu = (split_sh_mode == 1 || split_sh_mode == 2) && run_sh_gu;
    const bool split_dn = (split_sh_mode >= 1) && append_sh;
    if (split_gu) {
        imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false><<<dim3(16, rr), 256, 0, st>>>(
            d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            info.gate_off, info.up_off, info.gu_scales_off,
            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        imma_u4_shared_gu_only_r2_kernel<<<dim3(16, sh_slots), 256, 0, st>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, n,
            sh_g, uint32_t(sh_g_sc), uint32_t(sh_g_su),
            sh_u, uint32_t(sh_u_sc), uint32_t(sh_u_su),
            sh_h, sh_cl, sh_gs, sh_us);
    } else if (run_sh_gu) {
        imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true><<<dim3(16, y_gu), 256, 0, st>>>(
            d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            info.gate_off, info.up_off, info.gu_scales_off,
            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
            sh_h, sh_cl, sh_gs, sh_us);
    } else {
        imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false><<<dim3(16, y_gu), 256, 0, st>>>(
            d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            info.gate_off, info.up_off, info.gu_scales_off,
            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
    }
    if (split_dn) {
        imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false>
            <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
        imma_u4_shared_down_only_r2_kernel<<<dim3(info.n_embd / 128, sh_slots), 256, 0, st>>>(
            info.n_embd, n,
            static_cast<const uint8_t*>(shared_append->w_down->base),
            uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
            shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
    } else if (append_sh) {
        imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true>
            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
    } else {
        imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false>
            <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
    }
}

// Wave I MoE Prefill U3_g256 (R=4 tokens per weight load -> 4x fewer DRAM reads & 4x less unpack ALU, 0 B LMEM!).
__global__ void __launch_bounds__(256, 3)
imma_u3_moe_prefill_gu_kernel(const void* const* __restrict__ d_slots_layer,
                              const int32_t* __restrict__ offsets,
                              const int32_t* __restrict__ sorted_tok,
                              const uint32_t* __restrict__ x_u32,
                              const float* __restrict__ x_scales,
                              float* __restrict__ hx_buf,
                              size_t gate_off, size_t up_off, size_t gu_meta_off,
                              float clamp_limit) {
    const int b32 = int(blockIdx.x); // 0..15
    const int e = int(blockIdx.y);
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[e]);
    if (!exp_base) return;

    const int tid = int(threadIdx.x);
    const int half = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 2;
    const int k4 = l128 & 3;
    const int gidx = half * 4 + k4;

    const uint8_t* g_ptr = exp_base + gate_off;
    const uint8_t* u_ptr = exp_base + up_off;
    const size_t woff = size_t(b32) * 12u * 128u + size_t(half * 6) * 128u + size_t(l128);
    const uint4* gp = reinterpret_cast<const uint4*>(g_ptr) + woff;
    const uint4* up = reinterpret_cast<const uint4*>(u_ptr) + woff;
    const size_t midx = size_t(b32) * 256u + size_t(tid);
    const uint32_t gm = reinterpret_cast<const uint32_t*>(g_ptr + gu_meta_off)[midx];
    const uint32_t um = reinterpret_cast<const uint32_t*>(u_ptr + gu_meta_off)[midx];
    const uint16_t gh = uint16_t(gm & 0xffffu);
    const uint16_t uh = uint16_t(um & 0xffffu);
    const float gsc = __half2float(*reinterpret_cast<const __half*>(&gh));
    const float usc = __half2float(*reinterpret_cast<const __half*>(&uh));
    const uint32_t gw8 = (gm >> 16) << 8;
    const uint32_t uw8 = (um >> 16) << 8;

    __shared__ uint32_t sx[4 * 512]; // 8 KiB
    __shared__ uint32_t sxs[4 * 8];
    __shared__ float s_xsc[4];
    __shared__ float sfg[4 * 32];
    __shared__ float sfu[4 * 32];

    for (int p0 = start; p0 < end; p0 += 4) {
        const int m = min(4, end - p0);
        for (int ri = 0; ri < m; ++ri) {
            const int tok = sorted_tok[p0 + ri];
            if (tid == 0) s_xsc[ri] = x_scales[tok];
            const uint32_t* x_row = x_u32 + size_t(tok) * 512u;
            const uint32_t v0 = x_row[tid * 2 + 0];
            const uint32_t v1 = x_row[tid * 2 + 1];
            sx[ri * 512 + tid * 2 + 0] = v0;
            sx[ri * 512 + tid * 2 + 1] = v1;
            uint32_t ls = __dp4a(v0, 0x01010101u, __dp4a(v1, 0x01010101u, 0u));
            ls += __shfl_xor_sync(0xffffffffu, ls, 16); ls += __shfl_xor_sync(0xffffffffu, ls, 8);
            ls += __shfl_xor_sync(0xffffffffu, ls, 4);  ls += __shfl_xor_sync(0xffffffffu, ls, 2);
            ls += __shfl_xor_sync(0xffffffffu, ls, 1);
            if ((tid & 31) == 0) sxs[ri * 8 + (tid >> 5)] = ls;
        }
        __syncthreads();

        uint32_t ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
        uint32_t au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            const size_t off = size_t(seg) * 3u * 128u;
            const int xoff = gidx * 64 + seg * 32;
            u3_stream128_u4_rN<4, 512>(gp + off, 128u, sx, xoff, m, ag0, ag1, ag2, ag3);
            u3_stream128_u4_rN<4, 512>(up + off, 128u, sx, xoff, m, au0, au1, au2, au3);
        }

        auto finish_one = [&](int ri, uint32_t ag, uint32_t au) {
            const uint32_t xs = sxs[ri * 8 + gidx];
            float fg = float(int32_t((ag << 1) - gw8 - xs * 7u + 256u * 896u)) * gsc;
            float fu = float(int32_t((au << 1) - uw8 - xs * 7u + 256u * 896u)) * usc;
            fg += __shfl_xor_sync(0xffffffffu, fg, 1); fg += __shfl_xor_sync(0xffffffffu, fg, 2);
            fu += __shfl_xor_sync(0xffffffffu, fu, 1); fu += __shfl_xor_sync(0xffffffffu, fu, 2);
            if (half == 1 && k4 == 0) { sfg[ri * 32 + r] = fg; sfu[ri * 32 + r] = fu; }
            return make_float2(fg, fu);
        };
        const float2 f0 = finish_one(0, ag0, au0);
        const float2 f1 = (1 < m) ? finish_one(1, ag1, au1) : make_float2(0.0f, 0.0f);
        const float2 f2 = (2 < m) ? finish_one(2, ag2, au2) : make_float2(0.0f, 0.0f);
        const float2 f3 = (3 < m) ? finish_one(3, ag3, au3) : make_float2(0.0f, 0.0f);
        __syncthreads();
        if (half == 0 && k4 == 0) {
            auto store_one = [&](int ri, float2 f) {
                const float xsc = s_xsc[ri];
                float gv = (f.x + sfg[ri * 32 + r]) * xsc;
                float uv = (f.y + sfu[ri * 32 + r]) * xsc;
                if (clamp_limit > 0.0f) { gv = fminf(gv, clamp_limit); uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit); }
                hx_buf[size_t(p0 + ri) * 512u + size_t(b32 * 32 + r)] = (gv / (1.0f + __expf(-gv))) * uv;
            };
            store_one(0, f0);
            if (1 < m) store_one(1, f1);
            if (2 < m) store_one(2, f2);
            if (3 < m) store_one(3, f3);
        }
        if (p0 + 4 < end) __syncthreads();
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u3_moe_prefill_down_kernel(const void* const* __restrict__ d_slots_layer,
                                const int32_t* __restrict__ offsets,
                                const int32_t* __restrict__ sorted_place,
                                const float* __restrict__ hx_buf,
                                float* __restrict__ dx_buf,
                                size_t down_off, size_t d_meta_off, int n_embd) {
    const int bx = int(blockIdx.x); // 0..7
    const int e = int(blockIdx.y);
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[e]);
    if (!exp_base) return;

    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;
    const int b64 = bx * 4 + sub;

    const uint8_t* d_ptr = exp_base + down_off;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr) + size_t(b64) * 6u * 128u + size_t(l128);
    const uint32_t m_w = reinterpret_cast<const uint32_t*>(d_ptr + d_meta_off)[size_t(b64) * 128u + size_t(l128)];
    const uint16_t hh = uint16_t(m_w & 0xffffu);
    const float wsc = __half2float(*reinterpret_cast<const __half*>(&hh));
    const uint32_t wsu8 = (m_w >> 16) << 8;

    __shared__ uint32_t sh[4 * 128]; // 2 KiB
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_sub4[4];
    __shared__ float s_hsc[4];
    __shared__ uint32_t s_shs[4 * 2];

    for (int p0 = start; p0 < end; p0 += 4) {
        const int m = min(4, end - p0);
        for (int ri = 0; ri < m; ++ri) {
            const float* h_row_ptr = hx_buf + size_t(p0 + ri) * 512u;
            float4 v0 = {0.0f, 0.0f, 0.0f, 0.0f};
            float am = 0.0f;
            if (tid < 128) {
                v0 = reinterpret_cast<const float4*>(h_row_ptr)[tid];
                am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            }
            const float row_amax = u4_block_max_512_shfl(am, s_wmax);
            const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            if (tid == 0) s_hsc[ri] = hsc;
            if (tid < 128) {
                uint32_t lsum = 0u;
                if (row_amax > 0.0f) sh[ri * 128 + tid] = u4_pack4_u8(v0, hinv, lsum);
                else { sh[ri * 128 + tid] = 0x80808080u; lsum = 4u * 128u; }
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
                if ((tid & 31) == 0) s_sub4[tid >> 5] = lsum;
            }
            __syncthreads();
            if (tid == 0) {
                s_shs[ri * 2 + 0] = s_sub4[0] + s_sub4[1];
                s_shs[ri * 2 + 1] = s_sub4[2] + s_sub4[3];
            }
            __syncthreads();
        }

        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            u3_stream128_u4_rN<4, 128>(wp + size_t(seg) * 3u * 128u, 128u, sh,
                                        k2 * 64 + seg * 32, m, a0, a1, a2, a3);
        }
        auto store_one = [&](int ri, uint32_t acc) {
            float f = float(int32_t((acc << 1) - wsu8 - s_shs[ri * 2 + k2] * 7u + 256u * 896u)) * wsc;
            f += __shfl_xor_sync(0xffffffffu, f, 1);
            if (k2 == 0) {
                dx_buf[size_t(sorted_place[p0 + ri]) * size_t(n_embd) + size_t(b64 * 64 + r)] = f * s_hsc[ri];
            }
        };
        store_one(0, a0);
        if (1 < m) store_one(1, a1);
        if (2 < m) store_one(2, a2);
        if (3 < m) store_one(3, a3);
        if (p0 + 4 < end) __syncthreads();
    }
}

// ============================================================================
// 5. Wave C MoE Prefill Kernels (100% GPU Counting Sort -> ZERO host sync!)
//    Unbroken full-K Per-Row U4, 4.6 KiB SMEM, 4..8 int32 accs/wave -> ZERO SPILL!
// ============================================================================

__global__ void __launch_bounds__(256)
moe_u4_gpu_counting_sort_kernel(const int32_t* __restrict__ d_ids,
                                int32_t* __restrict__ offsets,
                                int32_t* __restrict__ sorted_tok,
                                int32_t* __restrict__ sorted_place,
                                int rr, int n_used, int n_expert) {
    const int tid = threadIdx.x;
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_scan[256];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < rr; i += 256) {
        const int eid = d_ids[i];
        if (eid >= 0 && eid < n_expert) {
            atomicAdd(&s_cnt[eid], 1);
        }
    }
    __syncthreads();

    int32_t val = (tid < n_expert) ? s_cnt[tid] : 0;
    s_scan[tid] = val;
    __syncthreads();

    for (int step = 1; step < 256; step <<= 1) {
        const int32_t add = (tid >= step) ? s_scan[tid - step] : 0;
        __syncthreads();
        s_scan[tid] += add;
        __syncthreads();
    }

    const int32_t excl = s_scan[tid] - val;
    if (tid < n_expert) {
        offsets[tid] = excl;
        s_cnt[tid] = excl;
    }
    if (tid == n_expert - 1) {
        offsets[n_expert] = s_scan[tid];
    }
    __syncthreads();

    for (int i = tid; i < rr; i += 256) {
        const int eid = d_ids[i];
        if (eid >= 0 && eid < n_expert) {
            const int32_t pos = atomicAdd(&s_cnt[eid], 1);
            sorted_tok[pos] = i / n_used;
            sorted_place[pos] = i;
        }
    }
}

// Grid: (n_ff/64, n_expert, 2), Block: 512 threads (4 waves x 128 lanes)
// Unpacks U4 nibbles once outside the 4-nb inner loop -> 8 int32 accs/wave, 4.6 KiB SMEM, ZERO SPILL!
__global__ void __launch_bounds__(512, 2)
imma_u4_moe_prefill_gate_up_swiglu_kernel(const void* const* __restrict__ d_slots_layer,
                                          const int32_t* __restrict__ offsets,
                                          const int32_t* __restrict__ sorted_tok,
                                          const uint32_t* __restrict__ x_u32_rows,
                                          const float* __restrict__ x_scales,
                                          const uint32_t* __restrict__ x_sums,
                                          float* __restrict__ hx_buf,
                                          size_t gate_off, size_t up_off,
                                          size_t gu_scales_off, size_t gu_wsums_off,
                                          int n_embd, int n_ff, float clamp_limit) {
    const int b64 = blockIdx.x;
    const int eid = blockIdx.y;
    const int z_slice = blockIdx.z;

    const int row_base = offsets[eid];
    const int cnt = offsets[eid + 1] - row_base;
    if (cnt <= z_slice * 32) return;

    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 7; // 0..3 -> sub-tile 0..3
    const int lane = tid & 127;
    const int row_out = b64 * 64 + wave * 16 + (lane >> 3);
    const int col8 = lane & 7;

    const uint8_t* g_ptr = exp_base + gate_off;
    const uint8_t* u_ptr = exp_base + up_off;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + gu_scales_off);
    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + gu_wsums_off);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + gu_scales_off);
    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + gu_wsums_off);

    const int k128 = n_embd / 128;
    const size_t x_row_u32_stride = size_t(n_embd) >> 2;
    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(wave) * 64u + size_t(lane);
    const uint32_t bias_k = uint32_t(n_embd) << 10;

    const float wgs_f = wg_sc[row_out];
    const uint32_t wgs_u = wg_sum[row_out];
    const float wus_f = wu_sc[row_out];
    const uint32_t wus_u = wu_sum[row_out];

    __shared__ uint32_t sB[32][33]; // 4224 B (stride 33 = 0 bank conflict)
    __shared__ int32_t s_tok[32];
    __shared__ float s_xs[32];
    __shared__ uint32_t s_xsum[32];

    const int r_lo = tid >> 5;
    const int w32 = tid & 31;
    const int b_c8 = (lane & 31) >> 2;
    const int b_k4 = lane & 3;

    for (int r_off = z_slice * 32; r_off < cnt; r_off += 64) {
        const int m = min(32, cnt - r_off);
        if (tid < 32) {
            if (tid < m) {
                const int32_t tk = sorted_tok[row_base + r_off + tid];
                s_tok[tid] = tk;
                s_xs[tid] = x_scales[tk];
                s_xsum[tid] = x_sums[tk];
            } else {
                s_tok[tid] = 0;
                s_xs[tid] = 0.0f;
                s_xsum[tid] = uint32_t(n_embd) * 128u;
            }
        }
        __syncthreads();

        int32_t acc_g[4] = {0, 0, 0, 0};
        int32_t acc_u[4] = {0, 0, 0, 0};

        for (int kt = 0; kt < k128; ++kt) {
            const size_t k_off = size_t(kt) * 32u + size_t(w32);
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r = pass * 16 + r_lo;
                sB[r][w32] = (r < m) ? x_u32_rows[size_t(s_tok[r]) * x_row_u32_stride + k_off] : 0x80808080u;
            }
            uint4 wg{}, wu{};
            if (lane < 64) {
                const size_t wi = w_base + size_t(kt) * 256u;
                wg = wg_u4[wi];
                wu = wu_u4[wi];
            }
            __syncthreads();

            const uint32_t wgw[4] = {wg.x, wg.y, wg.z, wg.w};
            const uint32_t wuw[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t age = wgw[p] & 0x0F0F0F0Fu, ago = (wgw[p] >> 4) & 0x0F0F0F0Fu;
                const uint32_t aue = wuw[p] & 0x0F0F0F0Fu, auo = (wuw[p] >> 4) & 0x0F0F0F0Fu;
                const int ke = (2 * p + 0) * 4 + b_k4;
                const int ko = (2 * p + 1) * 4 + b_k4;
#pragma unroll
                for (int ln = 0; ln < 4; ++ln) {
                    const int br = ln * 8 + b_c8;
                    const uint32_t be = sB[br][ke];
                    const uint32_t bo = sB[br][ko];
                    imma_u8_m16n8k16(age, be, acc_g[ln]); imma_u8_m16n8k16(ago, bo, acc_g[ln]);
                    imma_u8_m16n8k16(aue, be, acc_u[ln]); imma_u8_m16n8k16(auo, bo, acc_u[ln]);
                }
            }
            __syncthreads();
        }

        // All 128 lanes compute uniformly BEFORE conditional store!
#pragma unroll
        for (int ln = 0; ln < 4; ++ln) {
            const int r_loc = ln * 8 + col8;
            const float xs = s_xs[r_loc];
            const uint32_t xsu = s_xsum[r_loc];
            const int32_t sg = int32_t(uint32_t(acc_g[ln]) - (wgs_u << 7) - (xsu << 3) + bias_k);
            const int32_t su = int32_t(uint32_t(acc_u[ln]) - (wus_u << 7) - (xsu << 3) + bias_k);
            const float gv = fminf(float(sg) * (wgs_f * xs), clamp_limit);
            const float uv = fminf(fmaxf(float(su) * (wus_f * xs), -clamp_limit), clamp_limit);
            const float res = (gv / (1.0f + expf(-gv))) * uv;
            if (r_loc < m) {
                hx_buf[size_t(row_base + r_off + r_loc) * size_t(n_ff) + size_t(row_out)] = res;
            }
        }
        __syncthreads();
    }
}

// Grid: (n_embd/64, n_expert, 2), Block: 512 threads (4 waves x 128 lanes)
// Only 4 int32 accs/wave, 4.6 KiB SMEM, ZERO SPILL!
__global__ void __launch_bounds__(512, 2)
imma_u4_moe_prefill_down_scatter_kernel(const void* const* __restrict__ d_slots_layer,
                                        const int32_t* __restrict__ offsets,
                                        const int32_t* __restrict__ sorted_place,
                                        const uint32_t* __restrict__ h_u32_rows,
                                        const float* __restrict__ h_scales,
                                        const uint32_t* __restrict__ h_sums,
                                        float* __restrict__ dx_buf,
                                        size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                        int n_ff, int n_embd) {
    const int b64 = blockIdx.x;
    const int eid = blockIdx.y;
    const int z_slice = blockIdx.z;

    const int row_base = offsets[eid];
    const int cnt = offsets[eid + 1] - row_base;
    if (cnt <= z_slice * 32) return;

    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 7;
    const int lane = tid & 127;
    const int row_out = b64 * 64 + wave * 16 + (lane >> 3);
    const int col8 = lane & 7;

    const uint8_t* d_ptr = exp_base + down_off;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const float* wd_sc = reinterpret_cast<const float*>(d_ptr + d_scales_off);
    const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + d_wsums_off);

    const int k128 = n_ff / 128;
    const size_t h_row_u32_stride = size_t(n_ff) >> 2;
    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(wave) * 64u + size_t(lane);
    const uint32_t bias_k = uint32_t(n_ff) << 10;

    const float wds_f = wd_sc[row_out];
    const uint32_t wds_u = wd_sum[row_out];

    __shared__ uint32_t sB[32][33];
    __shared__ int32_t s_place[32];
    __shared__ float s_hs[32];
    __shared__ uint32_t s_hsum[32];

    const int r_lo = tid >> 5;
    const int w32 = tid & 31;
    const int b_c8 = (lane & 31) >> 2;
    const int b_k4 = lane & 3;

    for (int r_off = z_slice * 32; r_off < cnt; r_off += 64) {
        const int m = min(32, cnt - r_off);
        if (tid < 32) {
            if (tid < m) {
                const int hr = row_base + r_off + tid;
                s_place[tid] = sorted_place[hr];
                s_hs[tid] = h_scales[hr];
                s_hsum[tid] = h_sums[hr];
            } else {
                s_place[tid] = 0;
                s_hs[tid] = 0.0f;
                s_hsum[tid] = uint32_t(n_ff) * 128u;
            }
        }
        __syncthreads();

        int32_t acc[4] = {0, 0, 0, 0};

        for (int kt = 0; kt < k128; ++kt) {
            const size_t k_off = size_t(kt) * 32u + size_t(w32);
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r = pass * 16 + r_lo;
                sB[r][w32] = (r < m)
                    ? h_u32_rows[size_t(row_base + r_off + r) * h_row_u32_stride + k_off]
                    : 0x80808080u;
            }
            uint4 wd{};
            if (lane < 64) {
                wd = wd_u4[w_base + size_t(kt) * 256u];
            }
            __syncthreads();

            const uint32_t wdw[4] = {wd.x, wd.y, wd.z, wd.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t ae = wdw[p] & 0x0F0F0F0Fu, ao = (wdw[p] >> 4) & 0x0F0F0F0Fu;
                const int ke = (2 * p + 0) * 4 + b_k4;
                const int ko = (2 * p + 1) * 4 + b_k4;
#pragma unroll
                for (int ln = 0; ln < 4; ++ln) {
                    const int br = ln * 8 + b_c8;
                    imma_u8_m16n8k16(ae, sB[br][ke], acc[ln]);
                    imma_u8_m16n8k16(ao, sB[br][ko], acc[ln]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int ln = 0; ln < 4; ++ln) {
            const int r_loc = ln * 8 + col8;
            const int32_t sd = int32_t(uint32_t(acc[ln]) - (wds_u << 7) - (s_hsum[r_loc] << 3) + bias_k);
            const float val = float(sd) * (wds_f * s_hs[r_loc]);
            if (r_loc < m) {
                dx_buf[size_t(s_place[r_loc]) * size_t(n_embd) + size_t(row_out)] = val;
            }
        }
        __syncthreads();
    }
}

} // namespace

// ============================================================================
// Public Host API implementations
// ============================================================================

namespace {

template <int NClip>
inline void imma_pack_u4_rows_grid(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                                   int row_begin, int row_end, const float (&clips)[NClip]) {
    if (!src_f32 || !dst_buf || !imma_u4_eligible_shape(n_in, n_out)) return;
    if (row_begin < 0) row_begin = 0;
    if (row_end > n_out) row_end = n_out;
    if (row_begin >= row_end) return;

    const int k128 = n_in / 128;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_buf);
    float* scales = reinterpret_cast<float*>(dst_buf + imma_u4_scales_off(n_in, n_out));
    uint32_t* wsums = reinterpret_cast<uint32_t*>(dst_buf + imma_u4_wsums_off(n_in, n_out));

    const size_t n_in_sz = static_cast<size_t>(n_in);
    std::vector<uint8_t> q(n_in_sz);
    std::vector<uint8_t> cand_q(n_in_sz);

    for (int r = row_begin; r < row_end; ++r) {
        const float* row_f = src_f32 + size_t(r - row_begin) * size_t(n_in);
        const int b64 = r >> 6;
        const int sub = (r >> 4) & 3;
        const int r16 = r & 15;

        float amax = 0.0f;
        for (int c = 0; c < n_in; ++c) {
            const float av = std::fabs(row_f[c]);
            if (av > amax) amax = av;
        }
        float best_scale = 0.0f;
        uint32_t best_wsum = uint32_t(n_in) * 8u;
        if (amax > 0.0f) {
            // Exact algebraic identity: min_s sum((w - s*q)^2) = sum(w^2) - (sum(w*q))^2 / sum(q^2),
            // so maximizing (wq_sum * wq_sum) / qq_sum is mathematically identical to minimizing MSE
            // while eliminating the entire second pass over row_f and libm lroundf overhead.
            double best_score = -1.0;
            uint8_t* cand_p = cand_q.data();
            for (int ci = 0; ci < NClip; ++ci) {
                const float sc0 = (amax * clips[ci]) / 7.5f;
                const float inv = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
                float wq_sum = 0.0f;
                uint32_t qq_sum = 0u;
                uint32_t c_wsum = 0u;
                for (int c = 0; c < n_in; ++c) {
                    const float wf = row_f[c];
                    const float xs = wf * inv;
                    int qi = int(xs >= 0.0f ? (xs + 0.5f) : (xs - 0.5f));
                    if (qi < -8) qi = -8;
                    else if (qi > 7) qi = 7;
                    cand_p[c] = uint8_t(qi + 8);
                    c_wsum += uint32_t(qi + 8);
                    wq_sum += wf * float(qi);
                    qq_sum += uint32_t(qi * qi);
                }
                if (qq_sum == 0u) continue;
                const double wq_d = double(wq_sum);
                const double qq_d = double(qq_sum);
                const double score = (wq_d * wq_d) / qq_d;
                if (score > best_score) {
                    best_score = score;
                    best_scale = float(wq_d / qq_d);
                    best_wsum = c_wsum;
                    q.swap(cand_q);
                    cand_p = cand_q.data();
                }
            }
        } else {
            std::memset(q.data(), 8, n_in_sz);
        }

        scales[r] = best_scale;
        wsums[r] = best_wsum;

        const uint8_t* qp = q.data();
        for (int kt = 0; kt < k128; ++kt) {
            const int kbase = kt * 128;
            const size_t tile_u4_base = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 64u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const int lane = (r16 << 2) | k4;
                uint32_t* out_p = dst_u32 + (tile_u4_base + size_t(lane)) * 4u;
                for (int p = 0; p < 4; ++p) {
                    const int off_e = kbase + (2 * p + 0) * 16 + k4 * 4;
                    const int off_o = kbase + (2 * p + 1) * 16 + k4 * 4;
                    const uint32_t b0 = (uint32_t(qp[off_e + 0]) & 0xFu) | ((uint32_t(qp[off_o + 0]) & 0xFu) << 4);
                    const uint32_t b1 = (uint32_t(qp[off_e + 1]) & 0xFu) | ((uint32_t(qp[off_o + 1]) & 0xFu) << 4);
                    const uint32_t b2 = (uint32_t(qp[off_e + 2]) & 0xFu) | ((uint32_t(qp[off_o + 2]) & 0xFu) << 4);
                    const uint32_t b3 = (uint32_t(qp[off_e + 3]) & 0xFu) | ((uint32_t(qp[off_o + 3]) & 0xFu) << 4);
                    out_p[p] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
        }
    }
}

} // namespace

void imma_pack_u4_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                       int row_begin, int row_end) {
    static constexpr float kClip[3] = {1.0f, 0.82f, 0.70f};
    imma_pack_u4_rows_grid(src_f32, dst_buf, n_in, n_out, row_begin, row_end, kClip);
}

namespace {

inline uint16_t u3_f32_to_fp16_u16(float f) noexcept {
    if (!(f > 0.0f)) return 0u;
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, 4);
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp > 142u) return 0x7bffu; // clamp to max finite FP16 (65504.0)
    if (exp <= 102u) return 0u;
    if (exp < 113u) {
        const uint32_t shift = 113u - exp;
        const uint32_t sig = (0x800000u | mant);
        const uint32_t half_ulp = 1u << (shift + 12u);
        uint32_t sub = (sig + half_ulp - 1u + ((sig >> (shift + 13u)) & 1u)) >> (shift + 13u);
        return uint16_t(sub);
    }
    const uint32_t hexp = exp - 112u;
    const uint32_t r = mant + 0xfffu + ((mant >> 13) & 1u);
    if (r >= 0x800000u) {
        return (hexp + 1u >= 31u) ? uint16_t(0x7bffu) : uint16_t((hexp + 1u) << 10);
    }
    return uint16_t((hexp << 10) | (r >> 13));
}

inline float u4_fp16_u16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03ffu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

} // namespace

void imma_pack_u4_rows_fine(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                            int row_begin, int row_end) {
    static constexpr float kClipFine[5] = {1.0f, 0.90f, 0.82f, 0.74f, 0.66f};
    imma_pack_u4_rows_grid(src_f32, dst_buf, n_in, n_out, row_begin, row_end, kClipFine);
}

void imma_pack_u4_smooth_matrix(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out) {
    if (!src_f32 || !dst_buf || !imma_u4_eligible_shape(n_in, n_out)) return;
    std::vector<float> col_max(size_t(n_in), 0.0f);
    for (int r = 0; r < n_out; ++r) {
        const float* rp = src_f32 + size_t(r) * size_t(n_in);
        for (int c = 0; c < n_in; ++c) {
            const float av = std::fabs(rp[c]);
            if (av > col_max[size_t(c)]) col_max[size_t(c)] = av;
        }
    }
    double sum_max = 0.0;
    int nz = 0;
    for (int c = 0; c < n_in; ++c) {
        if (col_max[size_t(c)] > 0.0f) {
            sum_max += double(col_max[size_t(c)]);
            ++nz;
        }
    }
    const float mean_max = (nz > 0) ? float(sum_max / double(nz)) : 1.0f;

    auto* smooth_fp16 = reinterpret_cast<uint16_t*>(dst_buf + imma_u4_smooth_off(n_in, n_out));
    std::vector<float> inv_s(size_t(n_in), 1.0f);
    for (int c = 0; c < n_in; ++c) {
        float sc = 1.0f;
        if (col_max[size_t(c)] > 0.0f && mean_max > 0.0f) {
            sc = std::sqrt(col_max[size_t(c)] / mean_max);
            if (sc < 0.25f) sc = 0.25f;
            if (sc > 4.0f) sc = 4.0f;
        }
        const uint16_t h = u3_f32_to_fp16_u16(sc);
        smooth_fp16[size_t(c)] = h;
        const float exact_s = u4_fp16_u16_to_f32(h);
        inv_s[size_t(c)] = (exact_s > 0.0f) ? (1.0f / exact_s) : 1.0f;
    }

    std::vector<float> scaled(size_t(n_out) * size_t(n_in));
    for (int r = 0; r < n_out; ++r) {
        const float* rp = src_f32 + size_t(r) * size_t(n_in);
        float* dp = scaled.data() + size_t(r) * size_t(n_in);
        for (int c = 0; c < n_in; ++c) dp[c] = rp[c] * inv_s[size_t(c)];
    }
    imma_pack_u4_rows_fine(scaled.data(), dst_buf, n_in, n_out, 0, n_out);
}

namespace {

inline float u3_fp16_u16_to_f32(uint16_t h) noexcept {
    const uint32_t s = (uint32_t(h) >> 15) & 1u;
    uint32_t e = (uint32_t(h) >> 10) & 31u;
    uint32_t m = uint32_t(h) & 1023u;
    uint32_t out = 0u;
    if (e == 0u) {
        if (m == 0u) {
            out = s << 31;
        } else {
            e = 1u;
            while ((m & 1024u) == 0u) { m <<= 1; --e; }
            m &= 1023u;
            out = (s << 31) | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        out = (s << 31) | (255u << 23) | (m << 13);
    } else {
        out = (s << 31) | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

// Quantize 256 contiguous floats into 8 symmetric odd levels (2u - 7)*sc (u in 0..7),
// returning packed uint32_t meta = fp16_scale | (wsum_u3 << 16) and packing 256 codes into 6 x uint4.
inline uint32_t u3_quantize_pack_group256(const float* src, uint4 out_u4[6]) noexcept {
    float amax = 0.0f, s2 = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
        s2 += a * a;
    }
    uint8_t u[256];
    uint16_t sc_h = 0u;
    uint32_t wsum = 0u;
    if (amax > 1e-12f) {
        const float rms = std::sqrt(s2 * (1.0f / 256.0f));
        float sc = std::min(amax, 2.75f * rms) * (1.0f / 7.0f);
        if (sc > 1e-12f) {
            const float inv = 0.5f / sc;
            float num = 0.0f, den = 0.0f;
            for (int i = 0; i < 256; ++i) {
                int q = int(std::floor(src[i] * inv + 4.0f));
                if (q < 0) q = 0;
                else if (q > 7) q = 7;
                const float qf = float(2 * q - 7);
                num += src[i] * qf;
                den += qf * qf;
            }
            if (den > 0.0f && num > 0.0f) sc = num / den;
        }
        sc_h = u3_f32_to_fp16_u16(sc);
        const float sc_exact = u3_fp16_u16_to_f32(sc_h);
        if (sc_exact > 1e-12f) {
            const float inv2 = 0.5f / sc_exact;
            for (int i = 0; i < 256; ++i) {
                int q = int(std::floor(src[i] * inv2 + 4.0f));
                if (q < 0) q = 0;
                else if (q > 7) q = 7;
                u[i] = uint8_t(q);
                wsum += uint32_t(q);
            }
        } else {
            sc_h = 0u;
            std::memset(u, 3, 256);
            wsum = 256u * 3u;
        }
    } else {
        std::memset(u, 3, 256);
        wsum = 256u * 3u;
    }

    auto pack_chunk32 = [](const uint8_t* p, uint32_t& w0, uint32_t& w1, uint32_t& w2) {
        w0 = 0u; w1 = 0u; w2 = 0u;
        for (int b = 0; b < 4; ++b) {
            const uint32_t u0 = p[0 * 4 + b], u1 = p[1 * 4 + b], u2 = p[2 * 4 + b], u3 = p[3 * 4 + b];
            const uint32_t u4 = p[4 * 4 + b], u5 = p[5 * 4 + b], u6 = p[6 * 4 + b], u7 = p[7 * 4 + b];
            const uint32_t b0 = u0 | (u1 << 3) | ((u2 & 3u) << 6);
            const uint32_t b1 = (u2 >> 2) | (u3 << 1) | (u4 << 4) | ((u5 & 1u) << 7);
            const uint32_t b2 = (u5 >> 1) | (u6 << 2) | (u7 << 5);
            w0 |= (b0 << (8 * b));
            w1 |= (b1 << (8 * b));
            w2 |= (b2 << (8 * b));
        }
    };

    for (int half128 = 0; half128 < 2; ++half128) {
        uint32_t w[12];
        for (int c = 0; c < 4; ++c) {
            pack_chunk32(u + half128 * 128 + c * 32, w[c * 3 + 0], w[c * 3 + 1], w[c * 3 + 2]);
        }
        out_u4[half128 * 3 + 0] = make_uint4(w[0], w[1], w[2], w[3]);
        out_u4[half128 * 3 + 1] = make_uint4(w[4], w[5], w[6], w[7]);
        out_u4[half128 * 3 + 2] = make_uint4(w[8], w[9], w[10], w[11]);
    }
    return uint32_t(sc_h) | (wsum << 16);
}

} // namespace

void imma_pack_u3_dense_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                             int row_begin, int row_end) {
    if (!src_f32 || !dst_buf || n_in != 2048 || !imma_u3_eligible_shape(n_in, n_out)) return;
    if (row_begin < 0) row_begin = 0;
    if (row_end > n_out) row_end = n_out;
    if (row_begin >= row_end) return;

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_buf);
    uint2* dst_meta = reinterpret_cast<uint2*>(dst_buf + imma_u3_meta_off(n_in, n_out));

    for (int row = row_begin; row < row_end; ++row) {
        const float* row_f = src_f32 + size_t(row - row_begin) * size_t(n_in);
        const int b64 = row >> 6;
        const int r = row & 63;
        for (int k4 = 0; k4 < 4; ++k4) {
            const int tid = (r << 2) | k4;
            uint4 g0[6], g1[6];
            const uint32_t m0 = u3_quantize_pack_group256(row_f + size_t(k4) * 256u, g0);
            const uint32_t m1 = u3_quantize_pack_group256(row_f + size_t(4 + k4) * 256u, g1);
            const size_t base = size_t(b64) * 12u * 256u + size_t(tid);
            for (int s = 0; s < 6; ++s) {
                dst_u4[base + size_t(s) * 256u] = g0[s];
                dst_u4[base + size_t(6 + s) * 256u] = g1[s];
            }
            dst_meta[size_t(b64) * 256u + size_t(tid)] = make_uint2(m0, m1);
        }
    }
}

void imma_pack_u3_moe_gu_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                              int row_begin, int row_end) {
    if (!src_f32 || !dst_buf || n_in != 2048 || !imma_u3_eligible_shape(n_in, n_out)) return;
    if (row_begin < 0) row_begin = 0;
    if (row_end > n_out) row_end = n_out;
    if (row_begin >= row_end) return;

    // Wave N3 (Bomb 1): 128-bit uint4 coalesced streaming layout (6x uint4 LDGs vs 24x scalar uint32 LDGs, 0 byte change!)
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_buf);
    uint32_t* dst_meta = reinterpret_cast<uint32_t*>(dst_buf + imma_u3_meta_off(n_in, n_out));

    for (int row = row_begin; row < row_end; ++row) {
        const float* row_f = src_f32 + size_t(row - row_begin) * size_t(n_in);
        const int b32 = row >> 5;
        const int r = row & 31;
        for (int half = 0; half < 2; ++half) {
            for (int k4 = 0; k4 < 4; ++k4) {
                const int l128 = (r << 2) | k4;
                const int tid = (half << 7) | l128;
                const int gidx = (half << 2) | k4;
                uint4 g[6];
                const uint32_t m = u3_quantize_pack_group256(row_f + size_t(gidx) * 256u, g);
                const size_t base = size_t(b32) * 12u * 128u + size_t(half * 6) * 128u + size_t(l128);
                for (int s = 0; s < 6; ++s) {
                    dst_u4[base + size_t(s) * 128u] = g[s];
                }
                dst_meta[size_t(b32) * 256u + size_t(tid)] = m;
            }
        }
    }
}

void imma_pack_u3_moe_down_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                                int row_begin, int row_end) {
    if (!src_f32 || !dst_buf || n_in != 512 || !imma_u3_eligible_shape(n_in, n_out)) return;
    if (row_begin < 0) row_begin = 0;
    if (row_end > n_out) row_end = n_out;
    if (row_begin >= row_end) return;

    // Wave N3 (Bomb 1): 128-bit uint4 coalesced streaming layout (6x uint4 LDGs vs 24x scalar uint32 LDGs, 0 byte change!)
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_buf);
    uint32_t* dst_meta = reinterpret_cast<uint32_t*>(dst_buf + imma_u3_meta_off(n_in, n_out));

    for (int row = row_begin; row < row_end; ++row) {
        const float* row_f = src_f32 + size_t(row - row_begin) * size_t(n_in);
        const int b64 = row >> 6;
        const int r = row & 63;
        for (int k2 = 0; k2 < 2; ++k2) {
            const int l128 = (r << 1) | k2;
            uint4 g[6];
            const uint32_t m = u3_quantize_pack_group256(row_f + size_t(k2) * 256u, g);
            const size_t base = size_t(b64) * 6u * 128u + size_t(l128);
            for (int s = 0; s < 6; ++s) {
                dst_u4[base + size_t(s) * 128u] = g[s];
            }
            dst_meta[size_t(b64) * 128u + size_t(l128)] = m;
        }
    }
}

void imma_register_u4_experts(const ImmaU4ExpertLayer& info) {
    u4_expert_registry().insert(info);
}

const ImmaU4ExpertLayer* imma_lookup_u4_experts(const void* engine_key, int il) noexcept {
    return u4_expert_registry().find(engine_key, il);
}

void imma_clear_u4_experts(const void* engine_key) {
    u4_expert_registry().clear_engine(engine_key);
}

static uint8_t* imma_gdn_scale_cx_scratch(int dev, cudaStream_t st) noexcept;

static inline bool imma_musa_u3_lmhead_r8_32row_enabled() noexcept;
static inline bool imma_musa_u3_lmhead_r8_16row_enabled() noexcept;

void imma_register_u4_dense(const ImmaU4DenseMeta& meta) {
    {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            (void)imma_gdn_scale_cx_scratch(dev, nullptr);
            (void)imma_moe_h_preq_scratch(dev, nullptr);
            if (meta.is_u3 && (imma_musa_u3_lmhead_r8_32row_enabled() || imma_musa_u3_lmhead_r8_16row_enabled())) {
                (void)imma_u3_r8_16row_scratch(dev, nullptr);
            }
        }
    }
    u4_dense_registry().insert(meta);
}

void imma_release_u4_scratch(int dev) noexcept {
    if (dev < 0 || dev >= 8) return;
    int prev_dev = 0;
    const bool got = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (got && prev_dev != dev) (void)cudaSetDevice(dev);
    auto release_one = [](void*& ptr) noexcept {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    };
    release_one(g_moe_h_preq_buf[dev]);
    release_one(g_gdn_scale_cx_buf[dev]);
    release_one(g_u3_r8_16row_buf[dev]);
    (void)cudaGetLastError();
    if (got && prev_dev != dev) (void)cudaSetDevice(prev_dev);
}

const ImmaU4DenseMeta* imma_lookup_u4_dense(const void* ptr) noexcept {
    return u4_dense_registry().find(ptr);
}

void imma_clear_u4_dense_range(const void* base, size_t bytes) {
    u4_dense_registry().clear_range(base, bytes);
}

size_t imma_u4_x_per256_bytes(int n_in, int rows) noexcept {
    if (n_in <= 0 || rows <= 0 || (n_in % kImmaU4GroupK) != 0) return 0;
    const size_t a = make_u4_x_tiled_layout(n_in, rows).total_bytes;
    const size_t b = make_u4_x_row_layout(n_in, rows).total_bytes;
    return a > b ? a : b;
}

static inline int imma_musa_u4_direct_m4_min() noexcept {
    static const int min_n = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_U4_DIRECT_M4_MIN");
        if (!v || !*v) return 4096;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 4096;
        if (parsed < 64) return 64;
        if (parsed > 131072) return 131072;
        return int(parsed);
    }();
    return min_n;
}

static inline int imma_musa_u4_direct_m2_min() noexcept {
    static const int min_n = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_DENSE_M2_MIN_N");
        if (!v || !*v) return 2048;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 2048;
        if (parsed < 32) return 32;
        if (parsed > 131072) return 131072;
        return int(parsed);
    }();
    return min_n;
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_128cta_rN_kernel(const uint4* __restrict__ w_u4,
                                      const float* __restrict__ w_scales,
                                      const uint32_t* __restrict__ w_sums,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ y,
                                      int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub = b16 & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][64];
    } sm;

    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    const int n_passes = k_u32 / kStride;
    constexpr int k_p = kStride >> 5; // 8 for R=2, 4 for R=4, 2 for R=8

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

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub * 64 + lane64) + size_t(k_sub) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;

    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[0 * kStride], acc0); acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
        acc1 = __dp4a(lo, xp0[1 * kStride], acc1); acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
        if constexpr (R >= 4) {
            acc2 = __dp4a(lo, xp0[2 * kStride], acc2); acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
            acc3 = __dp4a(lo, xp0[3 * kStride], acc3); acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
        }
        if constexpr (R == 8) {
            acc4 = __dp4a(lo, xp0[4 * kStride], acc4); acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
            acc5 = __dp4a(lo, xp0[5 * kStride], acc5); acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
            acc6 = __dp4a(lo, xp0[6 * kStride], acc6); acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
            acc7 = __dp4a(lo, xp0[7 * kStride], acc7); acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
        }
    };

    uint4 wv = (k_sub < k_p) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        if (k_sub < k_p) {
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
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp0 + 0);
                dp_u4_w(wv.y, xp0 + 8);
                dp_u4_w(wv.z, xp0 + 16);
                dp_u4_w(wv.w, xp0 + 24);
                wv = wv_nxt;
            }
        }
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // Retire K-loop sm.sx reads before reusing sm.sx[512] as 0-byte 4-lane reduction scratch.
    __syncthreads();
    u4_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R >= 4) u4_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    if constexpr (R == 8) {
        u4_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        u4_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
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
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                         + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

// Wave CDM-8C: 256-CTA (2 CTA/MP on S80, 8 rows/CTA, 100% thread utilization on R=2/4/8, ONLY 2 accumulators -> <=32 VGPR, 0 B LMEM, 2048 B SMEM)!
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_rN_kernel(const uint4* __restrict__ w_u4,
                                      const float* __restrict__ w_scales,
                                      const uint32_t* __restrict__ w_sums,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ y,
                                      int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5; // 0..7
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;

    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int k_p = kStride >> 5; // 8 for R=2, 4 for R=4, 2 for R=8
    const int n_passes = k_u32 / kStride;
    const int r_grp = k_sub / k_p;        // 0 (R=2), 0..1 (R=4), 0..3 (R=8)
    const int kt = k_sub & (k_p - 1);     // 0..7 (R=2), 0..3 (R=4), 0..1 (R=8)
    const int r_base = r_grp * 2;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][k_p * 8];
    } sm;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = x_u32[off];
            sm.sx[256 + tid] = (1 < rows) ? x_u32[size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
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

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    const uint32_t* const xp0 = sm.sx + r_base * kStride + kt * 32 + k4;
    const uint32_t* const xp1 = xp0 + kStride;

    auto dp_u4_w = [&](uint32_t ww, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        dp_u4_w(wv.x, 0);
        dp_u4_w(wv.y, 8);
        dp_u4_w(wv.z, 16);
        dp_u4_w(wv.w, 24);
        wv = wv_nxt;
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // Retire K-loop sm.sx reads before reusing sm.sx[512] as 0-byte 4-lane reduction scratch.
    __syncthreads();
    u4_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sm.sr_a[r_base + 0][rslot] = acc0;
        sm.sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sm.sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

// Wave X4-A + Wave X7-C: 256-CTA 0-shfl Per-Head 128-element U4 GEMV (R=2/4/8, 2,192 B <= 2,500 B SMEM, 0 B LMEM).
// Preloads per-pass h_scale/h_bias into s_hsc[16]/s_hbi[16] inside load_chunk (+0 barriers!) and parks epilogue
// scalars in s_ep[4], cutting K-loop live 64-bit pointers & branches -> <=48 VGPR (V=61/67/67 -> <=48), 0-ULP!
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_perhead128_256cta_rN_kernel(const uint4* __restrict__ w_u4,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ x_u32,
                                        const float* __restrict__ h_scale,
                                        const int32_t* __restrict__ h_bias,
                                        float* __restrict__ y,
                                        int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k_sub = tid >> 5; // 0..7

    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int k_p = kStride >> 5; // 8 for R=2, 4 for R=4, 2 for R=8 (R * k_p == 16 always)
    const int r_grp = k_sub / k_p;    // 0 (R=2), 0..1 (R=4), 0..3 (R=8)
    const int kt = k_sub & (k_p - 1); // 0..7 (R=2), 0..3 (R=4), 0..1 (R=8)
    const int r_base = r_grp * 2;

    __shared__ union {
        uint32_t sx[512];
        float sr_f[R][k_p * 8];
    } sm;
    __shared__ float s_hsc[16];
    __shared__ int32_t s_hbi[16];
    __shared__ int32_t s_ep[4];
    static_assert(sizeof(sm) + sizeof(s_hsc) + sizeof(s_hbi) + sizeof(s_ep) == 2192u,
                  "PerHead128 256cta rN raw SMEM must stay <= 2,192 B (<< 2,500 B)");

    if (tid == 0) {
        s_ep[0] = b8;
        s_ep[1] = logical_n_out;
        s_ep[2] = rows;
        s_ep[3] = n_in;
    }

    auto load_chunk = [&](int p) {
        const int cur_rows = (p == 0) ? rows : int(s_ep[2]);
        const int cur_nin  = (p == 0) ? n_in : int(s_ep[3]);
        const int ku32_c = cur_nin >> 2;
        const int k128_c = cur_nin >> 7;
        const int ltid = int(threadIdx.x);
        if constexpr (R == 2) {
            const int off = p * 256 + ltid;
            sm.sx[ltid]       = x_u32[off];
            sm.sx[256 + ltid] = (1 < cur_rows) ? x_u32[size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = ltid >> 7;
            const int wi = ltid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < cur_rows)     ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < cur_rows) ? x_u32[size_t(ri + 2) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else {
            const int ri = ltid >> 6;
            const int wi = ltid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < cur_rows)     ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < cur_rows) ? x_u32[size_t(ri + 4) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
        }
        if (ltid < 16) {
            const int ri = ltid / k_p;
            const int kt_i = ltid & (k_p - 1);
            const int rows = cur_rows;
            if (ri < rows) {
                const size_t h_idx = size_t(ri) * size_t(k128_c) + size_t(p * k_p + kt_i);
                s_hsc[ltid] = h_scale[h_idx];
                s_hbi[ltid] = h_bias[h_idx];
            } else {
                s_hsc[ltid] = 0.0f;
                s_hbi[ltid] = 0;
            }
        }
    };

    load_chunk(0);
    __syncthreads();

    // Wave X9-A: Recompute epilogue indices + read rows/n_in from s_ep[2..3] + 3x mid-block memory
    // barriers + drop loop "+R"(p) & multi-operand "+R" (55/57/58V -> <=48V 3-Wave, 0-ULP!).
    const int k_nin = s_ep[3];
    const int n_passes = (k_nin >> 2) / kStride;
    const uint4* wp = w_u4 + size_t(b8 >> 3) * size_t(k_nin >> 7) * 256u +
                      size_t((b8 & 7) * 32 + (tid & 31)) + size_t(kt) * 256u;
    float facc0 = 0.0f, facc1 = 0.0f;
    const int xp0_off = r_base * kStride + kt * 32 + (tid & 3);
    const int s_i0 = r_base * k_p + kt;

#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        const uint4 wv = wp[0];
        wp += size_t(k_p) * 256u;
        unsigned int dot0 = 0u, dot1 = 0u, wsu_g = 0u;
        auto dp_u4_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            wsu_g = __dp4a(lo, 0x01010101u, wsu_g);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            dot0 = __dp4a(lo, sm.sx[xp0_off + off], dot0);           dot0 = __dp4a(hi, sm.sx[xp0_off + off + 4], dot0);
            dot1 = __dp4a(lo, sm.sx[xp0_off + kStride + off], dot1); dot1 = __dp4a(hi, sm.sx[xp0_off + kStride + off + 4], dot1);
        };
        dp_u4_w(wv.x, 0);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.y, 8);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.z, 16);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.w, 24);

        const uint32_t wsu7 = wsu_g << 7;
        const bool is_k4_0 = ((int(threadIdx.x) & 3) == 0);
        const int32_t c0 = int32_t(dot0 - wsu7) + (is_k4_0 ? s_hbi[s_i0] : 0);
        facc0 = fmaf(float(c0), s_hsc[s_i0], facc0);
        const int32_t c1 = int32_t(dot1 - wsu7) + (is_k4_0 ? s_hbi[s_i0 + k_p] : 0);
        facc1 = fmaf(float(c1), s_hsc[s_i0 + k_p], facc1);

        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // Convergent WAR guard: retire K-loop sm.sx reads before 0-shfl 4-lane float reduction in sm.sx[0..511].
    __syncthreads();
    const int etid = int(threadIdx.x);
    const int e_k4 = etid & 3;
    float* sf = reinterpret_cast<float*>(sm.sx);
    sf[etid] = facc0;
    sf[256 + etid] = facc1;
    __syncthreads();
    if (e_k4 == 0) {
        facc0 = (sf[etid] + sf[etid + 1]) + (sf[etid + 2] + sf[etid + 3]);
        facc1 = (sf[256 + etid] + sf[256 + etid + 1]) + (sf[256 + etid + 2] + sf[256 + etid + 3]);
    }
    // Convergent WAR guard: retire sf reads before writing aliased sm.sr_f.
    __syncthreads();
    if (e_k4 == 0) {
        const int e_lane32 = etid & 31;
        const int e_ksub = etid >> 5;
        const int e_rbase = (e_ksub / k_p) * 2;
        const int e_kt = e_ksub & (k_p - 1);
        const int rslot = e_kt * 8 + (e_lane32 >> 2);
        sm.sr_f[e_rbase + 0][rslot] = facc0;
        sm.sr_f[e_rbase + 1][rslot] = facc1;
    }
    __syncthreads();
    if (etid < 8) {
        int e_b8 = s_ep[0];
        const int e_nout = s_ep[1];
        const int e_rows = s_ep[2];
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(e_b8) :: "memory");
#endif
        const int mr = e_b8 * 8 + etid;
        if (mr < e_nout) {
            const float ws = w_scales[mr] * out_scale;
            const size_t ldo = size_t(e_nout);
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < e_rows) {
                    float tot = 0.0f;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) tot += sm.sr_f[ri][k * 8 + etid];
                    y[size_t(ri) * ldo + size_t(mr)] = tot * ws;
                }
            }
        }
    }
}

// Wave CDM-10A-1/3B: 256-CTA 2-pass streaming inline FP32/MulSig(4096) -> Compact-U8 U4 GEMV (R=2).
// Eliminates 30x fast_quant_compact_u8(4096) + 10x imma_quant_compact_mulsig_4096 (grid=2) drains.
// Strictly 0-ULP bit-identical to prequant 256-CTA; raw SMEM = 2,112 B (ELF ~2,644 B <= 3,072 B),
// zero local arrays (<= 48 VGPR), zero atomics.
template <bool WITH_MULSIG>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_inline_quant_256cta_r2_kernel(const uint4* __restrict__ w_u4,
                                          const float* __restrict__ w_scales,
                                          const uint32_t* __restrict__ w_sums,
                                          const float* __restrict__ x_or_att,
                                          const float* __restrict__ qg,
                                          float* __restrict__ y,
                                          int logical_n_out, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int kt = tid >> 5; // 0..7
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[2][64];
    } sm;
    __shared__ union {
        float wmax[16];     // [0..7] row0, [8..15] row1
        uint32_t wsum[16];  // [0..7] row0, [8..15] row1
    } s_meta;
    static_assert(sizeof(sm) + sizeof(s_meta) == 2112u,
                  "inline_quant_256cta_r2 raw SMEM must stay <= 2,112 B for mp_21 3 KiB cliff");

    auto fetch_f4 = [&](int row, int u) -> float4 {
        const float4 av = reinterpret_cast<const float4*>(x_or_att + size_t(row) * 4096u)[u];
        if constexpr (!WITH_MULSIG) {
            return av;
        } else {
            const int head = u >> 6;
            const int lane64 = u & 63;
            const float4 gv = reinterpret_cast<const float4*>(
                qg + size_t(row) * 8192u + size_t(head) * 512u + 256u)[lane64];
            auto sig = [](float v) -> float { return 1.0f / (1.0f + __expf(-v)); };
            return make_float4(av.x * sig(gv.x), av.y * sig(gv.y), av.z * sig(gv.z), av.w * sig(gv.w));
        }
    };

    float am0 = 0.0f, am1 = 0.0f;
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        const int u = p * 256 + tid;
        const float4 v0 = fetch_f4(0, u);
        am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
        const float4 v1 = fetch_f4(1, u);
        am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, off));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, off));
    }
    if ((tid & 31) == 0) {
        s_meta.wmax[tid >> 5] = am0;
        s_meta.wmax[8 + (tid >> 5)] = am1;
    }
    __syncthreads();
    const float rmax0 = fmaxf(fmaxf(fmaxf(s_meta.wmax[0], s_meta.wmax[1]), fmaxf(s_meta.wmax[2], s_meta.wmax[3])),
                              fmaxf(fmaxf(s_meta.wmax[4], s_meta.wmax[5]), fmaxf(s_meta.wmax[6], s_meta.wmax[7])));
    const float rmax1 = fmaxf(fmaxf(fmaxf(s_meta.wmax[8], s_meta.wmax[9]), fmaxf(s_meta.wmax[10], s_meta.wmax[11])),
                              fmaxf(fmaxf(s_meta.wmax[12], s_meta.wmax[13]), fmaxf(s_meta.wmax[14], s_meta.wmax[15])));
    const float xsc0 = (rmax0 > 0.0f) ? (rmax0 * (1.0f / 127.0f)) : 0.0f;
    const float inv0 = (rmax0 > 0.0f) ? (127.0f / rmax0) : 0.0f;
    const float xsc1 = (rmax1 > 0.0f) ? (rmax1 * (1.0f / 127.0f)) : 0.0f;
    const float inv1 = (rmax1 > 0.0f) ? (127.0f / rmax1) : 0.0f;

    uint32_t lsum0 = 0u, lsum1 = 0u;
    auto load_chunk = [&](int p) {
        const int u = p * 256 + tid;
        if (inv0 > 0.0f) {
            sm.sx[tid] = u4_pack4_u8(fetch_f4(0, u), inv0, lsum0);
        } else {
            sm.sx[tid] = 0x80808080u;
            lsum0 += 4u * 128u;
        }
        if (inv1 > 0.0f) {
            sm.sx[256 + tid] = u4_pack4_u8(fetch_f4(1, u), inv1, lsum1);
        } else {
            sm.sx[256 + tid] = 0x80808080u;
            lsum1 += 4u * 128u;
        }
    };

    load_chunk(0);
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    const uint32_t* const xp0 = sm.sx + kt * 32 + k4;
    const uint32_t* const xp1 = xp0 + 256;

    auto dp_u4_w = [&](uint32_t ww, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < 4) {
            wp += 8u * 256u;
            wv_nxt = wp[0];
        }
        dp_u4_w(wv.x, 0);
        dp_u4_w(wv.y, 8);
        dp_u4_w(wv.z, 16);
        dp_u4_w(wv.w, 24);
        wv = wv_nxt;
        if (p + 1 < 4) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, off);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, off);
    }
    if ((tid & 31) == 0) {
        s_meta.wsum[tid >> 5] = lsum0;
        s_meta.wsum[8 + (tid >> 5)] = lsum1;
    }

    __syncthreads();
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = 4096u << 10;
            const size_t ldo = size_t(logical_n_out);
            const uint32_t xsu0 = ((s_meta.wsum[0] + s_meta.wsum[1]) + (s_meta.wsum[2] + s_meta.wsum[3])) +
                                  ((s_meta.wsum[4] + s_meta.wsum[5]) + (s_meta.wsum[6] + s_meta.wsum[7]));
            const uint32_t xsu1 = ((s_meta.wsum[8] + s_meta.wsum[9]) + (s_meta.wsum[10] + s_meta.wsum[11])) +
                                  ((s_meta.wsum[12] + s_meta.wsum[13]) + (s_meta.wsum[14] + s_meta.wsum[15]));
            uint32_t dot0 = 0u, dot1 = 0u;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dot0 += sm.sr_a[0][k * 8 + tid];
                dot1 += sm.sr_a[1][k * 8 + tid];
            }
            const int32_t sd0 = int32_t(dot0 - (wsu << 7) - (xsu0 << 3) + bias);
            const int32_t sd1 = int32_t(dot1 - (wsu << 7) - (xsu1 << 3) + bias);
            y[size_t(mr)] = float(sd0) * (ws * xsc0);
            y[ldo + size_t(mr)] = float(sd1) * (ws * xsc1);
        }
    }
}

bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X& px, float* y,
                                     void* stream, float out_scale) {
    if (!w.base || w.asym_group != 0 || w.smooth_off != 0u || w.is_u3) return false;
    if (!px.x_u32 || !px.h_scale || !px.h_bias || !y || !stream) return false;
    if (px.n_in != w.n_in || (w.n_in != 2048 && w.n_in != 4096) || px.rows < 1 || px.rows > 8) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out || n_pad < 1024 || n_pad > 4096) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned blocks8 = unsigned(n_pad >> 3);
    if (px.rows <= 2) {
        imma_u4_c64_perhead128_256cta_rN_kernel<2><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    } else if (px.rows <= 4) {
        imma_u4_c64_perhead128_256cta_rN_kernel<4><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    } else {
        imma_u4_c64_perhead128_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    }
    return true;
}

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float out_scale) {
    if (!w.base || w.asym_group != 0 || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !y || !stream) return false;
    if (cx.n_in != w.n_in || cx.rows < 1 || cx.rows > 32) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    // Wave I: Zero-LUT U3_g256 dense decode (lm_head 505.9 us @ 392.6 GB/s, wqkv_gate fallback, rows 1..32).
    if (w.is_u3) {
        if (w.n_in != 2048 || !imma_u3_eligible_shape(w.n_in, n_pad)) return false;
        const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
        const int blocks = n_pad / 64;
        if (cx.rows == 1) {
            imma_u3_g256_dense_r1_prequant_kernel<<<unsigned(blocks), 256, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, out_scale);
        } else if (cx.rows == 2) {
            imma_u3_g256_dense_rN_prequant_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
        } else {
            imma_u3_g256_dense_rN_prequant_kernel<4><<<dim3(unsigned(blocks), unsigned((cx.rows + 3) / 4)), 256, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
        }
        return true;
    }

    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);

    static const bool dense_256cta_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DENSE_256CTA");
        return !(v && v[0] == '0');
    }();
    if (dense_256cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 && n_pad <= 4096 &&
        ((w.n_in & 1023) == 0)) {
        const unsigned blocks8 = unsigned(n_pad >> 3);
        if (cx.rows <= 2) {
            imma_u4_c64_prequant_256cta_rN_kernel<2><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (cx.rows <= 4) {
            imma_u4_c64_prequant_256cta_rN_kernel<4><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else {
            imma_u4_c64_prequant_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
        return true;
    }
    static const bool dense_128cta_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DENSE_128CTA");
        return !(v && v[0] == '0');
    }();
    if (dense_128cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 && n_pad <= 4096 &&
        ((w.n_in & 1023) == 0)) {
        const unsigned blocks16 = unsigned(n_pad >> 4);
        if (cx.rows <= 2) {
            imma_u4_c64_prequant_128cta_rN_kernel<2><<<blocks16, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (cx.rows <= 4) {
            imma_u4_c64_prequant_128cta_rN_kernel<4><<<blocks16, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else {
            imma_u4_c64_prequant_128cta_rN_kernel<8><<<blocks16, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
        return true;
    }

    // Wave F2/F5.1/H3: For massive vocab projections (lm_head: n_pad >= 32768) at rows==1,
    // Native IMMA Tensor Core (3880x128T) hits 406.5 GB/s (99.7% of 407.75 GB/s S80 roof, 625.6 us)!
    // Smaller matrices at rows in {1, 2} use Full-Width 256T/128T Contig64 __dp4a + 4-lane shfl;
    // rows >= 3 uses Native IMMA Tensor Core.
    if (cx.rows == 1) {
        const bool use_sx = (w.n_in <= 4096);
        if (n_pad >= 32768 && use_sx) {
            imma_u4_c64_direct_decode_kernel<4, true, 1><<<n_pad / 64, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            return true;
        }
        if (n_pad >= 2048) {
            const int blocks = n_pad / 64;
            if (use_sx) {
                imma_u4_c64_fw_r1_kernel<256, true><<<blocks, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            } else {
                imma_u4_c64_fw_r1_kernel<256, false><<<blocks, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            }
        } else {
            const int blocks = n_pad / 32;
            if (use_sx) {
                imma_u4_c64_fw_r1_kernel<128, true><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            } else {
                imma_u4_c64_fw_r1_kernel<128, false><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            }
        }
        return true;
    }
    if (cx.rows == 2) {
        const bool use_sx = (w.n_in <= 4096);
        if (n_pad >= 2048) {
            const int blocks = n_pad / 64;
            if (use_sx) {
                imma_u4_c64_fw_rN_kernel<256, true, 2><<<blocks, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_fw_rN_kernel<256, false, 2><<<blocks, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        } else {
            const int blocks = n_pad / 32;
            if (use_sx) {
                imma_u4_c64_fw_rN_kernel<128, true, 2><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_fw_rN_kernel<128, false, 2><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        }
        return true;
    }

    const bool use_m4 = (n_pad >= imma_musa_u4_direct_m4_min()) && ((n_pad & 63) == 0);
    const bool use_m2 = !use_m4 && (n_pad >= imma_musa_u4_direct_m2_min()) && ((n_pad & 31) == 0);
    const int n8 = (cx.rows + 7) / 8;

    if (use_m4) {
        const int blocks = n_pad / 64;
        if (cx.rows == 1 && w.n_in <= 4096) {
            imma_u4_c64_direct_decode_kernel<4, true, 1><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (n8 == 1) {
            imma_u4_c64_direct_decode_kernel<4, false, 1><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (n8 == 2) {
            imma_u4_c64_direct_decode_kernel<4, false, 2><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (n8 == 3) {
            imma_u4_c64_direct_decode_kernel<4, false, 3><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else {
            imma_u4_c64_direct_decode_kernel<4, false, 4><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
    } else {
        if (use_m2) {
            const int blocks = n_pad / 32;
            if (cx.rows == 1 && w.n_in <= 4096) {
                imma_u4_c64_direct_decode_kernel<2, true, 1><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 1) {
                imma_u4_c64_direct_decode_kernel<2, false, 1><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 2) {
                imma_u4_c64_direct_decode_kernel<2, false, 2><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 3) {
                imma_u4_c64_direct_decode_kernel<2, false, 3><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_direct_decode_kernel<2, false, 4><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        } else {
            const int blocks = n_pad / 16;
            if (cx.rows == 1 && w.n_in <= 4096) {
                imma_u4_c64_direct_decode_kernel<1, true, 1><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 1) {
                imma_u4_c64_direct_decode_kernel<1, false, 1><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 2) {
                imma_u4_c64_direct_decode_kernel<1, false, 2><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 3) {
                imma_u4_c64_direct_decode_kernel<1, false, 3><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_direct_decode_kernel<1, false, 4><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        }
    }
    // Wave K (Road 1): Fused U3_g256 lm_head + per-CTA 64-row online softmax argmax + 1-CTA final Likeliest
    // (zero 1 MiB logits write, zero 1 MiB likeliest read, -1 64-CTA node on GPU1 tail!).
    // Currently supports rows == 1 directly (single-token decode); rows > 1 loops safely or falls back.
    return true;
}

// Wave L5 S80 hardware A/B (14196 MiB): 3880-CTA repeated inline FP32 quant in lm_head
// added +0.23 ms/tok vs 1-CTA imma_quant_compact_u8 + SLC broadcast (52.87/53.22 vs 53.50/53.76 tok/s).
// Keep opt-in (=1) for A/B reproduction while defaulting OFF for peak S80 throughput.
inline bool imma_musa_u3_lmhead_inline_quant_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_INLINE_QUANT");
        return v && v[0] == '1';
    }();
    return enabled;
}

// Wave N3 (X-Ray Mine A): Default ON (HERD_MUSA_U3_LMHEAD_R8_SPLIT4=0 to compare legacy 1-Cluster r8).
// Real S80 X-Ray proved 129-VGPR 1-Cluster r8 takes 4,744 us on B=8 (9.7x slower than BW!),
// whereas 2-Cluster r4 with grid.y=(rows+3)/4 runs ~1.1 ms (strictly 0-ULP bit-identical!).
// Wave CDM-9C1-v2: Single-pass 32-row/CTA Warp-Shuffle r8 U3 lm_head argmax (opt-in =1;
// S80 verified 0-ULP exact, 88 VGPR 1-Cluster -> slower than 64-VGPR 2-Cluster split4 by ~1.3ms).
static inline bool imma_musa_u3_lmhead_r8_32row_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_R8_32ROW");
        if (!v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U3_LMHEAD_R8_32ROW='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// Wave CDM-9C1: Single-pass 16-row/CTA r8 U3 lm_head argmax (opt-in =1; S80 verified slower than 32-row/split4).
static inline bool imma_musa_u3_lmhead_r8_16row_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_R8_16ROW");
        if (!v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_U3_LMHEAD_R8_16ROW='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

static inline bool imma_musa_u3_lmhead_r8_split4_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_R8_SPLIT4");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta& w, const float* x, int rows, void* out_likeliest,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale,
                           int logical_n_out_override) {
    if (!w.base || !w.is_u3 || !x || !out_likeliest || !scratch || !stream) return false;
    if (rows < 1 || rows > 8 || w.n_in != 2048 || w.n_out < 64) return false;
    if (logical_n_out_override < 0 || logical_n_out_override > w.n_out) return false;
    const int eff_n_out = (logical_n_out_override > 0) ? logical_n_out_override : w.n_out;
    if (eff_n_out < 1) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u3_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out) return false;

    const int blocks = (eff_n_out + 63) / 64;
    if (blocks < 1 || blocks * 64 > n_pad) return false;
    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(float));

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    // Wave L5: Inline FP32 -> U8 quantization inside U3 lm_head argmax for n_in <= 4096 && rows <= 4
    // (eliminates standalone imma_quant_compact_u8 kernel launch & CompactX DRAM roundtrip!).
    const bool use_inline_quant =
        imma_musa_u3_lmhead_inline_quant_enabled() && (w.n_in <= 4096) && (rows <= 4);

    float* d_bmax = nullptr;
    int32_t* d_bidx = nullptr;
    float* d_bsum = nullptr;

    auto* lm_out = static_cast<U3LikeliestOut*>(out_likeliest);

    if (use_inline_quant) {
        if (b_m + b_i + b_s > scratch_bytes) return false;
        auto* base = static_cast<uint8_t*>(scratch);
        d_bmax = reinterpret_cast<float*>(base);
        d_bidx = reinterpret_cast<int32_t*>(base + b_m);
        d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

        if (rows == 1) {
            imma_u3_g256_dense_r1_inline_f32_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(
                w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
        } else if (rows == 2) {
            imma_u3_g256_dense_rN_argmax_kernel<2, true><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
                w_u4, w_meta, x, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else {
            imma_u3_g256_dense_rN_argmax_kernel<4, true><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
                w_u4, w_meta, x, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        }
    } else {
        const size_t x_need = imma_compact_x_bytes(w.n_in, rows);
        if (x_need == 0 || x_need + b_m + b_i + b_s > scratch_bytes) return false;

        ImmaCompactX cx{};
        if (!imma_quant_compact_u8(x, nullptr, w.n_in, rows, scratch, x_need, stream, &cx)) return false;

        auto* base = static_cast<uint8_t*>(scratch) + x_need;
        d_bmax = reinterpret_cast<float*>(base);
        d_bidx = reinterpret_cast<int32_t*>(base + b_m);
        d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

        int final_blocks = blocks;
        if (rows == 1) {
            imma_u3_g256_dense_r1_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales,
                d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
        } else if (rows == 2) {
            imma_u3_g256_dense_rN_argmax_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
                w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else {
            bool launched_r8_fast = false;
            if (rows >= 5 && rows <= 8 && imma_musa_u3_lmhead_r8_32row_enabled()) {
                const int blocks32 = (eff_n_out + 31) / 32;
                const size_t bm32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
                const size_t bi32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(int32_t));
                const size_t bs32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
                uint8_t* r8_sb = nullptr;
                if (x_need + bm32 + bi32 + bs32 <= scratch_bytes) {
                    r8_sb = static_cast<uint8_t*>(scratch) + x_need;
                } else {
                    int dev_lm = 0;
                    if (bm32 + bi32 + bs32 <= kU3R8_16RowScratchBytes &&
                        cudaGetDevice(&dev_lm) == cudaSuccess) {
                        r8_sb = imma_u3_r8_16row_scratch(dev_lm, st);
                    }
                }
                if (r8_sb) {
                    d_bmax = reinterpret_cast<float*>(r8_sb);
                    d_bidx = reinterpret_cast<int32_t*>(r8_sb + bm32);
                    d_bsum = reinterpret_cast<float*>(r8_sb + bm32 + bi32);
                    imma_u3_g256_dense_r8_32row_argmax_kernel<<<dim3(unsigned(blocks32), 1u), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks32, eff_n_out, rows, out_scale);
                    final_blocks = blocks32;
                    launched_r8_fast = true;
                }
            }
            if (!launched_r8_fast && rows >= 5 && rows <= 8 && imma_musa_u3_lmhead_r8_16row_enabled()) {
                const int blocks16 = (eff_n_out + 15) / 16;
                const size_t bm16 = imma_u4_align16(size_t(rows) * size_t(blocks16) * sizeof(float));
                const size_t bi16 = imma_u4_align16(size_t(rows) * size_t(blocks16) * sizeof(int32_t));
                const size_t bs16 = imma_u4_align16(size_t(rows) * size_t(blocks16) * sizeof(float));
                int dev_lm = 0;
                uint8_t* r8_sb = (bm16 + bi16 + bs16 <= kU3R8_16RowScratchBytes &&
                                  cudaGetDevice(&dev_lm) == cudaSuccess)
                    ? imma_u3_r8_16row_scratch(dev_lm, st) : nullptr;
                if (r8_sb) {
                    d_bmax = reinterpret_cast<float*>(r8_sb);
                    d_bidx = reinterpret_cast<int32_t*>(r8_sb + bm16);
                    d_bsum = reinterpret_cast<float*>(r8_sb + bm16 + bi16);
                    imma_u3_g256_dense_r8_16row_argmax_kernel<<<dim3(unsigned(blocks16), 1u), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks16, eff_n_out, rows, out_scale);
                    final_blocks = blocks16;
                    launched_r8_fast = true;
                }
            }
            if (!launched_r8_fast) {
                if (rows <= 4 || imma_musa_u3_lmhead_r8_split4_enabled()) {
                    imma_u3_g256_dense_rN_argmax_kernel<4><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
                        w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                } else {
                    imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), unsigned((rows + 7) / 8)), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                }
            }
        }
        imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(
            d_bmax, d_bidx, d_bsum, final_blocks, eff_n_out, lm_out);
        return true;
    }
    imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(
        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, lm_out);
    return true;
}

bool imma_u3_lmhead_argmax_half_prequant(const ImmaU4DenseMeta& w_half, const ImmaCompactX& cx, int rows,
                                         int block_start, int num_blocks, int logical_n_out,
                                         U3SplitPartial* out_partial, void* scratch, size_t scratch_bytes,
                                         void* stream, float out_scale,
                                         U3SplitPartial* peer_partial,
                                         uint32_t* local_seq_tx,
                                         volatile uint32_t* peer_flag) {
    if (!w_half.base || !w_half.is_u3 || !cx.x_u32 || !cx.x_scales || !out_partial || !scratch || !stream) return false;
    if (rows < 1 || rows > 8 || w_half.n_in != 2048 || block_start < 0 || num_blocks < 1 || logical_n_out < 1) return false;
    const int n_pad = (w_half.n_out_padded > 0) ? w_half.n_out_padded : w_half.n_out;
    if (num_blocks * 64 > n_pad) return false;

    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(float));
    if (b_m + b_i + b_s > scratch_bytes) return false;

    auto* base = static_cast<uint8_t*>(scratch);
    float* d_bmax = reinterpret_cast<float*>(base);
    int32_t* d_bidx = reinterpret_cast<int32_t*>(base + b_m);
    float* d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

    const auto* wb = static_cast<const uint8_t*>(w_half.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w_half.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    if (rows == 1) {
        imma_u3_g256_dense_r1_argmax_range_kernel<<<unsigned(num_blocks), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, logical_n_out, out_scale);
    } else if (rows == 2) {
        imma_u3_g256_dense_rN_argmax_range_kernel<2><<<dim3(unsigned(num_blocks), 1u), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    } else {
        imma_u3_g256_dense_rN_argmax_range_kernel<4><<<dim3(unsigned(num_blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    }
    if (peer_partial && local_seq_tx && peer_flag) {
        imma_u3_argmax_partial_and_bar2_push_kernel<<<1u, 512, 0, st>>>(
            d_bmax, d_bidx, d_bsum, num_blocks, logical_n_out, rows,
            out_partial, peer_partial, local_seq_tx, peer_flag);
    } else {
        imma_u3_argmax_partial_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(
            d_bmax, d_bidx, d_bsum, num_blocks, logical_n_out, out_partial);
    }
    return true;
}

bool imma_u3_lmhead_argmax_half_merge_peer(const ImmaU4DenseMeta& w_full, const ImmaCompactX& cx, int rows,
                                           int block_start, int num_blocks, int logical_n_out,
                                           volatile uint32_t* my_flag, uint32_t* local_seq_rx,
                                           const U3SplitPartial* peer_partial, void* out_likeliest,
                                           void* scratch, size_t scratch_bytes, void* stream, float out_scale) {
    if (!w_full.base || !w_full.is_u3 || !cx.x_u32 || !cx.x_scales ||
        !my_flag || !local_seq_rx || !peer_partial || !out_likeliest || !scratch || !stream) return false;
    if (rows < 1 || rows > 8 || w_full.n_in != 2048 || block_start < 0 || num_blocks < 1 || logical_n_out < 1) return false;
    const int n_pad = (w_full.n_out_padded > 0) ? w_full.n_out_padded : w_full.n_out;
    if ((block_start + num_blocks) * 64 > n_pad) return false;

    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(float));
    if (b_m + b_i + b_s > scratch_bytes) return false;

    auto* base = static_cast<uint8_t*>(scratch);
    float* d_bmax = reinterpret_cast<float*>(base);
    int32_t* d_bidx = reinterpret_cast<int32_t*>(base + b_m);
    float* d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

    const auto* wb = static_cast<const uint8_t*>(w_full.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb) + size_t(block_start) * 12u * 256u;
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w_full.scales_off) + size_t(block_start) * 256u;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    if (rows == 1) {
        imma_u3_g256_dense_r1_argmax_range_kernel<<<unsigned(num_blocks), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, logical_n_out, out_scale);
    } else if (rows == 2) {
        imma_u3_g256_dense_rN_argmax_range_kernel<2><<<dim3(unsigned(num_blocks), 1u), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    } else {
        imma_u3_g256_dense_rN_argmax_range_kernel<4><<<dim3(unsigned(num_blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    }
    imma_u3_argmax_final_merge_peer_kernel<<<1u, 512u, 0, st>>>(
        d_bmax, d_bidx, d_bsum, num_blocks, logical_n_out, rows,
        my_flag, local_seq_rx, peer_partial, static_cast<U3LikeliestOut*>(out_likeliest));
    return true;
}

bool imma_u4_dense_decode(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void* stream,
                          void* x_scratch, size_t x_scratch_bytes, const void* xq, float out_scale) {
    if (!w.base || (!x && !xq) || !y || !stream || !x_scratch || rows < 1 || rows > 32) return false;
    if (w.asym_group != 0) {
        if (!x) return false;
        const ImmaGrAsymLayout lay = imma_gr_asym_layout(w.n_in, w.n_out, w.asym_group);
        const ImmaGrAsymDesc ad = imma_gr_asym_make_desc(w.base, lay, 1.0f);
        return imma_u4_asym_dense_decode(ad, x, y, rows, x_scratch, x_scratch_bytes, stream, out_scale);
    }
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad)) return false;

    const uint16_t* w_smooth =
        (w.smooth_off != 0u) ? reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(w.base) + w.smooth_off)
                             : nullptr;

    if (w.is_u3) {
        ImmaCompactX cx{};
        if (!imma_quant_compact_u8(x, xq, w.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx, w_smooth)) return false;
        return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);
    }

    // Wave F2: Inline 2 KiB K=512 FP32 quant for rows==1 (sh_down 512->2048 -> 1 launch instead of 2!).
    if (rows == 1 && !xq && x && w.smooth_off == 0u && w.n_in == 512 && n_pad >= 2048 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        imma_u4_c64_fw256_inline_q512_r1_kernel<<<n_pad / 64, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const uint4*>(wb),
            reinterpret_cast<const float*>(wb + w.scales_off),
            reinterpret_cast<const uint32_t*>(wb + w.wsums_off),
            x, y, w.n_out, out_scale);
        return true;
    }

    // Wave CDM-10B: 1-Launch 64-CTA x 128T Inline-Quant K=256 U4 Decode for half-width sh_down (rows in 1..4).
    if (rows >= 1 && rows <= 4 && !xq && x && w.smooth_off == 0u && w.n_in == 256 &&
        n_pad >= 1024 && (n_pad & 31) == 0 && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        auto st = static_cast<cudaStream_t>(stream);
        const unsigned blocks32 = unsigned(n_pad >> 5);
        if (rows == 1) {
            imma_u4_c64_fw128_inline_q256_rN_kernel<1><<<blocks32, 128, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw128_inline_q256_rN_kernel<2><<<blocks32, 128, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw128_inline_q256_rN_kernel<4><<<blocks32, 128, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        }
        return true;
    }

    // Wave CDM-10A-1: 256-CTA 2-pass streaming inline FP32(K=4096) U4 decode for rows==2 (b.wo).
    // Opt-in default-OFF ("0"): S80 A/B showed 256x redundant quant broadcast (-4.91% b2_288 / -4.95% b2_1280 vs 2-CTA prequant).
    // Strictly fail-closed on invalid HERD_MUSA_WO_256CTA_INLINE values (only unset, "0", or "1" allowed).
    static const bool wo_256cta_inline = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_WO_256CTA_INLINE");
        if (!v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_WO_256CTA_INLINE='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    if (wo_256cta_inline && rows == 2 && !xq && x && w.smooth_off == 0u && w.n_in == 4096 &&
        n_pad >= 1024 && n_pad <= 4096 && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        imma_u4_c64_inline_quant_256cta_r2_kernel<false><<<unsigned(n_pad >> 3), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const uint4*>(wb),
            reinterpret_cast<const float*>(wb + w.scales_off),
            reinterpret_cast<const uint32_t*>(wb + w.wsums_off),
            x, nullptr, y, w.n_out, out_scale);
        return true;
    }

    static const int wo_preq_min_rows = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_WO_PREQ_MIN_ROWS");
        if (!v || !*v) return 2;
        int m = std::atoi(v);
        return (m >= 1 && m <= 5) ? m : 2;
    }();
    // Wave H5/J1b: Inline FP32 (K=4096) 32x512T Split-K=2 U4 Decode for GDN ssm_out (rows in 1..4, 0 LMEM!).
    if (rows >= 1 && rows < wo_preq_min_rows && !xq && x && w.smooth_off == 0u && w.n_in == 4096 && n_pad >= 1024 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        auto st = static_cast<cudaStream_t>(stream);
        if (rows == 1) {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        } else {
            if (!imma_launch_u4_f32_4096_r4_sk4(w_u4, w_sc, w_su, x, y, n_pad, w.n_out, rows, out_scale, st)) {
                imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(
                    w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
            }
        }
        return true;
    }

    // Wave F3/F5.1/G3: Inline 4.5 KiB/row K=4096 Q8_1 -> SMEM sx[R*1024] for rows in {1, 2}
    // Wave G3 upgrades n_pad >= 1024 to 32x512T Split-K=2 (16,384 threads: 48.70 -> 36.98 us!).
    // (rows >= 3 uses 1x fast_quant + Native IMMA Tensor Core for higher ALU throughput!)
    if (rows >= 1 && rows <= 2 && xq && w.smooth_off == 0u && w.n_in == 4096 && n_pad >= 64 &&
        ((reinterpret_cast<uintptr_t>(xq) & 3u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        const auto* xb = static_cast<const block_q8_1*>(xq);
        auto st = static_cast<cudaStream_t>(stream);
        if (n_pad >= 1024) {
            if (rows == 1) {
                imma_u4_c64_fw512_sk2_inline_q81_4096_r1_kernel<<<n_pad / 64, 512, 0, st>>>(
                    w_u4, w_sc, w_su, xb, y, w.n_out, out_scale);
            } else {
                imma_u4_c64_fw512_sk2_inline_q81_4096_r2_kernel<<<n_pad / 64, 512, 0, st>>>(
                    w_u4, w_sc, w_su, xb, y, w.n_out, rows, out_scale);
            }
        } else if (rows == 1) {
            imma_u4_c64_fw256_inline_q81_4096_r1_kernel<<<n_pad / 64, 256, 0, st>>>(
                w_u4, w_sc, w_su, xb, y, w.n_out, out_scale);
        } else {
            imma_u4_c64_fw256_inline_q81_4096_rN_kernel<2><<<n_pad / 64, 256, 0, st>>>(
                w_u4, w_sc, w_su, xb, y, w.n_out, rows, out_scale);
        }
        return true;
    }

    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, xq, w.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx, w_smooth)) return false;
    return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);
}

// Wave CDM-7B + Wave CDM-10B: 1-CTA-per-row (256T) GDN Split-V inv_rms scale + CompactX U8 quantize
// (0 B LMEM, <=32 VGPR). Supports both full-width V_HEADS=32 (n_in=4096) & half-width V_HEADS=16 (n_in=2048).
template <bool APPLY_GATE = false, int V_HEADS = 32>
__global__ void __launch_bounds__(256, 4)
imma_quant_compact_gdn_scale_4096_kernel(const float* __restrict__ x_scaled,
                                         const float* __restrict__ ss,
                                         uint32_t* __restrict__ x_u32_out,
                                         float* __restrict__ x_scales,
                                         uint32_t* __restrict__ x_sums,
                                         float eps,
                                         const float* __restrict__ o_norm = nullptr,
                                         const float* __restrict__ z_base = nullptr,
                                         size_t z_row_stride = 0,
                                         bool output_sigmoid = false) {
    static_assert(V_HEADS == 32 || V_HEADS == 16);
    constexpr int kDim = V_HEADS * 128;
    constexpr int kU32 = kDim / 4;
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int head = (V_HEADS == 32) ? (tid >> 3) : (tid >> 4);
    const int lane = (V_HEADS == 32) ? (tid & 7) : (tid & 15);

    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ U4Red128Smem s_red;

    const float4 ss4 = reinterpret_cast<const float4*>(ss)[r * V_HEADS + head];
    const float inv_rms = herd::musa_math::rsqrtf_fast(((ss4.x + ss4.y) + (ss4.z + ss4.w)) * (1.0f / 128.0f) + eps);

    const float4* x4 = reinterpret_cast<const float4*>(x_scaled + size_t(r) * size_t(kDim)) + head * 32;
    const float4 a0 = x4[lane];
    const float4 a1 = x4[(V_HEADS == 32 ? 8 : 16) + lane];
    float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (V_HEADS == 32) {
        a2 = x4[16 + lane];
        a3 = x4[24 + lane];
    }
    float4 y0, y1, y2, y3;
    if constexpr (APPLY_GATE) {
        const float4* on4 = reinterpret_cast<const float4*>(o_norm);
        const float4* z4 = reinterpret_cast<const float4*>(z_base + size_t(r) * z_row_stride) + head * 32;
        auto gate = [&](float zv) -> float {
            const float sg = herd::musa_math::sigmoidf_fast(zv);
            return output_sigmoid ? sg : (zv * sg);
        };
        auto apply4 = [&](float4 a, float4 on, float4 z) -> float4 {
            return {
                a.x * inv_rms * on.x * gate(z.x),
                a.y * inv_rms * on.y * gate(z.y),
                a.z * inv_rms * on.z * gate(z.z),
                a.w * inv_rms * on.w * gate(z.w)
            };
        };
        y0 = apply4(a0, on4[lane], z4[lane]);
        y1 = apply4(a1, on4[(V_HEADS == 32 ? 8 : 16) + lane], z4[(V_HEADS == 32 ? 8 : 16) + lane]);
        if constexpr (V_HEADS == 32) {
            y2 = apply4(a2, on4[16 + lane], z4[16 + lane]);
            y3 = apply4(a3, on4[24 + lane], z4[24 + lane]);
        }
    } else {
        y0 = {a0.x * inv_rms, a0.y * inv_rms, a0.z * inv_rms, a0.w * inv_rms};
        y1 = {a1.x * inv_rms, a1.y * inv_rms, a1.z * inv_rms, a1.w * inv_rms};
        if constexpr (V_HEADS == 32) {
            y2 = {a2.x * inv_rms, a2.y * inv_rms, a2.z * inv_rms, a2.w * inv_rms};
            y3 = {a3.x * inv_rms, a3.y * inv_rms, a3.z * inv_rms, a3.w * inv_rms};
        }
    }

    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    if constexpr (V_HEADS == 32) {
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y2.x), fabsf(y2.y)), fmaxf(fabsf(y2.z), fabsf(y2.w))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y3.x), fabsf(y3.y)), fmaxf(fabsf(y3.z), fabsf(y3.w))));
    }

    const float row_amax = u4_block_max_256_smem128(am, s_red, s_wmax);

    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t* dst = x_u32_out + size_t(r) * size_t(kU32) + head * 32;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        dst[lane] = u4_pack4_u8(y0, inv, lsum);
        dst[(V_HEADS == 32 ? 8 : 16) + lane] = u4_pack4_u8(y1, inv, lsum);
        if constexpr (V_HEADS == 32) {
            dst[16 + lane] = u4_pack4_u8(y2, inv, lsum);
            dst[24 + lane] = u4_pack4_u8(y3, inv, lsum);
        }
    } else {
        dst[lane] = 0x80808080u;
        dst[(V_HEADS == 32 ? 8 : 16) + lane] = 0x80808080u;
        if constexpr (V_HEADS == 32) {
            dst[16 + lane] = 0x80808080u;
            dst[24 + lane] = 0x80808080u;
            lsum = 16u * 128u;
        } else {
            lsum = 8u * 128u;
        }
    }

    const uint32_t xsu = u4_block_sum_256_smem128(lsum, s_red, s_wsum);
    if (tid == 0) {
        x_scales[r] = xsc;
        x_sums[r] = xsu;
    }
}

static uint8_t* imma_gdn_scale_cx_scratch(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_gdn_scale_cx_buf[dev]) return static_cast<uint8_t*>(g_gdn_scale_cx_buf[dev]);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, size_t(64) << 10) == cudaSuccess && p) {
        g_gdn_scale_cx_buf[dev] = p;
        return static_cast<uint8_t*>(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

bool imma_u4_dense_decode_gdn_scale(const ImmaU4DenseMeta& w, const float* x_scaled, const float* ss,
                                    float* y, int rows, float eps, void* stream, float out_scale,
                                    const float* o_norm, const float* z_base,
                                    size_t z_row_stride, bool output_sigmoid) {
    if (!w.base || w.is_u3 || w.smooth_off != 0u || w.asym_group != 0 || !x_scaled || !ss || !y || !stream ||
        rows < 1 || rows > 8) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if ((w.n_in != 4096 && w.n_in != 2048) || n_pad < 1024 || !imma_u4_eligible_shape(w.n_in, n_pad)) return false;
    if (((reinterpret_cast<uintptr_t>(x_scaled) | reinterpret_cast<uintptr_t>(ss)) & 15u) != 0u) return false;
    auto st = static_cast<cudaStream_t>(stream);
    static const bool preq_128cta_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_SCALE_128CTA");
        return !(v && v[0] == '0');
    }();
    int dev = 0;
    if ((preq_128cta_on || w.n_in == 2048) && cudaGetDevice(&dev) == cudaSuccess) {
        if (uint8_t* sb = imma_gdn_scale_cx_scratch(dev, st)) {
            const size_t codes_b = imma_align16(size_t(rows) * size_t(w.n_in));
            const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
            auto* xu = reinterpret_cast<uint32_t*>(sb);
            auto* xsc = reinterpret_cast<float*>(sb + codes_b);
            auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
            if (w.n_in == 2048) {
                if (o_norm && z_base) {
                    imma_quant_compact_gdn_scale_4096_kernel<true, 16><<<unsigned(rows), 256, 0, st>>>(
                        x_scaled, ss, xu, xsc, xsu, eps, o_norm, z_base, z_row_stride, output_sigmoid);
                } else {
                    imma_quant_compact_gdn_scale_4096_kernel<false, 16><<<unsigned(rows), 256, 0, st>>>(
                        x_scaled, ss, xu, xsc, xsu, eps);
                }
            } else if (o_norm && z_base) {
                imma_quant_compact_gdn_scale_4096_kernel<true, 32><<<unsigned(rows), 256, 0, st>>>(
                    x_scaled, ss, xu, xsc, xsu, eps, o_norm, z_base, z_row_stride, output_sigmoid);
            } else {
                imma_quant_compact_gdn_scale_4096_kernel<false, 32><<<unsigned(rows), 256, 0, st>>>(
                    x_scaled, ss, xu, xsc, xsu, eps);
            }
            ImmaCompactX cx{xu, xsc, xsu, w.n_in, rows};
            if (imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale)) return true;
        }
    }
    if (w.n_in != 4096 || rows > 4) return false;
    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    if (rows == 1) {
        imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>(
            w_u4, w_sc, w_su, x_scaled, ss, y, w.n_out, out_scale, eps);
    } else if (rows == 2) {
        imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(
            w_u4, w_sc, w_su, x_scaled, ss, y, w.n_out, rows, out_scale, eps);
    } else {
        imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(
            w_u4, w_sc, w_su, x_scaled, ss, y, w.n_out, rows, out_scale, eps);
    }
    return true;
}

// Wave J3: 1-CTA-per-row FP32 att*sigmoid(gate) -> CompactX U8 quantize for rows in 5..32 (0 B LMEM!).
// Bit-identical single-quantization parity with inline_mulsig_4096_r{1,2,4} (eliminates Q8_1 double-quant!)
// and feeds directly into Native IMMA Tensor Core imma_u4_dense_decode_prequant.
__global__ void __launch_bounds__(512, 2)
imma_quant_compact_mulsig_4096_kernel(const float* __restrict__ att,
                                      const float* __restrict__ qg,
                                      uint32_t* __restrict__ x_u32_out,
                                      float* __restrict__ x_scales,
                                      uint32_t* __restrict__ x_sums) {
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int head = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];
    __shared__ U4Red256Smem s_red;

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r) * 4096u + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r) * 8192u + size_t(head) * 512u + 256u);
    const float4 av0 = a4[lane], av1 = a4[32 + lane];
    const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
    auto sig = [](float v) -> float { return herd::musa_math::sigmoidf_fast(v); };
    const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
    const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    const float row_amax = u4_block_max_512_smem(am, s_red, s_wmax);
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t* dst = x_u32_out + size_t(r) * 1024u;
    const int s0 = head * 64 + lane;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        dst[s0] = u4_pack4_u8(y0, inv, lsum);
        dst[s0 + 32] = u4_pack4_u8(y1, inv, lsum);
    } else {
        dst[s0] = 0x80808080u;
        dst[s0 + 32] = 0x80808080u;
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_smem(lsum, s_red, s_wsum);
    if (tid == 0) {
        x_scales[r] = xsc;
        x_sums[r] = xsu;
    }
}

__global__ void __launch_bounds__(256, 4)
imma_quant_compact_mulsig_2048_kernel(const float* __restrict__ att,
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
    __shared__ U4Red128Smem s_red;

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r) * 2048u + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r) * 4096u + size_t(head) * 512u + 256u);
    const float4 av0 = a4[lane], av1 = a4[32 + lane];
    const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
    auto sig = [](float v) -> float { return herd::musa_math::sigmoidf_fast(v); };
    const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
    const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));

    const float row_amax = u4_block_max_256_smem128(am, s_red, s_wmax);

    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t* dst = x_u32_out + size_t(r) * 512u;
    const int s0 = head * 64 + lane;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        dst[s0] = u4_pack4_u8(y0, inv, lsum);
        dst[s0 + 32] = u4_pack4_u8(y1, inv, lsum);
    } else {
        dst[s0] = 0x80808080u;
        dst[s0 + 32] = 0x80808080u;
        lsum = 8u * 128u;
    }

    const uint32_t xsu = u4_block_sum_256_smem128(lsum, s_red, s_wsum);
    if (tid == 0) {
        x_scales[r] = xsc;
        x_sums[r] = xsu;
    }
}

bool imma_u4_dense_decode_mulsig(const ImmaU4DenseMeta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale,
                                 void* x_scratch, size_t x_scratch_bytes) {
    if (!w.base || w.is_u3 || w.asym_group != 0 || !att || !qg || !y || !stream || rows < 1 || rows > 32) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if ((w.n_in != 4096 && w.n_in != 2048) || n_pad < 1024 || !imma_u4_eligible_shape(w.n_in, n_pad)) return false;
    if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) return false;
    auto st = static_cast<cudaStream_t>(stream);
    if (w.n_in == 2048) {
        const size_t codes_b = imma_align16(size_t(rows) * 2048u);
        const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
        const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
        if (!x_scratch || codes_b + sc_b + su_b > x_scratch_bytes) return false;
        auto* sb = static_cast<uint8_t*>(x_scratch);
        auto* xu = reinterpret_cast<uint32_t*>(sb);
        auto* xsc = reinterpret_cast<float*>(sb + codes_b);
        auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
        imma_quant_compact_mulsig_2048_kernel<<<unsigned(rows), 256, 0, st>>>(att, qg, xu, xsc, xsu);
        ImmaCompactX cx{xu, xsc, xsu, 2048, rows};
        return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);
    }
    static const int mulsig_128cta = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_MULSIG_128CTA");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '2') return 2;
        if (v && v[0] == '4') return 4;
        return 4; // Wave X7-C: default-ON for rows<=4 (X7-0 S80 A/B: b4_mix +7.79 tok/s, beat -315.8 us, 0-ULP!).
    }();
    // Wave CDM-10A-3B: 256-CTA 2-pass streaming inline MulSig(4096) U4 decode for rows==2 (QSA b.wo).
    // Opt-in default-OFF ("0"): S80 A/B showed 256x redundant MulSig quant broadcast (-4.91% b2_288 / -4.95% b2_1280 vs 2-CTA prequant).
    // Strictly fail-closed on invalid HERD_MUSA_MULSIG_256CTA_INLINE values (only unset, "0", or "1" allowed).
    static const bool mulsig_256cta_inline = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MULSIG_256CTA_INLINE");
        if (!v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_MULSIG_256CTA_INLINE='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    if (mulsig_256cta_inline && rows == 2 && mulsig_128cta > 0 && n_pad <= 4096) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        imma_u4_c64_inline_quant_256cta_r2_kernel<true><<<unsigned(n_pad >> 3), 256, 0, st>>>(
            reinterpret_cast<const uint4*>(wb),
            reinterpret_cast<const float*>(wb + w.scales_off),
            reinterpret_cast<const uint32_t*>(wb + w.wsums_off),
            att, qg, y, w.n_out, out_scale);
        return true;
    }
    if (rows <= 4 && !(mulsig_128cta > 0 && rows >= 2 && rows <= mulsig_128cta && x_scratch)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        if (rows == 1) {
            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, att, qg, y, w.n_out, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
        } else {
            if (!imma_launch_u4_mulsig_4096_r4_sk4(
                    w_u4, w_sc, w_su, att, qg, y, n_pad, w.n_out, rows, out_scale, st)) {
                imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(
                    w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
            }
        }
        return true;
    }
    const size_t codes_b = imma_align16(size_t(rows) * 4096u);
    const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    if (!x_scratch || codes_b + sc_b + su_b > x_scratch_bytes) return false;
    auto* sb = static_cast<uint8_t*>(x_scratch);
    auto* xu = reinterpret_cast<uint32_t*>(sb);
    auto* xsc = reinterpret_cast<float*>(sb + codes_b);
    auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
    imma_quant_compact_mulsig_4096_kernel<<<unsigned(rows), 512, 0, st>>>(att, qg, xu, xsc, xsu);
    ImmaCompactX cx{xu, xsc, xsu, 4096, rows};
    return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);
}

bool imma_u4_shared_gate_up_swiglu(const ImmaU4DenseMeta& w_gate, const ImmaU4DenseMeta& w_up,
                                   const float* x, const void* xq, float* h_buf,
                                   int rows, float clamp_limit,
                                   void* x_scratch, size_t x_scratch_bytes, void* stream,
                                   float gate_scale, float up_scale,
                                   const ImmaCompactX* prequant_x) {
    if (w_gate.asym_group != 0 || w_up.asym_group != 0) return false;
    if (!w_gate.base || !w_up.base || w_gate.is_u3 || w_up.is_u3 ||
        (!x && !xq && !prequant_x) || !h_buf || !stream) return false;
    if (rows < 1 || rows > 32 || w_gate.n_in != w_up.n_in || w_gate.n_out != w_up.n_out) return false;
    if (!imma_u4_eligible_shape(w_gate.n_in, w_gate.n_out)) return false;

    ImmaCompactX cx{};
    if (prequant_x && prequant_x->x_u32 && prequant_x->n_in == w_gate.n_in && prequant_x->rows == rows) {
        cx = *prequant_x;
    } else {
        if (!x_scratch) return false;
        if (!imma_quant_compact_u8(x, xq, w_gate.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    }

    const auto* gb = static_cast<const uint8_t*>(w_gate.base);
    const auto* ub = static_cast<const uint8_t*>(w_up.base);
    const auto* wg_u4 = reinterpret_cast<const uint4*>(gb);
    const auto* wg_sc = reinterpret_cast<const float*>(gb + w_gate.scales_off);
    const auto* wg_sum = reinterpret_cast<const uint32_t*>(gb + w_gate.wsums_off);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(ub);
    const auto* wu_sc = reinterpret_cast<const float*>(ub + w_up.scales_off);
    const auto* wu_sum = reinterpret_cast<const uint32_t*>(ub + w_up.wsums_off);

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (rows == 1 && w_gate.n_in <= 4096) {
        imma_u4_shared_gu_swiglu_fw128_r1_kernel<<<w_gate.n_out / 32, 128, 0, st>>>(
            wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            w_gate.n_in, w_gate.n_out, clamp_limit, gate_scale, up_scale);
        return true;
    }

    const int blocks = w_gate.n_out / 16;
    const int n8 = (rows + 7) / 8;

    if (n8 == 1) {
        imma_u4_shared_gate_up_swiglu_kernel<false, 1><<<blocks, 128, 0, st>>>(
            wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
    } else if (n8 == 2) {
        imma_u4_shared_gate_up_swiglu_kernel<false, 2><<<blocks, 128, 0, st>>>(
            wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
    } else if (n8 == 3) {
        imma_u4_shared_gate_up_swiglu_kernel<false, 3><<<blocks, 128, 0, st>>>(
            wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
    } else {
        imma_u4_shared_gate_up_swiglu_kernel<false, 4><<<blocks, 128, 0, st>>>(
            wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
    }
    return true;
}

bool imma_u4_dense_prefill(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale) {
    if (!w.base || !x || !y || !scratch || !stream || rows < 1) return false;
    if (w.asym_group != 0) {
        const ImmaGrAsymLayout lay = imma_gr_asym_layout(w.n_in, w.n_out, w.asym_group);
        const ImmaGrAsymDesc ad = imma_gr_asym_make_desc(w.base, lay, 1.0f);
        return imma_u4_asym_dense_prefill(ad, x, y, rows, scratch, scratch_bytes, stream, out_scale);
    }
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad)) return false;

    if (w.is_u3) {
        if (w.n_in != 2048 || !imma_u3_eligible_shape(w.n_in, n_pad)) return false;
        ImmaCompactX cx{};
        if (!imma_quant_compact_u8(x, nullptr, w.n_in, rows, scratch, scratch_bytes, stream, &cx)) return false;
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
        cudaStream_t st = static_cast<cudaStream_t>(stream);
        imma_u3_g256_dense_rN_prequant_kernel<4><<<dim3(unsigned(n_pad / 64), unsigned((rows + 3) / 4)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, rows, out_scale);
        return true;
    }

    const auto xl = make_u4_x_tiled_layout(w.n_in, rows);
    if (scratch_bytes < xl.total_bytes) return false;

    auto* sb = static_cast<uint8_t*>(scratch);
    auto* x_tiles = reinterpret_cast<uint4*>(sb);
    auto* x_scales = reinterpret_cast<float*>(sb + xl.scales_off);
    auto* x_sums = reinterpret_cast<uint32_t*>(sb + xl.sums_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    const auto* w_smooth = (w.smooth_off != 0u) ? reinterpret_cast<const uint16_t*>(wb + w.smooth_off) : nullptr;

    quantize_x_u4_perrow_tiled_kernel<false><<<xl.rows_pad8, 128, 0, st>>>(
        x, nullptr, x_tiles, x_scales, x_sums, w.n_in, rows, xl.k128, w_smooth);

    const dim3 pgrid((n_pad + 127) / 128, (rows + 127) / 128);
    imma_u4_dense_prefill_128x128_kernel<<<pgrid, 512, 0, st>>>(
        w_u4, w_scales, w_sums, x_tiles, x_scales, x_sums, y, w.n_in, w.n_out, n_pad, rows, xl.rows_pad8, out_scale);
    return true;
}

bool imma_u4_moe_decode(const ImmaU4ExpertLayer& info,
                        const void* const* d_slots_layer, const int32_t* d_ids,
                        const float* xn, float* h_buf, float* d_buf,
                        void* x_scratch, size_t x_scratch_bytes,
                        void* h_scratch, size_t h_scratch_bytes,
                        int n, int n_used, float clamp_limit, void* stream,
                        const ImmaCompactX* prequant_x,
                        const ImmaU4SharedAppend* shared_append,
                        const ImmaU4InlineRoute* inline_route,
                        const ImmaU4DownCombine* down_combine,
                        bool* out_combined) {
    if (out_combined) *out_combined = false;
    if (!d_slots_layer || (!d_ids && !inline_route) || (!xn && !prequant_x) || !h_buf || !d_buf || !stream) return false;
    if (n < 1 || n > 31 || n_used < 1) return false;
    if (!imma_u4_eligible_shape(info.n_embd, info.n_ff) || !imma_u4_eligible_shape(info.n_ff, info.n_embd))
        return false;

    const int rr = n * n_used;
    const bool append_sh =
        shared_append && shared_append->w_down && shared_append->w_down->base &&
        (shared_append->gu_already_done ||
         (shared_append->w_gate && shared_append->w_up &&
          shared_append->w_gate->base && shared_append->w_up->base &&
          shared_append->w_gate->n_in == info.n_embd && shared_append->w_gate->n_out == info.n_ff &&
          shared_append->w_up->n_in == info.n_embd && shared_append->w_up->n_out == info.n_ff)) &&
        shared_append->sh_h_buf && shared_append->sh_out &&
        shared_append->w_down->n_in == info.n_ff && shared_append->w_down->n_out == info.n_embd &&
        info.n_ff == 512 &&
        (((reinterpret_cast<uintptr_t>(h_buf) | reinterpret_cast<uintptr_t>(shared_append->sh_h_buf)) & 15u) == 0u);
    if (shared_append && !append_sh) return false;
    const bool run_sh_gu = append_sh && !shared_append->gu_already_done;

    const bool do_inline_route =
        inline_route && inline_route->rl && inline_route->d_ids && inline_route->d_wts &&
        inline_route->n_expert >= 8 && inline_route->n_expert <= 256 &&
        n_used == 8 && info.n_embd == 2048 && info.n_ff == 512;
    if (inline_route && !do_inline_route) return false;

    ImmaCompactX cx{};
    if (prequant_x && prequant_x->x_u32 && prequant_x->n_in == info.n_embd && prequant_x->rows == n) {
        cx = *prequant_x;
    } else {
        if (!x_scratch) return false;
        if (!imma_quant_compact_u8(xn, nullptr, info.n_embd, n, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int32_t* ids_use = do_inline_route ? inline_route->d_ids : d_ids;

    // Wave I: Zero-LUT 3-Bit U3_g256 MoE Decode (0.391 B/param, 16x(rr+n)x256T SK2 + 8x(rr+n)x512T Down).
    if (info.is_u3) {
        if (info.n_embd != 2048 || info.n_ff != 512 || n_used != 8 ||
            (((reinterpret_cast<uintptr_t>(cx.x_u32) | reinterpret_cast<uintptr_t>(h_buf)) & 15u) != 0u)) {
            return false;
        }
        if (append_sh && shared_append->w_down->is_u3) return false;
        if (run_sh_gu && (shared_append->w_gate->is_u3 || shared_append->w_up->is_u3)) return false;
        const int y_cnt = append_sh ? (rr + n) : rr;
        const uint8_t* sh_g = run_sh_gu ? static_cast<const uint8_t*>(shared_append->w_gate->base) : nullptr;
        const size_t sh_g_sc = run_sh_gu ? shared_append->w_gate->scales_off : 0u;
        const size_t sh_g_su = run_sh_gu ? shared_append->w_gate->wsums_off : 0u;
        const uint8_t* sh_u = run_sh_gu ? static_cast<const uint8_t*>(shared_append->w_up->base) : nullptr;
        const size_t sh_u_sc = run_sh_gu ? shared_append->w_up->scales_off : 0u;
        const size_t sh_u_su = run_sh_gu ? shared_append->w_up->wsums_off : 0u;
        float* sh_h = append_sh ? shared_append->sh_h_buf : nullptr;
        const float sh_cl = run_sh_gu ? shared_append->clamp_limit : 0.0f;
        const float sh_gs = run_sh_gu ? shared_append->gate_scale : 1.0f;
        const float sh_us = run_sh_gu ? shared_append->up_scale : 1.0f;

        // Wave M10-B2B: Cross-Token Deduplicated U3_g256 MoE Decode + Merged U4 Shared (n in [2..8])!
        // Without dedup + shared merge, U3 loses to U4+dedup whenever routing overlap > 13.7%-16.8%.
        const bool sh_out_aligned16 =
            !append_sh || ((reinterpret_cast<uintptr_t>(shared_append->sh_out) & 15u) == 0u);
        const bool use_u3_dedup =
            imma_musa_moe_dedup_enabled() && (n >= 2 && n <= 8) &&
            ((info.n_embd & 127) == 0) && sh_out_aligned16;
        if (use_u3_dedup) {
            if (n == 2) {
                imma_launch_u3_moe_dedup_rN<2>(
                    d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                    shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, st);
            } else if (n <= 4) {
                imma_launch_u3_moe_dedup_rN<4>(
                    d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                    shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, st);
            } else {
                imma_launch_u3_moe_dedup_rN<8>(
                    d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                    shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, st);
            }
            return true;
        }

        if (run_sh_gu) {
            if (do_inline_route) {
                imma_u3_moe_decode_gu_sk2_256_kernel<true, true><<<dim3(16, y_cnt), 256, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off,
                    rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
            } else {
                imma_u3_moe_decode_gu_sk2_256_kernel<true, false><<<dim3(16, y_cnt), 256, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off,
                    rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
            }
        } else {
            if (do_inline_route) {
                imma_u3_moe_decode_gu_sk2_256_kernel<false, true><<<dim3(16, rr), 256, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off,
                    rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            } else {
                imma_u3_moe_decode_gu_sk2_256_kernel<false, false><<<dim3(16, rr), 256, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off,
                    rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }
        }
        // Wave M10-B2B: Upgrade non-dedup (e.g. n==1) U3 Down from 72-CTA fw512 to 144-CTA fw256_r128
        // unless HERD_MUSA_MOE_DOWN_MODE=0 explicitly requests legacy fw512.
        const bool use_u3_fw256 =
            (imma_musa_moe_down_mode() != 0) && ((info.n_embd & 127) == 0) && sh_out_aligned16;
        if (use_u3_fw256) {
            if (append_sh) {
                imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel<true>
                    <<<dim3(info.n_embd / 128, y_cnt), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.n_embd, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
            } else {
                imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel<false>
                    <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.n_embd, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f);
            }
        } else if (append_sh) {
            imma_u3_moe_decode_down_fw512_inline_q512_kernel<true><<<dim3(info.n_embd / 256, y_cnt), 512, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.n_embd, rr,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
        } else {
            imma_u3_moe_decode_down_fw512_inline_q512_kernel<false><<<dim3(info.n_embd / 256, rr), 512, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.n_embd, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
        }
        return true;
    }

    // Wave K (Roads 2B + 3 + 4B): 32-CTA x 512T Single-Launch Micro-Mega U4 MoE for rows == 1
    // (fuses inline Top-8 + Gate+Up+SwiGLU + 4-CTA slot barrier + Routed Down + Shared_DOWN into 1 launch!).
    // Default OFF based on 2x MTT S80 A/B (1 CTA/MP starves GDDR6 vs 4-CTA SK2); opt-in via HERD_MUSA_MOE_MICRO_MEGA=1.
    // Strictly requires mp_cnt >= 32 (guaranteed resident 32 CTAs -> zero deadlock without cooperative launch)
    // and gu_already_done (preceding 32-CTA Router CTA 0 already cleared slot_bar[0..7]).
    static const bool micro_mega_on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_MICRO_MEGA");
        return v && v[0] == '1';
    }();
    auto device_has_32_mps = []() noexcept -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) return false;
        static int cached_mp[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        if (cached_mp[dev] < 0) {
            int mp = 0;
            if (cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
                cached_mp[dev] = mp;
            } else {
                cached_mp[dev] = 0;
            }
        }
        return cached_mp[dev] >= 32;
    };
    if (micro_mega_on && n == 1 && n_used == 8 && !info.is_u3 &&
        info.n_embd == 2048 && info.n_ff == 512 &&
        append_sh && shared_append->gu_already_done && shared_append->moe_slot_bar != nullptr && do_inline_route &&
        (((reinterpret_cast<uintptr_t>(cx.x_u32) | reinterpret_cast<uintptr_t>(h_buf) |
           reinterpret_cast<uintptr_t>(d_buf) | reinterpret_cast<uintptr_t>(shared_append->sh_out)) & 15u) == 0u) &&
        device_has_32_mps()) {
        imma_u4_moe_micro_mega_32cta_512_kernel<<<32u, 512u, 0, st>>>(
            d_slots_layer, inline_route->rl, inline_route->n_expert,
            inline_route->d_ids, inline_route->d_wts,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, d_buf,
            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
            info.down_off, info.d_scales_off, info.d_wsums_off, clamp_limit,
            static_cast<const uint8_t*>(shared_append->w_down->base),
            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
            shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
            shared_append->moe_slot_bar);
        return true;
    }

    // Wave K (Road 2B Full): Zero-Barrier 1-CTA-per-(tok,slot) Fused U4 MoE for n in 2..4
    // (18..36 CTAs, SMEM s_h[512] relay, ZERO inter-CTA barrier, ZERO h_buf DRAM traffic, 0 B LMEM!).
    // Default OFF based on 2x MTT S80 A/B (18-36 CTAs starves GDDR6 vs multi-CTA SK2/FW512 by 7-12%);
    // opt-in via HERD_MUSA_MOE_ZERO_BAR_FUSED=1.
    static const bool zero_bar_fused_on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_ZERO_BAR_FUSED");
        return v && v[0] == '1';
    }();
    if (zero_bar_fused_on && n >= 2 && n <= 4 && n_used == 8 && !info.is_u3 &&
        info.n_embd == 2048 && info.n_ff == 512 &&
        (!append_sh || run_sh_gu) &&
        (((reinterpret_cast<uintptr_t>(cx.x_u32) | reinterpret_cast<uintptr_t>(d_buf)) & 15u) == 0u) &&
        (!append_sh || ((reinterpret_cast<uintptr_t>(shared_append->sh_out) & 15u) == 0u))) {
        const uint8_t* sh_g = append_sh ? static_cast<const uint8_t*>(shared_append->w_gate->base) : nullptr;
        const size_t sh_g_sc = append_sh ? shared_append->w_gate->scales_off : 0u;
        const size_t sh_g_su = append_sh ? shared_append->w_gate->wsums_off : 0u;
        const uint8_t* sh_u = append_sh ? static_cast<const uint8_t*>(shared_append->w_up->base) : nullptr;
        const size_t sh_u_sc = append_sh ? shared_append->w_up->scales_off : 0u;
        const size_t sh_u_su = append_sh ? shared_append->w_up->wsums_off : 0u;
        const uint8_t* sh_d = append_sh ? static_cast<const uint8_t*>(shared_append->w_down->base) : nullptr;
        const size_t sh_d_sc = append_sh ? shared_append->w_down->scales_off : 0u;
        const size_t sh_d_su = append_sh ? shared_append->w_down->wsums_off : 0u;
        float* sh_out = append_sh ? shared_append->sh_out : nullptr;
        const float sh_cl = append_sh ? shared_append->clamp_limit : 0.0f;
        const float sh_gs = append_sh ? shared_append->gate_scale : 1.0f;
        const float sh_us = append_sh ? shared_append->up_scale : 1.0f;
        const float sh_ds = append_sh ? shared_append->down_scale : 1.0f;
        const unsigned grid_x = unsigned(append_sh ? (rr + n) : rr);
        if (append_sh) {
            if (do_inline_route) {
                imma_u4_moe_zero_bar_fused_512_kernel<true, true><<<grid_x, 512u, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, d_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.down_off, info.d_scales_off, info.d_wsums_off, rr, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su, sh_d, sh_d_sc, sh_d_su,
                    sh_out, sh_cl, sh_gs, sh_us, sh_ds);
            } else {
                imma_u4_moe_zero_bar_fused_512_kernel<true, false><<<grid_x, 512u, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, d_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.down_off, info.d_scales_off, info.d_wsums_off, rr, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su, sh_d, sh_d_sc, sh_d_su,
                    sh_out, sh_cl, sh_gs, sh_us, sh_ds);
            }
        } else {
            if (do_inline_route) {
                imma_u4_moe_zero_bar_fused_512_kernel<false, true><<<grid_x, 512u, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, d_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.down_off, info.d_scales_off, info.d_wsums_off, rr, clamp_limit,
                    nullptr, 0u, 0u, nullptr, 0u, 0u, nullptr, 0u, 0u,
                    nullptr, 0.0f, 1.0f, 1.0f, 1.0f);
            } else {
                imma_u4_moe_zero_bar_fused_512_kernel<false, false><<<grid_x, 512u, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, d_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.down_off, info.d_scales_off, info.d_wsums_off, rr, clamp_limit,
                    nullptr, 0u, 0u, nullptr, 0u, 0u, nullptr, 0u, 0u,
                    nullptr, 0.0f, 1.0f, 1.0f, 1.0f);
            }
        }
        return true;
    }

    // Wave H1a + Wave K (Slice 4A): 16x(rr or rr+n)x256T SK2 Gate+Up (2x uint4 register double-buffer,
    // 128 CTAs = 4.0 full waves when Shared_GU already ran in 33-CTA Router!) + 8x(rr+n)x512T MoE Down!
    const bool use_sk2_gu =
        (info.n_embd == 2048 && info.n_ff == 512 && n_used == 8 &&
         (((reinterpret_cast<uintptr_t>(cx.x_u32) | reinterpret_cast<uintptr_t>(h_buf)) & 15u) == 0u));
    if (do_inline_route && !use_sk2_gu) return false;

    if (use_sk2_gu) {
        const uint8_t* sh_g = run_sh_gu ? static_cast<const uint8_t*>(shared_append->w_gate->base) : nullptr;
        const size_t sh_g_sc = run_sh_gu ? shared_append->w_gate->scales_off : 0u;
        const size_t sh_g_su = run_sh_gu ? shared_append->w_gate->wsums_off : 0u;
        const uint8_t* sh_u = run_sh_gu ? static_cast<const uint8_t*>(shared_append->w_up->base) : nullptr;
        const size_t sh_u_sc = run_sh_gu ? shared_append->w_up->scales_off : 0u;
        const size_t sh_u_su = run_sh_gu ? shared_append->w_up->wsums_off : 0u;
        float* sh_h = append_sh ? shared_append->sh_h_buf : nullptr;
        const float sh_cl = run_sh_gu ? shared_append->clamp_limit : 0.0f;
        const float sh_gs = run_sh_gu ? shared_append->gate_scale : 1.0f;
        const float sh_us = run_sh_gu ? shared_append->up_scale : 1.0f;

        // Dispatch the same GU as the unfused path. Decide whether DOWN owns
        // the residual before GU writes any routing or activation buffers.
        const size_t slots = size_t(n) * 9u;
        const size_t codes = slots * 512u;
        const size_t meta = imma_u4_align16(slots * sizeof(uint32_t));
        const bool combine = n <= 2 && append_sh && down_combine && out_combined &&
            down_combine->r_io && down_combine->sg && down_combine->d_wts &&
            down_combine->prev_inj && down_combine->hc == 4 && h_scratch &&
            (reinterpret_cast<uintptr_t>(h_scratch) & 15u) == 0u && codes + 2 * meta <= h_scratch_bytes;
        auto launch_combined = [&](auto count) {
            constexpr int rows = decltype(count)::value;
            auto* hb = static_cast<uint8_t*>(h_scratch);
            auto* h_u32 = reinterpret_cast<uint32_t*>(hb);
            auto* h_sc = reinterpret_cast<float*>(hb + codes);
            auto* h_su = reinterpret_cast<uint32_t*>(hb + codes + meta);
            imma_u4_quant_h512_batch_kernel<<<rows * 9, 128, 0, st>>>(sh_h, h_buf, h_u32, h_sc, h_su);
            const auto& shared = *shared_append->w_down;
            imma_u4_moe_decode_down_zerosync_combine_kernel<rows><<<128, 256, 0, st>>>(
                d_slots_layer, ids_use, h_u32, h_sc, h_su,
                info.down_off, info.d_scales_off, info.d_wsums_off,
                static_cast<const uint8_t*>(shared.base), shared.scales_off, shared.wsums_off,
                shared_append->down_scale, down_combine->r_io, down_combine->sg,
                down_combine->d_wts, down_combine->prev_inj);
            *out_combined = true;
        };

        // Wave L4B + Wave M4-E2: 0-extra-kernel static-Graph in-place physical expert dedup + Shared merge
        // for n in {2..8} (R=2/4/8; R=8 uses 64-slot global dedup + 4-row chunking).
        // Strictly leaves n == 1 untouched (falls through to dedicated n == 1 kernels below).
        const bool use_dedup =
            imma_musa_moe_dedup_enabled() && (n >= 2 && n <= 8) && !info.is_u3 &&
            ((info.n_embd & 255) == 0) &&
            (!append_sh || ((reinterpret_cast<uintptr_t>(shared_append->sh_out) & 15u) == 0u));
        if (use_dedup) {
            if (n == 2) {
                imma_launch_moe_dedup_rN<2>(d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                                            shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                                            sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                            sh_h, sh_cl, sh_gs, sh_us, st, combine);
                if (combine) launch_combined(std::integral_constant<int, 2>{});
            } else if (n <= 4) {
                if (!imma_try_launch_moe_compact_dedup<4>(
                        d_slots_layer, info, cx, inline_route, do_inline_route,
                        shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                        sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us, st)) {
                    imma_launch_moe_dedup_rN<4>(d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                                                shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                                                sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                                sh_h, sh_cl, sh_gs, sh_us, st);
                }
            } else {
                if (!imma_try_launch_moe_compact_dedup<8>(
                        d_slots_layer, info, cx, inline_route, do_inline_route,
                        shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                        sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us, st)) {
                    imma_launch_moe_dedup_rN<8>(d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                                                shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                                                sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                                sh_h, sh_cl, sh_gs, sh_us, st);
                }
            }
            return true;
        }

        const int y_cnt = append_sh ? (rr + n) : rr;
        if (run_sh_gu) {
            if (do_inline_route) {
                imma_u4_moe_decode_gu_sk2_256_kernel<true, true><<<dim3(16, y_cnt), 256, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
            } else {
                imma_u4_moe_decode_gu_sk2_256_kernel<true, false><<<dim3(16, y_cnt), 256, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
            }
        } else {
            if (do_inline_route) {
                imma_u4_moe_decode_gu_sk2_256_kernel<false, true><<<dim3(16, rr), 256, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            } else {
                imma_u4_moe_decode_gu_sk2_256_kernel<false, false><<<dim3(16, rr), 256, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }
        }

        const int dn_mode = imma_musa_moe_down_mode();
        if (append_sh) {
            if (n == 1 && combine) {
                launch_combined(std::integral_constant<int, 1>{});
                return true;
            } else if (dn_mode == 1 && (info.n_embd & 127) == 0) {
                imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel<true><<<dim3(info.n_embd / 128, y_cnt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
            } else if (dn_mode == 2 && (info.n_embd & 63) == 0) {
                imma_u4_moe_decode_down_fw256_r64_inline_q512_kernel<true><<<dim3(info.n_embd / 64, y_cnt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
            } else if ((info.n_embd & 255) == 0) {
                imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel<true><<<dim3(info.n_embd / 256, y_cnt), 512, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
            } else {
                imma_u4_moe_decode_down_fw128_inline_q512_kernel<true><<<dim3(info.n_embd / 32, y_cnt), 128, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
            }
            return true;
        }
        if (dn_mode == 1 && (info.n_embd & 127) == 0 && ((reinterpret_cast<uintptr_t>(h_buf) & 15u) == 0u)) {
            imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel<false><<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
            return true;
        }
        if (dn_mode == 2 && (info.n_embd & 63) == 0 && ((reinterpret_cast<uintptr_t>(h_buf) & 15u) == 0u)) {
            imma_u4_moe_decode_down_fw256_r64_inline_q512_kernel<false><<<dim3(info.n_embd / 64, rr), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
            return true;
        }
        if ((info.n_embd & 255) == 0 && ((reinterpret_cast<uintptr_t>(h_buf) & 15u) == 0u)) {
            imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel<false><<<dim3(info.n_embd / 256, rr), 512, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
            return true;
        }
        if ((reinterpret_cast<uintptr_t>(h_buf) & 15u) == 0u) {
            imma_u4_moe_decode_down_fw128_inline_q512_kernel<false><<<dim3(info.n_embd / 32, rr), 128, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
            return true;
        }
    }

    const bool smem_x512 = (info.n_embd == 2048) && ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u);
    if (append_sh) {
        const int y_cnt = rr + n;
        if (run_sh_gu) {
            if (smem_x512) {
                imma_u4_moe_decode_gu_fw128_kernel<true, true><<<dim3(info.n_ff / 32, y_cnt), 128, 0, st>>>(
                    d_slots_layer, d_ids, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.n_embd, info.n_ff, n_used, rr, clamp_limit,
                    static_cast<const uint8_t*>(shared_append->w_gate->base),
                    shared_append->w_gate->scales_off, shared_append->w_gate->wsums_off,
                    static_cast<const uint8_t*>(shared_append->w_up->base),
                    shared_append->w_up->scales_off, shared_append->w_up->wsums_off,
                    shared_append->sh_h_buf, shared_append->clamp_limit,
                    shared_append->gate_scale, shared_append->up_scale);
            } else {
                imma_u4_moe_decode_gu_fw128_kernel<true, false><<<dim3(info.n_ff / 32, y_cnt), 128, 0, st>>>(
                    d_slots_layer, d_ids, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.n_embd, info.n_ff, n_used, rr, clamp_limit,
                    static_cast<const uint8_t*>(shared_append->w_gate->base),
                    shared_append->w_gate->scales_off, shared_append->w_gate->wsums_off,
                    static_cast<const uint8_t*>(shared_append->w_up->base),
                    shared_append->w_up->scales_off, shared_append->w_up->wsums_off,
                    shared_append->sh_h_buf, shared_append->clamp_limit,
                    shared_append->gate_scale, shared_append->up_scale);
            }
        } else {
            if (smem_x512) {
                imma_u4_moe_decode_gu_fw128_kernel<false, true><<<dim3(info.n_ff / 32, rr), 128, 0, st>>>(
                    d_slots_layer, d_ids, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.n_embd, info.n_ff, n_used, rr, clamp_limit,
                    nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            } else {
                imma_u4_moe_decode_gu_fw128_kernel<false, false><<<dim3(info.n_ff / 32, rr), 128, 0, st>>>(
                    d_slots_layer, d_ids, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.n_embd, info.n_ff, n_used, rr, clamp_limit,
                    nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }
        }
        imma_u4_moe_decode_down_fw128_inline_q512_kernel<true><<<dim3(info.n_embd / 32, y_cnt), 128, 0, st>>>(
            d_slots_layer, d_ids, h_buf, d_buf,
            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
            static_cast<const uint8_t*>(shared_append->w_down->base),
            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
            shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
        return true;
    }

    // Wave F2/G2: Full-Width 128T Contig64 Gate+Up+SwiGLU with SMEM sx[512]!
    if (smem_x512) {
        imma_u4_moe_decode_gu_fw128_kernel<false, true><<<dim3(info.n_ff / 32, rr), 128, 0, st>>>(
            d_slots_layer, d_ids, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
            info.n_embd, info.n_ff, n_used, rr, clamp_limit,
            nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
    } else {
        imma_u4_moe_decode_gu_fw128_kernel<false, false><<<dim3(info.n_ff / 32, rr), 128, 0, st>>>(
            d_slots_layer, d_ids, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
            info.n_embd, info.n_ff, n_used, rr, clamp_limit,
            nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
    }

    // Wave F2: Inline 2 KiB K=512 h_buf quant + Full-Width 128T Contig64 Down (eliminates 40x fast_quant!)
    if (info.n_ff == 512 && ((reinterpret_cast<uintptr_t>(h_buf) & 15u) == 0u)) {
        imma_u4_moe_decode_down_fw128_inline_q512_kernel<false><<<dim3(info.n_embd / 32, rr), 128, 0, st>>>(
            d_slots_layer, d_ids, h_buf, d_buf,
            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
            nullptr, 0, 0, nullptr, nullptr, 1.0f);
        return true;
    }

    if (!h_scratch) return false;
    ImmaCompactX ch{};
    if (!imma_quant_compact_u8(h_buf, nullptr, info.n_ff, rr, h_scratch, h_scratch_bytes, stream, &ch)) return false;

    imma_u4_moe_decode_down_compact_kernel<<<dim3(info.n_embd / 16, rr), 128, 0, st>>>(
        d_slots_layer, d_ids, ch.x_u32, ch.x_scales, ch.x_sums, d_buf,
        info.down_off, info.d_scales_off, info.d_wsums_off,
        info.n_ff, info.n_embd);

    return true;
}

bool imma_u4_moe_prefill(const ImmaU4ExpertLayer& info,
                         const void* const* d_slots_layer, const int32_t* d_ids,
                         const float* xn, float* hx_buf, float* dx_buf,
                         void* mq_buf, size_t mq_bytes,
                         void* mq2_buf, size_t mq2_bytes,
                         int32_t* tab_scratch, size_t tab_ints,
                         int n, int n_used, float clamp_limit, void* stream) {
    if (!d_slots_layer || !d_ids || !xn || !hx_buf || !dx_buf || !mq_buf || !mq2_buf || !tab_scratch || !stream)
        return false;
    if (n < 1 || n_used < 1 || info.n_expert < 1 || info.n_expert > 256) return false;
    if (!imma_u4_eligible_shape(info.n_embd, info.n_ff) || !imma_u4_eligible_shape(info.n_ff, info.n_embd))
        return false;

    const int rr = n * n_used;
    const size_t need_tab_ints = size_t(info.n_expert + 1) + 2u * size_t(rr);
    if (tab_ints < need_tab_ints) return false;

    cudaStream_t st = static_cast<cudaStream_t>(stream);

    int32_t* offsets = tab_scratch;
    int32_t* sorted_tok = offsets + (info.n_expert + 1);
    int32_t* sorted_place = sorted_tok + rr;

    moe_u4_gpu_counting_sort_kernel<<<1, 256, 0, st>>>(
        d_ids, offsets, sorted_tok, sorted_place, rr, n_used, info.n_expert);

    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(xn, nullptr, info.n_embd, n, mq_buf, mq_bytes, stream, &cx)) return false;

    if (info.is_u3) {
        if (info.n_embd != 2048 || info.n_ff != 512) return false;
        imma_u3_moe_prefill_gu_kernel<<<dim3(16, info.n_expert), 256, 0, st>>>(
            d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, hx_buf,
            info.gate_off, info.up_off, info.gu_scales_off, clamp_limit);
        imma_u3_moe_prefill_down_kernel<<<dim3(info.n_embd / 256, info.n_expert), 512, 0, st>>>(
            d_slots_layer, offsets, sorted_place, hx_buf, dx_buf,
            info.down_off, info.d_scales_off, info.n_embd);
        return true;
    }

    imma_u4_moe_prefill_gate_up_swiglu_kernel<<<dim3(info.n_ff / 64, info.n_expert, 2), 512, 0, st>>>(
        d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
        info.n_embd, info.n_ff, clamp_limit);

    ImmaCompactX ch{};
    if (!imma_quant_compact_u8(hx_buf, nullptr, info.n_ff, rr, mq2_buf, mq2_bytes, stream, &ch)) return false;

    imma_u4_moe_prefill_down_scatter_kernel<<<dim3(info.n_embd / 64, info.n_expert, 2), 512, 0, st>>>(
        d_slots_layer, offsets, sorted_place, ch.x_u32, ch.x_scales, ch.x_sums, dx_buf,
        info.down_off, info.d_scales_off, info.d_wsums_off,
        info.n_ff, info.n_embd);

    return true;
}

} // namespace herd::grouped_moe

#endif // defined(__MUSA_BUILD__)
