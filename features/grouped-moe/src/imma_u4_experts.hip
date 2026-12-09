#include "imma_u4_experts.hpp"

#if defined(__MUSA_BUILD__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#endif
#include <strata/quant/strata-quant-common.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace herd::grouped_moe {
namespace {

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

// ============================================================================
// 1. Lock-free / spin-guarded registries for U4 routed expert layers & U4 dense
// ============================================================================

struct U4ExpertRegistry {
    static constexpr int kMaxEngines = 16;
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
        acq();
        const int n = count.load(std::memory_order_relaxed);
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == info.engine_key) {
                entries[i] = info;
                rel();
                return;
            }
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
        int n = count.load(std::memory_order_relaxed);
        int dst = 0;
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key != engine_key) {
                if (dst != i) entries[dst] = entries[i];
                ++dst;
            }
        }
        count.store(dst, std::memory_order_release);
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
                                  int n_in, int rows, int k128) {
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
        const int per = n_in >> 7; // 4 for 512, 16 for 2048, 32 for 4096
        const int base_i = tid * per;
        float amax = 0.0f;
        if constexpr (!FROM_Q81) {
            const float* rp = x_f32 + size_t(r) * size_t(n_in);
            const int v4_cnt = per >> 2;
            const float4* rp4 = reinterpret_cast<const float4*>(rp) + size_t(tid) * size_t(v4_cnt);
            for (int v = 0; v < v4_cnt; ++v) {
                const float4 f4 = rp4[v];
                s_x[base_i + v * 4 + 0] = f4.x; s_x[base_i + v * 4 + 1] = f4.y;
                s_x[base_i + v * 4 + 2] = f4.z; s_x[base_i + v * 4 + 3] = f4.w;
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

    // Fallback for K > 4096 (streaming 2-pass)
    float amax = 0.0f;
    if constexpr (!FROM_Q81) {
        const float* rp = x_f32 + size_t(r) * size_t(n_in);
        for (int i = tid; i < n_in; i += 128) amax = fmaxf(amax, fabsf(rp[i]));
    } else {
        const auto* blks = reinterpret_cast<const U4Q81Block*>(x_q8) + size_t(r) * size_t(n_in >> 5);
        for (int i = tid; i < n_in; i += 128) {
            const U4Q81Block& blk = blks[i >> 5];
            amax = fmaxf(amax, fabsf(float(blk.qs[i & 31]) * __low2float(blk.ds)));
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
    static_assert(M_SUBS == 1 || M_SUBS == 4);
    static_assert(N8 >= 1 && N8 <= 4);

    const int lane = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;

    const int sub_base = (M_SUBS == 1) ? int(blockIdx.x) : (int(blockIdx.x) * 4);
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub0)) * 64u + size_t(lane);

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

    uint4 wc[M_SUBS];
    uint4 b0[N8], b1[N8];
    if (act_a) {
#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) wc[s] = wp[size_t(s) * 64u];
    }
    load_b(0, b0, b1);

    for (int kt = 0; kt < k128; ++kt) {
        uint4 wn[M_SUBS];
        uint4 nb0[N8], nb1[N8];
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
            const uint32_t w0e = wc[s].x & 0x0F0F0F0Fu, w0o = (wc[s].x >> 4) & 0x0F0F0F0Fu;
            const uint32_t w1e = wc[s].y & 0x0F0F0F0Fu, w1o = (wc[s].y >> 4) & 0x0F0F0F0Fu;
            const uint32_t w2e = wc[s].z & 0x0F0F0F0Fu, w2o = (wc[s].z >> 4) & 0x0F0F0F0Fu;
            const uint32_t w3e = wc[s].w & 0x0F0F0F0Fu, w3o = (wc[s].w >> 4) & 0x0F0F0F0Fu;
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

    uint4 wg, wu;
    uint4 b0[N8], b1[N8];
    if (act_a) { wg = wg_u4[w_base]; wu = wu_u4[w_base]; }
    load_b(0, b0, b1);

    for (int kt = 0; kt < k128; ++kt) {
        uint4 nwg, nwu;
        uint4 nb0[N8], nb1[N8];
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

// Wave H5: 32x512T Split-K=2 Inline FP32 (K=4096) U4 Decode for GDN ssm_out (36.98 us Q8_1 -> 31.46 us FP32,
// higher precision by avoiding double quantization FP32->Q8_1->U8, 4-lane shfl epilogue, 0 LMEM!).
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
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

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4 v0 = x4[tid];
    const float4 v1 = x4[512 + tid];
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float row_amax = u4_block_max_512_shfl(am, s_wmax);
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        sx[tid] = u4_pack4_u8(v0, inv, lsum);
        sx[512 + tid] = u4_pack4_u8(v1, inv, lsum);
    } else {
        sx[tid] = 0x80808080u;
        sx[512 + tid] = 0x80808080u;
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
            const int32_t sdot = int32_t((acc + sp[col]) - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel(const uint4* __restrict__ w_u4,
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

    __shared__ uint32_t sx[2048];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[512 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, s_wmax);
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t* dst = sx + r_slot * 1024;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[tid] = u4_pack4_u8(v0, inv, lsum);
            dst[512 + tid] = u4_pack4_u8(v1, inv, lsum);
        } else {
            dst[tid] = 0x80808080u;
            dst[512 + tid] = 0x80808080u;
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
    const int b64 = int(blockIdx.x);
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ uint32_t sx[1024];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(head) * 512u + 256u);
    const float4 av0 = a4[lane], av1 = a4[32 + lane];
    const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
    const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};

    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    const float row_amax = u4_block_max_512_shfl(am, s_wmax);
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        sx[head * 64 + lane] = u4_pack4_u8(y0, inv, lsum);
        sx[head * 64 + 32 + lane] = u4_pack4_u8(y1, inv, lsum);
    } else {
        sx[head * 64 + lane] = 0x80808080u;
        sx[head * 64 + 32 + lane] = 0x80808080u;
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
            const int32_t sdot = int32_t((acc + sp[col]) - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel(const uint4* __restrict__ w_u4,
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

    __shared__ uint32_t sx[2048];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r_src) * 4096u + size_t(head) * 256u);
        const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r_src) * 8192u + size_t(head) * 512u + 256u);
        const float4 av0 = a4[lane], av1 = a4[32 + lane];
        const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
        const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
        const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
        float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        const float row_amax = u4_block_max_512_shfl(am, s_wmax);
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t* dst = sx + r_slot * 1024;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst[head * 64 + lane] = u4_pack4_u8(y0, inv, lsum);
            dst[head * 64 + 32 + lane] = u4_pack4_u8(y1, inv, lsum);
        } else {
            dst[head * 64 + lane] = 0x80808080u;
            dst[head * 64 + 32 + lane] = 0x80808080u;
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
__device__ __forceinline__ uint32_t u4_route_float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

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

    __shared__ uint32_t sx[512];
    const uint32_t* x_row = x_u32 + size_t(tok) * 512u;
    reinterpret_cast<uint2*>(sx)[tid] = reinterpret_cast<const uint2*>(x_row)[tid];

    int eid = 0;
    if constexpr (INLINE_TOP8) {
        __shared__ uint64_t sk[128];
        __shared__ float s_tv[8];
        __shared__ float s_e[8];
        __shared__ int32_t s_ti[8];
        __shared__ int32_t s_eid;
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
            if (b32 == 0 && slot == 0) {
                if (tid < 8) s_e[tid] = __expf(s_tv[tid] - s_tv[0]);
                __syncthreads();
                if (tid < 8) {
                    const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                                      ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    d_ids[size_t(tok) * 8u + size_t(tid)] = s_ti[tid];
                    d_wts[size_t(tok) * 8u + size_t(tid)] = s_e[tid] / denom;
                }
            }
            if (tid == 0) s_eid = s_ti[slot];
            __syncthreads();
            eid = s_eid;
        } else {
            __syncthreads();
        }
    } else {
        __syncthreads();
        if (!is_sh) eid = d_ids[a];
    }

    const uint8_t* g_ptr = nullptr;
    const uint8_t* u_ptr = nullptr;
    size_t g_sc_off = gu_scales_off, g_su_off = gu_wsums_off;
    size_t u_sc_off = gu_scales_off, u_su_off = gu_wsums_off;
    float g_oscale = 1.0f, u_oscale = 1.0f, cl = clamp_limit;
    float* out_row_ptr = nullptr;

    if (is_sh) {
        g_ptr = sh_gate_base;
        u_ptr = sh_up_base;
        g_sc_off = sh_g_sc_off; g_su_off = sh_g_su_off;
        u_sc_off = sh_u_sc_off; u_su_off = sh_u_su_off;
        g_oscale = sh_g_scale; u_oscale = sh_u_scale; cl = sh_clamp;
        out_row_ptr = sh_h_buf + size_t(tok) * 512u;
    } else {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        g_ptr = exp_base + gate_off;
        u_ptr = exp_base + up_off;
        out_row_ptr = h_buf + size_t(a) * 512u;
    }

    const int half = tid >> 7; // 0..1 (Split-K=2: 8 tiles each)
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(g_ptr);
    const float* wg_sc = reinterpret_cast<const float*>(g_ptr + g_sc_off);
    const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + g_su_off);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(u_ptr);
    const float* wu_sc = reinterpret_cast<const float*>(u_ptr + u_sc_off);
    const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + u_su_off);

    const int kt_beg = half * 8;
    const int kt_end = kt_beg + 8;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off);

    // Zero-spill tight loop (no #pragma unroll / double-buffer -> ~48 regs, 0 B LMEM, 33.05 us on S80!)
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
        const uint32_t xsu = x_sums[tok];
        const float xs = x_scales[tok];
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
#pragma unroll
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
            uint4 wg, wu;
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
            uint4 wd;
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

void imma_pack_u4_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                       int row_begin, int row_end) {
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
    static constexpr float kClip[3] = {1.0f, 0.82f, 0.70f};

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
            double best_mse = 1e30;
            for (int ci = 0; ci < 3; ++ci) {
                const float sc0 = (amax * kClip[ci]) / 7.5f;
                const float inv = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
                double wq_sum = 0.0, qq_sum = 0.0;
                uint32_t c_wsum = 0u;
                for (int c = 0; c < n_in; ++c) {
                    int qi = int(std::lroundf(row_f[c] * inv));
                    if (qi < -8) qi = -8;
                    else if (qi > 7) qi = 7;
                    cand_q[size_t(c)] = uint8_t(qi + 8);
                    c_wsum += uint32_t(qi + 8);
                    wq_sum += double(row_f[c]) * double(qi);
                    qq_sum += double(qi * qi);
                }
                if (qq_sum <= 0.0) continue;
                const float sc = float(wq_sum / qq_sum);
                double mse = 0.0;
                for (int c = 0; c < n_in; ++c) {
                    const double err = double(row_f[c]) - double(int(cand_q[size_t(c)]) - 8) * double(sc);
                    mse += err * err;
                }
                if (mse < best_mse) {
                    best_mse = mse;
                    best_scale = sc;
                    best_wsum = c_wsum;
                    std::memcpy(q.data(), cand_q.data(), size_t(n_in));
                }
            }
        } else {
            std::memset(q.data(), 8, size_t(n_in));
        }

        scales[r] = best_scale;
        wsums[r] = best_wsum;

        for (int kt = 0; kt < k128; ++kt) {
            const int kbase = kt * 128;
            const size_t tile_u4_base = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 64u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const int lane = (r16 << 2) | k4;
                uint32_t* out_p = dst_u32 + (tile_u4_base + size_t(lane)) * 4u;
                for (int p = 0; p < 4; ++p) {
                    const int off_e = kbase + (2 * p + 0) * 16 + k4 * 4;
                    const int off_o = kbase + (2 * p + 1) * 16 + k4 * 4;
                    uint32_t word = 0u;
                    for (int bi = 0; bi < 4; ++bi) {
                        const uint32_t lo = uint32_t(q[size_t(off_e + bi)] & 0xFu);
                        const uint32_t hi = uint32_t(q[size_t(off_o + bi)] & 0xFu);
                        word |= ((lo | (hi << 4)) << (8 * bi));
                    }
                    out_p[p] = word;
                }
            }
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

void imma_register_u4_dense(const ImmaU4DenseMeta& meta) {
    u4_dense_registry().insert(meta);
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

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float out_scale) {
    if (!w.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !y || !stream) return false;
    if (cx.n_in != w.n_in || cx.rows < 1 || cx.rows > 32) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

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

    const bool use_m4 = (n_pad >= 32768);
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
    return true;
}

bool imma_u4_dense_decode(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void* stream,
                          void* x_scratch, size_t x_scratch_bytes, const void* xq, float out_scale) {
    if (!w.base || (!x && !xq) || !y || !stream || !x_scratch || rows < 1 || rows > 32) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad)) return false;

    // Wave F2: Inline 2 KiB K=512 FP32 quant for rows==1 (sh_down 512->2048 -> 1 launch instead of 2!).
    if (rows == 1 && !xq && x && w.n_in == 512 && n_pad >= 2048 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        imma_u4_c64_fw256_inline_q512_r1_kernel<<<n_pad / 64, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const uint4*>(wb),
            reinterpret_cast<const float*>(wb + w.scales_off),
            reinterpret_cast<const uint32_t*>(wb + w.wsums_off),
            x, y, w.n_out, out_scale);
        return true;
    }

    // Wave H5: Inline FP32 (K=4096) 32x512T Split-K=2 U4 Decode for GDN ssm_out (31.46 us vs Q8_1 36.98 us,
    // higher precision by skipping Q8_1->U8 double-quant!).
    if (rows >= 1 && rows <= 2 && !xq && x && w.n_in == 4096 && n_pad >= 1024 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        auto st = static_cast<cudaStream_t>(stream);
        if (rows == 1) {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel<<<n_pad / 64, 512, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, out_scale);
        } else {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel<<<n_pad / 64, 512, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        }
        return true;
    }

    // Wave F3/F5.1/G3: Inline 4.5 KiB/row K=4096 Q8_1 -> SMEM sx[R*1024] for rows in {1, 2}
    // Wave G3 upgrades n_pad >= 1024 to 32x512T Split-K=2 (16,384 threads: 48.70 -> 36.98 us!).
    // (rows >= 3 uses 1x fast_quant + Native IMMA Tensor Core for higher ALU throughput!)
    if (rows >= 1 && rows <= 2 && xq && w.n_in == 4096 && n_pad >= 64 &&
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
    if (!imma_quant_compact_u8(x, xq, w.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);
}

bool imma_u4_dense_decode_mulsig(const ImmaU4DenseMeta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale) {
    if (!w.base || !att || !qg || !y || !stream || rows < 1 || rows > 2) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (w.n_in != 4096 || n_pad < 1024 || !imma_u4_eligible_shape(w.n_in, n_pad)) return false;
    if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) return false;
    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    auto st = static_cast<cudaStream_t>(stream);
    if (rows == 1) {
        imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel<<<n_pad / 64, 512, 0, st>>>(
            w_u4, w_sc, w_su, att, qg, y, w.n_out, out_scale);
    } else {
        imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel<<<n_pad / 64, 512, 0, st>>>(
            w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
    }
    return true;
}

bool imma_u4_shared_gate_up_swiglu(const ImmaU4DenseMeta& w_gate, const ImmaU4DenseMeta& w_up,
                                   const float* x, const void* xq, float* h_buf,
                                   int rows, float clamp_limit,
                                   void* x_scratch, size_t x_scratch_bytes, void* stream,
                                   float gate_scale, float up_scale,
                                   const ImmaCompactX* prequant_x) {
    if (!w_gate.base || !w_up.base || (!x && !xq && !prequant_x) || !h_buf || !stream) return false;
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
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad)) return false;

    const auto xl = make_u4_x_tiled_layout(w.n_in, rows);
    if (scratch_bytes < xl.total_bytes) return false;

    auto* sb = static_cast<uint8_t*>(scratch);
    auto* x_tiles = reinterpret_cast<uint4*>(sb);
    auto* x_scales = reinterpret_cast<float*>(sb + xl.scales_off);
    auto* x_sums = reinterpret_cast<uint32_t*>(sb + xl.sums_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    quantize_x_u4_perrow_tiled_kernel<false><<<xl.rows_pad8, 128, 0, st>>>(
        x, nullptr, x_tiles, x_scales, x_sums, w.n_in, rows, xl.k128);

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);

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
                        const ImmaU4InlineRoute* inline_route) {
    if (!d_slots_layer || (!d_ids && !inline_route) || (!xn && !prequant_x) || !h_buf || !d_buf || !stream) return false;
    if (n < 1 || n > 31 || n_used < 1) return false;
    if (!imma_u4_eligible_shape(info.n_embd, info.n_ff) || !imma_u4_eligible_shape(info.n_ff, info.n_embd))
        return false;

    const int rr = n * n_used;
    const bool append_sh =
        shared_append && shared_append->w_gate && shared_append->w_up && shared_append->w_down &&
        shared_append->w_gate->base && shared_append->w_up->base && shared_append->w_down->base &&
        shared_append->sh_h_buf && shared_append->sh_out &&
        shared_append->w_gate->n_in == info.n_embd && shared_append->w_gate->n_out == info.n_ff &&
        shared_append->w_up->n_in == info.n_embd && shared_append->w_up->n_out == info.n_ff &&
        shared_append->w_down->n_in == info.n_ff && shared_append->w_down->n_out == info.n_embd &&
        info.n_ff == 512 &&
        (((reinterpret_cast<uintptr_t>(h_buf) | reinterpret_cast<uintptr_t>(shared_append->sh_h_buf)) & 15u) == 0u);
    if (shared_append && !append_sh) return false;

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

    // Wave H1a: 16x(rr+n)x256T SK2 Gate+Up (with optional inline Top-8!) + 8x(rr+n)x512T MoE Down!
    const bool use_sk2_gu =
        (info.n_embd == 2048 && info.n_ff == 512 && n_used == 8 &&
         (((reinterpret_cast<uintptr_t>(cx.x_u32) | reinterpret_cast<uintptr_t>(h_buf)) & 15u) == 0u));
    if (do_inline_route && !use_sk2_gu) return false;

    if (use_sk2_gu) {
        const int y_cnt = append_sh ? (rr + n) : rr;
        const uint8_t* sh_g = append_sh ? static_cast<const uint8_t*>(shared_append->w_gate->base) : nullptr;
        const size_t sh_g_sc = append_sh ? shared_append->w_gate->scales_off : 0u;
        const size_t sh_g_su = append_sh ? shared_append->w_gate->wsums_off : 0u;
        const uint8_t* sh_u = append_sh ? static_cast<const uint8_t*>(shared_append->w_up->base) : nullptr;
        const size_t sh_u_sc = append_sh ? shared_append->w_up->scales_off : 0u;
        const size_t sh_u_su = append_sh ? shared_append->w_up->wsums_off : 0u;
        float* sh_h = append_sh ? shared_append->sh_h_buf : nullptr;
        const float sh_cl = append_sh ? shared_append->clamp_limit : 0.0f;
        const float sh_gs = append_sh ? shared_append->gate_scale : 1.0f;
        const float sh_us = append_sh ? shared_append->up_scale : 1.0f;

        if (append_sh) {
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
            if ((info.n_embd & 255) == 0) {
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
    }

    const bool smem_x512 = (info.n_embd == 2048) && ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u);
    if (append_sh) {
        const int y_cnt = rr + n;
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
