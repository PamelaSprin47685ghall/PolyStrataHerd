#include "grouped.hpp"
#include "decode.hpp"

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
using hipStream_t = cudaStream_t;
#define hipGetLastError cudaGetLastError
#define hipSuccess cudaSuccess
#define hipGetErrorString cudaGetErrorString
#else
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#endif
#include <strata/quant/strata-quant-common.h>
#include "s26_tsum.cuh"
#include "epilogue.cuh"
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include "herd_rocm_compat.cuh"
#endif

#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace herd::grouped_moe {
namespace {
using strata::kernels::MmvqIds;

void check_launch(const char* operation) {
    if (const auto error = hipGetLastError(); error != hipSuccess) {
        std::fprintf(stderr, "grouped-moe: %s: %s\n", operation, hipGetErrorString(error));
        std::abort();
    }
}

__device__ __forceinline__ int dot4(int q, int x, int acc) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    return __dp4a(q, x, acc);
#else
    return __builtin_amdgcn_sdot4(q, x, acc, false);
#endif
}

__device__ __forceinline__ int dot4(int q, int x) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    return dot4(q, x, 0);
#else
    int sum;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(sum) : "v"(q), "v"(x));
    return sum;
#endif
}

__device__ __forceinline__ unsigned word2(const void* ptr, int i) {
#if defined(__MUSA_BUILD__) || defined(__CUDA_ARCH__)
    // Branchless dual 16-bit load: on MUSA, every caller of word2() accesses quant blocks
    // with sizeof(Block) % 4 == 2 (Q8_0=34, IQ2_S=82, IQ3_S=110, Q6_K=210), so a runtime
    // (ptr & 3u) == 0 branch diverges 50/50 inside every 128-lane wave; branchless stays uniform.
    const auto* halves = static_cast<const uint16_t*>(ptr) + 2 * i;
    return unsigned(halves[0]) | (unsigned(halves[1]) << 16);
#else
    using UnalignedWord = unsigned __attribute__((aligned(2)));
    return static_cast<const UnalignedWord*>(ptr)[i];
#endif
}

__device__ __forceinline__ int word4(const void* ptr, int i) {
    return static_cast<const int*>(ptr)[i];
}

namespace ts = strata::kernels::s26ts;

// Hash assignments in LDS, then prefix-sum occupancy and row counts in
// parallel. The slot list is rebuilt from the current IDs on graph replay.
__global__ void group_assignments(const int32_t* ids, int count, Groups* groups) {
    constexpr int buckets = 2 * max_assignments, lanes = 32;
    __shared__ int keys[buckets];
    __shared__ unsigned lengths[buckets], starts[buckets], totals[buckets / lanes];
    const int t = int(threadIdx.x), lane = t % lanes, wave = t / lanes;
    keys[t] = -1;
    lengths[t] = 0;
    __syncthreads();
    int bucket = 0;
    unsigned rank = 0;
    if (t < count) {
        const int e = ids[t];
        bucket = e & (buckets - 1);
        while (true) {
            const int old = atomicCAS(keys + bucket, -1, e);
            if (old == -1 || old == e) break;
            bucket = (bucket + 1) & (buckets - 1);
        }
        rank = atomicAdd(lengths + bucket, 1u);
    }
    __syncthreads();
    // Both prefix sums are <= 128, so the low half cannot carry into
    // the occupied-bucket count in the high half.
    const unsigned len = lengths[t], value = len ? (1u << 16) | len : 0;
    unsigned inclusive = value;
#if defined(__MUSA_BUILD__)
    __shared__ unsigned s_scan[buckets];
    const int rbase = t - lane;
    s_scan[t] = inclusive;
    __syncthreads();
#pragma unroll
    for (int step = 1; step < lanes; step *= 2) {
        const unsigned prev = lane >= step ? s_scan[rbase + lane - step] : 0u;
        __syncthreads();
        if (lane >= step) inclusive += prev;
        s_scan[t] = inclusive;
        __syncthreads();
    }
#else
#pragma unroll
    for (int step = 1; step < lanes; step *= 2) {
#if defined(__CUDA_ARCH__)
        const unsigned prev = __shfl_up_sync(0xffffffffu, inclusive, step, lanes);
#else
        const unsigned prev = __shfl_up(inclusive, step, lanes);
#endif
        if (lane >= step) inclusive += prev;
    }
#endif
    if (lane == lanes - 1) totals[wave] = inclusive;
    __syncthreads();
    unsigned start = inclusive - value;
#pragma unroll
    for (int i = 0; i < buckets / lanes - 1; ++i)
        if (i < wave) start += totals[i];
    if (t == buckets - 1) groups->count = (start + value) >> 16;
    if (len) {
        starts[t] = start & 0xffffu;
        const unsigned g = start >> 16;
        groups->expert[g] = keys[t];
        groups->size[g] = len;
        groups->start[g] = start & 0xffffu;
    }
    __syncthreads();
    if (t < count) groups->slots[starts[bucket] + rank] = t;
}

// Both IQ3 tables and both IQ2 tables have positive odd bytes. Apply a
// nibble's signs to four bytes without a cross-byte borrow or carry.
__device__ __forceinline__ int signed_grid(unsigned grid, unsigned nibble) {
    const unsigned ones = (nibble * 0x00204081u) & 0x01010101u;
    return int((grid ^ (ones * 255u)) + ones);
}

__device__ __forceinline__ unsigned parity_signs(unsigned code) {
    code &= 127u;
    return code | ((__popc(code) & 1u) << 7);
}

template<int Type> struct Weight;

template<int Type, typename BlockType> struct IqWeight {
    using Block = BlockType;
    static constexpr int lanes_per_block = 8, k = 256, waves = 1;
    int q[8], scale;
    float d;

    __device__ static IqWeight load(const Block& w, int part, const uint32_t* grid) {
        IqWeight a;
        a.d = __half2float(w.d);
        if constexpr (Type == 18 || Type == 21) {
            unsigned signs;
            int high = 0;
            if constexpr (Type == 18) {
                signs = word2(w.qs, 16 + part);
                a.scale = signs >> 28;
            } else {
                signs = word2(w.signs, part);
                high = w.qh[part];
                a.scale = 1 + 2 * ((w.scales[part / 2] >> (4 * (part & 1))) & 15);
            }
            const unsigned lo = word2(w.qs, 2 * part), hi = word2(w.qs, 2 * part + 1);
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const unsigned code = (j < 4 ? lo : hi) >> (8 * (j & 3));
                const unsigned s = Type == 18 ? parity_signs(signs >> (7 * (j / 2))) : (signs >> (4 * j));
                a.q[j] = signed_grid(grid[(code & 255u) | (((high >> j) & 1) << 8)], s & 15u);
                a.q[j + 1] = signed_grid(grid[((code >> 8) & 255u) | (((high >> (j + 1)) & 1) << 8)], (s >> 4) & 15u);
            }
        } else {
            a.scale = w.scales[part];
            unsigned indices = 0, signs = 0, high = 0;
            if constexpr (Type == 22) {
                indices = word2(w.qs, part);
                signs = word2(w.qs, 8 + part);
                high = w.qh[part];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint64_t codes;
                unsigned s;
                if constexpr (Type == 17) {
                    const unsigned code = w.qs[4 * part + j];
                    codes = iq2xs_grid[code & 511u];
                    s = parity_signs(code >> 9);
                } else {
                    codes = iq2s_grid[((indices >> (8 * j)) & 255u) | (((high >> (2 * j)) & 3u) << 8)];
                    s = signs >> (8 * j);
                }
                a.q[2 * j] = signed_grid(unsigned(codes), s & 15u);
                a.q[2 * j + 1] = signed_grid(unsigned(codes >> 32), (s >> 4) & 15u);
            }
        }
        return a;
    }

    template<bool Accumulate = false>
    __device__ float apply(const block_q8_1* x, int part, float acc = 0.0f) const {
        const auto& b = x[part];
        int sum = 0;
        if constexpr (Type == 17 || Type == 22) {
            int hi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sum = dot4(q[j], word4(b.qs, j), sum);
                hi = dot4(q[j + 4], word4(b.qs, j + 4), hi);
            }
            sum = (sum * (scale & 15) + hi * (scale >> 4) + (sum + hi) / 2) / 4;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sum = dot4(q[j], word4(b.qs, j), sum);
            if constexpr (Type == 18) sum = (scale * sum + sum / 2) / 2;
            else sum *= scale;
        }
        const float scale = d * __low2float(b.ds);
        if constexpr (Accumulate) return fmaf(scale, float(sum), acc);
        else return scale * float(sum);
    }
};

template<> struct Weight<17> : IqWeight<17, block_iq2_xs> {};
template<> struct Weight<18> : IqWeight<18, block_iq3_xxs> {};
template<> struct Weight<21> : IqWeight<21, block_iq3_s> {};
template<> struct Weight<22> : IqWeight<22, block_iq2_s> {};

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include "inkling_weights.cuh"
#endif

__device__ __forceinline__ void unpack_k_scale_min(const uint8_t* scales8, int bq8_offset,
                                                   uint8_t (&sc)[2], uint8_t (&m)[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    const uint16_t a0 = uint16_t(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    const uint16_t a1 = uint16_t(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
    sc[0] = uint8_t(a0 & 0xffu);
    sc[1] = uint8_t(a0 >> 8);
    m[0] = uint8_t(a1 & 0xffu);
    m[1] = uint8_t(a1 >> 8);
}

template<> struct Weight<12> {
    using Block = block_q4_K;
    static constexpr int lanes_per_block = 16;
    struct XCache {
        int u0[2], u1[2];
#if defined(__MUSA_BUILD__)
        float d8[2], s8[2];
#else
        int sumu[2];
        float d8[2];
#endif
    };
    int q0, q1;
    uint8_t sc[2], m[2];
    float2 dm;
    __device__ static Weight load(const Block& w, int part, const uint32_t*) {
        Weight r;
        const int bq8_offset = 2 * (part >> 2);
        const int p = part & 3;
#if defined(__MUSA_BUILD__)
        // block_q4_K is 144 B (16-byte aligned; scales@+4, qs@+16 -> 32-bit aligned).
        const uint32_t* bl = reinterpret_cast<const uint32_t*>(w.qs + 16 * bq8_offset);
        r.q0 = int(bl[p]);
        r.q1 = int(bl[p + 4]);
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(w.scales);
        uint32_t a0, a1;
        if (bq8_offset < 4) {
            a0 = (sp[0] >> (8 * bq8_offset)) & 0x3f3fu;
            a1 = (sp[1] >> (8 * bq8_offset)) & 0x3f3fu;
        } else {
            const int sh = 8 * (bq8_offset - 4);
            a0 = ((sp[2] >> sh) & 0x0f0fu) | ((sp[0] >> (sh + 2)) & 0x3030u);
            a1 = ((sp[2] >> (sh + 4)) & 0x0f0fu) | ((sp[1] >> (sh + 2)) & 0x3030u);
        }
        r.sc[0] = uint8_t(a0 & 0xffu);
        r.sc[1] = uint8_t(a0 >> 8);
        r.m[0] = uint8_t(a1 & 0xffu);
        r.m[1] = uint8_t(a1 >> 8);
#else
        const unsigned char* base = w.qs + 16 * bq8_offset + 4 * p;
        r.q0 = int(word2(base, 0));
        r.q1 = int(word2(base + 16, 0));
        unpack_k_scale_min(w.scales, bq8_offset, r.sc, r.m);
#endif
        r.dm = __half22float2(w.dm);
        return r;
    }
    __device__ __forceinline__ static XCache load_x(const block_q8_1* x, int part) {
        XCache c;
        const int bq8_offset = 2 * (part >> 2);
        const int p = part & 3;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto& bx = x[bq8_offset + i];
            c.u0[i] = word4(bx.qs, p);
            c.u1[i] = word4(bx.qs, p + 4);
#if defined(__MUSA_BUILD__)
            // On MTT S80 (1.33 TOPS __dp4a), reuse precomputed Q8_1 block sum ds.y on p == 0
            // across the 4 lanes owning each 32-elem subblock to cut 33% of __dp4a instructions.
            const float2 ds = __half22float2(bx.ds);
            c.d8[i] = ds.x;
            c.s8[i] = (p == 0) ? ds.y : 0.0f;
#else
            c.sumu[i] = dot4(0x01010101, c.u1[i], dot4(0x01010101, c.u0[i], 0));
            c.d8[i] = __low2float(bx.ds);
#endif
        }
        return c;
    }
    __device__ __forceinline__ float apply_x(const XCache& c) const {
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v0 = (q0 >> (4 * i)) & 0x0f0f0f0f;
            const int v1 = (q1 >> (4 * i)) & 0x0f0f0f0f;
            const int dot1 = dot4(v1, c.u1[i], dot4(v0, c.u0[i], 0));
            sumf_d += c.d8[i] * float(dot1 * int(sc[i]));
#if defined(__MUSA_BUILD__)
            sumf_m += c.s8[i] * float(m[i]);
#else
            sumf_m += c.d8[i] * float(c.sumu[i] * int(m[i]));
#endif
        }
        return dm.x * sumf_d - dm.y * sumf_m;
    }
    __device__ float apply(const block_q8_1* x, int part) const {
        return apply_x(load_x(x, part));
    }
};

template<> struct Weight<13> {
    using Block = block_q5_K;
    static constexpr int lanes_per_block = 16;
    struct XCache {
        int u0[2], u1[2];
#if defined(__MUSA_BUILD__)
        float d8[2], s8[2];
#else
        int sumu[2];
        float d8[2];
#endif
    };
    int ql0, ql1, qh0, qh1;
    uint8_t sc[2], m[2];
    float2 dm;
    __device__ static Weight load(const Block& w, int part, const uint32_t*) {
        Weight r;
        const int bq8_offset = 2 * (part >> 2);
        const int p = part & 3;
#if defined(__MUSA_BUILD__)
        // block_q5_K is 176 B (16-byte aligned; scales@+4, qh@+16, qs@+48 -> 32-bit aligned).
        const uint32_t* bl = reinterpret_cast<const uint32_t*>(w.qs + 16 * bq8_offset);
        const uint32_t* bh = reinterpret_cast<const uint32_t*>(w.qh);
        r.ql0 = int(bl[p]);
        r.ql1 = int(bl[p + 4]);
        r.qh0 = int(bh[p] >> bq8_offset);
        r.qh1 = int(bh[p + 4] >> bq8_offset);
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(w.scales);
        uint32_t a0, a1;
        if (bq8_offset < 4) {
            a0 = (sp[0] >> (8 * bq8_offset)) & 0x3f3fu;
            a1 = (sp[1] >> (8 * bq8_offset)) & 0x3f3fu;
        } else {
            const int sh = 8 * (bq8_offset - 4);
            a0 = ((sp[2] >> sh) & 0x0f0fu) | ((sp[0] >> (sh + 2)) & 0x3030u);
            a1 = ((sp[2] >> (sh + 4)) & 0x0f0fu) | ((sp[1] >> (sh + 2)) & 0x3030u);
        }
        r.sc[0] = uint8_t(a0 & 0xffu);
        r.sc[1] = uint8_t(a0 >> 8);
        r.m[0] = uint8_t(a1 & 0xffu);
        r.m[1] = uint8_t(a1 >> 8);
#else
        const unsigned char* base_l = w.qs + 16 * bq8_offset + 4 * p;
        const unsigned char* base_h = w.qh + 4 * p;
        r.ql0 = int(word2(base_l, 0));
        r.ql1 = int(word2(base_l + 16, 0));
        r.qh0 = int(word2(base_h, 0) >> bq8_offset);
        r.qh1 = int(word2(base_h + 16, 0) >> bq8_offset);
        unpack_k_scale_min(w.scales, bq8_offset, r.sc, r.m);
#endif
        r.dm = __half22float2(w.dm);
        return r;
    }
    __device__ __forceinline__ static XCache load_x(const block_q8_1* x, int part) {
        XCache c;
        const int bq8_offset = 2 * (part >> 2);
        const int p = part & 3;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto& bx = x[bq8_offset + i];
            c.u0[i] = word4(bx.qs, p);
            c.u1[i] = word4(bx.qs, p + 4);
#if defined(__MUSA_BUILD__)
            // Reuse precomputed Q8_1 block sum ds.y on p == 0 (zero __dp4a sumu).
            const float2 ds = __half22float2(bx.ds);
            c.d8[i] = ds.x;
            c.s8[i] = (p == 0) ? ds.y : 0.0f;
#else
            c.sumu[i] = dot4(0x01010101, c.u0[i], dot4(0x01010101, c.u1[i], 0));
            c.d8[i] = __low2float(bx.ds);
#endif
        }
        return c;
    }
    __device__ __forceinline__ float apply_x(const XCache& c) const {
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v0 = ((ql0 >> (4 * i)) & 0x0f0f0f0f) | (((qh0 >> i) << 4) & 0x10101010);
            const int v1 = ((ql1 >> (4 * i)) & 0x0f0f0f0f) | (((qh1 >> i) << 4) & 0x10101010);
            const int dot1 = dot4(v0, c.u0[i], dot4(v1, c.u1[i], 0));
            sumf_d += c.d8[i] * float(dot1 * int(sc[i]));
#if defined(__MUSA_BUILD__)
            sumf_m += c.s8[i] * float(m[i]);
#else
            sumf_m += c.d8[i] * float(c.sumu[i] * int(m[i]));
#endif
        }
        return dm.x * sumf_d - dm.y * sumf_m;
    }
    __device__ float apply(const block_q8_1* x, int part) const {
        return apply_x(load_x(x, part));
    }
};

template<> struct Weight<14> {
    using Block = block_q6_K;
    static constexpr int lanes_per_block = 32;
    struct XCache {
        int u[2], sumu32[2];
        float d8[2];
    };
    int vl, vh;
    int8_t sc0, sc1;
    float d;
    __device__ static Weight load(const Block& w, int part, const uint32_t*) {
        Weight r;
        const int vh_shift = 2 * ((part & 15) >> 3);
        r.vl = int(word2(w.ql, part));
        r.vh = int(word2(w.qh, 8 * (part >> 4) + (part & 7)) >> vh_shift);
        const int sc_off = 8 * (part >> 4) + ((part & 15) >> 2);
        r.sc0 = w.scales[sc_off];
        r.sc1 = w.scales[sc_off + 4];
        r.d = __half2float(w.d);
        return r;
    }
    __device__ __forceinline__ static XCache load_x(const block_q8_1* x, int part) {
        XCache c;
        const int bq8_offset = 4 * (part >> 4) + ((part & 15) >> 3);
        const int p = part & 7;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto& bx = x[bq8_offset + 2 * i];
            c.u[i] = word4(bx.qs, p);
#if defined(__MUSA_BUILD__)
            // BIT-EXACT signed 4-byte sum via fast integer ALU (eliminates slow 1.33 TOPS __dp4a).
            const uint32_t xu = static_cast<uint32_t>(c.u[i]) ^ 0x80808080u;
            const uint32_t s = (xu & 0x00FF00FFu) + ((xu >> 8) & 0x00FF00FFu);
            c.sumu32[i] = 32 * (static_cast<int>((s & 0xFFFFu) + (s >> 16)) - 512);
#else
            c.sumu32[i] = 32 * dot4(0x01010101, c.u[i], 0);
#endif
            c.d8[i] = __low2float(bx.ds);
        }
        return c;
    }
    __device__ __forceinline__ float apply_x(const XCache& c) const {
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            const int dp = dot4(vil | vih, c.u[i], 0) - c.sumu32[i];
            const int sc = i == 0 ? int(sc0) : int(sc1);
            sumf += c.d8[i] * float(dp * sc);
        }
        return d * sumf;
    }
    __device__ float apply(const block_q8_1* x, int part) const {
        return apply_x(load_x(x, part));
    }
};

// Preserve the native Q2_K 16-part block and four-wave K partition.
template<> struct Weight<10> {
    using Block = block_q2_K;
    static constexpr int lanes_per_block = 16, k = 256, waves = 4;
    int q, scales;
    float2 dm;
    __device__ static Weight load(const Block& w, int part, const uint32_t*) {
        // Four scales in alternating bytes, with the half-block offset.
        const int s = (part & 8) + ((part & 7) >> 2);
        const unsigned packed = unsigned(w.scales[s]) | (unsigned(w.scales[s + 2]) << 8) |
                                (unsigned(w.scales[s + 4]) << 16) | (unsigned(w.scales[s + 6]) << 24);
        return {word4(w.qs, part), int(packed), __half22float2(w.dm)};
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(__MUSA_BUILD__)
    // The correction dots differ only by a small integer scale. Take the
    // byte sum once and keep each projection's original FP accumulators.
    __device__ static float2 pair(const Weight& g, const Weight& u, const block_q8_1* x, int part) {
        int gq = g.q, gs = g.scales, uq = u.q, us = u.scales;
#if defined(__HIP_PLATFORM_AMD__)
        asm("" : "+v"(gq), "+v"(gs), "+v"(uq), "+v"(us));
#endif
        x += 4 * (part / 8);
        float gd = 0, gm = 0, ud = 0, um = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int a = word4(x[j].qs, part & 7);
            const float dx = __low2float(x[j].ds);
            const int sum = dot4(0x01010101, a, 0);
            const unsigned sg = (unsigned(gs) >> (8 * j)) & 255u, su = (unsigned(us) >> (8 * j)) & 255u;
            gd += dx * (dot4((gq >> (2 * j)) & 0x03030303, a) * int(sg & 15u));
            ud += dx * (dot4((uq >> (2 * j)) & 0x03030303, a) * int(su & 15u));
            gm += dx * (sum * int(sg >> 4));
            um += dx * (sum * int(su >> 4));
        }
        return {g.dm.x * gd - g.dm.y * gm, u.dm.x * ud - u.dm.y * um};
    }
#endif
    template<bool Hoisted = false>
    __device__ float apply(const block_q8_1* x, int part) const {
        int packed_q = q, packed_scales = scales;
#if defined(__HIP_PLATFORM_AMD__)
        // Keep packed weights live across rows, not their expanded masks.
        if constexpr (Hoisted) asm("" : "+v"(packed_q), "+v"(packed_scales));
#endif
        x += 4 * (part / 8);
        float d = 0.0f, m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int a = word4(x[j].qs, part & 7);
            const float dx = __low2float(x[j].ds);
            const unsigned sc = (unsigned(packed_scales) >> (8 * j)) & 255u;
            d += dx * (dot4((packed_q >> (2 * j)) & 0x03030303, a) * int(sc & 15u));
            m += dx * dot4(int((sc >> 4) * 0x01010101u), a);
        }
        return dm.x * d - dm.y * m;
    }
};

template<> struct Weight<8> {
    using Block = block_q8_0;
    int q0, q1;
    float d;
    template<bool Fast = false>
    __device__ static Weight load(const Block& w, int part, const uint32_t*) {
        if constexpr (Fast) return {int(word2(w.qs, 2 * part)), int(word2(w.qs, 2 * part + 1)), __half2float(w.d)};
        const auto* p = reinterpret_cast<const uint16_t*>(w.qs) + 4 * part;
        return {int(unsigned(p[0]) | (unsigned(p[1]) << 16)), int(unsigned(p[2]) | (unsigned(p[3]) << 16)), __half2float(w.d)};
    }

    // Using the first dot as a three-operand instruction helps the short
    // projection; the wide schedule uses the compiler's accumulating form.
    template<bool Fast = false>
    __device__ float apply(int x0, int x1, float dx) const {
        if constexpr (Fast) return (d * dx) * float(dot4(q1, x1, dot4(q0, x0)));
        else return (d * dx) * float(dot4(q1, x1, dot4(q0, x0, 0)));
    }
    __device__ float apply(const block_q8_1* x, int part) const {
        return apply<true>(word4(x->qs, 2 * part), word4(x->qs, 2 * part + 1), __low2float(x->ds));
    }
};

struct Matrix {
    const block_q8_0* w;
    float* y;
    int n;
};

// Adjacent outputs reuse each activation load. Chunk the activation rows
// so the working set of accumulators fits alongside the preloaded weights.
template<int R, int N, int NB = 0, bool Head = false, int Chunk = 0, bool Pack = false>
__global__ void __launch_bounds__(128, 4) batched_q8(Matrix a, Matrix b, const block_q8_1* x, int blocks) {
    int output = int(blockIdx.x);
    if constexpr (!Head) {
        const int tiles_a = (a.n - 1) / N + 1;
        if (output >= tiles_a) { output -= tiles_a; a = b; }
    }
    output *= N;
    const int tid = int(threadIdx.x), lane = tid % 32, part = tid % 4, k0 = tid / 4;
    const int nb = NB ? NB : blocks;
    const auto* w = a.w + size_t(output) * nb;
    const int tail = Head ? N - 1 : a.n - output - 1;
    constexpr int chunk = Chunk ? Chunk :
#if defined(__HIP_PLATFORM_AMD__)
        // Smaller row chunks reduce LDS at the cost of more passes.
        Head && R >= 9 && R <= 10 ? 2 : N == 3 && R >= 10 && R <= 12 ? 4 :
#elif defined(__MUSA_BUILD__)
        // MUSA mp_21 has 28 KiB SMEM/MP; keep N>=4 tiles at <=8 KiB for 3x occupancy.
        N >= 4 && R > 4 ? 4 :
#endif
        Head && R > 8 ? 4 : N == 1 || R <= 8 ? R : (R + 1) / 2;
    [[maybe_unused]] constexpr int per_wave = (chunk + 3) / 4, P = ts::pow2_ceil(per_wave * N);
    static_assert(!Pack || (N == 4 && NB == 64));
    __shared__ float partial[Pack ? 1 : chunk][Pack ? 1 : N][Pack ? 1 : 128];
    // Put the four columns side by side so LDS can move them in 128-bit
    // vectors. The four logical K waves still fold in the same order.
    __shared__ float4 packed[Pack ? chunk : 1][Pack ? 128 : 1];
    Weight<8> early[N], late[N];
    if constexpr (NB == 64) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            early[j] = Weight<8>::load(w[min(j, tail) * nb + k0], part, nullptr);
            late[j] = Weight<8>::load(w[min(j, tail) * nb + k0 + 32], part, nullptr);
        }
    }
    Weight<8> wide[NB == 128 ? 4 : 1][N];
    if constexpr (NB == 128) {
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int j = 0; j < N; ++j)
                wide[k][j] = Weight<8>::load(w[min(j, tail) * nb + k0 + k * 32], part, nullptr);
    }
    [[maybe_unused]] constexpr int row_unroll = R >= 12 && R <= 14 ? 4 : 2;
    for (int begin = 0; begin < R; begin += chunk) {
        if constexpr (NB == 64) {
#pragma clang loop unroll_count(row_unroll)
            for (int i = 0; i < chunk; ++i) {
                if (R % chunk == 0 || begin + i < R) {
                    const auto* q = x + (begin + i) * nb + k0;
                    const auto* z = q + 32;
                    const int x0 = word4(q->qs, 2 * part), x1 = word4(q->qs, 2 * part + 1);
                    const int z0 = word4(z->qs, 2 * part), z1 = word4(z->qs, 2 * part + 1);
                    const float dx = __low2float(q->ds), dz = __low2float(z->ds);
                    float sums[N];
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        float acc = 0;
                        acc += early[j].apply(x0, x1, dx);
                        acc += late[j].apply(z0, z1, dz);
                        if constexpr (Pack) sums[j] = acc;
                        else partial[i][j][tid] = acc;
                    }
                    if constexpr (Pack) packed[i][tid] = {sums[0], sums[1], sums[2], sums[3]};
                }
            }
        } else if constexpr (NB == 128) {
#pragma clang loop unroll_count(2)
            for (int i = 0; i < chunk; ++i) {
                if (R % chunk == 0 || begin + i < R) {
                    const auto* q = x + (begin + i) * nb + k0;
                    float acc[N] = {};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const auto& b = q[k * 32];
                        const int x0 = word4(b.qs, 2 * part), x1 = word4(b.qs, 2 * part + 1);
                        const float dx = __low2float(b.ds);
#pragma unroll
                        for (int j = 0; j < N; ++j) acc[j] += wide[k][j].apply(x0, x1, dx);
                    }
#pragma unroll
                    for (int j = 0; j < N; ++j) partial[i][j][tid] = acc[j];
                }
            }
        } else {
            float acc[chunk][N] = {};
            for (int k = k0; k < nb; k += 32) {
                Weight<8> ws[N];
#pragma unroll
                for (int j = 0; j < N; ++j) ws[j] = Weight<8>::load(w[min(j, tail) * nb + k], part, nullptr);
#pragma unroll
                for (int i = 0; i < chunk; ++i) {
                    if (begin + i < R) {
                        const auto& q = x[(begin + i) * nb + k];
                        const int x0 = word4(q.qs, 2 * part), x1 = word4(q.qs, 2 * part + 1);
                        const float dx = __low2float(q.ds);
#pragma unroll
                        for (int j = 0; j < N; ++j) acc[i][j] += ws[j].apply(x0, x1, dx);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < chunk; ++i)
#pragma unroll
                for (int j = 0; j < N; ++j) partial[i][j][tid] = acc[i][j];
        }
        __syncthreads();
#if defined(__MUSA_BUILD__)
        // Wave 12: zero-shfl SMEM reduction replacing ts::tsum<P> (__shfl_xor_sync) on MTT S80.
        __shared__ float s_q8red[128];
        const int rbase = (tid >> 5) << 5;
        for (int i0 = 0; i0 < chunk; i0 += 4) {
            const int i = i0 + (tid >> 5);
            const bool active_row = (i < chunk) && (begin + i < R);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                float v = 0.0f;
                if (active_row) {
                    if constexpr (Pack) {
                        const float4* p = &packed[i][lane];
                        const float4 a4 = p[0], b4 = p[32], c4 = p[64], d4 = p[96];
                        if (j == 0) v = ((a4.x + b4.x) + c4.x) + d4.x;
                        else if (j == 1) v = ((a4.y + b4.y) + c4.y) + d4.y;
                        else if (j == 2) v = ((a4.z + b4.z) + c4.z) + d4.z;
                        else v = ((a4.w + b4.w) + c4.w) + d4.w;
                    } else {
                        const float* p = &partial[i][j][lane];
                        v = ((p[0] + p[32]) + p[64]) + p[96];
                    }
                }
                s_q8red[tid] = v;
                __syncthreads();
                if (lane < 16) s_q8red[rbase + lane] += s_q8red[rbase + lane + 16];
                __syncthreads();
                if (lane < 8)  s_q8red[rbase + lane] += s_q8red[rbase + lane + 8];
                __syncthreads();
                if (lane < 4)  s_q8red[rbase + lane] += s_q8red[rbase + lane + 4];
                __syncthreads();
                if (lane < 2)  s_q8red[rbase + lane] += s_q8red[rbase + lane + 2];
                __syncthreads();
                if (lane == 0 && active_row && output + j < a.n)
                    a.y[size_t(begin + i) * a.n + output + j] = s_q8red[rbase] + s_q8red[rbase + 1];
                __syncthreads();
            }
        }
#else
        const int first = tid / 32 * per_wave;
        if (first < chunk && begin + first < R) {
            float values[P] = {};
#pragma unroll
            for (int i = 0; i < per_wave; ++i) {
                if (first + i >= chunk || begin + first + i >= R) continue;
                if constexpr (Pack) {
                    const float4* p = &packed[first + i][lane];
                    const float4 a = p[0], b = p[32], c = p[64], d = p[96];
                    values[i * N + 0] = ((a.x + b.x) + c.x) + d.x;
                    values[i * N + 1] = ((a.y + b.y) + c.y) + d.y;
                    values[i * N + 2] = ((a.z + b.z) + c.z) + d.z;
                    values[i * N + 3] = ((a.w + b.w) + c.w) + d.w;
                } else {
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const float* p = &partial[first + i][j][lane];
                        values[i * N + j] = ((p[0] + p[32]) + p[64]) + p[96];
                    }
                }
            }
            const float result = ts::tsum<P>(values, lane);
            const int pos = ts::tsum_token<P>(lane), row = first + pos / N, col = pos % N;
            if (pos < per_wave * N && row < chunk && begin + row < R && output + col < a.n && lane == ts::tsum_lane<P>(pos))
                a.y[size_t(begin + row) * a.n + output + col] = result;
        }
        if (begin + chunk < R) __syncthreads();
#endif
    }
}

// IQ rows use one logical K wave. The short product has just 16 K lanes;
// pack two independent rows in a wave, dropping the all-zero upper half.
// A two-assignment tile keeps the singleton path small, while heavier
// groups reuse every decoded weight and consume as many tiles as needed.
template<int Type, int Lanes, int Outputs, int Blocks = 0>
__global__ void __launch_bounds__(128, 4) tiled_experts(MmvqIds ids, int nb, int n, int x_shift) {
    using W = Weight<Type>;
    const auto* groups = static_cast<const Groups*>(ids.group_buf);
    // The device-side group count bounds the grid stride. A smaller grid
    // avoids empty expert CTAs and amortizes the IQ lookup-table load.
    const int group_count = groups->count;
    if (int(blockIdx.y) >= group_count) return;
    const int tid = int(threadIdx.x), lane = tid % Lanes, part = lane % W::lanes_per_block;
    if constexpr (Blocks) nb = Blocks;
    constexpr int groups_per_block = 128 / Lanes, tile = groups_per_block * Outputs;
    const int out = int(blockIdx.x) * tile + (tid / Lanes) * Outputs;

    const int x_stride = int(ids.x_stride / sizeof(block_q8_1));
    const auto* x = static_cast<const block_q8_1*>(ids.x);
    constexpr int grid_words = Type == 18 ? 256 : Type == 21 || Type == 16 ? 512 :
                               Type == 19 || Type == 29 ? 2048 : 1;
    __shared__ uint32_t grid[grid_words];
#if defined(__MUSA_BUILD__)
    __shared__ float s_ra[128];
    __shared__ float s_rb[128];
#endif
    if constexpr (Type == 18 || Type == 21) {
        for (int i = tid; i < grid_words; i += 128) grid[i] = Type == 18 ? iq3xxs_grid[i] : iq3s_grid[i];
        __syncthreads();
    }
#if defined(__CUDA_ARCH__)
    if constexpr (Type == 16 || Type == 19 || Type == 29) {
        for (int i = tid; i < grid_words; i += 128) {
            if constexpr (Type == 16) grid[i] = unsigned(iq2xxs_grid[i / 2] >> (32 * (i & 1)));
            else grid[i] = iq1s_grid_gpu[i];
        }
        __syncthreads();
    }
#endif
    for (int g = int(blockIdx.y); g < group_count; g += int(gridDim.y)) {
        const auto* weights = reinterpret_cast<const typename W::Block*>(
            static_cast<const unsigned char*>(ids.table[groups->expert[g]]) + ids.offset);
        const int rows = groups->size[g];
        const auto* slots = groups->slots + groups->start[g];
        for (int row = 0; row < rows; row += 2) {
            const int slot0 = slots[row], slot1 = row + 1 < rows ? slots[row + 1] : slot0;
            const bool has_pair = row + 1 < rows;
            const auto* x0 = x + (x_shift >= 0 ? slot0 >> x_shift : slot0 / ids.x_every) * x_stride;
            const auto* x1 = x + (x_shift >= 0 ? slot1 >> x_shift : slot1 / ids.x_every) * x_stride;
#if defined(__MUSA_BUILD__)
            // Preserve lowest register count & highest MP occupancy (1 KiB SMEM -> 9-14 CTAs/MP).
            constexpr int logical_waves = Blocks && Blocks * W::lanes_per_block <= Lanes ? 1 : W::waves;
            const int base = tid - lane;
#pragma unroll
            for (int j = 0; j < Outputs; ++j) {
                const bool valid = out + j < n;
                float a = 0.0f, b = 0.0f;
                if (valid) {
                    const auto* w = weights + size_t(out + j) * nb;
#pragma unroll
                    for (int wave = 0; wave < logical_waves; ++wave) {
                        float wa = 0.0f, wb = 0.0f;
                        const int start = (wave * Lanes + lane) / W::lanes_per_block;
                        constexpr int stride = W::waves * 32 / W::lanes_per_block;
                        for (int k = start; k < nb; k += stride) {
                            const auto weight = W::load(w[k], part, grid);
                            wa += weight.apply(x0 + k * (W::k / 32), part);
                            if (has_pair) wb += weight.apply(x1 + k * (W::k / 32), part);
                        }
                        if (wave == 0) { a = wa; b = wb; }
                        else { a += wa; b += wb; }
                    }
                }
                s_ra[tid] = a;
                if (has_pair) s_rb[tid] = b;
                __syncthreads();
                if constexpr (Lanes == 32) {
                    if (lane < 8) {
                        s_ra[base + lane] = (s_ra[base + lane] + s_ra[base + lane + 8]) +
                                            (s_ra[base + lane + 16] + s_ra[base + lane + 24]);
                        if (has_pair) {
                            s_rb[base + lane] = (s_rb[base + lane] + s_rb[base + lane + 8]) +
                                                (s_rb[base + lane + 16] + s_rb[base + lane + 24]);
                        }
                    }
                    __syncthreads();
                    if (valid && lane == 0) {
                        ids.y[size_t(slot0) * ids.y_stride + out + j] = device::musa_smem_sum8(s_ra + base);
                        if (has_pair)
                            ids.y[size_t(slot1) * ids.y_stride + out + j] = device::musa_smem_sum8(s_rb + base);
                    }
                } else {
                    if (lane < 4) {
                        s_ra[base + lane] = (s_ra[base + lane] + s_ra[base + lane + 4]) +
                                            (s_ra[base + lane + 8] + s_ra[base + lane + 12]);
                        if (has_pair) {
                            s_rb[base + lane] = (s_rb[base + lane] + s_rb[base + lane + 4]) +
                                                (s_rb[base + lane + 8] + s_rb[base + lane + 12]);
                        }
                    }
                    __syncthreads();
                    if (valid && lane == 0) {
                        ids.y[size_t(slot0) * ids.y_stride + out + j] =
                            (s_ra[base] + s_ra[base + 1]) + (s_ra[base + 2] + s_ra[base + 3]);
                        if (has_pair)
                            ids.y[size_t(slot1) * ids.y_stride + out + j] =
                                (s_rb[base] + s_rb[base + 1]) + (s_rb[base + 2] + s_rb[base + 3]);
                    }
                }
                __syncthreads();
            }
#else
#pragma unroll
            for (int j = 0; j < Outputs; ++j) {
#if defined(__CUDA_ARCH__)
                // A 16-lane tile shares the warp shuffle mask with its neighbor.
                const bool valid = out + j < n;
                const auto* w = weights + size_t(valid ? out + j : n - 1) * nb;
#else
                if (out + j >= n) break;
                constexpr bool valid = true;
                const auto* w = weights + size_t(out + j) * nb;
#endif
                float a = 0, b = 0;
                constexpr int logical_waves = Blocks && Blocks * W::lanes_per_block <= Lanes ? 1 : W::waves;
#pragma unroll
                for (int wave = 0; wave < logical_waves; ++wave) {
                    float wa = 0, wb = 0;
                    const int start = (wave * Lanes + lane) / W::lanes_per_block;
                    constexpr int stride = W::waves * 32 / W::lanes_per_block;
                    for (int k = start; k < nb; k += stride) {
                        const auto weight = W::load(w[k], part, grid);
                        wa += weight.apply(x0 + k * (W::k / 32), part);
                        if (has_pair) wb += weight.apply(x1 + k * (W::k / 32), part);
                    }
                    if (wave == 0) { a = wa; b = wb; }
                    else { a += wa; b += wb; }
                }
                if (has_pair) {
                    float pair[] = {a, b};
                    const float v = ts::tsum<2, Lanes / 2>(pair, lane);
                    if (valid && lane == 0) ids.y[size_t(slot0) * ids.y_stride + out + j] = v;
                    else if (valid && lane == Lanes / 2) ids.y[size_t(slot1) * ids.y_stride + out + j] = v;
                } else {
                    a = ts::tplain<Lanes / 2>(a);
                    if (valid && lane == 0) ids.y[size_t(slot0) * ids.y_stride + out + j] = a;
                }
            }
#endif
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// K=512 leaves exactly one IQ block per lane. Decode it once per output
// column, rather than once for each pair of assignments to the expert.
template<int Type>
__global__ void __launch_bounds__(128, 4) hoisted_experts_down(MmvqIds ids) {
    using W = Weight<Type>;
    constexpr int lanes = 2 * W::lanes_per_block, tile = 128 / lanes * 2;
    const auto* groups = static_cast<const Groups*>(ids.group_buf);
    const int count = groups->count;
    if (int(blockIdx.y) >= count) return;
    const int tid = int(threadIdx.x), lane = tid % lanes, part = lane % W::lanes_per_block;
    const int col = int(blockIdx.x) * tile + (tid / lanes) * 2;
    const int x_stride = int(ids.x_stride / sizeof(block_q8_1));
    const auto* x = static_cast<const block_q8_1*>(ids.x) + lane / W::lanes_per_block * 8;
    constexpr int grid_words = Type == 18 ? 256 : Type == 21 ? 512 : 1;
    __shared__ uint32_t grid[grid_words];
    if constexpr (Type == 18 || Type == 21) {
        for (int i = tid; i < grid_words; i += 128) grid[i] = Type == 18 ? iq3xxs_grid[i] : iq3s_grid[i];
        __syncthreads();
    }
    for (int g = int(blockIdx.y); g < count; g += int(gridDim.y)) {
        const auto* weights = reinterpret_cast<const typename W::Block*>(
            static_cast<const unsigned char*>(ids.table[groups->expert[g]]) + ids.offset);
        const int rows = groups->size[g];
        const auto* slots = groups->slots + groups->start[g];
        const int wx = col * 2 + lane / W::lanes_per_block;
        const auto first = W::load(weights[wx], part, grid);
        const auto second = W::load(weights[wx + 2], part, grid);
        for (int r = 0; r < rows; r += 2) {
            const int slot0 = slots[r];
            const auto* x0 = x + slot0 * x_stride;
            const float a = first.apply(x0, part), b = second.apply(x0, part);
            if (r + 1 < rows) {
                const int slot1 = slots[r + 1];
                const auto* x1 = x + slot1 * x_stride;
                float pair0[] = {a, first.apply(x1, part)}, pair1[] = {b, second.apply(x1, part)};
                const float v0 = ts::tsum<2, lanes / 2>(pair0, lane), v1 = ts::tsum<2, lanes / 2>(pair1, lane);
                if (lane == 0 || lane == lanes / 2) {
                    auto* y = ids.y + size_t(lane == 0 ? slot0 : slot1) * ids.y_stride + col;
                    y[0] = v0;
                    y[1] = v1;
                }
            } else {
                const float v0 = ts::tplain<lanes / 2>(a), v1 = ts::tplain<lanes / 2>(b);
                if (lane == 0) {
                    auto* y = ids.y + size_t(slot0) * ids.y_stride + col;
                    y[0] = v0;
                    y[1] = v1;
                }
            }
        }
    }
}
#endif

template<int Type>
void launch_experts(const MmvqIds& ids, int count, int k, int n, hipStream_t stream) {
    const int nb = k / Weight<Type>::k;
    int tiles_y = (count + 1) / 2;
#if defined(__HIP_PLATFORM_AMD__)
    // More assignments amortize the table load across several experts.
    if constexpr (Type == 18 || Type == 21) {
        if (count >= 80 && ((nb == 2 && n == 2048) || (nb == 8 && n == (Type == 18 ? 1024 : 512))))
            tiles_y = (count + 3) / 4;
    }
#endif
#if defined(__HIP_PLATFORM_AMD__)
    if constexpr (Type == 10 || Type == 17 || Type == 18 || Type == 21 || Type == 22) {
        if (nb == 2 && n == 2048 && ids.x_every == 1 && count > 8) {
            // Mid-width IQ3_XXS CTAs can reuse the LDS table across more
            // experts without slowing either route population.
            if constexpr (Type == 18)
                if (count >= 32 && count <= 56) tiles_y = (count + 5) / 6;
            constexpr int tile = 128 / Weight<Type>::lanes_per_block;
            hoisted_experts_down<Type><<<dim3(n / tile, tiles_y), 128, 0, stream>>>(ids);
            return;
        }
    }
#endif
    const unsigned every = ids.x_every;
    const int x_shift = every && !(every & (every - 1)) ? __builtin_ctz(every) : -1;
    if constexpr (Type != 10) {
        if (nb == 2) {
            if constexpr (Type == 17)
                tiled_experts<Type, 16, 2, 2><<<dim3((n - 1) / 16 + 1, tiles_y), 128, 0, stream>>>(ids, nb, n, x_shift);
            else
                tiled_experts<Type, 16, 2><<<dim3((n - 1) / 16 + 1, tiles_y), 128, 0, stream>>>(ids, nb, n, x_shift);
            return;
        }
        if (nb == 8) {
            tiled_experts<Type, 32, 2, 8><<<dim3((n - 1) / 8 + 1, tiles_y), 128, 0, stream>>>(ids, nb, n, x_shift);
            return;
        }
    }
    tiled_experts<Type, 32, 2><<<dim3((n - 1) / 8 + 1, tiles_y), 128, 0, stream>>>(ids, nb, n, x_shift);
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
template<int T>
__global__ void direct_experts(strata::kernels::MmvqSlots args, int nb) {
    using W = Weight<T>;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x % 32, col = blockIdx.x * 4 + threadIdx.x / 32;
    const int part = lane % W::lanes_per_block;
    constexpr int size = T == 18 ? 256 : (T == 16 || T == 21) ? 512 : (T == 19 || T == 29) ? 2048 : 1;
    __shared__ uint32_t grid[size];
    if constexpr (size > 1) {
        for (int i = threadIdx.x; i < size; i += blockDim.x) {
            if constexpr (T == 16) grid[i] = unsigned(iq2xxs_grid[i / 2] >> (32 * (i & 1)));
            else if constexpr (T == 18) grid[i] = iq3xxs_grid[i];
            else if constexpr (T == 21) grid[i] = iq3s_grid[i];
            else grid[i] = iq1s_grid_gpu[i];
        }
        __syncthreads();
    }
    const auto* w = static_cast<const typename W::Block*>(args.w[slot]) + size_t(col) * nb;
    const auto* x = static_cast<const block_q8_1*>(args.x[slot]);
    float sum = 0.f;
    if constexpr (T == 20 || T == 42) {
        // Stock assigns the down product's K fragments to separate logical
        // warps before adding their partials. Keep that order in one warp.
        for (int k = lane / 2; k < nb; k += 16) {
            float partial = 0.f;
            partial += W::load(w[k], part, grid).apply(x + k * (W::k / 32), part);
            sum += partial;
        }
    } else {
        for (int k = lane / W::lanes_per_block; k < nb; k += 32 / W::lanes_per_block)
            sum += W::load(w[k], part, grid).apply(x + k * (W::k / 32), part);
    }
#if defined(__MUSA_BUILD__)
    __shared__ float s_red[128];
    sum = device::musa_smem_sum_subwarp<32>(s_red, int(threadIdx.x), sum);
#else
    sum = ts::tplain<16>(sum);
#endif
    if (lane == 0) args.y[slot][col] = sum;
}
#endif

#include "grouped_hip_rocm_part.cuh"

#if defined(__HIP_PLATFORM_AMD__)
// Four K partitions per column reproduce batched_q8's cross-wave sum.
// A CTA processes one full block of gate/up columns, joining only at the
// Q8_1 epilogue. The scalar FP32 gate has an independent CTA in the grid.
constexpr int shared_width = 512, shared_threads = 512;
template<int R, int Threads = shared_threads, bool Whole = false, bool GateBf16 = false>
__global__ void __launch_bounds__(Threads) shared_gate_up_swiglu_quant(
    const block_q8_0* gate, const block_q8_0* up, const block_q8_1* xq, block_q8_1* q,
    float limit, const void* gate_weights, const float* x, float* sigmoid_gate, int rows) {
    constexpr int lanes = 32, nb = fp32_k / lanes, P = ts::pow2_ceil(R);
    constexpr int wave_cols = Threads / lanes;
    const int first = Whole ? 0 : int(blockIdx.y) * R, count = Whole ? R : min(rows - first, R);
    __shared__ float partial[16][P];
    if (blockIdx.x == shared_width / lanes) {
        device::fp32_column<P, true, R, Threads, GateBf16>(
            gate_weights, x + first * fp32_k, sigmoid_gate + first, 1, count, partial);
        return;
    }
    const int tid = int(threadIdx.x), lane = tid % lanes, part = lane % 4, k0 = lane / 4;
    const int col = tid / lanes, base = int(blockIdx.x) * lanes;
    __shared__ float values[R][lanes];
#pragma unroll 1
    for (int slice = 0; slice < lanes / wave_cols; ++slice) {
        const int output = col + slice * wave_cols;
#pragma clang loop unroll_count(Whole && R == 4 ? 2 : 1)
        for (int proj = 0; proj < 2; ++proj) {
            const auto* w = (proj == 0 ? gate : up) + (base + output) * nb + k0;
            Weight<8> ws[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) ws[j] = Weight<8>::load(w[j * 8], part, nullptr);
            float sums[P] = {};
#pragma clang loop unroll_count(Whole && R == 4 ? 1 : 2)
            for (int r = 0; r < R; ++r) {
                if (r >= count) break;
                const auto* z = xq + (first + r) * nb + k0;
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[j] = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const auto& b = z[j * 8 + i * 32];
                        v[j] += ws[j + i * 4].apply(word4(b.qs, 2 * part), word4(b.qs, 2 * part + 1), __low2float(b.ds));
                    }
                }
                sums[r] = ((v[0] + v[1]) + v[2]) + v[3];
            }
            const float dot = ts::tsum<P>(sums, lane);
            const int r = ts::tsum_token<P>(lane);
            if (r < count && lane == ts::tsum_lane<P>(r)) {
                if (proj == 0) values[r][output] = dot;
                else values[r][output] = device::swiglu(values[r][output], dot, limit);
            }
        }
    }
    __syncthreads();
    if (col < count) device::quantize(values[col][lane], lane, q + (first + col) * (shared_width / lanes) + blockIdx.x);
}
#endif

// K=512 only uses logical waves 0 and 1. Compute their partials in
// one hardware wave and keep the reduction independent of the row count.
template<int R, bool Gated = false>
__global__ void __launch_bounds__(128, 4) dense_short_q8(Matrix a, Matrix b, const block_q8_1* x,
                                                         const float* gate = nullptr) {
    constexpr int N = 4, nb = 16, P = ts::pow2_ceil(R);
    int output = int(blockIdx.x);
    const int tiles_a = (a.n - 1) / N + 1;
    if (output >= tiles_a) { output -= tiles_a; a = b; }
    const int tid = int(threadIdx.x), lane = tid % 32, part = lane % 4, k = lane / 4;
    output = output * N + tid / 32;
    if (output >= a.n) return;
    const auto* w = a.w + size_t(output) * nb;
    const auto w0 = Weight<8>::load<true>(w[k], part, nullptr), w1 = Weight<8>::load<true>(w[k + 8], part, nullptr);
    float acc[P] = {};
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const auto* q = x + r * nb + k;
        float c0 = 0, c1 = 0;
        c0 += w0.apply(q, part);
        c1 += w1.apply(q + 8, part);
        acc[r] = c0 + c1;
    }
    const float sum = ts::tsum<P>(acc, lane);
    const int r = ts::tsum_token<P>(lane);
    if (r < R && lane == ts::tsum_lane<P>(r)) {
        if constexpr (Gated) a.y[size_t(r) * a.n + output] = sum * gate[r];
        else a.y[size_t(r) * a.n + output] = sum;
    }
}

template<int R>
void launch_dense(Matrix a, Matrix b, const block_q8_1* x, int nb, hipStream_t s) {
    constexpr int N = 2;
    const unsigned grid = (a.n + N - 1) / N + (b.n + N - 1) / N;
    if (nb == 16) {
        const unsigned short_grid = (a.n + 3) / 4 + (b.n + 3) / 4;
        dense_short_q8<R><<<short_grid, 128, 0, s>>>(a, b, x);
    } else if (nb == 64) {
        // Narrow projections need more CTAs, not more columns per CTA.
        if (a.n <= 32 && b.n <= 32) {
            batched_q8<R, 1><<<a.n + b.n, 128, 0, s>>>(a, b, x, nb);
            return;
        }
        if constexpr (R >= 8) {
            if (a.n == 248320 && b.n == 0) {
#if defined(__HIP_PLATFORM_AMD__)
                if constexpr (R == 13 || R == 14)
                    batched_q8<R, 4, 64, true, 0, true><<<a.n / 4, 128, 0, s>>>(a, b, x, nb);
                else
#endif
                    batched_q8<R, 4, 64, true><<<a.n / 4, 128, 0, s>>>(a, b, x, nb);
                return;
            }
        }
#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (R <= 4) {
            if (a.n == 512 && b.n == 512) {
                const unsigned small = (a.n + b.n) / 4;
                batched_q8<R, 4, 64><<<small, 128, 0, s>>>(a, b, x, nb);
                return;
            }
        }
#endif
        constexpr int tile = R >= 8 ? 4 : 2;
        const unsigned large = (a.n + tile - 1) / tile + (b.n + tile - 1) / tile;
#if defined(__HIP_PLATFORM_AMD__)
        if (a.n == 8192 && b.n == 4096) {
            // Wider LDS transfers are not faster for every row count;
            // R=14 also exceeds the register budget with packed columns.
            if constexpr (R == 9 || R == 12 || R == 13 || R >= 15) {
                constexpr int ch = R <= 12 ? 4 : 0;
                batched_q8<R, tile, 64, false, ch, true><<<large, 128, 0, s>>>(a, b, x, nb);
                return;
            } else if constexpr (R == 10 || R == 11) {
                batched_q8<R, tile, 64, false, 4><<<large, 128, 0, s>>>(a, b, x, nb);
                return;
            }
        }
#endif
        batched_q8<R, tile, 64><<<large, 128, 0, s>>>(a, b, x, nb);
    } else {
#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (R >= 8) {
            if (nb == 128 && a.n == 2048 && b.n == 0) {
                if constexpr (R >= 13 || R == 9)
                    batched_q8<R, 3, 128><<<(a.n + 2) / 3, 128, 0, s>>>(a, b, x, nb);
                else
                    batched_q8<R, 3><<<(a.n + 2) / 3, 128, 0, s>>>(a, b, x, nb);
                return;
            }
        }
#endif
        batched_q8<R, N><<<grid, 128, 0, s>>>(a, b, x, nb);
    }
}

} // namespace

void group(const int32_t* ids, int count, void* scratch, void* stream) {
    group_assignments<<<1, 2 * max_assignments, 0, static_cast<hipStream_t>(stream)>>>(ids, count, static_cast<Groups*>(scratch));
    check_launch("group assignments");
}

bool routed_supported(int type, int k, [[maybe_unused]] int n, [[maybe_unused]] int every,
                      [[maybe_unused]] int count) {
    // Q5_K and routed Q8_0 do not beat stock on cold VRAM.
    switch (type) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    case 20: return k % 32 == 0;
    case 42: return k % 64 == 0;
    case 16: case 19: case 29: return k % 256 == 0;
#endif
    case 17: case 18: case 21: case 22: return true;
    case 10:
#if defined(__HIP_PLATFORM_AMD__)
        return k > 512 || (k == 512 && n == 2048 && every == 1 && count > 8);
#else
        return k > 512;
#endif
    default: return false;
    }
}

bool routed(int type, const MmvqIds& ids, int count, int k, int n, void* stream) {
    if (!routed_supported(type, k, n, ids.x_every, count)) return false;
    switch (type) {
#define HERD_ROUTED(T) case T: launch_experts<T>(ids, count, k, n, static_cast<hipStream_t>(stream)); break
#if defined(__CUDACC__) && !defined(__HIPCC__)
    HERD_ROUTED(16);
    HERD_ROUTED(19);
    HERD_ROUTED(20);
    HERD_ROUTED(29);
    HERD_ROUTED(42);
#endif
    HERD_ROUTED(10);
    HERD_ROUTED(17);
    HERD_ROUTED(18);
    HERD_ROUTED(21);
    HERD_ROUTED(22);
#undef HERD_ROUTED
    default: return false;
    }
    check_launch("grouped routed MMVQ");
    return true;
}

#include "grouped_hip_cuda_part.cuh"
#if defined(__MUSA_BUILD__)
namespace {
__global__ void __launch_bounds__(128) quantize_q8_1_musa_kernel(
    const float* __restrict__ x, block_q8_1* __restrict__ y, int n_total) {
    __shared__ float s_abs[128];
    __shared__ float s_val[128];
    const int tid = int(threadIdx.x);
    const int i = int(blockIdx.x) * 128 + tid;
    const bool active = i < n_total;
    const float xi = active ? x[i] : 0.0f;
    s_abs[tid] = fabsf(xi);
    s_val[tid] = xi;
    __syncthreads();

    const int blk = tid >> 5;
    const int lane = tid & 31;
    const int base = blk << 5;
    if (lane < 8) {
        s_abs[base + lane] = fmaxf(fmaxf(s_abs[base + lane], s_abs[base + lane + 8]),
                                   fmaxf(s_abs[base + lane + 16], s_abs[base + lane + 24]));
        s_val[base + lane] = (s_val[base + lane] + s_val[base + lane + 8]) +
                             (s_val[base + lane + 16] + s_val[base + lane + 24]);
    }
    __syncthreads();
    if (lane == 0) {
        s_abs[base] = device::musa_smem_max8(s_abs + base);
        s_val[base] = device::musa_smem_sum8(s_val + base);
    }
    __syncthreads();

    if (!active) return;
    const float amax = s_abs[base];
    const float sum = s_val[base];
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    y[i >> 5].qs[lane] = strata::kernels::q8_1_quant(xi, d, amax);
    if (lane == 0) y[i >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}
} // namespace

bool quantize_q8_1_musa(const float* x, void* q, int width, int cols, void* stream) {
    if (!x || !q || width <= 0 || (width % 32) != 0 || cols < 1 || cols > strata::kernels::kMmvqSlotsMax)
        return false;
    const int64_t total64 = int64_t(width) * int64_t(cols);
    if (total64 <= 0 || total64 > INT32_MAX) return false;
    const int n_total = int(total64);
    const unsigned blocks = unsigned((size_t(n_total) + 127u) / 128u);
    quantize_q8_1_musa_kernel<<<blocks, 128, 0, static_cast<hipStream_t>(stream)>>>(
        x, static_cast<block_q8_1*>(q), n_total);
    check_launch("quantize_q8_1_musa");
    return true;
}

namespace {
// Wave 12: 128-thread, 128-bit vectorized, zero-__shfl BF16/F32 GEMV for MTT S80 (mp_21).
// Replaces 512-thread scalar uint16_t + 16x warp-shuffle upstream gemv_pair/gemv_rows kernels
// (3,796 calls per run for Qwen4 routers + shared expert gates).
template<bool IsBf16, int MAX_R>
__global__ void __launch_bounds__(128, MAX_R <= 4 ? 4 : 2) musa_gemv_pair_kernel(
    const void* __restrict__ w1, const void* __restrict__ w2,
    const float* __restrict__ x, float* __restrict__ y1, float* __restrict__ y2,
    int n_in, int n_out1, int n_out2, int rows) {
    __shared__ float s_red[MAX_R][128];
    const int bid = int(blockIdx.x);
    const bool second = bid >= n_out1;
    const int o = second ? (bid - n_out1) : bid;
    const int n_out = second ? n_out2 : n_out1;
    const int tid = int(threadIdx.x);
    float acc[MAX_R]{};

    if constexpr (IsBf16) {
        const auto* wr = static_cast<const uint16_t*>(second ? w2 : w1) + size_t(o) * n_in;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                               ((n_in & 7) == 0);
        if (aligned16) {
            const auto* wr4 = reinterpret_cast<const uint4*>(wr);
            const int n8 = n_in >> 3;
            for (int idx = tid; idx < n8; idx += 128) {
                const uint4 p = wr4[idx];
                const float w0 = __uint_as_float((p.x & 0xffffu) << 16);
                const float w1f = __uint_as_float(p.x & 0xffff0000u);
                const float w2f = __uint_as_float((p.y & 0xffffu) << 16);
                const float w3f = __uint_as_float(p.y & 0xffff0000u);
                const float w4f = __uint_as_float((p.z & 0xffffu) << 16);
                const float w5f = __uint_as_float(p.z & 0xffff0000u);
                const float w6f = __uint_as_float((p.w & 0xffffu) << 16);
                const float w7f = __uint_as_float(p.w & 0xffff0000u);
                const int i = idx << 3;
#pragma unroll
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < rows) {
                        const auto* xr4 = reinterpret_cast<const float4*>(x + size_t(r) * n_in + i);
                        const float4 x0 = xr4[0];
                        const float4 x1 = xr4[1];
                        float a = acc[r];
                        a = fmaf(w0, x0.x, a);
                        a = fmaf(w1f, x0.y, a);
                        a = fmaf(w2f, x0.z, a);
                        a = fmaf(w3f, x0.w, a);
                        a = fmaf(w4f, x1.x, a);
                        a = fmaf(w5f, x1.y, a);
                        a = fmaf(w6f, x1.z, a);
                        a = fmaf(w7f, x1.w, a);
                        acc[r] = a;
                    }
                }
            }
        } else {
            for (int i = tid; i < n_in; i += 128) {
                const float wv = __uint_as_float(uint32_t(wr[i]) << 16);
#pragma unroll
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < rows) acc[r] = fmaf(wv, x[size_t(r) * n_in + i], acc[r]);
                }
            }
        }
    } else {
        const auto* wr = static_cast<const float*>(second ? w2 : w1) + size_t(o) * n_in;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                               ((n_in & 3) == 0);
        if (aligned16) {
            const auto* wr4 = reinterpret_cast<const float4*>(wr);
            const int n4 = n_in >> 2;
            for (int idx = tid; idx < n4; idx += 128) {
                const float4 wv = wr4[idx];
                const int i = idx << 2;
#pragma unroll
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < rows) {
                        const float4 xv = *reinterpret_cast<const float4*>(x + size_t(r) * n_in + i);
                        float a = acc[r];
                        a = fmaf(wv.x, xv.x, a);
                        a = fmaf(wv.y, xv.y, a);
                        a = fmaf(wv.z, xv.z, a);
                        a = fmaf(wv.w, xv.w, a);
                        acc[r] = a;
                    }
                }
            }
        } else {
            for (int i = tid; i < n_in; i += 128) {
                const float wv = wr[i];
#pragma unroll
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < rows) acc[r] = fmaf(wv, x[size_t(r) * n_in + i], acc[r]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < MAX_R; ++r) s_red[r][tid] = acc[r];
    __syncthreads();
    if (tid < 16) {
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            s_red[r][tid] = ((s_red[r][tid] + s_red[r][tid + 16]) +
                             (s_red[r][tid + 32] + s_red[r][tid + 48])) +
                            ((s_red[r][tid + 64] + s_red[r][tid + 80]) +
                             (s_red[r][tid + 96] + s_red[r][tid + 112]));
        }
    }
    __syncthreads();
    if (tid == 0) {
        float* yout = second ? y2 : y1;
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            if (r < rows) yout[size_t(r) * n_out + o] = device::musa_smem_sum16(s_red[r]);
        }
    }
}

template<bool IsBf16>
void launch_musa_gemv_pair(const void* w1, const void* w2, const float* x,
                           float* y1, float* y2, int n_in, int n_out1, int n_out2,
                           int rows, hipStream_t s) {
    const unsigned grid = unsigned(n_out1 + n_out2);
    if (rows == 1) musa_gemv_pair_kernel<IsBf16, 1><<<grid, 128, 0, s>>>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows);
    else if (rows <= 2) musa_gemv_pair_kernel<IsBf16, 2><<<grid, 128, 0, s>>>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows);
    else if (rows <= 4) musa_gemv_pair_kernel<IsBf16, 4><<<grid, 128, 0, s>>>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows);
    else if (rows <= 8) musa_gemv_pair_kernel<IsBf16, 8><<<grid, 128, 0, s>>>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows);
    else musa_gemv_pair_kernel<IsBf16, 16><<<grid, 128, 0, s>>>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows);
}
} // namespace

bool musa_gemv_pair(int type, const void* w1, const void* w2, const float* x,
                    float* y1, float* y2, int n_in, int n_out1, int n_out2, int rows, void* stream) {
    if (!w1 || !w2 || !x || !y1 || !y2) return false;
    if (n_in < 128 || n_out1 <= 0 || n_out2 <= 0 || rows < 1 || rows > 16) return false;
    if (type != 0 && type != 1) return false;
    auto s = static_cast<hipStream_t>(stream);
    if (type == 1) launch_musa_gemv_pair<true>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows, s);
    else launch_musa_gemv_pair<false>(w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows, s);
    check_launch("musa_gemv_pair");
    return true;
}

bool musa_gemv_f32(const float* w, const float* x, float* y,
                   int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    if (!w || !x || !y) return false;
    if (rows_per_x != n_out || n_in < 128 || n_out <= 0 || rows < 1 || rows > 16) return false;
    launch_musa_gemv_pair<false>(w, w, x, y, y, n_in, n_out, 0, rows, static_cast<hipStream_t>(stream));
    check_launch("musa_gemv_f32");
    return true;
}
#endif

#include "grouped_hip_musa_tail.cuh"

} // namespace herd::grouped_moe
