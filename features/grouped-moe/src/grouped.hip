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

#if defined(__HIP_PLATFORM_AMD__) || defined(__MUSA_BUILD__)
template<int Type>
__device__ __forceinline__ void fused_expert_dot(
    const typename Weight<Type>::Block* w, const block_q8_1* x0, const block_q8_1* x1,
    int lane, int part, bool pair, const uint32_t* grid, float& a, float& b) {
    using W = Weight<Type>;
    constexpr int nb = fp32_k / W::k, lanes = 32;
    // Q2_K's four logical waves must stay serial to fit the VGPR cap.
#pragma unroll 1
    for (int wave = 0; wave < W::waves; ++wave) {
        float wa = 0, wb = 0;
        const int start = (wave * lanes + lane) / W::lanes_per_block;
        constexpr int stride = W::waves * lanes / W::lanes_per_block;
        for (int k = start; k < nb; k += stride) {
            const auto weight = W::load(w[k], part, grid);
            wa += weight.apply(x0 + k * (W::k / 32), part);
            if (pair) wb += weight.apply(x1 + k * (W::k / 32), part);
        }
        if (wave == 0) { a = wa; b = wb; }
        else { a += wa; b += wb; }
    }
}

// An expert CTA owns whole 32-column Q8_1 blocks. Keep the tiled dot's
// two-slot weight reuse and reduction tree; only scalar products enter LDS.
template<int Type>
__global__ void __launch_bounds__(512, 2) tiled_experts_gate_up_swiglu_quant(
    MmvqIds ids, int width, block_q8_1* q, float limit, const float* gs, const float* us) {
    using W = Weight<Type>;
    constexpr int nb = 8, lanes = 32;
    constexpr int grid_words = Type == 18 ? 256 : Type == 21 ? 512 : 1;
    const auto* groups = static_cast<const Groups*>(ids.group_buf);
    // For a singleton, each of the eight selected IDs is its own group.
    const int g = int(blockIdx.y);
    if (groups && g >= groups->count) return;
    const int tid = int(threadIdx.x), lane = tid % lanes, part = lane % W::lanes_per_block;
    const int base = int(blockIdx.x) * lanes, col = (tid / lanes) * 2;
    __shared__ uint32_t grid[grid_words];
    __shared__ float values[2][lanes];
#if defined(__MUSA_BUILD__)
    __shared__ float s_ra[512];
    __shared__ float s_rb[512];
#endif
    if constexpr (Type == 18 || Type == 21) {
        if (tid < grid_words) grid[tid] = Type == 18 ? iq3xxs_grid[tid] : iq3s_grid[tid];
        __syncthreads();
    }
    const auto* x = static_cast<const block_q8_1*>(ids.x);
    const int e = groups ? groups->expert[g] : ids.ids[g];
    const int rows = groups ? groups->size[g] : 1;
    const auto* w = reinterpret_cast<const typename W::Block*>(ids.table[e]);
    const auto* slots = groups ? groups->slots + groups->start[g] : nullptr;
    const float gate_scale = gs ? gs[e] : 1.0f, up_scale = us ? us[e] : 1.0f;
    for (int row = 0; row < rows; row += 2) {
        const bool pair = row + 1 < rows;
        const int s0 = slots ? slots[row] : g, s1 = pair ? slots[row + 1] : s0;
        const auto* x0 = x + (s0 / 8) * (fp32_k / lanes);
        const auto* x1 = x + (s1 / 8) * (fp32_k / lanes);
#if defined(__MUSA_BUILD__)
        const int rbase = tid - lane;
#pragma unroll 1
        for (int proj = 0; proj < 2; ++proj) {
            if (!pair) {
                float a0, b0, a1, b1;
                fused_expert_dot<Type>(w + (base + col + 0 + proj * width) * nb, x0, x1, lane, part, false, grid, a0, b0);
                fused_expert_dot<Type>(w + (base + col + 1 + proj * width) * nb, x0, x1, lane, part, false, grid, a1, b1);
                s_ra[tid] = a0;
                s_rb[tid] = a1;
                __syncthreads();
                if (lane < 8) {
                    s_ra[rbase + lane] = (s_ra[rbase + lane] + s_ra[rbase + lane + 8]) +
                                         (s_ra[rbase + lane + 16] + s_ra[rbase + lane + 24]);
                    s_rb[rbase + lane] = (s_rb[rbase + lane] + s_rb[rbase + lane + 8]) +
                                         (s_rb[rbase + lane + 16] + s_rb[rbase + lane + 24]);
                }
                __syncthreads();
                if (lane == 0) {
                    const float r0 = device::musa_smem_sum8(s_ra + rbase);
                    const float r1 = device::musa_smem_sum8(s_rb + rbase);
                    float& z0 = values[0][col + 0];
                    float& z1 = values[0][col + 1];
                    z0 = proj == 0 ? r0 * gate_scale : device::swiglu(z0, r0 * up_scale, limit);
                    z1 = proj == 0 ? r1 * gate_scale : device::swiglu(z1, r1 * up_scale, limit);
                }
                __syncthreads();
            } else {
#pragma unroll 1
                for (int j = 0; j < 2; ++j) {
                    const auto* weights = w + (base + col + j + proj * width) * nb;
                    float a, b;
                    fused_expert_dot<Type>(weights, x0, x1, lane, part, true, grid, a, b);
                    s_ra[tid] = a;
                    s_rb[tid] = b;
                    __syncthreads();
                    if (lane < 8) {
                        s_ra[rbase + lane] = (s_ra[rbase + lane] + s_ra[rbase + lane + 8]) +
                                             (s_ra[rbase + lane + 16] + s_ra[rbase + lane + 24]);
                        s_rb[rbase + lane] = (s_rb[rbase + lane] + s_rb[rbase + lane + 8]) +
                                             (s_rb[rbase + lane + 16] + s_rb[rbase + lane + 24]);
                    }
                    __syncthreads();
                    if (lane == 0) {
                        const float r0 = device::musa_smem_sum8(s_ra + rbase);
                        const float r1 = device::musa_smem_sum8(s_rb + rbase);
                        float& z0 = values[0][col + j];
                        float& z1 = values[1][col + j];
                        z0 = proj == 0 ? r0 * gate_scale : device::swiglu(z0, r0 * up_scale, limit);
                        z1 = proj == 0 ? r1 * gate_scale : device::swiglu(z1, r1 * up_scale, limit);
                    }
                    __syncthreads();
                }
            }
        }
#else
#pragma unroll 1
        for (int proj = 0; proj < 2; ++proj) {
#pragma unroll 1
            for (int j = 0; j < 2; ++j) {
                const auto* weights = w + (base + col + j + proj * width) * nb;
                float a, b;
                fused_expert_dot<Type>(weights, x0, x1, lane, part, pair, grid, a, b);
                float result;
                if (pair) {
                    float ab[] = {a, b};
                    result = ts::tsum<2>(ab, lane);
                } else result = ts::tplain<16>(a);
                if (lane == 0 || (pair && lane == 16)) {
                    float& z = values[lane / 16][col + j];
                    z = proj == 0 ? result * gate_scale : device::swiglu(z, result * up_scale, limit);
                }
            }
        }
#endif
        __syncthreads();
#if defined(__MUSA_BUILD__)
        const bool q0 = tid < lanes;
        const bool q1 = pair && tid >= lanes && tid < 2 * lanes;
        const float qv = q0 ? values[0][lane] : (q1 ? values[1][lane] : 0.0f);
        block_q8_1* qdst = q0 ? (q + s0 * (width / lanes) + blockIdx.x)
                              : (q1 ? (q + s1 * (width / lanes) + blockIdx.x) : nullptr);
        device::musa_smem_quantize32(s_ra, s_rb, tid, qv, q0 || q1, qdst);
#else
        if (tid < lanes) device::quantize(values[0][lane], lane, q + s0 * (width / lanes) + blockIdx.x);
        if (pair && tid >= lanes && tid < 2 * lanes)
            device::quantize(values[1][lane], lane, q + s1 * (width / lanes) + blockIdx.x);
#endif
        if (row + 2 < rows) __syncthreads();
    }
}

// One CTA owns an expert and one 32-column Q8_1 block. Each wave keeps
// its two IQ K fragments in registers across every assignment of the expert.
// Store raw dot results in LDS; doing SwiGLU in the final quantization wave
// preserves the reference's contraction into the first Q8_1 sum step.
template<int Type, int Threads>
__global__ void __launch_bounds__(Threads, 1024 / Threads) tiled_experts_multi_gate_up_swiglu_quant(
    MmvqIds ids, int width, block_q8_1* q, float limit, const float* gs, const float* us) {
    using W = Weight<Type>;
    constexpr int nb = fp32_k / W::k, lanes = 32;
    constexpr int grid_words = Type == 18 ? 256 : Type == 21 ? 512 : 1;
    const auto* groups = static_cast<const Groups*>(ids.group_buf);
    const int g = int(blockIdx.y);
    if (g >= groups->count) return;
    const int tid = int(threadIdx.x), lane = tid % lanes, part = lane % W::lanes_per_block;
    const int base = int(blockIdx.x) * lanes, col = tid / lanes;
    __shared__ uint32_t grid[grid_words];
    __shared__ float values[2][max_rows][lanes];
#if defined(__MUSA_BUILD__)
    __shared__ float s_ra[Threads];
    __shared__ float s_rb[Threads];
#endif
    if constexpr (Type == 18 || Type == 21) {
        for (int i = tid; i < grid_words; i += Threads) grid[i] = Type == 18 ? iq3xxs_grid[i] : iq3s_grid[i];
        __syncthreads();
    }
    const auto* x = static_cast<const block_q8_1*>(ids.x);
    const int e = groups->expert[g], rows = groups->size[g];
    const auto* w = reinterpret_cast<const typename W::Block*>(ids.table[e]);
    const auto* slots = groups->slots + groups->start[g];
    const float gate_scale = gs ? gs[e] : 1.0f, up_scale = us ? us[e] : 1.0f;
    constexpr int k_step = lanes / W::lanes_per_block, delta = k_step * (W::k / lanes);
    const int k0 = lane / W::lanes_per_block;
#pragma unroll 1
    for (int proj = 0; proj < 2; ++proj) {
#pragma unroll 1
        for (int output = col; output < lanes; output += Threads / lanes) {
            const auto* weights = w + (base + output + proj * width) * nb;
            const auto first = W::load(weights[k0], part, grid);
            const auto second = W::load(weights[k0 + k_step], part, grid);
            for (int row = 0; row < rows; row += 2) {
                const bool pair = row + 1 < rows;
                const auto* x0 = x + (slots[row] / 8) * (fp32_k / lanes) + k0 * (W::k / lanes);
                const auto* x1 = x + (slots[pair ? row + 1 : row] / 8) * (fp32_k / lanes) + k0 * (W::k / lanes);
                const float a = second.template apply<true>(x0 + delta, part, first.template apply<true>(x0, part));
                const float b = pair ? second.template apply<true>(x1 + delta, part,
                                                                  first.template apply<true>(x1, part)) : 0.0f;
#if defined(__MUSA_BUILD__)
                const int rbase = tid - lane;
                s_ra[tid] = a;
                if (pair) s_rb[tid] = b;
                __syncthreads();
                if (lane < 16) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 16];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 16];
                }
                __syncthreads();
                if (lane < 8) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 8];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 8];
                }
                __syncthreads();
                if (lane < 4) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 4];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 4];
                }
                __syncthreads();
                if (lane < 2) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 2];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 2];
                }
                __syncthreads();
                if (lane == 0) {
                    values[proj][row][output] = s_ra[rbase] + s_ra[rbase + 1];
                    if (pair) values[proj][row + 1][output] = s_rb[rbase] + s_rb[rbase + 1];
                }
                __syncthreads();
#else
                float result;
                if (pair) {
                    float ab[] = {a, b};
                    result = ts::tsum<2>(ab, lane);
                } else result = ts::tplain<16>(a);
                if (lane == 0 || (pair && lane == 16))
                    values[proj][row + lane / 16][output] = result;
#endif
            }
        }
    }
    __syncthreads();
#if defined(__MUSA_BUILD__)
    constexpr int warps = Threads / lanes;
    for (int r0 = 0; r0 < rows; r0 += warps) {
        const int row = r0 + col;
        const bool active = row < rows;
        const float v = active ? device::swiglu(values[0][row][lane] * gate_scale, values[1][row][lane] * up_scale, limit) : 0.0f;
        block_q8_1* dst = active ? (q + slots[row] * (width / lanes) + blockIdx.x) : nullptr;
        device::musa_smem_quantize32(s_ra, s_rb, tid, v, active, dst);
        if (r0 + warps < rows) __syncthreads();
    }
#else
    for (int row = col; row < rows; row += Threads / lanes) {
        const float v = device::swiglu(values[0][row][lane] * gate_scale, values[1][row][lane] * up_scale, limit);
        device::quantize(v, lane, q + slots[row] * (width / lanes) + blockIdx.x);
    }
#endif
}

// Mixed pairs read each packed projection with its own block type. For Q2_K,
// keep the four original K-partition partials and their left-to-right fold.
template<int Type, int Threads>
__device__ __forceinline__ void hoisted_gate_projection(
    const unsigned char* w, const block_q8_1* x, const unsigned char* slots, int rows, int tile,
    uint32_t* grid, float (*values)[32]
#if defined(__MUSA_BUILD__)
    , float* s_ra, float* s_rb
#endif
    ) {
    using W = Weight<Type>;
    constexpr int lanes = 32, nb = fp32_k / W::k, k_step = lanes / W::lanes_per_block;
    const int tid = int(threadIdx.x), lane = tid % lanes, part = lane % W::lanes_per_block;
    if constexpr (Type == 18 || Type == 21) {
        constexpr int words = Type == 18 ? 256 : 512;
        for (int i = tid; i < words; i += Threads) grid[i] = Type == 18 ? iq3xxs_grid[i] : iq3s_grid[i];
        __syncthreads();
    }
    const int k0 = lane / W::lanes_per_block;
    constexpr int delta = k_step * 8;
    for (int col = tid / lanes; col < lanes; col += Threads / lanes) {
        const auto* weights = reinterpret_cast<const typename W::Block*>(w) + (tile * lanes + col) * nb;
        const auto first = W::load(weights[k0], part, grid);
        const auto second = W::load(weights[k0 + k_step], part, grid);
        if constexpr (Type == 10) {
            const auto third = W::load(weights[k0 + 2 * k_step], part, grid);
            const auto fourth = W::load(weights[k0 + 3 * k_step], part, grid);
            for (int row = 0; row < rows; ++row) {
                const auto* a = x + (slots[row] / 8) * (fp32_k / lanes) + k0 * 8;
                float acc = first.template apply<true>(a, part) + second.template apply<true>(a + delta, part);
                // Give each pair scheduling room without keeping four
                // partitions' masks and FP partials live simultaneously.
                int p = part;
#if defined(__HIP_PLATFORM_AMD__)
                asm volatile("" : "+v"(p), "+v"(acc));
#endif
                acc += third.template apply<true>(a + 2 * delta, p);
                acc += fourth.template apply<true>(a + 3 * delta, p);
#if defined(__MUSA_BUILD__)
                const float v = device::musa_smem_sum_subwarp<32>(s_ra, tid, acc);
                if (lane == 0) values[row][col] = v;
#else
                const float v = ts::tplain<16>(acc);
                if (lane == 0) values[row][col] = v;
#endif
            }
        } else {
            for (int row = 0; row < rows; row += 2) {
                const bool pair = row + 1 < rows;
                const auto* a = x + (slots[row] / 8) * (fp32_k / lanes) + k0 * 8;
                const float va = second.template apply<true>(a + delta, part, first.template apply<true>(a, part));
#if defined(__MUSA_BUILD__)
                const float vb = pair ? second.template apply<true>(
                    x + (slots[row + 1] / 8) * (fp32_k / lanes) + k0 * 8 + delta, part,
                    first.template apply<true>(x + (slots[row + 1] / 8) * (fp32_k / lanes) + k0 * 8, part)) : 0.0f;
                const int rbase = tid - lane;
                s_ra[tid] = va;
                if (pair) s_rb[tid] = vb;
                __syncthreads();
                if (lane < 16) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 16];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 16];
                }
                __syncthreads();
                if (lane < 8) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 8];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 8];
                }
                __syncthreads();
                if (lane < 4) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 4];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 4];
                }
                __syncthreads();
                if (lane < 2) {
                    s_ra[rbase + lane] += s_ra[rbase + lane + 2];
                    if (pair) s_rb[rbase + lane] += s_rb[rbase + lane + 2];
                }
                __syncthreads();
                if (lane == 0) {
                    values[row][col] = s_ra[rbase] + s_ra[rbase + 1];
                    if (pair) values[row + 1][col] = s_rb[rbase] + s_rb[rbase + 1];
                }
                __syncthreads();
#else
                if (pair) {
                    const auto* b = x + (slots[row + 1] / 8) * (fp32_k / lanes) + k0 * 8;
                    float ab[] = {va, second.template apply<true>(b + delta, part, first.template apply<true>(b, part))};
                    const float v = ts::tsum<2>(ab, lane);
                    if (lane == 0 || lane == 16) values[row + lane / 16][col] = v;
                } else {
                    const float v = ts::tplain<16>(va);
                    if (lane == 0) values[row][col] = v;
                }
#endif
            }
        }
    }
}

template<int Gate, int Up, int Threads>
__global__ void __launch_bounds__(Threads, 1024 / Threads) hoisted_gate_up_q8(
    MmvqIds ids, int width, size_t up_offset, block_q8_1* q, float limit, const float* gs, const float* us) {
    constexpr int lanes = 32;
    constexpr int grid_words = Gate == 21 || Up == 21 ? 512 : Gate == 18 || Up == 18 ? 256 : 1;
    __shared__ uint32_t grid[grid_words];
    __shared__ float values[2][max_rows][lanes];
#if defined(__MUSA_BUILD__)
    __shared__ float s_ra[Threads];
    __shared__ float s_rb[Threads];
#endif
    const auto* groups = static_cast<const Groups*>(ids.group_buf);
    const int g = int(blockIdx.y);
    if (g >= groups->count) return;
    const int e = groups->expert[g], rows = groups->size[g];
    const auto* w = static_cast<const unsigned char*>(ids.table[e]);
    const auto* x = static_cast<const block_q8_1*>(ids.x);
    const auto* slots = groups->slots + groups->start[g];
    if constexpr (Gate == 10 && Up == 10) {
        using W = Weight<10>;
        const int tid = int(threadIdx.x), lane = tid % lanes, part = lane % 16, k0 = lane / 16;
        for (int col = tid / lanes; col < lanes; col += Threads / lanes) {
            const int offset = (int(blockIdx.x) * lanes + col) * 8 + k0;
            const auto* gw = reinterpret_cast<const W::Block*>(w) + offset;
            const auto* uw = reinterpret_cast<const W::Block*>(w + up_offset) + offset;
            W gate[4], up[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                gate[i] = W::load(gw[2 * i], part, grid);
                up[i] = W::load(uw[2 * i], part, grid);
            }
            for (int row = 0; row < rows; ++row) {
                const auto* a = x + (slots[row] / 8) * (fp32_k / lanes) + 8 * k0;
                auto v = W::pair(gate[0], up[0], a, part);
                int p = part;
#pragma unroll
                for (int i = 1; i < 4; ++i) {
                    // Limit live masks and partials to one K partition.
#if defined(__HIP_PLATFORM_AMD__)
                    asm volatile("" : "+v"(p), "+v"(v.x), "+v"(v.y));
#endif
                    const auto next = W::pair(gate[i], up[i], a + 16 * i, p);
                    v.x += next.x;
                    v.y += next.y;
                }
#if defined(__MUSA_BUILD__)
                const int rbase = tid - lane;
                s_ra[tid] = v.x;
                s_rb[tid] = v.y;
                __syncthreads();
                if (lane < 16) { s_ra[rbase + lane] += s_ra[rbase + lane + 16]; s_rb[rbase + lane] += s_rb[rbase + lane + 16]; }
                __syncthreads();
                if (lane < 8)  { s_ra[rbase + lane] += s_ra[rbase + lane + 8];  s_rb[rbase + lane] += s_rb[rbase + lane + 8]; }
                __syncthreads();
                if (lane < 4)  { s_ra[rbase + lane] += s_ra[rbase + lane + 4];  s_rb[rbase + lane] += s_rb[rbase + lane + 4]; }
                __syncthreads();
                if (lane < 2)  { s_ra[rbase + lane] += s_ra[rbase + lane + 2];  s_rb[rbase + lane] += s_rb[rbase + lane + 2]; }
                __syncthreads();
                if (lane == 0) {
                    values[0][row][col] = s_ra[rbase] + s_ra[rbase + 1];
                    values[1][row][col] = s_rb[rbase] + s_rb[rbase + 1];
                }
                __syncthreads();
#else
                float pair[] = {v.x, v.y};
                const float sum = ts::tsum<2>(pair, lane);
                if (lane == 0 || lane == 16) values[lane / 16][row][col] = sum;
#endif
            }
        }
    } else {
#if defined(__MUSA_BUILD__)
        hoisted_gate_projection<Gate, Threads>(w, x, slots, rows, int(blockIdx.x), grid, values[0], s_ra, s_rb);
        if constexpr ((Gate == 18 || Gate == 21) && (Up == 18 || Up == 21)) __syncthreads();
        hoisted_gate_projection<Up, Threads>(w + up_offset, x, slots, rows, int(blockIdx.x), grid, values[1], s_ra, s_rb);
#else
        hoisted_gate_projection<Gate, Threads>(w, x, slots, rows, int(blockIdx.x), grid, values[0]);
        if constexpr ((Gate == 18 || Gate == 21) && (Up == 18 || Up == 21)) __syncthreads();
        hoisted_gate_projection<Up, Threads>(w + up_offset, x, slots, rows, int(blockIdx.x), grid, values[1]);
#endif
    }
    __syncthreads();
    const float gate_scale = gs ? gs[e] : 1.0f, up_scale = us ? us[e] : 1.0f;
    const int tid = int(threadIdx.x), lane = tid % lanes;
#if defined(__MUSA_BUILD__)
    constexpr int warps = Threads / lanes;
    const int col = tid / lanes;
    for (int r0 = 0; r0 < rows; r0 += warps) {
        const int row = r0 + col;
        const bool active = row < rows;
        const float v = active ? device::swiglu(values[0][row][lane] * gate_scale, values[1][row][lane] * up_scale, limit) : 0.0f;
        block_q8_1* dst = active ? (q + slots[row] * (width / lanes) + blockIdx.x) : nullptr;
        device::musa_smem_quantize32(s_ra, s_rb, tid, v, active, dst);
        if (r0 + warps < rows) __syncthreads();
    }
#else
    for (int row = tid / lanes; row < rows; row += Threads / lanes) {
        const float v = device::swiglu(values[0][row][lane] * gate_scale, values[1][row][lane] * up_scale, limit);
        device::quantize(v, lane, q + slots[row] * (width / lanes) + blockIdx.x);
    }
#endif
}
#endif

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

#if defined(__CUDACC__) && !defined(__HIPCC__)
bool cuda_direct(int type, const strata::kernels::MmvqSlots& args, int count, int k, int n, void* stream) {
#if defined(__MUSA_BUILD__)
    if (!stream || count < 1 || count > strata::kernels::kMmvqSlotsMax || n <= 0 || (n & 3) != 0) return false;
#else
    if (!stream || count < 1 || count > 8 || n <= 0 || (n & 3) != 0) return false;
#endif
    for (int i = 0; i < count; ++i) {
        if (!args.w[i] || !args.x[i] || !args.y[i]) return false;
    }
    const bool ink_down = (type == 20 || type == 42) && k == 1152 && n == 2304;
    const bool ink_gate = (type == 16 || type == 17 || type == 19 || type == 22 || type == 29) && k == 2304 && n == 2304;
#if defined(__MUSA_BUILD__)
    // MUSA mp_21: upstream mmvq_slots_* kernels suffer 10x+ slowdown from warp-shuffle/staging;
    // route all Qwen4/Sage routed expert shapes up to kMmvqSlotsMax (32) slots via direct_experts<T>.
    const bool qwen_sage =
        (type == 10 || type == 17 || type == 18 || type == 21 || type == 22) &&
        ((k == 2048 && (n == 512 || n == 1024)) || ((k == 512 || k == 1024) && n == 2048));
#else
    // Qwen4 / Sage partial-residency direct slots: strictly keep microbench WIN (>=1.03x) shapes only;
    // prune LOSE (e.g. IQ3_S 512x2048 at 0.92x) and NEUTRAL shapes so stock handles them.
    const bool qwen_sage =
        (type == 10 && ((k == 2048 && (n == 512 || n == 1024)) || (k == 512 && n == 2048))) ||
        (type == 17 && k == 512 && n == 2048) ||
        (type == 18 && k == 2048 && (n == 512 || n == 1024)) ||
        (type == 21 && k == 2048 && n == 1024) ||
        (type == 22 && ((k == 512 && n == 2048) || (k == 2048 && (n == 512 || n == 1024))));
#endif
    if (!ink_down && !ink_gate && !qwen_sage) return false;
    const auto s = static_cast<hipStream_t>(stream);
    const dim3 grid(n / 4, count);
#define DIRECT(T) case T: direct_experts<T><<<grid, 128, 0, s>>>(args, k / Weight<T>::k); break
    switch (type) {
    DIRECT(10); DIRECT(16); DIRECT(17); DIRECT(18); DIRECT(19); DIRECT(20); DIRECT(21); DIRECT(22); DIRECT(29); DIRECT(42);
    default: return false;
    }
#undef DIRECT
    check_launch("resident expert MMVQ");
    return true;
}
#endif

void dense(const void* w, const void* x, float* y, int k, int n, int rows, void* stream,
           const void* w2, float* y2, int n2) {
    const Matrix a{static_cast<const block_q8_0*>(w), y, n}, b{static_cast<const block_q8_0*>(w2), y2, n2};
    const auto* xq = static_cast<const block_q8_1*>(x);
    auto s = static_cast<hipStream_t>(stream);
    switch (rows) {
#define HERD_DENSE(R) case R: launch_dense<R>(a, b, xq, k / 32, s); break
    HERD_DENSE(1);  HERD_DENSE(2);  HERD_DENSE(3);  HERD_DENSE(4);
    HERD_DENSE(5);  HERD_DENSE(6);  HERD_DENSE(7);  HERD_DENSE(8);
    HERD_DENSE(9);  HERD_DENSE(10); HERD_DENSE(11); HERD_DENSE(12);
    HERD_DENSE(13); HERD_DENSE(14); HERD_DENSE(15); HERD_DENSE(16);
#undef HERD_DENSE
    default: std::abort();
    }
    check_launch("batched Q8_0");
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__MUSA_BUILD__)
bool routed_gate_up_supported(int type, int k, int width, int count) {
    if (k != fp32_k || width != 512 || count < 8 || count > max_assignments || count % 8) return false;
    if (type == 10) return count == 8 || count == 56 || (count >= 72 && count <= 88);
    return type == 17 || type == 18 || type == 21 || type == 22;
}

bool mixed_gate_up_supported(int gate, int up, int k, int width, int count) {
    return count > 8 && routed_gate_up_supported(gate, k, width, count) &&
        ((up == 10 && (gate == 22 || (gate == 18 && count > 16))) || (up == 18 && gate == 21));
}

void mixed_gate_up_q8(int gate, int up, const MmvqIds& ids, int count, int width, size_t up_offset, void* q,
                      float limit, const float* gs, const float* us, void* stream) {
    const auto s = static_cast<hipStream_t>(stream);
    const dim3 grid(width / 32, count);
    auto* out = static_cast<block_q8_1*>(q);
    auto launch = [&](auto g, auto u) {
        if (count > 64)
            hoisted_gate_up_q8<decltype(g)::value, decltype(u)::value, 512><<<grid, 512, 0, s>>>(
                ids, width, up_offset, out, limit, gs, us);
        else
            hoisted_gate_up_q8<decltype(g)::value, decltype(u)::value, 256><<<grid, 256, 0, s>>>(
                ids, width, up_offset, out, limit, gs, us);
    };
    if (gate == 18 && up == 10) launch(std::integral_constant<int, 18>{}, std::integral_constant<int, 10>{});
    else if (gate == 22 && up == 10) launch(std::integral_constant<int, 22>{}, std::integral_constant<int, 10>{});
    else if (gate == 21 && up == 18) launch(std::integral_constant<int, 21>{}, std::integral_constant<int, 18>{});
    else std::abort();
    check_launch("grouped mixed gate/up SwiGLU Q8_1");
}

void routed_gate_up_q8(int type, const MmvqIds& ids, int count, int width, void* q, float limit,
                       const float* gs, const float* us, void* stream) {
    auto s = static_cast<hipStream_t>(stream);
    const dim3 grid(width / 32, count);
    auto* out = static_cast<block_q8_1*>(q);
    if (type == 10 && count > 8) {
        const size_t up_offset = size_t(width) * (fp32_k / 256) * sizeof(block_q2_K);
        if (count > 64)
            hoisted_gate_up_q8<10, 10, 512><<<grid, 512, 0, s>>>(ids, width, up_offset, out, limit, gs, us);
        else
            hoisted_gate_up_q8<10, 10, 256><<<grid, 256, 0, s>>>(ids, width, up_offset, out, limit, gs, us);
        check_launch("grouped Q2_K gate/up SwiGLU Q8_1");
        return;
    }
    switch (type) {
#define HERD_FUSED_EXPERT(T) case T: \
    if constexpr (T != 10) { \
        if (count > 64) { \
            tiled_experts_multi_gate_up_swiglu_quant<T, 512><<<grid, 512, 0, s>>>(ids, width, out, limit, gs, us); \
            break; \
        } \
        if (count > 16) { \
            tiled_experts_multi_gate_up_swiglu_quant<T, 256><<<grid, 256, 0, s>>>(ids, width, out, limit, gs, us); \
            break; \
        } \
    } \
    tiled_experts_gate_up_swiglu_quant<T><<<grid, 512, 0, s>>>(ids, width, out, limit, gs, us); break
    HERD_FUSED_EXPERT(10);
    HERD_FUSED_EXPERT(17);
    HERD_FUSED_EXPERT(18);
    HERD_FUSED_EXPERT(21);
    HERD_FUSED_EXPERT(22);
#undef HERD_FUSED_EXPERT
    default: std::abort();
    }
    check_launch("grouped routed gate/up SwiGLU Q8_1");
}
#endif

#if defined(__HIP_PLATFORM_AMD__)
void shared_gate_up_q8(const void* gate, const void* up, const void* xq, void* q, int rows,
                       float limit, void* stream, const void* gate_weights, const float* x,
                       float* sigmoid_gate, bool gate_bf16) {
    const auto* g = static_cast<const block_q8_0*>(gate);
    const auto* u = static_cast<const block_q8_0*>(up);
    const auto* in = static_cast<const block_q8_1*>(xq);
    auto* out = static_cast<block_q8_1*>(q);
    auto s = static_cast<hipStream_t>(stream);
    constexpr int tiles = shared_width / 32 + 1;
    // A wide CTA processes all 32 columns together. Chunking the sequence
    // rows gives enough resident CTAs without widening each dot's state.
    auto dispatch = [&](auto bf16_tag) {
        constexpr bool B = decltype(bf16_tag)::value;
        switch (rows) {
#define HERD_SHARED_FULL(R) case R: shared_gate_up_swiglu_quant<R, 512, true, B><<<tiles, 512, 0, s>>>(g, u, in, out, limit, gate_weights, x, sigmoid_gate, rows); break
#define HERD_SHARED_CHUNK(R, N) case R: shared_gate_up_swiglu_quant<N, 1024, false, B><<<dim3(tiles, (R + N - 1) / N), 1024, 0, s>>>(g, u, in, out, limit, gate_weights, x, sigmoid_gate, rows); break
        HERD_SHARED_FULL(1); HERD_SHARED_FULL(2); HERD_SHARED_FULL(3); HERD_SHARED_FULL(4);
        HERD_SHARED_FULL(7); HERD_SHARED_FULL(8);
        HERD_SHARED_CHUNK(5, 4); HERD_SHARED_CHUNK(6, 4); HERD_SHARED_CHUNK(9, 3);
        HERD_SHARED_CHUNK(10, 4); HERD_SHARED_CHUNK(11, 4); HERD_SHARED_CHUNK(12, 4);
        HERD_SHARED_CHUNK(13, 8); HERD_SHARED_CHUNK(14, 8); HERD_SHARED_CHUNK(15, 3); HERD_SHARED_CHUNK(16, 7);
#undef HERD_SHARED_CHUNK
#undef HERD_SHARED_FULL
        default: std::abort();
        }
    };
    if (gate_bf16) dispatch(std::true_type{});
    else dispatch(std::false_type{});
    check_launch("shared gate/up SwiGLU Q8_1");
}
#endif

void gated_down(const void* w, const void* x, float* y, int n, int rows, const float* gate, void* stream) {
    const Matrix a{static_cast<const block_q8_0*>(w), y, n};
    const auto* xq = static_cast<const block_q8_1*>(x);
    const auto s = static_cast<hipStream_t>(stream);
    const unsigned grid = (n + 3) / 4;
    switch (rows) {
#define HERD_GATED(R) case R: dense_short_q8<R, true><<<grid, 128, 0, s>>>(a, {}, xq, gate); break
    HERD_GATED(1);  HERD_GATED(2);  HERD_GATED(3);  HERD_GATED(4);
    HERD_GATED(5);  HERD_GATED(6);  HERD_GATED(7);  HERD_GATED(8);
    HERD_GATED(9);  HERD_GATED(10); HERD_GATED(11); HERD_GATED(12);
    HERD_GATED(13); HERD_GATED(14); HERD_GATED(15); HERD_GATED(16);
#undef HERD_GATED
    default: std::abort();
    }
    check_launch("gated Q8_0 down");
}

__device__ __forceinline__ float shfl_xor_warp(float x, int mask) {
#if defined(__CUDA_ARCH__)
    return __shfl_xor_sync(0xffffffffu, x, mask, 32);
#else
    return __shfl_xor(x, mask, 32);
#endif
}

// Each 32-lane warp independently computes N output columns with 0 LDS and
// 0 __syncthreads(), sharing each loaded activation XCache across all N columns.
// When Strided4 is true (nb > 4 * blk_per_wave), accumulate the 4 warp-strided
// K-partitions separately and fold ascending (((w0 + w1) + w2) + w3) to stay
// bit-for-bit identical to upstream 4-warp native_mmvq.
template<int Type, int R, int N, bool Gated = false, bool Strided4 = false>
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(128, (R == 1 || (R <= 2 && N == 2)) ? 4 : 2) batched_kquant(
#else
__global__ void __launch_bounds__(128, (R <= 2 && N == 2) ? 4 : 2) batched_kquant(
#endif
    const void* w, float* y, int n, const void* w2, float* y2, int n2,
    const block_q8_1* x, int k, const float* gate) {
    using W = Weight<Type>;
    using Block = typename W::Block;
    constexpr int cols_per_cta = 4 * N;
    const int tiles_a = (n + cols_per_cta - 1) / cols_per_cta;
    int tile = int(blockIdx.x);
    bool is_b = false;
    if (w2 && tile >= tiles_a) {
        tile -= tiles_a;
        is_b = true;
    }
    const auto* wb = static_cast<const Block*>(is_b ? w2 : w);
    float* y_out = is_b ? y2 : y;
    const int y_n = is_b ? n2 : n;
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int output = (tile * 4 + warp) * N;
#if !defined(__MUSA_BUILD__)
    if (output >= y_n) return;
#endif
    const bool valid_warp = output < y_n;
    const int part = lane & (W::lanes_per_block - 1);
    constexpr int blk_per_wave = 32 / W::lanes_per_block;
    constexpr int bpi = 4 * blk_per_wave;
    const int sub = blk_per_wave > 1 ? (lane / W::lanes_per_block) : 0;
    const int nb = k >> 8;
    const int x_blocks = k >> 5;
    const block_q8_1* x_src = x;
    float acc[R][N]{};
    if (valid_warp) {
        if constexpr (!Strided4) {
            for (int k_base = sub; k_base < nb; k_base += blk_per_wave) {
#if defined(__MUSA_BUILD__)
                if constexpr (R == 1) {
                    const auto xc = W::load_x(x_src + size_t(k_base) * 8, part);
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const int col = min(output + j, y_n - 1);
                        acc[0][j] += W::load(wb[size_t(col) * nb + k_base], part, nullptr).apply_x(xc);
                    }
                } else {
                    W ws[N];
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const int col = min(output + j, y_n - 1);
                        ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const auto xc = W::load_x(x_src + size_t(r) * x_blocks + size_t(k_base) * 8, part);
#pragma unroll
                        for (int j = 0; j < N; ++j) acc[r][j] += ws[j].apply_x(xc);
                    }
                }
#else
                W ws[N];
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const int col = min(output + j, y_n - 1);
                    ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const auto xc = W::load_x(x_src + size_t(r) * x_blocks + size_t(k_base) * 8, part);
#pragma unroll
                    for (int j = 0; j < N; ++j) acc[r][j] += ws[j].apply_x(xc);
                }
#endif
            }
        } else {
            for (int w_idx = 0; w_idx < 4; ++w_idx) {
                float part_acc[R][N]{};
                for (int k_base = w_idx * blk_per_wave + sub; k_base < nb; k_base += bpi) {
#if defined(__MUSA_BUILD__)
                    if constexpr (R == 1) {
                        const auto xc = W::load_x(x_src + size_t(k_base) * 8, part);
#pragma unroll
                        for (int j = 0; j < N; ++j) {
                            const int col = min(output + j, y_n - 1);
                            part_acc[0][j] += W::load(wb[size_t(col) * nb + k_base], part, nullptr).apply_x(xc);
                        }
                    } else {
                        W ws[N];
#pragma unroll
                        for (int j = 0; j < N; ++j) {
                            const int col = min(output + j, y_n - 1);
                            ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const auto xc = W::load_x(x_src + size_t(r) * x_blocks + size_t(k_base) * 8, part);
#pragma unroll
                            for (int j = 0; j < N; ++j) part_acc[r][j] += ws[j].apply_x(xc);
                        }
                    }
#else
                    W ws[N];
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const int col = min(output + j, y_n - 1);
                        ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const auto xc = W::load_x(x_src + size_t(r) * x_blocks + size_t(k_base) * 8, part);
#pragma unroll
                        for (int j = 0; j < N; ++j) part_acc[r][j] += ws[j].apply_x(xc);
                    }
#endif
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        if (w_idx == 0) acc[r][j] = part_acc[r][j];
                        else acc[r][j] += part_acc[r][j];
                    }
                }
            }
        }
    }
#if defined(__MUSA_BUILD__)
    constexpr int K = R * N;
    __shared__ float s_red[K][128];
    const int base = warp << 5;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < N; ++j)
            s_red[r * N + j][tid] = acc[r][j];
    __syncthreads();
    if (lane < 8) {
#pragma unroll
        for (int k0 = 0; k0 < K; ++k0) {
            s_red[k0][base + lane] = (s_red[k0][base + lane] + s_red[k0][base + lane + 8]) +
                                     (s_red[k0][base + lane + 16] + s_red[k0][base + lane + 24]);
        }
    }
    __syncthreads();
    if (lane == 0 && valid_warp) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if (output + j < y_n) {
                    float v = device::musa_smem_sum8(s_red[r * N + j] + base);
                    if constexpr (Gated) v *= gate[r];
                    y_out[size_t(r) * y_n + output + j] = v;
                }
            }
        }
    }
#else
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float v = acc[r][j];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += shfl_xor_warp(v, off);
            if (lane == 0 && output + j < y_n) {
                if constexpr (Gated) v *= gate[r];
                y_out[size_t(r) * y_n + output + j] = v;
            }
        }
    }
#endif
}

template<int Type, int R, bool Gated = false>
void launch_kquant(const void* w, const void* x, float* y, int k, int n,
                   const void* w2, float* y2, int n2, const float* gate, hipStream_t s) {
    constexpr int bpi = 4 * (32 / Weight<Type>::lanes_per_block);
    const bool strided4 = (k >> 8) > bpi;
    auto launch = [&](auto strided_tag) {
        constexpr bool S4 = decltype(strided_tag)::value;
#if defined(__MUSA_BUILD__)
        // On MTT S80, R==1 with N=4 shares each loaded XCache across 4 columns while keeping
        // minimal 2 KiB reduction SMEM and full MP occupancy (14 CTAs/MP).
        if constexpr (R == 1) {
            if (n >= 2048 && (!w2 || n2 >= 2048)) {
                constexpr int N = 4;
                const unsigned grid = (n + 4 * N - 1) / (4 * N) + (w2 ? (n2 + 4 * N - 1) / (4 * N) : 0);
                batched_kquant<Type, R, N, Gated, S4><<<grid, 128, 0, s>>>(
                    w, y, n, w2, y2, n2, static_cast<const block_q8_1*>(x), k, gate);
                return;
            }
        }
#endif
        // On RDNA2 (64 VGPRs/wave @ 4 CTAs/CU), R >= 3 with N == 2 spills acc/ws to scratch DRAM
        // (~2x slowdown on Q4_K/Q5_K/Q6_K); switch to N = 1 for R >= 3 to stay zero-spill.
        if (R >= 3 || (n <= 512 && (!w2 || n2 <= 512))) {
            constexpr int N = 1;
            const unsigned grid = (n + 4 * N - 1) / (4 * N) + (w2 ? (n2 + 4 * N - 1) / (4 * N) : 0);
            batched_kquant<Type, R, N, Gated, S4><<<grid, 128, 0, s>>>(
                w, y, n, w2, y2, n2, static_cast<const block_q8_1*>(x), k, gate);
        } else {
            constexpr int N = 2;
            const unsigned grid = (n + 4 * N - 1) / (4 * N) + (w2 ? (n2 + 4 * N - 1) / (4 * N) : 0);
            batched_kquant<Type, R, N, Gated, S4><<<grid, 128, 0, s>>>(
                w, y, n, w2, y2, n2, static_cast<const block_q8_1*>(x), k, gate);
        }
    };
    if (strided4) launch(std::true_type{});
    else launch(std::false_type{});
}

template<int R, bool Sigmoid, bool GateBf16 = false>
__global__ void __launch_bounds__(512) shared_gate_up_swiglu_quant_q5k(
    const block_q5_K* gate, const block_q5_K* up, const block_q8_1* xq, block_q8_1* q,
    float limit, const void* gate_weights, const float* x, float* sigmoid_gate) {
    constexpr int lanes = 32, sh_width = 512, nb = fp32_k / 256, x_blocks = fp32_k / lanes, P = ts::pow2_ceil(R);
    __shared__ float partial[16][P];
    if (blockIdx.x == sh_width / lanes) {
        device::fp32_column<P, Sigmoid, R, 512, GateBf16>(gate_weights, x, sigmoid_gate, 1, R, partial);
        return;
    }
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int part = lane & 15, sub = lane >> 4;
    const int base = int(blockIdx.x) * lanes;
    __shared__ float vals[2][R][lanes];
#if defined(__MUSA_BUILD__)
    __shared__ float s_g[512];
    __shared__ float s_u[512];
    const int rbase = warp << 5;
    // Wave 18: keep load_x shared across all 4 Q5_K columns while holding only ONE Weight<13>
    // live at a time (cuts peak live weight registers by 75% vs 4 live weights), and fold
    // the 32-lane SMEM reduction to 2 barriers (4-way + 8-way).
    float ga[2][R]{}, ua[2][R]{};
    const int col0 = base + warp * 2;
    for (int b_off = 0; b_off < nb; b_off += 2) {
        const int kb = b_off + sub;
        Weight<13>::XCache xc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            xc[r] = Weight<13>::load_x(xq + size_t(r) * x_blocks + kb * 8, part);
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const Weight<13> gw = Weight<13>::load(gate[size_t(col0 + c) * nb + kb], part, nullptr);
#pragma unroll
            for (int r = 0; r < R; ++r) ga[c][r] += gw.apply_x(xc[r]);
            const Weight<13> uw = Weight<13>::load(up[size_t(col0 + c) * nb + kb], part, nullptr);
#pragma unroll
            for (int r = 0; r < R; ++r) ua[c][r] += uw.apply_x(xc[r]);
        }
    }
    for (int c = 0; c < 2; ++c) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            s_g[tid] = ga[c][r];
            s_u[tid] = ua[c][r];
            __syncthreads();
            if (lane < 8) {
                s_g[rbase + lane] = (s_g[rbase + lane] + s_g[rbase + lane + 8]) +
                                    (s_g[rbase + lane + 16] + s_g[rbase + lane + 24]);
                s_u[rbase + lane] = (s_u[rbase + lane] + s_u[rbase + lane + 8]) +
                                    (s_u[rbase + lane + 16] + s_u[rbase + lane + 24]);
            }
            __syncthreads();
            if (lane == 0) {
                vals[0][r][warp * 2 + c] = device::musa_smem_sum8(s_g + rbase);
                vals[1][r][warp * 2 + c] = device::musa_smem_sum8(s_u + rbase);
            }
            __syncthreads();
        }
    }
#else
    for (int c = 0; c < 2; ++c) {
        const int col = base + warp * 2 + c;
        float ga[R]{}, ua[R]{};
        for (int b_off = 0; b_off < nb; b_off += 2) {
            const int kb = b_off + sub;
            const Weight<13> g0 = Weight<13>::load(gate[size_t(col) * nb + kb], part, nullptr);
            const Weight<13> u0 = Weight<13>::load(up[size_t(col) * nb + kb], part, nullptr);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const auto xc = Weight<13>::load_x(xq + size_t(r) * x_blocks + kb * 8, part);
                ga[r] += g0.apply_x(xc);
                ua[r] += u0.apply_x(xc);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float gs = ga[r], us = ua[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gs += shfl_xor_warp(gs, off);
                us += shfl_xor_warp(us, off);
            }
            if (lane == 0) {
                vals[0][r][warp * 2 + c] = gs;
                vals[1][r][warp * 2 + c] = us;
            }
        }
    }
#endif
    __syncthreads();
#if defined(__MUSA_BUILD__)
    for (int r0 = 0; r0 < R; r0 += 16) {
        const int r = r0 + warp;
        const bool active = r < R;
        const float v = active ? device::swiglu(vals[0][r][lane], vals[1][r][lane], limit) : 0.0f;
        block_q8_1* dst = active ? (q + size_t(r) * (sh_width / lanes) + blockIdx.x) : nullptr;
        device::musa_smem_quantize32(s_g, s_u, tid, v, active, dst);
        if (r0 + 16 < R) __syncthreads();
    }
#else
    for (int r = warp; r < R; r += 16) {
        const float v = device::swiglu(vals[0][r][lane], vals[1][r][lane], limit);
        device::quantize(v, lane, q + size_t(r) * (sh_width / lanes) + blockIdx.x);
    }
#endif
}

bool kquant_supported(int type, int k, int n, int rows) {
    return (type == 12 || type == 13 || type == 14) && k > 0 && k % 256 == 0 &&
           n > 0 && rows >= 1 && rows <= max_rows;
}

void dense_typed(int type, const void* w, const void* x, float* y, int k, int n, int rows, void* stream,
                 const void* w2, float* y2, int n2) {
    if (type == 8) {
        dense(w, x, y, k, n, rows, stream, w2, y2, n2);
        return;
    }
    auto s = static_cast<hipStream_t>(stream);
#define HERD_KQ_R(T, R) case R: launch_kquant<T, R, false>(w, x, y, k, n, w2, y2, n2, nullptr, s); break
#define HERD_KQ_ALL(T) \
    HERD_KQ_R(T, 1);  HERD_KQ_R(T, 2);  HERD_KQ_R(T, 3);  HERD_KQ_R(T, 4); \
    HERD_KQ_R(T, 5);  HERD_KQ_R(T, 6);  HERD_KQ_R(T, 7);  HERD_KQ_R(T, 8); \
    HERD_KQ_R(T, 9);  HERD_KQ_R(T, 10); HERD_KQ_R(T, 11); HERD_KQ_R(T, 12); \
    HERD_KQ_R(T, 13); HERD_KQ_R(T, 14); HERD_KQ_R(T, 15); HERD_KQ_R(T, 16)
    switch (type) {
    case 12:
        switch (rows) { HERD_KQ_ALL(12); default: std::abort(); }
        break;
    case 13:
        switch (rows) { HERD_KQ_ALL(13); default: std::abort(); }
        break;
    case 14:
        switch (rows) { HERD_KQ_ALL(14); default: std::abort(); }
        break;
    default: std::abort();
    }
#undef HERD_KQ_ALL
#undef HERD_KQ_R
    check_launch("batched K-quant");
}

void shared_gate_up_typed(int type, const void* gate, const void* up, const void* xq, void* q, int rows,
                          float limit, void* stream, const void* gate_weights, const float* x,
                          float* sigmoid_gate, bool defer_sum, bool gate_bf16) {
#if defined(__HIP_PLATFORM_AMD__)
    if (type == 8 && !defer_sum) {
        shared_gate_up_q8(gate, up, xq, q, rows, limit, stream, gate_weights, x, sigmoid_gate, gate_bf16);
        return;
    }
#endif
    if (type != 13) std::abort();
    const auto* g = static_cast<const block_q5_K*>(gate);
    const auto* u = static_cast<const block_q5_K*>(up);
    const auto* in = static_cast<const block_q8_1*>(xq);
    auto* out = static_cast<block_q8_1*>(q);
    auto s = static_cast<hipStream_t>(stream);
    constexpr int tiles = 512 / 32 + 1;
    auto dispatch = [&](auto bf16_tag) {
        constexpr bool B = decltype(bf16_tag)::value;
        switch (rows) {
#define HERD_Q5K_SH(R) case R: \
    if (defer_sum) shared_gate_up_swiglu_quant_q5k<R, false, B><<<tiles, 512, 0, s>>>(g, u, in, out, limit, gate_weights, x, sigmoid_gate); \
    else shared_gate_up_swiglu_quant_q5k<R, true, B><<<tiles, 512, 0, s>>>(g, u, in, out, limit, gate_weights, x, sigmoid_gate); break
        HERD_Q5K_SH(1);  HERD_Q5K_SH(2);  HERD_Q5K_SH(3);  HERD_Q5K_SH(4);
        HERD_Q5K_SH(5);  HERD_Q5K_SH(6);  HERD_Q5K_SH(7);  HERD_Q5K_SH(8);
        HERD_Q5K_SH(9);  HERD_Q5K_SH(10); HERD_Q5K_SH(11); HERD_Q5K_SH(12);
        HERD_Q5K_SH(13); HERD_Q5K_SH(14); HERD_Q5K_SH(15); HERD_Q5K_SH(16);
#undef HERD_Q5K_SH
        default: std::abort();
        }
    };
    if (gate_bf16) dispatch(std::true_type{});
    else dispatch(std::false_type{});
    check_launch("shared Q5_K gate/up SwiGLU Q8_1");
}

void gated_down_typed(int type, const void* w, const void* x, float* y, int k, int n, int rows,
                      const float* gate, void* stream) {
    if (type == 8 && gate) {
        gated_down(w, x, y, n, rows, gate, stream);
        return;
    }
    auto s = static_cast<hipStream_t>(stream);
    if (type == 8) {
        dense(w, x, y, k, n, rows, stream);
        return;
    }
    if (type != 13) std::abort();
#define HERD_Q5K_DN(R) case R: \
    if (gate) launch_kquant<13, R, true>(w, x, y, k, n, nullptr, nullptr, 0, gate, s); \
    else launch_kquant<13, R, false>(w, x, y, k, n, nullptr, nullptr, 0, nullptr, s); break
    switch (rows) {
    HERD_Q5K_DN(1);  HERD_Q5K_DN(2);  HERD_Q5K_DN(3);  HERD_Q5K_DN(4);
    HERD_Q5K_DN(5);  HERD_Q5K_DN(6);  HERD_Q5K_DN(7);  HERD_Q5K_DN(8);
    HERD_Q5K_DN(9);  HERD_Q5K_DN(10); HERD_Q5K_DN(11); HERD_Q5K_DN(12);
    HERD_Q5K_DN(13); HERD_Q5K_DN(14); HERD_Q5K_DN(15); HERD_Q5K_DN(16);
    default: std::abort();
    }
#undef HERD_Q5K_DN
    check_launch("gated Q5_K down");
}

namespace {

__device__ __forceinline__ float q4_gr_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ int q4_gr_sub32_u6x4(unsigned x) {
    return static_cast<int>(((x | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

// Single-CTA 32-column fused GR Up GEMV + Sigmoid Gate + Stream Mean + block-local Q8_1 quant.
// Owns 1 complete Q8_1 block (32 columns) so quantization uses only intra-CTA __syncthreads()
// with zero __threadfence(), zero atomicAdd(), and 8x less global lo_xq traffic.
// On MUSA mp_21 (warpSize=128, 32 MPs), 512 threads/CTA (16 logical 32-lane warps = 4 native
// warps/CTA, 2 CTAs/MP) saturates latency hiding across all 32 MPs with only 5.6 KiB SMEM.
#if defined(__MUSA_BUILD__)
constexpr int kGrUpThreads = 512;
#else
constexpr int kGrUpThreads = 128;
#endif

template<int MAX_T, bool QUANT, int Threads = kGrUpThreads>
__global__ void __launch_bounds__(Threads)
q4_gr_up_q6k_nofence_kernel(const block_q6_K* __restrict__ w_up,
                            const block_q8_1* __restrict__ lo_xq,
                            const float* __restrict__ xn,
                            float* __restrict__ mixed,
                            block_q8_1* __restrict__ mixed_xq,
                            int n_embd, int hc, int hc_lr, int rows,
                            const float* __restrict__ lo_f32 = nullptr) {
    constexpr int warps = Threads >> 5;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];
#if defined(__MUSA_BUILD__)
    __shared__ float s_qabs[Threads];
    __shared__ float s_qval[Threads];
#endif

    const int d0 = int(blockIdx.x) << 5;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

#if defined(__MUSA_BUILD__)
    if (!lo_xq && lo_f32) {
        // Wave 12: zero-shfl in-SMEM Q8_1 quantization directly from 1 KiB FP32 lo_f32
        // (eliminates global lo_xq traffic and enables 33-CTA 32-MP saturated q4_gr_down).
        const int total_blks = rows * nb_q8;
        for (int b_off = 0; b_off < total_blks; b_off += warps) {
            const int gb = b_off + warp;
            const bool active = gb < total_blks;
            const int t = active ? (gb / nb_q8) : 0;
            const int b = active ? (gb - t * nb_q8) : 0;
            const float xv = active ? lo_f32[size_t(t) * hc_lr + (b << 5) + lane] : 0.0f;
            const int base = warp << 5;
            s_qabs[tid] = fabsf(xv);
            __syncthreads();
            if (lane < 8) {
                s_qabs[base + lane] = fmaxf(fmaxf(s_qabs[base + lane], s_qabs[base + lane + 8]),
                                            fmaxf(s_qabs[base + lane + 16], s_qabs[base + lane + 24]));
            }
            __syncthreads();
            if (lane == 0) s_qabs[base] = device::musa_smem_max8(s_qabs + base);
            __syncthreads();
            if (active) {
                const float peak = s_qabs[base];
                const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(peak, 127.0f));
                reinterpret_cast<int8_t*>(s_u[t])[(b << 5) + lane] = strata::kernels::q8_1_quant(xv, d, peak);
                if (lane == 0) s_d8[t][b] = __half2float(__float2half(d));
            }
            __syncthreads();
        }
    } else
#endif
    {
        const int u_per = nb_q8 * 8;
        const int total_u = rows * u_per;
        for (int i = tid; i < total_u; i += Threads) {
            const int t = i / u_per;
            const int rem = i - t * u_per;
            const int b = rem >> 3;
            const int q = rem & 7;
            const block_q8_1* xb = lo_xq + size_t(t) * nb_q8 + b;
            s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
            if (q == 0) s_d8[t][b] = __low2float(xb->ds);
        }
        __syncthreads();
    }

    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;
    const float inv_hc = 1.0f / float(hc);

    for (int col = warp; col < 32; col += warps) {
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t wrow = size_t(c) * n_embd + size_t(d);
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int kbx = 0; kbx < nb256; ++kbx) {
                const block_q6_K* wb = w_up + wrow * nb256 + kbx;
                const unsigned vl = word2(wb->ql, lane);
                const unsigned vh = word2(wb->qh, qh_i) >> vh_shift;
                const int sc0 = wb->scales[scale_offset];
                const int sc1 = wb->scales[scale_offset + 4];
                const float dw = __half2float(wb->d);
                const int vi0 = q4_gr_sub32_u6x4((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u));
                const int vi1 = q4_gr_sub32_u6x4(((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u));
                const int b0 = (kbx << 3) + bq8_offset;
                const int b1 = b0 + 2;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const int u0 = s_u[t][(b0 << 3) + q_lane];
                        const int u1 = s_u[t][(b1 << 3) + q_lane];
                        const float p0 = s_d8[t][b0] * float(dot4(vi0, u0) * sc0);
                        const float sumf = fmaf(s_d8[t][b1], float(dot4(vi1, u1) * sc1), p0);
                        acc[t] += dw * sumf;
                    }
                }
            }
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
#if defined(__MUSA_BUILD__)
                    const float gt = device::musa_smem_sum_subwarp<32>(s_qabs, tid, acc[t]);
#else
                    const float gt = device::warp_sum(acc[t]);
#endif
                    if (lane == t) g_mine = gt;
                }
            }
            if (lane < rows) {
                const float xv = xn[(size_t(lane) * hc + c) * n_embd + size_t(d)];
                mix_lane = fmaf(xv, q4_gr_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            const float out_v = mix_lane * inv_hc;
            mixed[size_t(lane) * n_embd + size_t(d)] = out_v;
            if constexpr (QUANT) s_mix[lane][col] = out_v;
        }
    }

    if constexpr (QUANT) {
        __syncthreads();
        const int nb_out = n_embd >> 5;
#if defined(__MUSA_BUILD__)
        for (int t0 = 0; t0 < rows; t0 += warps) {
            const int t = t0 + warp;
            const bool active = t < rows;
            const float qv = active ? s_mix[t][lane] : 0.0f;
            block_q8_1* dst = active ? (mixed_xq + size_t(t) * nb_out + blockIdx.x) : nullptr;
            device::musa_smem_quantize32(s_qabs, s_qval, tid, qv, active, dst);
            if (t0 + warps < rows) __syncthreads();
        }
#else
        for (int t = warp; t < rows; t += warps) {
            device::quantize(s_mix[t][lane], lane, mixed_xq + size_t(t) * nb_out + blockIdx.x);
        }
#endif
    }
}

template<int MAX_T, bool QUANT, int Threads = kGrUpThreads>
__global__ void __launch_bounds__(Threads)
q4_gr_up_q8_nofence_kernel(const block_q8_0* __restrict__ w_up,
                           const block_q8_1* __restrict__ lo_xq,
                           const float* __restrict__ xn,
                           float* __restrict__ mixed,
                           block_q8_1* __restrict__ mixed_xq,
                           int n_embd, int hc, int hc_lr, int rows,
                           const float* __restrict__ lo_f32 = nullptr) {
    constexpr int warps = Threads >> 5;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];
#if defined(__MUSA_BUILD__)
    __shared__ float s_qabs[Threads];
    __shared__ float s_qval[Threads];
#endif

    const int d0 = int(blockIdx.x) << 5;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb_q8 = hc_lr >> 5;
    const int n_pairs = nb_q8 << 2;

#if defined(__MUSA_BUILD__)
    if (!lo_xq && lo_f32) {
        const int total_blks = rows * nb_q8;
        for (int b_off = 0; b_off < total_blks; b_off += warps) {
            const int gb = b_off + warp;
            const bool active = gb < total_blks;
            const int t = active ? (gb / nb_q8) : 0;
            const int b = active ? (gb - t * nb_q8) : 0;
            const float xv = active ? lo_f32[size_t(t) * hc_lr + (b << 5) + lane] : 0.0f;
            const int base = warp << 5;
            s_qabs[tid] = fabsf(xv);
            __syncthreads();
            if (lane < 8) {
                s_qabs[base + lane] = fmaxf(fmaxf(s_qabs[base + lane], s_qabs[base + lane + 8]),
                                            fmaxf(s_qabs[base + lane + 16], s_qabs[base + lane + 24]));
            }
            __syncthreads();
            if (lane == 0) s_qabs[base] = device::musa_smem_max8(s_qabs + base);
            __syncthreads();
            if (active) {
                const float peak = s_qabs[base];
                const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(peak, 127.0f));
                reinterpret_cast<int8_t*>(s_u[t])[(b << 5) + lane] = strata::kernels::q8_1_quant(xv, d, peak);
                if (lane == 0) s_d8[t][b] = __half2float(__float2half(d));
            }
            __syncthreads();
        }
    } else
#endif
    {
        const int u_per = nb_q8 * 8;
        const int total_u = rows * u_per;
        for (int i = tid; i < total_u; i += Threads) {
            const int t = i / u_per;
            const int rem = i - t * u_per;
            const int b = rem >> 3;
            const int q = rem & 7;
            const block_q8_1* xb = lo_xq + size_t(t) * nb_q8 + b;
            s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
            if (q == 0) s_d8[t][b] = __low2float(xb->ds);
        }
        __syncthreads();
    }

    const float inv_hc = 1.0f / float(hc);
    for (int col = warp; col < 32; col += warps) {
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const block_q8_0* wrow = w_up + (size_t(c) * n_embd + size_t(d)) * nb_q8;
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int p = lane; p < n_pairs; p += 32) {
                const int b = p >> 2;
                const int iqs = (p & 3) << 1;
                const block_q8_0* wb = wrow + b;
                const int v0 = static_cast<int>(word2(wb->qs, iqs));
                const int v1 = static_cast<int>(word2(wb->qs, iqs + 1));
                const float dw = __half2float(wb->d);
                const int base = (b << 3) + iqs;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        int sumi = dot4(v0, s_u[t][base]);
                        sumi = dot4(v1, s_u[t][base + 1], sumi);
                        acc[t] += dw * s_d8[t][b] * float(sumi);
                    }
                }
            }
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
#if defined(__MUSA_BUILD__)
                    const float gt = device::musa_smem_sum_subwarp<32>(s_qabs, tid, acc[t]);
#else
                    const float gt = device::warp_sum(acc[t]);
#endif
                    if (lane == t) g_mine = gt;
                }
            }
            if (lane < rows) {
                const float xv = xn[(size_t(lane) * hc + c) * n_embd + size_t(d)];
                mix_lane = fmaf(xv, q4_gr_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            const float out_v = mix_lane * inv_hc;
            mixed[size_t(lane) * n_embd + size_t(d)] = out_v;
            if constexpr (QUANT) s_mix[lane][col] = out_v;
        }
    }

    if constexpr (QUANT) {
        __syncthreads();
        const int nb_out = n_embd >> 5;
#if defined(__MUSA_BUILD__)
        for (int t0 = 0; t0 < rows; t0 += warps) {
            const int t = t0 + warp;
            const bool active = t < rows;
            const float qv = active ? s_mix[t][lane] : 0.0f;
            block_q8_1* dst = active ? (mixed_xq + size_t(t) * nb_out + blockIdx.x) : nullptr;
            device::musa_smem_quantize32(s_qabs, s_qval, tid, qv, active, dst);
            if (t0 + warps < rows) __syncthreads();
        }
#else
        for (int t = warp; t < rows; t += warps) {
            device::quantize(s_mix[t][lane], lane, mixed_xq + size_t(t) * nb_out + blockIdx.x);
        }
#endif
    }
}

template<int MAX_T, bool QUANT>
__global__ void __launch_bounds__(1024)
q4_gr_down_q8_nofence_kernel(const block_q8_0* __restrict__ w_down,
                             const block_q8_1* __restrict__ xn_xq,
                             float* __restrict__ lo,
                             block_q8_1* __restrict__ lo_xq,
                             float* __restrict__ inject,
                             int hc_dim, int hc_lr, int hc, int rows) {
    constexpr bool use_smem = (MAX_T <= 2);
    __shared__ float s_lo[MAX_T][32];
    __shared__ int s_xq[use_smem ? MAX_T : 1][use_smem ? (128 * 8) : 1];
    __shared__ float s_xd[use_smem ? MAX_T : 1][use_smem ? 128 : 1];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = hc_dim >> 5;
    const bool is_inj = int(blockIdx.x) == (hc_lr >> 5);
    const int col_base = is_inj ? hc_lr : int(blockIdx.x) * 32;
    const int col_cnt = is_inj ? hc : 32;
    const float inv_hc = 1.0f / float(hc);

    const block_q8_0* wrow = w_down + size_t(col_base + (warp < col_cnt ? warp : 0)) * nb;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    if constexpr (use_smem) {
        const int lb = tid >> 3;
        const int lq = tid & 7;
        for (int b0 = 0; b0 < nb; b0 += 128) {
            const int blk_cnt = min(128, nb - b0);
            if (lb < blk_cnt) {
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const block_q8_1* xb = xn_xq + size_t(t) * nb + b0 + lb;
                        s_xq[t][tid] = reinterpret_cast<const int*>(xb->qs)[lq];
                        if (lq == 0) s_xd[t][lb] = __low2float(xb->ds);
                    }
                }
            }
            __syncthreads();
            if (warp < col_cnt) {
                const int pair_cnt = blk_cnt << 2;
                for (int p = lane; p < pair_cnt; p += 32) {
                    const int b = p >> 2;
                    const int iqs = (p & 3) << 1;
                    const block_q8_0* wb = wrow + b0 + b;
                    const int v0 = static_cast<int>(word2(wb->qs, iqs));
                    const int v1 = static_cast<int>(word2(wb->qs, iqs + 1));
                    const float dw = __half2float(wb->d);
                    const int base = (b << 3) + iqs;
#pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        if (t < rows) {
                            int sumi = dot4(v0, s_xq[t][base]);
                            sumi = dot4(v1, s_xq[t][base + 1], sumi);
                            acc[t] += dw * s_xd[t][b] * float(sumi);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if (warp < col_cnt) {
        const int n_pairs = nb << 2;
        for (int p = lane; p < n_pairs; p += 32) {
            const int b = p >> 2;
            const int iqs = (p & 3) << 1;
            const block_q8_0* wb = wrow + b;
            const int v0 = static_cast<int>(word2(wb->qs, iqs));
            const int v1 = static_cast<int>(word2(wb->qs, iqs + 1));
            const float dw = __half2float(wb->d);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const block_q8_1* xb = xn_xq + size_t(t) * nb + b;
                    const int* xqs = reinterpret_cast<const int*>(xb->qs);
                    int sumi = dot4(v0, xqs[iqs]);
                    sumi = dot4(v1, xqs[iqs + 1], sumi);
                    acc[t] += dw * __low2float(xb->ds) * float(sumi);
                }
            }
        }
    }

    if (warp < col_cnt) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float v = device::warp_sum(acc[t]);
                if (lane == 0) {
                    if (is_inj) {
                        if (inject) inject[size_t(t) * hc + warp] = v;
                    } else {
                        const float scaled = v * inv_hc;
                        const float sv = scaled * q4_gr_sigmoid(scaled);
                        lo[size_t(t) * hc_lr + col_base + warp] = sv;
                        if constexpr (QUANT) s_lo[t][warp] = sv;
                    }
                }
            }
        }
    }

    if constexpr (QUANT) {
        if (is_inj) return;
        __syncthreads();
        if (warp < rows) {
            device::quantize(s_lo[warp][lane], lane, lo_xq + size_t(warp) * (hc_lr >> 5) + blockIdx.x);
        }
    }
}

#if defined(__MUSA_BUILD__)
// Wave 12: 33-CTA x 256-thread zero-shfl q4_gr_down saturating all 32 MTT S80 MPs (3.7x higher CTA concurrency
// than the 9-CTA 1024-thread layout). Writes FP32 lo (1 KiB) + inject, leaving Q8_1 quantization in-SMEM to q4_gr_up.
template<int MAX_T>
__global__ void __launch_bounds__(256)
q4_gr_down_q8_musa_32cta_kernel(const block_q8_0* __restrict__ w_down,
                                const block_q8_1* __restrict__ xn_xq,
                                float* __restrict__ lo,
                                float* __restrict__ inject,
                                int hc_dim, int hc_lr, int hc, int rows) {
    constexpr bool use_smem = (MAX_T <= 2);
    __shared__ int s_xq[use_smem ? MAX_T : 1][use_smem ? (64 * 8) : 1];
    __shared__ float s_xd[use_smem ? MAX_T : 1][use_smem ? 64 : 1];
    __shared__ float s_red[MAX_T][256];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = hc_dim >> 5;
    const bool is_inj = int(blockIdx.x) == (hc_lr >> 3);
    const int col_base = is_inj ? hc_lr : int(blockIdx.x) * 8;
    const int col_cnt = is_inj ? hc : 8;
    const float inv_hc = 1.0f / float(hc);

    const block_q8_0* wrow = w_down + size_t(col_base + (warp < col_cnt ? warp : 0)) * nb;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    if constexpr (use_smem) {
        const int lb0 = tid >> 3;
        const int lq = tid & 7;
        for (int b0 = 0; b0 < nb; b0 += 64) {
            const int blk_cnt = min(64, nb - b0);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int lb = lb0 + half * 32;
                if (lb < blk_cnt) {
#pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        if (t < rows) {
                            const block_q8_1* xb = xn_xq + size_t(t) * nb + b0 + lb;
                            s_xq[t][(lb << 3) + lq] = reinterpret_cast<const int*>(xb->qs)[lq];
                            if (lq == 0) s_xd[t][lb] = __low2float(xb->ds);
                        }
                    }
                }
            }
            __syncthreads();
            if (warp < col_cnt) {
                const int pair_cnt = blk_cnt << 2;
                for (int p = lane; p < pair_cnt; p += 32) {
                    const int b = p >> 2;
                    const int iqs = (p & 3) << 1;
                    const block_q8_0* wb = wrow + b0 + b;
                    const int v0 = static_cast<int>(word2(wb->qs, iqs));
                    const int v1 = static_cast<int>(word2(wb->qs, iqs + 1));
                    const float dw = __half2float(wb->d);
                    const int base = (b << 3) + iqs;
#pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        if (t < rows) {
                            int sumi = dot4(v0, s_xq[t][base]);
                            sumi = dot4(v1, s_xq[t][base + 1], sumi);
                            acc[t] += dw * s_xd[t][b] * float(sumi);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if (warp < col_cnt) {
        const int n_pairs = nb << 2;
        for (int p = lane; p < n_pairs; p += 32) {
            const int b = p >> 2;
            const int iqs = (p & 3) << 1;
            const block_q8_0* wb = wrow + b;
            const int v0 = static_cast<int>(word2(wb->qs, iqs));
            const int v1 = static_cast<int>(word2(wb->qs, iqs + 1));
            const float dw = __half2float(wb->d);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const block_q8_1* xb = xn_xq + size_t(t) * nb + b;
                    const int* xqs = reinterpret_cast<const int*>(xb->qs);
                    int sumi = dot4(v0, xqs[iqs]);
                    sumi = dot4(v1, xqs[iqs + 1], sumi);
                    acc[t] += dw * __low2float(xb->ds) * float(sumi);
                }
            }
        }
    }

    const int rbase = warp << 5;
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) s_red[t][tid] = acc[t];
    __syncthreads();
    if (lane < 8) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            s_red[t][rbase + lane] = (s_red[t][rbase + lane] + s_red[t][rbase + lane + 8]) +
                                     (s_red[t][rbase + lane + 16] + s_red[t][rbase + lane + 24]);
        }
    }
    __syncthreads();
    if (lane == 0 && warp < col_cnt) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float v = device::musa_smem_sum8(s_red[t] + rbase);
                if (is_inj) {
                    if (inject) inject[size_t(t) * hc + warp] = v;
                } else {
                    const float scaled = v * inv_hc;
                    lo[size_t(t) * hc_lr + col_base + warp] = scaled * q4_gr_sigmoid(scaled);
                }
            }
        }
    }
}
#endif

template<int MAX_T>
void launch_q4_gr_down_q8_nofence(const void* w_down, const void* xn_xq,
                                  float* lo, void* lo_xq, float* inject,
                                  int blocks, int hc_dim, int hc_lr, int hc, int rows, hipStream_t s) {
    if (lo_xq)
        q4_gr_down_q8_nofence_kernel<MAX_T, true><<<blocks, 1024, 0, s>>>(
            static_cast<const block_q8_0*>(w_down), static_cast<const block_q8_1*>(xn_xq),
            lo, static_cast<block_q8_1*>(lo_xq), inject, hc_dim, hc_lr, hc, rows);
#if defined(__MUSA_BUILD__)
    else if ((hc_lr % 8) == 0 && hc <= 8) {
        const bool fused_inj = blocks > (hc_lr >> 5);
        const int blocks32 = (hc_lr >> 3) + (fused_inj ? 1 : 0);
        q4_gr_down_q8_musa_32cta_kernel<MAX_T><<<blocks32, 256, 0, s>>>(
            static_cast<const block_q8_0*>(w_down), static_cast<const block_q8_1*>(xn_xq),
            lo, inject, hc_dim, hc_lr, hc, rows);
    }
#endif
    else
        q4_gr_down_q8_nofence_kernel<MAX_T, false><<<blocks, 1024, 0, s>>>(
            static_cast<const block_q8_0*>(w_down), static_cast<const block_q8_1*>(xn_xq),
            lo, nullptr, inject, hc_dim, hc_lr, hc, rows);
}

template<int MAX_T>
void launch_q4_gr_up_q6k_nofence(const void* w_up, const void* lo_xq, const float* xn,
                                 float* mixed, void* mixed_xq,
                                 int blocks, int n_embd, int hc, int hc_lr, int rows, hipStream_t s,
                                 const float* lo_f32 = nullptr) {
    if (mixed_xq)
        q4_gr_up_q6k_nofence_kernel<MAX_T, true><<<blocks, kGrUpThreads, 0, s>>>(
            static_cast<const block_q6_K*>(w_up), static_cast<const block_q8_1*>(lo_xq),
            xn, mixed, static_cast<block_q8_1*>(mixed_xq), n_embd, hc, hc_lr, rows, lo_f32);
    else
        q4_gr_up_q6k_nofence_kernel<MAX_T, false><<<blocks, kGrUpThreads, 0, s>>>(
            static_cast<const block_q6_K*>(w_up), static_cast<const block_q8_1*>(lo_xq),
            xn, mixed, nullptr, n_embd, hc, hc_lr, rows, lo_f32);
}

template<int MAX_T>
void launch_q4_gr_up_q8_nofence(const void* w_up, const void* lo_xq, const float* xn,
                                float* mixed, void* mixed_xq,
                                int blocks, int n_embd, int hc, int hc_lr, int rows, hipStream_t s,
                                const float* lo_f32 = nullptr) {
    if (mixed_xq)
        q4_gr_up_q8_nofence_kernel<MAX_T, true><<<blocks, kGrUpThreads, 0, s>>>(
            static_cast<const block_q8_0*>(w_up), static_cast<const block_q8_1*>(lo_xq),
            xn, mixed, static_cast<block_q8_1*>(mixed_xq), n_embd, hc, hc_lr, rows, lo_f32);
    else
        q4_gr_up_q8_nofence_kernel<MAX_T, false><<<blocks, kGrUpThreads, 0, s>>>(
            static_cast<const block_q8_0*>(w_up), static_cast<const block_q8_1*>(lo_xq),
            xn, mixed, nullptr, n_embd, hc, hc_lr, rows, lo_f32);
}

#if defined(__MUSA_BUILD__)
struct MixedPlan {
    int count;
    int types[8];
    const void* w[8];
    float* y[8];
    int n_out[8];
    int tile_off[9];
};

template<int Type, int R, int N, bool Strided4>
__device__ __forceinline__ void mixed_kquant_tile(
    const void* w_raw, float* y_out, int y_n, const block_q8_1* x, int k, int tile,
    float (*s_red)[128]) {
    using W = Weight<Type>;
    using Block = typename W::Block;
    const auto* wb = static_cast<const Block*>(w_raw);
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int output = (tile * 4 + warp) * N;
    const bool valid_warp = output < y_n;
    const int part = lane & (W::lanes_per_block - 1);
    constexpr int blk_per_wave = 32 / W::lanes_per_block;
    constexpr int bpi = 4 * blk_per_wave;
    const int sub = blk_per_wave > 1 ? (lane / W::lanes_per_block) : 0;
    const int nb = k >> 8;
    const int x_blocks = k >> 5;
    float acc[R][N]{};
    if (valid_warp) {
        if constexpr (!Strided4) {
            for (int k_base = sub; k_base < nb; k_base += blk_per_wave) {
                if constexpr (R == 1) {
                    const auto xc = W::load_x(x + size_t(k_base) * 8, part);
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const int col = min(output + j, y_n - 1);
                        acc[0][j] += W::load(wb[size_t(col) * nb + k_base], part, nullptr).apply_x(xc);
                    }
                } else {
                    W ws[N];
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const int col = min(output + j, y_n - 1);
                        ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const auto xc = W::load_x(x + size_t(r) * x_blocks + size_t(k_base) * 8, part);
#pragma unroll
                        for (int j = 0; j < N; ++j) acc[r][j] += ws[j].apply_x(xc);
                    }
                }
            }
        } else {
            for (int w_idx = 0; w_idx < 4; ++w_idx) {
                float part_acc[R][N]{};
                for (int k_base = w_idx * blk_per_wave + sub; k_base < nb; k_base += bpi) {
                    if constexpr (R == 1) {
                        const auto xc = W::load_x(x + size_t(k_base) * 8, part);
#pragma unroll
                        for (int j = 0; j < N; ++j) {
                            const int col = min(output + j, y_n - 1);
                            part_acc[0][j] += W::load(wb[size_t(col) * nb + k_base], part, nullptr).apply_x(xc);
                        }
                    } else {
                        W ws[N];
#pragma unroll
                        for (int j = 0; j < N; ++j) {
                            const int col = min(output + j, y_n - 1);
                            ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const auto xc = W::load_x(x + size_t(r) * x_blocks + size_t(k_base) * 8, part);
#pragma unroll
                            for (int j = 0; j < N; ++j) part_acc[r][j] += ws[j].apply_x(xc);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        if (w_idx == 0) acc[r][j] = part_acc[r][j];
                        else acc[r][j] += part_acc[r][j];
                    }
                }
            }
        }
    }
    constexpr int K = R * N;
    const int base = warp << 5;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < N; ++j)
            s_red[r * N + j][tid] = acc[r][j];
    __syncthreads();
    if (lane < 8) {
#pragma unroll
        for (int k0 = 0; k0 < K; ++k0) {
            s_red[k0][base + lane] = (s_red[k0][base + lane] + s_red[k0][base + lane + 8]) +
                                     (s_red[k0][base + lane + 16] + s_red[k0][base + lane + 24]);
        }
    }
    __syncthreads();
    if (lane == 0 && valid_warp) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if (output + j < y_n) y_out[size_t(r) * y_n + output + j] = device::musa_smem_sum8(s_red[r * N + j] + base);
            }
        }
    }
}

template<int R, int N>
__device__ __forceinline__ void mixed_q8_tile(
    const void* w_raw, float* y_out, int y_n, const block_q8_1* x, int k, int tile,
    float (*s_red)[128]) {
    const auto* wb = static_cast<const block_q8_0*>(w_raw);
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int output = (tile * 4 + warp) * N;
    const bool valid_warp = output < y_n;
    const int nb = k >> 5;
    float acc[R][N]{};
    if (valid_warp) {
        const int iqs = (lane & 3) << 1;
        const int b0 = lane >> 2;
        for (int b = b0; b < nb; b += 8) {
            if constexpr (R == 1) {
                const block_q8_1* bx = x + b;
                const int* xqs = reinterpret_cast<const int*>(bx->qs);
                const int x0 = xqs[iqs], x1 = xqs[iqs + 1];
                const float dx = __low2float(bx->ds);
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const int col = min(output + j, y_n - 1);
                    const block_q8_0* bw = wb + size_t(col) * nb + b;
                    const int v0 = static_cast<int>(word2(bw->qs, iqs));
                    const int v1 = static_cast<int>(word2(bw->qs, iqs + 1));
                    const int s = dot4(v1, x1, dot4(v0, x0, 0));
                    acc[0][j] += __half2float(bw->d) * dx * float(s);
                }
            } else {
                int v0[N], v1[N];
                float dw[N];
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const int col = min(output + j, y_n - 1);
                    const block_q8_0* bw = wb + size_t(col) * nb + b;
                    v0[j] = static_cast<int>(word2(bw->qs, iqs));
                    v1[j] = static_cast<int>(word2(bw->qs, iqs + 1));
                    dw[j] = __half2float(bw->d);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const block_q8_1* bx = x + size_t(r) * nb + b;
                    const int* xqs = reinterpret_cast<const int*>(bx->qs);
                    const int x0 = xqs[iqs], x1 = xqs[iqs + 1];
                    const float dx = __low2float(bx->ds);
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        const int s = dot4(v1[j], x1, dot4(v0[j], x0, 0));
                        acc[r][j] += dw[j] * dx * float(s);
                    }
                }
            }
        }
    }
    constexpr int K = R * N;
    const int base = warp << 5;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < N; ++j)
            s_red[r * N + j][tid] = acc[r][j];
    __syncthreads();
    if (lane < 8) {
#pragma unroll
        for (int k0 = 0; k0 < K; ++k0) {
            s_red[k0][base + lane] = (s_red[k0][base + lane] + s_red[k0][base + lane + 8]) +
                                     (s_red[k0][base + lane + 16] + s_red[k0][base + lane + 24]);
        }
    }
    __syncthreads();
    if (lane == 0 && valid_warp) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if (output + j < y_n) y_out[size_t(r) * y_n + output + j] = device::musa_smem_sum8(s_red[r * N + j] + base);
            }
        }
    }
}

// Type-specialized single-launch mixed kernels avoid cross-type register pressure bloat on mp_21.
template<int R, int N>
__global__ void __launch_bounds__(128, (R == 1 || (R <= 2 && N == 2)) ? 4 : 2)
batched_mixed_q8_musa(MixedPlan plan, const block_q8_1* __restrict__ x, int k) {
    __shared__ float s_red[R * N][128];
    int j = 0;
    while (j + 1 < plan.count && int(blockIdx.x) >= plan.tile_off[j + 1]) ++j;
    mixed_q8_tile<R, N>(plan.w[j], plan.y[j], plan.n_out[j], x, k, int(blockIdx.x) - plan.tile_off[j], s_red);
}

template<int R, int N, bool Strided4>
__global__ void __launch_bounds__(128, (R == 1 || (R <= 2 && N == 2)) ? 4 : 2)
batched_mixed_q4k_q8_musa(MixedPlan plan, const block_q8_1* __restrict__ x, int k) {
    __shared__ float s_red[R * N][128];
    int j = 0;
    while (j + 1 < plan.count && int(blockIdx.x) >= plan.tile_off[j + 1]) ++j;
    const int tile = int(blockIdx.x) - plan.tile_off[j];
    if (plan.types[j] == 12) mixed_kquant_tile<12, R, N, Strided4>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
    else mixed_q8_tile<R, N>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
}

template<int R, int N>
__global__ void __launch_bounds__(128, 2)
batched_mixed_musa(MixedPlan plan, const block_q8_1* __restrict__ x, int k) {
    __shared__ float s_red[R * N][128];
    int j = 0;
    while (j + 1 < plan.count && int(blockIdx.x) >= plan.tile_off[j + 1]) ++j;
    const int tile = int(blockIdx.x) - plan.tile_off[j];
    const bool s4_16 = (k >> 8) > 8;
    const bool s4_32 = (k >> 8) > 4;
    switch (plan.types[j]) {
    case 8:  mixed_q8_tile<R, N>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red); break;
    case 12:
        if (s4_16) mixed_kquant_tile<12, R, N, true>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
        else mixed_kquant_tile<12, R, N, false>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
        break;
    case 13:
        if (s4_16) mixed_kquant_tile<13, R, N, true>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
        else mixed_kquant_tile<13, R, N, false>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
        break;
    case 14:
        if (s4_32) mixed_kquant_tile<14, R, N, true>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
        else mixed_kquant_tile<14, R, N, false>(plan.w[j], plan.y[j], plan.n_out[j], x, k, tile, s_red);
        break;
    default: break;
    }
}

template<int R>
void launch_mixed_musa(const MixedPlan& plan, const block_q8_1* x, int k, bool all_q8, bool only_q4_q8, hipStream_t s) {
    constexpr int N = (R <= 2) ? 2 : 1;
    const int grid = plan.tile_off[plan.count];
    if (all_q8) {
        batched_mixed_q8_musa<R, N><<<grid, 128, 0, s>>>(plan, x, k);
    } else if (only_q4_q8) {
        if ((k >> 8) > 8) batched_mixed_q4k_q8_musa<R, N, true><<<grid, 128, 0, s>>>(plan, x, k);
        else batched_mixed_q4k_q8_musa<R, N, false><<<grid, 128, 0, s>>>(plan, x, k);
    } else {
        batched_mixed_musa<R, N><<<grid, 128, 0, s>>>(plan, x, k);
    }
}
#endif

} // namespace

bool mixed_typed(const MixedSpec& spec, const void* xq, int k, int rows, void* stream) {
#if defined(__MUSA_BUILD__)
    if (!xq || !stream || spec.count < 2 || spec.count > 8 || rows < 1 || rows > 8 || k <= 0) {
        return false;
    }
    const int cols_per_cta = (rows <= 2) ? 8 : 4;
    MixedPlan plan{};
    plan.count = spec.count;
    int off = 0;
    bool all_q8 = true, only_q4_q8 = true;
    for (int i = 0; i < spec.count; ++i) {
        const int tp = spec.types[i];
        if (!spec.w[i] || !spec.y[i] || spec.n_out[i] <= 0) return false;
        if (tp == 8) {
            if ((k % 32) != 0) return false;
        } else if (tp == 12 || tp == 13 || tp == 14) {
            if ((k % 256) != 0) return false;
            all_q8 = false;
            if (tp != 12) only_q4_q8 = false;
        } else {
            return false;
        }
        plan.types[i] = tp;
        plan.w[i] = spec.w[i];
        plan.y[i] = spec.y[i];
        plan.n_out[i] = spec.n_out[i];
        plan.tile_off[i] = off;
        off += (spec.n_out[i] + cols_per_cta - 1) / cols_per_cta;
    }
    plan.tile_off[spec.count] = off;
    if (off <= 0 || off > 65535) return false;
    auto s = static_cast<hipStream_t>(stream);
    const auto* x = static_cast<const block_q8_1*>(xq);
    switch (rows) {
    case 1: launch_mixed_musa<1>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 2: launch_mixed_musa<2>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 3: launch_mixed_musa<3>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 4: launch_mixed_musa<4>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 5: launch_mixed_musa<5>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 6: launch_mixed_musa<6>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 7: launch_mixed_musa<7>(plan, x, k, all_q8, only_q4_q8, s); break;
    case 8: launch_mixed_musa<8>(plan, x, k, all_q8, only_q4_q8, s); break;
    default: return false;
    }
    check_launch("batched mixed MUSA");
    return true;
#else
    (void) spec; (void) xq; (void) k; (void) rows; (void) stream;
    return false;
#endif
}

bool q4_gr_down_nofence(int w_type, const void* w_down, const void* xn_xq,
                        float* lo, void* lo_xq, float* inject,
                        int hc_dim, int hc_lr, int hc, bool fused_inj, int rows, void* stream) {
    if (w_type != 8 || !w_down || !xn_xq || !lo || (lo_xq && lo_xq == xn_xq) ||
        rows < 1 || rows > 8 || hc < 1 || hc > 32 ||
        hc_dim <= 0 || (hc_dim % 32) != 0 || hc_lr <= 0 || (hc_lr % 32) != 0) {
        return false;
    }
    const int blocks = (hc_lr >> 5) + (fused_inj ? 1 : 0);
    auto s = static_cast<hipStream_t>(stream);
    if (rows == 1) launch_q4_gr_down_q8_nofence<1>(w_down, xn_xq, lo, lo_xq, inject, blocks, hc_dim, hc_lr, hc, rows, s);
    else if (rows <= 2) launch_q4_gr_down_q8_nofence<2>(w_down, xn_xq, lo, lo_xq, inject, blocks, hc_dim, hc_lr, hc, rows, s);
    else if (rows <= 4) launch_q4_gr_down_q8_nofence<4>(w_down, xn_xq, lo, lo_xq, inject, blocks, hc_dim, hc_lr, hc, rows, s);
    else launch_q4_gr_down_q8_nofence<8>(w_down, xn_xq, lo, lo_xq, inject, blocks, hc_dim, hc_lr, hc, rows, s);
    check_launch("q4_gr_down_q8_nofence");
    return true;
}

bool q4_gr_up_nofence(int w_type, const void* w_up, const void* lo_xq,
                      const float* xn, float* mixed, void* mixed_xq,
                      int n_embd, int hc, int hc_lr, int rows, void* stream,
                      const float* lo_f32) {
#if !defined(__MUSA_BUILD__)
    // Inline lo_f32 quantization in q4_gr_up_{q8,q6k}_nofence_kernel is MUSA-only;
    // fail closed on HIP/CUDA if lo_xq is null to prevent a GPU null-pointer fault.
    if (!lo_xq) return false;
#endif
    if (!w_up || (!lo_xq && !lo_f32) || !xn || !mixed ||
        rows < 1 || rows > 8 || hc < 1 || hc > 8 ||
        n_embd <= 0 || (n_embd % 32) != 0 || hc_lr <= 0 || hc_lr > 512) {
        return false;
    }
    const int blocks = n_embd >> 5;
    auto s = static_cast<hipStream_t>(stream);
    if (w_type == 14) {
        if ((hc_lr % 256) != 0) return false;
        if (rows == 1) launch_q4_gr_up_q6k_nofence<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        else if (rows <= 2) launch_q4_gr_up_q6k_nofence<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        else if (rows <= 4) launch_q4_gr_up_q6k_nofence<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        else launch_q4_gr_up_q6k_nofence<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        check_launch("q4_gr_up_q6k_nofence");
        return true;
    }
    if (w_type == 8) {
        if ((hc_lr % 32) != 0) return false;
        if (rows == 1) launch_q4_gr_up_q8_nofence<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        else if (rows <= 2) launch_q4_gr_up_q8_nofence<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        else if (rows <= 4) launch_q4_gr_up_q8_nofence<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        else launch_q4_gr_up_q8_nofence<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks, n_embd, hc, hc_lr, rows, s, lo_f32);
        check_launch("q4_gr_up_q8_nofence");
        return true;
    }
    return false;
}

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

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
namespace {
// Wave 13+14: zero-shfl SMEM Qwen4 GR RMSNorm + optional prev-write + 4-way batched Q8_1 quant
// (eliminates 6,800 slow shuffles/token and cuts quant barriers by 79% from 47 -> 10 per CTA).
template<bool WRITE_PREV, bool QUANT>
__global__ void __launch_bounds__(256) q4_gr_norm_musa_kernel(
    float* r, const float* __restrict__ block_out,
    const float* __restrict__ prev_inject, const float* __restrict__ w_norm,
    float* __restrict__ xn, block_q8_1* __restrict__ xq,
    int n_embd, int hc, float eps) {
    __shared__ float s_a[2][256];
    __shared__ float s_b[2][256];
    __shared__ float s_inv;
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int rbase = tid - lane;
    const size_t row_off = (size_t(t) * hc + c) * n_embd;
    const size_t w_off = size_t(c) * n_embd;
    float* r_row = r + row_off;
    float* xn_row = xn + row_off;
    const float* wn = w_norm + w_off;

    float gw = 0.0f;
    const float* bo = nullptr;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * q4_gr_sigmoid(prev_inject[size_t(t) * hc + c] / float(hc));
        bo = block_out + size_t(t) * n_embd;
    }

    float ss = 0.0f;
    if (n_embd <= 2048) {
        const int rounds = (n_embd + 255) >> 8;
        const bool vec4_ok = ((n_embd & 1023) == 0) &&
            (((reinterpret_cast<uintptr_t>(r_row) | reinterpret_cast<uintptr_t>(xn_row) |
               reinterpret_cast<uintptr_t>(wn) | (WRITE_PREV ? reinterpret_cast<uintptr_t>(bo) : 0u)) & 15u) == 0u);
        if (vec4_ok) {
            // Coalesced 128-bit float4 loads/stores + 3-barrier 8-lane Q8_1 pack for n_embd in {1024, 2048}:
            // each thread owns 4 contiguous floats inside one 32-elem Q8_1 block (zero global xn re-read,
            // 47 -> 3 quant barriers, 32-bit coalesced qs stores).
            const int n_vecs = n_embd >> 10; // 1 for 1024, 2 for 2048
            auto* r4 = reinterpret_cast<float4*>(r_row);
            const auto* bo4 = WRITE_PREV ? reinterpret_cast<const float4*>(bo) : nullptr;
            const auto* wn4 = reinterpret_cast<const float4*>(wn);
            auto* xn4 = reinterpret_cast<float4*>(xn_row);
            float4 c4[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (h < n_vecs) {
                    const int idx4 = h * 256 + tid;
                    float4 v = r4[idx4];
                    if constexpr (WRITE_PREV) {
                        const float4 bv = bo4[idx4];
                        v.x = fmaf(bv.x, gw, v.x);
                        v.y = fmaf(bv.y, gw, v.y);
                        v.z = fmaf(bv.z, gw, v.z);
                        v.w = fmaf(bv.w, gw, v.w);
                        r4[idx4] = v;
                    }
                    c4[h] = v;
                    ss = fmaf(v.x, v.x, ss);
                    ss = fmaf(v.y, v.y, ss);
                    ss = fmaf(v.z, v.z, ss);
                    ss = fmaf(v.w, v.w, ss);
                }
            }
            s_a[0][tid] = ss;
            __syncthreads();
            if (tid < 16) {
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; ++k) acc += s_a[0][tid + (k << 4)];
                s_a[0][tid] = acc;
            }
            __syncthreads();
            if (tid == 0) s_inv = rsqrtf(device::musa_smem_sum16(s_a[0]) / float(n_embd) + eps);
            __syncthreads();
            const float inv = s_inv;
            float4 x4[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (h < n_vecs) {
                    const int idx4 = h * 256 + tid;
                    const float4 wv = wn4[idx4];
                    float4 xv;
                    xv.x = c4[h].x * inv * wv.x;
                    xv.y = c4[h].y * inv * wv.y;
                    xv.z = c4[h].z * inv * wv.z;
                    xv.w = c4[h].w * inv * wv.w;
                    xn4[idx4] = xv;
                    x4[h] = xv;
                    if constexpr (QUANT) {
                        s_a[h][tid] = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
                        s_b[h][tid] = (xv.x + xv.y) + (xv.z + xv.w);
                    }
                } else if constexpr (QUANT) {
                    s_a[h][tid] = 0.0f;
                    s_b[h][tid] = 0.0f;
                }
            }
            if constexpr (QUANT) {
                const int lane8 = tid & 7;
                const int base8 = tid - lane8;
                __syncthreads();
                if (lane8 == 0) {
                    s_a[0][base8] = device::musa_smem_max8(s_a[0] + base8);
                    s_b[0][base8] = device::musa_smem_sum8(s_b[0] + base8);
                    if (n_vecs > 1) {
                        s_a[1][base8] = device::musa_smem_max8(s_a[1] + base8);
                        s_b[1][base8] = device::musa_smem_sum8(s_b[1] + base8);
                    }
                }
                __syncthreads();
                block_q8_1* q_base = xq + (size_t(t) * hc + c) * (n_embd >> 5);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (h < n_vecs) {
                        const float peak = s_a[h][base8];
                        const float sum = s_b[h][base8];
                        const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(peak, 127.0f));
                        block_q8_1* dst = q_base + (h * 32 + (tid >> 3));
                        const uint32_t q0 = uint8_t(strata::kernels::q8_1_quant(x4[h].x, d, peak));
                        const uint32_t q1 = uint8_t(strata::kernels::q8_1_quant(x4[h].y, d, peak));
                        const uint32_t q2 = uint8_t(strata::kernels::q8_1_quant(x4[h].z, d, peak));
                        const uint32_t q3 = uint8_t(strata::kernels::q8_1_quant(x4[h].w, d, peak));
                        reinterpret_cast<uint32_t*>(dst->qs)[lane8] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                        if (lane8 == 0) dst->ds = strata::kernels::q8_1_ds(d, sum);
                    }
                }
            }
            return;
        }

        float cached[8];

        int k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            float v = r_row[i];
            if constexpr (WRITE_PREV) {
                v = fmaf(bo[i], gw, v);
                r_row[i] = v;
            }
            cached[k] = v;
            ss = fmaf(v, v, ss);
        }
        s_a[0][tid] = ss;
        __syncthreads();
        if (tid < 16) {
            float acc = 0.0f;
#pragma unroll
            for (int k0 = 0; k0 < 16; ++k0) acc += s_a[0][tid + (k0 << 4)];
            s_a[0][tid] = acc;
        }
        __syncthreads();
        if (tid == 0) s_inv = rsqrtf(device::musa_smem_sum16(s_a[0]) / float(n_embd) + eps);
        __syncthreads();
        const float inv = s_inv;
        block_q8_1* q_base = QUANT ? (xq + (size_t(t) * hc + c) * (n_embd >> 5)) : nullptr;
        for (int r0 = 0; r0 < rounds; r0 += 2) {
            const int batch = min(2, rounds - r0);
            float xv[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int i = (r0 + m) * 256 + tid;
                const bool active = (m < batch) && (i < n_embd);
                const float xi = active ? (cached[r0 + m] * inv * wn[i]) : 0.0f;
                if (active) xn_row[i] = xi;
                xv[m] = xi;
                if constexpr (QUANT) {
                    s_a[m][tid] = fabsf(xi);
                    s_b[m][tid] = xi;
                }
            }
            if constexpr (QUANT) {
                __syncthreads();
                if (lane < 8) {
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        s_a[m][rbase + lane] = fmaxf(fmaxf(s_a[m][rbase + lane], s_a[m][rbase + lane + 8]),
                                                     fmaxf(s_a[m][rbase + lane + 16], s_a[m][rbase + lane + 24]));
                        s_b[m][rbase + lane] = (s_b[m][rbase + lane] + s_b[m][rbase + lane + 8]) +
                                               (s_b[m][rbase + lane + 16] + s_b[m][rbase + lane + 24]);
                    }
                }
                __syncthreads();
                if (lane == 0) {
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        s_a[m][rbase] = device::musa_smem_max8(s_a[m] + rbase);
                        s_b[m][rbase] = device::musa_smem_sum8(s_b[m] + rbase);
                    }
                }
                __syncthreads();
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int i = (r0 + m) * 256 + tid;
                    if (m < batch && i < n_embd) {
                        const float peak = s_a[m][rbase];
                        const float sum = s_b[m][rbase];
                        const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(peak, 127.0f));
                        block_q8_1* dst = q_base + (i >> 5);
                        dst->qs[lane] = strata::kernels::q8_1_quant(xv[m], d, peak);
                        if (lane == 0) dst->ds = strata::kernels::q8_1_ds(d, sum);
                    }
                }
                if (r0 + 2 < rounds) __syncthreads();
            }
        }
        return;
    }

    for (int i = tid; i < n_embd; i += 256) {
        float v = r_row[i];
        if constexpr (WRITE_PREV) {
            v = fmaf(bo[i], gw, v);
            r_row[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    s_a[0][tid] = ss;
    __syncthreads();
    if (tid < 16) {
        float acc = 0.0f;
#pragma unroll
        for (int k0 = 0; k0 < 16; ++k0) acc += s_a[0][tid + (k0 << 4)];
        s_a[0][tid] = acc;
    }
    __syncthreads();
    if (tid == 0) s_inv = rsqrtf(device::musa_smem_sum16(s_a[0]) / float(n_embd) + eps);
    __syncthreads();
    const float inv = s_inv;
    block_q8_1* q_base = QUANT ? (xq + (size_t(t) * hc + c) * (n_embd >> 5)) : nullptr;
    const int rounds = (n_embd + 255) >> 8;
    for (int k0 = 0; k0 < rounds; ++k0) {
        const int i = k0 * 256 + tid;
        const bool active = i < n_embd;
        const float xi = active ? (r_row[i] * inv * wn[i]) : 0.0f;
        if (active) xn_row[i] = xi;
        if constexpr (QUANT) {
            block_q8_1* dst = active ? (q_base + (i >> 5)) : nullptr;
            device::musa_smem_quantize32(s_a[0], s_b[0], tid, xi, active, dst);
            if (k0 + 1 < rounds) __syncthreads();
        }
    }
}

// Wave 14: zero-shfl SMEM replacement for upstream q4_mul_sigmoid_q8_1_kernel (10 full-attn layers).
__global__ void __launch_bounds__(256) q4_mul_sigmoid_q8_1_musa_kernel(
    const float* __restrict__ att, const float* __restrict__ qg,
    block_q8_1* __restrict__ q8, int head_dim, int n_head) {
    __shared__ float s_abs[256];
    __shared__ float s_val[256];
    const int d_inner = n_head * head_dim;
    const int tid = int(threadIdx.x);
    const int idx = int(blockIdx.x) * 256 + tid;
    const int t = int(blockIdx.y);
    const bool active = idx < d_inner;
    float y = 0.0f;
    block_q8_1* dst = nullptr;
    if (active) {
        const int h = idx / head_dim;
        const int d = idx - h * head_dim;
        const size_t att_i = size_t(t) * size_t(d_inner) + size_t(idx);
        const size_t g_i = (size_t(t) * size_t(n_head) + size_t(h)) * size_t(2 * head_dim) + size_t(head_dim + d);
        y = att[att_i] * q4_gr_sigmoid(qg[g_i]);
        dst = q8 + size_t(t) * size_t(d_inner >> 5) + (idx >> 5);
    }
    device::musa_smem_quantize32(s_abs, s_val, tid, y, active, dst);
}

// Wave 16.5: 128-bit float4 + SMEM-broadcast replacement for upstream q4_moe_combine_gr_write_kernel
// (eliminates 2048x redundant global reads of w/ids/inject/sg and 4x memory transactions on L2-less S80).
template<bool HAS_TAP>
__global__ void __launch_bounds__(128) q4_moe_combine_gr_write_musa_kernel(
    float* __restrict__ r, const float* __restrict__ fo, const float* __restrict__ sg,
    const float* __restrict__ d, const float* __restrict__ w,
    const float* __restrict__ down_scale, const int32_t* __restrict__ ids,
    const float* __restrict__ inject, float* __restrict__ tap_out,
    int64_t tap_stride, int n_embd, int n_used, int hc) {
    __shared__ float s_w[16];
    __shared__ float s_gw[8];
    __shared__ float s_sg;
    const int tid = int(threadIdx.x);
    const int t = int(blockIdx.y);
    const size_t first = size_t(t) * size_t(n_used);
    if (tid == 0) s_sg = q4_gr_sigmoid(sg[t]);
    if (tid < n_used) {
        float wk = w[first + tid];
        if (down_scale) wk *= down_scale[ids[first + tid]];
        s_w[tid] = wk;
    }
    if (tid < hc) {
        s_gw[tid] = 2.0f * q4_gr_sigmoid(inject[size_t(t) * size_t(hc) + size_t(tid)] / float(hc));
    }
    __syncthreads();

    const int n4 = n_embd >> 2;
    const int i4 = int(blockIdx.x) * 128 + tid;
    if (i4 >= n4) return;
    const float4 fo_v = reinterpret_cast<const float4*>(fo)[size_t(t) * size_t(n4) + size_t(i4)];
    const float sgv = s_sg;
    float fx = fo_v.x * sgv, fy = fo_v.y * sgv, fz = fo_v.z * sgv, fw = fo_v.w * sgv;
    const auto* d4 = reinterpret_cast<const float4*>(d);
    for (int k = 0; k < n_used; ++k) {
        const float wk = s_w[k];
        const float4 dv = d4[(first + size_t(k)) * size_t(n4) + size_t(i4)];
        fx = fmaf(wk, dv.x, fx);
        fy = fmaf(wk, dv.y, fy);
        fz = fmaf(wk, dv.z, fz);
        fw = fmaf(wk, dv.w, fw);
    }
    auto* r4 = reinterpret_cast<float4*>(r);
    float tx = 0.0f, ty = 0.0f, tz = 0.0f, tw = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float gw = s_gw[c];
        float4* rp = r4 + (size_t(t) * size_t(hc) + size_t(c)) * size_t(n4) + size_t(i4);
        float4 rv = *rp;
        rv.x = fmaf(fx, gw, rv.x);
        rv.y = fmaf(fy, gw, rv.y);
        rv.z = fmaf(fz, gw, rv.z);
        rv.w = fmaf(fw, gw, rv.w);
        *rp = rv;
        if constexpr (HAS_TAP) {
            tx += rv.x; ty += rv.y; tz += rv.z; tw += rv.w;
        }
    }
    if constexpr (HAS_TAP) {
        const float inv_hc = 1.0f / float(hc);
        float* tp = tap_out + size_t(t) * size_t(tap_stride) + size_t(i4) * 4;
        tp[0] = tx * inv_hc; tp[1] = ty * inv_hc; tp[2] = tz * inv_hc; tp[3] = tw * inv_hc;
    }
}
// Wave F: 32-CTA (1 float/thread, 64 threads/CTA -> 32 CTAs for n_embd=2048!)
// Saturates all 32 MPs on MTT S80 (18.7 us vs 47.9 us 4-CTA = 2.56x faster!).
template<bool HAS_TAP>
__global__ void __launch_bounds__(64) q4_moe_combine_gr_write_musa_32cta_kernel(
    float* __restrict__ r, const float* __restrict__ fo, const float* __restrict__ sg,
    const float* __restrict__ d, const float* __restrict__ w,
    const float* __restrict__ down_scale, const int32_t* __restrict__ ids,
    const float* __restrict__ inject, float* __restrict__ tap_out,
    int64_t tap_stride, int n_embd, int n_used, int hc) {
    __shared__ float s_w[16];
    __shared__ float s_gw[8];
    __shared__ float s_sg;
    const int tid = int(threadIdx.x);
    const int t = int(blockIdx.y);
    const size_t first = size_t(t) * size_t(n_used);
    if (tid == 0) s_sg = q4_gr_sigmoid(sg[t]);
    if (tid < n_used) {
        float wk = w[first + tid];
        if (down_scale) wk *= down_scale[ids[first + tid]];
        s_w[tid] = wk;
    }
    if (tid < hc) {
        s_gw[tid] = 2.0f * q4_gr_sigmoid(inject[size_t(t) * size_t(hc) + size_t(tid)] / float(hc));
    }
    __syncthreads();

    const int i = int(blockIdx.x) * 64 + tid;
    if (i >= n_embd) return;
    float f = fo[size_t(t) * size_t(n_embd) + size_t(i)] * s_sg;
    for (int k = 0; k < n_used; ++k) {
        f = fmaf(s_w[k], d[(first + size_t(k)) * size_t(n_embd) + size_t(i)], f);
    }
    float tx = 0.0f;
    for (int c = 0; c < hc; ++c) {
        float* rp = r + (size_t(t) * size_t(hc) + size_t(c)) * size_t(n_embd) + size_t(i);
        const float rv = fmaf(f, s_gw[c], *rp);
        *rp = rv;
        if constexpr (HAS_TAP) tx += rv;
    }
    if constexpr (HAS_TAP) {
        tap_out[size_t(t) * size_t(tap_stride) + size_t(i)] = tx * (1.0f / float(hc));
    }
}

// Wave X73: 128-CTA (1 float/thread, 32 threads/CTA -> 128 CTAs for n_embd=2048, rows=2).
// Saturates all 128 MPs on MTT S80 with 0 atomics, 0 shfl, and strict 0-ULP sequential fmaf.
template<bool HAS_TAP>
__global__ void __launch_bounds__(32) q4_moe_combine_gr_write_musa_128cta_kernel(
    float* __restrict__ r, const float* __restrict__ fo, const float* __restrict__ sg,
    const float* __restrict__ d, const float* __restrict__ w,
    const float* __restrict__ down_scale, const int32_t* __restrict__ ids,
    const float* __restrict__ inject, float* __restrict__ tap_out,
    int64_t tap_stride, int n_embd, int n_used, int hc) {
    __shared__ float s_w[16];
    __shared__ float s_gw[8];
    __shared__ float s_sg;
    const int tid = int(threadIdx.x);
    const int t = int(blockIdx.y);
    const size_t first = size_t(t) * size_t(n_used);
    if (tid == 0) s_sg = q4_gr_sigmoid(sg[t]);
    if (tid < n_used) {
        float wk = w[first + tid];
        if (down_scale) wk *= down_scale[ids[first + tid]];
        s_w[tid] = wk;
    }
    if (tid < hc) {
        s_gw[tid] = 2.0f * q4_gr_sigmoid(inject[size_t(t) * size_t(hc) + size_t(tid)] / float(hc));
    }
    __syncthreads();

    const int i = int(blockIdx.x) * 32 + tid;
    if (i >= n_embd) return;
    float f = fo[size_t(t) * size_t(n_embd) + size_t(i)] * s_sg;
    for (int k = 0; k < n_used; ++k) {
        f = fmaf(s_w[k], d[(first + size_t(k)) * size_t(n_embd) + size_t(i)], f);
    }
    float tx = 0.0f;
    for (int c = 0; c < hc; ++c) {
        float* rp = r + (size_t(t) * size_t(hc) + size_t(c)) * size_t(n_embd) + size_t(i);
        const float rv = fmaf(f, s_gw[c], *rp);
        *rp = rv;
        if constexpr (HAS_TAP) tx += rv;
    }
    if constexpr (HAS_TAP) {
        tap_out[size_t(t) * size_t(tap_stride) + size_t(i)] = tx * (1.0f / float(hc));
    }
}

static inline bool q4_moe_combine_128cta_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("HERD_MUSA_MOE_COMBINE_128CTA");
        if (!s || s[0] == '\0' || (s[0] == '0' && s[1] == '\0')) return false;
        if (s[0] == '1' && s[1] == '\0') return true;
        std::fprintf(stderr, "grouped-moe: invalid HERD_MUSA_MOE_COMBINE_128CTA='%s' (expected unset, empty, 0, or 1)\n", s);
        std::abort();
    }();
    return enabled;
}

// Wave F4: Single-Native-Warp (128T) Branchless 4-Way uint64 Tree Top-8 Router (16.2 us vs 79.2 us = 4.88x!).
// Exact smaller-index tie-breaking via ((sortable_u32(logit) << 32) | (255 - idx)) and exact top-8 softmax:
// since sum(top8_prob) >= 8/256 = 0.03125 >> 2^-14, the full-256 denominator cancels identically!
__device__ __forceinline__ uint32_t route_float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f + 0.0f); // canonicalize -0.0f -> +0.0f for exact IEEE-754 tie-break
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float route_sortable_u32_to_float(uint32_t s) {
    const uint32_t u = (s & 0x80000000u) ? (s & 0x7fffffffu) : ~s;
    return __uint_as_float(u);
}

#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(32)
#else
__global__ void __launch_bounds__(128)
#endif
musa_route_top8_kernel(const float* __restrict__ logits, int n_expert,
                       int32_t* __restrict__ ids, float* __restrict__ w,
                       int parity_rank, int max_k = 8, float prob_thresh = 0.0f) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* lg = logits + size_t(row) * size_t(n_expert);

#if defined(__HIP_DEVICE_COMPILE__)
    // Wave R3-C (gfx1030): Single Wave32 register-resident Top-8 + ds_swizzle_b32 reduction
    // (0 SMEM, 0 __syncthreads(), optional inline Sym-TP2 even/odd parity filter after global softmax!).
    uint64_t keys[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int id = tid + s * 32;
        if (id < n_expert) {
            keys[s] = (uint64_t(route_float_to_sortable_u32(lg[id])) << 32) | uint32_t(255 - id);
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
        const float win_v = ((b_hi | b_lo) != 0u) ? route_sortable_u32_to_float(b_hi) : -3.4e38f;
        if (j == 0) top0_v = win_v;
        if (tid == j) {
            my_id = win_id;
            my_v = win_v;
        }
        if ((win_id & 31) == tid) {
            const int win_s = win_id >> 5;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                if (s == win_s) keys[s] = 0ULL;
            }
        }
    }

    const float ev = (tid < 8) ? expf(my_v - top0_v) : 0.0f;
    float sum = ev;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    if (tid < 8) {
        const float denom = fmaxf(sum, 6.103515625e-5f);
        int32_t out_id = my_id;
        float out_w = ev / denom;
        if (parity_rank >= 0 && ((out_id & 1) != parity_rank)) {
            out_id = -1;
            out_w = 0.0f;
        }
        ids[size_t(row) * 8u + size_t(tid)] = out_id;
        w[size_t(row) * 8u + size_t(tid)] = out_w;
    }
#else
    // MUSA 128-lane native warp SMEM tree (preserved verbatim, optional post-softmax parity filter).
    __shared__ uint64_t sk[128];
    __shared__ float s_tv[8];
    __shared__ int32_t s_ti[8];
    __shared__ float s_e[8];

    const float v0 = (tid < n_expert) ? lg[tid] : -3.4e38f;
    const float v1 = (tid + 128 < n_expert) ? lg[tid + 128] : -3.4e38f;
    uint64_t k0 = (tid < n_expert) ? ((uint64_t(route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid)) : 0ULL;
    uint64_t k1 = (tid + 128 < n_expert) ? ((uint64_t(route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128))) : 0ULL;

    auto mx2 = [](uint64_t a, uint64_t b) { return (a > b) ? a : b; };

    for (int j = 0; j < 8; ++j) {
        sk[tid] = mx2(k0, k1);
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
        if (tid == win_id) { s_tv[j] = v0; k0 = 0ULL; }
        if (tid + 128 == win_id) { s_tv[j] = v1; k1 = 0ULL; }
        __syncthreads();
    }

    if (tid < 8) {
        s_e[tid] = expf(s_tv[tid] - s_tv[0]);
    }
    __syncthreads();
    if (tid < 8) {
        const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                          ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
        const float denom = fmaxf(sum, 6.103515625e-5f);
        int32_t out_id = s_ti[tid];
        float out_w = s_e[tid] / denom;
        if (max_k >= 8 && prob_thresh <= 0.0f) {
            if (parity_rank >= 0 && ((out_id & 1) != parity_rank)) {
                out_id = -1;
                out_w = 0.0f;
            }
            ids[size_t(row) * 8u + size_t(tid)] = out_id;
            w[size_t(row) * 8u + size_t(tid)] = out_w;
        } else {
            const bool keep = (tid == 0) || (tid < max_k && out_w >= prob_thresh);
            s_e[tid] = keep ? s_e[tid] : 0.0f;
            s_ti[tid] = keep ? out_id : -1;
        }
    }
    if (max_k < 8 || prob_thresh > 0.0f) {
        __syncthreads();
        if (tid < 8) {
            const float kept_sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                                   ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
            const float kept_denom = fmaxf(kept_sum, 6.103515625e-5f);
            int32_t out_id = s_ti[tid];
            float out_w = (out_id >= 0) ? (s_e[tid] / kept_denom) : 0.0f;
            if (parity_rank >= 0 && out_id >= 0 && ((out_id & 1) != parity_rank)) {
                out_id = -1;
                out_w = 0.0f;
            }
            ids[size_t(row) * 8u + size_t(tid)] = out_id;
            w[size_t(row) * 8u + size_t(tid)] = out_w;
        }
    }
#endif
}

// Wave N1 (O-12): SmoothQuant FP16 per-channel scaling applied strictly AFTER writing gr_xn (CF-03 safe!).
__device__ __forceinline__ float4 q4_gr_apply_smooth_f4(float4 x, const uint16_t* __restrict__ sm_ptr, int idx4) {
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

// Wave F4: Deferred previous-layer MoE combine + GR write fused directly into next-layer
// GR RMSNorm + per-stream CompactX U8 quantization (n_embd == 2048, n_used == 8, hc == 4).
// All 2x float4 vectors stay strictly in named scalar registers -> 0 local arrays = 0 LMEM!
__global__ void __launch_bounds__(256) q4_moe_combine_gr_norm_compact_musa_kernel(
    float* __restrict__ r, const float* __restrict__ fo, const float* __restrict__ sg,
    const float* __restrict__ d, const float* __restrict__ w_moe,
    const float* __restrict__ prev_inject, const float* __restrict__ w_norm,
    float* __restrict__ xn,
    uint32_t* __restrict__ seg_u32, float* __restrict__ seg_scales, uint32_t* __restrict__ seg_sums,
    int n_embd, int n_used, int hc, float eps, const uint16_t* __restrict__ w_smooth) {
    __shared__ float s_w[16];
    __shared__ float s_sg;
    __shared__ float s_wrms[8];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    const int b = int(blockIdx.x); // 0 .. rows*hc - 1
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = int(threadIdx.x);
    const size_t first = size_t(t) * size_t(n_used);

    if (tid == 0) s_sg = q4_gr_sigmoid(sg[t]);
    if (tid < n_used) s_w[tid] = w_moe[first + size_t(tid)];
    __syncthreads();

    const float gw = 2.0f * q4_gr_sigmoid(prev_inject[size_t(t) * size_t(hc) + size_t(c)] / float(hc));
    const float sgv = s_sg;

    const auto* fo4 = reinterpret_cast<const float4*>(fo + size_t(t) * size_t(n_embd));
    float4 f0 = fo4[tid];
    float4 f1 = fo4[256 + tid];
    f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
    f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;

    for (int k = 0; k < n_used; ++k) {
        const float wk = s_w[k];
        const auto* dk4 = reinterpret_cast<const float4*>(d + (first + size_t(k)) * size_t(n_embd));
        const float4 d0 = dk4[tid];
        const float4 d1 = dk4[256 + tid];
        f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
        f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
        f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
        f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
    }

    const size_t row_off = (size_t(t) * size_t(hc) + size_t(c)) * size_t(n_embd);
    const size_t w_off = size_t(c) * size_t(n_embd);
    auto* r4 = reinterpret_cast<float4*>(r + row_off);
    const auto* wn4 = reinterpret_cast<const float4*>(w_norm + w_off);
    auto* xn4 = reinterpret_cast<float4*>(xn + row_off);

    float4 c0 = r4[tid];
    float4 c1 = r4[256 + tid];
    c0.x = fmaf(f0.x, gw, c0.x); c0.y = fmaf(f0.y, gw, c0.y);
    c0.z = fmaf(f0.z, gw, c0.z); c0.w = fmaf(f0.w, gw, c0.w);
    c1.x = fmaf(f1.x, gw, c1.x); c1.y = fmaf(f1.y, gw, c1.y);
    c1.z = fmaf(f1.z, gw, c1.z); c1.w = fmaf(f1.w, gw, c1.w);
    r4[tid] = c0;
    r4[256 + tid] = c1;

    float ss = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w
             + c1.x * c1.x + c1.y * c1.y + c1.z * c1.z + c1.w * c1.w;
    // Wave G2: Exact 32-lane warp-shuffle reductions (cuts 6 barriers + 3x 16-loops -> 3 barriers!)
    {
        float sf = ss;
        sf += __shfl_xor_sync(0xffffffffu, sf, 16);
        sf += __shfl_xor_sync(0xffffffffu, sf, 8);
        sf += __shfl_xor_sync(0xffffffffu, sf, 4);
        sf += __shfl_xor_sync(0xffffffffu, sf, 2);
        sf += __shfl_xor_sync(0xffffffffu, sf, 1);
        if ((tid & 31) == 0) s_wrms[tid >> 5] = sf;
        __syncthreads();
    }
    const float inv = rsqrtf((((s_wrms[0] + s_wrms[1]) + (s_wrms[2] + s_wrms[3])) +
                              ((s_wrms[4] + s_wrms[5]) + (s_wrms[6] + s_wrms[7]))) / float(n_embd) + eps);
    const float4 w0 = wn4[tid];
    const float4 w1 = wn4[256 + tid];
    float4 x0, x1;
    x0.x = c0.x * inv * w0.x; x0.y = c0.y * inv * w0.y; x0.z = c0.z * inv * w0.z; x0.w = c0.w * inv * w0.w;
    x1.x = c1.x * inv * w1.x; x1.y = c1.y * inv * w1.y; x1.z = c1.z * inv * w1.z; x1.w = c1.w * inv * w1.w;
    xn4[tid] = x0;
    xn4[256 + tid] = x1;

    // Apply SmoothQuant scales strictly AFTER gr_xn write (CF-03: branch-2 gate aggregation reads gr_xn untouched).
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + w_off;
        x0 = q4_gr_apply_smooth_f4(x0, smooth_s, tid);
        x1 = q4_gr_apply_smooth_f4(x1, smooth_s, 256 + tid);
    }

    float am = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = am;
    __syncthreads();
    const float amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                             fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
    const float qscale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t* dst_u32 = seg_u32 + size_t(b) * 512u;
    uint32_t lsum = 0u;
    if (amax > 0.0f) {
        auto pack4 = [&](const float4& v) -> uint32_t {
            const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * qinv))) + 128);
            const uint32_t b_ = uint32_t(max(-127, min(127, __float2int_rn(v.y * qinv))) + 128);
            const uint32_t c_ = uint32_t(max(-127, min(127, __float2int_rn(v.z * qinv))) + 128);
            const uint32_t d_ = uint32_t(max(-127, min(127, __float2int_rn(v.w * qinv))) + 128);
            lsum += a + b_ + c_ + d_;
            return a | (b_ << 8) | (c_ << 16) | (d_ << 24);
        };
        dst_u32[tid] = pack4(x0);
        dst_u32[256 + tid] = pack4(x1);
    } else {
        dst_u32[tid] = 0x80808080u;
        dst_u32[256 + tid] = 0x80808080u;
        lsum = 8u * 128u;
    }
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        seg_scales[b] = qscale;
        seg_sums[b] = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                      ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
    }
}

// Wave F3: Fused GR RMSNorm + optional prev-write + per-stream CompactX U8 quantization
// (n_embd == 2048, 256T/CTA, 2x float4 per thread in named registers -> 0 local arrays = 0 LMEM!).
template<bool WRITE_PREV>
__global__ void __launch_bounds__(256) q4_gr_norm_compact_musa_kernel(
    float* r, const float* __restrict__ block_out,
    const float* __restrict__ prev_inject, const float* __restrict__ w_norm,
    float* __restrict__ xn,
    uint32_t* __restrict__ seg_u32, float* __restrict__ seg_scales, uint32_t* __restrict__ seg_sums,
    int n_embd, int hc, float eps, const uint16_t* __restrict__ w_smooth) {
    __shared__ float s_wmax[8];
    __shared__ float s_wrms[8];
    __shared__ uint32_t s_wsum[8];

    const int b = int(blockIdx.x); // 0 .. rows*hc - 1
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = int(threadIdx.x);
    const size_t row_off = (size_t(t) * size_t(hc) + size_t(c)) * size_t(n_embd);
    const size_t w_off = size_t(c) * size_t(n_embd);

    auto* r4 = reinterpret_cast<float4*>(r + row_off);
    const auto* bo4 = WRITE_PREV ? reinterpret_cast<const float4*>(block_out + size_t(t) * size_t(n_embd)) : nullptr;
    const auto* wn4 = reinterpret_cast<const float4*>(w_norm + w_off);
    auto* xn4 = reinterpret_cast<float4*>(xn + row_off);

    float gw = 0.0f;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * q4_gr_sigmoid(prev_inject[size_t(t) * size_t(hc) + size_t(c)] / float(hc));
    }

    // Named scalar float4 registers (ZERO local arrays -> 0 LMEM!). Works for n_embd == 2048 (n_vecs == 2).
    float4 c0 = r4[tid];
    float4 c1 = r4[256 + tid];
    if constexpr (WRITE_PREV) {
        const float4 b0 = bo4[tid];
        const float4 b1 = bo4[256 + tid];
        c0.x = fmaf(b0.x, gw, c0.x); c0.y = fmaf(b0.y, gw, c0.y);
        c0.z = fmaf(b0.z, gw, c0.z); c0.w = fmaf(b0.w, gw, c0.w);
        c1.x = fmaf(b1.x, gw, c1.x); c1.y = fmaf(b1.y, gw, c1.y);
        c1.z = fmaf(b1.z, gw, c1.z); c1.w = fmaf(b1.w, gw, c1.w);
        r4[tid] = c0;
        r4[256 + tid] = c1;
    }

    float ss = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w
             + c1.x * c1.x + c1.y * c1.y + c1.z * c1.z + c1.w * c1.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 16);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    if ((tid & 31) == 0) s_wrms[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((((s_wrms[0] + s_wrms[1]) + (s_wrms[2] + s_wrms[3])) +
                              ((s_wrms[4] + s_wrms[5]) + (s_wrms[6] + s_wrms[7]))) / float(n_embd) + eps);
    const float4 w0 = wn4[tid];
    const float4 w1 = wn4[256 + tid];
    float4 x0, x1;
    x0.x = c0.x * inv * w0.x; x0.y = c0.y * inv * w0.y; x0.z = c0.z * inv * w0.z; x0.w = c0.w * inv * w0.w;
    x1.x = c1.x * inv * w1.x; x1.y = c1.y * inv * w1.y; x1.z = c1.z * inv * w1.z; x1.w = c1.w * inv * w1.w;
    xn4[tid] = x0;
    xn4[256 + tid] = x1;

    // Apply SmoothQuant scales strictly AFTER gr_xn write (CF-03: branch-2 gate aggregation reads gr_xn untouched).
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + w_off;
        x0 = q4_gr_apply_smooth_f4(x0, smooth_s, tid);
        x1 = q4_gr_apply_smooth_f4(x1, smooth_s, 256 + tid);
    }

    // Per-stream CompactX U8 quantization strictly in registers (zero xn re-read!)
    float am = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = am;
    __syncthreads();
    const float amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                             fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
    const float qscale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t* dst_u32 = seg_u32 + size_t(b) * 512u;
    uint32_t lsum = 0u;
    if (amax > 0.0f) {
        auto pack4 = [&](const float4& v) -> uint32_t {
            const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * qinv))) + 128);
            const uint32_t b_ = uint32_t(max(-127, min(127, __float2int_rn(v.y * qinv))) + 128);
            const uint32_t c_ = uint32_t(max(-127, min(127, __float2int_rn(v.z * qinv))) + 128);
            const uint32_t d_ = uint32_t(max(-127, min(127, __float2int_rn(v.w * qinv))) + 128);
            lsum += a + b_ + c_ + d_;
            return a | (b_ << 8) | (c_ << 16) | (d_ << 24);
        };
        dst_u32[tid] = pack4(x0);
        dst_u32[256 + tid] = pack4(x1);
    } else {
        dst_u32[tid] = 0x80808080u;
        dst_u32[256 + tid] = 0x80808080u;
        lsum = 8u * 128u;
    }
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        seg_scales[b] = qscale;
        seg_sums[b] = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) +
                      ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
    }
}
} // namespace

bool q4_gr_norm_compact_musa(float* r, const float* block_out, const float* prev_inject,
                             const float* w_norm, float* xn,
                             uint32_t* seg_u32, float* seg_scales, uint32_t* seg_sums,
                             int n_embd, int hc, int rows, float eps, bool write_prev, void* stream,
                             const uint16_t* w_smooth) {
    if (!r || !w_norm || !xn || !seg_u32 || !seg_scales || !seg_sums || !stream) return false;
    if (n_embd != 2048 || hc < 1 || hc > 8 || rows < 1) return false;
    if (write_prev && (!block_out || !prev_inject)) return false;
    if (((reinterpret_cast<uintptr_t>(r) | reinterpret_cast<uintptr_t>(xn) |
          reinterpret_cast<uintptr_t>(w_norm) |
          (write_prev ? reinterpret_cast<uintptr_t>(block_out) : 0u)) & 15u) != 0u) return false;
    auto s = static_cast<hipStream_t>(stream);
    const unsigned blocks = unsigned(rows * hc);
    if (write_prev) {
        q4_gr_norm_compact_musa_kernel<true><<<blocks, 256, 0, s>>>(
            r, block_out, prev_inject, w_norm, xn, seg_u32, seg_scales, seg_sums, n_embd, hc, eps, w_smooth);
    } else {
        q4_gr_norm_compact_musa_kernel<false><<<blocks, 256, 0, s>>>(
            r, nullptr, nullptr, w_norm, xn, seg_u32, seg_scales, seg_sums, n_embd, hc, eps, w_smooth);
    }
    check_launch("q4_gr_norm_compact_musa");
    return true;
}

bool q4_moe_combine_gr_norm_compact_musa(float* r, const float* fo, const float* sg,
                                         const float* d, const float* w, const float* prev_inject,
                                         const float* w_norm, float* xn,
                                         uint32_t* seg_u32, float* seg_scales, uint32_t* seg_sums,
                                         int n_embd, int n_used, int hc, int rows, float eps, void* stream,
                                         const uint16_t* w_smooth) {
    if (!r || !fo || !sg || !d || !w || !prev_inject || !w_norm || !xn ||
        !seg_u32 || !seg_scales || !seg_sums || !stream) return false;
    if (n_embd != 2048 || n_used < 1 || n_used > 16 || hc < 1 || hc > 8 || rows < 1) return false;
    if (((reinterpret_cast<uintptr_t>(r) | reinterpret_cast<uintptr_t>(fo) |
          reinterpret_cast<uintptr_t>(d) | reinterpret_cast<uintptr_t>(xn) |
          reinterpret_cast<uintptr_t>(w_norm)) & 15u) != 0u) return false;
    auto s = static_cast<hipStream_t>(stream);
    const unsigned blocks = unsigned(rows * hc);
    q4_moe_combine_gr_norm_compact_musa_kernel<<<blocks, 256, 0, s>>>(
        r, fo, sg, d, w, prev_inject, w_norm, xn, seg_u32, seg_scales, seg_sums,
        n_embd, n_used, hc, eps, w_smooth);
    check_launch("q4_moe_combine_gr_norm_compact_musa");
    return true;
}

bool q4_gr_norm_musa(float* r, const float* block_out, const float* prev_inject,
                     const float* w_norm, float* xn, void* xq,
                     int n_embd, int hc, int rows, float eps, bool write_prev, void* stream) {
    if (!r || !w_norm || !xn || n_embd <= 0 || hc <= 0 || rows <= 0) return false;
    if (write_prev && (!block_out || !prev_inject)) return false;
    if (xq && (n_embd % 32) != 0) return false;
    auto s = static_cast<hipStream_t>(stream);
    const unsigned blocks = unsigned(rows * hc);
    if (write_prev) {
        if (xq) q4_gr_norm_musa_kernel<true, true><<<blocks, 256, 0, s>>>(
            r, block_out, prev_inject, w_norm, xn, static_cast<block_q8_1*>(xq), n_embd, hc, eps);
        else q4_gr_norm_musa_kernel<true, false><<<blocks, 256, 0, s>>>(
            r, block_out, prev_inject, w_norm, xn, nullptr, n_embd, hc, eps);
    } else {
        if (xq) q4_gr_norm_musa_kernel<false, true><<<blocks, 256, 0, s>>>(
            r, nullptr, nullptr, w_norm, xn, static_cast<block_q8_1*>(xq), n_embd, hc, eps);
        else q4_gr_norm_musa_kernel<false, false><<<blocks, 256, 0, s>>>(
            r, nullptr, nullptr, w_norm, xn, nullptr, n_embd, hc, eps);
    }
    check_launch("q4_gr_norm_musa");
    return true;
}

bool q4_mul_sigmoid_q8_1_musa(const float* att, const float* qg, void* q8,
                              int head_dim, int n_head, int rows, void* stream) {
    if (!att || !qg || !q8 || head_dim <= 0 || n_head <= 0 || rows <= 0) return false;
    const int d_inner = n_head * head_dim;
    if ((d_inner % 32) != 0) return false;
    auto s = static_cast<hipStream_t>(stream);
    const dim3 grid(unsigned((d_inner + 255) >> 8), unsigned(rows));
    q4_mul_sigmoid_q8_1_musa_kernel<<<grid, 256, 0, s>>>(
        att, qg, static_cast<block_q8_1*>(q8), head_dim, n_head);
    check_launch("q4_mul_sigmoid_q8_1_musa");
    return true;
}

bool q4_moe_combine_gr_write_musa(float* r, const float* fo, const float* sg, const float* d,
                                  const float* w, const float* down_scale, const int32_t* ids,
                                  const float* inject, float* tap_out, int64_t tap_stride,
                                  int n_embd, int n_used, int hc, int rows, void* stream) {
    if (!r || !fo || !sg || !d || !w || !inject || rows <= 0 || n_embd <= 0 || (n_embd & 3) != 0 ||
        n_used <= 0 || n_used > 16 || hc <= 0 || hc > 8) return false;
    if (down_scale && !ids) return false;
    auto s = static_cast<hipStream_t>(stream);
    if (rows <= 4 && n_embd >= 1024 && (n_embd & 63) == 0) {
        if (q4_moe_combine_128cta_enabled()) {
            const dim3 grid(unsigned(n_embd >> 5), unsigned(rows));
            if (tap_out) {
                q4_moe_combine_gr_write_musa_128cta_kernel<true><<<grid, 32, 0, s>>>(
                    r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
            } else {
                q4_moe_combine_gr_write_musa_128cta_kernel<false><<<grid, 32, 0, s>>>(
                    r, fo, sg, d, w, down_scale, ids, inject, nullptr, 0, n_embd, n_used, hc);
            }
            check_launch("q4_moe_combine_gr_write_musa_128cta");
            return true;
        }
        const dim3 grid(unsigned(n_embd >> 6), unsigned(rows));
        if (tap_out) {
            q4_moe_combine_gr_write_musa_32cta_kernel<true><<<grid, 64, 0, s>>>(
                r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
        } else {
            q4_moe_combine_gr_write_musa_32cta_kernel<false><<<grid, 64, 0, s>>>(
                r, fo, sg, d, w, down_scale, ids, inject, nullptr, 0, n_embd, n_used, hc);
        }
        check_launch("q4_moe_combine_gr_write_musa_32cta");
        return true;
    }
    if (((reinterpret_cast<uintptr_t>(r) | reinterpret_cast<uintptr_t>(fo) |
          reinterpret_cast<uintptr_t>(d)) & 15u) != 0u) return false;
    const int n4 = n_embd >> 2;
    const dim3 grid(unsigned((n4 + 127) >> 7), unsigned(rows));
    if (tap_out) {
        q4_moe_combine_gr_write_musa_kernel<true><<<grid, 128, 0, s>>>(
            r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
    } else {
        q4_moe_combine_gr_write_musa_kernel<false><<<grid, 128, 0, s>>>(
            r, fo, sg, d, w, down_scale, ids, inject, nullptr, 0, n_embd, n_used, hc);
    }
    check_launch("q4_moe_combine_gr_write_musa");
    return true;
}

struct MusaLikeliestOut {
    int32_t token;
    float prob;
};

__global__ void __launch_bounds__(256, 4)
musa_likeliest_64cta_p1_kernel(const float* __restrict__ logits, int n,
                               float* __restrict__ bmax, int32_t* __restrict__ bidx,
                               float* __restrict__ bsum) {
    const int b = int(blockIdx.x);   // 0..63
    const int row = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);
    const float* x = logits + size_t(row) * size_t(n);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const int n4 = aligned16 ? (n >> 2) : 0;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    constexpr int kStride = 64 * 256;

    float m = -INFINITY;
#pragma unroll 4
    for (int i = b * 256 + tid; i < n4; i += kStride) {
        const float4 v = x4[i];
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int i = (n4 << 2) + b * 256 + tid; i < n; i += kStride) {
        m = fmaxf(m, x[i]);
    }

    __shared__ float sm[8];
    __shared__ float ss[8];
    __shared__ int32_t si[8];
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    if ((tid & 31) == 0) sm[tid >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
              fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));

    int32_t at = n;
    float s = 0.0f;
    if (m > -INFINITY) {
        auto one = [&](float v, int32_t idx) {
            if (v == m) at = min(at, idx);
            if (v > m - 20.0f) s += __expf(v - m);
        };
#pragma unroll 4
        for (int i = b * 256 + tid; i < n4; i += kStride) {
            const float4 v = x4[i];
            one(v.x, (i << 2) + 0);
            one(v.y, (i << 2) + 1);
            one(v.z, (i << 2) + 2);
            one(v.w, (i << 2) + 3);
        }
        for (int i = (n4 << 2) + b * 256 + tid; i < n; i += kStride) {
            one(x[i], i);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        at = min(at, __shfl_xor_sync(0xffffffffu, at, o));
        s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    if ((tid & 31) == 0) {
        si[tid >> 5] = at;
        ss[tid >> 5] = s;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t bi = si[0];
        float bs = ss[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            bi = min(bi, si[k]);
            bs += ss[k];
        }
        const size_t off = size_t(row) * 64u + size_t(b);
        bmax[off] = m;
        bidx[off] = bi;
        bsum[off] = bs;
    }
}

__global__ void __launch_bounds__(64)
musa_likeliest_64cta_p2_kernel(const float* __restrict__ bmax, const int32_t* __restrict__ bidx,
                               const float* __restrict__ bsum, int n,
                               MusaLikeliestOut* __restrict__ out) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x); // 0..63
    const size_t off = size_t(row) * 64u + size_t(tid);
    float m = bmax[off];
    int32_t at = bidx[off];
    float s = bsum[off];

    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, at, o);
        const float os = __shfl_xor_sync(0xffffffffu, s, o);
        if (om > m) {
            s = os + ((m > -INFINITY && m > om - 20.0f) ? s * __expf(m - om) : 0.0f);
            m = om;
            at = oi;
        } else if (om == m) {
            if (m > -INFINITY) {
                s += os;
                at = min(at, oi);
            }
        } else if (om > -INFINITY && om > m - 20.0f) {
            s += os * __expf(om - m);
        }
    }

    __shared__ float sm[2], ss[2];
    __shared__ int32_t si[2];
    if ((tid & 31) == 0) {
        sm[tid >> 5] = m;
        si[tid >> 5] = at;
        ss[tid >> 5] = s;
    }
    __syncthreads();
    if (tid == 0) {
        float m0 = sm[0], s0 = ss[0];
        int32_t i0 = si[0];
        const float m1 = sm[1], s1 = ss[1];
        const int32_t i1 = si[1];
        if (m1 > m0) {
            s0 = s1 + ((m0 > -INFINITY && m0 > m1 - 20.0f) ? s0 * __expf(m0 - m1) : 0.0f);
            m0 = m1;
            i0 = i1;
        } else if (m1 == m0) {
            if (m0 > -INFINITY) {
                s0 += s1;
                i0 = min(i0, i1);
            }
        } else if (m1 > -INFINITY && m1 > m0 - 20.0f) {
            s0 += s1 * __expf(m1 - m0);
        }
        out[row].token = (i0 < n) ? i0 : 0;
        out[row].prob = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    }
}

bool musa_route_top8(const float* logits, int n_expert, int rows,
                     int32_t* ids, float* w, void* stream, int parity_rank) {
    if (!logits || !ids || !w || !stream || rows < 1 || n_expert < 8 || n_expert > 256) return false;
#if defined(__HIP_PLATFORM_AMD__)
    constexpr unsigned kThreads = 32u;
#else
    constexpr unsigned kThreads = 128u;
#endif
    static const int max_k = []() {
        const char* s = std::getenv("HERD_MUSA_MOE_TOPK");
        if (!s || !s[0]) return 8;
        char* end = nullptr;
        const long k = std::strtol(s, &end, 10);
        if (end == s || *end != '\0') return 8;
        return int(k < 1 ? 1 : (k > 8 ? 8 : k));
    }();
    static const float prob_thresh = []() {
        const char* s = std::getenv("HERD_MUSA_MOE_PROB_THRESH");
        if (!s || !s[0]) return 0.0f;
        char* end = nullptr;
        const float t = std::strtof(s, &end);
        if (end == s || *end != '\0' || !std::isfinite(t) || t <= 0.0f) return 0.0f;
        return (t >= 1.0f) ? std::nextafter(1.0f, 0.0f) : t;
    }();
    musa_route_top8_kernel<<<unsigned(rows), kThreads, 0, static_cast<hipStream_t>(stream)>>>(
        logits, n_expert, ids, w, parity_rank, max_k, prob_thresh);
    check_launch("musa_route_top8");
    return true;
}

bool likeliest_rows_musa(const float* logits, int n, int rows, void* out_likeliest,
                         void* scratch, size_t scratch_bytes, void* stream) {
    if (!logits || !out_likeliest || !scratch || !stream || rows < 1 || rows > 64 || n < 4096) return false;
    const size_t n64 = size_t(rows) * 64u;
    const size_t b_max = ((n64 * sizeof(float) + 15u) & ~size_t(15u));
    const size_t b_idx = ((n64 * sizeof(int32_t) + 15u) & ~size_t(15u));
    const size_t b_sum = ((n64 * sizeof(float) + 15u) & ~size_t(15u));
    if (b_max + b_idx + b_sum > scratch_bytes) return false;
    auto* base = static_cast<uint8_t*>(scratch);
    auto* d_bmax = reinterpret_cast<float*>(base);
    auto* d_bidx = reinterpret_cast<int32_t*>(base + b_max);
    auto* d_bsum = reinterpret_cast<float*>(base + b_max + b_idx);
    auto s = static_cast<hipStream_t>(stream);
    musa_likeliest_64cta_p1_kernel<<<dim3(64u, unsigned(rows)), 256, 0, s>>>(
        logits, n, d_bmax, d_bidx, d_bsum);
    musa_likeliest_64cta_p2_kernel<<<unsigned(rows), 64, 0, s>>>(
        d_bmax, d_bidx, d_bsum, n, static_cast<MusaLikeliestOut*>(out_likeliest));
    check_launch("likeliest_rows_musa");
    return true;
}
#endif

} // namespace herd::grouped_moe
