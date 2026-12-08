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
#if defined(__CUDA_ARCH__)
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
#pragma unroll
    for (int step = 1; step < lanes; step *= 2) {
#if defined(__CUDA_ARCH__)
        const unsigned prev = __shfl_up_sync(0xffffffffu, inclusive, step, lanes);
#else
        const unsigned prev = __shfl_up(inclusive, step, lanes);
#endif
        if (lane >= step) inclusive += prev;
    }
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
    int q0, q1;
    uint8_t sc[2], m[2];
    float2 dm;
    __device__ static Weight load(const Block& w, int part, const uint32_t*) {
        Weight r;
        const int bq8_offset = 2 * (part >> 2);
        const int p = part & 3;
        const unsigned char* base = w.qs + 16 * bq8_offset + 4 * p;
        r.q0 = int(word2(base, 0));
        r.q1 = int(word2(base + 16, 0));
        unpack_k_scale_min(w.scales, bq8_offset, r.sc, r.m);
        r.dm = __half22float2(w.dm);
        return r;
    }
    __device__ float apply(const block_q8_1* x, int part) const {
        const int bq8_offset = 2 * (part >> 2);
        const int p = part & 3;
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto& bx = x[bq8_offset + i];
            const int u0 = word4(bx.qs, p), u1 = word4(bx.qs, p + 4);
            const int v0 = (q0 >> (4 * i)) & 0x0f0f0f0f;
            const int v1 = (q1 >> (4 * i)) & 0x0f0f0f0f;
            const int dot1 = dot4(v1, u1, dot4(v0, u0, 0));
            const int dot2 = dot4(0x01010101, u1, dot4(0x01010101, u0, 0));
            const float d8 = __low2float(bx.ds);
            sumf_d += d8 * float(dot1 * int(sc[i]));
            sumf_m += d8 * float(dot2 * int(m[i]));
        }
        return dm.x * sumf_d - dm.y * sumf_m;
    }
};

template<> struct Weight<13> {
    using Block = block_q5_K;
    static constexpr int lanes_per_block = 16;
    int ql0, ql1, qh0, qh1;
    uint8_t sc[2], m[2];
    float2 dm;
    __device__ static Weight load(const Block& w, int part, const uint32_t*) {
        Weight r;
        const int bq8_offset = 2 * (part >> 2);
        const int p = part & 3;
        const unsigned char* base_l = w.qs + 16 * bq8_offset + 4 * p;
        const unsigned char* base_h = w.qh + 4 * p;
        r.ql0 = int(word2(base_l, 0));
        r.ql1 = int(word2(base_l + 16, 0));
        r.qh0 = int(word2(base_h, 0) >> bq8_offset);
        r.qh1 = int(word2(base_h + 16, 0) >> bq8_offset);
        unpack_k_scale_min(w.scales, bq8_offset, r.sc, r.m);
        r.dm = __half22float2(w.dm);
        return r;
    }
    __device__ float apply(const block_q8_1* x, int part) const {
        const int bq8_offset = 2 * (part >> 2);
        const int p = part & 3;
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto& bx = x[bq8_offset + i];
            const int u0 = word4(bx.qs, p), u1 = word4(bx.qs, p + 4);
            const int v0 = ((ql0 >> (4 * i)) & 0x0f0f0f0f) | (((qh0 >> i) << 4) & 0x10101010);
            const int v1 = ((ql1 >> (4 * i)) & 0x0f0f0f0f) | (((qh1 >> i) << 4) & 0x10101010);
            const int dot1 = dot4(v0, u0, dot4(v1, u1, 0));
            const int dot2 = dot4(0x01010101, u0, dot4(0x01010101, u1, 0));
            const float d8 = __low2float(bx.ds);
            sumf_d += d8 * float(dot1 * int(sc[i]));
            sumf_m += d8 * float(dot2 * int(m[i]));
        }
        return dm.x * sumf_d - dm.y * sumf_m;
    }
};

template<> struct Weight<14> {
    using Block = block_q6_K;
    static constexpr int lanes_per_block = 32;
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
    __device__ float apply(const block_q8_1* x, int part) const {
        const int bq8_offset = 4 * (part >> 4) + ((part & 15) >> 3);
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const auto& bx = x[bq8_offset + 2 * i];
            const int u = word4(bx.qs, part & 7);
            const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            const int dp = dot4(vil | vih, u, 0) - 32 * dot4(0x01010101, u, 0);
            const int sc = i == 0 ? int(sc0) : int(sc1);
            sumf += __low2float(bx.ds) * float(dp * sc);
        }
        return d * sumf;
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
#if defined(__HIP_PLATFORM_AMD__)
    // The correction dots differ only by a small integer scale. Take the
    // byte sum once and keep each projection's original FP accumulators.
    __device__ static float2 pair(const Weight& g, const Weight& u, const block_q8_1* x, int part) {
        int gq = g.q, gs = g.scales, uq = u.q, us = u.scales;
        asm("" : "+v"(gq), "+v"(gs), "+v"(uq), "+v"(us));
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
#endif
        Head && R > 8 ? 4 : N == 1 || R <= 8 ? R : (R + 1) / 2;
    constexpr int per_wave = (chunk + 3) / 4, P = ts::pow2_ceil(per_wave * N);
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
            const auto* x0 = x + (x_shift >= 0 ? slot0 >> x_shift : slot0 / ids.x_every) * x_stride;
            const auto* x1 = x + (x_shift >= 0 ? slot1 >> x_shift : slot1 / ids.x_every) * x_stride;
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
                        if (row + 1 < rows) wb += weight.apply(x1 + k * (W::k / 32), part);
                    }
                    if (wave == 0) { a = wa; b = wb; }
                    else { a += wa; b += wb; }
                }
                if (row + 1 < rows) {
                    float pair[] = {a, b};
                    const float v = ts::tsum<2, Lanes / 2>(pair, lane);
                    if (valid && lane == 0) ids.y[size_t(slot0) * ids.y_stride + out + j] = v;
                    else if (valid && lane == Lanes / 2) ids.y[size_t(slot1) * ids.y_stride + out + j] = v;
                } else {
                    a = ts::tplain<Lanes / 2>(a);
                    if (valid && lane == 0) ids.y[size_t(slot0) * ids.y_stride + out + j] = a;
                }
            }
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
    sum = ts::tplain<16>(sum);
    if (lane == 0) args.y[slot][col] = sum;
}
#endif

#if defined(__HIP_PLATFORM_AMD__)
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
        __syncthreads();
        if (tid < lanes) device::quantize(values[0][lane], lane, q + s0 * (width / lanes) + blockIdx.x);
        if (pair && tid >= lanes && tid < 2 * lanes)
            device::quantize(values[1][lane], lane, q + s1 * (width / lanes) + blockIdx.x);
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
                float result;
                if (pair) {
                    float ab[] = {a, b};
                    result = ts::tsum<2>(ab, lane);
                } else result = ts::tplain<16>(a);
                if (lane == 0 || (pair && lane == 16))
                    values[proj][row + lane / 16][output] = result;
            }
        }
    }
    __syncthreads();
    for (int row = col; row < rows; row += Threads / lanes) {
        const float v = device::swiglu(values[0][row][lane] * gate_scale, values[1][row][lane] * up_scale, limit);
        device::quantize(v, lane, q + slots[row] * (width / lanes) + blockIdx.x);
    }
}

// Mixed pairs read each packed projection with its own block type. For Q2_K,
// keep the four original K-partition partials and their left-to-right fold.
template<int Type, int Threads>
__device__ __forceinline__ void hoisted_gate_projection(
    const unsigned char* w, const block_q8_1* x, const unsigned char* slots, int rows, int tile,
    uint32_t* grid, float (*values)[32]) {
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
                asm volatile("" : "+v"(p), "+v"(acc));
                acc += third.template apply<true>(a + 2 * delta, p);
                acc += fourth.template apply<true>(a + 3 * delta, p);
                const float v = ts::tplain<16>(acc);
                if (lane == 0) values[row][col] = v;
            }
        } else {
            for (int row = 0; row < rows; row += 2) {
                const bool pair = row + 1 < rows;
                const auto* a = x + (slots[row] / 8) * (fp32_k / lanes) + k0 * 8;
                const float va = second.template apply<true>(a + delta, part, first.template apply<true>(a, part));
                if (pair) {
                    const auto* b = x + (slots[row + 1] / 8) * (fp32_k / lanes) + k0 * 8;
                    float ab[] = {va, second.template apply<true>(b + delta, part, first.template apply<true>(b, part))};
                    const float v = ts::tsum<2>(ab, lane);
                    if (lane == 0 || lane == 16) values[row + lane / 16][col] = v;
                } else {
                    const float v = ts::tplain<16>(va);
                    if (lane == 0) values[row][col] = v;
                }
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
                    asm volatile("" : "+v"(p), "+v"(v.x), "+v"(v.y));
                    const auto next = W::pair(gate[i], up[i], a + 16 * i, p);
                    v.x += next.x;
                    v.y += next.y;
                }
                float pair[] = {v.x, v.y};
                const float sum = ts::tsum<2>(pair, lane);
                if (lane == 0 || lane == 16) values[lane / 16][row][col] = sum;
            }
        }
    } else {
        hoisted_gate_projection<Gate, Threads>(w, x, slots, rows, int(blockIdx.x), grid, values[0]);
        if constexpr ((Gate == 18 || Gate == 21) && (Up == 18 || Up == 21)) __syncthreads();
        hoisted_gate_projection<Up, Threads>(w + up_offset, x, slots, rows, int(blockIdx.x), grid, values[1]);
    }
    __syncthreads();
    const float gate_scale = gs ? gs[e] : 1.0f, up_scale = us ? us[e] : 1.0f;
    const int tid = int(threadIdx.x), lane = tid % lanes;
    for (int row = tid / lanes; row < rows; row += Threads / lanes) {
        const float v = device::swiglu(values[0][row][lane] * gate_scale, values[1][row][lane] * up_scale, limit);
        device::quantize(v, lane, q + slots[row] * (width / lanes) + blockIdx.x);
    }
}

// Four K partitions per column reproduce batched_q8's cross-wave sum.
// A CTA processes one full block of gate/up columns, joining only at the
// Q8_1 epilogue. The scalar FP32 gate has an independent CTA in the grid.
constexpr int shared_width = 512, shared_threads = 512;
template<int R, int Threads = shared_threads, bool Whole = false>
__global__ void __launch_bounds__(Threads) shared_gate_up_swiglu_quant(
    const block_q8_0* gate, const block_q8_0* up, const block_q8_1* xq, block_q8_1* q,
    float limit, const float* gate_weights, const float* x, float* sigmoid_gate, int rows) {
    constexpr int lanes = 32, nb = fp32_k / lanes, P = ts::pow2_ceil(R);
    constexpr int wave_cols = Threads / lanes;
    const int first = Whole ? 0 : int(blockIdx.y) * R, count = Whole ? R : min(rows - first, R);
    __shared__ float partial[16][P];
    if (blockIdx.x == shared_width / lanes) {
        device::fp32_column<P, true, R, Threads>(gate_weights, x + first * fp32_k, sigmoid_gate + first, 1, count, partial);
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
    if (!stream || count < 1 || count > 8 || n <= 0 || (n & 3) != 0) return false;
    for (int i = 0; i < count; ++i) {
        if (!args.w[i] || !args.x[i] || !args.y[i]) return false;
    }
    const bool ink_down = (type == 20 || type == 42) && k == 1152 && n == 2304;
    const bool ink_gate = (type == 16 || type == 17 || type == 19 || type == 22 || type == 29) && k == 2304 && n == 2304;
    // Qwen4 / Sage partial-residency direct slots: strictly keep microbench WIN (>=1.03x) shapes only;
    // prune LOSE (e.g. IQ3_S 512x2048 at 0.92x) and NEUTRAL shapes so stock handles them.
    const bool qwen_sage =
        (type == 10 && ((k == 2048 && (n == 512 || n == 1024)) || (k == 512 && n == 2048))) ||
        (type == 17 && k == 512 && n == 2048) ||
        (type == 18 && k == 2048 && (n == 512 || n == 1024)) ||
        (type == 21 && k == 2048 && n == 1024) ||
        (type == 22 && ((k == 512 && n == 2048) || (k == 2048 && (n == 512 || n == 1024))));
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

#if defined(__HIP_PLATFORM_AMD__)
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

void shared_gate_up_q8(const void* gate, const void* up, const void* xq, void* q, int rows,
                       float limit, void* stream, const float* gate_weights, const float* x, float* sigmoid_gate) {
    const auto* g = static_cast<const block_q8_0*>(gate);
    const auto* u = static_cast<const block_q8_0*>(up);
    const auto* in = static_cast<const block_q8_1*>(xq);
    auto* out = static_cast<block_q8_1*>(q);
    auto s = static_cast<hipStream_t>(stream);
    constexpr int tiles = shared_width / 32 + 1;
    // A wide CTA processes all 32 columns together. Chunking the sequence
    // rows gives enough resident CTAs without widening each dot's state.
    switch (rows) {
#define HERD_SHARED_FULL(R) case R: shared_gate_up_swiglu_quant<R, 512, true><<<tiles, 512, 0, s>>>(g, u, in, out, limit, gate_weights, x, sigmoid_gate, rows); break
#define HERD_SHARED_CHUNK(R, N) case R: shared_gate_up_swiglu_quant<N, 1024><<<dim3(tiles, (R + N - 1) / N), 1024, 0, s>>>(g, u, in, out, limit, gate_weights, x, sigmoid_gate, rows); break
    HERD_SHARED_FULL(1); HERD_SHARED_FULL(2); HERD_SHARED_FULL(3); HERD_SHARED_FULL(4);
    HERD_SHARED_FULL(7); HERD_SHARED_FULL(8);
    HERD_SHARED_CHUNK(5, 4); HERD_SHARED_CHUNK(6, 4); HERD_SHARED_CHUNK(9, 3);
    HERD_SHARED_CHUNK(10, 4); HERD_SHARED_CHUNK(11, 4); HERD_SHARED_CHUNK(12, 4);
    HERD_SHARED_CHUNK(13, 8); HERD_SHARED_CHUNK(14, 8); HERD_SHARED_CHUNK(15, 3); HERD_SHARED_CHUNK(16, 7);
#undef HERD_SHARED_CHUNK
#undef HERD_SHARED_FULL
    default: std::abort();
    }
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

template<int Type, int R, int N, bool Gated = false>
__global__ void __launch_bounds__(128, 4) batched_kquant(
    const void* w, float* y, int n, const void* w2, float* y2, int n2,
    const block_q8_1* x, int k, const float* gate) {
    using W = Weight<Type>;
    using Block = typename W::Block;
    const int tiles_a = (n + N - 1) / N;
    int tile = int(blockIdx.x);
    bool is_b = false;
    if (w2 && tile >= tiles_a) {
        tile -= tiles_a;
        is_b = true;
    }
    const auto* wb = static_cast<const Block*>(is_b ? w2 : w);
    float* y_out = is_b ? y2 : y;
    const int y_n = is_b ? n2 : n;
    const int output = tile * N;
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int part = lane & (W::lanes_per_block - 1);
    constexpr int blk_per_wave = 32 / W::lanes_per_block;
    const int sub = blk_per_wave > 1 ? (lane / W::lanes_per_block) : 0;
    const int nb = k >> 8;
    const int x_blocks = k >> 5;
    constexpr int k_step = 4 * blk_per_wave;
    float acc[R][N]{};
    for (int k_base = warp * blk_per_wave + sub; k_base < nb; k_base += k_step) {
        W ws[N];
        for (int j = 0; j < N; ++j) {
            const int col = min(output + j, y_n - 1);
            ws[j] = W::load(wb[size_t(col) * nb + k_base], part, nullptr);
        }
        for (int r = 0; r < R; ++r) {
            const block_q8_1* xr = x + size_t(r) * x_blocks + size_t(k_base) * 8;
            for (int j = 0; j < N; ++j) acc[r][j] += ws[j].apply(xr, part);
        }
    }
    __shared__ float partial[4][R][N];
    for (int r = 0; r < R; ++r) {
        for (int j = 0; j < N; ++j) {
            float v = acc[r][j];
            for (int off = 16; off > 0; off >>= 1) v += shfl_xor_warp(v, off);
            if (lane == 0) partial[warp][r][j] = v;
        }
    }
    __syncthreads();
    if (tid < R * N) {
        const int r = tid / N, j = tid % N;
        if (output + j < y_n) {
            float res = partial[0][r][j] + partial[1][r][j] + partial[2][r][j] + partial[3][r][j];
            if constexpr (Gated) res *= gate[r];
            y_out[size_t(r) * y_n + output + j] = res;
        }
    }
}

template<int Type, int R, bool Gated = false>
void launch_kquant(const void* w, const void* x, float* y, int k, int n,
                   const void* w2, float* y2, int n2, const float* gate, hipStream_t s) {
    constexpr int N = 2;
    const unsigned grid = (n + N - 1) / N + (w2 ? (n2 + N - 1) / N : 0);
    batched_kquant<Type, R, N, Gated><<<grid, 128, 0, s>>>(
        w, y, n, w2, y2, n2, static_cast<const block_q8_1*>(x), k, gate);
}

template<int R, bool Sigmoid>
__global__ void __launch_bounds__(512) shared_gate_up_swiglu_quant_q5k(
    const block_q5_K* gate, const block_q5_K* up, const block_q8_1* xq, block_q8_1* q,
    float limit, const float* gate_weights, const float* x, float* sigmoid_gate) {
    constexpr int lanes = 32, sh_width = 512, nb = fp32_k / 256, x_blocks = fp32_k / lanes, P = ts::pow2_ceil(R);
    __shared__ float partial[16][P];
    if (blockIdx.x == sh_width / lanes) {
        device::fp32_column<P, Sigmoid, R, 512>(gate_weights, x, sigmoid_gate, 1, R, partial);
        return;
    }
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int part = lane & 15, sub = lane >> 4;
    const int base = int(blockIdx.x) * lanes;
    __shared__ float vals[2][R][lanes];
    for (int c = 0; c < 2; ++c) {
        const int col = base + warp * 2 + c;
        float ga[R]{}, ua[R]{};
        for (int b_off = 0; b_off < nb; b_off += 4) {
            const int kb0 = b_off + sub, kb1 = b_off + sub + 2;
            const Weight<13> g0 = Weight<13>::load(gate[size_t(col) * nb + kb0], part, nullptr);
            const Weight<13> g1 = Weight<13>::load(gate[size_t(col) * nb + kb1], part, nullptr);
            const Weight<13> u0 = Weight<13>::load(up[size_t(col) * nb + kb0], part, nullptr);
            const Weight<13> u1 = Weight<13>::load(up[size_t(col) * nb + kb1], part, nullptr);
            for (int r = 0; r < R; ++r) {
                const block_q8_1* x0 = xq + size_t(r) * x_blocks + kb0 * 8;
                const block_q8_1* x1 = xq + size_t(r) * x_blocks + kb1 * 8;
                ga[r] += g0.apply(x0, part) + g1.apply(x1, part);
                ua[r] += u0.apply(x0, part) + u1.apply(x1, part);
            }
        }
        for (int r = 0; r < R; ++r) {
            float gs = ga[r], us = ua[r];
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
    __syncthreads();
    for (int r = warp; r < R; r += 16) {
        const float v = device::swiglu(vals[0][r][lane], vals[1][r][lane], limit);
        device::quantize(v, lane, q + size_t(r) * (sh_width / lanes) + blockIdx.x);
    }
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
                          float limit, void* stream, const float* gate_weights, const float* x,
                          float* sigmoid_gate, bool defer_sum) {
#if defined(__HIP_PLATFORM_AMD__)
    if (type == 8 && !defer_sum) {
        shared_gate_up_q8(gate, up, xq, q, rows, limit, stream, gate_weights, x, sigmoid_gate);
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
#define HERD_Q5K_SH(R) case R: \
    if (defer_sum) shared_gate_up_swiglu_quant_q5k<R, false><<<tiles, 512, 0, s>>>(g, u, in, out, limit, gate_weights, x, sigmoid_gate); \
    else shared_gate_up_swiglu_quant_q5k<R, true><<<tiles, 512, 0, s>>>(g, u, in, out, limit, gate_weights, x, sigmoid_gate); break
    switch (rows) {
    HERD_Q5K_SH(1);  HERD_Q5K_SH(2);  HERD_Q5K_SH(3);  HERD_Q5K_SH(4);
    HERD_Q5K_SH(5);  HERD_Q5K_SH(6);  HERD_Q5K_SH(7);  HERD_Q5K_SH(8);
    HERD_Q5K_SH(9);  HERD_Q5K_SH(10); HERD_Q5K_SH(11); HERD_Q5K_SH(12);
    HERD_Q5K_SH(13); HERD_Q5K_SH(14); HERD_Q5K_SH(15); HERD_Q5K_SH(16);
    default: std::abort();
    }
#undef HERD_Q5K_SH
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

} // namespace herd::grouped_moe
