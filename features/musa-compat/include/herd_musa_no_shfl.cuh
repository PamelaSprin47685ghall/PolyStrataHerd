#pragma once

// Single-source-of-truth 0-shfl / 0-ballot SMEM reduction & WHT128 primitives
// for MTT S80 (mp_21, MUSA 4.3.0).
//
// Background (CF-06 / CF-07, MIR + hardware microbench verified on mp_21):
//   - __shfl_xor_sync / __shfl_down_sync lower to MUTEX_LOCK_CLUSTER + LM_STORE/LOAD
//     + MUTEX_REL_CLUSTER (22 MIs) and inject 512 B implicit SMEM per kernel.
//   - __ballot_sync / __all_sync / __any_sync lower to 16-256 BB branch trees.
//   - Replacing all shuffles in a kernel with explicit SMEM trees removes cluster
//     serialization AND reclaims the 512 B implicit SMEM pool.
//
// IMPORTANT: Never include this header from global -include headers such as
// herd_musa_postwrap.h (avoids 18-minute iq_kernels.cu cascade rebuilds).
// Include explicitly inside the .hip translation units that use it.

#include <cmath>
#include <cstdint>

namespace herd::musa_reduce {

#if defined(__MUSACC__) || defined(__CUDACC__) || defined(__HIPCC__)
#define HERD_MUSA_RED_FN __device__ __host__ __forceinline__
#define HERD_MUSA_RED_DEV __device__ __forceinline__
#define HERD_MUSA_NO_UNROLL _Pragma("unroll 1")
#else
#define HERD_MUSA_RED_FN inline
#define HERD_MUSA_NO_UNROLL
#endif

// ---------------------------------------------------------------------------
// Pure 0-ULP tree reducers (bit-exact with __shfl_xor trees; host-testable)
// ---------------------------------------------------------------------------

template <typename T>
HERD_MUSA_RED_FN T reduce4_sum_tree(const T* p4) {
    return (p4[0] + p4[1]) + (p4[2] + p4[3]);
}

// Exact match for: for (int off = 8; off; off >>= 1) d += __shfl_xor(d, off, 16);
HERD_MUSA_RED_FN float reduce16_sum_tree(const float* p16) {
    const float s8_0 = p16[0] + p16[8];
    const float s8_1 = p16[1] + p16[9];
    const float s8_2 = p16[2] + p16[10];
    const float s8_3 = p16[3] + p16[11];
    const float s8_4 = p16[4] + p16[12];
    const float s8_5 = p16[5] + p16[13];
    const float s8_6 = p16[6] + p16[14];
    const float s8_7 = p16[7] + p16[15];
    const float s4_0 = s8_0 + s8_4;
    const float s4_1 = s8_1 + s8_5;
    const float s4_2 = s8_2 + s8_6;
    const float s4_3 = s8_3 + s8_7;
    return (s4_0 + s4_2) + (s4_1 + s4_3);
}

// Exact match for: for (int off = 8; off; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 16));
HERD_MUSA_RED_FN float reduce16_max_tree(const float* p16) {
    const float s8_0 = fmaxf(p16[0], p16[8]);
    const float s8_1 = fmaxf(p16[1], p16[9]);
    const float s8_2 = fmaxf(p16[2], p16[10]);
    const float s8_3 = fmaxf(p16[3], p16[11]);
    const float s8_4 = fmaxf(p16[4], p16[12]);
    const float s8_5 = fmaxf(p16[5], p16[13]);
    const float s8_6 = fmaxf(p16[6], p16[14]);
    const float s8_7 = fmaxf(p16[7], p16[15]);
    const float s4_0 = fmaxf(s8_0, s8_4);
    const float s4_1 = fmaxf(s8_1, s8_5);
    const float s4_2 = fmaxf(s8_2, s8_6);
    const float s4_3 = fmaxf(s8_3, s8_7);
    return fmaxf(fmaxf(s4_0, s4_2), fmaxf(s4_1, s4_3));
}

// Exact match for: for (int off = 16; off; off >>= 1) v += __shfl_xor(v, off, 32);
// Wave X3.5: ZERO local stack arrays (eliminates 32 B LMEM spill in saw4 & <=5 scalar VGPRs!).
HERD_MUSA_RED_FN float reduce32_sum_tree(const float* p32) {
    auto g4 = [p32](int j) -> float {
        return (p32[j] + p32[j + 16]) + (p32[j + 8] + p32[j + 24]);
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

// Unsigned integer addition is strictly associative: 0 local arrays, 2 VGPRs, exact 0-ULP.
HERD_MUSA_RED_FN uint32_t reduce32_sum_u32_tree(const uint32_t* p32) {
    uint32_t s = 0u;
HERD_MUSA_NO_UNROLL
    for (int i = 0; i < 32; ++i) s += p32[i];
    return s;
}

// fmaxf is associative & commutative (handles NaN identically to IEEE-754 fmaxf): 0 local arrays, 2 VGPRs.
HERD_MUSA_RED_FN float reduce32_max_tree(const float* p32) {
    float m = p32[0];
HERD_MUSA_NO_UNROLL
    for (int i = 1; i < 32; ++i) m = fmaxf(m, p32[i]);
    return m;
}

// Strided 16-lane or 32-lane tree reducers (e.g. weights[k][hh] with stride 8).
// Wave X3.5: ZERO float t[16] / u[8] stack arrays (eliminates 64 B LMEM spill in attention_overhaul!).
template <int Stride>
HERD_MUSA_RED_FN float reduce16_max_strided(const float* base, int count, float init_val) {
    float m = init_val;
HERD_MUSA_NO_UNROLL
    for (int i = 0; i < count; ++i) {
        m = fmaxf(m, base[i * Stride]);
    }
    return m;
}

template <int Stride>
HERD_MUSA_RED_FN float reduce16_sum_strided(const float* base, int count) {
    auto g4 = [base, count](int o) -> float {
        const float a = (o < count) ? base[o * Stride] : 0.0f;
        const float b = (o + 8 < count) ? base[(o + 8) * Stride] : 0.0f;
        const float c = (o + 4 < count) ? base[(o + 4) * Stride] : 0.0f;
        const float d = (o + 12 < count) ? base[(o + 12) * Stride] : 0.0f;
        return (a + b) + (c + d);
    };
    const float e = g4(0) + g4(2);
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    const float o = g4(1) + g4(3);
    return e + o;
}

template <int Stride>
HERD_MUSA_RED_FN float reduce32_max_strided(const float* base, int count, float init_val) {
    float m = init_val;
HERD_MUSA_NO_UNROLL
    for (int i = 0; i < count; ++i) {
        m = fmaxf(m, base[i * Stride]);
    }
    return m;
}

template <int Stride>
HERD_MUSA_RED_FN float reduce32_sum_strided(const float* base, int count) {
    auto g4 = [base, count](int j) -> float {
        const float a = (j < count) ? base[j * Stride] : 0.0f;
        const float b = (j + 16 < count) ? base[(j + 16) * Stride] : 0.0f;
        const float c = (j + 8 < count) ? base[(j + 8) * Stride] : 0.0f;
        const float d = (j + 24 < count) ? base[(j + 24) * Stride] : 0.0f;
        return (a + b) + (c + d);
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

// Host-testable 0-ballot 128-lane byte OR check (bad128 must be 4-byte aligned).
HERD_MUSA_RED_FN bool any_bad_128_bytes(const uint8_t* bad128) {
    const uint32_t* b32 = reinterpret_cast<const uint32_t*>(bad128);
    uint32_t m = 0u;
    for (int i = 0; i < 32; ++i) m |= b32[i];
    return m != 0u;
}

// Host-testable 128-point WHT butterfly (bit-exact with stage-by-stage H128).
HERD_MUSA_RED_FN void wht128_inplace_host(float* v) {
    float tmp[128];
    for (int st = 1; st <= 64; st <<= 1) {
        for (int i = 0; i < 128; ++i) {
            const float x = v[i];
            const float peer = v[i ^ st];
            tmp[i] = (i & st) ? (peer - x) : (x + peer);
        }
        for (int i = 0; i < 128; ++i) v[i] = tmp[i];
    }
}

#if defined(__MUSACC__) || defined(__CUDACC__) || defined(__HIPCC__)

// ---------------------------------------------------------------------------
// Device-side 0-shfl / 0-ballot convergent SMEM primitives
// ---------------------------------------------------------------------------

// Vectorized 16-lane sum reduction from 16-byte aligned SMEM (staggered 2x float4 LDS -> <=8 VGPR, 0-ULP).
HERD_MUSA_RED_DEV float reduce16_sum_aligned_f4(const float* p16) {
    const float4* vp = reinterpret_cast<const float4*>(p16);
    float s0, s1, s2, s3;
    {
        const float4 v0 = vp[0];
        const float4 v2 = vp[2];
        s0 = v0.x + v2.x;
        s1 = v0.y + v2.y;
        s2 = v0.z + v2.z;
        s3 = v0.w + v2.w;
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    {
        const float4 v1 = vp[1];
        const float4 v3 = vp[3];
        s0 += (v1.x + v3.x);
        s1 += (v1.y + v3.y);
        s2 += (v1.z + v3.z);
        s3 += (v1.w + v3.w);
    }
    return (s0 + s2) + (s1 + s3);
}

// Vectorized 32-lane sum reduction from 16-byte aligned SMEM (8x float4 LDS, 0-ULP).
HERD_MUSA_RED_DEV float reduce32_sum_aligned_f4(const float* p32) {
    const float4* vp = reinterpret_cast<const float4*>(p32);
    const float4 a0 = vp[0], a1 = vp[1], a2 = vp[2], a3 = vp[3];
    const float4 b0 = vp[4], b1 = vp[5], b2 = vp[6], b3 = vp[7];
    const float u0 = (a0.x + b0.x) + (a2.x + b2.x);
    const float u1 = (a0.y + b0.y) + (a2.y + b2.y);
    const float u2 = (a0.z + b0.z) + (a2.z + b2.z);
    const float u3 = (a0.w + b0.w) + (a2.w + b2.w);
    const float u4 = (a1.x + b1.x) + (a3.x + b3.x);
    const float u5 = (a1.y + b1.y) + (a3.y + b3.y);
    const float u6 = (a1.z + b1.z) + (a3.z + b3.z);
    const float u7 = (a1.w + b1.w) + (a3.w + b3.w);
    return ((u0 + u4) + (u2 + u6)) + ((u1 + u5) + (u3 + u7));
}

// 4-lane sum reduction in SMEM (caller provides s_buf[blockDim.x], result valid on (tid&3)==0).
template <typename T>
HERD_MUSA_RED_DEV void reduce4_sum_smem(T& v, T* s_buf, int tid) {
    s_buf[tid] = v;
    __syncthreads();
    if ((tid & 3) == 0) {
        v = reduce4_sum_tree(s_buf + tid);
    }
}

// 256-thread block max in SMEM (0-ULP vs 32-lane shfl_xor + 8-warp tree).
HERD_MUSA_RED_DEV float block256_max_smem(float v, float* s256, float* sw8, int tid) {
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) {
        sw8[tid] = reduce32_max_tree(s256 + tid * 32);
    }
    __syncthreads();
    return fmaxf(fmaxf(fmaxf(sw8[0], sw8[1]), fmaxf(sw8[2], sw8[3])),
                 fmaxf(fmaxf(sw8[4], sw8[5]), fmaxf(sw8[6], sw8[7])));
}

// 256-thread block sum in SMEM (float or uint32_t, 0-ULP).
HERD_MUSA_RED_DEV float block256_sum_f_smem(float v, float* s256, float* sw8, int tid) {
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) {
        sw8[tid] = reduce32_sum_tree(s256 + tid * 32);
    }
    __syncthreads();
    return ((sw8[0] + sw8[1]) + (sw8[2] + sw8[3])) +
           ((sw8[4] + sw8[5]) + (sw8[6] + sw8[7]));
}

HERD_MUSA_RED_DEV uint32_t block256_sum_u32_smem(uint32_t v, uint32_t* s256, uint32_t* sw8, int tid) {
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) {
        sw8[tid] = reduce32_sum_u32_tree(s256 + tid * 32);
    }
    __syncthreads();
    return ((sw8[0] + sw8[1]) + (sw8[2] + sw8[3])) +
           ((sw8[4] + sw8[5]) + (sw8[6] + sw8[7]));
}

// 0-ballot, 0-atomic, 0-data-race 128-lane boolean OR across sub in {0,1} (256T CTA).
// bad256 must be 4-byte aligned (256 bytes); sw_bad8 has 8 uint32_t entries.
// All 256 threads must execute this function convergently.
HERD_MUSA_RED_DEV bool any_bad_128_smem(
    bool is_bad, uint8_t* bad256, uint32_t* sw_bad8, int sub, int lane, int tid) {
    bad256[tid] = is_bad ? uint8_t(1u) : uint8_t(0u);
    __syncthreads();
    if (lane < 4) {
        const uint32_t* b32 = reinterpret_cast<const uint32_t*>(bad256) + sub * 32 + lane * 8;
        uint32_t m = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) m |= b32[i];
        sw_bad8[sub * 4 + lane] = m;
    }
    __syncthreads();
    const uint32_t any_m = sw_bad8[sub * 4 + 0] | sw_bad8[sub * 4 + 1] |
                           sw_bad8[sub * 4 + 2] | sw_bad8[sub * 4 + 3];
    __syncthreads();
    return any_m != 0u;
}

// Convergent 0-shfl 128-point SMEM in-place WHT butterfly (stages 1..64, 0-ULP).
// Every __syncthreads() stays outside `if (active)`.
HERD_MUSA_RED_DEV float wht128_smem_inplace(float* sv128, float x, int lane, bool active = true) {
#pragma unroll
    for (int st = 1; st <= 64; st <<= 1) {
        if (active) sv128[lane] = x;
        __syncthreads();
        if (active) {
            const float peer = sv128[lane ^ st];
            x = (lane & st) ? (peer - x) : (x + peer);
        }
        if (st < 64) __syncthreads();
    }
    return x;
}

// Convergent 0-shfl 128-point ping-pong WHT for a 256-float vector (2x 128-dim groups)
// executed by 128 threads (tid in 0..127 handles element tid in group 0 and 128+tid in group 1).
// Caller populates buf[0][0..255] and executes __syncthreads() before calling.
// Returns {group0[tid], group1[tid]} after stage 64 (6 barriers total, 0 bank conflicts, 0-ULP).
HERD_MUSA_RED_DEV float2 wht128_smem_pingpong_2x128(float (*buf)[256], int tid) {
    const int lane = tid;
    // Stages 1, 2, 4, 8, 16, 32 alternate buf[0] <-> buf[1]; after stage 32 result is in buf[0].
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        const int st = 1 << s;
        const int src_i = s & 1;
        const int dst_i = src_i ^ 1;
        const int peer = lane ^ st;
        const float x0 = buf[src_i][lane];
        const float p0 = buf[src_i][peer];
        buf[dst_i][lane] = (lane & st) ? (p0 - x0) : (x0 + p0);
        const float x1 = buf[src_i][128 + lane];
        const float p1 = buf[src_i][128 + peer];
        buf[dst_i][128 + lane] = (lane & st) ? (p1 - x1) : (x1 + p1);
        __syncthreads();
    }
    const int peer64 = lane ^ 64;
    const float x0 = buf[0][lane];
    const float p0 = buf[0][peer64];
    const float r0 = (lane & 64) ? (p0 - x0) : (x0 + p0);
    const float x1 = buf[0][128 + lane];
    const float p1 = buf[0][128 + peer64];
    const float r1 = (lane & 64) ? (p1 - x1) : (x1 + p1);
    return make_float2(r0, r1);
}

#endif // device

#undef HERD_MUSA_RED_FN
#undef HERD_MUSA_NO_UNROLL
#ifdef HERD_MUSA_RED_DEV
#undef HERD_MUSA_RED_DEV
#endif

} // namespace herd::musa_reduce
