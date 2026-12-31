#include "qsa_fp16_musa.hpp"

#include <herd_gpu/runtime.hpp>
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#include "herd_musa_no_shfl.cuh"
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <herd/env.hpp>

namespace herd::qsa_fp16 {
namespace {

constexpr int kHeadDim = 256;
constexpr int kTileKeys = 16;
constexpr int kIdxDim = 128;
constexpr int kIdxRing = 32;

#if defined(__HIP_PLATFORM_AMD__)
#define FP16_SCAN_CTA_PER_MP 16
#else
#define FP16_SCAN_CTA_PER_MP 4
#endif

inline void fp16_check(const char* op) {
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "QSA-FP16: %s failed: %s\n", op, hipGetErrorString(err));
        std::abort();
    }
}

inline hipStream_t fp16_stream(void* stream) noexcept {
    return reinterpret_cast<hipStream_t>(stream);
}

#if defined(__HIP_PLATFORM_AMD__)
inline bool fp16_gqa_valid(int heads, int kv_heads) noexcept {
    return heads > 0 && kv_heads > 0 && (heads % kv_heads) == 0 &&
           (heads / kv_heads) >= 1 && (heads / kv_heads) <= 8;
}
#endif

template <typename Fn>
inline void fp16_dispatch_heads(int n_head, int n_kv, const char* op, Fn&& fn) {
    if (n_head == 16 && n_kv == 2) {
        fn(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
        return;
    }
    if (n_head == 8 && n_kv == 1) {
        fn(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
        return;
    }
    if (n_head == 6 && n_kv == 1) {
        fn(std::integral_constant<int, 6>{}, std::integral_constant<int, 1>{});
        return;
    }
    if (n_head == 4 && n_kv == 2) {
        fn(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        return;
    }
    std::fprintf(stderr, "QSA-FP16: %s unsupported head geometry (%d, %d)\n", op, n_head, n_kv);
    std::abort();
}

#if !defined(__HIP_PLATFORM_AMD__)
inline bool fp16_heads_is_half(int n_head, int n_kv, const char* op) {
    if (n_head == 16 && n_kv == 2) return false;
    if (n_head == 8 && n_kv == 1) return true;
    std::fprintf(stderr, "QSA-FP16: %s unsupported head geometry (%d, %d)\n", op, n_head, n_kv);
    std::abort();
}
#endif

static inline int fp16_split_step_env() {
    static const int step = herd::env_positive_int_clamped("HERD_MUSA_QSA_SPLIT_STEP", 0, 16, 4096);
    return step;
}

// ---------------------------------------------------------------------------
// Native SFU math & 0-shfl SMEM tree reducers (CF-06 / CF-07 / CF-08)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fp16_expf(float x) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::expf_fast(x);
#else
    return expf(x);
#endif
}

__device__ __forceinline__ float fp16_rsqrtf(float x) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::rsqrtf_fast(x);
#else
    return rsqrtf(x);
#endif
}

__device__ __forceinline__ float fp16_rcpf(float x) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::rcpf_fast(x);
#else
    return 1.0f / x;
#endif
}

__device__ __forceinline__ float fp16_sigmoidf(float x) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::sigmoidf_fast(x);
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float fp16_pow_pos_int(float base, int j) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::pow_pos_int_fast(base, j);
#else
    return (j == 0) ? 1.0f : ((base > 0.0f) ? powf(base, float(j)) : 0.0f);
#endif
}

__device__ __forceinline__ int fp16_float2int_rn(float x) {
#if defined(__MUSA_ARCH__) || defined(__CUDA_ARCH__)
    return __float2int_rn(x);
#else
    return int(rintf(x));
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ uint32_t fp16_hip_shfl_xor_u32(uint32_t u, int mask) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if (__builtin_constant_p(mask)) {
        if (mask == 1)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (1  << 10) | 0x1f));
        if (mask == 2)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (2  << 10) | 0x1f));
        if (mask == 4)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (4  << 10) | 0x1f));
        if (mask == 8)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (8  << 10) | 0x1f));
        if (mask == 16) return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (16 << 10) | 0x1f));
    }
#endif
    return __shfl_xor(u, mask, 32);
}

__device__ __forceinline__ float fp16_hip_shfl_xor_f32(float v, int mask) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if (__builtin_constant_p(mask)) {
        uint32_t u = 0u;
        __builtin_memcpy(&u, &v, sizeof(u));
        const uint32_t r = fp16_hip_shfl_xor_u32(u, mask);
        float out = 0.0f;
        __builtin_memcpy(&out, &r, sizeof(out));
        return out;
    }
#endif
    return __shfl_xor(v, mask, 32);
}

__device__ __forceinline__ float fp16_hip_wave32_sum(float v) {
    v += fp16_hip_shfl_xor_f32(v, 16);
    v += fp16_hip_shfl_xor_f32(v, 8);
    v += fp16_hip_shfl_xor_f32(v, 4);
    v += fp16_hip_shfl_xor_f32(v, 2);
    v += fp16_hip_shfl_xor_f32(v, 1);
    return v;
}

__device__ __forceinline__ float fp16_hip_wave32_max(float v) {
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 16));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 8));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 4));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 2));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 1));
    return v;
}

__device__ __forceinline__ uint32_t fp16_hip_wave32_sum_u32(uint32_t v) {
    v += fp16_hip_shfl_xor_u32(v, 16);
    v += fp16_hip_shfl_xor_u32(v, 8);
    v += fp16_hip_shfl_xor_u32(v, 4);
    v += fp16_hip_shfl_xor_u32(v, 2);
    v += fp16_hip_shfl_xor_u32(v, 1);
    return v;
}

__device__ __forceinline__ float fp16_hip_sub16_sum(float v) {
    v += fp16_hip_shfl_xor_f32(v, 8);
    v += fp16_hip_shfl_xor_f32(v, 4);
    v += fp16_hip_shfl_xor_f32(v, 2);
    v += fp16_hip_shfl_xor_f32(v, 1);
    return v;
}

__device__ __forceinline__ float fp16_hip_sub16_max(float v) {
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 8));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 4));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 2));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 1));
    return v;
}

__device__ __forceinline__ uint32_t fp16_hip_sub16_sum_u32(uint32_t v) {
    v += fp16_hip_shfl_xor_u32(v, 8);
    v += fp16_hip_shfl_xor_u32(v, 4);
    v += fp16_hip_shfl_xor_u32(v, 2);
    v += fp16_hip_shfl_xor_u32(v, 1);
    return v;
}
#endif

// Break cross-phase LICM of threadIdx.x-derived SMEM dword offsets on mp_21 so
// K-phase, softmax-phase, V-phase, and epilogue share one temporary VGPR pool.
__device__ __forceinline__ int fp16_fresh_tid() {
    int t = int(threadIdx.x);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(t));
#endif
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(t));
#endif
    return t;
}

#if !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float fp16_reduce32_sum(const float* p32) {
#if defined(__MUSA_BUILD__)
    return herd::musa_reduce::reduce32_sum_tree(p32);
#else
    auto g4 = [p32](int j) -> float {
        return (p32[j] + p32[j + 16]) + (p32[j + 8] + p32[j + 24]);
    };
    const float even = (g4(0) + g4(4)) + (g4(2) + g4(6));
    const float odd = (g4(1) + g4(5)) + (g4(3) + g4(7));
    return even + odd;
#endif
}

__device__ __forceinline__ float fp16_reduce32_max(const float* p32) {
#if defined(__MUSA_BUILD__)
    return herd::musa_reduce::reduce32_max_tree(p32);
#else
    float m = p32[0];
#pragma unroll 1
    for (int i = 1; i < 32; ++i) m = fmaxf(m, p32[i]);
    return m;
#endif
}

__device__ __forceinline__ uint32_t fp16_reduce32_sum_u32(const uint32_t* p32) {
#if defined(__MUSA_BUILD__)
    return herd::musa_reduce::reduce32_sum_u32_tree(p32);
#else
    uint32_t s = 0u;
#pragma unroll 1
    for (int i = 0; i < 32; ++i) s += p32[i];
    return s;
#endif
}

// Manually serialized 4 x float4 SMEM loads (no loop -> avoids mp_21 divergent
// constant-trip BR_ANYP0T without CONDLT_NP0 erratum inside `if (l16 == 0)`
// while keeping only 1 float4 + 1 accumulator live at a time).
__device__ __forceinline__ float fp16_reduce16_sum_f4(const float* p16) {
    const float4* vp = reinterpret_cast<const float4*>(p16);
    float s = 0.0f;
    {
        const float4 v = vp[0];
        s = (v.x + v.y) + (v.z + v.w);
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(s) :: "memory");
#endif
    {
        const float4 v = vp[1];
        s += (v.x + v.y) + (v.z + v.w);
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(s) :: "memory");
#endif
    {
        const float4 v = vp[2];
        s += (v.x + v.y) + (v.z + v.w);
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(s) :: "memory");
#endif
    {
        const float4 v = vp[3];
        s += (v.x + v.y) + (v.z + v.w);
    }
    return s;
}

template <int Stride>
__device__ __forceinline__ float fp16_reduce16_max_strided(const float* base, int count, float init_val) {
#if defined(__MUSA_BUILD__)
    return herd::musa_reduce::reduce16_max_strided<Stride>(base, count, init_val);
#else
    float m = init_val;
#pragma unroll 1
    for (int i = 0; i < count; ++i) m = fmaxf(m, base[i * Stride]);
    return m;
#endif
}

// Wave X41-A: Loop-free 16-tap sequential strided sum (0 loops -> avoids mp_21 divergent
// loop BR_ANYP0T erratum inside `if (tid < 8)`, strict 0-ULP sequential accumulation order).
template <int Stride>
__device__ __forceinline__ float fp16_reduce16_sum_strided(const float* base, int count) {
    float s = 0.0f;
    if (count > 0) s += base[0 * Stride];
    if (count > 1) s += base[1 * Stride];
    if (count > 2) s += base[2 * Stride];
    if (count > 3) s += base[3 * Stride];
    if (count > 4) s += base[4 * Stride];
    if (count > 5) s += base[5 * Stride];
    if (count > 6) s += base[6 * Stride];
    if (count > 7) s += base[7 * Stride];
    if (count > 8) s += base[8 * Stride];
    if (count > 9) s += base[9 * Stride];
    if (count > 10) s += base[10 * Stride];
    if (count > 11) s += base[11 * Stride];
    if (count > 12) s += base[12 * Stride];
    if (count > 13) s += base[13 * Stride];
    if (count > 14) s += base[14 * Stride];
    if (count > 15) s += base[15 * Stride];
    return s;
}
#endif

// ---------------------------------------------------------------------------
// 1. Unrotated FP16 QSA Prep Kernels (SMEM = 1,056 B <= 1,536 B, 0-shfl, unrotated)
// ---------------------------------------------------------------------------

struct Q4PrepFp16Smem {
    alignas(16) float sv[kHeadDim];  // 1,024 B
    float sw_r[8];                   //    32 B
};                                   // 1,056 B total

template <int MODE = 0, int N_HEAD = 16, int N_KV = 2>
__device__ __forceinline__ void q4_prep_fp16_body(
    Q4PrepFp16Smem& sm,
    const float* __restrict__ qg_row,
    const float* __restrict__ kraw_row,
    const float* __restrict__ vraw_row,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ q_out_row,
    uint16_t* __restrict__ k_fp16_base,
    uint16_t* __restrict__ v_fp16_base,
    const float* __restrict__ idx_kraw_row,
    const float* __restrict__ idx_kraw_cur,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ idx_raw_ring,
    float* __restrict__ idx_pool,
    int idx_block,
    int n_rot,
    float theta_scale,
    long long target_pos,
    long long p0_idx,
    long long turn_pos,
    float eps,
    const float* __restrict__ idx_qraw_row = nullptr,
    const float* __restrict__ idx_q_norm = nullptr,
    float* __restrict__ idx_q_out_row = nullptr,
    int idx_q_head = 0,
    const float* __restrict__ idx_kraw_prev = nullptr,
    long long p_prev = -1) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    if constexpr (MODE == 0 || MODE == 1) {
        if (blk < N_HEAD) {
            const int itid = (MODE == 1) ? fp16_fresh_tid() : tid;
            const float* xr = qg_row + size_t(blk) * 512u;
            const float xval = xr[itid];
#if defined(__HIP_PLATFORM_AMD__)
            const float wsum = fp16_hip_wave32_sum(xval * xval);
            if ((itid & 31) == 0) sm.sw_r[itid >> 5] = wsum;
            __syncthreads();
            const float ss = ((sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3])) +
                             ((sm.sw_r[4] + sm.sw_r[5]) + (sm.sw_r[6] + sm.sw_r[7]));
            const float scale = fp16_rsqrtf(ss * (1.0f / 256.0f) + eps);
            const float normed = q_norm ? (xval * scale * q_norm[itid]) : (xval * scale);
            sm.sv[itid] = normed;
            __syncthreads();
            const int half = n_rot >> 1;
            float* q_dst = q_out_row + size_t(blk) * 256u;
            if (itid >= n_rot) {
                q_dst[itid] = normed;
            } else if (itid < half) {
                const float theta = float(turn_pos) * fp16_pow_pos_int(theta_scale, itid);
                const float x0 = sm.sv[itid];
                const float x1 = sm.sv[itid + half];
                float s, c;
                sincosf(theta, &s, &c);
                q_dst[itid] = x0 * c - x1 * s;
                q_dst[itid + half] = x0 * s + x1 * c;
            }
#else
            sm.sv[itid] = xval * xval;
            __syncthreads();
            if ((itid & 31) == 0) {
                sm.sw_r[itid >> 5] = fp16_reduce32_sum(&sm.sv[itid]);
            }
            __syncthreads();
            const float ss = ((sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3])) +
                             ((sm.sw_r[4] + sm.sw_r[5]) + (sm.sw_r[6] + sm.sw_r[7]));
            const float scale = fp16_rsqrtf(ss * (1.0f / 256.0f) + eps);
            const int half = n_rot >> 1;
            float val;
            if (itid >= n_rot) {
                val = q_norm ? (xval * scale * q_norm[itid]) : (xval * scale);
            } else {
                const int j = (itid < half) ? itid : (itid - half);
                const float theta = float(turn_pos) * fp16_pow_pos_int(theta_scale, j);
                const float x0 = q_norm ? (xr[j] * scale * q_norm[j]) : (xr[j] * scale);
                const float x1 = q_norm ? (xr[j + half] * scale * q_norm[j + half]) : (xr[j + half] * scale);
                float s, c;
                sincosf(theta, &s, &c);
                val = (itid < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
            q_out_row[size_t(blk) * 256u + size_t(itid)] = val;
#endif
            return;
        }
    }

    if constexpr (MODE == 0 || MODE == 2) {
        if (blk >= N_HEAD && blk < kKvEnd) {
            const int itid = (MODE == 2) ? fp16_fresh_tid() : tid;
            if (target_pos < 0) HERD_GPU_TRAP();
            const bool is_v = (blk >= N_HEAD + N_KV);
            const int kvh = is_v ? (blk - N_HEAD - N_KV) : (blk - N_HEAD);
#if defined(__HIP_PLATFORM_AMD__)
            if (!is_v) {
                const float* xr = kraw_row + size_t(kvh) * 256u;
                const float xval = xr[itid];
                const float wsum = fp16_hip_wave32_sum(xval * xval);
                if ((itid & 31) == 0) sm.sw_r[itid >> 5] = wsum;
                __syncthreads();
                const float ss = ((sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3])) +
                                 ((sm.sw_r[4] + sm.sw_r[5]) + (sm.sw_r[6] + sm.sw_r[7]));
                const float scale = fp16_rsqrtf(ss * (1.0f / 256.0f) + eps);
                const float normed = k_norm ? (xval * scale * k_norm[itid]) : (xval * scale);
                sm.sv[itid] = normed;
                __syncthreads();
                const int half = n_rot >> 1;
                uint16_t* dst = k_fp16_base + (size_t(target_pos) * size_t(N_KV) + size_t(kvh)) * 256u;
                if (itid >= n_rot) {
                    dst[itid] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(normed)));
                } else if (itid < half) {
                    const float theta = float(turn_pos) * fp16_pow_pos_int(theta_scale, itid);
                    const float x0 = sm.sv[itid];
                    const float x1 = sm.sv[itid + half];
                    float s, c;
                    sincosf(theta, &s, &c);
                    dst[itid] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(x0 * c - x1 * s)));
                    dst[itid + half] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(x0 * s + x1 * c)));
                }
            } else {
                const float* vr = vraw_row + size_t(kvh) * 256u;
                uint16_t* dst = v_fp16_base + (size_t(target_pos) * size_t(N_KV) + size_t(kvh)) * 256u;
                if ((reinterpret_cast<size_t>(dst) & 3u) == 0u) {
                    if (itid < 128) {
                        const __half2 h2 = __floats2half2_rn(vr[size_t(itid) * 2u], vr[size_t(itid) * 2u + 1u]);
                        uint32_t packed = 0u;
                        __builtin_memcpy(&packed, &h2, sizeof(packed));
                        reinterpret_cast<uint32_t*>(dst)[itid] = packed;
                    }
                } else {
                    dst[itid] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(vr[itid])));
                }
            }
#else
            float val;
            if (!is_v) {
                const float* xr = kraw_row + size_t(kvh) * 256u;
                const float xval = xr[itid];
                sm.sv[itid] = xval * xval;
                __syncthreads();
                if ((itid & 31) == 0) {
                    sm.sw_r[itid >> 5] = fp16_reduce32_sum(&sm.sv[itid]);
                }
                __syncthreads();
                const float ss = ((sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3])) +
                                 ((sm.sw_r[4] + sm.sw_r[5]) + (sm.sw_r[6] + sm.sw_r[7]));
                const float scale = fp16_rsqrtf(ss * (1.0f / 256.0f) + eps);
                const int half = n_rot >> 1;
                if (itid >= n_rot) {
                    val = k_norm ? (xval * scale * k_norm[itid]) : (xval * scale);
                } else {
                    const int j = (itid < half) ? itid : (itid - half);
                    const float theta = float(turn_pos) * fp16_pow_pos_int(theta_scale, j);
                    const float x0 = k_norm ? (xr[j] * scale * k_norm[j]) : (xr[j] * scale);
                    const float x1 = k_norm ? (xr[j + half] * scale * k_norm[j + half]) : (xr[j + half] * scale);
                    float s, c;
                    sincosf(theta, &s, &c);
                    val = (itid < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
                }
            } else {
                val = vraw_row[size_t(kvh) * 256u + size_t(itid)];
            }
            uint16_t* dst = is_v ? v_fp16_base : k_fp16_base;
            dst[(size_t(target_pos) * size_t(N_KV) + size_t(kvh)) * 256u + size_t(itid)] =
                static_cast<uint16_t>(__half_as_ushort(__float2half_rn(val)));
#endif
            return;
        }
    }

    if constexpr (MODE == 0 || MODE == 3) {
        if (blk == kKvEnd && idx_kraw_row && idx_raw_ring && idx_pool && idx_block > 0) {
            const int itid = (MODE == 3) ? fp16_fresh_tid() : tid;
            if (target_pos < 0) HERD_GPU_TRAP();
            if (target_pos % idx_block == idx_block - 1) {
                float m = 0.0f;
                if (itid < kIdxDim) {
                    float sum = 0.0f;
#pragma unroll 1
                    for (int k = 0; k < idx_block; ++k) {
                        const long long pk = target_pos - (idx_block - 1 - k);
                        const float* src;
                        if (idx_kraw_prev != nullptr) {
                            src = (pk == target_pos) ? idx_kraw_row
                                : (pk == p_prev)     ? idx_kraw_prev
                                                     : (idx_raw_ring + size_t(pk & (kIdxRing - 1)) * kIdxDim);
                        } else {
                            src = (pk >= p0_idx)
                                ? (idx_kraw_cur + size_t(pk - p0_idx) * kIdxDim)
                                : (idx_raw_ring + size_t(pk & (kIdxRing - 1)) * kIdxDim);
                        }
                        sum += src[itid];
                    }
                    m = sum * (1.0f / float(idx_block));
                }
#if defined(__HIP_PLATFORM_AMD__)
                const float wsum = fp16_hip_wave32_sum((itid < kIdxDim) ? (m * m) : 0.0f);
                if ((itid & 31) == 0 && itid < kIdxDim) sm.sw_r[itid >> 5] = wsum;
                __syncthreads();
#else
                if (itid < kIdxDim) sm.sv[itid] = m * m;
                __syncthreads();
                if ((itid & 31) == 0 && itid < kIdxDim) {
                    sm.sw_r[itid >> 5] = fp16_reduce32_sum(&sm.sv[itid]);
                }
                __syncthreads();
#endif
                const float total_ss = (sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3]);
                if (itid < kIdxDim) {
                    const float inv = fp16_rsqrtf(total_ss * (1.0f / float(kIdxDim)) + eps);
                    const float kn = idx_k_norm ? idx_k_norm[itid] : 1.0f;
                    sm.sv[itid] = m * inv * kn;
                }
                __syncthreads();
                const long long b = target_pos / idx_block;
                float* dst_pool = idx_pool + size_t(b) * kIdxDim;
                const int half = n_rot >> 1;
                if (itid < half) {
                    const long long turn_first = turn_pos - (idx_block - 1);
                    const float theta = float(turn_first) * fp16_pow_pos_int(theta_scale, itid);
                    float s, c;
                    sincosf(theta, &s, &c);
                    const float x0 = sm.sv[itid], x1 = sm.sv[itid + half];
                    dst_pool[itid] = x0 * c - x1 * s;
                    dst_pool[itid + half] = x0 * s + x1 * c;
                } else if (itid >= n_rot && itid < kIdxDim) {
                    dst_pool[itid] = sm.sv[itid];
                }
            }
            if (itid < kIdxDim) {
                idx_raw_ring[size_t(target_pos & (kIdxRing - 1)) * kIdxDim + size_t(itid)] = idx_kraw_row[itid];
            }
            return;
        }
    }

    // Wave X7-B: Fused idx_q 4-head RMSNorm + RoPE (0-shfl, SFU rsqrtf + sincosf, +0 B SMEM, all barriers 256T convergent).
    if constexpr (MODE == 4) {
        if (idx_qraw_row && idx_q_out_row) {
            const int itid = fp16_fresh_tid();
            const float* xr = idx_qraw_row + size_t(idx_q_head) * kIdxDim;
            const float xval = (itid < kIdxDim) ? xr[itid] : 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
            const float wsum = fp16_hip_wave32_sum((itid < kIdxDim) ? (xval * xval) : 0.0f);
            if ((itid & 31) == 0 && itid < kIdxDim) sm.sw_r[itid >> 5] = wsum;
            __syncthreads();
#else
            sm.sv[itid] = xval * xval;
            __syncthreads();
            if ((itid & 31) == 0 && itid < kIdxDim) {
                sm.sw_r[itid >> 5] = fp16_reduce32_sum(&sm.sv[itid]);
            }
            __syncthreads();
#endif
            const float ss = (sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3]);
            const float scale = fp16_rsqrtf(ss * (1.0f / float(kIdxDim)) + eps);
            if (itid < kIdxDim) {
                const int rot_eff = (n_rot <= kIdxDim) ? n_rot : kIdxDim;
                const int half = rot_eff >> 1;
                float val;
                if (itid >= rot_eff) {
                    val = idx_q_norm ? (xval * scale * idx_q_norm[itid]) : (xval * scale);
                } else {
                    const int j = (itid < half) ? itid : (itid - half);
                    const float theta = float(turn_pos) * fp16_pow_pos_int(theta_scale, j);
                    const float x0 = idx_q_norm ? (xr[j] * scale * idx_q_norm[j]) : (xr[j] * scale);
                    const float x1 = idx_q_norm ? (xr[j + half] * scale * idx_q_norm[j + half]) : (xr[j + half] * scale);
                    float s, c;
                    sincosf(theta, &s, &c);
                    val = (itid < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
                }
                idx_q_out_row[size_t(idx_q_head) * kIdxDim + size_t(itid)] = val;
            }
        }
        return;
    }
}

#include "qsa_fp16_musa_part1.cuh"
#include "qsa_fp16_musa_part2.cuh"
#include "qsa_fp16_musa_part3.cuh"
#include "qsa_fp16_musa_part4.cuh"
}  // namespace herd::qsa_fp16
