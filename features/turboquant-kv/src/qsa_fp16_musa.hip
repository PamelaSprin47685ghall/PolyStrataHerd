#include "qsa_fp16_musa.hpp"
#include "qsa_sibling_tree.hpp"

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

inline bool fp16_gqa_valid(int heads, int kv_heads) noexcept {
    return heads > 0 && kv_heads > 0 && (heads % kv_heads) == 0 &&
           (heads / kv_heads) >= 1 && (heads / kv_heads) <= 8;
}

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
    static const int step = []() -> int {
        const char* v = nullptr;
#if defined(__HIP_PLATFORM_AMD__)
        v = std::getenv("HERD_ROCM_QSA_SPLIT_STEP");
        if (!v || !*v) v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
#else
        v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
#endif
        if (!v || !*v) return 0;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 0;
        if (parsed < 16) return 16;
        if (parsed > 4096) return 4096;
        return int(parsed);
    }();
    return step;
}

// Wave X32-C/X33-G: Fail-closed toggle enabling step-64 split-K for high-batch multi-seq QSA (seq_count >= 8, e.g. B=16).
// Physical wave boundary on mp_21 (128 CTA/wave, 2 kv_heads): seq_count<=7 fits in 1 wave at step-32 (2*9*7=126<=128),
// whereas seq_count>=8 spills into a 2nd tail wave (2*9*8=144>128 -> step-64 gives 80 CTA, 1 full wave).
// Default OFF (unset/""/"0" -> false; "1" -> true; invalid aborts): dual-S80 A/B (Wave X33-G) showed step-64 changes
// the split-K reduction tree and breaks strict 0-ULP token parity while step-32 is also faster end-to-end (321.2 vs 305.7 tok/s).
static inline bool fp16_seqs_step64_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_SEQS_STEP64");
        if (!v || !*v) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "QSA-FP16: invalid HERD_MUSA_QSA_SEQS_STEP64='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X35-A: Fail-closed opt-in toggle enabling 8-seq merged QSA scan+merge (count > 4, e.g. B=16 seqs.n=8).
// Default OFF (unset/""/"0" -> false; "1" -> true; invalid aborts): S80 mp_21 ELF measured SH=258/280
// (vs seqs4 SH=127/134), halving scalar-register occupancy (+0.09 ms on 5xQSA); retained fail-closed opt-in.
static inline bool fp16_seqs8_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_FP16_SEQS8");
        if (!v || !*v) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "QSA-FP16: invalid HERD_MUSA_QSA_FP16_SEQS8='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X41-A: Fail-closed opt-in toggle to launch 2-CTA/MP (__launch_bounds__(128, 2))
// ov_fp16_seqs4_scan_2cta_kernel for heterogeneous-batch A/B and residency fallback.
// Default OFF (unset/""/"0" -> false; "1" -> true; invalid aborts).
static bool qsa_fp16_scan_2cta_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_FP16_SCAN_2CTA");
        if (!v || !*v) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "QSA-FP16: invalid HERD_MUSA_QSA_FP16_SCAN_2CTA='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X63 D2-2: Fail-closed opt-in toggle to cap split-K count to 1 full mp_21 wave (128 CTAs)
// for dense rows=2/3/4 decode when step-32 spills <= 0.5 wave past 128 CTAs and per-split keys <= 64.
// Default OFF (unset/""/"0" -> false; "1" -> true; invalid aborts) to preserve strict 0-ULP parity
// against rows=1 until dual-S80 A/B confirms net speedup.
static inline bool fp16_wave_cap_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_FP16_WAVE_CAP");
        if (!v || !*v) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "QSA-FP16: invalid HERD_MUSA_QSA_FP16_WAVE_CAP='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}

// Wave X11-B: Fail-closed threshold for 1-CTA/Q-head 128T half2 0-Split-K + inline PerHead128 kernel.
// unset/""/"0" -> 0 (disabled); strict base-10 integer in [64, 2048] -> enabled up to max_room <= max_keys;
// any invalid value prints to stderr and calls std::abort().
static inline int fp16_direct1_max_env() {
    static const int max_keys = []() -> int {
        const char* env_name = "HERD_MUSA_QSA_FP16_DIRECT1_MAX";
        const char* v = nullptr;
#if defined(__HIP_PLATFORM_AMD__)
        v = std::getenv("HERD_ROCM_QSA_FP16_DIRECT1_MAX");
        if (v && *v) {
            env_name = "HERD_ROCM_QSA_FP16_DIRECT1_MAX";
        } else {
            v = std::getenv("HERD_MUSA_QSA_FP16_DIRECT1_MAX");
        }
#else
        v = std::getenv("HERD_MUSA_QSA_FP16_DIRECT1_MAX");
#endif
        if (!v || !*v) return 0;
        if (v[0] == '0' && v[1] == '\0') return 0;
        bool ok = (v[0] >= '1' && v[0] <= '9');
        long parsed = 0;
        if (ok) {
            for (const char* p = v; *p; ++p) {
                if (*p < '0' || *p > '9') {
                    ok = false;
                    break;
                }
                parsed = parsed * 10L + long(*p - '0');
                if (parsed > 2048L) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok && parsed >= 64 && parsed <= 2048) {
            return int(parsed);
        }
        std::fprintf(stderr,
                     "QSA-FP16: invalid %s='%s' (expected 0 or [64..2048])\n",
                     env_name, v);
        std::abort();
    }();
    return max_keys;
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

__device__ __forceinline__ float fp16_hip_sub8_max(float v) {
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 4));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 2));
    v = fmaxf(v, fp16_hip_shfl_xor_f32(v, 1));
    return v;
}

__device__ __forceinline__ uint32_t fp16_hip_sub8_sum_u32(uint32_t v) {
    v += fp16_hip_shfl_xor_u32(v, 4);
    v += fp16_hip_shfl_xor_u32(v, 2);
    v += fp16_hip_shfl_xor_u32(v, 1);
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

template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_fp16_musa_kernel(const float* __restrict__ qg,
                         const float* __restrict__ kraw,
                         const float* __restrict__ vraw,
                         const float* __restrict__ q_norm,
                         const float* __restrict__ k_norm,
                         float* __restrict__ q_out,
                         uint16_t* __restrict__ k_fp16,
                         uint16_t* __restrict__ v_fp16,
                         const float* __restrict__ idx_kraw,
                         const float* __restrict__ idx_k_norm,
                         float* __restrict__ idx_raw_ring,
                         float* __restrict__ idx_pool,
                         int idx_block,
                         int n_rot,
                         float theta_scale,
                         long long pos,
                         long long turn0,
                         float eps,
                         const long long* __restrict__ at,
                         const float* __restrict__ idx_qraw,
                         const float* __restrict__ idx_q_norm,
                         float* __restrict__ idx_q_out,
                         int idx_heads) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    __shared__ Q4PrepFp16Smem sm;
    const int blk = int(blockIdx.x);
    const long long p = at ? at[0] : pos;
    const long long trn = at ? at[1] : turn0;
    if (blk < N_HEAD) {
        q4_prep_fp16_body<1, N_HEAD, N_KV>(
            sm, qg, nullptr, nullptr, q_norm, nullptr, q_out, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    if (blk < kKvEnd) {
        q4_prep_fp16_body<2, N_HEAD, N_KV>(
            sm, nullptr, kraw, vraw, nullptr, k_norm, nullptr, k_fp16, v_fp16,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    if (has_idx_k && blk == kKvEnd) {
        q4_prep_fp16_body<3, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            idx_kraw, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool,
            idx_block, n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    const int idx_q_base = kKvEnd + (has_idx_k ? 1 : 0);
    if (idx_qraw && idx_q_out && blk >= idx_q_base && blk < idx_q_base + idx_heads) {
        q4_prep_fp16_body<4, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps,
            idx_qraw, idx_q_norm, idx_q_out, blk - idx_q_base);
    }
}

template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_fp16_window_musa_kernel(const float* __restrict__ qg,
                                const float* __restrict__ kraw,
                                const float* __restrict__ vraw,
                                const float* __restrict__ q_norm,
                                const float* __restrict__ k_norm,
                                float* __restrict__ q_out,
                                uint16_t* __restrict__ k_fp16,
                                uint16_t* __restrict__ v_fp16,
                                const float* __restrict__ idx_kraw,
                                const float* __restrict__ idx_k_norm,
                                float* __restrict__ idx_raw_ring,
                                float* __restrict__ idx_pool,
                                int idx_block,
                                int n_rot,
                                float theta_scale,
                                long long pos,
                                long long turn0,
                                int rows,
                                float eps,
                                const long long* __restrict__ at,
                                const float* __restrict__ idx_qraw,
                                const float* __restrict__ idx_q_norm,
                                float* __restrict__ idx_q_out,
                                int idx_heads,
                                int idx_q_last_only) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4PrepFp16Smem sm;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    // Wave X7-B: Disjoint early-return split <1>/<2>/<3>/<4> eliminates <0>+<3> live-range union.
    if (blk < N_HEAD) {
        const long long p = at ? at[2 * r] : (pos + r);
        const long long trn = at ? at[2 * r + 1] : (turn0 + r);
        q4_prep_fp16_body<1, N_HEAD, N_KV>(
            sm, qg + size_t(r) * kQgStride, nullptr, nullptr, q_norm, nullptr,
            q_out + size_t(r) * kQOutStride, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    if (blk < kKvEnd) {
        const long long p = at ? at[2 * r] : (pos + r);
        const long long trn = at ? at[2 * r + 1] : (turn0 + r);
        q4_prep_fp16_body<2, N_HEAD, N_KV>(
            sm, nullptr, kraw + size_t(r) * kKvStride, vraw + size_t(r) * kKvStride,
            nullptr, k_norm, nullptr, k_fp16, v_fp16,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    if (has_idx_k && blk == kKvEnd) {
        if (r != 0) return;
        // Wave X8-D: Park loop-carried scalar integers in idle sm.sv[128..143] (+0 B SMEM, 0 inttoptr)
        // via plain float element access to cut cross-sincosf VGPR live ranges (V=66 -> <=52 VGPR, 0 LMEM).
        auto u32_to_f = [](uint32_t u) -> float {
            float f;
            __builtin_memcpy(&f, &u, sizeof(float));
            return f;
        };
        auto f_to_u32 = [](float f) -> uint32_t {
            uint32_t u;
            __builtin_memcpy(&u, &f, sizeof(uint32_t));
            return u;
        };
        auto st_i64 = [&](int slot, long long v) {
            const uint64_t uv = static_cast<uint64_t>(v);
            sm.sv[128 + slot + 0] = u32_to_f(static_cast<uint32_t>(uv));
            sm.sv[128 + slot + 1] = u32_to_f(static_cast<uint32_t>(uv >> 32));
        };
        auto ld_i64 = [&](int slot) -> long long {
            const uint64_t lo = static_cast<uint64_t>(f_to_u32(sm.sv[128 + slot + 0]));
            const uint64_t hi = static_cast<uint64_t>(f_to_u32(sm.sv[128 + slot + 1]));
            return static_cast<long long>((hi << 32) | lo);
        };
        if (int(threadIdx.x) == 0) {
            st_i64(0, at ? at[0] : pos);
            st_i64(2, pos);
            st_i64(4, turn0);
            sm.sv[128 + 10] = u32_to_f(static_cast<uint32_t>(rows));
            sm.sv[128 + 11] = u32_to_f(static_cast<uint32_t>(idx_block));
            sm.sv[128 + 12] = u32_to_f(static_cast<uint32_t>(n_rot));
            sm.sv[128 + 13] = theta_scale;
            sm.sv[128 + 14] = eps;
        }
        __syncthreads();
#pragma unroll 1
        for (int t = 0; t < static_cast<int>(f_to_u32(sm.sv[128 + 10])); ++t) {
#if defined(__MUSA_ARCH__)
            asm volatile("" : "+R"(t) :: "memory");
#endif
            if (int(threadIdx.x) == 0) {
                st_i64(6, at ? at[2 * t] : (ld_i64(2) + t));
                st_i64(8, at ? at[2 * t + 1] : (ld_i64(4) + t));
            }
            __syncthreads();
            q4_prep_fp16_body<3, N_HEAD, N_KV>(
                sm,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr,
                idx_kraw + size_t(t) * kIdxDim, idx_kraw,
                idx_k_norm, idx_raw_ring, idx_pool,
                static_cast<int>(f_to_u32(sm.sv[128 + 11])),
                static_cast<int>(f_to_u32(sm.sv[128 + 12])),
                sm.sv[128 + 13],
                ld_i64(6), ld_i64(0), ld_i64(8),
                sm.sv[128 + 14]);
            if (t + 1 < static_cast<int>(f_to_u32(sm.sv[128 + 10]))) __syncthreads();
        }
        return;
    }
    const int idx_q_base = kKvEnd + (has_idx_k ? 1 : 0);
    if (idx_qraw && idx_q_out && blk >= idx_q_base && blk < idx_q_base + idx_heads) {
        if (idx_q_last_only && r != rows - 1) return;
        const long long p = at ? at[2 * r] : (pos + r);
        const long long trn = at ? at[2 * r + 1] : (turn0 + r);
        const size_t iq_stride = size_t(idx_heads) * kIdxDim;
        const float* iq_src = idx_qraw + size_t(r) * iq_stride;
        float* iq_dst = idx_q_last_only ? idx_q_out : (idx_q_out + size_t(r) * iq_stride);
        q4_prep_fp16_body<4, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps,
            iq_src, idx_q_norm, iq_dst, blk - idx_q_base);
    }
}

template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_fp16_sibling_tree_musa_kernel(const float* __restrict__ qg,
                                      const float* __restrict__ kraw,
                                      const float* __restrict__ vraw,
                                      const float* __restrict__ q_norm,
                                      const float* __restrict__ k_norm,
                                      float* __restrict__ q_out,
                                      uint16_t* __restrict__ k_fp16,
                                      uint16_t* __restrict__ v_fp16,
                                      const float* __restrict__ idx_kraw,
                                      const float* __restrict__ idx_k_norm,
                                      float* __restrict__ idx_raw_ring,
                                      float* __restrict__ idx_pool,
                                      int idx_block,
                                      int n_rot,
                                      float theta_scale,
                                      long long base_pos,
                                      long long base_turn,
                                      float eps,
                                      const long long* __restrict__ at,
                                      const float* __restrict__ idx_qraw,
                                      const float* __restrict__ idx_q_norm,
                                      float* __restrict__ idx_q_out,
                                      int idx_heads) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4PrepFp16Smem sm;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const long long base_slot = at ? at[0] : base_pos;
    const long long base_trn = at ? at[1] : base_turn;
    const long long p = base_slot + static_cast<long long>(r);
    const long long trn = (r == 0) ? base_trn : (base_trn + 1LL);
    if (blk < N_HEAD) {
        q4_prep_fp16_body<1, N_HEAD, N_KV>(
            sm, qg + size_t(r) * kQgStride, nullptr, nullptr, q_norm, nullptr,
            q_out + size_t(r) * kQOutStride, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    if (blk < kKvEnd) {
        q4_prep_fp16_body<2, N_HEAD, N_KV>(
            sm, nullptr, kraw + size_t(r) * kKvStride, vraw + size_t(r) * kKvStride,
            nullptr, k_norm, nullptr, k_fp16, v_fp16,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    if (has_idx_k && blk == kKvEnd) {
        if (r == 0) {
            q4_prep_fp16_body<3, N_HEAD, N_KV>(
                sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                idx_kraw, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool,
                idx_block, n_rot, theta_scale, base_slot, base_slot, base_trn, eps);
        } else if (idx_raw_ring && idx_block <= (kIdxRing - 4)) {
            const int itid = fp16_fresh_tid();
            if (itid < kIdxDim) {
                const long long dst_slot = base_slot + static_cast<long long>(r);
                idx_raw_ring[size_t(dst_slot & (kIdxRing - 1)) * kIdxDim + size_t(itid)] =
                    idx_kraw[size_t(r) * kIdxDim + size_t(itid)];
            }
        }
        return;
    }
    const int idx_q_base = kKvEnd + (has_idx_k ? 1 : 0);
    if (idx_qraw && idx_q_out && blk >= idx_q_base && blk < idx_q_base + idx_heads) {
        const size_t iq_stride = size_t(idx_heads) * kIdxDim;
        q4_prep_fp16_body<4, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps,
            idx_qraw + size_t(r) * iq_stride, idx_q_norm,
            idx_q_out + size_t(r) * iq_stride, blk - idx_q_base);
    }
}

template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_fp16_rows_host4_musa_kernel(const float* __restrict__ qg,
                                    const float* __restrict__ kraw,
                                    const float* __restrict__ vraw,
                                    const float* __restrict__ q_norm,
                                    const float* __restrict__ k_norm,
                                    float* __restrict__ q_out,
                                    uint16_t* kc0, uint16_t* vc0,
                                    uint16_t* kc1, uint16_t* vc1,
                                    uint16_t* kc2, uint16_t* vc2,
                                    uint16_t* kc3, uint16_t* vc3,
                                    const float* __restrict__ idx_kraw,
                                    const float* __restrict__ idx_k_norm,
                                    float* rr0, float* pl0, float* rr1, float* pl1,
                                    float* rr2, float* pl2, float* rr3, float* pl3,
                                    int idx_block,
                                    int n_rot,
                                    float theta_scale,
                                    float eps,
                                    const long long* __restrict__ at,
                                    const float* __restrict__ idx_qraw,
                                    const float* __restrict__ idx_q_norm,
                                    float* __restrict__ idx_q_out,
                                    int idx_heads) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4PrepFp16Smem sm;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    if (blk < N_HEAD) {
        q4_prep_fp16_body<1, N_HEAD, N_KV>(
            sm, qg + size_t(r) * kQgStride, nullptr, nullptr, q_norm, nullptr,
            q_out + size_t(r) * kQOutStride, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    if (blk < kKvEnd) {
        uint16_t* kc_r = kc0;
        uint16_t* vc_r = vc0;
        switch (r) {
            case 0: kc_r = kc0; vc_r = vc0; break;
            case 1: kc_r = kc1; vc_r = vc1; break;
            case 2: kc_r = kc2; vc_r = vc2; break;
            default: kc_r = kc3; vc_r = vc3; break;
        }
        q4_prep_fp16_body<2, N_HEAD, N_KV>(
            sm, nullptr, kraw + size_t(r) * kKvStride, vraw + size_t(r) * kKvStride,
            nullptr, k_norm, nullptr, kc_r, vc_r,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps);
        return;
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    if (has_idx_k && blk == kKvEnd) {
        auto pick_rr = [&](int idx) -> float* {
            switch (idx) {
                case 0: return rr0; case 1: return rr1; case 2: return rr2; default: return rr3;
            }
        };
        auto pick_pl = [&](int idx) -> float* {
            switch (idx) {
                case 0: return pl0; case 1: return pl1; case 2: return pl2; default: return pl3;
            }
        };
        float* ring = pick_rr(r);
        float* pool = pick_pl(r);
        int prev_idx = -1;
        if (ring != nullptr) {
            for (int j = r - 1; j >= 0; --j) {
                if (pick_rr(j) == ring) {
                    prev_idx = j;
                    break;
                }
            }
        }
        const long long p_prev = (prev_idx >= 0) ? at[2 * prev_idx] : -1LL;
        const float* idx_prev = (prev_idx >= 0) ? (idx_kraw + size_t(prev_idx) * kIdxDim) : nullptr;
        q4_prep_fp16_body<3, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            idx_kraw + size_t(r) * kIdxDim, idx_kraw + size_t(r) * kIdxDim, idx_k_norm, ring, pool,
            idx_block, n_rot, theta_scale, p, p, trn, eps,
            nullptr, nullptr, nullptr, 0, idx_prev, p_prev);
        return;
    }
    const int idx_q_base = kKvEnd + (has_idx_k ? 1 : 0);
    if (idx_qraw && idx_q_out && blk >= idx_q_base && blk < idx_q_base + idx_heads) {
        const size_t iq_stride = size_t(idx_heads) * kIdxDim;
        q4_prep_fp16_body<4, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps,
            idx_qraw + size_t(r) * iq_stride, idx_q_norm,
            idx_q_out + size_t(r) * iq_stride, blk - idx_q_base);
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct Q4PrepFp16Rows16Args {
    const float* qg;
    const float* kraw;
    const float* vraw;
    const float* q_norm;
    const float* k_norm;
    float* q_out;
    const float* idx_kraw;
    const float* idx_k_norm;
    const long long* at;
    const float* idx_qraw;
    const float* idx_q_norm;
    float* idx_q_out;
    uint16_t* kc[16];
    uint16_t* vc[16];
    float* rr[16];
    float* pl[16];
    int idx_block;
    int n_rot;
    float theta_scale;
    float eps;
    int idx_heads;
    int rows;
};
static_assert(sizeof(Q4PrepFp16Rows16Args) <= 1024u, "Q4PrepFp16Rows16Args must stay <= 1024 B");

template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_fp16_rows_host16_hip_kernel(Q4PrepFp16Rows16Args args) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4PrepFp16Smem sm;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    if (r >= args.rows) return;
    const long long p = args.at[2 * r];
    const long long trn = args.at[2 * r + 1];
    if (blk < N_HEAD) {
        q4_prep_fp16_body<1, N_HEAD, N_KV>(
            sm, args.qg + size_t(r) * kQgStride, nullptr, nullptr, args.q_norm, nullptr,
            args.q_out + size_t(r) * kQOutStride, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            args.n_rot, args.theta_scale, p, p, trn, args.eps);
        return;
    }
    if (blk < kKvEnd) {
        uint16_t* kc_r = args.kc[r];
        uint16_t* vc_r = args.vc[r];
        q4_prep_fp16_body<2, N_HEAD, N_KV>(
            sm, nullptr, args.kraw + size_t(r) * kKvStride, args.vraw + size_t(r) * kKvStride,
            nullptr, args.k_norm, nullptr, kc_r, vc_r,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            args.n_rot, args.theta_scale, p, p, trn, args.eps);
        return;
    }
    const bool has_idx_k = (args.idx_kraw && args.idx_block > 0);
    if (has_idx_k && blk == kKvEnd) {
        float* ring = args.rr[r];
        float* pool = args.pl[r];
        int prev_idx = -1;
        if (ring != nullptr) {
            for (int j = r - 1; j >= 0; --j) {
                if (args.rr[j] == ring) {
                    prev_idx = j;
                    break;
                }
            }
        }
        const long long p_prev = (prev_idx >= 0) ? args.at[2 * prev_idx] : -1LL;
        const float* idx_prev = (prev_idx >= 0) ? (args.idx_kraw + size_t(prev_idx) * kIdxDim) : nullptr;
        q4_prep_fp16_body<3, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            args.idx_kraw + size_t(r) * kIdxDim, args.idx_kraw + size_t(r) * kIdxDim,
            args.idx_k_norm, ring, pool, args.idx_block,
            args.n_rot, args.theta_scale, p, p, trn, args.eps,
            nullptr, nullptr, nullptr, 0, idx_prev, p_prev);
        return;
    }
    const int idx_q_base = kKvEnd + (has_idx_k ? 1 : 0);
    if (args.idx_qraw && args.idx_q_out && blk >= idx_q_base && blk < idx_q_base + args.idx_heads) {
        const size_t iq_stride = size_t(args.idx_heads) * kIdxDim;
        q4_prep_fp16_body<4, N_HEAD, N_KV>(
            sm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            args.n_rot, args.theta_scale, p, p, trn, args.eps,
            args.idx_qraw + size_t(r) * iq_stride, args.idx_q_norm,
            args.idx_q_out + size_t(r) * iq_stride, blk - idx_q_base);
    }
}
#endif

// ---------------------------------------------------------------------------
// 2. Unrotated FP32 -> FP16 KV Plane Store Kernels (0 SMEM, 0-shfl, 0-LMEM)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
store_fp16_musa_kernel(const float* __restrict__ k_in,
                       const float* __restrict__ v_in,
                       uint16_t* __restrict__ k_fp16,
                       uint16_t* __restrict__ v_fp16,
                       int width,
                       long long pos,
                       const long long* __restrict__ at) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < width) {
        const int r = int(blockIdx.y);
        const long long dst_pos = at ? at[2 * r] : (pos + r);
        if (dst_pos < 0) HERD_GPU_TRAP();
        const size_t src_off = size_t(r) * size_t(width) + size_t(idx);
        const size_t dst_off = size_t(dst_pos) * size_t(width) + size_t(idx);
        k_fp16[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(k_in[src_off])));
        v_fp16[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v_in[src_off])));
    }
#if defined(__MUSA_ARCH__)
    // Wave X83: Emit .has_barrier=true in ELF note so mp_21 avoids ~29 us 0->1 barrier-mode flush into next kernel.
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}

__global__ void __launch_bounds__(256, 4)
store_fp16_sibling_tree_musa_kernel(const float* __restrict__ k_in,
                                    const float* __restrict__ v_in,
                                    uint16_t* __restrict__ k_fp16,
                                    uint16_t* __restrict__ v_fp16,
                                    int width,
                                    long long base_pos,
                                    const long long* __restrict__ at,
                                    const long long* __restrict__ kv_slots) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < width) {
        const int r = int(blockIdx.y);
        const long long base_slot = at ? at[0] : base_pos;
        const long long dst_pos = kv_slots ? kv_slots[r] : (base_slot + static_cast<long long>(r));
        if (dst_pos < 0) HERD_GPU_TRAP();
        const size_t src_off = size_t(r) * size_t(width) + size_t(idx);
        const size_t dst_off = size_t(dst_pos) * size_t(width) + size_t(idx);
        k_fp16[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(k_in[src_off])));
        v_fp16[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v_in[src_off])));
    }
#if defined(__MUSA_ARCH__)
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}

__global__ void __launch_bounds__(256, 4)
compact_kv_fp16_sibling_tree_musa_kernel(Fp16SiblingCompactArgs args,
                                         int width,
                                         long long base_pos,
                                         long long dst_turn,
                                         int hit_branch,
                                         int n_rot,
                                         float theta_scale,
                                         float eps) {
    __shared__ float sm_sv[kIdxDim];
    __shared__ float sm_sw[4];

    const int lay = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (lay < args.n_layers) {
        const long long src_pos = base_pos + static_cast<long long>(hit_branch);
        const long long dst_pos = base_pos + 1LL;
        if (hit_branch >= 2) {
            uint16_t* const k_base = args.k_fp16[lay];
            uint16_t* const v_base = args.v_fp16[lay];
            if (k_base && v_base) {
#pragma unroll 1
                for (int i = tid; i < width; i += 256) {
                    const size_t src_off = size_t(src_pos) * size_t(width) + size_t(i);
                    const size_t dst_off = size_t(dst_pos) * size_t(width) + size_t(i);
                    k_base[dst_off] = k_base[src_off];
                    v_base[dst_off] = v_base[src_off];
                }
            }
        }

        const int idx_block = args.idx_block[lay];
        float* const idx_raw_ring = args.idx_raw_ring[lay];
        float* const idx_pool = args.idx_pool[lay];
        if (hit_branch >= 2 && idx_block > 0 && idx_raw_ring != nullptr && tid < kIdxDim) {
            const size_t src_ring = size_t(src_pos & (kIdxRing - 1)) * kIdxDim + size_t(tid);
            const size_t dst_ring = size_t(dst_pos & (kIdxRing - 1)) * kIdxDim + size_t(tid);
            idx_raw_ring[dst_ring] = idx_raw_ring[src_ring];
        }
        __syncthreads();

        if (idx_block > 0 && idx_raw_ring != nullptr && idx_pool != nullptr &&
            (dst_pos % idx_block == idx_block - 1)) {
            float m = 0.0f;
            if (tid < kIdxDim) {
                float sum = 0.0f;
#pragma unroll 1
                for (int k = 0; k < idx_block; ++k) {
                    const long long pk = dst_pos - static_cast<long long>(idx_block - 1 - k);
                    sum += idx_raw_ring[size_t(pk & (kIdxRing - 1)) * kIdxDim + size_t(tid)];
                }
                m = sum * (1.0f / float(idx_block));
                sm_sv[tid] = m * m;
            }
            __syncthreads();
#if defined(__HIP_PLATFORM_AMD__)
            const float wsum = fp16_hip_wave32_sum(m * m);
            if ((tid & 31) == 0 && tid < kIdxDim) {
                sm_sw[tid >> 5] = wsum;
            }
#else
            if ((tid & 31) == 0 && tid < kIdxDim) {
                sm_sw[tid >> 5] = fp16_reduce32_sum(&sm_sv[tid]);
            }
#endif
            __syncthreads();
            const float total_ss = (sm_sw[0] + sm_sw[1]) + (sm_sw[2] + sm_sw[3]);
            if (tid < kIdxDim) {
                const float inv = fp16_rsqrtf(total_ss * (1.0f / float(kIdxDim)) + eps);
                const float* const kn_ptr = args.idx_k_norm[lay];
                const float kn = kn_ptr ? kn_ptr[tid] : 1.0f;
                sm_sv[tid] = m * inv * kn;
            }
            __syncthreads();
            const long long blk_id = dst_pos / idx_block;
            float* const dst_pool = idx_pool + size_t(blk_id) * kIdxDim;
            const int half = n_rot >> 1;
            if (tid < half) {
                const long long turn_first = dst_turn - static_cast<long long>(idx_block - 1);
                const float theta = float(turn_first) * fp16_pow_pos_int(theta_scale, tid);
                float s, c;
                sincosf(theta, &s, &c);
                const float x0 = sm_sv[tid];
                const float x1 = sm_sv[tid + half];
                dst_pool[tid] = x0 * c - x1 * s;
                dst_pool[tid + half] = x0 * s + x1 * c;
            } else if (tid >= n_rot && tid < kIdxDim) {
                dst_pool[tid] = sm_sv[tid];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
store_fp16_rows4_musa_kernel(const float* __restrict__ k_in,
                             const float* __restrict__ v_in,
                             uint16_t* kc0, uint16_t* vc0,
                             uint16_t* kc1, uint16_t* vc1,
                             uint16_t* kc2, uint16_t* vc2,
                             uint16_t* kc3, uint16_t* vc3,
                             int width,
                             const long long* __restrict__ at) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < width) {
        const int r = int(blockIdx.y);
        uint16_t* kd = kc0;
        uint16_t* vd = vc0;
        switch (r) {
            case 0: kd = kc0; vd = vc0; break;
            case 1: kd = kc1; vd = vc1; break;
            case 2: kd = kc2; vd = vc2; break;
            default: kd = kc3; vd = vc3; break;
        }
        const long long dst_pos = at[2 * r];
        if (dst_pos < 0) HERD_GPU_TRAP();
        const size_t src_off = size_t(r) * size_t(width) + size_t(idx);
        const size_t dst_off = size_t(dst_pos) * size_t(width) + size_t(idx);
        kd[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(k_in[src_off])));
        vd[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v_in[src_off])));
    }
#if defined(__MUSA_ARCH__)
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct StoreFp16Rows16Args {
    const float* k_in;
    const float* v_in;
    const long long* at;
    uint16_t* kc[16];
    uint16_t* vc[16];
    int width;
    int rows;
};
static_assert(sizeof(StoreFp16Rows16Args) <= 512u, "StoreFp16Rows16Args must stay <= 512 B");

__global__ void __launch_bounds__(256, 4)
store_fp16_rows16_hip_kernel(StoreFp16Rows16Args args) {
    // Precondition enforced by store_fp16_rows_musa: even width and 4B-aligned kc/vc (0 global_store_short).
    const int idx2 = (int(blockIdx.x) * 256 + int(threadIdx.x)) * 2;
    if (idx2 + 1 >= args.width) return;
    const int r = int(blockIdx.y);
    if (r >= args.rows) return;
    uint16_t* kd = args.kc[r];
    uint16_t* vd = args.vc[r];
    const long long dst_pos = args.at[2 * r];
    if (dst_pos < 0) HERD_GPU_TRAP();
    const size_t src_off = size_t(r) * size_t(args.width) + size_t(idx2);
    const size_t dst_off2 = (size_t(dst_pos) * size_t(args.width) + size_t(idx2)) >> 1;
    const __half2 kh2 = __floats2half2_rn(args.k_in[src_off + 0u], args.k_in[src_off + 1u]);
    const __half2 vh2 = __floats2half2_rn(args.v_in[src_off + 0u], args.v_in[src_off + 1u]);
    uint32_t kpack = 0u, vpack = 0u;
    __builtin_memcpy(&kpack, &kh2, sizeof(kpack));
    __builtin_memcpy(&vpack, &vh2, sizeof(vpack));
    reinterpret_cast<uint32_t*>(kd)[dst_off2] = kpack;
    reinterpret_cast<uint32_t*>(vd)[dst_off2] = vpack;
}
#endif

// ---------------------------------------------------------------------------
// 3. 4-Cluster 0-shfl Unrotated FP16 FlashDecoding Scan + Merge + PerHead128
// ---------------------------------------------------------------------------

struct Fp16ScanSmem {
    union {
        struct {
#if defined(__HIP_PLATFORM_AMD__)
            alignas(16) uint4 kbuf[8][32];  // 4,096 B (8 rows x 256 FP16, 2x MLP)
#else
            alignas(16) uint4 kbuf[4][32];  // 2,048 B (4 rows x 256 FP16)
#endif
        } k_load;
        struct {
            alignas(16) float red[4][128];  // 2,048 B (4 rows x 128 threads)
        } k_phase;
        struct {
#if defined(__HIP_PLATFORM_AMD__)
            alignas(16) uint4 vbuf[8][32];  // 4,096 B (8 rows x 256 FP16, 2x MLP)
#else
            alignas(16) uint4 vbuf[4][32];  // 2,048 B (4 rows x 256 FP16)
#endif
        } v_phase;
    } stage;                                // 4,096 B (HIP) / 2,048 B (MUSA)
    alignas(16) float weights[kTileKeys][8]; //  512 B
    float2 s_ts[8];                         //    64 B (x=top, y=sum)
    float shrink[8];                        //    32 B
    int32_t s_ids[kTileKeys];               //    64 B
#if !defined(__HIP_PLATFORM_AMD__)
    // Scalar-only args (NEVER stash global pointers via uint64_t/inttoptr in SMEM:
    // mcc 4.3.0 loses addrspace(1) and emits 3-way generic-ptr branches + scalar LD_B32).
    struct {
        int kv_heads;
        int heads;
        int kh;
        int stride;
        int split;
        int ph128_total_rows;
        int ph128_row_idx;
        float scale;
    } s_args;                               //    32 B
#endif
};
#if defined(__HIP_PLATFORM_AMD__)
static_assert(sizeof(Fp16ScanSmem) <= 5120u, "Fp16ScanSmem must stay <= 5,120 B on HIP for 8 CTAs/CU");
#else
static_assert(sizeof(Fp16ScanSmem) <= 2960u, "Fp16ScanSmem must stay <= 2,960 B for mp_21 4-Cluster");
#endif

__device__ __forceinline__ float2 fp16_unpack_h2(uint32_t w) {
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
}

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float fp16_dot16_split(float4 q0, float4 q1, float4 q2, float4 q3,
                                                  const uint4* kv_row, int l16) {
    float s = 0.0f;
    {
        const uint4 vlo = kv_row[l16];
        const float2 a = fp16_unpack_h2(vlo.x);
        s = fmaf(q0.x, a.x, s); s = fmaf(q0.y, a.y, s);
        const float2 b = fp16_unpack_h2(vlo.y);
        s = fmaf(q0.z, b.x, s); s = fmaf(q0.w, b.y, s);
        const float2 c = fp16_unpack_h2(vlo.z);
        s = fmaf(q1.x, c.x, s); s = fmaf(q1.y, c.y, s);
        const float2 d = fp16_unpack_h2(vlo.w);
        s = fmaf(q1.z, d.x, s); s = fmaf(q1.w, d.y, s);
    }
    {
        const uint4 vhi = kv_row[l16 + 16];
        const float2 a = fp16_unpack_h2(vhi.x);
        s = fmaf(q2.x, a.x, s); s = fmaf(q2.y, a.y, s);
        const float2 b = fp16_unpack_h2(vhi.y);
        s = fmaf(q2.z, b.x, s); s = fmaf(q2.w, b.y, s);
        const float2 c = fp16_unpack_h2(vhi.z);
        s = fmaf(q3.x, c.x, s); s = fmaf(q3.y, c.y, s);
        const float2 d = fp16_unpack_h2(vhi.w);
        s = fmaf(q3.z, d.x, s); s = fmaf(q3.w, d.y, s);
    }
    return s;
}

__device__ __forceinline__ void fp16_fma16_split(float4& a0, float4& a1, float4& a2, float4& a3,
                                                 float w, const uint4* kv_row, int l16) {
    {
        const uint4 vlo = kv_row[l16];
        const float2 p = fp16_unpack_h2(vlo.x);
        a0.x = fmaf(w, p.x, a0.x); a0.y = fmaf(w, p.y, a0.y);
        const float2 q = fp16_unpack_h2(vlo.y);
        a0.z = fmaf(w, q.x, a0.z); a0.w = fmaf(w, q.y, a0.w);
        const float2 r = fp16_unpack_h2(vlo.z);
        a1.x = fmaf(w, r.x, a1.x); a1.y = fmaf(w, r.y, a1.y);
        const float2 t = fp16_unpack_h2(vlo.w);
        a1.z = fmaf(w, t.x, a1.z); a1.w = fmaf(w, t.y, a1.w);
    }
    {
        const uint4 vhi = kv_row[l16 + 16];
        const float2 p = fp16_unpack_h2(vhi.x);
        a2.x = fmaf(w, p.x, a2.x); a2.y = fmaf(w, p.y, a2.y);
        const float2 q = fp16_unpack_h2(vhi.y);
        a2.z = fmaf(w, q.x, a2.z); a2.w = fmaf(w, q.y, a2.w);
        const float2 r = fp16_unpack_h2(vhi.z);
        a3.x = fmaf(w, r.x, a3.x); a3.y = fmaf(w, r.y, a3.y);
        const float2 t = fp16_unpack_h2(vhi.w);
        a3.z = fmaf(w, t.x, a3.z); a3.w = fmaf(w, t.y, a3.w);
    }
}
#else
// Note (mp_21 mcc 4.3.0 erratum): NEVER put two "+R" tied operands in one
// inline asm statement (triggers hardware hang on mp_21). Keep one "+R" per asm.
__device__ __forceinline__ float fp16_dot16_ptr(float4 q0, float4 q1, float4 q2, float4 q3,
                                                const uint4* kv2) {
    float s = 0.0f;
    {
        const uint4 vlo = kv2[0];
        const float2 a = fp16_unpack_h2(vlo.x);
        s = fmaf(q0.x, a.x, s); s = fmaf(q0.y, a.y, s);
        const float2 b = fp16_unpack_h2(vlo.y);
        s = fmaf(q0.z, b.x, s); s = fmaf(q0.w, b.y, s);
        const float2 c = fp16_unpack_h2(vlo.z);
        s = fmaf(q1.x, c.x, s); s = fmaf(q1.y, c.y, s);
        const float2 d = fp16_unpack_h2(vlo.w);
        s = fmaf(q1.z, d.x, s); s = fmaf(q1.w, d.y, s);
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(s) :: "memory");
#endif
    {
        const uint4 vhi = kv2[1];
        const float2 a = fp16_unpack_h2(vhi.x);
        s = fmaf(q2.x, a.x, s); s = fmaf(q2.y, a.y, s);
        const float2 b = fp16_unpack_h2(vhi.y);
        s = fmaf(q2.z, b.x, s); s = fmaf(q2.w, b.y, s);
        const float2 c = fp16_unpack_h2(vhi.z);
        s = fmaf(q3.x, c.x, s); s = fmaf(q3.y, c.y, s);
        const float2 d = fp16_unpack_h2(vhi.w);
        s = fmaf(q3.z, d.x, s); s = fmaf(q3.w, d.y, s);
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(s) :: "memory");
#endif
    return s;
}

__device__ __forceinline__ void fp16_fma16_ptr(float4& a0, float4& a1, float4& a2, float4& a3,
                                               float w, const uint4* kv2) {
    {
        const uint4 vlo = kv2[0];
        const float2 p = fp16_unpack_h2(vlo.x);
        a0.x = fmaf(w, p.x, a0.x); a0.y = fmaf(w, p.y, a0.y);
        const float2 q = fp16_unpack_h2(vlo.y);
        a0.z = fmaf(w, q.x, a0.z); a0.w = fmaf(w, q.y, a0.w);
        const float2 r = fp16_unpack_h2(vlo.z);
        a1.x = fmaf(w, r.x, a1.x); a1.y = fmaf(w, r.y, a1.y);
        const float2 t = fp16_unpack_h2(vlo.w);
        a1.z = fmaf(w, t.x, a1.z); a1.w = fmaf(w, t.y, a1.w);
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
    {
        const uint4 vhi = kv2[1];
        const float2 p = fp16_unpack_h2(vhi.x);
        a2.x = fmaf(w, p.x, a2.x); a2.y = fmaf(w, p.y, a2.y);
        const float2 q = fp16_unpack_h2(vhi.y);
        a2.z = fmaf(w, q.x, a2.z); a2.w = fmaf(w, q.y, a2.w);
        const float2 r = fp16_unpack_h2(vhi.z);
        a3.x = fmaf(w, r.x, a3.x); a3.y = fmaf(w, r.y, a3.y);
        const float2 t = fp16_unpack_h2(vhi.w);
        a3.z = fmaf(w, t.x, a3.z); a3.w = fmaf(w, t.y, a3.w);
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" ::: "memory");
#endif
}
#endif

__device__ __forceinline__ uint32_t fp16_pack4_u8(float4 v, float inv, bool nz, uint32_t& lsum) {
    if (!nz) {
        lsum += 4u * 128u;
        return 0x80808080u;
    }
    auto q1 = [&](float x) -> uint32_t {
        int q = fp16_float2int_rn(x * inv);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        const uint32_t u = uint32_t(q + 128);
        lsum += u;
        return u;
    };
    const uint32_t b0 = q1(v.x);
    const uint32_t b1 = q1(v.y);
    const uint32_t b2 = q1(v.z);
    const uint32_t b3 = q1(v.w);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

template <bool Selected, bool DirectSplit1, bool SiblingTree = false>
__device__ __forceinline__ void ov_fp16_scan_core(
    Fp16ScanSmem& sm,
    const float* __restrict__ q_row,
    const uint16_t* __restrict__ kc,
    const uint16_t* __restrict__ vc,
    float* __restrict__ rec,
    float* __restrict__ out_row,
    int heads,
    int kv_heads,
    int kh,
    int split,
    int splits,
    int stride,
    int n_keys,
    float scale,
    const int32_t* __restrict__ sel_ids,
    const float* __restrict__ qg_gate_base,
    void* __restrict__ ph128_out,
    int ph128_total_rows,
    int ph128_row_idx,
    int sibling_base_slot = -1,
    int sibling_self_slot = -1) {
#if !defined(__HIP_PLATFORM_AMD__)
    {
        const int tid0 = int(threadIdx.x);
        if (tid0 == 0) {
            sm.s_args.kv_heads = kv_heads;
            sm.s_args.heads = heads;
            sm.s_args.kh = kh;
            sm.s_args.stride = stride;
            sm.s_args.split = split;
            sm.s_args.ph128_total_rows = ph128_total_rows;
            sm.s_args.ph128_row_idx = ph128_row_idx;
            sm.s_args.scale = scale;
        }
        if (tid0 < 8) {
            sm.s_ts[tid0] = make_float2(-INFINITY, 0.0f);
            sm.shrink[tid0] = 0.0f;
        }
    }

    const int gqa0 = heads / kv_heads;
    const int hh0 = int(threadIdx.x) >> 4;
    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (hh0 < gqa0) {
        const float4* qp = reinterpret_cast<const float4*>(
            q_row + size_t(kh * gqa0 + hh0) * 256u + size_t((int(threadIdx.x) & 15) * 16));
        q0 = qp[0];
        q1 = qp[1];
        q2 = qp[2];
        q3 = qp[3];
    }

    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int clamped_keys = (n_keys > 0) ? n_keys : 0;
    const int chunk = (clamped_keys > 0) ? ((clamped_keys + splits - 1) / splits) : 0;
    const int beg = split * chunk;
    const int end = (beg < clamped_keys) ? min(clamped_keys, beg + chunk) : beg;

    __syncthreads();

#pragma unroll 1
    for (int t0 = beg; t0 < end; t0 += kTileKeys) {
        const int n_tile = min(kTileKeys, end - t0);
        {
            const int tid = fp16_fresh_tid();
            if (tid < kTileKeys) {
                if (tid < n_tile) {
                    if constexpr (Selected) {
                        const int32_t kid = sel_ids[t0 + tid];
                        if constexpr (SiblingTree) {
                            sm.s_ids[tid] = (kid >= 0 && (kid <= sibling_base_slot || kid == sibling_self_slot)) ? kid : -1;
                        } else {
                            sm.s_ids[tid] = (kid >= 0) ? kid : -1;
                        }
                    } else if constexpr (SiblingTree) {
                        const int32_t kid = t0 + tid;
                        sm.s_ids[tid] = (kid <= sibling_base_slot || kid == sibling_self_slot) ? kid : -1;
                    } else {
                        sm.s_ids[tid] = t0 + tid;
                    }
                } else {
                    sm.s_ids[tid] = -1;
                }
            }
        }
        __syncthreads();

        // K phase: 4 keys/step, 128 threads x LDG.128 full coalescing + 32T full-warp parallel reduce.
        {
            const int n_quads = (n_tile + 3) >> 2;
#pragma unroll 1
            for (int q = 0; q < n_quads; ++q) {
                {
                    const int ltid = fp16_fresh_tid();
                    const int kslot = ltid >> 5;
                    const int k_pos = 4 * q + kslot;
                    const int32_t kid = (k_pos < n_tile) ? sm.s_ids[k_pos] : -1;
                    if (kid >= 0) {
                        const uint4* krow = reinterpret_cast<const uint4*>(
                            kc + (size_t(kid) * size_t(sm.s_args.kv_heads) + size_t(sm.s_args.kh)) * 256u);
                        sm.stage.k_load.kbuf[kslot][ltid & 31] = krow[ltid & 31];
                    } else {
                        sm.stage.k_load.kbuf[kslot][ltid & 31] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();

                float d0, d1, d2, d3;
                {
                    const int dtid = fp16_fresh_tid();
                    const int l16_2 = (dtid & 15) * 2;
                    d0 = fp16_dot16_ptr(q0, q1, q2, q3, &sm.stage.k_load.kbuf[0][l16_2]);
                    d1 = fp16_dot16_ptr(q0, q1, q2, q3, &sm.stage.k_load.kbuf[1][l16_2]);
                    d2 = fp16_dot16_ptr(q0, q1, q2, q3, &sm.stage.k_load.kbuf[2][l16_2]);
                    d3 = fp16_dot16_ptr(q0, q1, q2, q3, &sm.stage.k_load.kbuf[3][l16_2]);
                }
                __syncthreads();

                {
                    const int stid = fp16_fresh_tid();
                    sm.stage.k_phase.red[0][stid] = d0;
                    sm.stage.k_phase.red[1][stid] = d1;
                    sm.stage.k_phase.red[2][stid] = d2;
                    sm.stage.k_phase.red[3][stid] = d3;
                }
                __syncthreads();

                {
                    const int rtid = fp16_fresh_tid();
                    if (rtid < 32) {
                        const int u = rtid >> 3;
                        const int rh = rtid & 7;
                        const int kp = 4 * q + u;
                        if (kp < n_tile) {
                            const float sc = sm.s_args.scale;
                            const float sv = fp16_reduce16_sum_f4(&sm.stage.k_phase.red[u][rh * 16]) * sc;
                            sm.weights[kp][rh] = (sm.s_ids[kp] >= 0) ? sv : -INFINITY;
                        }
                    }
                }
                __syncthreads();
            }
        }

        // 128T parallel online softmax (0-shfl on MUSA).
        {
            const int tid = fp16_fresh_tid();
            if (tid < 8) {
                const float tmax = fp16_reduce16_max_strided<8>(&sm.weights[0][tid], n_tile, -INFINITY);
                const float old_top = sm.s_ts[tid].x;
                const float old_sum = sm.s_ts[tid].y;
                const float new_top = fmaxf(old_top, tmax);
                const float sh = (old_sum > 0.0f && isfinite(new_top)) ? fp16_expf(old_top - new_top) : 0.0f;
                sm.shrink[tid] = sh;
                sm.s_ts[tid].x = new_top;
            }
            __syncthreads();

            {
                const int ks = tid >> 3;
                const int hs = tid & 7;
                float w = 0.0f;
                if (ks < n_tile && sm.s_ids[ks] >= 0) {
                    const float top_h = sm.s_ts[hs].x;
                    const float sc_val = sm.weights[ks][hs];
                    if (isfinite(top_h) && isfinite(sc_val)) {
                        w = fp16_expf(sc_val - top_h);
                    }
                }
                sm.weights[ks][hs] = w;
            }
            {
                const float sh = sm.shrink[tid >> 4];
                a0.x *= sh; a0.y *= sh; a0.z *= sh; a0.w *= sh;
                a1.x *= sh; a1.y *= sh; a1.z *= sh; a1.w *= sh;
                a2.x *= sh; a2.y *= sh; a2.z *= sh; a2.w *= sh;
                a3.x *= sh; a3.y *= sh; a3.z *= sh; a3.w *= sh;
            }
            __syncthreads();

            if (tid < 8) {
                const float tsum = fp16_reduce16_sum_strided<8>(&sm.weights[0][tid], n_tile);
                sm.s_ts[tid].y = sm.s_ts[tid].y * sm.shrink[tid] + tsum;
            }
            // Wave X41-A: Isolate Warp 0 sm.weights read / s_ts.y update from Warps 1..3 V-phase.
            __syncthreads();
        }

        // V phase: 4 keys/step, 128 threads x 1 LDG.128 full coalescing (0.5 barrier/key).
        {
            const int n_quads = (n_tile + 3) >> 2;
#pragma unroll 1
            for (int q = 0; q < n_quads; ++q) {
                {
                    const int ltid = fp16_fresh_tid();
                    const int vslot = ltid >> 5;
                    const int vk = 4 * q + vslot;
                    const int32_t kid = (vk < n_tile) ? sm.s_ids[vk] : -1;
                    if (kid >= 0) {
                        const uint4* vrow = reinterpret_cast<const uint4*>(
                            vc + (size_t(kid) * size_t(sm.s_args.kv_heads) + size_t(sm.s_args.kh)) * 256u);
                        sm.stage.v_phase.vbuf[vslot][ltid & 31] = vrow[ltid & 31];
                    } else {
                        sm.stage.v_phase.vbuf[vslot][ltid & 31] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();

                {
                    const int ftid = fp16_fresh_tid();
                    const int hh = ftid >> 4;
                    const int l16_2 = (ftid & 15) * 2;
#pragma unroll 1
                    for (int u = 0; u < 4; ++u) {
#if defined(__MUSA_ARCH__)
                        asm volatile("" : "+R"(u) :: "memory");
#endif
                        const float w = sm.weights[4 * q + u][hh];
                        fp16_fma16_ptr(a0, a1, a2, a3, w, &sm.stage.v_phase.vbuf[u][l16_2]);
                    }
                }
                __syncthreads();
            }
        }
    }

    const int gqa = sm.s_args.heads / sm.s_args.kv_heads;
    const int tid = fp16_fresh_tid();
    const int hh = tid >> 4;
    const int l16 = tid & 15;
    const bool active_h = (hh < gqa);
    const int head_idx = sm.s_args.kh * gqa + hh;

    if constexpr (!DirectSplit1) {
        if (active_h) {
            float* r_dst = rec + size_t(head_idx) * size_t(sm.s_args.stride) +
                           size_t(sm.s_args.split) * size_t(kFp16RecordFloats);
            if (l16 == 0) {
                r_dst[0] = sm.s_ts[hh].x;
                r_dst[1] = sm.s_ts[hh].y;
            }
            // Guard against mp_21 mcc 4.3.0 ST_B512 coalescing on 8-byte-aligned r_dst+2:
            // kFp16RecordFloats=258 (1032B) and +2 is +8B, so r_dst+2 is only 8-byte aligned;
            // unaligned ST_B512 silently truncates address on mp_21 and clobbers r_dst[0..1].
            float2* dst2 = reinterpret_cast<float2*>(r_dst + 2 + l16 * 16);
            auto st64 = [](float2* p, float x, float y) {
                *p = make_float2(x, y);
#if defined(__MUSA_ARCH__)
                asm volatile("" ::: "memory");
#endif
            };
            st64(dst2 + 0, a0.x, a0.y); st64(dst2 + 1, a0.z, a0.w);
            st64(dst2 + 2, a1.x, a1.y); st64(dst2 + 3, a1.z, a1.w);
            st64(dst2 + 4, a2.x, a2.y); st64(dst2 + 5, a2.z, a2.w);
            st64(dst2 + 6, a3.x, a3.y); st64(dst2 + 7, a3.z, a3.w);
        }
        return;
    } else {
        const float sum_h = sm.s_ts[hh].y;
        const float inv = (sum_h > 0.0f) ? fp16_rcpf(sum_h) : 0.0f;
        a0.x *= inv; a0.y *= inv; a0.z *= inv; a0.w *= inv;
        a1.x *= inv; a1.y *= inv; a1.z *= inv; a1.w *= inv;
        a2.x *= inv; a2.y *= inv; a2.z *= inv; a2.w *= inv;
        a3.x *= inv; a3.y *= inv; a3.z *= inv; a3.w *= inv;

        // Wave X8-D: Defer qg_gate row-offset calculation & ph128 guard to epilogue using raw
        // kernel params (0 SMEM pointer stash, 0 inttoptr, cuts 6 cross-K/V-loop VGPRs: 67V -> <=60V).
        // All 128 threads enter this branch so the 3 __syncthreads() remain barrier-convergent for gqa < 8.
        if (ph128_out != nullptr && qg_gate_base != nullptr && sm.s_args.ph128_total_rows > 0) {
            const int ptid = fp16_fresh_tid();
            const int phh = ptid >> 4;
            const int pl16 = ptid & 15;
            const bool active_p = (phh < gqa);
            const int phead = sm.s_args.kh * gqa + phh;
            float lam = 0.0f;
            if (active_p) {
                // 0-shfl +0 B SMEM PerHead128 fused sigmoid + 2x128 compact U8 quantization.
                const float4* gp = reinterpret_cast<const float4*>(
                    qg_gate_base +
                    (size_t(sm.s_args.ph128_row_idx) * size_t(sm.s_args.heads) + size_t(phead)) * 512u +
                    256u + size_t(pl16 * 16));
                auto mul_sig4 = [](float4& v, float4 g) {
                    v.x *= fp16_sigmoidf(g.x);
                    v.y *= fp16_sigmoidf(g.y);
                    v.z *= fp16_sigmoidf(g.z);
                    v.w *= fp16_sigmoidf(g.w);
                };
                mul_sig4(a0, gp[0]);
                mul_sig4(a1, gp[1]);
                mul_sig4(a2, gp[2]);
                mul_sig4(a3, gp[3]);

                auto peak4 = [](float4 v) {
                    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                };
                lam = fmaxf(fmaxf(peak4(a0), peak4(a1)), fmaxf(peak4(a2), peak4(a3)));
            }
            float* s_red = &sm.stage.k_phase.red[0][0];
            s_red[ptid] = lam;
            __syncthreads();
            const int b8 = ptid & ~7;
            const float am = fmaxf(
                fmaxf(fmaxf(s_red[b8 + 0], s_red[b8 + 1]), fmaxf(s_red[b8 + 2], s_red[b8 + 3])),
                fmaxf(fmaxf(s_red[b8 + 4], s_red[b8 + 5]), fmaxf(s_red[b8 + 6], s_red[b8 + 7])));
            __syncthreads();

            const bool nz = (am > 0.0f);
            const float q_inv = nz ? (127.0f / am) : 0.0f;
            const float hsc = nz ? (am * (1.0f / 127.0f)) : 0.0f;
            uint32_t lsum = 0u;
            const int h_total = sm.s_args.heads;
            const size_t n_in_ph = size_t(h_total) * 256u;
            uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
            if (active_p) {
                uint4 packed;
                packed.x = fp16_pack4_u8(a0, q_inv, nz, lsum);
                packed.y = fp16_pack4_u8(a1, q_inv, nz, lsum);
                packed.z = fp16_pack4_u8(a2, q_inv, nz, lsum);
                packed.w = fp16_pack4_u8(a3, q_inv, nz, lsum);
                uint8_t* dst_u8 = base_u8 + size_t(sm.s_args.ph128_row_idx) * n_in_ph +
                                  size_t(phead) * 256u + size_t(pl16 * 16);
                *reinterpret_cast<uint4*>(dst_u8) = packed;
            }

            uint32_t* s_u = reinterpret_cast<uint32_t*>(s_red);
            s_u[ptid] = active_p ? lsum : 0u;
            __syncthreads();
            if (active_p && (pl16 & 7) == 0) {
                const uint32_t tot_u =
                    ((s_u[b8 + 0] + s_u[b8 + 1]) + (s_u[b8 + 2] + s_u[b8 + 3])) +
                    ((s_u[b8 + 4] + s_u[b8 + 5]) + (s_u[b8 + 6] + s_u[b8 + 7]));
                const int grp = pl16 >> 3;
                const size_t n_heads_ph = size_t(h_total) * 2u;
                float* h_scale = reinterpret_cast<float*>(
                    base_u8 + size_t(sm.s_args.ph128_total_rows) * n_in_ph);
                int32_t* h_bias = reinterpret_cast<int32_t*>(
                    base_u8 + size_t(sm.s_args.ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
                const size_t slot = size_t(sm.s_args.ph128_row_idx) * n_heads_ph + size_t(phead * 2 + grp);
                h_scale[slot] = hsc;
                h_bias[slot] = int32_t(131072u - (tot_u << 3));
            }
            return;
        }

        if (active_h) {
            float4* out4 = reinterpret_cast<float4*>(out_row + size_t(head_idx) * 256u + size_t(l16 * 16));
            auto st128 = [](float4* p, float4 v) {
                *p = v;
#if defined(__MUSA_ARCH__)
                asm volatile("" ::: "memory");
#endif
            };
            st128(out4 + 0, a0); st128(out4 + 1, a1); st128(out4 + 2, a2); st128(out4 + 3, a3);
        }
    }
#else
    const int gqa = heads / kv_heads;
    const int tid = int(threadIdx.x);
    const int hh = tid >> 4;
    const int l16 = tid & 15;
    const bool active_h = (hh < gqa);
    if (tid < 8) {
        sm.s_ts[tid] = make_float2(-INFINITY, 0.0f);
    }

    // Split-half lane mapping eliminates 4-way LDS bank conflicts (2-way hardware floor, 0 padding):
    //   q0,q1 / a0,a1 cover [l16*8 .. l16*8+7]        (kbuf/vbuf[u][l16],      grp 0 [0..127])
    //   q2,q3 / a2,a3 cover [128+l16*8 .. 128+l16*8+7] (kbuf/vbuf[u][l16 + 16], grp 1 [128..255])
    // Wave R21-B: Guard Q load with hh < gqa so non-8 GQA (e.g. TP3 6:1, 4:2) never reads OOB
    // while keeping all 128 threads participating in K/V cooperative loads and barriers.
    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active_h) {
        const float* q_h = q_row + size_t(kh * gqa + hh) * 256u;
        const float4* qlo = reinterpret_cast<const float4*>(q_h + size_t(l16 * 8));
        const float4* qhi = reinterpret_cast<const float4*>(q_h + 128u + size_t(l16 * 8));
        q0 = qlo[0];
        q1 = qlo[1];
        q2 = qhi[0];
        q3 = qhi[1];
    }

    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int clamped_keys = (n_keys > 0) ? n_keys : 0;
    const int chunk = (clamped_keys > 0) ? ((clamped_keys + splits - 1) / splits) : 0;
    const int beg = split * chunk;
    const int end = (beg < clamped_keys) ? min(clamped_keys, beg + chunk) : beg;

    const size_t kv_row_u4 = size_t(kv_heads) * 32u;
    const uint4* kc_u4 = reinterpret_cast<const uint4*>(kc) + size_t(kh) * 32u;
    const uint4* vc_u4 = reinterpret_cast<const uint4*>(vc) + size_t(kh) * 32u;

    __syncthreads();

#pragma unroll 1
    for (int t0 = beg; t0 < end; t0 += kTileKeys) {
        const int n_tile = min(kTileKeys, end - t0);
        if constexpr (Selected || SiblingTree) {
            const int itid = int(threadIdx.x);
            if (itid < kTileKeys) {
                if (itid < n_tile) {
                    if constexpr (Selected) {
                        const int32_t kid = sel_ids[t0 + itid];
                        if constexpr (SiblingTree) {
                            sm.s_ids[itid] = (kid >= 0 && (kid <= sibling_base_slot || kid == sibling_self_slot)) ? kid : -1;
                        } else {
                            sm.s_ids[itid] = (kid >= 0) ? kid : -1;
                        }
                    } else {
                        const int32_t kid = t0 + itid;
                        sm.s_ids[itid] = (kid <= sibling_base_slot || kid == sibling_self_slot) ? kid : -1;
                    }
                } else {
                    sm.s_ids[itid] = -1;
                }
            }
            __syncthreads();
        }

        // K phase: 8 keys/step (2x global_load_dwordx4 MLP), 2x 4-key wave32 ds_swizzle reduce.
        {
            const int n_octs = (n_tile + 7) >> 3;
#pragma unroll 1
            for (int g = 0; g < n_octs; ++g) {
                const int k0 = g << 3;
                {
                    const int ltid = int(threadIdx.x);
                    const int kslot = ltid >> 5;
                    const int lane32 = ltid & 31;
                    const int k_pos0 = k0 + kslot;
                    const int k_pos1 = k0 + 4 + kslot;
                    int32_t kid0, kid1;
                    if constexpr (Selected || SiblingTree) {
                        kid0 = (k_pos0 < n_tile) ? sm.s_ids[k_pos0] : -1;
                        kid1 = (k_pos1 < n_tile) ? sm.s_ids[k_pos1] : -1;
                    } else {
                        kid0 = (k_pos0 < n_tile) ? (t0 + k_pos0) : -1;
                        kid1 = (k_pos1 < n_tile) ? (t0 + k_pos1) : -1;
                    }
                    uint4 ld0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 ld1 = make_uint4(0u, 0u, 0u, 0u);
                    if (kid0 >= 0) {
                        ld0 = kc_u4[size_t(kid0) * kv_row_u4 + size_t(lane32)];
                    }
                    if (kid1 >= 0) {
                        ld1 = kc_u4[size_t(kid1) * kv_row_u4 + size_t(lane32)];
                    }
                    sm.stage.k_load.kbuf[kslot][lane32] = ld0;
                    sm.stage.k_load.kbuf[kslot + 4][lane32] = ld1;
                }
                __syncthreads();

                auto store_k_weight = [&](int u, float dv) {
                    const int kp = k0 + u;
                    if (kp < n_tile) {
                        if constexpr (Selected || SiblingTree) {
                            sm.weights[kp][hh] = (sm.s_ids[kp] >= 0) ? (dv * scale) : -INFINITY;
                        } else {
                            sm.weights[kp][hh] = dv * scale;
                        }
                    } else if (kp < kTileKeys) {
                        sm.weights[kp][hh] = -INFINITY;
                    }
                };
#pragma unroll
                for (int p = 0; p < 8; p += 4) {
                    float d0 = fp16_dot16_split(q0, q1, q2, q3, sm.stage.k_load.kbuf[p + 0], l16);
                    float d1 = fp16_dot16_split(q0, q1, q2, q3, sm.stage.k_load.kbuf[p + 1], l16);
                    float d2 = fp16_dot16_split(q0, q1, q2, q3, sm.stage.k_load.kbuf[p + 2], l16);
                    float d3 = fp16_dot16_split(q0, q1, q2, q3, sm.stage.k_load.kbuf[p + 3], l16);
                    d0 = fp16_hip_sub16_sum(d0);
                    d1 = fp16_hip_sub16_sum(d1);
                    d2 = fp16_hip_sub16_sum(d2);
                    d3 = fp16_hip_sub16_sum(d3);
                    if (l16 == 0) {
                        store_k_weight(p + 0, d0);
                        store_k_weight(p + 1, d1);
                        store_k_weight(p + 2, d2);
                        store_k_weight(p + 3, d3);
                    }
                }
                __syncthreads();
            }
        }

        // 128T parallel online softmax (wave32 ds_swizzle, 0 barriers).
        {
            bool valid_k = (l16 < n_tile);
            if constexpr (Selected || SiblingTree) {
                valid_k = valid_k && (sm.s_ids[l16] >= 0);
            }
            const float sc_val = valid_k ? sm.weights[l16][hh] : -INFINITY;
            const float tmax = fp16_hip_sub16_max(sc_val);
            const float old_top = sm.s_ts[hh].x;
            const float old_sum = sm.s_ts[hh].y;
            const float new_top = fmaxf(old_top, tmax);
            const float sh = (old_sum > 0.0f && isfinite(new_top)) ? fp16_expf(old_top - new_top) : 0.0f;
            const float w = (valid_k && isfinite(new_top) && isfinite(sc_val))
                ? fp16_expf(sc_val - new_top) : 0.0f;
            sm.weights[l16][hh] = w;
            const float tsum = fp16_hip_sub16_sum(w);
            if (l16 == 0) {
                sm.s_ts[hh].x = new_top;
                sm.s_ts[hh].y = old_sum * sh + tsum;
            }
            a0.x *= sh; a0.y *= sh; a0.z *= sh; a0.w *= sh;
            a1.x *= sh; a1.y *= sh; a1.z *= sh; a1.w *= sh;
            a2.x *= sh; a2.y *= sh; a2.z *= sh; a2.w *= sh;
            a3.x *= sh; a3.y *= sh; a3.z *= sh; a3.w *= sh;
        }

        // V phase: 8 keys/step (2x global_load_dwordx4 MLP), fully unrolled 8-key FMA.
        {
            const int n_octs = (n_tile + 7) >> 3;
#pragma unroll 1
            for (int g = 0; g < n_octs; ++g) {
                const int v0 = g << 3;
                {
                    const int ltid = int(threadIdx.x);
                    const int vslot = ltid >> 5;
                    const int lane32 = ltid & 31;
                    const int v_pos0 = v0 + vslot;
                    const int v_pos1 = v0 + 4 + vslot;
                    int32_t kid0, kid1;
                    if constexpr (Selected || SiblingTree) {
                        kid0 = (v_pos0 < n_tile) ? sm.s_ids[v_pos0] : -1;
                        kid1 = (v_pos1 < n_tile) ? sm.s_ids[v_pos1] : -1;
                    } else {
                        kid0 = (v_pos0 < n_tile) ? (t0 + v_pos0) : -1;
                        kid1 = (v_pos1 < n_tile) ? (t0 + v_pos1) : -1;
                    }
                    uint4 ld0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 ld1 = make_uint4(0u, 0u, 0u, 0u);
                    if (kid0 >= 0) {
                        ld0 = vc_u4[size_t(kid0) * kv_row_u4 + size_t(lane32)];
                    }
                    if (kid1 >= 0) {
                        ld1 = vc_u4[size_t(kid1) * kv_row_u4 + size_t(lane32)];
                    }
                    sm.stage.v_phase.vbuf[vslot][lane32] = ld0;
                    sm.stage.v_phase.vbuf[vslot + 4][lane32] = ld1;
                }
                __syncthreads();

#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float w = sm.weights[v0 + u][hh];
                    fp16_fma16_split(a0, a1, a2, a3, w, sm.stage.v_phase.vbuf[u], l16);
                }
                __syncthreads();
            }
        }
    }

    const int etid = fp16_fresh_tid();
    const int ehh = etid >> 4;
    const int el16 = etid & 15;
    if (ehh >= gqa) return;
    const int head_idx = kh * gqa + ehh;
    if constexpr (!DirectSplit1) {
        float* r_dst = rec + size_t(head_idx) * size_t(stride) +
                       size_t(split) * size_t(kFp16RecordFloats);
        if (el16 == 0) {
            r_dst[0] = sm.s_ts[ehh].x;
            r_dst[1] = sm.s_ts[ehh].y;
        }
        float2* dst_lo = reinterpret_cast<float2*>(r_dst + 2 + el16 * 8);
        dst_lo[0] = make_float2(a0.x, a0.y);
        dst_lo[1] = make_float2(a0.z, a0.w);
        dst_lo[2] = make_float2(a1.x, a1.y);
        dst_lo[3] = make_float2(a1.z, a1.w);
        float2* dst_hi = reinterpret_cast<float2*>(r_dst + 2 + 128 + el16 * 8);
        dst_hi[0] = make_float2(a2.x, a2.y);
        dst_hi[1] = make_float2(a2.z, a2.w);
        dst_hi[2] = make_float2(a3.x, a3.y);
        dst_hi[3] = make_float2(a3.z, a3.w);
        return;
    } else {
        const float sum_h = sm.s_ts[ehh].y;
        const float inv = (sum_h > 0.0f) ? fp16_rcpf(sum_h) : 0.0f;
        a0.x *= inv; a0.y *= inv; a0.z *= inv; a0.w *= inv;
        a1.x *= inv; a1.y *= inv; a1.z *= inv; a1.w *= inv;
        a2.x *= inv; a2.y *= inv; a2.z *= inv; a2.w *= inv;
        a3.x *= inv; a3.y *= inv; a3.z *= inv; a3.w *= inv;

        if (ph128_out != nullptr && qg_gate_base != nullptr && ph128_total_rows > 0) {
            const float* qg_h = qg_gate_base +
                (size_t(ph128_row_idx) * size_t(heads) + size_t(head_idx)) * 512u + 256u;
            const float4* glo = reinterpret_cast<const float4*>(qg_h + size_t(el16 * 8));
            const float4* ghi = reinterpret_cast<const float4*>(qg_h + 128u + size_t(el16 * 8));
            auto mul_sig4 = [](float4& v, float4 g) {
                v.x *= fp16_sigmoidf(g.x);
                v.y *= fp16_sigmoidf(g.y);
                v.z *= fp16_sigmoidf(g.z);
                v.w *= fp16_sigmoidf(g.w);
            };
            mul_sig4(a0, glo[0]);
            mul_sig4(a1, glo[1]);
            mul_sig4(a2, ghi[0]);
            mul_sig4(a3, ghi[1]);

            auto peak4 = [](float4 v) {
                return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            };
            // Split-half alignment: 16 lanes of a0,a1 form grp 0 [0..127]; 16 lanes of a2,a3 form grp 1 [128..255].
            const float am0 = fp16_hip_sub16_max(fmaxf(peak4(a0), peak4(a1)));
            const float am1 = fp16_hip_sub16_max(fmaxf(peak4(a2), peak4(a3)));

            const bool nz0 = (am0 > 0.0f);
            const float q_inv0 = nz0 ? (127.0f / am0) : 0.0f;
            uint32_t lsum0 = 0u;
            uint2 packed0;
            packed0.x = fp16_pack4_u8(a0, q_inv0, nz0, lsum0);
            packed0.y = fp16_pack4_u8(a1, q_inv0, nz0, lsum0);

            const bool nz1 = (am1 > 0.0f);
            const float q_inv1 = nz1 ? (127.0f / am1) : 0.0f;
            uint32_t lsum1 = 0u;
            uint2 packed1;
            packed1.x = fp16_pack4_u8(a2, q_inv1, nz1, lsum1);
            packed1.y = fp16_pack4_u8(a3, q_inv1, nz1, lsum1);

            const size_t n_in_ph = size_t(heads) * 256u;
            uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
            uint8_t* dst_head = base_u8 + size_t(ph128_row_idx) * n_in_ph + size_t(head_idx) * 256u;
            *reinterpret_cast<uint2*>(dst_head + size_t(el16 * 8)) = packed0;
            *reinterpret_cast<uint2*>(dst_head + 128u + size_t(el16 * 8)) = packed1;

            const uint32_t tot_u0 = fp16_hip_sub16_sum_u32(lsum0);
            const uint32_t tot_u1 = fp16_hip_sub16_sum_u32(lsum1);
            if (el16 == 0) {
                const size_t n_heads_ph = size_t(heads) * 2u;
                float* h_scale = reinterpret_cast<float*>(
                    base_u8 + size_t(ph128_total_rows) * n_in_ph);
                int32_t* h_bias = reinterpret_cast<int32_t*>(
                    base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
                const size_t slot0 = size_t(ph128_row_idx) * n_heads_ph + size_t(head_idx * 2);
                h_scale[slot0 + 0u] = nz0 ? (am0 * (1.0f / 127.0f)) : 0.0f;
                h_bias[slot0 + 0u] = int32_t(131072u - (tot_u0 << 3));
                h_scale[slot0 + 1u] = nz1 ? (am1 * (1.0f / 127.0f)) : 0.0f;
                h_bias[slot0 + 1u] = int32_t(131072u - (tot_u1 << 3));
            }
            return;
        }

        float* out_h = out_row + size_t(head_idx) * 256u;
        float4* out_lo = reinterpret_cast<float4*>(out_h + size_t(el16 * 8));
        out_lo[0] = a0;
        out_lo[1] = a1;
        float4* out_hi = reinterpret_cast<float4*>(out_h + 128u + size_t(el16 * 8));
        out_hi[0] = a2;
        out_hi[1] = a3;
    }
#endif
}

struct Fp16MergeSmem {
    float s_top[kFp16MaxSplits];   //   256 B
    float s_w[kFp16MaxSplits];     //   256 B
    float s_buf[kHeadDim];         // 1,024 B
    float s_am[2];                 //     8 B
    uint32_t s_u8[8];              //    32 B
    float inv_sum;                 //     4 B
};
static_assert(sizeof(Fp16MergeSmem) <= 2048u, "Fp16MergeSmem must stay <= 2,048 B");

__device__ __forceinline__ void ov_fp16_merge_core(
    Fp16MergeSmem& sm,
    const float* __restrict__ rec_h,
    float* __restrict__ out_h,
    int splits,
    const float* __restrict__ qg_gate,
    void* __restrict__ ph128_out,
    int heads,
    int head_idx,
    int ph128_total_rows,
    int ph128_row_idx) {
    const int tid = int(threadIdx.x);
#if defined(__HIP_PLATFORM_AMD__)
    // Wave32 parallel split-K normalization:
    //   splits <= 32 -> Wave0 single-pass in registers + 1 __syncthreads()
    //   32 < splits <= 64 -> Wave0 & Wave1 parallel + 2 __syncthreads()
    // Uses sm.s_am[0..1] for wmax and sm.s_buf[0..1] for wsum (disjoint -> 0 WAR race).
    if (splits <= 32) {
        if (tid < 32) {
            const bool active = (tid < splits);
            const float top_s = active ? rec_h[size_t(tid) * kFp16RecordFloats + 0u] : -INFINITY;
            const float sum_s = active ? rec_h[size_t(tid) * kFp16RecordFloats + 1u] : 0.0f;
            const float cand_top = (sum_s > 0.0f) ? top_s : -INFINITY;
            const float top_max = fp16_hip_wave32_max(cand_top);
            const float sw = (sum_s > 0.0f && isfinite(top_max))
                ? fp16_expf(top_s - top_max)
                : 0.0f;
            if (active) sm.s_w[tid] = sw;
            const float tot = fp16_hip_wave32_sum(sum_s * sw);
            if (tid == 0) {
                sm.s_buf[0] = tot;
                sm.s_buf[1] = 0.0f;
            }
        }
    } else {
        float top_s = -INFINITY;
        float sum_s = 0.0f;
        if (tid < 64) {
            const bool active = (tid < splits);
            if (active) {
                top_s = rec_h[size_t(tid) * kFp16RecordFloats + 0u];
                sum_s = rec_h[size_t(tid) * kFp16RecordFloats + 1u];
            }
            const float cand_top = (sum_s > 0.0f) ? top_s : -INFINITY;
            const float wmax = fp16_hip_wave32_max(cand_top);
            if ((tid & 31) == 0) sm.s_am[tid >> 5] = wmax;
        }
        __syncthreads();
        if (tid < 64) {
            const float top_max = fmaxf(sm.s_am[0], sm.s_am[1]);
            const float sw = (sum_s > 0.0f && isfinite(top_max))
                ? fp16_expf(top_s - top_max)
                : 0.0f;
            if (tid < splits) sm.s_w[tid] = sw;
            const float wsum = fp16_hip_wave32_sum(sum_s * sw);
            if ((tid & 31) == 0) sm.s_buf[tid >> 5] = wsum;
        }
    }
    __syncthreads();
    const float tot_sum = sm.s_buf[0] + sm.s_buf[1];
    const float inv_sum = (tot_sum > 0.0f) ? fp16_rcpf(tot_sum) : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int s = 0;
#pragma unroll 1
    for (; s + 3 < splits; s += 4) {
        const float v0 = rec_h[size_t(s + 0) * kFp16RecordFloats + 2u + size_t(tid)];
        const float v1 = rec_h[size_t(s + 1) * kFp16RecordFloats + 2u + size_t(tid)];
        const float v2 = rec_h[size_t(s + 2) * kFp16RecordFloats + 2u + size_t(tid)];
        const float v3 = rec_h[size_t(s + 3) * kFp16RecordFloats + 2u + size_t(tid)];
        acc0 = fmaf(v0, sm.s_w[s + 0], acc0);
        acc1 = fmaf(v1, sm.s_w[s + 1], acc1);
        acc2 = fmaf(v2, sm.s_w[s + 2], acc2);
        acc3 = fmaf(v3, sm.s_w[s + 3], acc3);
    }
    for (; s < splits; ++s) {
        acc0 = fmaf(rec_h[size_t(s) * kFp16RecordFloats + 2u + size_t(tid)], sm.s_w[s], acc0);
    }
    const float acc = (acc0 + acc1) + (acc2 + acc3);
    float val = acc * inv_sum;

    if (ph128_out == nullptr || qg_gate == nullptr) {
        out_h[tid] = val;
        return;
    }

    // PerHead128 fused sigmoid + 2x128 compact U8 quantization (2 barriers; sm.s_buf[8..15] disjoint from [0..1]).
    val *= fp16_sigmoidf(qg_gate[256 + tid]);
    {
        const float wmax = fp16_hip_wave32_max(fabsf(val));
        if ((tid & 31) == 0) sm.s_buf[8 + (tid >> 5)] = wmax;
    }
    __syncthreads();

    const int sub = tid >> 7;
    const float* p4 = &sm.s_buf[8 + sub * 4];
    const float am = fmaxf(fmaxf(p4[0], p4[1]), fmaxf(p4[2], p4[3]));
    const bool nz = (am > 0.0f);
    const float q_inv = nz ? (127.0f / am) : 0.0f;
    uint32_t q_code = 128u;
    if (nz) {
        int q = fp16_float2int_rn(val * q_inv);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        q_code = uint32_t(q + 128);
    }

    const size_t n_in_ph = size_t(heads) * 256u;
    uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
    base_u8[size_t(ph128_row_idx) * n_in_ph + size_t(head_idx) * 256u + size_t(tid)] =
        static_cast<uint8_t>(q_code);

    {
        const uint32_t wsum = fp16_hip_wave32_sum_u32(q_code);
        if ((tid & 31) == 0) sm.s_u8[tid >> 5] = wsum;
    }
    __syncthreads();

    if (tid < 2) {
        const float* pm = &sm.s_buf[8 + tid * 4];
        const float am_sub = fmaxf(fmaxf(pm[0], pm[1]), fmaxf(pm[2], pm[3]));
        const float hsc_sub = (am_sub > 0.0f) ? (am_sub * (1.0f / 127.0f)) : 0.0f;
        const uint32_t tot_u = (sm.s_u8[tid * 4 + 0] + sm.s_u8[tid * 4 + 1]) +
                               (sm.s_u8[tid * 4 + 2] + sm.s_u8[tid * 4 + 3]);
        const size_t n_heads_ph = size_t(heads) * 2u;
        float* h_scale = reinterpret_cast<float*>(base_u8 + size_t(ph128_total_rows) * n_in_ph);
        int32_t* h_bias = reinterpret_cast<int32_t*>(
            base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
        const size_t slot = size_t(ph128_row_idx) * n_heads_ph + size_t(head_idx * 2 + tid);
        h_scale[slot] = hsc_sub;
        h_bias[slot] = int32_t(131072u - (tot_u << 3));
    }
#else
    if (tid < splits) {
        sm.s_top[tid] = rec_h[size_t(tid) * kFp16RecordFloats + 0u];
        sm.s_w[tid] = rec_h[size_t(tid) * kFp16RecordFloats + 1u];
    }
    __syncthreads();

    if (tid == 0) {
        float top_max = -INFINITY;
#pragma unroll 1
        for (int s = 0; s < splits; ++s) {
            if (sm.s_w[s] > 0.0f) top_max = fmaxf(top_max, sm.s_top[s]);
        }
        sm.s_am[0] = top_max;
    }
    __syncthreads();
    if (tid < splits) {
        const float top_max = sm.s_am[0];
        const float old_sum = sm.s_w[tid];
        const float sw = (old_sum > 0.0f && isfinite(top_max))
            ? fp16_expf(sm.s_top[tid] - top_max)
            : 0.0f;
        sm.s_buf[tid] = old_sum * sw;
        sm.s_w[tid] = sw;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll 1
        for (int s = 0; s < splits; ++s) {
            tot += sm.s_buf[s];
        }
        sm.inv_sum = (tot > 0.0f) ? fp16_rcpf(tot) : 0.0f;
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f;
    int s = 0;
#pragma unroll 1
    for (; s + 1 < splits; s += 2) {
        const float v0 = rec_h[size_t(s) * kFp16RecordFloats + 2u + size_t(tid)];
        const float v1 = rec_h[size_t(s + 1) * kFp16RecordFloats + 2u + size_t(tid)];
        acc0 = fmaf(v0, sm.s_w[s], acc0);
        acc1 = fmaf(v1, sm.s_w[s + 1], acc1);
    }
    if (s < splits) {
        acc0 = fmaf(rec_h[size_t(s) * kFp16RecordFloats + 2u + size_t(tid)], sm.s_w[s], acc0);
    }
    const float acc = acc0 + acc1;
    float val = acc * sm.inv_sum;

    if (ph128_out == nullptr || qg_gate == nullptr) {
        out_h[tid] = val;
        return;
    }

    // 0-shfl PerHead128 fused sigmoid + 2x128 compact U8 quantization.
#if defined(__MUSA_BUILD__)
    val *= herd::musa_math::sigmoidf_fast(qg_gate[256 + tid]);
#else
    val *= fp16_sigmoidf(qg_gate[256 + tid]);
#endif
    sm.s_buf[tid] = fabsf(val);
    __syncthreads();
    if (tid < 8) {
        reinterpret_cast<float*>(sm.s_u8)[tid] = fp16_reduce32_max(&sm.s_buf[tid * 32]);
    }
    __syncthreads();
    if (tid < 2) {
        const float* p4 = reinterpret_cast<const float*>(sm.s_u8) + tid * 4;
        sm.s_am[tid] = fmaxf(fmaxf(p4[0], p4[1]), fmaxf(p4[2], p4[3]));
    }
    __syncthreads();

    const int sub = tid >> 7;
    const float am = sm.s_am[sub];
    const bool nz = (am > 0.0f);
    const float q_inv = nz ? (127.0f / am) : 0.0f;
    uint32_t q_code = 128u;
    if (nz) {
        int q = fp16_float2int_rn(val * q_inv);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        q_code = uint32_t(q + 128);
    }

    const size_t n_in_ph = size_t(heads) * 256u;
    uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
    base_u8[size_t(ph128_row_idx) * n_in_ph + size_t(head_idx) * 256u + size_t(tid)] =
        static_cast<uint8_t>(q_code);

    reinterpret_cast<uint32_t*>(sm.s_buf)[tid] = q_code;
    __syncthreads();
    if (tid < 8) {
        sm.s_u8[tid] = fp16_reduce32_sum_u32(&reinterpret_cast<const uint32_t*>(sm.s_buf)[tid * 32]);
    }
    __syncthreads();
    if (tid < 2) {
        const float am_sub = sm.s_am[tid];
        const float hsc_sub = (am_sub > 0.0f) ? (am_sub * (1.0f / 127.0f)) : 0.0f;
        const uint32_t tot_u = (sm.s_u8[tid * 4 + 0] + sm.s_u8[tid * 4 + 1]) +
                               (sm.s_u8[tid * 4 + 2] + sm.s_u8[tid * 4 + 3]);
        const size_t n_heads_ph = size_t(heads) * 2u;
        float* h_scale = reinterpret_cast<float*>(base_u8 + size_t(ph128_total_rows) * n_in_ph);
        int32_t* h_bias = reinterpret_cast<int32_t*>(
            base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
        const size_t slot = size_t(ph128_row_idx) * n_heads_ph + size_t(head_idx * 2 + tid);
        h_scale[slot] = hsc_sub;
        h_bias[slot] = int32_t(131072u - (tot_u << 3));
    }
#endif
}

// ---------------------------------------------------------------------------
// 4. Global Kernel Wrappers (Dense Window, Selected Sparse, Batched Seqs4)
// ---------------------------------------------------------------------------

// Wave X41-A: Bijective linear CTA remapping placing `split` on the outermost wave axis
// while keeping external launch dims `dim3(kv_heads, splits, z_dim)` unchanged.
__device__ __forceinline__ void fp16_decode_split_outer_cta(int& kh, int& split, int& z) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    kh = int(blockIdx.x);
    split = int(blockIdx.y);
    z = int(blockIdx.z);
#else
    const int gx = int(gridDim.x);
    const int gy = int(gridDim.y);
    const int gz = int(gridDim.z);
    const int cta = int(blockIdx.x) + gx * (int(blockIdx.y) + gy * int(blockIdx.z));
    z = cta % gz;
    const int rem = cta / gz;
    kh = rem % gx;
    split = rem / gx;
#endif
}

template <bool DirectSplit1>
__global__ void __launch_bounds__(128, FP16_SCAN_CTA_PER_MP)
ov_fp16_dense_window_kernel(const float* __restrict__ query,
                            const uint16_t* __restrict__ k_fp16,
                            const uint16_t* __restrict__ v_fp16,
                            float* __restrict__ score,
                            float* __restrict__ output,
                            int heads,
                            int kv_heads,
                            long long pos,
                            const long long* __restrict__ at,
                            int room,
                            int first_tok,
                            int tokens,
                            bool whole,
                            float scale,
                            int splits,
                            int rec_stride,
                            const float* __restrict__ qg_gate,
                            void* __restrict__ ph128_out) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, t = 0;
    fp16_decode_split_outer_cta(kh, split, t);
    const int row_idx = first_tok + t;
    const long long key_last = at
        ? (whole ? at[2 * (tokens - 1)] : at[2 * row_idx])
        : (pos + (whole ? (tokens - 1) : row_idx));
    int n_keys = int(key_last) + 1;
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(row_idx) * size_t(heads) * 256u;
    const size_t rec_off = size_t(t) * size_t(heads) * size_t(rec_stride);
    ov_fp16_scan_core<false, DirectSplit1>(
        sm,
        query + q_off,
        k_fp16,
        v_fp16,
        score ? (score + rec_off) : nullptr,
        output ? (output + q_off) : nullptr,
        heads, kv_heads, kh, split, splits, rec_stride, n_keys, scale,
        nullptr,
        qg_gate,
        ph128_out, tokens, row_idx);
}

template <bool DirectSplit1>
__global__ void __launch_bounds__(128, FP16_SCAN_CTA_PER_MP)
ov_fp16_dense_sibling_tree_window_kernel(const float* __restrict__ query,
                                         const uint16_t* __restrict__ k_fp16,
                                         const uint16_t* __restrict__ v_fp16,
                                         float* __restrict__ score,
                                         float* __restrict__ output,
                                         int heads,
                                         int kv_heads,
                                         long long base_pos,
                                         const long long* __restrict__ at,
                                         int room,
                                         int first_tok,
                                         int tokens,
                                         float scale,
                                         int splits,
                                         int rec_stride,
                                         const float* __restrict__ qg_gate,
                                         void* __restrict__ ph128_out) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, t = 0;
    fp16_decode_split_outer_cta(kh, split, t);
    const int row_idx = first_tok + t;
    const long long base_slot = at ? at[0] : base_pos;
    const long long self_slot = base_slot + static_cast<long long>(row_idx);
    int n_keys = int(self_slot) + 1;
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(row_idx) * size_t(heads) * 256u;
    const size_t rec_off = size_t(t) * size_t(heads) * size_t(rec_stride);
    ov_fp16_scan_core<false, DirectSplit1, true>(
        sm,
        query + q_off,
        k_fp16,
        v_fp16,
        score ? (score + rec_off) : nullptr,
        output ? (output + q_off) : nullptr,
        heads, kv_heads, kh, split, splits, rec_stride, n_keys, scale,
        nullptr,
        qg_gate,
        ph128_out, tokens, row_idx,
        int(base_slot), int(self_slot));
}

template <bool DirectSplit1>
__global__ void __launch_bounds__(128, FP16_SCAN_CTA_PER_MP)
ov_fp16_selected_kernel(const float* __restrict__ query,
                        const uint16_t* __restrict__ k_fp16,
                        const uint16_t* __restrict__ v_fp16,
                        const int32_t* __restrict__ ids,
                        const int32_t* __restrict__ counts,
                        int capacity,
                        float* __restrict__ score,
                        float* __restrict__ output,
                        int heads,
                        int kv_heads,
                        int first_tok,
                        int total_rows,
                        float scale,
                        int splits,
                        int rec_stride,
                        const float* __restrict__ qg_gate,
                        void* __restrict__ ph128_out) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, r = 0;
    fp16_decode_split_outer_cta(kh, split, r);
    const int row_idx = first_tok + r;
    int n_keys = counts ? counts[row_idx] : 0;
    if (n_keys > capacity) n_keys = capacity;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(row_idx) * size_t(heads) * 256u;
    const size_t rec_off = size_t(r) * size_t(heads) * size_t(rec_stride);
    ov_fp16_scan_core<true, DirectSplit1>(
        sm,
        query + q_off,
        k_fp16,
        v_fp16,
        score ? (score + rec_off) : nullptr,
        output ? (output + q_off) : nullptr,
        heads, kv_heads, kh, split, splits, rec_stride, n_keys, scale,
        ids + size_t(row_idx) * size_t(capacity),
        qg_gate,
        ph128_out, total_rows, row_idx);
}

template <bool DirectSplit1>
__global__ void __launch_bounds__(128, FP16_SCAN_CTA_PER_MP)
ov_fp16_selected_sibling_tree_kernel(const float* __restrict__ query,
                                     const uint16_t* __restrict__ k_fp16,
                                     const uint16_t* __restrict__ v_fp16,
                                     const int32_t* __restrict__ ids,
                                     const int32_t* __restrict__ counts,
                                     int capacity,
                                     long long base_pos,
                                     const long long* __restrict__ at,
                                     float* __restrict__ score,
                                     float* __restrict__ output,
                                     int heads,
                                     int kv_heads,
                                     int first_tok,
                                     int total_rows,
                                     float scale,
                                     int splits,
                                     int rec_stride,
                                     const float* __restrict__ qg_gate,
                                     void* __restrict__ ph128_out) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, r = 0;
    fp16_decode_split_outer_cta(kh, split, r);
    const int row_idx = first_tok + r;
    const long long base_slot = at ? at[0] : base_pos;
    const long long self_slot = base_slot + static_cast<long long>(row_idx);
    int n_keys = counts ? counts[row_idx] : 0;
    if (n_keys > capacity) n_keys = capacity;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(row_idx) * size_t(heads) * 256u;
    const size_t rec_off = size_t(r) * size_t(heads) * size_t(rec_stride);
    ov_fp16_scan_core<true, DirectSplit1, true>(
        sm,
        query + q_off,
        k_fp16,
        v_fp16,
        score ? (score + rec_off) : nullptr,
        output ? (output + q_off) : nullptr,
        heads, kv_heads, kh, split, splits, rec_stride, n_keys, scale,
        ids + size_t(row_idx) * size_t(capacity),
        qg_gate,
        ph128_out, total_rows, row_idx,
        int(base_slot), int(self_slot));
}

__global__ void __launch_bounds__(256, 4)
ov_fp16_merge_window_kernel(const float* __restrict__ rec,
                            float* __restrict__ out,
                            int heads,
                            int first_tok,
                            int rec_stride,
                            int splits,
                            const float* __restrict__ qg_gate,
                            void* __restrict__ ph128_out,
                            int ph128_total_rows) {
    __shared__ Fp16MergeSmem sm;
    const int head_idx = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const int row_idx = first_tok + r;
    const float* rec_h = rec + (size_t(r) * size_t(heads) + size_t(head_idx)) * size_t(rec_stride);
    float* out_h = out + (size_t(row_idx) * size_t(heads) + size_t(head_idx)) * 256u;
    const float* qg_h = qg_gate
        ? (qg_gate + (size_t(row_idx) * size_t(heads) + size_t(head_idx)) * 512u)
        : nullptr;
    ov_fp16_merge_core(sm, rec_h, out_h, splits, qg_h, ph128_out, heads, head_idx, ph128_total_rows, row_idx);
}

// 4-slot scalar-argument batched scan/merge (0 struct-array by value -> strictly 0 B LMEM).
// Wave X7-B: Supports optional PerHead128 fused sigmoid+quant (DirectSplit1=true & merge; DirectSplit1=false stays 0 VGPR overhead!).
template <bool DirectSplit1>
__global__ void __launch_bounds__(128, FP16_SCAN_CTA_PER_MP)
ov_fp16_seqs4_scan_kernel(int chunk, int max_tok, int heads, int kv_heads, float scale,
                          const float* q0, float* o0, const uint16_t* k0, const uint16_t* v0, const long long* at0,
                          float* sc0, int keys0, int sr0, int rc0, int tok0, int str0, int sp0,
                          const float* q1, float* o1, const uint16_t* k1, const uint16_t* v1, const long long* at1,
                          float* sc1, int keys1, int sr1, int rc1, int tok1, int str1, int sp1,
                          const float* q2, float* o2, const uint16_t* k2, const uint16_t* v2, const long long* at2,
                          float* sc2, int keys2, int sr2, int rc2, int tok2, int str2, int sp2,
                          const float* q3, float* o3, const uint16_t* k3, const uint16_t* v3, const long long* at3,
                          float* sc3, int keys3, int sr3, int rc3, int tok3, int str3, int sp3,
                          const float* __restrict__ qg_gate, void* __restrict__ ph128_out,
                          int ph128_total_rows, int rb0, int rb1, int rb2, int rb3) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, z = 0;
    fp16_decode_split_outer_cta(kh, split, z);
    const int slot = z / max_tok;
    const int t = z - slot * max_tok;
    if (slot >= chunk) return;

    const float* q = q0; float* out = o0; const uint16_t* kc = k0; const uint16_t* vc = v0;
    const long long* at = at0; float* sc = sc0;
    int keys = keys0, sr = sr0, rc = rc0, toks = tok0, stride = str0, splits = sp0, rb = rb0;
    switch (slot) {
        case 0: break;
        case 1: q = q1; out = o1; kc = k1; vc = v1; at = at1; sc = sc1; keys = keys1; sr = sr1; rc = rc1; toks = tok1; stride = str1; splits = sp1; rb = rb1; break;
        case 2: q = q2; out = o2; kc = k2; vc = v2; at = at2; sc = sc2; keys = keys2; sr = sr2; rc = rc2; toks = tok2; stride = str2; splits = sp2; rb = rb2; break;
        default: q = q3; out = o3; kc = k3; vc = v3; at = at3; sc = sc3; keys = keys3; sr = sr3; rc = rc3; toks = tok3; stride = str3; splits = sp3; rb = rb3; break;
    }
    if (t >= toks || split >= splits) return;
    const int room = (sr > 0 && t >= rc) ? sr : keys;
    int n_keys = at ? (int(at[2 * t]) + 1) : (keys - toks + t + 1);
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(t) * size_t(heads) * 256u;
    const size_t rec_off = size_t(t) * size_t(heads) * size_t(stride);
    if constexpr (DirectSplit1) {
        ov_fp16_scan_core<false, true>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, qg_gate, ph128_out,
            ph128_total_rows, rb + t);
    } else {
        ov_fp16_scan_core<false, false>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, nullptr, nullptr, 0, 0);
    }
}

// Wave X41-A: 2-CTA/MP (__launch_bounds__(128, 2)) opt-in alias of ov_fp16_seqs4_scan_kernel
// gated by HERD_MUSA_QSA_FP16_SCAN_2CTA=1 for heterogeneous-batch A/B and residency fallback.
template <bool DirectSplit1>
__global__ void __launch_bounds__(128, 2)
ov_fp16_seqs4_scan_2cta_kernel(int chunk, int max_tok, int heads, int kv_heads, float scale,
                               const float* q0, float* o0, const uint16_t* k0, const uint16_t* v0, const long long* at0,
                               float* sc0, int keys0, int sr0, int rc0, int tok0, int str0, int sp0,
                               const float* q1, float* o1, const uint16_t* k1, const uint16_t* v1, const long long* at1,
                               float* sc1, int keys1, int sr1, int rc1, int tok1, int str1, int sp1,
                               const float* q2, float* o2, const uint16_t* k2, const uint16_t* v2, const long long* at2,
                               float* sc2, int keys2, int sr2, int rc2, int tok2, int str2, int sp2,
                               const float* q3, float* o3, const uint16_t* k3, const uint16_t* v3, const long long* at3,
                               float* sc3, int keys3, int sr3, int rc3, int tok3, int str3, int sp3,
                               const float* __restrict__ qg_gate, void* __restrict__ ph128_out,
                               int ph128_total_rows, int rb0, int rb1, int rb2, int rb3) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, z = 0;
    fp16_decode_split_outer_cta(kh, split, z);
    const int slot = z / max_tok;
    const int t = z - slot * max_tok;
    if (slot >= chunk) return;

    const float* q = q0; float* out = o0; const uint16_t* kc = k0; const uint16_t* vc = v0;
    const long long* at = at0; float* sc = sc0;
    int keys = keys0, sr = sr0, rc = rc0, toks = tok0, stride = str0, splits = sp0, rb = rb0;
    switch (slot) {
        case 0: break;
        case 1: q = q1; out = o1; kc = k1; vc = v1; at = at1; sc = sc1; keys = keys1; sr = sr1; rc = rc1; toks = tok1; stride = str1; splits = sp1; rb = rb1; break;
        case 2: q = q2; out = o2; kc = k2; vc = v2; at = at2; sc = sc2; keys = keys2; sr = sr2; rc = rc2; toks = tok2; stride = str2; splits = sp2; rb = rb2; break;
        default: q = q3; out = o3; kc = k3; vc = v3; at = at3; sc = sc3; keys = keys3; sr = sr3; rc = rc3; toks = tok3; stride = str3; splits = sp3; rb = rb3; break;
    }
    if (t >= toks || split >= splits) return;
    const int room = (sr > 0 && t >= rc) ? sr : keys;
    int n_keys = at ? (int(at[2 * t]) + 1) : (keys - toks + t + 1);
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(t) * size_t(heads) * 256u;
    const size_t rec_off = size_t(t) * size_t(heads) * size_t(stride);
    if constexpr (DirectSplit1) {
        ov_fp16_scan_core<false, true>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, qg_gate, ph128_out,
            ph128_total_rows, rb + t);
    } else {
        ov_fp16_scan_core<false, false>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, nullptr, nullptr, 0, 0);
    }
}

__global__ void __launch_bounds__(256, 4)
ov_fp16_seqs4_merge_kernel(int chunk, int max_tok, int heads,
                           float* o0, const float* sc0, int tok0, int str0, int sp0,
                           float* o1, const float* sc1, int tok1, int str1, int sp1,
                           float* o2, const float* sc2, int tok2, int str2, int sp2,
                           float* o3, const float* sc3, int tok3, int str3, int sp3,
                           const float* __restrict__ qg_gate, void* __restrict__ ph128_out,
                           int ph128_total_rows, int rb0, int rb1, int rb2, int rb3) {
    __shared__ Fp16MergeSmem sm;
    const int head_idx = int(blockIdx.x);
    const int y = int(blockIdx.y);
    const int slot = y / max_tok;
    const int t = y - slot * max_tok;
    if (slot >= chunk) return;

    float* out = o0; const float* sc = sc0; int toks = tok0, stride = str0, splits = sp0, rb = rb0;
    switch (slot) {
        case 0: break;
        case 1: out = o1; sc = sc1; toks = tok1; stride = str1; splits = sp1; rb = rb1; break;
        case 2: out = o2; sc = sc2; toks = tok2; stride = str2; splits = sp2; rb = rb2; break;
        default: out = o3; sc = sc3; toks = tok3; stride = str3; splits = sp3; rb = rb3; break;
    }
    if (t >= toks) return;
    const int row_idx = rb + t;
    const float* rec_h = sc + (size_t(t) * size_t(heads) + size_t(head_idx)) * size_t(stride);
    float* out_h = out + (size_t(t) * size_t(heads) + size_t(head_idx)) * 256u;
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr && ph128_total_rows > 0);
    const float* qg_h = do_ph128
        ? (qg_gate + (size_t(row_idx) * size_t(heads) + size_t(head_idx)) * 512u)
        : nullptr;
    ov_fp16_merge_core(sm, rec_h, out_h, splits, qg_h, do_ph128 ? ph128_out : nullptr,
                       heads, head_idx, do_ph128 ? ph128_total_rows : 0, row_idx);
}

// Wave X35-A: 8-seq merged QSA scan + merge kernels (strict 0-ULP to seqs4; constant-index switch to avoid
// dynamic struct indexing / private memory spills; 0 __shfl*).
struct Fp16Seqs8ScanArgs {
    const float* q[8];
    float* out[8];
    const uint16_t* kc[8];
    const uint16_t* vc[8];
    const long long* at[8];
    float* sc[8];
    int keys[8], sr[8], rc[8], toks[8], stride[8], splits[8], rb[8];
};

struct Fp16Seqs8MergeArgs {
    float* out[8];
    const float* sc[8];
    int toks[8], stride[8], splits[8], rb[8];
};

template <bool DirectSplit1>
__global__ void __launch_bounds__(128, 4)
ov_fp16_seqs8_scan_kernel(int chunk, int max_tok, int heads, int kv_heads, float scale,
                          Fp16Seqs8ScanArgs args,
                          const float* __restrict__ qg_gate, void* __restrict__ ph128_out,
                          int ph128_total_rows) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, z = 0;
    fp16_decode_split_outer_cta(kh, split, z);
    const int slot = z / max_tok;
    const int t = z - slot * max_tok;
    if (slot >= chunk) return;

    const float* q = args.q[0];
    float* out = args.out[0];
    const uint16_t* kc = args.kc[0];
    const uint16_t* vc = args.vc[0];
    const long long* at = args.at[0];
    float* sc = args.sc[0];
    int keys = args.keys[0], sr = args.sr[0], rc = args.rc[0];
    int toks = args.toks[0], stride = args.stride[0], splits = args.splits[0], rb = args.rb[0];
    switch (slot) {
        case 0: break;
        case 1:
            q = args.q[1]; out = args.out[1]; kc = args.kc[1]; vc = args.vc[1]; at = args.at[1]; sc = args.sc[1];
            keys = args.keys[1]; sr = args.sr[1]; rc = args.rc[1]; toks = args.toks[1];
            stride = args.stride[1]; splits = args.splits[1]; rb = args.rb[1];
            break;
        case 2:
            q = args.q[2]; out = args.out[2]; kc = args.kc[2]; vc = args.vc[2]; at = args.at[2]; sc = args.sc[2];
            keys = args.keys[2]; sr = args.sr[2]; rc = args.rc[2]; toks = args.toks[2];
            stride = args.stride[2]; splits = args.splits[2]; rb = args.rb[2];
            break;
        case 3:
            q = args.q[3]; out = args.out[3]; kc = args.kc[3]; vc = args.vc[3]; at = args.at[3]; sc = args.sc[3];
            keys = args.keys[3]; sr = args.sr[3]; rc = args.rc[3]; toks = args.toks[3];
            stride = args.stride[3]; splits = args.splits[3]; rb = args.rb[3];
            break;
        case 4:
            q = args.q[4]; out = args.out[4]; kc = args.kc[4]; vc = args.vc[4]; at = args.at[4]; sc = args.sc[4];
            keys = args.keys[4]; sr = args.sr[4]; rc = args.rc[4]; toks = args.toks[4];
            stride = args.stride[4]; splits = args.splits[4]; rb = args.rb[4];
            break;
        case 5:
            q = args.q[5]; out = args.out[5]; kc = args.kc[5]; vc = args.vc[5]; at = args.at[5]; sc = args.sc[5];
            keys = args.keys[5]; sr = args.sr[5]; rc = args.rc[5]; toks = args.toks[5];
            stride = args.stride[5]; splits = args.splits[5]; rb = args.rb[5];
            break;
        case 6:
            q = args.q[6]; out = args.out[6]; kc = args.kc[6]; vc = args.vc[6]; at = args.at[6]; sc = args.sc[6];
            keys = args.keys[6]; sr = args.sr[6]; rc = args.rc[6]; toks = args.toks[6];
            stride = args.stride[6]; splits = args.splits[6]; rb = args.rb[6];
            break;
        case 7:
            q = args.q[7]; out = args.out[7]; kc = args.kc[7]; vc = args.vc[7]; at = args.at[7]; sc = args.sc[7];
            keys = args.keys[7]; sr = args.sr[7]; rc = args.rc[7]; toks = args.toks[7];
            stride = args.stride[7]; splits = args.splits[7]; rb = args.rb[7];
            break;
        default: break;
    }
    if (t >= toks || split >= splits) return;
    const int room = (sr > 0 && t >= rc) ? sr : keys;
    int n_keys = at ? (int(at[2 * t]) + 1) : (keys - toks + t + 1);
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(t) * size_t(heads) * 256u;
    const size_t rec_off = size_t(t) * size_t(heads) * size_t(stride);
    if constexpr (DirectSplit1) {
        ov_fp16_scan_core<false, true>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, qg_gate, ph128_out,
            ph128_total_rows, rb + t);
    } else {
        ov_fp16_scan_core<false, false>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, nullptr, nullptr, 0, 0);
    }
}

__global__ void __launch_bounds__(256, 4)
ov_fp16_seqs8_merge_kernel(int chunk, int max_tok, int heads,
                           Fp16Seqs8MergeArgs args,
                           const float* __restrict__ qg_gate, void* __restrict__ ph128_out,
                           int ph128_total_rows) {
    __shared__ Fp16MergeSmem sm;
    const int head_idx = int(blockIdx.x);
    const int y = int(blockIdx.y);
    const int slot = y / max_tok;
    const int t = y - slot * max_tok;
    if (slot >= chunk) return;

    float* out = args.out[0];
    const float* sc = args.sc[0];
    int toks = args.toks[0], stride = args.stride[0], splits = args.splits[0], rb = args.rb[0];
    switch (slot) {
        case 0: break;
        case 1:
            out = args.out[1]; sc = args.sc[1]; toks = args.toks[1];
            stride = args.stride[1]; splits = args.splits[1]; rb = args.rb[1];
            break;
        case 2:
            out = args.out[2]; sc = args.sc[2]; toks = args.toks[2];
            stride = args.stride[2]; splits = args.splits[2]; rb = args.rb[2];
            break;
        case 3:
            out = args.out[3]; sc = args.sc[3]; toks = args.toks[3];
            stride = args.stride[3]; splits = args.splits[3]; rb = args.rb[3];
            break;
        case 4:
            out = args.out[4]; sc = args.sc[4]; toks = args.toks[4];
            stride = args.stride[4]; splits = args.splits[4]; rb = args.rb[4];
            break;
        case 5:
            out = args.out[5]; sc = args.sc[5]; toks = args.toks[5];
            stride = args.stride[5]; splits = args.splits[5]; rb = args.rb[5];
            break;
        case 6:
            out = args.out[6]; sc = args.sc[6]; toks = args.toks[6];
            stride = args.stride[6]; splits = args.splits[6]; rb = args.rb[6];
            break;
        case 7:
            out = args.out[7]; sc = args.sc[7]; toks = args.toks[7];
            stride = args.stride[7]; splits = args.splits[7]; rb = args.rb[7];
            break;
        default: break;
    }
    if (t >= toks) return;
    const int row_idx = rb + t;
    const float* rec_h = sc + (size_t(t) * size_t(heads) + size_t(head_idx)) * size_t(stride);
    float* out_h = out + (size_t(t) * size_t(heads) + size_t(head_idx)) * 256u;
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr && ph128_total_rows > 0);
    const float* qg_h = do_ph128
        ? (qg_gate + (size_t(row_idx) * size_t(heads) + size_t(head_idx)) * 512u)
        : nullptr;
    ov_fp16_merge_core(sm, rec_h, out_h, splits, qg_h, do_ph128 ? ph128_out : nullptr,
                       heads, head_idx, do_ph128 ? ph128_total_rows : 0, row_idx);
}

// Wave X11-B: 1-CTA/Q-head 128T half2 0-Split-K + inline PerHead128 direct core.
// Reuses existing Fp16ScanSmem (0 new SMEM struct), eliminates SMEM kbuf/vbuf staging, drops
// barriers from 27 -> 10 per 16-key tile, keeps <= 36 VGPR (4-Wave), 0-shfl/0-ballot/0-atomic/0-LMEM.
__device__ __forceinline__ void ov_fp16_qhead_direct1_core(
    Fp16ScanSmem& sm,
    const float* __restrict__ q_head,
    const uint16_t* __restrict__ kc,
    const uint16_t* __restrict__ vc,
    float* __restrict__ out_head,
    int heads,
    int kv_heads,
    int head_idx,
    int n_keys,
    float scale,
    const float* __restrict__ qg_gate_base,
    void* __restrict__ ph128_out,
    int ph128_total_rows,
    int ph128_row_idx) {
    const int tid = int(threadIdx.x);
    const int gqa = heads / kv_heads;
    const int kh = (gqa == 8) ? (head_idx >> 3) : (head_idx / gqa);
    const float2 q_raw = reinterpret_cast<const float2*>(q_head)[tid];
    const float2 q_val = make_float2(q_raw.x * scale, q_raw.y * scale);
    float2 acc = make_float2(0.0f, 0.0f);

    if (tid == 0) {
        sm.s_ts[0] = make_float2(-INFINITY, 0.0f);
        sm.shrink[0] = 0.0f;
    }

    const size_t kv_step = size_t(kv_heads) * 128u;
    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(kc);
    const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(vc);

#pragma unroll 1
    for (int t0 = 0; t0 < n_keys; t0 += kTileKeys) {
        const int n_tile = min(kTileKeys, n_keys - t0);
        const int n_quads = (n_tile + 3) >> 2;

        // K phase: 4-key ILP coalesced LDG.32 (half2), wave32 __shfl_xor on HIP.
#pragma unroll 1
        for (int q = 0; q < n_quads; ++q) {
            const int k0 = t0 + (q << 2);
            const int u_max = min(4, n_keys - k0);
            const size_t k_off = (size_t(k0) * size_t(kv_heads) + size_t(kh)) * 128u + size_t(tid);
#if !defined(__HIP_PLATFORM_AMD__)
            {
                const float2 kv0 = fp16_unpack_h2(k_u32[k_off]);
                sm.stage.k_phase.red[0][tid] = fmaf(q_val.x, kv0.x, q_val.y * kv0.y);
            }
            if (u_max > 1) {
                const float2 kv1 = fp16_unpack_h2(k_u32[k_off + kv_step]);
                sm.stage.k_phase.red[1][tid] = fmaf(q_val.x, kv1.x, q_val.y * kv1.y);
            }
            if (u_max > 2) {
                const float2 kv2 = fp16_unpack_h2(k_u32[k_off + 2u * kv_step]);
                sm.stage.k_phase.red[2][tid] = fmaf(q_val.x, kv2.x, q_val.y * kv2.y);
            }
            if (u_max > 3) {
                const float2 kv3 = fp16_unpack_h2(k_u32[k_off + 3u * kv_step]);
                sm.stage.k_phase.red[3][tid] = fmaf(q_val.x, kv3.x, q_val.y * kv3.y);
            }
            __syncthreads();
            if (tid < u_max) {
                const float* rrow = sm.stage.k_phase.red[tid];
                const float s0 = fp16_reduce32_sum(rrow + 0);
                const float s1 = fp16_reduce32_sum(rrow + 32);
                const float s2 = fp16_reduce32_sum(rrow + 64);
                const float s3 = fp16_reduce32_sum(rrow + 96);
                sm.weights[(q << 2) + tid][0] = (s0 + s1) + (s2 + s3);
            }
            if (q + 1 < n_quads) {
                __syncthreads();
            }
#else
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            {
                const float2 kv0 = fp16_unpack_h2(k_u32[k_off]);
                d0 = fmaf(q_val.x, kv0.x, q_val.y * kv0.y);
            }
            if (u_max > 1) {
                const float2 kv1 = fp16_unpack_h2(k_u32[k_off + kv_step]);
                d1 = fmaf(q_val.x, kv1.x, q_val.y * kv1.y);
            }
            if (u_max > 2) {
                const float2 kv2 = fp16_unpack_h2(k_u32[k_off + 2u * kv_step]);
                d2 = fmaf(q_val.x, kv2.x, q_val.y * kv2.y);
            }
            if (u_max > 3) {
                const float2 kv3 = fp16_unpack_h2(k_u32[k_off + 3u * kv_step]);
                d3 = fmaf(q_val.x, kv3.x, q_val.y * kv3.y);
            }
            d0 = fp16_hip_wave32_sum(d0);
            if (u_max > 1) d1 = fp16_hip_wave32_sum(d1);
            if (u_max > 2) d2 = fp16_hip_wave32_sum(d2);
            if (u_max > 3) d3 = fp16_hip_wave32_sum(d3);
            if ((tid & 31) == 0) {
                const int w = tid >> 5;
                sm.stage.k_phase.red[0][w] = d0;
                if (u_max > 1) sm.stage.k_phase.red[1][w] = d1;
                if (u_max > 2) sm.stage.k_phase.red[2][w] = d2;
                if (u_max > 3) sm.stage.k_phase.red[3][w] = d3;
            }
            __syncthreads();
            if (tid < u_max) {
                const float* rrow = sm.stage.k_phase.red[tid];
                sm.weights[(q << 2) + tid][0] = (rrow[0] + rrow[1]) + (rrow[2] + rrow[3]);
            }
            if (q + 1 < n_quads) {
                __syncthreads();
            }
#endif
        }

        // Online Softmax: wave32 __shfl_xor on HIP, 0-shfl on MUSA.
#if !defined(__HIP_PLATFORM_AMD__)
        __syncthreads();
        if (tid == 0) {
            float tmax = -INFINITY;
#pragma unroll 1
            for (int k = 0; k < n_tile; ++k) {
                tmax = fmaxf(tmax, sm.weights[k][0]);
            }
            const float old_top = sm.s_ts[0].x;
            const float old_sum = sm.s_ts[0].y;
            const float new_top = fmaxf(old_top, tmax);
            const float sh = (old_sum > 0.0f && isfinite(new_top)) ? fp16_expf(old_top - new_top) : 0.0f;
            sm.shrink[0] = sh;
            sm.s_ts[0].x = new_top;
        }
        __syncthreads();
        {
            const float top = sm.s_ts[0].x;
            const float sh = sm.shrink[0];
            acc.x *= sh;
            acc.y *= sh;
            if (tid < n_tile) {
                const float sc_val = sm.weights[tid][0];
                sm.weights[tid][1] = (isfinite(top) && isfinite(sc_val)) ? fp16_expf(sc_val - top) : 0.0f;
            }
        }
        __syncthreads();
        if (tid == 0) {
            float tsum = 0.0f;
#pragma unroll 1
            for (int k = 0; k < n_tile; ++k) {
                tsum += sm.weights[k][1];
            }
            sm.s_ts[0].y = sm.s_ts[0].y * sm.shrink[0] + tsum;
        }
#else
        __syncthreads();
        if (tid < 32) {
            const float sc_val = (tid < n_tile) ? sm.weights[tid][0] : -INFINITY;
            const float tmax = fp16_hip_sub16_max(sc_val);
            const float old_top = sm.s_ts[0].x;
            const float old_sum = sm.s_ts[0].y;
            const float new_top = fmaxf(old_top, tmax);
            const float sh = (old_sum > 0.0f && isfinite(new_top)) ? fp16_expf(old_top - new_top) : 0.0f;
            const float w = (tid < n_tile && isfinite(new_top) && isfinite(sc_val))
                ? fp16_expf(sc_val - new_top) : 0.0f;
            if (tid < n_tile) sm.weights[tid][1] = w;
            const float tsum = fp16_hip_sub16_sum(w);
            if (tid == 0) {
                sm.shrink[0] = sh;
                sm.s_ts[0].x = new_top;
                sm.s_ts[0].y = old_sum * sh + tsum;
            }
        }
        __syncthreads();
        {
            const float sh = sm.shrink[0];
            acc.x *= sh;
            acc.y *= sh;
        }
#endif

        // V phase: 0 SMEM vbuf, 0 barriers, coalesced LDG.32 (half2).
        size_t v_off = (size_t(t0) * size_t(kv_heads) + size_t(kh)) * 128u + size_t(tid);
#pragma unroll 1
        for (int k = 0; k < n_tile; ++k) {
            const float w = sm.weights[k][1];
            const float2 vv = fp16_unpack_h2(v_u32[v_off]);
            acc.x = fmaf(w, vv.x, acc.x);
            acc.y = fmaf(w, vv.y, acc.y);
            v_off += kv_step;
        }
    }

    __syncthreads();
    const float sum_val = (n_keys > 0) ? sm.s_ts[0].y : 0.0f;
    const float inv_sum = (sum_val > 0.0f) ? fp16_rcpf(sum_val) : 0.0f;
    acc.x *= inv_sum;
    acc.y *= inv_sum;

    const bool do_ph128 = (qg_gate_base != nullptr && ph128_out != nullptr && ph128_total_rows > 0);
    if (do_ph128) {
        const float* qg_h = qg_gate_base +
            (size_t(ph128_row_idx) * size_t(heads) + size_t(head_idx)) * 512u + 256u;
        const float2 gv = reinterpret_cast<const float2*>(qg_h)[tid];
        acc.x *= fp16_sigmoidf(gv.x);
        acc.y *= fp16_sigmoidf(gv.y);

        const int grp = tid >> 6;
#if !defined(__HIP_PLATFORM_AMD__)
        float* s_red = &sm.stage.k_phase.red[0][0];
        s_red[tid] = fmaxf(fabsf(acc.x), fabsf(acc.y));
        __syncthreads();
        if (tid < 2) {
            const float m0 = fp16_reduce32_max(s_red + (tid << 6));
            const float m1 = fp16_reduce32_max(s_red + (tid << 6) + 32);
            sm.shrink[tid] = fmaxf(m0, m1);
        }
        __syncthreads();
        const float am = sm.shrink[grp];
#else
        {
            const float wmax = fp16_hip_wave32_max(fmaxf(fabsf(acc.x), fabsf(acc.y)));
            if ((tid & 31) == 0) sm.shrink[tid >> 5] = wmax;
        }
        __syncthreads();
        const int g2 = grp << 1;
        const float am = fmaxf(sm.shrink[g2], sm.shrink[g2 + 1]);
#endif
        const bool nz = (am > 0.0f);
        const float q_inv = nz ? (127.0f / am) : 0.0f;
        auto quant1 = [&](float v) -> uint32_t {
            int qi = fp16_float2int_rn(v * q_inv);
            qi = max(-127, min(127, qi));
            return uint32_t(qi + 128);
        };
        const uint32_t b0 = quant1(acc.x);
        const uint32_t b1 = quant1(acc.y);
        const uint16_t packed16 = static_cast<uint16_t>(b0 | (b1 << 8));

        const size_t n_in_ph = size_t(heads) * 256u;
        uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(
            base_u8 + size_t(ph128_row_idx) * n_in_ph + size_t(head_idx) * 256u);
        dst16[tid] = packed16;

#if !defined(__HIP_PLATFORM_AMD__)
        uint32_t* s_u = reinterpret_cast<uint32_t*>(s_red);
        s_u[tid] = b0 + b1;
        __syncthreads();
        if (tid < 2) {
            const uint32_t tot_u =
                fp16_reduce32_sum_u32(s_u + (tid << 6)) +
                fp16_reduce32_sum_u32(s_u + (tid << 6) + 32);
            const size_t n_heads_ph = size_t(heads) * 2u;
            float* h_scale = reinterpret_cast<float*>(
                base_u8 + size_t(ph128_total_rows) * n_in_ph);
            int32_t* h_bias = reinterpret_cast<int32_t*>(
                base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
            const size_t slot = size_t(ph128_row_idx) * n_heads_ph + size_t(head_idx) * 2u + size_t(tid);
            const float hsc = (sm.shrink[tid] > 0.0f) ? (sm.shrink[tid] * (1.0f / 127.0f)) : 0.0f;
            h_scale[slot] = hsc;
            h_bias[slot] = int32_t(131072u - (tot_u << 3));
        }
#else
        uint32_t* s_u = reinterpret_cast<uint32_t*>(&sm.stage.k_phase.red[0][0]);
        {
            const uint32_t wsum = fp16_hip_wave32_sum_u32(b0 + b1);
            if ((tid & 31) == 0) s_u[tid >> 5] = wsum;
        }
        __syncthreads();
        if (tid < 2) {
            const uint32_t tot_u = s_u[tid * 2] + s_u[tid * 2 + 1];
            const float am_grp = fmaxf(sm.shrink[tid * 2], sm.shrink[tid * 2 + 1]);
            const size_t n_heads_ph = size_t(heads) * 2u;
            float* h_scale = reinterpret_cast<float*>(
                base_u8 + size_t(ph128_total_rows) * n_in_ph);
            int32_t* h_bias = reinterpret_cast<int32_t*>(
                base_u8 + size_t(ph128_total_rows) * (n_in_ph + n_heads_ph * sizeof(float)));
            const size_t slot = size_t(ph128_row_idx) * n_heads_ph + size_t(head_idx) * 2u + size_t(tid);
            const float hsc = (am_grp > 0.0f) ? (am_grp * (1.0f / 127.0f)) : 0.0f;
            h_scale[slot] = hsc;
            h_bias[slot] = int32_t(131072u - (tot_u << 3));
        }
#endif
        return;
    }

    reinterpret_cast<float2*>(out_head)[tid] = acc;
}

__global__ void __launch_bounds__(128, 4)
ov_fp16_dense_direct1_qhead_kernel(const float* __restrict__ query,
                                   const uint16_t* __restrict__ k_fp16,
                                   const uint16_t* __restrict__ v_fp16,
                                   float* __restrict__ output,
                                   int heads,
                                   int kv_heads,
                                   long long pos,
                                   const long long* __restrict__ at,
                                   int room,
                                   int first_tok,
                                   int tokens,
                                   bool whole,
                                   float scale,
                                   const float* __restrict__ qg_gate,
                                   void* __restrict__ ph128_out) {
    __shared__ Fp16ScanSmem sm;
    const int head_idx = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int row_idx = first_tok + t;
    const long long key_last = at
        ? (whole ? at[2 * (tokens - 1)] : at[2 * row_idx])
        : (pos + (whole ? (tokens - 1) : row_idx));
    int n_keys = int(key_last) + 1;
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t h_off = (size_t(row_idx) * size_t(heads) + size_t(head_idx)) * 256u;
    ov_fp16_qhead_direct1_core(
        sm,
        query + h_off,
        k_fp16,
        v_fp16,
        output + h_off,
        heads, kv_heads, head_idx, n_keys, scale,
        qg_gate, ph128_out, tokens, row_idx);
}

__global__ void __launch_bounds__(128, 4)
ov_fp16_seqs4_direct1_qhead_kernel(int chunk, int max_tok, int heads, int kv_heads, float scale,
                                   const float* q0, float* o0, const uint16_t* k0, const uint16_t* v0, const long long* at0,
                                   int keys0, int sr0, int rc0, int tok0,
                                   const float* q1, float* o1, const uint16_t* k1, const uint16_t* v1, const long long* at1,
                                   int keys1, int sr1, int rc1, int tok1,
                                   const float* q2, float* o2, const uint16_t* k2, const uint16_t* v2, const long long* at2,
                                   int keys2, int sr2, int rc2, int tok2,
                                   const float* q3, float* o3, const uint16_t* k3, const uint16_t* v3, const long long* at3,
                                   int keys3, int sr3, int rc3, int tok3,
                                   const float* __restrict__ qg_gate, void* __restrict__ ph128_out,
                                   int ph128_total_rows, int rb0, int rb1, int rb2, int rb3) {
    __shared__ Fp16ScanSmem sm;
    const int head_idx = int(blockIdx.x);
    const int y = int(blockIdx.y);
    const int slot = y / max_tok;
    const int t = y - slot * max_tok;
    if (slot >= chunk) return;

    const float* q = q0; float* out = o0; const uint16_t* kc = k0; const uint16_t* vc = v0;
    const long long* at = at0;
    int keys = keys0, sr = sr0, rc = rc0, toks = tok0, rb = rb0;
    switch (slot) {
        case 0: break;
        case 1: q = q1; out = o1; kc = k1; vc = v1; at = at1; keys = keys1; sr = sr1; rc = rc1; toks = tok1; rb = rb1; break;
        case 2: q = q2; out = o2; kc = k2; vc = v2; at = at2; keys = keys2; sr = sr2; rc = rc2; toks = tok2; rb = rb2; break;
        default: q = q3; out = o3; kc = k3; vc = v3; at = at3; keys = keys3; sr = sr3; rc = rc3; toks = tok3; rb = rb3; break;
    }
    if (t >= toks) return;
    const int room = (sr > 0 && t >= rc) ? sr : keys;
    int n_keys = at ? (int(at[2 * t]) + 1) : (keys - toks + t + 1);
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t h_off = (size_t(t) * size_t(heads) + size_t(head_idx)) * 256u;
    ov_fp16_qhead_direct1_core(
        sm,
        q + h_off,
        kc,
        vc,
        out + h_off,
        heads, kv_heads, head_idx, n_keys, scale,
        qg_gate, ph128_out, ph128_total_rows, rb + t);
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct OvFp16Seqs8Args {
    const float* q[8];
    float* o[8];
    const uint16_t* k[8];
    const uint16_t* v[8];
    const long long* at[8];
    float* sc[8];
    const float* qg_gate;
    void* ph128_out;
    int keys[8];
    int sr[8];
    int rc[8];
    int tok[8];
    int str[8];
    int sp[8];
    int rb[8];
    int chunk;
    int max_tok;
    int heads;
    int kv_heads;
    float scale;
    int ph128_total_rows;
};
static_assert(sizeof(OvFp16Seqs8Args) <= 1024u, "OvFp16Seqs8Args must stay <= 1024 B");

template <bool DirectSplit1>
__global__ void __launch_bounds__(128, 16)
ov_fp16_seqs8_scan_hip_kernel(OvFp16Seqs8Args args) {
    __shared__ Fp16ScanSmem sm;
    const int kh = int(blockIdx.x);
    const int split = int(blockIdx.y);
    const int z = int(blockIdx.z);
    const int slot = z / args.max_tok;
    const int t = z - slot * args.max_tok;
    if (slot >= args.chunk) return;

    const int toks = args.tok[slot];
    const int splits = args.sp[slot];
    if (t >= toks || split >= splits) return;

    const float* q = args.q[slot];
    float* out = args.o[slot];
    const uint16_t* kc = args.k[slot];
    const uint16_t* vc = args.v[slot];
    const long long* at = args.at[slot];
    float* sc = args.sc[slot];
    const int keys = args.keys[slot];
    const int sr = args.sr[slot];
    const int rc = args.rc[slot];
    const int stride = args.str[slot];
    const int rb = args.rb[slot];

    const int room = (sr > 0 && t >= rc) ? sr : keys;
    int n_keys = at ? (int(at[2 * t]) + 1) : (keys - toks + t + 1);
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(t) * size_t(args.heads) * 256u;
    const size_t rec_off = size_t(t) * size_t(args.heads) * size_t(stride);
    if constexpr (DirectSplit1) {
        ov_fp16_scan_core<false, true>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            args.heads, args.kv_heads, kh, split, splits, stride, n_keys, args.scale,
            nullptr, args.qg_gate, args.ph128_out,
            args.ph128_total_rows, rb + t);
    } else {
        ov_fp16_scan_core<false, false>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            args.heads, args.kv_heads, kh, split, splits, stride, n_keys, args.scale,
            nullptr, nullptr, nullptr, 0, 0);
    }
}

__global__ void __launch_bounds__(256, 4)
ov_fp16_seqs8_merge_hip_kernel(OvFp16Seqs8Args args) {
    __shared__ Fp16MergeSmem sm;
    const int head_idx = int(blockIdx.x);
    const int y = int(blockIdx.y);
    const int slot = y / args.max_tok;
    const int t = y - slot * args.max_tok;
    if (slot >= args.chunk) return;

    const int toks = args.tok[slot];
    if (t >= toks) return;

    float* out = args.o[slot];
    const float* sc = args.sc[slot];
    const int stride = args.str[slot];
    const int splits = args.sp[slot];
    const int row_idx = args.rb[slot] + t;
    const float* rec_h = sc + (size_t(t) * size_t(args.heads) + size_t(head_idx)) * size_t(stride);
    float* out_h = out + (size_t(t) * size_t(args.heads) + size_t(head_idx)) * 256u;
    const bool do_ph128 = (args.qg_gate != nullptr && args.ph128_out != nullptr && args.ph128_total_rows > 0);
    const float* qg_h = do_ph128
        ? (args.qg_gate + (size_t(row_idx) * size_t(args.heads) + size_t(head_idx)) * 512u)
        : nullptr;
    ov_fp16_merge_core(sm, rec_h, out_h, splits, qg_h, do_ph128 ? args.ph128_out : nullptr,
                       args.heads, head_idx, do_ph128 ? args.ph128_total_rows : 0, row_idx);
}

__global__ void __launch_bounds__(128, 4)
ov_fp16_seqs8_direct1_qhead_hip_kernel(OvFp16Seqs8Args args) {
    __shared__ Fp16ScanSmem sm;
    const int head_idx = int(blockIdx.x);
    const int y = int(blockIdx.y);
    const int slot = y / args.max_tok;
    const int t = y - slot * args.max_tok;
    if (slot >= args.chunk) return;

    const int toks = args.tok[slot];
    if (t >= toks) return;

    const float* q = args.q[slot];
    float* out = args.o[slot];
    const uint16_t* kc = args.k[slot];
    const uint16_t* vc = args.v[slot];
    const long long* at = args.at[slot];
    const int keys = args.keys[slot];
    const int sr = args.sr[slot];
    const int rc = args.rc[slot];
    const int rb = args.rb[slot];

    const int room = (sr > 0 && t >= rc) ? sr : keys;
    int n_keys = at ? (int(at[2 * t]) + 1) : (keys - toks + t + 1);
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t h_off = (size_t(t) * size_t(args.heads) + size_t(head_idx)) * 256u;
    ov_fp16_qhead_direct1_core(
        sm,
        q + h_off,
        kc,
        vc,
        out + h_off,
        args.heads, args.kv_heads, head_idx, n_keys, args.scale,
        args.qg_gate, args.ph128_out, args.ph128_total_rows, rb + t);
}
#endif

}  // namespace

// ---------------------------------------------------------------------------
// 5. Public Host APIs
// ---------------------------------------------------------------------------

inline int calc_fp16_split_count(int bound, int max_splits) noexcept {
    const int cap = std::min(kFp16MaxSplits, max_splits);
    if (cap <= 1 || bound <= 0) return 1;
    const int env_step = fp16_split_step_env();
    if (env_step > 0) {
        return std::max(1, std::min(cap, (bound - 1) / env_step + 1));
    }
    if (bound <= 64) return 1;
    // Wave X7-B3 (X7-0 S80 A/B verified): step-32 up to bound<=2560 gives 40 splits @ 1280 and 64-split
    // zero-tail-wave @ 2051/2200 (all 4 batch cases faster: -23..-118 us/beat, b2_288 +9.5, b2_1280 +9.8, b4_mix +7.4).
    if (bound <= 2560) return std::max(1, std::min(cap, (bound - 1) / 32 + 1));
    return std::max(1, std::min(cap, (bound - 1) / 64 + 1));
}

inline int calc_fp16_seqs_split_count(int bound, int max_splits, int seq_count) noexcept {
    const int cap = std::min(kFp16MaxSplits, max_splits);
    if (cap <= 1 || bound <= 0) return 1;
    const int env_step = fp16_split_step_env();
    if (env_step > 0) {
        return std::max(1, std::min(cap, (bound - 1) / env_step + 1));
    }
    if (seq_count >= 8 && fp16_seqs_step64_enabled()) {
        if (bound <= 64) return 1;
        return std::max(1, std::min(cap, (bound - 1) / 64 + 1));
    }
    return calc_fp16_split_count(bound, max_splits);
}

int calc_fp16_splits(int bound, int max_splits) noexcept {
    return calc_fp16_split_count(bound, max_splits);
}

// Wave X63 D2-2: Wave-aligned split-K capper for dense multi-row decode (rows=2/3/4) on 32-MP mp_21.
// Leaves calc_fp16_split_count / calc_fp16_splits untouched so existing token-independent contracts hold.
// When HERD_MUSA_QSA_FP16_WAVE_CAP=1, trims small tail-wave spills (<= 1.5 waves, i.e. <= 192 CTAs)
// back down to 1 full wave (128 CTAs = 32 MPs * 4 CTAs/MP) provided per-split keys stay <= 64.
inline int calc_fp16_wave_capped_splits(int bound, int max_splits, int kv_heads, int total_rows) noexcept {
    const int base = calc_fp16_split_count(bound, max_splits);
    if (!fp16_wave_cap_enabled() || base <= 1 || kv_heads <= 0 || total_rows <= 1 || bound > 1024) {
        return base;
    }
    constexpr int kMp21WaveCtas = 128;
    constexpr int kMaxTailWaveCtas = kMp21WaveCtas + (kMp21WaveCtas / 2);
    const int ctas_per_split = kv_heads * total_rows;
    if (ctas_per_split <= 0) return base;
    const int wave1 = std::max(1, kMp21WaveCtas / ctas_per_split);
    const int total_ctas = ctas_per_split * base;
    if (base > wave1 && total_ctas <= kMaxTailWaveCtas && bound <= wave1 * 64) {
        return std::max(1, std::min(base, wave1));
    }
    return base;
}

void q4_prep_fp16_musa(const float* qg, const float* kraw, const float* vraw,
                       const float* q_norm, const float* k_norm,
                       float* q_out,
                       uint16_t* k_fp16, uint16_t* v_fp16,
                       const float* idx_kraw, const float* idx_k_norm,
                       float* idx_raw_ring, float* idx_pool,
                       int idx_block, int n_rot, float theta_scale,
                       long long pos, long long turn0, float eps,
                       const long long* at, void* stream,
                       int n_head, int n_kv,
                       const float* idx_qraw, const float* idx_q_norm,
                       float* idx_q_out, int idx_heads) {
    if (!qg || !kraw || !vraw || !q_out || !k_fp16 || !v_fp16 || n_rot < 0 || n_rot > kHeadDim || (n_rot & 1)) {
        std::fprintf(stderr, "QSA-FP16: invalid q4_prep_fp16_musa arguments\n");
        std::abort();
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    const bool has_idx_q = (idx_qraw && idx_q_out && idx_heads > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? idx_heads : 0));
    const hipStream_t st = fp16_stream(stream);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    fp16_dispatch_heads(n_head, n_kv, "q4_prep_fp16_musa", [&](auto h_c, auto kv_c) {
        constexpr int NH = decltype(h_c)::value;
        constexpr int NKV = decltype(kv_c)::value;
        q4_prep_fp16_musa_kernel<NH, NKV><<<dim3(n_ctas), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, pos, turn0, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0);
    });
#else
    const bool is_half = fp16_heads_is_half(n_head, n_kv, "q4_prep_fp16_musa");
    if (is_half) {
        q4_prep_fp16_musa_kernel<8, 1><<<dim3(n_ctas), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, pos, turn0, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0);
    } else {
        q4_prep_fp16_musa_kernel<16, 2><<<dim3(n_ctas), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, pos, turn0, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0);
    }
#endif
    fp16_check("q4_prep_fp16_musa");
}

void q4_prep_fp16_window_musa(const float* qg, const float* kraw, const float* vraw,
                              const float* q_norm, const float* k_norm,
                              float* q_out,
                              uint16_t* k_fp16, uint16_t* v_fp16,
                              const float* idx_kraw, const float* idx_k_norm,
                              float* idx_raw_ring, float* idx_pool,
                              int idx_block, int n_rot, float theta_scale,
                              long long pos, long long turn0, int rows, float eps,
                              const long long* at, void* stream,
                              int n_head, int n_kv,
                              const float* idx_qraw, const float* idx_q_norm,
                              float* idx_q_out, int idx_heads,
                              bool idx_q_last_only) {
    if (!qg || !kraw || !vraw || !q_out || !k_fp16 || !v_fp16 || rows < 1 || rows > 8 ||
        n_rot < 0 || n_rot > kHeadDim || (n_rot & 1)) {
        std::fprintf(stderr, "QSA-FP16: invalid q4_prep_fp16_window_musa arguments\n");
        std::abort();
    }
    if (rows == 1) {
        q4_prep_fp16_musa(qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
                          idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                          n_rot, theta_scale, pos, turn0, eps, at, stream, n_head, n_kv,
                          idx_qraw, idx_q_norm, idx_q_out, idx_heads);
        return;
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    const bool has_idx_q = (idx_qraw && idx_q_out && idx_heads > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? idx_heads : 0));
    const hipStream_t st = fp16_stream(stream);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    fp16_dispatch_heads(n_head, n_kv, "q4_prep_fp16_window_musa", [&](auto h_c, auto kv_c) {
        constexpr int NH = decltype(h_c)::value;
        constexpr int NKV = decltype(kv_c)::value;
        q4_prep_fp16_window_musa_kernel<NH, NKV><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, pos, turn0, rows, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0, idx_q_last_only ? 1 : 0);
    });
#else
    const bool is_half = fp16_heads_is_half(n_head, n_kv, "q4_prep_fp16_window_musa");
    if (is_half) {
        q4_prep_fp16_window_musa_kernel<8, 1><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, pos, turn0, rows, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0, idx_q_last_only ? 1 : 0);
    } else {
        q4_prep_fp16_window_musa_kernel<16, 2><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, pos, turn0, rows, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0, idx_q_last_only ? 1 : 0);
    }
#endif
    fp16_check("q4_prep_fp16_window_musa");
}

void q4_prep_fp16_rows_host_musa(const float* qg, const float* kraw, const float* vraw,
                                 const float* q_norm, const float* k_norm,
                                 float* q_out,
                                 const Fp16RowCaches& kc, const Fp16RowCaches& vc,
                                 const float* idx_kraw, const float* idx_k_norm,
                                 const Fp16IdxRowPtrs& idx_rows,
                                 int idx_block, int n_rot, float theta_scale, float eps,
                                 int rows, const long long* at, void* stream,
                                 int n_head, int n_kv,
                                 const float* idx_qraw, const float* idx_q_norm,
                                 float* idx_q_out, int idx_heads) {
    if (!qg || !kraw || !vraw || !q_out || !at || rows < 1 || rows > Fp16RowCaches::kMax ||
        n_rot < 0 || n_rot > kHeadDim || (n_rot & 1)) {
        std::fprintf(stderr, "QSA-FP16: invalid q4_prep_fp16_rows_host_musa arguments\n");
        std::abort();
    }
    for (int r = 0; r < rows; ++r) {
        if (!kc.ptr[r] || !vc.ptr[r]) {
            std::fprintf(stderr, "QSA-FP16: null kv cache pointer in q4_prep_fp16_rows_host_musa\n");
            std::abort();
        }
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    const bool has_idx_q = (idx_qraw && idx_q_out && idx_heads > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? idx_heads : 0));
    const size_t qg_stride = size_t(n_head) * 512u;
    const size_t kv_stride = size_t(n_kv) * 256u;
    const size_t q_stride = size_t(n_head) * 256u;
    const size_t iq_stride = has_idx_q ? (size_t(idx_heads) * kIdxDim) : 0u;
    const hipStream_t st = fp16_stream(stream);

#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
    const bool is_half = fp16_heads_is_half(n_head, n_kv, "q4_prep_fp16_rows_host_musa");
    for (int off = 0; off < rows;) {
        int chunk = std::min(4, rows - off);
        // Never split a same-sequence pair across chunk boundaries so prev_same sees its mate.
        if (idx_kraw && idx_block > 0 && chunk == 4 && off + 4 < rows &&
            idx_rows.raw_ring[off + 3] != nullptr &&
            idx_rows.raw_ring[off + 3] == idx_rows.raw_ring[off + 4]) {
            chunk = 3;
        }
        auto pick_kc = [&](int i) -> uint16_t* { return (i < chunk) ? kc.ptr[off + i] : kc.ptr[off]; };
        auto pick_vc = [&](int i) -> uint16_t* { return (i < chunk) ? vc.ptr[off + i] : vc.ptr[off]; };
        auto pick_rr = [&](int i) -> float* { return (i < chunk) ? idx_rows.raw_ring[off + i] : nullptr; };
        auto pick_pl = [&](int i) -> float* { return (i < chunk) ? idx_rows.pool[off + i] : nullptr; };
        const float* iq_in_off = has_idx_q ? (idx_qraw + size_t(off) * iq_stride) : nullptr;
        float* iq_out_off = has_idx_q ? (idx_q_out + size_t(off) * iq_stride) : nullptr;
        if (is_half) {
            q4_prep_fp16_rows_host4_musa_kernel<8, 1><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(
                qg + size_t(off) * qg_stride,
                kraw + size_t(off) * kv_stride,
                vraw + size_t(off) * kv_stride,
                q_norm, k_norm,
                q_out + size_t(off) * q_stride,
                pick_kc(0), pick_vc(0), pick_kc(1), pick_vc(1),
                pick_kc(2), pick_vc(2), pick_kc(3), pick_vc(3),
                idx_kraw ? (idx_kraw + size_t(off) * kIdxDim) : nullptr,
                idx_k_norm,
                pick_rr(0), pick_pl(0), pick_rr(1), pick_pl(1),
                pick_rr(2), pick_pl(2), pick_rr(3), pick_pl(3),
                idx_block, n_rot, theta_scale, eps, at + 2 * off,
                iq_in_off, idx_q_norm, iq_out_off, has_idx_q ? idx_heads : 0);
        } else {
            q4_prep_fp16_rows_host4_musa_kernel<16, 2><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(
                qg + size_t(off) * qg_stride,
                kraw + size_t(off) * kv_stride,
                vraw + size_t(off) * kv_stride,
                q_norm, k_norm,
                q_out + size_t(off) * q_stride,
                pick_kc(0), pick_vc(0), pick_kc(1), pick_vc(1),
                pick_kc(2), pick_vc(2), pick_kc(3), pick_vc(3),
                idx_kraw ? (idx_kraw + size_t(off) * kIdxDim) : nullptr,
                idx_k_norm,
                pick_rr(0), pick_pl(0), pick_rr(1), pick_pl(1),
                pick_rr(2), pick_pl(2), pick_rr(3), pick_pl(3),
                idx_block, n_rot, theta_scale, eps, at + 2 * off,
                iq_in_off, idx_q_norm, iq_out_off, has_idx_q ? idx_heads : 0);
        }
        off += chunk;
    }
#else
    fp16_dispatch_heads(n_head, n_kv, "q4_prep_fp16_rows_host_musa", [](auto, auto) {});
    for (int off = 0; off < rows;) {
        const bool use_host16 = (rows - off > 4);
        if (!use_host16) {
            int chunk = std::min(4, rows - off);
            // Never split a same-sequence pair across chunk boundaries so prev_same sees its mate.
            if (idx_kraw && idx_block > 0 && chunk == 4 && off + 4 < rows &&
                idx_rows.raw_ring[off + 3] != nullptr &&
                idx_rows.raw_ring[off + 3] == idx_rows.raw_ring[off + 4]) {
                chunk = 3;
            }
            auto pick_kc = [&](int i) -> uint16_t* { return (i < chunk) ? kc.ptr[off + i] : kc.ptr[off]; };
            auto pick_vc = [&](int i) -> uint16_t* { return (i < chunk) ? vc.ptr[off + i] : vc.ptr[off]; };
            auto pick_rr = [&](int i) -> float* { return (i < chunk) ? idx_rows.raw_ring[off + i] : nullptr; };
            auto pick_pl = [&](int i) -> float* { return (i < chunk) ? idx_rows.pool[off + i] : nullptr; };
            const float* iq_in_off = has_idx_q ? (idx_qraw + size_t(off) * iq_stride) : nullptr;
            float* iq_out_off = has_idx_q ? (idx_q_out + size_t(off) * iq_stride) : nullptr;
            fp16_dispatch_heads(n_head, n_kv, "q4_prep_fp16_rows_host_musa", [&](auto h_c, auto kv_c) {
                constexpr int NH = decltype(h_c)::value;
                constexpr int NKV = decltype(kv_c)::value;
                q4_prep_fp16_rows_host4_musa_kernel<NH, NKV><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(
                    qg + size_t(off) * qg_stride,
                    kraw + size_t(off) * kv_stride,
                    vraw + size_t(off) * kv_stride,
                    q_norm, k_norm,
                    q_out + size_t(off) * q_stride,
                    pick_kc(0), pick_vc(0), pick_kc(1), pick_vc(1),
                    pick_kc(2), pick_vc(2), pick_kc(3), pick_vc(3),
                    idx_kraw ? (idx_kraw + size_t(off) * kIdxDim) : nullptr,
                    idx_k_norm,
                    pick_rr(0), pick_pl(0), pick_rr(1), pick_pl(1),
                    pick_rr(2), pick_pl(2), pick_rr(3), pick_pl(3),
                    idx_block, n_rot, theta_scale, eps, at + 2 * off,
                    iq_in_off, idx_q_norm, iq_out_off, has_idx_q ? idx_heads : 0);
            });
            off += chunk;
            continue;
        }
        int chunk = std::min(16, rows - off);
        // Never split a same-sequence group across chunk boundaries so prev_idx sees its mate.
        if (has_idx_k && chunk == 16 && off + 16 < rows &&
            idx_rows.raw_ring[off + 15] != nullptr &&
            idx_rows.raw_ring[off + 15] == idx_rows.raw_ring[off + 16]) {
            int cut = chunk - 1;
            while (cut > 0 && idx_rows.raw_ring[off + cut - 1] == idx_rows.raw_ring[off + 16]) --cut;
            if (cut > 0) chunk = cut;
        }
        Q4PrepFp16Rows16Args args{};
        args.qg = qg + size_t(off) * qg_stride;
        args.kraw = kraw + size_t(off) * kv_stride;
        args.vraw = vraw + size_t(off) * kv_stride;
        args.q_norm = q_norm;
        args.k_norm = k_norm;
        args.q_out = q_out + size_t(off) * q_stride;
        args.idx_kraw = idx_kraw ? (idx_kraw + size_t(off) * kIdxDim) : nullptr;
        args.idx_k_norm = idx_k_norm;
        args.at = at + 2 * off;
        args.idx_qraw = has_idx_q ? (idx_qraw + size_t(off) * iq_stride) : nullptr;
        args.idx_q_norm = idx_q_norm;
        args.idx_q_out = has_idx_q ? (idx_q_out + size_t(off) * iq_stride) : nullptr;
        for (int i = 0; i < 16; ++i) {
            args.kc[i] = (i < chunk) ? kc.ptr[off + i] : kc.ptr[off];
            args.vc[i] = (i < chunk) ? vc.ptr[off + i] : vc.ptr[off];
            args.rr[i] = (i < chunk) ? idx_rows.raw_ring[off + i] : nullptr;
            args.pl[i] = (i < chunk) ? idx_rows.pool[off + i] : nullptr;
        }
        args.idx_block = idx_block;
        args.n_rot = n_rot;
        args.theta_scale = theta_scale;
        args.eps = eps;
        args.idx_heads = has_idx_q ? idx_heads : 0;
        args.rows = chunk;
        if (n_head == 8 && n_kv == 1) {
            q4_prep_fp16_rows_host16_hip_kernel<8, 1><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(args);
        } else if (n_head == 16 && n_kv == 2) {
            q4_prep_fp16_rows_host16_hip_kernel<16, 2><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(args);
        } else if (n_head == 6 && n_kv == 1) {
            q4_prep_fp16_rows_host16_hip_kernel<6, 1><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(args);
        } else if (n_head == 4 && n_kv == 2) {
            q4_prep_fp16_rows_host16_hip_kernel<4, 2><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(args);
        }
        off += chunk;
    }
#endif
    fp16_check("q4_prep_fp16_rows_host_musa");
}

void store_fp16_musa(const float* k_in, const float* v_in,
                     uint16_t* k_fp16, uint16_t* v_fp16,
                     int width, int64_t pos, int rows,
                     const long long* at, void* stream) {
    if (rows <= 0) return;
    if (!k_in || !v_in || !k_fp16 || !v_fp16 || width <= 0 || (!at && pos < 0)) {
        std::fprintf(stderr, "QSA-FP16: invalid store_fp16_musa arguments\n");
        std::abort();
    }
    const unsigned bx = unsigned((width + 255) / 256);
    store_fp16_musa_kernel<<<dim3(bx, unsigned(rows)), dim3(256), 0, fp16_stream(stream)>>>(
        k_in, v_in, k_fp16, v_fp16, width, static_cast<long long>(pos), at);
    fp16_check("store_fp16_musa");
}

void store_fp16_rows_musa(const float* k_in, const float* v_in,
                          const Fp16RowCaches& kc, const Fp16RowCaches& vc,
                          int width, int rows,
                          const long long* at, void* stream) {
    if (rows <= 0) return;
    if (!k_in || !v_in || !at || width <= 0 || rows > Fp16RowCaches::kMax) {
        std::fprintf(stderr, "QSA-FP16: invalid store_fp16_rows_musa arguments\n");
        std::abort();
    }
    for (int r = 0; r < rows; ++r) {
        if (!kc.ptr[r] || !vc.ptr[r]) {
            std::fprintf(stderr, "QSA-FP16: null kv cache pointer in store_fp16_rows_musa\n");
            std::abort();
        }
    }
    const unsigned bx = unsigned((width + 255) / 256);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const unsigned bx16 = unsigned((width + 511) / 512);
    const bool even_width = ((width & 1) == 0);
#endif
    const hipStream_t st = fp16_stream(stream);
    for (int off = 0; off < rows;) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rows - off > 4 && even_width) {
            const int chunk = std::min(16, rows - off);
            bool aligned4 = true;
            for (int i = 0; i < chunk; ++i) {
                if (((reinterpret_cast<uintptr_t>(kc.ptr[off + i]) & 3u) != 0u) ||
                    ((reinterpret_cast<uintptr_t>(vc.ptr[off + i]) & 3u) != 0u)) {
                    aligned4 = false;
                    break;
                }
            }
            if (aligned4) {
                StoreFp16Rows16Args args{};
                args.k_in = k_in + size_t(off) * size_t(width);
                args.v_in = v_in + size_t(off) * size_t(width);
                args.at = at + 2 * off;
                for (int i = 0; i < 16; ++i) {
                    args.kc[i] = (i < chunk) ? kc.ptr[off + i] : kc.ptr[off];
                    args.vc[i] = (i < chunk) ? vc.ptr[off + i] : vc.ptr[off];
                }
                args.width = width;
                args.rows = chunk;
                store_fp16_rows16_hip_kernel<<<dim3(bx16, unsigned(chunk)), dim3(256), 0, st>>>(args);
                off += chunk;
                continue;
            }
        }
#endif
        const int chunk = std::min(4, rows - off);
        auto pk = [&](int i) -> uint16_t* { return (i < chunk) ? kc.ptr[off + i] : kc.ptr[off]; };
        auto pv = [&](int i) -> uint16_t* { return (i < chunk) ? vc.ptr[off + i] : vc.ptr[off]; };
        store_fp16_rows4_musa_kernel<<<dim3(bx, unsigned(chunk)), dim3(256), 0, st>>>(
            k_in + size_t(off) * size_t(width),
            v_in + size_t(off) * size_t(width),
            pk(0), pv(0), pk(1), pv(1), pk(2), pv(2), pk(3), pv(3),
            width, at + 2 * off);
        off += chunk;
    }
    fp16_check("store_fp16_rows_musa");
}

void attend_fp16_dense_musa(const float* query,
                            const uint16_t* k_fp16, const uint16_t* v_fp16,
                            float* output, int heads, int kv_heads,
                            int64_t pos, int tokens, bool whole, float scale, void* stream,
                            float* score, int score_stride,
                            const long long* at, int max_keys,
                            const float* qg_gate, void* ph128_out,
                            bool* out_ph128_done) {
    if (out_ph128_done) *out_ph128_done = false;
#if defined(__HIP_PLATFORM_AMD__)
    const bool gqa_ok = fp16_gqa_valid(heads, kv_heads);
#else
    const bool gqa_ok = heads > 0 && kv_heads > 0 && heads == kv_heads * 8;
#endif
    if (!query || !k_fp16 || !v_fp16 || !output || tokens <= 0 ||
        !gqa_ok || (!at && pos < 0) || (at && max_keys <= 0)) {
        std::fprintf(stderr, "QSA-FP16: invalid attend_fp16_dense_musa arguments\n");
        std::abort();
    }
    const hipStream_t st = fp16_stream(stream);
    const int room = at ? max_keys : (max_keys > 0 ? max_keys : int(pos + tokens));
    const int bound = std::max(1, at ? room : int(pos + tokens));
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr);
    const int direct1_max = fp16_direct1_max_env();
    if (direct1_max > 0 && bound <= direct1_max) {
        ov_fp16_dense_direct1_qhead_kernel<<<dim3(unsigned(heads), unsigned(tokens)), dim3(128), 0, st>>>(
            query, k_fp16, v_fp16, output,
            heads, kv_heads, static_cast<long long>(pos), at, room, 0, tokens, whole, scale,
            do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr);
        if (do_ph128 && out_ph128_done) *out_ph128_done = true;
        fp16_check("attend_fp16_dense_musa");
        return;
    }

    const int max_splits_1 = (score && score_stride >= kFp16RecordFloats)
        ? std::min(kFp16MaxSplits, score_stride / kFp16RecordFloats)
        : 1;
    const int splits = calc_fp16_wave_capped_splits(bound, std::max(1, max_splits_1), kv_heads, tokens);
    const int rec_stride = splits * kFp16RecordFloats;
    const int chunk = (splits == 1)
        ? tokens
        : std::max(1, std::min(tokens, score_stride / rec_stride));

    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        if (splits == 1) {
            ov_fp16_dense_window_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, nullptr, output,
                heads, kv_heads, static_cast<long long>(pos), at, room, first, tokens, whole, scale,
                1, kFp16RecordFloats,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr);
        } else {
            ov_fp16_dense_window_kernel<false><<<dim3(unsigned(kv_heads), unsigned(splits), unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, score, output,
                heads, kv_heads, static_cast<long long>(pos), at, room, first, tokens, whole, scale,
                splits, rec_stride, nullptr, nullptr);
            ov_fp16_merge_window_kernel<<<dim3(unsigned(heads), unsigned(n)), dim3(256), 0, st>>>(
                score, output, heads, first, rec_stride, splits,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr, tokens);
        }
    }
    if (do_ph128 && out_ph128_done) *out_ph128_done = true;
    fp16_check("attend_fp16_dense_musa");
}

void attend_fp16_selected_musa(const float* query,
                               const uint16_t* k_fp16, const uint16_t* v_fp16,
                               const int32_t* ids, const int32_t* counts, int capacity,
                               int64_t total_pos, int total_rows, const long long* at,
                               float* output, int heads, int kv_heads, int tokens, float scale,
                               float* score, size_t score_floats, void* stream,
                               const float* qg_gate, void* ph128_out,
                               bool* out_ph128_done) {
    (void)total_pos;
    (void)total_rows;
    (void)at;
    if (out_ph128_done) *out_ph128_done = false;
#if defined(__HIP_PLATFORM_AMD__)
    const bool gqa_ok = fp16_gqa_valid(heads, kv_heads);
#else
    const bool gqa_ok = heads > 0 && kv_heads > 0 && heads == kv_heads * 8;
#endif
    if (!query || !k_fp16 || !v_fp16 || !ids || !counts || !output || capacity <= 0 ||
        tokens <= 0 || !gqa_ok) {
        std::fprintf(stderr, "QSA-FP16: invalid attend_fp16_selected_musa arguments\n");
        std::abort();
    }
    const hipStream_t st = fp16_stream(stream);
    const size_t per_tok_max = (score && heads > 0) ? (score_floats / size_t(heads)) : 0u;
    const int max_splits_1 = (per_tok_max >= size_t(kFp16RecordFloats))
        ? int(std::min<size_t>(size_t(kFp16MaxSplits), per_tok_max / size_t(kFp16RecordFloats)))
        : 1;
    const int splits = calc_fp16_splits(capacity, std::max(1, max_splits_1));
    const int rec_stride = splits * kFp16RecordFloats;
    const int chunk = (splits == 1)
        ? tokens
        : std::max(1, std::min(tokens, int(score_floats / (size_t(heads) * size_t(rec_stride)))));
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr);

    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        if (splits == 1) {
            ov_fp16_selected_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, ids, counts, capacity, nullptr, output,
                heads, kv_heads, first, tokens, scale, 1, kFp16RecordFloats,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr);
        } else {
            ov_fp16_selected_kernel<false><<<dim3(unsigned(kv_heads), unsigned(splits), unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, ids, counts, capacity, score, output,
                heads, kv_heads, first, tokens, scale, splits, rec_stride, nullptr, nullptr);
            ov_fp16_merge_window_kernel<<<dim3(unsigned(heads), unsigned(n)), dim3(256), 0, st>>>(
                score, output, heads, first, rec_stride, splits,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr, tokens);
        }
    }
    if (do_ph128 && out_ph128_done) *out_ph128_done = true;
    fp16_check("attend_fp16_selected_musa");
}

void attend_fp16_seqs_musa(const Fp16Seqs& seqs, int heads, int kv_heads,
                           float scale, void* stream,
                           const float* qg_gate, void* ph128_out,
                           int ph128_total_rows, bool* out_ph128_done) {
    if (out_ph128_done) *out_ph128_done = false;
    if (seqs.n <= 0) return;
#if defined(__HIP_PLATFORM_AMD__)
    const bool gqa_ok = fp16_gqa_valid(heads, kv_heads);
#else
    const bool gqa_ok = heads > 0 && kv_heads > 0 && heads == kv_heads * 8;
#endif
    if (seqs.n > Fp16Seqs::kMax || !gqa_ok) {
        std::fprintf(stderr, "QSA-FP16: invalid attend_fp16_seqs_musa arguments\n");
        std::abort();
    }
    const hipStream_t st = fp16_stream(stream);
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr && ph128_total_rows > 0);
    const int direct1_max = fp16_direct1_max_env();
    const bool scan_2cta = qsa_fp16_scan_2cta_enabled();
    // Partition rows with valid score scratch vs direct-only (score == nullptr) so a multi-split
    // chunk never dereferences a null score pointer on a sibling direct-only slot.
    auto launch_group = [&](const Fp16SeqsRow* const* rows_p, int count, bool allow_split) {
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
        // MUSA Wave X35-A: opt-in 8-seq merged QSA scan/merge; default 4-slot path.
        const bool use_seqs8 = fp16_seqs8_enabled() && direct1_max == 0 && count > 4;
        int off = 0;
        while (off < count) {
            const int rem = count - off;
            int chunk = std::min(4, rem);
            if (use_seqs8 && rem > 4) chunk = std::min(8, rem);
            int max_tok = 1;
            int max_room_chunk = 1;
            int max_sp = 1;
            int sp_m[8] = {1, 1, 1, 1, 1, 1, 1, 1};
            int str_m[8] = {kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats,
                          kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats};
            for (int c = 0; c < chunk; ++c) {
                const auto& r = *rows_p[off + c];
                max_tok = std::max(max_tok, r.tokens);
                max_room_chunk = std::max(max_room_chunk, r.max_room());
                if (allow_split) {
                    const int cap = std::min(kFp16MaxSplits, r.score_stride / (r.tokens * kFp16RecordFloats));
                    sp_m[c] = calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count);
                    str_m[c] = sp_m[c] * kFp16RecordFloats;
                    max_sp = std::max(max_sp, sp_m[c]);
                }
            }
            if (direct1_max > 0 && max_room_chunk <= direct1_max && chunk > 4) {
                // ov_fp16_seqs4_direct1_qhead_kernel only supports 4 slots per launch: trim to 4-slot chunk.
                chunk = 4;
                max_tok = 1;
                max_room_chunk = 1;
                max_sp = 1;
                for (int c = 0; c < chunk; ++c) {
                    const auto& r = *rows_p[off + c];
                    max_tok = std::max(max_tok, r.tokens);
                    max_room_chunk = std::max(max_room_chunk, r.max_room());
                    if (allow_split) {
                        const int cap = std::min(kFp16MaxSplits, r.score_stride / (r.tokens * kFp16RecordFloats));
                        sp_m[c] = calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count);
                        str_m[c] = sp_m[c] * kFp16RecordFloats;
                        max_sp = std::max(max_sp, sp_m[c]);
                    }
                }
            }
            auto R = [&](int i) -> const Fp16SeqsRow& { return *rows_p[off + ((i < chunk) ? i : 0)]; };

            if (chunk > 4) {
                Fp16Seqs8ScanArgs sa{};
                Fp16Seqs8MergeArgs ma{};
                for (int c = 0; c < 8; ++c) {
                    const int src = (c < chunk) ? c : 0;
                    const auto& r = R(src);
                    sa.q[c] = r.q; sa.out[c] = r.out; sa.kc[c] = r.k_fp16; sa.vc[c] = r.v_fp16;
                    sa.at[c] = r.at; sa.sc[c] = r.score;
                    sa.keys[c] = r.keys; sa.sr[c] = r.second_room; sa.rc[c] = r.room_change;
                    sa.toks[c] = r.tokens; sa.stride[c] = str_m[c]; sa.splits[c] = sp_m[c]; sa.rb[c] = r.row_base;
                    ma.out[c] = r.out; ma.sc[c] = r.score; ma.toks[c] = r.tokens;
                    ma.stride[c] = str_m[c]; ma.splits[c] = sp_m[c]; ma.rb[c] = r.row_base;
                }
                if (max_sp == 1) {
                    ov_fp16_seqs8_scan_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                        chunk, max_tok, heads, kv_heads, scale, sa,
                        do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                        do_ph128 ? ph128_total_rows : 0);
                } else {
                    ov_fp16_seqs8_scan_kernel<false><<<dim3(unsigned(kv_heads), unsigned(max_sp), unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                        chunk, max_tok, heads, kv_heads, scale, sa,
                        nullptr, nullptr, 0);
                    ov_fp16_seqs8_merge_kernel<<<dim3(unsigned(heads), unsigned(chunk * max_tok)), dim3(256), 0, st>>>(
                        chunk, max_tok, heads, ma,
                        do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                        do_ph128 ? ph128_total_rows : 0);
                }
                off += chunk;
                continue;
            }

            const int s0 = (0 < chunk) ? sp_m[0] : 1, s1 = (1 < chunk) ? sp_m[1] : 1;
            const int s2 = (2 < chunk) ? sp_m[2] : 1, s3 = (3 < chunk) ? sp_m[3] : 1;
            const int st0 = (0 < chunk) ? str_m[0] : kFp16RecordFloats;
            const int st1 = (1 < chunk) ? str_m[1] : kFp16RecordFloats;
            const int st2 = (2 < chunk) ? str_m[2] : kFp16RecordFloats;
            const int st3 = (3 < chunk) ? str_m[3] : kFp16RecordFloats;
            const int rb0 = R(0).row_base, rb1 = R(1).row_base, rb2 = R(2).row_base, rb3 = R(3).row_base;

            if (direct1_max > 0 && max_room_chunk <= direct1_max) {
                ov_fp16_seqs4_direct1_qhead_kernel<<<dim3(unsigned(heads), unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                    chunk, max_tok, heads, kv_heads, scale,
                    R(0).q, R(0).out, R(0).k_fp16, R(0).v_fp16, R(0).at, R(0).keys, R(0).second_room, R(0).room_change, R(0).tokens,
                    R(1).q, R(1).out, R(1).k_fp16, R(1).v_fp16, R(1).at, R(1).keys, R(1).second_room, R(1).room_change, R(1).tokens,
                    R(2).q, R(2).out, R(2).k_fp16, R(2).v_fp16, R(2).at, R(2).keys, R(2).second_room, R(2).room_change, R(2).tokens,
                    R(3).q, R(3).out, R(3).k_fp16, R(3).v_fp16, R(3).at, R(3).keys, R(3).second_room, R(3).room_change, R(3).tokens,
                    do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                    do_ph128 ? ph128_total_rows : 0, rb0, rb1, rb2, rb3);
            } else if (max_sp == 1) {
                if (scan_2cta) {
                    ov_fp16_seqs4_scan_2cta_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                        chunk, max_tok, heads, kv_heads, scale,
                        R(0).q, R(0).out, R(0).k_fp16, R(0).v_fp16, R(0).at, R(0).score, R(0).keys, R(0).second_room, R(0).room_change, R(0).tokens, st0, s0,
                        R(1).q, R(1).out, R(1).k_fp16, R(1).v_fp16, R(1).at, R(1).score, R(1).keys, R(1).second_room, R(1).room_change, R(1).tokens, st1, s1,
                        R(2).q, R(2).out, R(2).k_fp16, R(2).v_fp16, R(2).at, R(2).score, R(2).keys, R(2).second_room, R(2).room_change, R(2).tokens, st2, s2,
                        R(3).q, R(3).out, R(3).k_fp16, R(3).v_fp16, R(3).at, R(3).score, R(3).keys, R(3).second_room, R(3).room_change, R(3).tokens, st3, s3,
                        do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                        do_ph128 ? ph128_total_rows : 0, rb0, rb1, rb2, rb3);
                } else {
                    ov_fp16_seqs4_scan_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                        chunk, max_tok, heads, kv_heads, scale,
                        R(0).q, R(0).out, R(0).k_fp16, R(0).v_fp16, R(0).at, R(0).score, R(0).keys, R(0).second_room, R(0).room_change, R(0).tokens, st0, s0,
                        R(1).q, R(1).out, R(1).k_fp16, R(1).v_fp16, R(1).at, R(1).score, R(1).keys, R(1).second_room, R(1).room_change, R(1).tokens, st1, s1,
                        R(2).q, R(2).out, R(2).k_fp16, R(2).v_fp16, R(2).at, R(2).score, R(2).keys, R(2).second_room, R(2).room_change, R(2).tokens, st2, s2,
                        R(3).q, R(3).out, R(3).k_fp16, R(3).v_fp16, R(3).at, R(3).score, R(3).keys, R(3).second_room, R(3).room_change, R(3).tokens, st3, s3,
                        do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                        do_ph128 ? ph128_total_rows : 0, rb0, rb1, rb2, rb3);
                }
            } else {
                if (scan_2cta) {
                    ov_fp16_seqs4_scan_2cta_kernel<false><<<dim3(unsigned(kv_heads), unsigned(max_sp), unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                        chunk, max_tok, heads, kv_heads, scale,
                        R(0).q, R(0).out, R(0).k_fp16, R(0).v_fp16, R(0).at, R(0).score, R(0).keys, R(0).second_room, R(0).room_change, R(0).tokens, st0, s0,
                        R(1).q, R(1).out, R(1).k_fp16, R(1).v_fp16, R(1).at, R(1).score, R(1).keys, R(1).second_room, R(1).room_change, R(1).tokens, st1, s1,
                        R(2).q, R(2).out, R(2).k_fp16, R(2).v_fp16, R(2).at, R(2).score, R(2).keys, R(2).second_room, R(2).room_change, R(2).tokens, st2, s2,
                        R(3).q, R(3).out, R(3).k_fp16, R(3).v_fp16, R(3).at, R(3).score, R(3).keys, R(3).second_room, R(3).room_change, R(3).tokens, st3, s3,
                        nullptr, nullptr, 0, 0, 0, 0, 0);
                } else {
                    ov_fp16_seqs4_scan_kernel<false><<<dim3(unsigned(kv_heads), unsigned(max_sp), unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                        chunk, max_tok, heads, kv_heads, scale,
                        R(0).q, R(0).out, R(0).k_fp16, R(0).v_fp16, R(0).at, R(0).score, R(0).keys, R(0).second_room, R(0).room_change, R(0).tokens, st0, s0,
                        R(1).q, R(1).out, R(1).k_fp16, R(1).v_fp16, R(1).at, R(1).score, R(1).keys, R(1).second_room, R(1).room_change, R(1).tokens, st1, s1,
                        R(2).q, R(2).out, R(2).k_fp16, R(2).v_fp16, R(2).at, R(2).score, R(2).keys, R(2).second_room, R(2).room_change, R(2).tokens, st2, s2,
                        R(3).q, R(3).out, R(3).k_fp16, R(3).v_fp16, R(3).at, R(3).score, R(3).keys, R(3).second_room, R(3).room_change, R(3).tokens, st3, s3,
                        nullptr, nullptr, 0, 0, 0, 0, 0);
                }
                ov_fp16_seqs4_merge_kernel<<<dim3(unsigned(heads), unsigned(chunk * max_tok)), dim3(256), 0, st>>>(
                    chunk, max_tok, heads,
                    R(0).out, R(0).score, R(0).tokens, st0, s0,
                    R(1).out, R(1).score, R(1).tokens, st1, s1,
                    R(2).out, R(2).score, R(2).tokens, st2, s2,
                    R(3).out, R(3).score, R(3).tokens, st3, s3,
                    do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                    do_ph128 ? ph128_total_rows : 0, rb0, rb1, rb2, rb3);
            }
            off += chunk;
        }
#else
        // ROCm HIP multi-seq path: >4 sequences use isolated 8-seq kernels; fall back to
        // 4-seq chunks when per-slot score scratch cannot hold the 8-seq partition.
        bool force_seqs4 = false;
        for (int off = 0; off < count;) {
            const bool use_seqs4 = force_seqs4 || (count - off <= 4);
            if (use_seqs4) {
                force_seqs4 = false;
                const int chunk = std::min(4, count - off);
                int max_tok = 1;
                int max_room_chunk = 1;
                int max_sp = 1;
                int sp[4] = {1, 1, 1, 1};
                int str[4] = {kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats};
                for (int c = 0; c < chunk; ++c) {
                    const auto& r = *rows_p[off + c];
                    max_tok = std::max(max_tok, r.tokens);
                    max_room_chunk = std::max(max_room_chunk, r.max_room());
                    if (allow_split) {
                        const int cap = std::min(kFp16MaxSplits, r.score_stride / (r.tokens * kFp16RecordFloats));
                        const int room_bound = std::max(1, r.max_room());
                        const int split_cap = std::max(1, cap);
                        sp[c] = calc_fp16_seqs_split_count(room_bound, split_cap, count);
                        str[c] = sp[c] * kFp16RecordFloats;
                        max_sp = std::max(max_sp, sp[c]);
                    }
                }
                auto R = [&](int i) -> const Fp16SeqsRow& { return *rows_p[off + ((i < chunk) ? i : 0)]; };
                const int s0 = (0 < chunk) ? sp[0] : 1, s1 = (1 < chunk) ? sp[1] : 1;
                const int s2 = (2 < chunk) ? sp[2] : 1, s3 = (3 < chunk) ? sp[3] : 1;
                const int st0 = (0 < chunk) ? str[0] : kFp16RecordFloats;
                const int st1 = (1 < chunk) ? str[1] : kFp16RecordFloats;
                const int st2 = (2 < chunk) ? str[2] : kFp16RecordFloats;
                const int st3 = (3 < chunk) ? str[3] : kFp16RecordFloats;
                const int rb0 = R(0).row_base, rb1 = R(1).row_base, rb2 = R(2).row_base, rb3 = R(3).row_base;

                if (direct1_max > 0 && max_room_chunk <= direct1_max) {
                    ov_fp16_seqs4_direct1_qhead_kernel<<<dim3(unsigned(heads), unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                        chunk, max_tok, heads, kv_heads, scale,
                        R(0).q, R(0).out, R(0).k_fp16, R(0).v_fp16, R(0).at, R(0).keys, R(0).second_room, R(0).room_change, R(0).tokens,
                        R(1).q, R(1).out, R(1).k_fp16, R(1).v_fp16, R(1).at, R(1).keys, R(1).second_room, R(1).room_change, R(1).tokens,
                        R(2).q, R(2).out, R(2).k_fp16, R(2).v_fp16, R(2).at, R(2).keys, R(2).second_room, R(2).room_change, R(2).tokens,
                        R(3).q, R(3).out, R(3).k_fp16, R(3).v_fp16, R(3).at, R(3).keys, R(3).second_room, R(3).room_change, R(3).tokens,
                        do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                        do_ph128 ? ph128_total_rows : 0, rb0, rb1, rb2, rb3);
                } else if (max_sp == 1) {
                    ov_fp16_seqs4_scan_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                        chunk, max_tok, heads, kv_heads, scale,
                        R(0).q, R(0).out, R(0).k_fp16, R(0).v_fp16, R(0).at, R(0).score, R(0).keys, R(0).second_room, R(0).room_change, R(0).tokens, st0, s0,
                        R(1).q, R(1).out, R(1).k_fp16, R(1).v_fp16, R(1).at, R(1).score, R(1).keys, R(1).second_room, R(1).room_change, R(1).tokens, st1, s1,
                        R(2).q, R(2).out, R(2).k_fp16, R(2).v_fp16, R(2).at, R(2).score, R(2).keys, R(2).second_room, R(2).room_change, R(2).tokens, st2, s2,
                        R(3).q, R(3).out, R(3).k_fp16, R(3).v_fp16, R(3).at, R(3).score, R(3).keys, R(3).second_room, R(3).room_change, R(3).tokens, st3, s3,
                        do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                        do_ph128 ? ph128_total_rows : 0, rb0, rb1, rb2, rb3);
                } else {
                    ov_fp16_seqs4_scan_kernel<false><<<dim3(unsigned(kv_heads), unsigned(max_sp), unsigned(chunk * max_tok)), dim3(128), 0, st>>>(
                        chunk, max_tok, heads, kv_heads, scale,
                        R(0).q, R(0).out, R(0).k_fp16, R(0).v_fp16, R(0).at, R(0).score, R(0).keys, R(0).second_room, R(0).room_change, R(0).tokens, st0, s0,
                        R(1).q, R(1).out, R(1).k_fp16, R(1).v_fp16, R(1).at, R(1).score, R(1).keys, R(1).second_room, R(1).room_change, R(1).tokens, st1, s1,
                        R(2).q, R(2).out, R(2).k_fp16, R(2).v_fp16, R(2).at, R(2).score, R(2).keys, R(2).second_room, R(2).room_change, R(2).tokens, st2, s2,
                        R(3).q, R(3).out, R(3).k_fp16, R(3).v_fp16, R(3).at, R(3).score, R(3).keys, R(3).second_room, R(3).room_change, R(3).tokens, st3, s3,
                        nullptr, nullptr, 0, 0, 0, 0, 0);
                    ov_fp16_seqs4_merge_kernel<<<dim3(unsigned(heads), unsigned(chunk * max_tok)), dim3(256), 0, st>>>(
                        chunk, max_tok, heads,
                        R(0).out, R(0).score, R(0).tokens, st0, s0,
                        R(1).out, R(1).score, R(1).tokens, st1, s1,
                        R(2).out, R(2).score, R(2).tokens, st2, s2,
                        R(3).out, R(3).score, R(3).tokens, st3, s3,
                        do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr,
                        do_ph128 ? ph128_total_rows : 0, rb0, rb1, rb2, rb3);
                }
                off += chunk;
                continue;
            }
            const int chunk8 = std::min(8, count - off);
            int max_tok8 = 1;
            int max_room_chunk8 = 1;
            int max_sp8 = 1;
            int sp8[8] = {1, 1, 1, 1, 1, 1, 1, 1};
            int str8[8] = {
                kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats,
                kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats,
            };
            bool seqs8_scratch_ok = true;
            size_t slot_need_bytes[8] = {};
            for (int c = 0; c < chunk8; ++c) {
                const auto& r = *rows_p[off + c];
                max_tok8 = std::max(max_tok8, r.tokens);
                max_room_chunk8 = std::max(max_room_chunk8, r.max_room());
                if (allow_split) {
                    const int cap = std::min(kFp16MaxSplits, r.score_stride / (r.tokens * kFp16RecordFloats));
                    const int room_bound = std::max(1, r.max_room());
                    const int split_cap = std::max(1, cap);
                    sp8[c] = calc_fp16_seqs_split_count(room_bound, split_cap, count);
                    str8[c] = sp8[c] * kFp16RecordFloats;
                    max_sp8 = std::max(max_sp8, sp8[c]);
                    const size_t per_head_req = size_t(r.tokens) * size_t(str8[c]);
                    const size_t need_bytes = size_t(heads) * per_head_req * sizeof(float);
                    const size_t scratch_bytes = (r.score != nullptr && r.score_stride > 0)
                        ? (size_t(heads) * size_t(r.score_stride) * sizeof(float))
                        : 0u;
                    slot_need_bytes[c] = need_bytes;
                    if (!r.score || r.score_stride <= 0 || per_head_req > size_t(r.score_stride) ||
                        need_bytes > scratch_bytes) {
                        seqs8_scratch_ok = false;
                    }
                }
            }
            if (allow_split && seqs8_scratch_ok && max_sp8 > 1) {
                for (int a = 0; a < chunk8 && seqs8_scratch_ok; ++a) {
                    const auto pa0 = reinterpret_cast<uintptr_t>(rows_p[off + a]->score);
                    const auto pa1 = pa0 + slot_need_bytes[a];
                    if (pa1 < pa0) {
                        seqs8_scratch_ok = false;
                        break;
                    }
                    for (int b = a + 1; b < chunk8; ++b) {
                        const auto pb0 = reinterpret_cast<uintptr_t>(rows_p[off + b]->score);
                        const auto pb1 = pb0 + slot_need_bytes[b];
                        if (pb1 < pb0 || (pa0 < pb1 && pb0 < pa1)) {
                            seqs8_scratch_ok = false;
                            break;
                        }
                    }
                }
            }
            if (!seqs8_scratch_ok) {
                force_seqs4 = true;
                continue;
            }
            OvFp16Seqs8Args args{};
            args.chunk = chunk8;
            args.max_tok = max_tok8;
            args.heads = heads;
            args.kv_heads = kv_heads;
            args.scale = scale;
            for (int c = 0; c < 8; ++c) {
                const auto& r = *rows_p[off + ((c < chunk8) ? c : 0)];
                args.q[c] = r.q;
                args.o[c] = r.out;
                args.k[c] = r.k_fp16;
                args.v[c] = r.v_fp16;
                args.at[c] = r.at;
                args.sc[c] = r.score;
                args.keys[c] = r.keys;
                args.sr[c] = r.second_room;
                args.rc[c] = r.room_change;
                args.tok[c] = r.tokens;
                args.str[c] = (c < chunk8) ? str8[c] : kFp16RecordFloats;
                args.sp[c] = (c < chunk8) ? sp8[c] : 1;
                args.rb[c] = r.row_base;
            }
            if (direct1_max > 0 && max_room_chunk8 <= direct1_max) {
                args.qg_gate = do_ph128 ? qg_gate : nullptr;
                args.ph128_out = do_ph128 ? ph128_out : nullptr;
                args.ph128_total_rows = do_ph128 ? ph128_total_rows : 0;
                ov_fp16_seqs8_direct1_qhead_hip_kernel<<<dim3(unsigned(heads), unsigned(chunk8 * max_tok8)), dim3(128), 0, st>>>(args);
            } else if (max_sp8 == 1) {
                args.qg_gate = do_ph128 ? qg_gate : nullptr;
                args.ph128_out = do_ph128 ? ph128_out : nullptr;
                args.ph128_total_rows = do_ph128 ? ph128_total_rows : 0;
                ov_fp16_seqs8_scan_hip_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(chunk8 * max_tok8)), dim3(128), 0, st>>>(args);
            } else {
                args.qg_gate = nullptr;
                args.ph128_out = nullptr;
                args.ph128_total_rows = 0;
                ov_fp16_seqs8_scan_hip_kernel<false><<<dim3(unsigned(kv_heads), unsigned(max_sp8), unsigned(chunk8 * max_tok8)), dim3(128), 0, st>>>(args);
                args.qg_gate = do_ph128 ? qg_gate : nullptr;
                args.ph128_out = do_ph128 ? ph128_out : nullptr;
                args.ph128_total_rows = do_ph128 ? ph128_total_rows : 0;
                ov_fp16_seqs8_merge_hip_kernel<<<dim3(unsigned(heads), unsigned(chunk8 * max_tok8)), dim3(256), 0, st>>>(args);
            }
            off += chunk8;
        }
#endif
    };

    const Fp16SeqsRow* split_rows[Fp16Seqs::kMax];
    const Fp16SeqsRow* direct_rows[Fp16Seqs::kMax];
    int n_split = 0, n_direct = 0;
    for (int i = 0; i < seqs.n; ++i) {
        const auto& r = seqs.row[i];
        if (!r.q || !r.out || !r.k_fp16 || !r.v_fp16 || r.tokens <= 0) {
            std::fprintf(stderr, "QSA-FP16: invalid seq row in attend_fp16_seqs_musa\n");
            std::abort();
        }
        if (r.score && r.score_stride >= r.tokens * kFp16RecordFloats) {
            split_rows[n_split++] = &r;
        } else {
            direct_rows[n_direct++] = &r;
        }
    }
    if (n_split > 0) launch_group(split_rows, n_split, true);
    if (n_direct > 0) launch_group(direct_rows, n_direct, false);
    if (do_ph128 && out_ph128_done) *out_ph128_done = true;
    fp16_check("attend_fp16_seqs_musa");
}

void q4_prep_fp16_sibling_tree_musa(const float* qg, const float* kraw, const float* vraw,
                                    const float* q_norm, const float* k_norm,
                                    float* q_out,
                                    uint16_t* k_fp16, uint16_t* v_fp16,
                                    const float* idx_kraw, const float* idx_k_norm,
                                    float* idx_raw_ring, float* idx_pool,
                                    int idx_block, int n_rot, float theta_scale,
                                    long long base_pos, long long base_turn, int rows, float eps,
                                    const long long* at, void* stream,
                                    int n_head, int n_kv,
                                    const float* idx_qraw, const float* idx_q_norm,
                                    float* idx_q_out, int idx_heads) {
    if (!qg || !kraw || !vraw || !q_out || !k_fp16 || !v_fp16 ||
        !qsa_sibling_tree_rows_valid(rows) || (!at && (base_pos < 0 || base_turn < 0)) ||
        n_rot < 0 || n_rot > kHeadDim || (n_rot & 1)) {
        std::fprintf(stderr, "QSA-FP16: invalid q4_prep_fp16_sibling_tree_musa arguments (rows=%d)\n", rows);
        std::abort();
    }
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    const bool has_idx_q = (idx_qraw && idx_q_out && idx_heads > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? idx_heads : 0));
    const hipStream_t st = fp16_stream(stream);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    fp16_dispatch_heads(n_head, n_kv, "q4_prep_fp16_sibling_tree_musa", [&](auto h_c, auto kv_c) {
        constexpr int NH = decltype(h_c)::value;
        constexpr int NKV = decltype(kv_c)::value;
        q4_prep_fp16_sibling_tree_musa_kernel<NH, NKV><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, base_pos, base_turn, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0);
    });
#else
    const bool is_half = fp16_heads_is_half(n_head, n_kv, "q4_prep_fp16_sibling_tree_musa");
    if (is_half) {
        q4_prep_fp16_sibling_tree_musa_kernel<8, 1><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, base_pos, base_turn, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0);
    } else {
        q4_prep_fp16_sibling_tree_musa_kernel<16, 2><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out, k_fp16, v_fp16,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, base_pos, base_turn, eps, at,
            has_idx_q ? idx_qraw : nullptr, idx_q_norm, has_idx_q ? idx_q_out : nullptr,
            has_idx_q ? idx_heads : 0);
    }
#endif
    fp16_check("q4_prep_fp16_sibling_tree_musa");
}

void store_fp16_sibling_tree_musa(const float* k_in, const float* v_in,
                                  uint16_t* k_fp16, uint16_t* v_fp16,
                                  int width, int64_t base_pos, int rows,
                                  const long long* at, const long long* kv_slots, void* stream) {
    if (!k_in || !v_in || !k_fp16 || !v_fp16 || width <= 0 ||
        !qsa_sibling_tree_rows_valid(rows) || (!at && !kv_slots && base_pos < 0)) {
        std::fprintf(stderr, "QSA-FP16: invalid store_fp16_sibling_tree_musa arguments (rows=%d)\n", rows);
        std::abort();
    }
    const unsigned bx = unsigned((width + 255) / 256);
    store_fp16_sibling_tree_musa_kernel<<<dim3(bx, unsigned(rows)), dim3(256), 0, fp16_stream(stream)>>>(
        k_in, v_in, k_fp16, v_fp16, width, static_cast<long long>(base_pos), at, kv_slots);
    fp16_check("store_fp16_sibling_tree_musa");
}

void attend_fp16_dense_sibling_tree_musa(const float* query,
                                         const uint16_t* k_fp16, const uint16_t* v_fp16,
                                         float* output, int heads, int kv_heads,
                                         int64_t base_pos, int tokens, float scale, void* stream,
                                         float* score, int score_stride,
                                         const long long* at, int max_keys,
                                         const float* qg_gate, void* ph128_out,
                                         bool* out_ph128_done) {
    if (out_ph128_done) *out_ph128_done = false;
#if defined(__HIP_PLATFORM_AMD__)
    const bool gqa_ok = fp16_gqa_valid(heads, kv_heads);
#else
    const bool gqa_ok = heads > 0 && kv_heads > 0 && heads == kv_heads * 8;
#endif
    if (!query || !k_fp16 || !v_fp16 || !output || !qsa_sibling_tree_rows_valid(tokens) ||
        !gqa_ok || (!at && base_pos < 0) || (at && max_keys <= 0)) {
        std::fprintf(stderr, "QSA-FP16: invalid attend_fp16_dense_sibling_tree_musa arguments (tokens=%d)\n", tokens);
        std::abort();
    }
    const hipStream_t st = fp16_stream(stream);
    const int room = at ? max_keys : (max_keys > 0 ? max_keys : int(base_pos + tokens));
    const int bound = std::max(1, at ? room : int(base_pos + tokens));
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr);

    const int max_splits_1 = (score && score_stride >= kFp16RecordFloats)
        ? std::min(kFp16MaxSplits, score_stride / kFp16RecordFloats)
        : 1;
    const int splits = calc_fp16_wave_capped_splits(bound, std::max(1, max_splits_1), kv_heads, tokens);
    const int rec_stride = splits * kFp16RecordFloats;
    const int chunk = (splits == 1)
        ? tokens
        : std::max(1, std::min(tokens, score_stride / rec_stride));

    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        if (splits == 1) {
            ov_fp16_dense_sibling_tree_window_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, nullptr, output,
                heads, kv_heads, static_cast<long long>(base_pos), at, room, first, tokens, scale,
                1, kFp16RecordFloats,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr);
        } else {
            ov_fp16_dense_sibling_tree_window_kernel<false><<<dim3(unsigned(kv_heads), unsigned(splits), unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, score, output,
                heads, kv_heads, static_cast<long long>(base_pos), at, room, first, tokens, scale,
                splits, rec_stride, nullptr, nullptr);
            ov_fp16_merge_window_kernel<<<dim3(unsigned(heads), unsigned(n)), dim3(256), 0, st>>>(
                score, output, heads, first, rec_stride, splits,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr, tokens);
        }
    }
    if (do_ph128 && out_ph128_done) *out_ph128_done = true;
    fp16_check("attend_fp16_dense_sibling_tree_musa");
}

void attend_fp16_selected_sibling_tree_musa(const float* query,
                                            const uint16_t* k_fp16, const uint16_t* v_fp16,
                                            const int32_t* ids, const int32_t* counts, int capacity,
                                            int64_t base_pos, int total_rows, const long long* at,
                                            float* output, int heads, int kv_heads, int tokens, float scale,
                                            float* score, size_t score_floats, void* stream,
                                            const float* qg_gate, void* ph128_out,
                                            bool* out_ph128_done) {
    (void)total_rows;
    if (out_ph128_done) *out_ph128_done = false;
#if defined(__HIP_PLATFORM_AMD__)
    const bool gqa_ok = fp16_gqa_valid(heads, kv_heads);
#else
    const bool gqa_ok = heads > 0 && kv_heads > 0 && heads == kv_heads * 8;
#endif
    if (!query || !k_fp16 || !v_fp16 || !ids || !counts || !output || capacity <= 0 ||
        !qsa_sibling_tree_rows_valid(tokens) || !gqa_ok || (!at && base_pos < 0)) {
        std::fprintf(stderr, "QSA-FP16: invalid attend_fp16_selected_sibling_tree_musa arguments (tokens=%d)\n", tokens);
        std::abort();
    }
    const hipStream_t st = fp16_stream(stream);
    const size_t per_tok_max = (score && heads > 0) ? (score_floats / size_t(heads)) : 0u;
    const int max_splits_1 = (per_tok_max >= size_t(kFp16RecordFloats))
        ? int(std::min<size_t>(size_t(kFp16MaxSplits), per_tok_max / size_t(kFp16RecordFloats)))
        : 1;
    const int splits = calc_fp16_splits(capacity, std::max(1, max_splits_1));
    const int rec_stride = splits * kFp16RecordFloats;
    const int chunk = (splits == 1)
        ? tokens
        : std::max(1, std::min(tokens, int(score_floats / (size_t(heads) * size_t(rec_stride)))));
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr);

    for (int first = 0; first < tokens; first += chunk) {
        const int n = std::min(chunk, tokens - first);
        if (splits == 1) {
            ov_fp16_selected_sibling_tree_kernel<true><<<dim3(unsigned(kv_heads), 1u, unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, ids, counts, capacity,
                static_cast<long long>(base_pos), at, nullptr, output,
                heads, kv_heads, first, tokens, scale, 1, kFp16RecordFloats,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr);
        } else {
            ov_fp16_selected_sibling_tree_kernel<false><<<dim3(unsigned(kv_heads), unsigned(splits), unsigned(n)), dim3(128), 0, st>>>(
                query, k_fp16, v_fp16, ids, counts, capacity,
                static_cast<long long>(base_pos), at, score, output,
                heads, kv_heads, first, tokens, scale, splits, rec_stride, nullptr, nullptr);
            ov_fp16_merge_window_kernel<<<dim3(unsigned(heads), unsigned(n)), dim3(256), 0, st>>>(
                score, output, heads, first, rec_stride, splits,
                do_ph128 ? qg_gate : nullptr, do_ph128 ? ph128_out : nullptr, tokens);
        }
    }
    if (do_ph128 && out_ph128_done) *out_ph128_done = true;
    fp16_check("attend_fp16_selected_sibling_tree_musa");
}

void compact_kv_fp16_sibling_tree_musa(const Fp16SiblingCompactArgs& args,
                                       int width, int64_t base_pos, int64_t dst_turn,
                                       int hit_branch, int n_rot, float theta_scale,
                                       float eps, void* stream) {
    if (args.n_layers <= 0 || args.n_layers > Fp16SiblingCompactArgs::kMaxLayers ||
        width <= 0 || base_pos < 0 || dst_turn < 0 || hit_branch < 1 || hit_branch > 3 ||
        n_rot < 0 || n_rot > kIdxDim || (n_rot & 1)) {
        std::fprintf(stderr,
                     "QSA-FP16: invalid compact_kv_fp16_sibling_tree_musa arguments (n_layers=%d hit_branch=%d)\n",
                     args.n_layers, hit_branch);
        std::abort();
    }
    compact_kv_fp16_sibling_tree_musa_kernel<<<dim3(unsigned(args.n_layers)), dim3(256), 0, fp16_stream(stream)>>>(
        args, width, static_cast<long long>(base_pos), static_cast<long long>(dst_turn),
        hit_branch, n_rot, theta_scale, eps);
    fp16_check("compact_kv_fp16_sibling_tree_musa");
}

}  // namespace herd::qsa_fp16
