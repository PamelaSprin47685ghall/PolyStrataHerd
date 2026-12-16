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

namespace herd::qsa_fp16 {
namespace {

constexpr int kHeadDim = 256;
constexpr int kTileKeys = 16;
constexpr int kIdxDim = 128;
constexpr int kIdxRing = 32;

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

inline bool fp16_heads_is_half(int n_head, int n_kv, const char* op) {
    if (n_head == 16 && n_kv == 2) return false;
    if (n_head == 8 && n_kv == 1) return true;
    std::fprintf(stderr, "QSA-FP16: %s unsupported head geometry (%d, %d)\n", op, n_head, n_kv);
    std::abort();
}

static inline int fp16_split_step_env() {
    static const int step = []() -> int {
        const char* v = std::getenv("HERD_MUSA_QSA_SPLIT_STEP");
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

// Wave X11-B: Fail-closed threshold for 1-CTA/Q-head 128T half2 0-Split-K + inline PerHead128 kernel.
// unset/""/"0" -> 0 (disabled); strict base-10 integer in [64, 2048] -> enabled up to max_room <= max_keys;
// any invalid value prints to stderr and calls std::abort().
static inline int fp16_direct1_max_env() {
    static const int max_keys = []() -> int {
        const char* v = std::getenv("HERD_MUSA_QSA_FP16_DIRECT1_MAX");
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
                     "QSA-FP16: invalid HERD_MUSA_QSA_FP16_DIRECT1_MAX='%s' (expected 0 or [64..2048])\n",
                     v);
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

// Break cross-phase LICM of threadIdx.x-derived SMEM dword offsets on mp_21 so
// K-phase, softmax-phase, V-phase, and epilogue share one temporary VGPR pool.
__device__ __forceinline__ int fp16_fresh_tid() {
    int t = int(threadIdx.x);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(t));
#endif
    return t;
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
            return;
        }
    }

    if constexpr (MODE == 0 || MODE == 2) {
        if (blk >= N_HEAD && blk < kKvEnd) {
            const int itid = (MODE == 2) ? fp16_fresh_tid() : tid;
            if (target_pos < 0) HERD_GPU_TRAP();
            const bool is_v = (blk >= N_HEAD + N_KV);
            const int kvh = is_v ? (blk - N_HEAD - N_KV) : (blk - N_HEAD);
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
                if (itid < kIdxDim) sm.sv[itid] = m * m;
                __syncthreads();
                if ((itid & 31) == 0 && itid < kIdxDim) {
                    sm.sw_r[itid >> 5] = fp16_reduce32_sum(&sm.sv[itid]);
                }
                __syncthreads();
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
            sm.sv[itid] = xval * xval;
            __syncthreads();
            if ((itid & 31) == 0 && itid < kIdxDim) {
                sm.sw_r[itid >> 5] = fp16_reduce32_sum(&sm.sv[itid]);
            }
            __syncthreads();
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
    if (idx >= width) return;
    const int r = int(blockIdx.y);
    const long long dst_pos = at ? at[2 * r] : (pos + r);
    if (dst_pos < 0) HERD_GPU_TRAP();
    const size_t src_off = size_t(r) * size_t(width) + size_t(idx);
    const size_t dst_off = size_t(dst_pos) * size_t(width) + size_t(idx);
    k_fp16[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(k_in[src_off])));
    v_fp16[dst_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v_in[src_off])));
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
    if (idx >= width) return;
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

// ---------------------------------------------------------------------------
// 3. 4-Cluster 0-shfl Unrotated FP16 FlashDecoding Scan + Merge + PerHead128
// ---------------------------------------------------------------------------

struct Fp16ScanSmem {
    union {
        struct {
            alignas(16) uint4 kbuf[4][32];  // 2,048 B (4 rows x 256 FP16)
        } k_load;
        struct {
            alignas(16) float red[4][128];  // 2,048 B (4 rows x 128 threads)
        } k_phase;
        struct {
            alignas(16) uint4 vbuf[4][32];  // 2,048 B (4 rows x 256 FP16)
        } v_phase;
    } stage;                                // 2,048 B
    alignas(16) float weights[kTileKeys][8]; //  512 B
    float2 s_ts[8];                         //    64 B (x=top, y=sum)
    float shrink[8];                        //    32 B
    int32_t s_ids[kTileKeys];               //    64 B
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
};
static_assert(sizeof(Fp16ScanSmem) <= 2960u, "Fp16ScanSmem must stay <= 2,960 B for mp_21 4-Cluster");

__device__ __forceinline__ float2 fp16_unpack_h2(uint32_t w) {
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
}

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

template <bool Selected, bool DirectSplit1>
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
    int ph128_row_idx) {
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

    const float4* qp = reinterpret_cast<const float4*>(
        q_row + size_t(kh * 8 + (int(threadIdx.x) >> 4)) * 256u + size_t((int(threadIdx.x) & 15) * 16));
    const float4 q0 = qp[0];
    const float4 q1 = qp[1];
    const float4 q2 = qp[2];
    const float4 q3 = qp[3];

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
                        sm.s_ids[tid] = (kid >= 0) ? kid : -1;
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

        // 128T parallel online softmax (0-shfl).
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

    const int tid = fp16_fresh_tid();
    const int hh = tid >> 4;
    const int l16 = tid & 15;
    const int head_idx = sm.s_args.kh * 8 + hh;

    if constexpr (!DirectSplit1) {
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
        if (ph128_out != nullptr && qg_gate_base != nullptr && sm.s_args.ph128_total_rows > 0) {
            const int ptid = fp16_fresh_tid();
            const int phh = ptid >> 4;
            const int pl16 = ptid & 15;
            const int phead = sm.s_args.kh * 8 + phh;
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
            const float lam = fmaxf(fmaxf(peak4(a0), peak4(a1)), fmaxf(peak4(a2), peak4(a3)));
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
            uint4 packed;
            packed.x = fp16_pack4_u8(a0, q_inv, nz, lsum);
            packed.y = fp16_pack4_u8(a1, q_inv, nz, lsum);
            packed.z = fp16_pack4_u8(a2, q_inv, nz, lsum);
            packed.w = fp16_pack4_u8(a3, q_inv, nz, lsum);

            const int h_total = sm.s_args.heads;
            const size_t n_in_ph = size_t(h_total) * 256u;
            uint8_t* base_u8 = static_cast<uint8_t*>(ph128_out);
            uint8_t* dst_u8 = base_u8 + size_t(sm.s_args.ph128_row_idx) * n_in_ph +
                              size_t(phead) * 256u + size_t(pl16 * 16);
            *reinterpret_cast<uint4*>(dst_u8) = packed;

            uint32_t* s_u = reinterpret_cast<uint32_t*>(s_red);
            s_u[ptid] = lsum;
            __syncthreads();
            if ((pl16 & 7) == 0) {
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
}

// ---------------------------------------------------------------------------
// 4. Global Kernel Wrappers (Dense Window, Selected Sparse, Batched Seqs4)
// ---------------------------------------------------------------------------

// Wave X41-A: Bijective linear CTA remapping placing `split` on the outermost wave axis
// while keeping external launch dims `dim3(kv_heads, splits, z_dim)` unchanged.
__device__ __forceinline__ void fp16_decode_split_outer_cta(int& kh, int& split, int& z) {
    const int gx = int(gridDim.x);
    const int gy = int(gridDim.y);
    const int gz = int(gridDim.z);
    const int cta = int(blockIdx.x) + gx * (int(blockIdx.y) + gy * int(blockIdx.z));
    z = cta % gz;
    const int rem = cta / gz;
    kh = rem % gx;
    split = rem / gx;
}

template <bool DirectSplit1>
__global__ void __launch_bounds__(128, 4)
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
__global__ void __launch_bounds__(128, 4)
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
__global__ void __launch_bounds__(128, 4)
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
    const int kh = head_idx >> 3;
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

        // K phase: 4-key ILP coalesced LDG.32 (half2), 0 SMEM kbuf, <= 7 barriers / 16 keys.
#pragma unroll 1
        for (int q = 0; q < n_quads; ++q) {
            const int k0 = t0 + (q << 2);
            const int u_max = min(4, n_keys - k0);
            const size_t k_off = (size_t(k0) * size_t(kv_heads) + size_t(kh)) * 128u + size_t(tid);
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
        }

        // Online Softmax: 0-shfl, 3 barriers / 16 keys.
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

        float* s_red = &sm.stage.k_phase.red[0][0];
        s_red[tid] = fmaxf(fabsf(acc.x), fabsf(acc.y));
        __syncthreads();
        const int grp = tid >> 6;
        if (tid < 2) {
            const float m0 = fp16_reduce32_max(s_red + (tid << 6));
            const float m1 = fp16_reduce32_max(s_red + (tid << 6) + 32);
            sm.shrink[tid] = fmaxf(m0, m1);
        }
        __syncthreads();
        const float am = sm.shrink[grp];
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
    const bool is_half = fp16_heads_is_half(n_head, n_kv, "q4_prep_fp16_musa");
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    const bool has_idx_q = (idx_qraw && idx_q_out && idx_heads > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? idx_heads : 0));
    const hipStream_t st = fp16_stream(stream);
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
    const bool is_half = fp16_heads_is_half(n_head, n_kv, "q4_prep_fp16_window_musa");
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    const bool has_idx_q = (idx_qraw && idx_q_out && idx_heads > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? idx_heads : 0));
    const hipStream_t st = fp16_stream(stream);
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
    const bool is_half = fp16_heads_is_half(n_head, n_kv, "q4_prep_fp16_rows_host_musa");
    const bool has_idx_k = (idx_kraw && idx_block > 0);
    const bool has_idx_q = (idx_qraw && idx_q_out && idx_heads > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv + (has_idx_k ? 1 : 0) + (has_idx_q ? idx_heads : 0));
    const size_t qg_stride = size_t(n_head) * 512u;
    const size_t kv_stride = size_t(n_kv) * 256u;
    const size_t q_stride = size_t(n_head) * 256u;
    const size_t iq_stride = has_idx_q ? (size_t(idx_heads) * kIdxDim) : 0u;
    const hipStream_t st = fp16_stream(stream);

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
    const hipStream_t st = fp16_stream(stream);
    for (int off = 0; off < rows; off += 4) {
        const int chunk = std::min(4, rows - off);
        auto pk = [&](int i) -> uint16_t* { return (i < chunk) ? kc.ptr[off + i] : kc.ptr[off]; };
        auto pv = [&](int i) -> uint16_t* { return (i < chunk) ? vc.ptr[off + i] : vc.ptr[off]; };
        store_fp16_rows4_musa_kernel<<<dim3(bx, unsigned(chunk)), dim3(256), 0, st>>>(
            k_in + size_t(off) * size_t(width),
            v_in + size_t(off) * size_t(width),
            pk(0), pv(0), pk(1), pv(1), pk(2), pv(2), pk(3), pv(3),
            width, at + 2 * off);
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
    if (!query || !k_fp16 || !v_fp16 || !output || tokens <= 0 || heads <= 0 || kv_heads <= 0 ||
        heads != kv_heads * 8 || (!at && pos < 0) || (at && max_keys <= 0)) {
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
    const int splits = calc_fp16_splits(bound, std::max(1, max_splits_1));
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
    if (!query || !k_fp16 || !v_fp16 || !ids || !counts || !output || capacity <= 0 ||
        tokens <= 0 || heads <= 0 || kv_heads <= 0 || heads != kv_heads * 8) {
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
    if (seqs.n > Fp16Seqs::kMax || heads <= 0 || kv_heads <= 0 || heads != kv_heads * 8) {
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
        // Keep legacy 4-slot chunking (direct1 / seqs4) verbatim whenever the opt-in direct1 mode is active.
        const bool use_seqs8 = fp16_seqs8_enabled() && direct1_max == 0 && count > 4;
        int off = 0;
        while (off < count) {
            const int rem = count - off;
            int chunk = (use_seqs8 && rem > 4) ? std::min(8, rem) : std::min(4, rem);
            int max_tok = 1;
            int max_room_chunk = 1;
            int max_sp = 1;
            int sp[8] = {1, 1, 1, 1, 1, 1, 1, 1};
            int str[8] = {kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats,
                          kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats, kFp16RecordFloats};
            for (int c = 0; c < chunk; ++c) {
                const auto& r = *rows_p[off + c];
                max_tok = std::max(max_tok, r.tokens);
                max_room_chunk = std::max(max_room_chunk, r.max_room());
                if (allow_split) {
                    const int cap = std::min(kFp16MaxSplits, r.score_stride / (r.tokens * kFp16RecordFloats));
                    sp[c] = calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count);
                    str[c] = sp[c] * kFp16RecordFloats;
                    max_sp = std::max(max_sp, sp[c]);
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
                        sp[c] = calc_fp16_seqs_split_count(std::max(1, r.max_room()), std::max(1, cap), count);
                        str[c] = sp[c] * kFp16RecordFloats;
                        max_sp = std::max(max_sp, sp[c]);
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
                    sa.toks[c] = r.tokens; sa.stride[c] = str[c]; sa.splits[c] = sp[c]; sa.rb[c] = r.row_base;
                    ma.out[c] = r.out; ma.sc[c] = r.score; ma.toks[c] = r.tokens;
                    ma.stride[c] = str[c]; ma.splits[c] = sp[c]; ma.rb[c] = r.row_base;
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

}  // namespace herd::qsa_fp16
