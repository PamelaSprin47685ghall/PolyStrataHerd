#pragma once

// Single-source-of-truth native SFU math helpers for MTT S80 (mp_21, MUSA 4.3.0).
//
// Verified via MTGPU MIR disassembly (`llc -march=mtgpu -mcpu=mp_21 -O3`):
//   - powf(base, j)  -> 381 MIs, 53 BBs, 14 VGPR -> pow_pos_int_fast : ~4 MIs, 0 BBs
//   - logf(x)        ->  65 MIs,  7 BBs          -> __musa_fast_log_f:  2 MIs (LOG2F_FF + FMUL)
//   - rsqrtf(x)      ->  46 MIs,  7 BBs          -> __musa_rsqrt_rn_f:  1 MI  (RSQ_FF)
//   - expf(x)        ->  35 MIs,  poly           -> __musa_exp2_f    :  2 MIs (FMUL + EXP2_FF)
//   - a / b          ->  27 MIs,  NR + branch    -> __musa_rcp_rn_f  :  1 MI  (RCP_FF)
//   - sqrtf(x)       ->  20 MIs                  -> __musa_sqrt_f    :  1 MI  (SQRT_FF)
//
// Safe on non-MUSA (CUDA, HIP, CPU host) builds via standard math fallbacks.

#if !defined(__MUSACC__) && !defined(__CUDACC__) && !defined(__HIPCC__)
#include <cmath>
#endif

namespace herd::musa_math {

inline constexpr float kLog2E = 1.4426950408889634f;
inline constexpr float kInvSqrt128 = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)

#if defined(__MUSACC__) || defined(__CUDACC__) || defined(__HIPCC__)
#define HERD_MUSA_MATH_FN __device__ __host__ __forceinline__
#else
#define HERD_MUSA_MATH_FN inline
#endif

HERD_MUSA_MATH_FN float exp2f_fast(float x) {
#if defined(__MUSA_ARCH__)
    return __musa_exp2_f(x);
#else
    return exp2f(x);
#endif
}

HERD_MUSA_MATH_FN float expf_fast(float x) {
#if defined(__MUSA_ARCH__)
    return __musa_exp2_f(x * kLog2E);
#else
    return expf(x);
#endif
}

HERD_MUSA_MATH_FN float rsqrtf_fast(float x) {
#if defined(__MUSA_ARCH__)
    return __musa_rsqrt_rn_f(x);
#elif defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

HERD_MUSA_MATH_FN float sqrtf_fast(float x) {
#if defined(__MUSA_ARCH__)
    return __musa_sqrt_f(x);
#else
    return sqrtf(x);
#endif
}

HERD_MUSA_MATH_FN float logf_fast(float x) {
#if defined(__MUSA_ARCH__)
    return __musa_fast_log_f(x);
#else
    return logf(x);
#endif
}

HERD_MUSA_MATH_FN float rcpf_fast(float x) {
#if defined(__MUSA_ARCH__)
    return __musa_rcp_rn_f(x);
#else
    return 1.0f / x;
#endif
}

HERD_MUSA_MATH_FN float sigmoidf_fast(float x) {
    return rcpf_fast(1.0f + expf_fast(-x));
}

HERD_MUSA_MATH_FN float softplusf_fast(float x) {
    return (x > 20.0f) ? x : logf_fast(1.0f + expf_fast(x));
}

// Fast base^j for strictly positive base and non-negative integer exponent (e.g. RoPE theta_scale^j).
// Returns 1.0f for j == 0 and 0.0f for non-positive or NaN base without producing NaN.
HERD_MUSA_MATH_FN float pow_pos_int_fast(float base, int j) {
    if (j == 0) return 1.0f;
    if (!(base > 0.0f)) return 0.0f;
    return exp2f_fast(static_cast<float>(j) * (logf_fast(base) * kLog2E));
}

#undef HERD_MUSA_MATH_FN

} // namespace herd::musa_math
