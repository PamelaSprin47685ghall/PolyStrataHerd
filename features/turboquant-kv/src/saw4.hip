#include "saw4_gpu.hpp"
#include "idx_pool_quant.hpp"

#include <herd_gpu/runtime.hpp>
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#include "herd_musa_no_shfl.cuh"
#endif
#if defined(__HIP_PLATFORM_AMD__)
#include "../../yarn-rope/include/yarn_rows_device.cuh"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

namespace herd::saw4 {
namespace {

constexpr int kMaxGridX = 2147483647;
constexpr int kCodesBytesPerGroup = kSawGroupDim / 2;  // 64 B per 128-dim half-head
constexpr float kInvSqrt128 = 0.08838834764831845f;    // 1 / sqrt(128)

// Exact same 128-element Rademacher WHT signs as turbo3.hip / turbo4.hip (Atomic Engine fa190d7):
//   Forward (analysis): T_fwd = (1/sqrt(128)) * D_s2 * H_128 * D_s1
//   Inverse (synthesis): T_inv = T_fwd^T = (1/sqrt(128)) * D_s1 * H_128 * D_s2
__device__ __constant__ int8_t kSign1[128] = {
 -1,1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,
 -1,1,1,-1,1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,
 -1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,1,-1,
 -1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1
};
__device__ __constant__ int8_t kSign2[128] = {
  1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,-1,-1,1,-1,1,1,1,
  1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,
  1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,
  1,-1,1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1
};

// Fixed pre-committed MSE clipping multipliers for uniform [-7, 7] quantization of
// 128-dim Gaussianized (H128-rotated) coordinates. Three are peak-anchored
// (stored step = peak * mult / 7); the fourth is rms-anchored (Max-1960 Gaussian optimum,
// stored step = kRmsStepMult * rms) and wins on mild-excess-kurtosis heads where peak/7
// over-clips the bulk. Selection is MSE-min over all candidates, so it can never regress.
#if !defined(__MUSA_BUILD__) && !defined(__HIP_PLATFORM_AMD__)
__device__ __constant__ double kCandMult[3] = {1.0, 0.85, 0.72};
#endif
constexpr double kRmsStepMult = 0.3356;   // Max-1960 optimal uniform step ~ 0.3356 * rms
constexpr int kPeakCandidates = 3;
constexpr int kNumCandidates = kPeakCandidates + 1;

// One 128-thread workgroup per 128-element half-head. Shared memory keeps the WHT
// independent of hardware wave size (wave32 and wave64).
__device__ __forceinline__ void hadamard128(float* v, int lane) {
#if defined(__MUSA_BUILD__)
    // Wave X2 (CF-06): 0-shfl 7-stage in-place SMEM WHT butterfly (bit-exact, reclaims 512 B implicit SMEM).
    const float x = herd::musa_reduce::wht128_smem_inplace(v, v[lane], lane);
    v[lane] = x;
    __syncthreads();
#elif defined(__HIP_PLATFORM_AMD__)
    // ROCm wave32 fast path: 5 shfl + 2 LDS butterflies (matching hachi_attention.hip),
    // reducing 7 LDS barriers to 3 syncs while preserving bit-order and avoiding WAR races.
    float x = v[lane];
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float y = __shfl_xor(x, step, 32);
        x = (lane & step) ? (y - x) : (x + y);
    }
    v[lane] = x;
    __syncthreads();
    const float lo = v[lane & ~32], hi = v[lane | 32];
    const float a = (lane & 32) ? (lo - hi) : (lo + hi);
    const int peer = lane ^ 64;
    const float plo = v[peer & ~32], phi = v[peer | 32];
    const float b = (lane & 32) ? (plo - phi) : (plo + phi);
    const float out = (lane & 64) ? (b - a) : (a + b);
    __syncthreads();
    v[lane] = out;
    __syncthreads();
#else
    for (int h = 1; h < 128; h *= 2) {
        const int base = (lane / h) * (2 * h) + (lane % h);
        if (lane < 64) {
            const float a = v[base];
            const float b = v[base + h];
            v[base] = a + b;
            v[base + h] = a - b;
        }
        __syncthreads();
    }
#endif
}

#if !defined(__MUSA_BUILD__) && !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ double round_even_f64(double x) {
    const double i = floor(x);
    const double frac = x - i;
    return i + (frac > 0.5 || (frac == 0.5 && fmod(i, 2.0) != 0.0) ? 1.0 : 0.0);
}

// Rounds a strictly positive scale candidate x to IEEE-754 binary16 (round-to-nearest-even),
// clamped to [0x0001, 0x7bff] so stored scales are strictly positive and finite.
__device__ __forceinline__ uint16_t scale_to_f16_bits(double x) {
    if (!isfinite(x)) return 0x7bffu;
    if (x <= 0.0) return 0x0001u;
    int e = 0;
    frexp(x, &e);
    --e;
    if (e > 15) return 0x7bffu;
    if (e < -14) {
        double s = round_even_f64(ldexp(x, 24));
        if (s < 1.0) s = 1.0;
        const uint32_t bits = static_cast<uint32_t>(s);
        if (bits > 0x03ffu) return 0x0400u;
        return static_cast<uint16_t>(bits);
    }
    uint32_t sig = static_cast<uint32_t>(round_even_f64(ldexp(x, 10 - e)));
    const uint32_t hidden = 1u << 10;
    if (sig == hidden * 2u) {
        ++e;
        sig = hidden;
    }
    if (e > 15) return 0x7bffu;
    return static_cast<uint16_t>((static_cast<uint32_t>(e + 15) << 10) | (sig - hidden));
}
#endif

__device__ __forceinline__ int quantize_s4(float y, float stored_scale) {
#if defined(__MUSA_BUILD__)
    const float mag = fminf(fabsf(y) / stored_scale, 7.0f);
    const int q = min(7, __float2int_rn(mag));
    return (y < 0.0f) ? -q : q;
#else
    float mag = fabsf(y) / stored_scale;
    if (mag > 7.0f) mag = 7.0f;
    int q = static_cast<int>(rintf(mag));
    if (q > 7) q = 7;
    return (y < 0.0f) ? -q : q;
#endif
}

// Encodes one 128-dim half-head into 64 code bytes + 1 FP16 scale using forward 128-pt
// Rademacher WHT (T_fwd) and fixed 4-candidate MSE-optimal clipping (3 peak-anchored +
// 1 rms-anchored; argmin over all four, so the rms candidate can never regress MSE).
template<bool Refine=false>
__device__ void encode_half(const float* src, uint8_t* dst_codes, uint16_t* dst_scale, int lane) {
    __shared__ float v[kSawGroupDim];
    __shared__ uint16_t cand_bits[kNumCandidates];
    __shared__ uint8_t s_q[kSawGroupDim];
    __shared__ uint16_t s_scale_bits;
    __shared__ int s_bad;

    if (lane == 0) s_bad = 0;
    const float raw = src[lane];
    v[lane] = raw * static_cast<float>(kSign1[lane]);
    __syncthreads();
    if (!isfinite(raw)) s_bad = 1;
    __syncthreads();

    float y = 0.0f;
    if (s_bad == 0) {
        hadamard128(v, lane);
        y = v[lane] * (kInvSqrt128 * static_cast<float>(kSign2[lane]));
        if (!isfinite(y)) s_bad = 1;
    }
    __syncthreads();
    // Non-finite input anywhere in the half-head (raw or post-WHT) fails closed:
    // store FP16 +Inf sentinel scale 0x7c00 and all-zero codes for this half-head.
    if (s_bad != 0) {
        if (lane == 0) {
            *dst_scale = 0x7c00u;
        }
        if ((reinterpret_cast<uintptr_t>(dst_codes) & 3u) == 0u) {
            if (lane < 16) reinterpret_cast<uint32_t*>(dst_codes)[lane] = 0u;
        } else if (lane < kCodesBytesPerGroup) {
            dst_codes[lane] = 0u;
        }
        return;
    }

#if defined(__MUSA_BUILD__)
    // Wave G4: Pure-FP32 + 32-lane warp-shuffle candidate MSE scoring on mp_21
    // (cuts 81.28 us -> 21.77 us = 3.73x faster by eliminating emulated FP64 trees + rintf;
    //  all stored scales are FP16 [10-bit mantissa] so FP32 [24-bit] preserves exact candidate choice).
    __shared__ float s_wpk[4];
    __shared__ float s_wss[4];
    __shared__ float s_werr[kNumCandidates][4];

    float pk = fabsf(y);
    float ss = y * y;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        pk = fmaxf(pk, __shfl_xor_sync(0xffffffffu, pk, off));
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    if ((lane & 31) == 0) {
        s_wpk[lane >> 5] = pk;
        s_wss[lane >> 5] = ss;
    }
    __syncthreads();
    const float peak = fmaxf(fmaxf(s_wpk[0], s_wpk[1]), fmaxf(s_wpk[2], s_wpk[3]));

    uint16_t best_bits = 0x3c00u;
    if (peak != 0.0f) {
        const float rms = sqrtf(((s_wss[0] + s_wss[1]) + (s_wss[2] + s_wss[3])) * (1.0f / float(kSawGroupDim)));
        if (lane < kNumCandidates) {
            const float cand = (lane == 0) ? (peak * (1.0f / 7.0f))
                             : (lane == 1) ? (peak * (0.85f / 7.0f))
                             : (lane == 2) ? (peak * (0.72f / 7.0f))
                                           : (static_cast<float>(kRmsStepMult) * rms);
            uint16_t bits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fminf(cand, 65504.0f))));
            if (!isfinite(cand) || bits >= 0x7c00u) bits = 0x7bffu;
            else if (bits == 0u) bits = 0x0001u;
            cand_bits[lane] = bits;
        }
        __syncthreads();
        const int warp = lane >> 5;
#pragma unroll
        for (int c = 0; c < kNumCandidates; ++c) {
            const float stored = __half2float(__ushort_as_half(cand_bits[c]));
            const int qi = quantize_s4(y, stored);
            const float d = y - static_cast<float>(qi) * stored;
            float e = d * d;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
            if ((lane & 31) == 0) s_werr[c][warp] = e;
        }
        __syncthreads();
        if (lane == 0) {
            best_bits = cand_bits[0];
            float best_err = (s_werr[0][0] + s_werr[0][1]) + (s_werr[0][2] + s_werr[0][3]);
            for (int c = 1; c < kNumCandidates; ++c) {
                const float tot = (s_werr[c][0] + s_werr[c][1]) + (s_werr[c][2] + s_werr[c][3]);
                if (tot < best_err) {
                    best_err = tot;
                    best_bits = cand_bits[c];
                }
            }
        }
    }
    if constexpr (Refine) {
        __shared__ float step;
        if (!lane) step = __half2float(__ushort_as_half(best_bits));
        __syncthreads();
        for (int iter = 0; iter < 3; ++iter) {
            const int qi = quantize_s4(y, step);
            float num = y * float(qi);
            float den = float(qi * qi);
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                num += __shfl_xor_sync(0xffffffffu, num, off);
                den += __shfl_xor_sync(0xffffffffu, den, off);
            }
            if ((lane & 31) == 0) {
                s_wpk[lane >> 5] = num;
                s_wss[lane >> 5] = den;
            }
            __syncthreads();
            if (!lane) {
                const float tnum = (s_wpk[0] + s_wpk[1]) + (s_wpk[2] + s_wpk[3]);
                const float tden = (s_wss[0] + s_wss[1]) + (s_wss[2] + s_wss[3]);
                if (tnum > 0.0f && tden > 0.0f) {
                    uint16_t bits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fminf(tnum / tden, 65504.0f))));
                    if (bits == 0u) bits = 0x0001u;
                    else if (bits >= 0x7c00u) bits = 0x7bffu;
                    step = __half2float(__ushort_as_half(bits));
                }
            }
            __syncthreads();
        }
        if (!lane) best_bits = __half_as_ushort(__float2half(step));
    }
#elif defined(__HIP_PLATFORM_AMD__)
    // ROCm FP32 + 32-lane warp-shuffle candidate MSE scoring (mirrors MUSA Wave G4),
    // eliminating FP64 double reduction trees and round_even_f64/frexp/ldexp on gfx1030.
    __shared__ float s_wpk[4];
    __shared__ float s_wss[4];
    __shared__ float s_werr[kNumCandidates][4];

    float pk = fabsf(y);
    float ss = y * y;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        pk = fmaxf(pk, __shfl_xor(pk, off, 32));
        ss += __shfl_xor(ss, off, 32);
    }
    if ((lane & 31) == 0) {
        s_wpk[lane >> 5] = pk;
        s_wss[lane >> 5] = ss;
    }
    __syncthreads();
    const float peak = fmaxf(fmaxf(s_wpk[0], s_wpk[1]), fmaxf(s_wpk[2], s_wpk[3]));

    uint16_t best_bits = 0x3c00u;
    if (peak != 0.0f) {
        const float rms = sqrtf(((s_wss[0] + s_wss[1]) + (s_wss[2] + s_wss[3])) * (1.0f / float(kSawGroupDim)));
        if (lane < kNumCandidates) {
            const float cand = (lane == 0) ? (peak * (1.0f / 7.0f))
                             : (lane == 1) ? (peak * (0.85f / 7.0f))
                             : (lane == 2) ? (peak * (0.72f / 7.0f))
                                           : (static_cast<float>(kRmsStepMult) * rms);
            uint16_t bits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fminf(cand, 65504.0f))));
            if (!isfinite(cand) || bits >= 0x7c00u) bits = 0x7bffu;
            else if (bits == 0u) bits = 0x0001u;
            cand_bits[lane] = bits;
        }
        __syncthreads();
        const int warp = lane >> 5;
#pragma unroll
        for (int c = 0; c < kNumCandidates; ++c) {
            const float stored = __half2float(__ushort_as_half(cand_bits[c]));
            const int qi = quantize_s4(y, stored);
            const float d = y - static_cast<float>(qi) * stored;
            float e = d * d;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) e += __shfl_xor(e, off, 32);
            if ((lane & 31) == 0) s_werr[c][warp] = e;
        }
        __syncthreads();
        if (lane == 0) {
            best_bits = cand_bits[0];
            float best_err = (s_werr[0][0] + s_werr[0][1]) + (s_werr[0][2] + s_werr[0][3]);
            for (int c = 1; c < kNumCandidates; ++c) {
                const float tot = (s_werr[c][0] + s_werr[c][1]) + (s_werr[c][2] + s_werr[c][3]);
                if (tot < best_err) {
                    best_err = tot;
                    best_bits = cand_bits[c];
                }
            }
        }
    }
    if constexpr (Refine) {
        __shared__ float step;
        if (!lane) step = __half2float(__ushort_as_half(best_bits));
        __syncthreads();
        for (int iter = 0; iter < 3; ++iter) {
            const int qi = quantize_s4(y, step);
            float num = y * float(qi);
            float den = float(qi * qi);
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                num += __shfl_xor(num, off, 32);
                den += __shfl_xor(den, off, 32);
            }
            if ((lane & 31) == 0) {
                s_wpk[lane >> 5] = num;
                s_wss[lane >> 5] = den;
            }
            __syncthreads();
            if (!lane) {
                const float tnum = (s_wpk[0] + s_wpk[1]) + (s_wpk[2] + s_wpk[3]);
                const float tden = (s_wss[0] + s_wss[1]) + (s_wss[2] + s_wss[3]);
                if (tnum > 0.0f && tden > 0.0f) {
                    uint16_t bits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fminf(tnum / tden, 65504.0f))));
                    if (bits == 0u) bits = 0x0001u;
                    else if (bits >= 0x7c00u) bits = 0x7bffu;
                    step = __half2float(__ushort_as_half(bits));
                }
            }
            __syncthreads();
        }
        if (!lane) best_bits = __half_as_ushort(__float2half(step));
    }
#else
    // ---- Parallel (all 128 lanes) peak / rms / 4-candidate MSE ----
    // Peak uses an exact block max (order-independent, bit-identical to the old serial loop).
    // rms and per-candidate MSE use deterministic balanced (tree) double reductions that are
    // wave-size independent and avoid gfx1030 double-shuffle codegen risk; all 128 lanes work
    // instead of a 512-op lane-0 serial loop.
    __shared__ double s_tree[kSawGroupDim];
    __shared__ double s_err[kNumCandidates][kSawGroupDim];

    v[lane] = fabsf(y);
    __syncthreads();
    for (int s = kSawGroupDim >> 1; s > 0; s >>= 1) {
        if (lane < s) v[lane] = fmaxf(v[lane], v[lane + s]);
        __syncthreads();
    }
    const float peak = v[0];

    uint16_t best_bits = 0x3c00u;  // all-zero half-head -> scale 1.0, all codes 0
    if (peak != 0.0f) {
        const double dy = static_cast<double>(y);
        s_tree[lane] = dy * dy;
        __syncthreads();
        for (int s = kSawGroupDim >> 1; s > 0; s >>= 1) {
            if (lane < s) s_tree[lane] += s_tree[lane + s];
            __syncthreads();
        }
        const double rms = sqrt(s_tree[0] / static_cast<double>(kSawGroupDim));

        // Every lane scores the same candidates. Convert each scale to the
        // exact binary16 format once, rather than doing 128 identical FP64
        // exponent and rounding calculations per candidate.
        if (lane < kPeakCandidates)
            cand_bits[lane] = scale_to_f16_bits((static_cast<double>(peak) * kCandMult[lane]) / 7.0);
        if (lane == kPeakCandidates) cand_bits[lane] = scale_to_f16_bits(kRmsStepMult * rms);
        __syncthreads();
        for (int c = 0; c < kNumCandidates; ++c) {
            const float stored = __half2float(__ushort_as_half(cand_bits[c]));
            const int qi = quantize_s4(y, stored);
            const double d = dy - static_cast<double>(qi) * static_cast<double>(stored);
            s_err[c][lane] = d * d;
        }
        __syncthreads();
        for (int s = kSawGroupDim >> 1; s > 0; s >>= 1) {
            if (lane < s) {
                for (int c = 0; c < kNumCandidates; ++c) s_err[c][lane] += s_err[c][lane + s];
            }
            __syncthreads();
        }
        if (lane == 0) {
            best_bits = cand_bits[0];
            double best_err = s_err[0][0];
            for (int c = 1; c < kNumCandidates; ++c) {
                if (s_err[c][0] < best_err) {
                    best_err = s_err[c][0];
                    best_bits = cand_bits[c];
                }
            }
        }
    }
    if constexpr (Refine) {
        __shared__ float step;
        if (!lane) step=__half2float(__ushort_as_half(best_bits));
        __syncthreads();
        for (int iter=0;iter<3;++iter) {
            const int qi=quantize_s4(y,step);
            s_tree[lane]=double(y)*qi;
            s_err[0][lane]=double(qi)*qi;
            __syncthreads();
            for (int s=64;s>0;s>>=1) {
                if (lane<s) { s_tree[lane]+=s_tree[lane+s]; s_err[0][lane]+=s_err[0][lane+s]; }
                __syncthreads();
            }
            if (!lane && s_tree[0]>0 && s_err[0][0]>0)
                step=__half2float(__ushort_as_half(scale_to_f16_bits(s_tree[0]/s_err[0][0])));
            __syncthreads();
        }
        if (!lane) best_bits=__half_as_ushort(__float2half(step));
    }
#endif
    if (lane == 0) {
        *dst_scale = best_bits;
        s_scale_bits = best_bits;
    }
    __syncthreads();

    const float stored = __half2float(__ushort_as_half(s_scale_bits));
    const int q = quantize_s4(y, stored);
    // q is strictly in [-7, 7]; nibble 0x8 (-8) can never be emitted.
    s_q[lane] = static_cast<uint8_t>(static_cast<unsigned>(q) & 0xFu);
    __syncthreads();

    if ((reinterpret_cast<uintptr_t>(dst_codes) & 3u) == 0u) {
        if (lane < 16) {
            const int base = lane * 8;
            const uint32_t b0 = static_cast<uint32_t>(s_q[base + 0]) |
                                (static_cast<uint32_t>(s_q[base + 1]) << 4);
            const uint32_t b1 = static_cast<uint32_t>(s_q[base + 2]) |
                                (static_cast<uint32_t>(s_q[base + 3]) << 4);
            const uint32_t b2 = static_cast<uint32_t>(s_q[base + 4]) |
                                (static_cast<uint32_t>(s_q[base + 5]) << 4);
            const uint32_t b3 = static_cast<uint32_t>(s_q[base + 6]) |
                                (static_cast<uint32_t>(s_q[base + 7]) << 4);
            reinterpret_cast<uint32_t*>(dst_codes)[lane] =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    } else if (lane < kCodesBytesPerGroup) {
        const int base = lane * 2;
        dst_codes[lane] = static_cast<uint8_t>(s_q[base] | (s_q[base + 1] << 4));
    }
}

template<bool Refine=false>
__global__ void encode_kernel(const float* input, uint8_t* codes, uint16_t* scales,
                              int width, int64_t pos, int rows, const long long* at,
                              int64_t ring_mask = 0) {
    const int lane = threadIdx.x;
    const int groups = width / kSawGroupDim;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = static_cast<int>(item % groups);
    const int64_t target = (at ? static_cast<int64_t>(*at) : pos) + row;
    if (target < 0) HERD_GPU_TRAP();
    const int64_t row_slot = ring_mask ? (target & ring_mask) : target;
    const int64_t group_slot = row_slot * groups + group;
    encode_half<Refine>(input + row * width + group * kSawGroupDim,
                codes + group_slot * kCodesBytesPerGroup,
                scales + group_slot,
                lane);
}

__device__ __forceinline__ void encode_row_half(const float* input, const RowCaches& caches,
                                                int width, int groups, int64_t row, int group,
                                                const long long* at, int64_t ring_mask = 0) {
    const int64_t target = static_cast<int64_t>(at[2 * row]);
    if (target < 0) HERD_GPU_TRAP();
    const int64_t row_slot = ring_mask ? (target & ring_mask) : target;
    const int64_t group_slot = row_slot * groups + group;
    encode_half(input + row * width + group * kSawGroupDim,
                static_cast<uint8_t*>(caches.codes[row]) + group_slot * kCodesBytesPerGroup,
                caches.scales[row] + group_slot, threadIdx.x);
}

__global__ void encode_rows_kernel(const float* input, const RowCaches* source, int width,
                                   int rows, const long long* at, int64_t ring_mask = 0) {
    const int groups = width / kSawGroupDim;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    encode_row_half(input, *source, width, groups, row, static_cast<int>(item % groups), at, ring_mask);
}

__device__ __forceinline__ float forward_h128(float raw, int lane) {
    __shared__ float v[kSawGroupDim];
    v[lane] = raw * static_cast<float>(kSign1[lane]);
    __syncthreads();
    hadamard128(v, lane);
    return v[lane] * (kInvSqrt128 * static_cast<float>(kSign2[lane]));
}

#if defined(__HIP_PLATFORM_AMD__)
// Use one CTA per SAW half-head, retaining the original codec's parallelism.
// Each CTA still norms the *entire* head, as eight separate 32-lane partials
// in the same order as the standalone 256-thread YaRN kernel.
__global__ void yarn_q_h128(const float* __restrict__ input, const float* __restrict__ norm,
                            float* __restrict__ output, int n_rot, float theta_scale, float eps,
                              const long long* __restrict__ at, strata::poly::RopeYarn yarn) {
    const int lane = threadIdx.x;
    const int row = blockIdx.y;
    const int heads = gridDim.x / kSawScalesPerHead;
    const int group = blockIdx.x;
    const int head = row * heads + group / kSawScalesPerHead;
    const float* x = input + head * (2 * kHeadDim);
    __shared__ float part[kHeadDim / 32];
    const float a = x[lane], b = x[lane + kSawGroupDim];
    float ss0, ss1;
    {
#pragma clang fp contract(off)
        ss0 = yarn::detail::sum_squares_32(a * a);
        ss1 = yarn::detail::sum_squares_32(b * b);
    }
    if ((lane & 31) == 0) {
        part[lane / 32] = ss0;
        part[(lane + kSawGroupDim) / 32] = ss1;
    }
    __syncthreads();
    const float scale = yarn::detail::rms_scale(part, kHeadDim / 32, kHeadDim, eps);
    const int i = group % kSawScalesPerHead * kSawGroupDim + lane;
    const float raw = yarn::detail::rotate_component(x, norm, i, n_rot, theta_scale,
                                                     float(at[2 * row + 1]), scale, yarn);
    output[head * kHeadDim + i] = forward_h128(raw, lane);
}
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__MUSA_BUILD__)
__global__ void encode_kv_kernel(const float* k, const float* v,
                                 uint8_t* k_codes, uint16_t* k_scales,
                                 uint8_t* v_codes, uint16_t* v_scales,
                                 int width, int64_t pos, int rows, const long long* at,
                                 int64_t ring_mask = 0) {
    const int lane = threadIdx.x;
    const int groups = width / kSawGroupDim;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = static_cast<int>(item % groups);
    const int64_t target = (at ? static_cast<int64_t>(*at) : pos) + row;
    if (target < 0) HERD_GPU_TRAP();
    const int64_t row_slot = ring_mask ? (target & ring_mask) : target;
    const int64_t group_slot = row_slot * groups + group;
    const bool value = blockIdx.y != 0;
    encode_half<false>((value ? v : k) + row * width + group * kSawGroupDim,
                       (value ? v_codes : k_codes) + group_slot * kCodesBytesPerGroup,
                       (value ? v_scales : k_scales) + group_slot,
                       lane);
}

__global__ void encode_kv_rows(const float* k, const float* v, const RowCaches* kc, const RowCaches* vc,
                               int width, const long long* at, int64_t ring_mask = 0) {
    const bool value = blockIdx.z != 0;
    encode_row_half(value ? v : k, *(value ? vc : kc), width, width / kSawGroupDim,
                    blockIdx.y, blockIdx.x, at, ring_mask);
}

#if !defined(__MUSA_BUILD__)
__global__ void encode_kv_rows_host(const float* k, const float* v, RowCaches kc, RowCaches vc,
                                    int width, const long long* at, int64_t ring_mask = 0) {
    const bool value = blockIdx.z != 0;
    encode_row_half(value ? v : k, value ? vc : kc, width, width / kSawGroupDim,
                    blockIdx.y, blockIdx.x, at, ring_mask);
}
#endif

#if defined(__MUSA_BUILD__)
// Zero-local-memory scalar specializations for MUSA 4.3 Graph capture:
// Passing by-value RowCaches[32] (1024 B) spills to per-thread local memory on mp_21,
// causing musaGraphInstantiateWithFlags to permanently reserve ~232 MiB per graph node!
__global__ void encode_kv_rows_musa1(const float* k, const float* v,
                                     uint8_t* kc0, uint16_t* ks0,
                                     uint8_t* vc0, uint16_t* vs0,
                                     int width, const long long* at, int64_t ring_mask = 0) {
    const bool value = blockIdx.z != 0;
    const int groups = width / kSawGroupDim;
    const int64_t target = static_cast<int64_t>(at[0]);
    if (target < 0) HERD_GPU_TRAP();
    const int64_t row_slot = ring_mask ? (target & ring_mask) : target;
    const int64_t group_slot = row_slot * groups + blockIdx.x;
    encode_half((value ? v : k) + blockIdx.x * kSawGroupDim,
                (value ? vc0 : kc0) + group_slot * kCodesBytesPerGroup,
                (value ? vs0 : ks0) + group_slot, threadIdx.x);
}

__global__ void encode_kv_rows_musa4(const float* k, const float* v,
                                     uint8_t* kc0, uint16_t* ks0, uint8_t* vc0, uint16_t* vs0,
                                     uint8_t* kc1, uint16_t* ks1, uint8_t* vc1, uint16_t* vs1,
                                     uint8_t* kc2, uint16_t* ks2, uint8_t* vc2, uint16_t* vs2,
                                     uint8_t* kc3, uint16_t* ks3, uint8_t* vc3, uint16_t* vs3,
                                     int width, const long long* at, int64_t ring_mask = 0) {
    const bool value = blockIdx.z != 0;
    const int row = static_cast<int>(blockIdx.y);
    const int groups = width / kSawGroupDim;
    const int64_t target = static_cast<int64_t>(at[2 * row]);
    if (target < 0) HERD_GPU_TRAP();
    const int64_t row_slot = ring_mask ? (target & ring_mask) : target;
    const int64_t group_slot = row_slot * groups + blockIdx.x;
    uint8_t* c_ptr = nullptr;
    uint16_t* s_ptr = nullptr;
    switch (row) {
        case 0: c_ptr = value ? vc0 : kc0; s_ptr = value ? vs0 : ks0; break;
        case 1: c_ptr = value ? vc1 : kc1; s_ptr = value ? vs1 : ks1; break;
        case 2: c_ptr = value ? vc2 : kc2; s_ptr = value ? vs2 : ks2; break;
        default: c_ptr = value ? vc3 : kc3; s_ptr = value ? vs3 : ks3; break;
    }
    encode_half((value ? v : k) + int64_t(row) * width + blockIdx.x * kSawGroupDim,
                c_ptr + group_slot * kCodesBytesPerGroup,
                s_ptr + group_slot, threadIdx.x);
}
#endif
#endif

// Forward 128-pt Rademacher WHT, bit-identical to turbo4.hip's analysis() kernel.
__global__ void rotate_h128_kernel(float* x, int width, int rows) {
    const int lane = threadIdx.x;
    const int groups = width / kSawGroupDim;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = static_cast<int>(item % groups);
    float* p = x + row * width + group * kSawGroupDim;
    p[lane] = forward_h128(p[lane], lane);
}

template <bool INVERSE_WHT>
__global__ void decode_kernel(const uint8_t* codes, const uint16_t* scales, float* output,
                              int width, int64_t first, int rows) {
    const int lane = threadIdx.x;
    const int groups = width / kSawGroupDim;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = static_cast<int>(item % groups);
    const int64_t group_slot = (first + row) * groups + group;
    const float scale = __half2float(__ushort_as_half(scales[group_slot]));
    const uint8_t byte = codes[group_slot * kCodesBytesPerGroup + (lane >> 1)];
    const uint32_t nib = (static_cast<uint32_t>(byte) >> (4 * (lane & 1))) & 0xFu;
    const int q = static_cast<int>(nib << 28) >> 28;
    const float val = static_cast<float>(q) * scale;
    if constexpr (INVERSE_WHT) {
        __shared__ float v[kSawGroupDim];
        v[lane] = val * static_cast<float>(kSign2[lane]);
        __syncthreads();
        hadamard128(v, lane);
        output[row * width + group * kSawGroupDim + lane] =
            v[lane] * (kInvSqrt128 * static_cast<float>(kSign1[lane]));
    } else {
        output[row * width + group * kSawGroupDim + lane] = val;
    }
}

#if defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
void check_launch() {
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "SAW4 HIP launch failed: %s\n", hipGetErrorString(err));
        std::abort();
    }
}
#else
inline void check_launch() {}
#endif

inline bool valid_f16_scale(uint16_t bits) noexcept {
    // Must be strictly positive and finite: sign bit 0, non-zero magnitude, exponent != 31.
    return (bits & 0x8000u) == 0u && (bits & 0x7fffu) != 0u && (bits & 0x7c00u) != 0x7c00u;
}

void store_impl(const float* input, void* codes, uint16_t* scales, int width,
                int64_t pos, int rows, const long long* at, void* stream,
                int64_t ring_mask = 0) {
    if (width <= 0 || (width % kSawGroupDim) != 0 || rows < 0 || (!at && pos < 0) ||
        (rows && (!input || !codes || !scales)) ||
        static_cast<int64_t>(rows) * (width / kSawGroupDim) > kMaxGridX) {
        std::fprintf(stderr, "SAW4: invalid store arguments\n");
        std::abort();
    }
    if (!rows) return;
    const int blocks = rows * (width / kSawGroupDim);
    hipLaunchKernelGGL((encode_kernel<false>), dim3(blocks), dim3(kSawGroupDim), 0,
                       reinterpret_cast<hipStream_t>(stream), input,
                       static_cast<uint8_t*>(codes), scales, width, pos, rows, at, ring_mask);
    check_launch();
}

void store_rows_impl(const float* input, const RowCaches& caches, int width,
                     int rows, const long long* at, void* stream,
                     int64_t ring_mask = 0) {
    if (width <= 0 || (width % kSawGroupDim) != 0 || rows < 0 || rows > RowCaches::kMax ||
        (rows && (!input || !at)) ||
        static_cast<int64_t>(rows) * (width / kSawGroupDim) > kMaxGridX) {
        std::fprintf(stderr, "SAW4: invalid row store arguments\n");
        std::abort();
    }
    for (int r = 0; r < rows; ++r) {
        if (!caches.codes[r] || !caches.scales[r]) {
            std::fprintf(stderr, "SAW4: null row cache\n");
            std::abort();
        }
    }
    if (!rows) return;
    // Host RowCaches is a stack object; pass per-row scalar pointers (never its
    // address) so the by-value 32-slot array never spills to per-thread LMEM.
    for (int r = 0; r < rows; ++r) {
        hipLaunchKernelGGL((encode_kernel<false>), dim3(width / kSawGroupDim), dim3(kSawGroupDim), 0,
                           reinterpret_cast<hipStream_t>(stream),
                           input + static_cast<int64_t>(r) * width,
                           static_cast<uint8_t*>(caches.codes[r]), caches.scales[r],
                           width, int64_t{0}, 1, at + 2 * r, ring_mask);
    }
    check_launch();
}

void gather_impl(const void* codes, const uint16_t* scales, float* output, int width,
                 int64_t first, int rows, void* stream, bool inverse_wht) {
    if (width <= 0 || (width % kSawGroupDim) != 0 || rows < 0 || first < 0 ||
        (rows && (!codes || !scales || !output)) ||
        static_cast<int64_t>(rows) * (width / kSawGroupDim) > kMaxGridX) {
        std::fprintf(stderr, "SAW4: invalid gather arguments\n");
        std::abort();
    }
    if (!rows) return;
    const int blocks = rows * (width / kSawGroupDim);
    if (inverse_wht) {
        hipLaunchKernelGGL(decode_kernel<true>, dim3(blocks), dim3(kSawGroupDim), 0,
                           reinterpret_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(codes), scales, output,
                           width, first, rows);
    } else {
        hipLaunchKernelGGL(decode_kernel<false>, dim3(blocks), dim3(kSawGroupDim), 0,
                           reinterpret_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(codes), scales, output,
                           width, first, rows);
    }
    check_launch();
}

}  // namespace

bool validate_host_plane_bytes(const uint8_t* codes, const uint8_t* scale_bytes,
                               int kv_heads, int rows) noexcept {
    if (kv_heads <= 0 || rows < 0) return false;
    if (rows == 0) return true;
    if (!codes || !scale_bytes) return false;
    const size_t h = static_cast<size_t>(kv_heads);
    const size_t r = static_cast<size_t>(rows);
    if (r > std::numeric_limits<size_t>::max() / h) return false;
    const size_t total_heads = r * h;
    if (total_heads > std::numeric_limits<size_t>::max() / kCodesBytesPerHead) return false;
    if (total_heads > std::numeric_limits<size_t>::max() / kSawScalesPerHead) return false;
    const size_t total_scales = total_heads * kSawScalesPerHead;
    if (total_scales > std::numeric_limits<size_t>::max() / kScaleBytesPerGroup) return false;

    for (size_t s_idx = 0; s_idx < total_scales; ++s_idx) {
        uint16_t s = 0;
        std::memcpy(&s, scale_bytes + s_idx * kScaleBytesPerGroup, sizeof(s));
        if (!valid_f16_scale(s)) return false;
    }
    const size_t total_code_bytes = total_heads * kCodesBytesPerHead;
    for (size_t b = 0; b < total_code_bytes; ++b) {
        const uint8_t v = codes[b];
        if ((v & 0x0Fu) == 0x08u || (v & 0xF0u) == 0x80u) return false;
    }
    return true;
}

bool validate_host_plane(const uint8_t* codes, const uint16_t* scales,
                         int kv_heads, int rows) noexcept {
    return validate_host_plane_bytes(
        codes, reinterpret_cast<const uint8_t*>(scales), kv_heads, rows);
}

void store_inkling(const float* input, void* codes, uint16_t* scales, int width,
                   int64_t pos, int rows, const long long* at, void* stream) {
    if (width <= 0 || width % kSawGroupDim || rows < 0 || (!at && pos < 0) ||
        (rows && (!input || !codes || !scales)) ||
        int64_t(rows)*(width/kSawGroupDim)>kMaxGridX) {
        std::fprintf(stderr,"SAW4: invalid store arguments\n"); std::abort();
    }
    if (!rows) return;
    hipLaunchKernelGGL((encode_kernel<true>),dim3(rows*(width/kSawGroupDim)),dim3(kSawGroupDim),0,
                       reinterpret_cast<hipStream_t>(stream),input,static_cast<uint8_t*>(codes),scales,
                       width,pos,rows,at);
    check_launch();
}

void store_key(const float* input, void* k_codes, uint16_t* k_scales, int width,
               int64_t pos, int rows, const long long* at, void* stream,
               int64_t ring_mask) {
    store_impl(input, k_codes, k_scales, width, pos, rows, at, stream, ring_mask);
}

void store_value(const float* input, void* v_codes, uint16_t* v_scales, int width,
                 int64_t pos, int rows, const long long* at, void* stream,
                 int64_t ring_mask) {
    store_impl(input, v_codes, v_scales, width, pos, rows, at, stream, ring_mask);
}

void store_key_rows(const float* input, const RowCaches& caches, int width,
                    int rows, const long long* at, void* stream,
                    int64_t ring_mask) {
    store_rows_impl(input, caches, width, rows, at, stream, ring_mask);
}

void store_value_rows(const float* input, const RowCaches& caches, int width,
                      int rows, const long long* at, void* stream,
                      int64_t ring_mask) {
    store_rows_impl(input, caches, width, rows, at, stream, ring_mask);
}

void store_rows_device(const float* input, const RowCaches* caches, int width,
                       int rows, const long long* at, void* stream,
                       int64_t ring_mask) {
    hipLaunchKernelGGL(encode_rows_kernel, dim3(rows * (width / kSawGroupDim)), dim3(kSawGroupDim),
                       0, reinterpret_cast<hipStream_t>(stream), input, caches, width, rows, at, ring_mask);
    check_launch();
}

void rotate_query_h128(float* x, int width, int rows, void* stream) {
    if (width <= 0 || (width % kSawGroupDim) != 0 || rows < 0 || (rows && !x)) {
        std::fprintf(stderr, "SAW4: invalid rotate_query_h128 arguments\n");
        std::abort();
    }
    const int groups = width / kSawGroupDim;
    if (static_cast<int64_t>(rows) * groups > kMaxGridX) {
        std::fprintf(stderr, "SAW4: rotate_query_h128 grid overflow\n");
        std::abort();
    }
    if (!rows) return;
    hipLaunchKernelGGL(rotate_h128_kernel, dim3(rows * groups), dim3(kSawGroupDim), 0,
                       reinterpret_cast<hipStream_t>(stream), x, width, rows);
    check_launch();
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__MUSA_BUILD__)
void store_kv(const float* k, const float* v, void* k_codes, uint16_t* k_scales,
              void* v_codes, uint16_t* v_scales, int width, int64_t pos, int rows,
              const long long* at, void* stream, int64_t ring_mask) {
    if (width <= 0 || (width % kSawGroupDim) != 0 || rows < 0 || (!at && pos < 0) ||
        (rows && (!k || !v || !k_codes || !k_scales || !v_codes || !v_scales)) ||
        static_cast<int64_t>(rows) * (width / kSawGroupDim) > kMaxGridX) {
        std::fprintf(stderr, "SAW4: invalid store_kv arguments\n");
        std::abort();
    }
    if (!rows) return;
    const int blocks = rows * (width / kSawGroupDim);
    hipLaunchKernelGGL(encode_kv_kernel, dim3(blocks, 2), dim3(kSawGroupDim), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       k, v, static_cast<uint8_t*>(k_codes), k_scales,
                       static_cast<uint8_t*>(v_codes), v_scales,
                       width, pos, rows, at, ring_mask);
    check_launch();
}

void store_kv_rows(const float* k, const float* v, const RowCaches& kc, const RowCaches& vc,
                   int width, int rows, const long long* at, void* stream,
                   int64_t ring_mask) {
    if (width <= 0 || (width % kSawGroupDim) != 0 || rows < 0 || rows > RowCaches::kMax ||
        (rows && (!k || !v || !at)) ||
        static_cast<int64_t>(rows) * (width / kSawGroupDim) > kMaxGridX) {
        std::fprintf(stderr, "SAW4: invalid kv row store arguments\n");
        std::abort();
    }
    for (int r = 0; r < rows; ++r) {
        if (!kc.codes[r] || !kc.scales[r] || !vc.codes[r] || !vc.scales[r]) {
            std::fprintf(stderr, "SAW4: null kv row cache\n");
            std::abort();
        }
    }
    if (!rows) return;
#if defined(__MUSA_BUILD__)
    // Wave M8-D (Bug A1): Always chunk arbitrary rows in 1..RowCaches::kMax into <=4-row
    // scalar-pointer launches on MUSA so we NEVER fall into by-value RowCaches[32]
    // encode_kv_rows_host (which spills 1,024 B/thread LMEM and explodes graph VRAM by ~1.28 GiB).
    const unsigned groups = static_cast<unsigned>(width / kSawGroupDim);
    for (int base = 0; base < rows; base += 4) {
        const int chunk = (rows - base) >= 4 ? 4 : (rows - base);
        if (chunk == 1) {
            hipLaunchKernelGGL(encode_kv_rows_musa1, dim3(groups, 1, 2), dim3(kSawGroupDim),
                               0, reinterpret_cast<hipStream_t>(stream),
                               k + size_t(base) * size_t(width), v + size_t(base) * size_t(width),
                               static_cast<uint8_t*>(kc.codes[base]), kc.scales[base],
                               static_cast<uint8_t*>(vc.codes[base]), vc.scales[base],
                               width, at + 2 * base, ring_mask);
        } else {
            const int r1 = base + (chunk > 1 ? 1 : 0);
            const int r2 = base + (chunk > 2 ? 2 : 0);
            const int r3 = base + (chunk > 3 ? 3 : 0);
            hipLaunchKernelGGL(encode_kv_rows_musa4, dim3(groups, static_cast<unsigned>(chunk), 2), dim3(kSawGroupDim),
                               0, reinterpret_cast<hipStream_t>(stream),
                               k + size_t(base) * size_t(width), v + size_t(base) * size_t(width),
                               static_cast<uint8_t*>(kc.codes[base]), kc.scales[base], static_cast<uint8_t*>(vc.codes[base]), vc.scales[base],
                               static_cast<uint8_t*>(kc.codes[r1]), kc.scales[r1], static_cast<uint8_t*>(vc.codes[r1]), vc.scales[r1],
                               static_cast<uint8_t*>(kc.codes[r2]), kc.scales[r2], static_cast<uint8_t*>(vc.codes[r2]), vc.scales[r2],
                               static_cast<uint8_t*>(kc.codes[r3]), kc.scales[r3], static_cast<uint8_t*>(vc.codes[r3]), vc.scales[r3],
                               width, at + 2 * base, ring_mask);
        }
        check_launch();
    }
    return;
#else
    hipLaunchKernelGGL(encode_kv_rows_host, dim3(width / kSawGroupDim, rows, 2), dim3(kSawGroupDim),
                       0, reinterpret_cast<hipStream_t>(stream), k, v, kc, vc, width, at, ring_mask);
    check_launch();
#endif
}

void store_kv_rows_device(const float* k, const float* v, const RowCaches* kc, const RowCaches* vc,
                          int width, int rows, const long long* at, void* stream,
                          int64_t ring_mask) {
    hipLaunchKernelGGL(encode_kv_rows, dim3(width / kSawGroupDim, rows, 2), dim3(kSawGroupDim),
                       0, reinterpret_cast<hipStream_t>(stream), k, v, kc, vc, width, at, ring_mask);
    check_launch();
}
#endif

#if defined(__MUSA_BUILD__)
namespace {

// Wave K (Black Magic 2): Shared zero-LMEM 256-thread (2x128 half-head) SAW4 MSE encoder.
// Encodes an already H128-rotated float y (per thread tid = sub*128 + lane) into
// codes_base / scales_base at (target_pos, kvh, sub).
// All callers supply __shared__ buffers so this helper allocates 0 bytes of local memory.
__device__ __forceinline__ void saw4_encode_y_256(
    float y,
    int bad_flag,
    uint8_t* __restrict__ codes_base,
    uint16_t* __restrict__ scales_base,
    int kv_heads,
    int kvh,
    long long target_pos,
    int sub,
    int lane,
    float s_wpk[2][4],
    float s_wss[2][4],
    float s_werr[2][kNumCandidates][4],
    uint16_t cand_bits[2][kNumCandidates],
    uint16_t s_scale_bits[2],
    uint8_t s_q[2][kSawGroupDim],
    float s_sv[2][kSawGroupDim]) {
    if (bad_flag != 0) y = 0.0f;

    const float pk = fabsf(y);
    const float sq = y * y;
    s_sv[sub][lane] = pk;
    __syncthreads();
    if ((lane & 31) == 0) {
        s_wpk[sub][lane >> 5] = herd::musa_reduce::reduce32_max_tree(&s_sv[sub][lane]);
    }
    __syncthreads();
    s_sv[sub][lane] = sq;
    __syncthreads();
    if ((lane & 31) == 0) {
        s_wss[sub][lane >> 5] = herd::musa_reduce::reduce32_sum_tree(&s_sv[sub][lane]);
    }
    __syncthreads();
    const float peak = fmaxf(fmaxf(s_wpk[sub][0], s_wpk[sub][1]), fmaxf(s_wpk[sub][2], s_wpk[sub][3]));
    const float rms = sqrtf(((s_wss[sub][0] + s_wss[sub][1]) + (s_wss[sub][2] + s_wss[sub][3])) * (1.0f / float(kSawGroupDim)));
    if (lane < kNumCandidates) {
        if (peak != 0.0f) {
            const float cand = (lane == 0) ? (peak * (1.0f / 7.0f))
                             : (lane == 1) ? (peak * (0.85f / 7.0f))
                             : (lane == 2) ? (peak * (0.72f / 7.0f))
                                           : (static_cast<float>(kRmsStepMult) * rms);
            uint16_t bits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fminf(cand, 65504.0f))));
            if (!isfinite(cand) || bits >= 0x7c00u) bits = 0x7bffu;
            else if (bits == 0u) bits = 0x0001u;
            cand_bits[sub][lane] = bits;
        } else {
            cand_bits[sub][lane] = 0x3c00u;
        }
    }
    __syncthreads();

    const int warp = lane >> 5;
#pragma unroll 1
    for (int c = 0; c < kNumCandidates; ++c) {
        const float stored = __half2float(__ushort_as_half(cand_bits[sub][c]));
        const int qi = quantize_s4(y, stored);
        const float diff = y - static_cast<float>(qi) * stored;
        s_sv[sub][lane] = diff * diff;
        __syncthreads();
        if ((lane & 31) == 0) {
            s_werr[sub][c][warp] = herd::musa_reduce::reduce32_sum_tree(&s_sv[sub][lane]);
        }
        __syncthreads();
    }

    if (lane == 0) {
        uint16_t best_bits = 0x3c00u;
        if (peak != 0.0f) {
            best_bits = cand_bits[sub][0];
            float best_err = (s_werr[sub][0][0] + s_werr[sub][0][1]) +
                             (s_werr[sub][0][2] + s_werr[sub][0][3]);
            for (int c = 1; c < kNumCandidates; ++c) {
                const float tot = (s_werr[sub][c][0] + s_werr[sub][c][1]) +
                                  (s_werr[sub][c][2] + s_werr[sub][c][3]);
                if (tot < best_err) {
                    best_err = tot;
                    best_bits = cand_bits[sub][c];
                }
            }
        }
        s_scale_bits[sub] = best_bits;
    }
    __syncthreads();

    const int group = kvh * 2 + sub;
    const int64_t group_slot = int64_t(target_pos) * int64_t(kv_heads * 2) + group;
    uint8_t* dst_codes = codes_base + group_slot * kCodesBytesPerGroup;
    uint16_t* dst_scale = scales_base + group_slot;

    const float stored = __half2float(__ushort_as_half(s_scale_bits[sub]));
    const int q = quantize_s4(y, stored);
    s_q[sub][lane] = static_cast<uint8_t>(static_cast<unsigned>(q) & 0xFu);
    __syncthreads();

    if (bad_flag != 0) {
        if (lane == 0) *dst_scale = 0x7c00u;
        if ((reinterpret_cast<uintptr_t>(dst_codes) & 3u) == 0u) {
            if (lane < 16) reinterpret_cast<uint32_t*>(dst_codes)[lane] = 0u;
        } else if (lane < kCodesBytesPerGroup) {
            dst_codes[lane] = 0u;
        }
    } else {
        if (lane == 0) *dst_scale = s_scale_bits[sub];
        if ((reinterpret_cast<uintptr_t>(dst_codes) & 3u) == 0u) {
            if (lane < 16) {
                const int base = lane * 8;
                const uint32_t b0 = static_cast<uint32_t>(s_q[sub][base + 0]) |
                                    (static_cast<uint32_t>(s_q[sub][base + 1]) << 4);
                const uint32_t b1 = static_cast<uint32_t>(s_q[sub][base + 2]) |
                                    (static_cast<uint32_t>(s_q[sub][base + 3]) << 4);
                const uint32_t b2 = static_cast<uint32_t>(s_q[sub][base + 4]) |
                                    (static_cast<uint32_t>(s_q[sub][base + 5]) << 4);
                const uint32_t b3 = static_cast<uint32_t>(s_q[sub][base + 6]) |
                                    (static_cast<uint32_t>(s_q[sub][base + 7]) << 4);
                reinterpret_cast<uint32_t*>(dst_codes)[lane] =
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        } else if (lane < kCodesBytesPerGroup) {
            const int base = lane * 2;
            dst_codes[lane] = static_cast<uint8_t>(s_q[sub][base] | (s_q[sub][base + 1] << 4));
        }
    }
}

__device__ __forceinline__ void saw4_encode_hot_row_256(
    const uint16_t* __restrict__ hot_plane,
    uint8_t* __restrict__ codes_base,
    uint16_t* __restrict__ scales_base,
    int kv_heads,
    int kvh,
    long long row_p,
    int tid,
    int sub,
    int lane,
    int s_bad[2],
    float s_wpk[2][4],
    float s_wss[2][4],
    float s_werr[2][kNumCandidates][4],
    uint16_t cand_bits[2][kNumCandidates],
    uint16_t s_scale_bits[2],
    uint8_t s_q[2][kSawGroupDim],
    float s_sv[2][kSawGroupDim]) {
    const size_t slot = size_t(row_p & 127);
    const uint16_t bits = hot_plane[(slot * size_t(kv_heads) + size_t(kvh)) * 256u + size_t(tid)];
    if (tid < 2) s_bad[tid] = 0;
    __syncthreads();
    const float y = __half2float(__ushort_as_half(bits));
    if (!isfinite(y)) s_bad[sub] = 1;
    __syncthreads();
    saw4_encode_y_256(y, s_bad[sub], codes_base, scales_base, kv_heads, kvh, row_p, sub, lane,
                      s_wpk, s_wss, s_werr, cand_bits, s_scale_bits, s_q, s_sv);
}

// Wave M10-A1: Lift all 5-in-1 QSA prep shared scratch into ONE caller-owned struct so
// q4_prep_5in1_window_musa_kernel's 3 template instantiations (<false,1>, <USE_HOT,2>, <false,3>)
// share a single 1,532 B static allocation (~2,064 B ELF <= 3,072 B mp_21 4-Cluster cliff)
// instead of tripling sv+sw_r to 4,176 B!
struct Q4Prep5in1Smem {
    float sv[2][kSawGroupDim];                  // 1,024 B
    float sw_r[8];                              //    32 B
    int s_bad[2];                               //     8 B
    float s_wpk[2][4];                          //    32 B
    float s_wss[2][4];                          //    32 B
    float s_werr[2][kNumCandidates][4];         //   128 B
    uint16_t cand_bits[2][kNumCandidates];      //    16 B
    uint16_t s_scale_bits[2];                   //     4 B
    uint8_t s_q[2][kSawGroupDim];               //   256 B
};

template <bool USE_HOT = false, int MODE = 0, int N_HEAD = 16, int N_KV = 2>
__device__ __forceinline__ void q4_prep_5in1_body(
    Q4Prep5in1Smem& sm,
    const float* __restrict__ qg_row,
    const float* __restrict__ kraw_row,
    const float* __restrict__ vraw_row,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ q_out_row,
    uint8_t* __restrict__ k_codes_base, uint16_t* __restrict__ k_scales_base,
    uint8_t* __restrict__ v_codes_base, uint16_t* __restrict__ v_scales_base,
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
    uint16_t* __restrict__ hot_k = nullptr,
    uint16_t* __restrict__ hot_v = nullptr,
    int idx_pool_fmt = 0,
    int64_t ring_mask = 0) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;

    if constexpr (MODE == 0 || MODE == 1) {
    if (blk < N_HEAD) {
        const float* xr = qg_row + size_t(blk) * 512u;
        const float xval = xr[tid];
        sm.sv[sub][lane] = xval * xval;
        __syncthreads();
        if ((tid & 31) == 0) {
            sm.sw_r[tid >> 5] = herd::musa_reduce::reduce32_sum_tree(&sm.sv[sub][lane]);
        }
        __syncthreads();
        const float ss = ((sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3])) +
                         ((sm.sw_r[4] + sm.sw_r[5]) + (sm.sw_r[6] + sm.sw_r[7]));
#if defined(__MUSA_BUILD__)
        const float scale = herd::musa_math::rsqrtf_fast(ss * (1.0f / 256.0f) + eps);
#else
        const float scale = 1.0f / sqrtf(ss * (1.0f / 256.0f) + eps);
#endif
        const int half = n_rot >> 1;
        float val;
        if (tid >= n_rot) {
            val = q_norm ? (xval * scale * q_norm[tid]) : (xval * scale);
        } else {
            const int j = (tid < half) ? tid : (tid - half);
#if defined(__MUSA_BUILD__)
            const float theta = float(turn_pos) * herd::musa_math::pow_pos_int_fast(theta_scale, j);
#else
            const float theta = float(turn_pos) * powf(theta_scale, float(j));
#endif
            const float x0 = q_norm ? (xr[j] * scale * q_norm[j]) : (xr[j] * scale);
            const float x1 = q_norm ? (xr[j + half] * scale * q_norm[j + half]) : (xr[j + half] * scale);
            float s, c;
            sincosf(theta, &s, &c);
            val = (tid < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }

        const float x = herd::musa_reduce::wht128_smem_inplace(
            sm.sv[sub], val * static_cast<float>(kSign1[lane]), lane);
        q_out_row[size_t(blk) * 256u + size_t(tid)] = x * (kInvSqrt128 * static_cast<float>(kSign2[lane]));
        return;
    }
    }

    if constexpr (MODE == 0 || MODE == 2) {
    if (blk < kKvEnd) {
        if (target_pos < 0) HERD_GPU_TRAP();
        const bool is_v = (blk >= N_HEAD + N_KV);
        const int kvh = is_v ? (blk - N_HEAD - N_KV) : (blk - N_HEAD);
        float raw;
        if (!is_v) {
            const float* xr = kraw_row + size_t(kvh) * 256u;
            const float xval = xr[tid];
            sm.sv[sub][lane] = xval * xval;
            __syncthreads();
            if ((tid & 31) == 0) {
                sm.sw_r[tid >> 5] = herd::musa_reduce::reduce32_sum_tree(&sm.sv[sub][lane]);
            }
            __syncthreads();
            const float ss = ((sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3])) +
                             ((sm.sw_r[4] + sm.sw_r[5]) + (sm.sw_r[6] + sm.sw_r[7]));
#if defined(__MUSA_BUILD__)
            const float scale = herd::musa_math::rsqrtf_fast(ss * (1.0f / 256.0f) + eps);
#else
            const float scale = 1.0f / sqrtf(ss * (1.0f / 256.0f) + eps);
#endif
            const int half = n_rot >> 1;
            if (tid >= n_rot) {
                raw = k_norm ? (xval * scale * k_norm[tid]) : (xval * scale);
            } else {
                const int j = (tid < half) ? tid : (tid - half);
#if defined(__MUSA_BUILD__)
                const float theta = float(turn_pos) * herd::musa_math::pow_pos_int_fast(theta_scale, j);
#else
                const float theta = float(turn_pos) * powf(theta_scale, float(j));
#endif
                const float x0 = k_norm ? (xr[j] * scale * k_norm[j]) : (xr[j] * scale);
                const float x1 = k_norm ? (xr[j + half] * scale * k_norm[j + half]) : (xr[j + half] * scale);
                float s, c;
                sincosf(theta, &s, &c);
                raw = (tid < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            }
        } else {
            raw = vraw_row[size_t(kvh) * 256u + size_t(tid)];
        }

        if (tid < 2) sm.s_bad[tid] = 0;
        __syncthreads();
        if (!isfinite(raw)) sm.s_bad[sub] = 1;
        const float x_in = isfinite(raw) ? (raw * static_cast<float>(kSign1[lane])) : 0.0f;
        const float x = herd::musa_reduce::wht128_smem_inplace(sm.sv[sub], x_in, lane);
        float y = x * (kInvSqrt128 * static_cast<float>(kSign2[lane]));
        if (!isfinite(y)) sm.s_bad[sub] = 1;
        __syncthreads();

        uint8_t* dst_codes_base = is_v ? v_codes_base : k_codes_base;
        uint16_t* dst_scales_base = is_v ? v_scales_base : k_scales_base;

        // Wave K (Black Magic 2): Dual-speed hot-tail path!
        // Store H128-rotated FP16 into 128-slot ring on every step (skipping 4-candidate
        // FP32 MSE search on 63/64 steps); batch-archive the completed 64-row block to SAW4
        // in-kernel when (target_pos & 63) == 63 (0 extra Graph nodes, 0 cross-CTA races!).
        if constexpr (USE_HOT) {
        if (hot_k && hot_v) {
            uint16_t* hot_plane = is_v ? hot_v : hot_k;
            const size_t slot = size_t(target_pos & 127);
            const int cur_bad = sm.s_bad[sub];
            uint16_t hbits = (cur_bad != 0)
                ? uint16_t(0x7c00u)
                : static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
            hot_plane[(slot * size_t(N_KV) + size_t(kvh)) * 256u + size_t(tid)] = hbits;
            __syncthreads();
            if ((target_pos & 63) == 63) {
                static_assert(kHotTailBlock == 64 && kHotTailSlots == 128);
                const long long blk_start = target_pos - 63;
#pragma unroll 1
                for (int i = 0; i < 63; ++i) {
                    const long long arch_row = ring_mask ? ((blk_start + i) & ring_mask) : (blk_start + i);
                    saw4_encode_hot_row_256(hot_plane, dst_codes_base, dst_scales_base,
                                            /*kv_heads=*/N_KV, kvh, arch_row,
                                            tid, sub, lane,
                                            sm.s_bad, sm.s_wpk, sm.s_wss, sm.s_werr,
                                            sm.cand_bits, sm.s_scale_bits, sm.s_q, sm.sv);
                    __syncthreads();
                }
                // Wave M10-M2 + M10-N1: Archive the 64th (current) row directly from register hbits & cur_bad
                // (avoids const __restrict__ read-back aliasing on hot_plane[slot], avoids sm.s_bad
                // clobber from i=0..62, and folds FP16 overflow |y| > 65504.0f -> +-Inf into sm.s_bad[sub]
                // across lanes to stay 0-ULP identical to saw4_encode_hot_row_256).
                if (lane == 0) sm.s_bad[sub] = cur_bad;
                __syncthreads();
                const float y63 = (cur_bad != 0) ? 0.0f : __half2float(__ushort_as_half(hbits));
                if (!isfinite(y63)) sm.s_bad[sub] = 1;
                __syncthreads();
                const long long kv_row = ring_mask ? (target_pos & ring_mask) : target_pos;
                saw4_encode_y_256(y63, sm.s_bad[sub], dst_codes_base, dst_scales_base,
                                  /*kv_heads=*/N_KV, kvh, kv_row, sub, lane,
                                  sm.s_wpk, sm.s_wss, sm.s_werr,
                                  sm.cand_bits, sm.s_scale_bits, sm.s_q, sm.sv);
                __syncthreads();
            }
            return;
        }
        } else {
        const long long kv_row = ring_mask ? (target_pos & ring_mask) : target_pos;
        saw4_encode_y_256(y, sm.s_bad[sub], dst_codes_base, dst_scales_base,
                          /*kv_heads=*/N_KV, kvh, kv_row, sub, lane,
                          sm.s_wpk, sm.s_wss, sm.s_werr, sm.cand_bits, sm.s_scale_bits, sm.s_q, sm.sv);
        return;
        }
        return;
    }
    }

    // Block N_HEAD + 2 * N_KV: QSA idx_store_pool (idx_dim == 128, kIdxRawRing == 32).
    if constexpr (MODE == 0 || MODE == 3) {
    if (blk == kKvEnd && idx_kraw_row && idx_raw_ring && idx_pool && idx_block > 0) {
        constexpr int kIdxDim = 128;
        constexpr int kIdxRing = 32;
        if (target_pos % idx_block == idx_block - 1) {
            float m = 0.0f;
            if (tid < kIdxDim) {
                float sum = 0.0f;
                for (int k = 0; k < idx_block; ++k) {
                    const long long pk = target_pos - (idx_block - 1 - k);
                    const float* src = (pk >= p0_idx)
                        ? (idx_kraw_cur + size_t(pk - p0_idx) * kIdxDim)
                        : (idx_raw_ring + size_t(pk & (kIdxRing - 1)) * kIdxDim);
                    sum += src[tid];
                }
                m = sum * (1.0f / float(idx_block));
            }
            sm.sv[sub][lane] = m * m;
            __syncthreads();
            if ((tid & 31) == 0 && tid < kIdxDim) {
                sm.sw_r[tid >> 5] = herd::musa_reduce::reduce32_sum_tree(&sm.sv[sub][lane]);
            }
            __syncthreads();
            const float total_ss = (sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3]);
            if (tid < kIdxDim) {
#if defined(__MUSA_BUILD__)
                const float inv = herd::musa_math::rsqrtf_fast(total_ss * (1.0f / float(kIdxDim)) + eps);
#else
                const float inv = rsqrtf(total_ss * (1.0f / float(kIdxDim)) + eps);
#endif
                sm.sv[0][tid] = m * inv * idx_k_norm[tid];
            }
            __syncthreads();
            const long long b = target_pos / idx_block;
            const int half = n_rot >> 1;
            if (idx_pool_fmt == 0) {
                float* dst_pool = idx_pool + size_t(b) * kIdxDim;
                if (tid < half) {
                    const long long turn_first = turn_pos - (idx_block - 1);
#if defined(__MUSA_BUILD__)
                    const float theta = float(turn_first) * herd::musa_math::pow_pos_int_fast(theta_scale, tid);
#else
                    const float theta = float(turn_first) * powf(theta_scale, float(tid));
#endif
                    float s, c;
                    sincosf(theta, &s, &c);
                    const float x0 = sm.sv[0][tid], x1 = sm.sv[0][tid + half];
                    dst_pool[tid] = x0 * c - x1 * s;
                    dst_pool[tid + half] = x0 * s + x1 * c;
                } else if (tid >= n_rot && tid < kIdxDim) {
                    dst_pool[tid] = sm.sv[0][tid];
                }
            } else {
                if (tid < half) {
                    const long long turn_first = turn_pos - (idx_block - 1);
#if defined(__MUSA_BUILD__)
                    const float theta = float(turn_first) * herd::musa_math::pow_pos_int_fast(theta_scale, tid);
#else
                    const float theta = float(turn_first) * powf(theta_scale, float(tid));
#endif
                    float s, c;
                    sincosf(theta, &s, &c);
                    const float x0 = sm.sv[0][tid], x1 = sm.sv[0][tid + half];
                    sm.sv[1][tid] = x0 * c - x1 * s;
                    sm.sv[1][tid + half] = x0 * s + x1 * c;
                } else if (tid >= n_rot && tid < kIdxDim) {
                    sm.sv[1][tid] = sm.sv[0][tid];
                }
                __syncthreads();
                const auto fmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(idx_pool_fmt);
                uint8_t* dst_blk = reinterpret_cast<uint8_t*>(idx_pool) +
                                   size_t(b) * herd::idx_pool_quant::block_bytes(fmt);
                herd::idx_pool_quant::encode_block_128_smem(sm.sv[1], dst_blk, tid, fmt);
            }
        }
        if (tid < kIdxDim) {
            idx_raw_ring[size_t(target_pos & (kIdxRing - 1)) * kIdxDim + size_t(tid)] = idx_kraw_row[tid];
        }
    }
    }
}

template <bool USE_HOT, int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_musa_kernel(const float* __restrict__ qg,
                         const float* __restrict__ kraw,
                         const float* __restrict__ vraw,
                         const float* __restrict__ q_norm,
                         const float* __restrict__ k_norm,
                         float* __restrict__ q_out,
                         uint8_t* __restrict__ k_codes, uint16_t* __restrict__ k_scales,
                         uint8_t* __restrict__ v_codes, uint16_t* __restrict__ v_scales,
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
                         uint16_t* __restrict__ hot_k,
                         uint16_t* __restrict__ hot_v,
                         int idx_pool_fmt = 0,
                         int64_t ring_mask = 0) {
    __shared__ Q4Prep5in1Smem sm;
    const long long p = at ? at[0] : pos;
    const long long trn = at ? at[1] : turn0;
    q4_prep_5in1_body<USE_HOT, 0, N_HEAD, N_KV>(sm, qg, kraw, vraw, q_norm, k_norm, q_out,
                                                k_codes, k_scales, v_codes, v_scales,
                                                idx_kraw, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                                                n_rot, theta_scale, p, p, trn, eps, hot_k, hot_v,
                                                idx_pool_fmt, ring_mask);
}

// Wave J3 + Wave K + Wave M10-A1 + Wave CDM-10B: 1-launch multi-row contiguous window 5-in-1 QSA prep (rows in 2..8, 0 B LMEM!).
// Disjoint per-role compile-time specialization (MODE 1=Q, 2=KV, 3=IDX) sharing ONE outer Q4Prep5in1Smem
// cuts static SMEM from 4,176 B -> ~2,064 B (<= 3,072 B mp_21 4-Cluster cliff) with 0 B LMEM!
template <bool USE_HOT, int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 2)
q4_prep_5in1_window_musa_kernel(const float* __restrict__ qg,
                                const float* __restrict__ kraw,
                                const float* __restrict__ vraw,
                                const float* __restrict__ q_norm,
                                const float* __restrict__ k_norm,
                                float* __restrict__ q_out,
                                uint8_t* __restrict__ k_codes, uint16_t* __restrict__ k_scales,
                                uint8_t* __restrict__ v_codes, uint16_t* __restrict__ v_scales,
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
                                uint16_t* __restrict__ hot_k,
                                uint16_t* __restrict__ hot_v,
                                int idx_pool_fmt = 0,
                                int64_t ring_mask = 0) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4Prep5in1Smem sm;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    if (blk < N_HEAD) {
        const long long p = at ? at[2 * r] : (pos + r);
        const long long trn = at ? at[2 * r + 1] : (turn0 + r);
        q4_prep_5in1_body<false, 1, N_HEAD, N_KV>(
            sm,
            qg + size_t(r) * kQgStride, nullptr, nullptr,
            q_norm, nullptr, q_out + size_t(r) * kQOutStride,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            n_rot, theta_scale, p, p, trn, eps, nullptr, nullptr);
        return;
    }
    if (blk >= N_HEAD && blk < kKvEnd) {
        if constexpr (USE_HOT) {
            if (r != 0) return;
#pragma unroll 1
            for (int t = 0; t < rows; ++t) {
                const long long p = at ? at[2 * t] : (pos + t);
                const long long trn = at ? at[2 * t + 1] : (turn0 + t);
                q4_prep_5in1_body<true, 2, N_HEAD, N_KV>(
                    sm,
                    nullptr, kraw + size_t(t) * kKvStride, vraw + size_t(t) * kKvStride,
                    nullptr, k_norm, nullptr,
                    k_codes, k_scales, v_codes, v_scales,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                    n_rot, theta_scale, p, p, trn, eps, hot_k, hot_v, 0, ring_mask);
                if (t + 1 < rows) __syncthreads();
            }
        } else {
            const long long p = at ? at[2 * r] : (pos + r);
            const long long trn = at ? at[2 * r + 1] : (turn0 + r);
            q4_prep_5in1_body<false, 2, N_HEAD, N_KV>(
                sm,
                nullptr, kraw + size_t(r) * kKvStride, vraw + size_t(r) * kKvStride,
                nullptr, k_norm, nullptr,
                k_codes, k_scales, v_codes, v_scales,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                n_rot, theta_scale, p, p, trn, eps, nullptr, nullptr, 0, ring_mask);
        }
        return;
    }
    if (blk == kKvEnd) {
        if (r != 0) return;
        const long long p0_idx = at ? at[0] : pos;
#pragma unroll 1
        for (int t = 0; t < rows; ++t) {
            const long long p = at ? at[2 * t] : (pos + t);
            const long long trn = at ? at[2 * t + 1] : (turn0 + t);
            q4_prep_5in1_body<false, 3, N_HEAD, N_KV>(
                sm,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr,
                idx_kraw ? (idx_kraw + size_t(t) * 128u) : nullptr, idx_kraw,
                idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                n_rot, theta_scale, p, p0_idx, trn, eps, nullptr, nullptr, idx_pool_fmt, 0);
            if (t + 1 < rows) __syncthreads();
        }
    }
}

template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_rows_device_musa_kernel(const float* __restrict__ qg,
                                     const float* __restrict__ kraw,
                                     const float* __restrict__ vraw,
                                     const float* __restrict__ q_norm,
                                     const float* __restrict__ k_norm,
                                     float* __restrict__ q_out,
                                     const RowCaches* __restrict__ kc,
                                     const RowCaches* __restrict__ vc,
                                     const float* __restrict__ idx_kraw,
                                     const float* __restrict__ idx_k_norm,
                                     float* rr0, float* pl0, float* rr1, float* pl1,
                                     float* rr2, float* pl2, float* rr3, float* pl3,
                                     float* rr4, float* pl4, float* rr5, float* pl5,
                                     float* rr6, float* pl6, float* rr7, float* pl7,
                                     int idx_block,
                                     int n_rot,
                                     float theta_scale,
                                     float eps,
                                     const long long* __restrict__ at,
                                     int idx_pool_fmt = 0,
                                     int64_t ring_mask = 0) {
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4Prep5in1Smem sm;
    const int r = int(blockIdx.y);
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    auto pick_rr = [&](int idx) -> float* {
        switch (idx) {
            case 0: return rr0; case 1: return rr1; case 2: return rr2; case 3: return rr3;
            case 4: return rr4; case 5: return rr5; case 6: return rr6; default: return rr7;
        }
    };
    auto pick_pl = [&](int idx) -> float* {
        switch (idx) {
            case 0: return pl0; case 1: return pl1; case 2: return pl2; case 3: return pl3;
            case 4: return pl4; case 5: return pl5; case 6: return pl6; default: return pl7;
        }
    };
    float* ring = pick_rr(r);
    float* pool = pick_pl(r);
    const bool prev_same = (idx_kraw && ring && r > 0 && pick_rr(r - 1) == ring);
    const long long p0_idx = prev_same ? at[2 * (r - 1)] : p;
    const float* idx_cur = idx_kraw ? (idx_kraw + size_t(prev_same ? (r - 1) : r) * 128u) : nullptr;
    q4_prep_5in1_body<false, 0, N_HEAD, N_KV>(
        sm,
        qg + size_t(r) * kQgStride,
        kraw + size_t(r) * kKvStride,
        vraw + size_t(r) * kKvStride,
        q_norm, k_norm,
        q_out + size_t(r) * kQOutStride,
        static_cast<uint8_t*>(kc->codes[r]), kc->scales[r],
        static_cast<uint8_t*>(vc->codes[r]), vc->scales[r],
        idx_kraw ? (idx_kraw + size_t(r) * 128u) : nullptr,
        idx_cur,
        idx_k_norm, ring, pool, idx_block,
        n_rot, theta_scale, p, p0_idx, trn, eps, nullptr, nullptr, idx_pool_fmt, ring_mask);
}

// Wave M9-C2 + Wave CDM-10B: Zero-LMEM host-pointer 5-in-1 QSA prep for non-graph q4rows (B=2/4/8 packed MTP / BGEN).
// Takes <=4 scalar pointer tuples by value (never RowCaches[32] or Q4IdxRowPtrs[32]) so MTGPU
// allocates strictly 0 B/thread local memory while reusing q4_prep_5in1_body (<= 3 KiB SMEM).
template <int N_HEAD = 16, int N_KV = 2>
__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_rows_host4_musa_kernel(const float* __restrict__ qg,
                                    const float* __restrict__ kraw,
                                    const float* __restrict__ vraw,
                                    const float* __restrict__ q_norm,
                                    const float* __restrict__ k_norm,
                                    float* __restrict__ q_out,
                                    uint8_t* kc0, uint16_t* ks0, uint8_t* vc0, uint16_t* vs0,
                                    uint8_t* kc1, uint16_t* ks1, uint8_t* vc1, uint16_t* vs1,
                                    uint8_t* kc2, uint16_t* ks2, uint8_t* vc2, uint16_t* vs2,
                                    uint8_t* kc3, uint16_t* ks3, uint8_t* vc3, uint16_t* vs3,
                                    const float* __restrict__ idx_kraw,
                                    const float* __restrict__ idx_k_norm,
                                    float* rr0, float* pl0, float* rr1, float* pl1,
                                    float* rr2, float* pl2, float* rr3, float* pl3,
                                    int idx_block,
                                    int n_rot,
                                    float theta_scale,
                                    float eps,
                                    const long long* __restrict__ at,
                                    int idx_pool_fmt = 0,
                                    int64_t ring_mask = 0) {
    constexpr size_t kQgStride = size_t(N_HEAD) * 512u;
    constexpr size_t kKvStride = size_t(N_KV) * 256u;
    constexpr size_t kQOutStride = size_t(N_HEAD) * 256u;
    __shared__ Q4Prep5in1Smem sm;
    const int r = int(blockIdx.y);
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    uint8_t* kc_r = kc0;
    uint16_t* ks_r = ks0;
    uint8_t* vc_r = vc0;
    uint16_t* vs_r = vs0;
    switch (r) {
        case 0: kc_r = kc0; ks_r = ks0; vc_r = vc0; vs_r = vs0; break;
        case 1: kc_r = kc1; ks_r = ks1; vc_r = vc1; vs_r = vs1; break;
        case 2: kc_r = kc2; ks_r = ks2; vc_r = vc2; vs_r = vs2; break;
        default: kc_r = kc3; ks_r = ks3; vc_r = vc3; vs_r = vs3; break;
    }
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
    const bool prev_same = (idx_kraw && ring && r > 0 && pick_rr(r - 1) == ring);
    const long long p0_idx = prev_same ? at[2 * (r - 1)] : p;
    const float* idx_cur = idx_kraw ? (idx_kraw + size_t(prev_same ? (r - 1) : r) * 128u) : nullptr;
    q4_prep_5in1_body<false, 0, N_HEAD, N_KV>(
        sm,
        qg + size_t(r) * kQgStride,
        kraw + size_t(r) * kKvStride,
        vraw + size_t(r) * kKvStride,
        q_norm, k_norm,
        q_out + size_t(r) * kQOutStride,
        kc_r, ks_r, vc_r, vs_r,
        idx_kraw ? (idx_kraw + size_t(r) * 128u) : nullptr,
        idx_cur,
        idx_k_norm, ring, pool, idx_block,
        n_rot, theta_scale, p, p0_idx, trn, eps, nullptr, nullptr, idx_pool_fmt, ring_mask);
}

// Wave K (Black Magic 2) maintenance kernels (all strictly 0 B/thread LMEM).
__global__ void __launch_bounds__(256, 4)
saw4_flush_hot_range_musa_kernel(const uint16_t* __restrict__ hot_k,
                                 const uint16_t* __restrict__ hot_v,
                                 uint8_t* __restrict__ k_codes, uint16_t* __restrict__ k_scales,
                                 uint8_t* __restrict__ v_codes, uint16_t* __restrict__ v_scales,
                                 int kv_heads, long long first) {
    const int blk = int(blockIdx.x);
    const bool is_v = (blk >= kv_heads);
    const int kvh = is_v ? (blk - kv_heads) : blk;
    const long long target_pos = first + static_cast<long long>(blockIdx.y);
    if (target_pos < 0) HERD_GPU_TRAP();
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;

    __shared__ int s_bad[2];
    __shared__ float s_wpk[2][4];
    __shared__ float s_wss[2][4];
    __shared__ float s_werr[2][kNumCandidates][4];
    __shared__ uint16_t cand_bits[2][kNumCandidates];
    __shared__ uint16_t s_scale_bits[2];
    __shared__ uint8_t s_q[2][kSawGroupDim];
    __shared__ float s_sv[2][kSawGroupDim];

    saw4_encode_hot_row_256(is_v ? hot_v : hot_k,
                            is_v ? v_codes : k_codes,
                            is_v ? v_scales : k_scales,
                            kv_heads, kvh, target_pos, tid, sub, lane,
                            s_bad, s_wpk, s_wss, s_werr, cand_bits, s_scale_bits, s_q, s_sv);
}

__global__ void __launch_bounds__(256, 4)
saw4_fill_hot_from_kv_musa_kernel(const float* __restrict__ k,
                                  const float* __restrict__ v,
                                  uint16_t* __restrict__ hot_k,
                                  uint16_t* __restrict__ hot_v,
                                  int kv_heads,
                                  long long pos,
                                  int skip,
                                  const long long* __restrict__ at) {
    const int blk = int(blockIdx.x);
    const bool is_v = (blk >= kv_heads);
    const int kvh = is_v ? (blk - kv_heads) : blk;
    const int row = skip + int(blockIdx.y);
    const long long target_pos = (at ? at[0] : pos) + static_cast<long long>(row);
    if (target_pos < 0) HERD_GPU_TRAP();
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;

    __shared__ float sv[2][kSawGroupDim];
    __shared__ int s_bad[2];

    if (tid < 2) s_bad[tid] = 0;
    __syncthreads();
    const float* src = is_v ? v : k;
    const float raw = src[(size_t(row) * size_t(kv_heads) + size_t(kvh)) * 256u + size_t(tid)];
    if (!isfinite(raw)) s_bad[sub] = 1;
    float x = isfinite(raw) ? (raw * static_cast<float>(kSign1[lane])) : 0.0f;
#pragma unroll
    for (int h = 1; h <= 16; h <<= 1) {
        const float peer = __shfl_xor_sync(0xffffffffu, x, h);
        x = (lane & h) ? (peer - x) : (x + peer);
    }
    sv[sub][lane] = x;
    __syncthreads();
    {
        const float peer = sv[sub][lane ^ 32];
        x = (lane & 32) ? (peer - x) : (x + peer);
    }
    __syncthreads();
    sv[sub][lane] = x;
    __syncthreads();
    {
        const float peer = sv[sub][lane ^ 64];
        x = (lane & 64) ? (peer - x) : (x + peer);
    }
    const float y = x * (kInvSqrt128 * static_cast<float>(kSign2[lane]));
    if (!isfinite(y)) s_bad[sub] = 1;
    __syncthreads();

    uint16_t* hot_plane = is_v ? hot_v : hot_k;
    const size_t slot = size_t(target_pos & (kHotTailSlots - 1));
    const uint16_t hbits = (s_bad[sub] != 0)
        ? uint16_t(0x7c00u)
        : static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
    hot_plane[(slot * size_t(kv_heads) + size_t(kvh)) * 256u + size_t(tid)] = hbits;
}

__global__ void __launch_bounds__(256, 4)
saw4_restore_hot_from_saw_musa_kernel(const uint8_t* __restrict__ k_codes,
                                      const uint16_t* __restrict__ k_scales,
                                      const uint8_t* __restrict__ v_codes,
                                      const uint16_t* __restrict__ v_scales,
                                      uint16_t* __restrict__ hot_k,
                                      uint16_t* __restrict__ hot_v,
                                      int kv_heads,
                                      long long first) {
    const int blk = int(blockIdx.x);
    const bool is_v = (blk >= kv_heads);
    const int kvh = is_v ? (blk - kv_heads) : blk;
    const long long row_p = first + static_cast<long long>(blockIdx.y);
    if (row_p < 0) HERD_GPU_TRAP();
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;

    const int group = kvh * 2 + sub;
    const int64_t group_slot = int64_t(row_p) * int64_t(kv_heads * 2) + group;
    const uint16_t* scales = is_v ? v_scales : k_scales;
    const uint8_t* codes = is_v ? v_codes : k_codes;
    const uint16_t sbits = scales[group_slot];

    uint16_t hbits;
    if ((sbits & 0x7c00u) == 0x7c00u) {
        hbits = uint16_t(0x7c00u);
    } else {
        const float scale = __half2float(__ushort_as_half(sbits));
        const uint8_t byte = codes[group_slot * kCodesBytesPerGroup + (lane >> 1)];
        const uint32_t nib = (static_cast<uint32_t>(byte) >> (4 * (lane & 1))) & 0xFu;
        const int q = static_cast<int>(nib << 28) >> 28;
        const float val = static_cast<float>(q) * scale;
        hbits = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(val)));
    }
    uint16_t* hot_plane = is_v ? hot_v : hot_k;
    const size_t slot = size_t(row_p & (kHotTailSlots - 1));
    hot_plane[(slot * size_t(kv_heads) + size_t(kvh)) * 256u + size_t(tid)] = hbits;
}

inline bool q4_prep5in1_is_half_heads(int n_head, int n_kv, const char* caller) noexcept {
    if (n_head == 16 && n_kv == 2) return false;
    if (n_head == 8 && n_kv == 1) return true;
    std::fprintf(stderr, "SAW4: unsupported (n_head=%d, n_kv=%d) in %s (only (16,2) and (8,1) supported)\n",
                 n_head, n_kv, caller);
    std::abort();
}

}  // namespace

void q4_prep_5in1_musa(const float* qg, const float* kraw, const float* vraw,
                       const float* q_norm, const float* k_norm,
                       float* q_out,
                       void* k_codes, uint16_t* k_scales,
                       void* v_codes, uint16_t* v_scales,
                       const float* idx_kraw, const float* idx_k_norm,
                       float* idx_raw_ring, float* idx_pool, int idx_block,
                       int n_rot, float theta_scale, int64_t pos, int64_t turn0,
                       float eps, const long long* at, void* stream,
                       uint16_t* hot_k, uint16_t* hot_v,
                       int n_head, int n_kv,
                       int idx_pool_fmt, int64_t ring_mask) {
    const bool is_half = q4_prep5in1_is_half_heads(n_head, n_kv, "q4_prep_5in1_musa");
    const bool has_idx = (idx_kraw && idx_raw_ring && idx_pool && idx_block > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv) + (has_idx ? 1u : 0u);
    auto st = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto tag_hot, auto tag_half) {
        constexpr bool kHot = decltype(tag_hot)::value;
        constexpr int kNH = decltype(tag_half)::value ? 8 : 16;
        constexpr int kNK = decltype(tag_half)::value ? 1 : 2;
        q4_prep_5in1_musa_kernel<kHot, kNH, kNK><<<dim3(n_ctas), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out,
            static_cast<uint8_t*>(k_codes), k_scales,
            static_cast<uint8_t*>(v_codes), v_scales,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0),
            eps, at, kHot ? hot_k : nullptr, kHot ? hot_v : nullptr, idx_pool_fmt, ring_mask);
    };
    const bool use_hot = (hot_k && hot_v);
    if (use_hot) {
        if (is_half) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (is_half) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
    check_launch();
}

void q4_prep_5in1_window_musa(const float* qg, const float* kraw, const float* vraw,
                              const float* q_norm, const float* k_norm,
                              float* q_out,
                              void* k_codes, uint16_t* k_scales,
                              void* v_codes, uint16_t* v_scales,
                              const float* idx_kraw, const float* idx_k_norm,
                              float* idx_raw_ring, float* idx_pool, int idx_block,
                              int n_rot, float theta_scale, int64_t pos, int64_t turn0,
                              int rows, float eps, const long long* at, void* stream,
                              uint16_t* hot_k, uint16_t* hot_v,
                              int n_head, int n_kv,
                              int idx_pool_fmt, int64_t ring_mask) {
    const bool is_half = q4_prep5in1_is_half_heads(n_head, n_kv, "q4_prep_5in1_window_musa");
    if (rows <= 0 || rows > 8) return;
    if (rows == 1) {
        q4_prep_5in1_musa(qg, kraw, vraw, q_norm, k_norm, q_out,
                          k_codes, k_scales, v_codes, v_scales,
                          idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                          n_rot, theta_scale, pos, turn0, eps, at, stream, hot_k, hot_v,
                          n_head, n_kv, idx_pool_fmt, ring_mask);
        return;
    }
    const bool has_idx = (idx_kraw && idx_raw_ring && idx_pool && idx_block > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv) + (has_idx ? 1u : 0u);
    auto st = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto tag_hot, auto tag_half) {
        constexpr bool kHot = decltype(tag_hot)::value;
        constexpr int kNH = decltype(tag_half)::value ? 8 : 16;
        constexpr int kNK = decltype(tag_half)::value ? 1 : 2;
        q4_prep_5in1_window_musa_kernel<kHot, kNH, kNK><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out,
            static_cast<uint8_t*>(k_codes), k_scales,
            static_cast<uint8_t*>(v_codes), v_scales,
            idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
            n_rot, theta_scale, static_cast<long long>(pos), static_cast<long long>(turn0),
            rows, eps, at, kHot ? hot_k : nullptr, kHot ? hot_v : nullptr, idx_pool_fmt, ring_mask);
    };
    const bool use_hot = (hot_k && hot_v);
    if (use_hot) {
        if (is_half) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (is_half) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
    check_launch();
}

void q4_prep_5in1_rows_device_musa(const float* qg, const float* kraw, const float* vraw,
                                   const float* q_norm, const float* k_norm,
                                   float* q_out,
                                   const RowCaches* kc, const RowCaches* vc,
                                   const float* idx_kraw, const float* idx_k_norm,
                                   const Q4IdxRowPtrs& idx_rows, int idx_block,
                                   int n_rot, float theta_scale, float eps,
                                   int rows, const long long* at, void* stream,
                                   int n_head, int n_kv,
                                   int idx_pool_fmt, int64_t ring_mask) {
    const bool is_half = q4_prep5in1_is_half_heads(n_head, n_kv, "q4_prep_5in1_rows_device_musa");
    if (rows <= 0 || rows > 8) return;
    const bool has_idx = (idx_kraw && idx_block > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv) + (has_idx ? 1u : 0u);
    auto rr = [&](int i) { return i < rows ? idx_rows.raw_ring[i] : nullptr; };
    auto pl = [&](int i) { return i < rows ? idx_rows.pool[i] : nullptr; };
    auto st = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto tag_half) {
        constexpr int kNH = decltype(tag_half)::value ? 8 : 16;
        constexpr int kNK = decltype(tag_half)::value ? 1 : 2;
        q4_prep_5in1_rows_device_musa_kernel<kNH, kNK><<<dim3(n_ctas, unsigned(rows)), dim3(256), 0, st>>>(
            qg, kraw, vraw, q_norm, k_norm, q_out,
            kc, vc, idx_kraw, idx_k_norm,
            rr(0), pl(0), rr(1), pl(1), rr(2), pl(2), rr(3), pl(3),
            rr(4), pl(4), rr(5), pl(5), rr(6), pl(6), rr(7), pl(7),
            idx_block, n_rot, theta_scale, eps, at, idx_pool_fmt, ring_mask);
    };
    if (is_half) launch(std::true_type{});
    else launch(std::false_type{});
    check_launch();
}

void q4_prep_5in1_rows_host_musa(const float* qg, const float* kraw, const float* vraw,
                                 const float* q_norm, const float* k_norm,
                                 float* q_out,
                                 const RowCaches& kc, const RowCaches& vc,
                                 const float* idx_kraw, const float* idx_k_norm,
                                 const Q4IdxRowPtrs& idx_rows, int idx_block,
                                 int n_rot, float theta_scale, float eps,
                                 int rows, const long long* at, void* stream,
                                 int n_head, int n_kv,
                                 int idx_pool_fmt, int64_t ring_mask) {
    const bool is_half = q4_prep5in1_is_half_heads(n_head, n_kv, "q4_prep_5in1_rows_host_musa");
    if (rows <= 0 || rows > 8 || !qg || !kraw || !vraw || !q_norm || !k_norm || !q_out || !at) {
        std::fprintf(stderr, "SAW4: invalid q4_prep_5in1_rows_host_musa arguments\n");
        std::abort();
    }
    for (int r = 0; r < rows; ++r) {
        if (!kc.codes[r] || !kc.scales[r] || !vc.codes[r] || !vc.scales[r]) {
            std::fprintf(stderr, "SAW4: null kv row cache in q4_prep_5in1_rows_host_musa\n");
            std::abort();
        }
    }
    const bool has_idx = (idx_kraw && idx_k_norm && idx_block > 0);
    const unsigned n_ctas = unsigned(n_head + 2 * n_kv) + (has_idx ? 1u : 0u);
    const size_t qg_stride = size_t(n_head) * 512u;
    const size_t kv_stride = size_t(n_kv) * 256u;
    const size_t qout_stride = size_t(n_head) * 256u;
    auto st = reinterpret_cast<cudaStream_t>(stream);
    for (int base = 0; base < rows; ) {
        int chunk = (rows - base) >= 4 ? 4 : (rows - base);
        // Never split a 2-row same-sequence pair across a 4-row chunk boundary so
        // prev_same inside q4_prep_5in1_rows_host4_musa_kernel always sees its pair mate.
        if (base + chunk < rows) {
            const bool same_kv = (kc.codes[base + chunk] == kc.codes[base + chunk - 1]);
            const bool same_idx = has_idx &&
                idx_rows.raw_ring[base + chunk] &&
                idx_rows.raw_ring[base + chunk] == idx_rows.raw_ring[base + chunk - 1];
            if (same_kv || same_idx) {
                chunk = 3;
            }
        }
        auto kcp = [&](int off) -> uint8_t* {
            return static_cast<uint8_t*>(kc.codes[off < chunk ? (base + off) : base]);
        };
        auto ksp = [&](int off) -> uint16_t* {
            return kc.scales[off < chunk ? (base + off) : base];
        };
        auto vcp = [&](int off) -> uint8_t* {
            return static_cast<uint8_t*>(vc.codes[off < chunk ? (base + off) : base]);
        };
        auto vsp = [&](int off) -> uint16_t* {
            return vc.scales[off < chunk ? (base + off) : base];
        };
        auto rr = [&](int off) -> float* {
            return (has_idx && off < chunk) ? idx_rows.raw_ring[base + off] : nullptr;
        };
        auto pl = [&](int off) -> float* {
            return (has_idx && off < chunk) ? idx_rows.pool[base + off] : nullptr;
        };
        auto launch = [&](auto tag_half) {
            constexpr int kNH = decltype(tag_half)::value ? 8 : 16;
            constexpr int kNK = decltype(tag_half)::value ? 1 : 2;
            q4_prep_5in1_rows_host4_musa_kernel<kNH, kNK><<<dim3(n_ctas, unsigned(chunk)), dim3(256), 0, st>>>(
                qg + size_t(base) * qg_stride,
                kraw + size_t(base) * kv_stride,
                vraw + size_t(base) * kv_stride,
                q_norm, k_norm,
                q_out + size_t(base) * qout_stride,
                kcp(0), ksp(0), vcp(0), vsp(0),
                kcp(1), ksp(1), vcp(1), vsp(1),
                kcp(2), ksp(2), vcp(2), vsp(2),
                kcp(3), ksp(3), vcp(3), vsp(3),
                has_idx ? (idx_kraw + size_t(base) * 128u) : nullptr,
                has_idx ? idx_k_norm : nullptr,
                rr(0), pl(0), rr(1), pl(1), rr(2), pl(2), rr(3), pl(3),
                has_idx ? idx_block : 0, n_rot, theta_scale, eps, at + 2 * base, idx_pool_fmt, ring_mask);
        };
        if (is_half) launch(std::true_type{});
        else launch(std::false_type{});
        check_launch();
        base += chunk;
    }
}

void saw4_flush_hot_range_musa(const uint16_t* hot_k, const uint16_t* hot_v,
                               void* k_codes, uint16_t* k_scales,
                               void* v_codes, uint16_t* v_scales,
                               int kv_heads, int64_t first, int rows, void* stream) {
    if (rows <= 0) return;
    if (kv_heads <= 0 || first < 0 || !hot_k || !hot_v ||
        !k_codes || !k_scales || !v_codes || !v_scales) {
        std::fprintf(stderr, "SAW4: invalid saw4_flush_hot_range_musa arguments\n");
        std::abort();
    }
    hipLaunchKernelGGL(saw4_flush_hot_range_musa_kernel,
                       dim3(unsigned(kv_heads * 2), unsigned(rows)), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       hot_k, hot_v,
                       static_cast<uint8_t*>(k_codes), k_scales,
                       static_cast<uint8_t*>(v_codes), v_scales,
                       kv_heads, static_cast<long long>(first));
    check_launch();
}

void saw4_fill_hot_from_kv_musa(const float* k, const float* v,
                                uint16_t* hot_k, uint16_t* hot_v,
                                int kv_heads, int64_t pos, int rows,
                                const long long* at, void* stream) {
    if (rows <= 0) return;
    if (kv_heads <= 0 || (!at && pos < 0) || !k || !v || !hot_k || !hot_v) {
        std::fprintf(stderr, "SAW4: invalid saw4_fill_hot_from_kv_musa arguments\n");
        std::abort();
    }
    const int skip = rows > kHotTailSlots ? (rows - kHotTailSlots) : 0;
    const int cnt = rows - skip;
    hipLaunchKernelGGL(saw4_fill_hot_from_kv_musa_kernel,
                       dim3(unsigned(kv_heads * 2), unsigned(cnt)), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       k, v, hot_k, hot_v, kv_heads, static_cast<long long>(pos), skip, at);
    check_launch();
}

void saw4_restore_hot_from_saw_musa(const void* k_codes, const uint16_t* k_scales,
                                    const void* v_codes, const uint16_t* v_scales,
                                    uint16_t* hot_k, uint16_t* hot_v,
                                    int kv_heads, int64_t first, int rows, void* stream) {
    if (rows <= 0) return;
    if (kv_heads <= 0 || first < 0 || !k_codes || !k_scales || !v_codes || !v_scales ||
        !hot_k || !hot_v) {
        std::fprintf(stderr, "SAW4: invalid saw4_restore_hot_from_saw_musa arguments\n");
        std::abort();
    }
    if (rows > kHotTailSlots) {
        first += int64_t(rows - kHotTailSlots);
        rows = kHotTailSlots;
    }
    hipLaunchKernelGGL(saw4_restore_hot_from_saw_musa_kernel,
                       dim3(unsigned(kv_heads * 2), unsigned(rows)), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(k_codes), k_scales,
                       static_cast<const uint8_t*>(v_codes), v_scales,
                       hot_k, hot_v, kv_heads, static_cast<long long>(first));
    check_launch();
}

// ============================================================================
// Wave CDM-15B + Wave X2: 0-Shfl SMEM 2-Row-Shared QSA Indexer Score + 0-Ballot Top-K
// ============================================================================

// Wave X17-C: 64-thread (2 warps, 2 blocks/CTA) 2-barrier 2-row QSA indexer scorer.
// s_red[2][2][4][32] = 2,048 B raw SMEM, 0-shfl / 0-ballot / 0-atomic.
// CTA-uniform Graph-safe zero-barrier early exit when both blocks are >= nv_max.
__global__ void __launch_bounds__(64, 4)
q4_qsa_score_r2_64t_2bar_musa_kernel(const float* __restrict__ idx_q,
                                     const float* __restrict__ idx_pool,
                                     float* __restrict__ score, int score_stride,
                                     int max_blocks, int idx_block, long long pos,
                                     int rows, const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[2][2][4][32]; // 2,048 B (<= 3,072 B cliff)
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b_cta0 = int(blockIdx.x) * 2;
    const int b = b_cta0 + warp;
    const bool in_bounds = (b < max_blocks);

    const int t0 = int(blockIdx.y) * 2;
    const int t1 = t0 + 1;
    const bool has_t1 = (t1 < rows);
    const long long p_base = at ? at[0] : pos;
    const long long nv0 = (p_base + t0 + 1) / idx_block;
    const long long nv1 = has_t1 ? ((p_base + t1 + 1) / idx_block) : 0;
    const long long nv_max = (nv1 > nv0) ? nv1 : nv0;

    // CTA-uniform Graph-safe zero-barrier early exit for blocks >= nv_max.
    if (b_cta0 >= nv_max) {
        if (in_bounds) {
            if (lane == 0) {
                score[size_t(t0) * size_t(score_stride) + size_t(b)] = -INFINITY;
            }
            if (lane == 1 && has_t1) {
                score[size_t(t1) * size_t(score_stride) + size_t(b)] = -INFINITY;
            }
        }
        return;
    }

    const bool v0 = in_bounds && (b < nv0);
    const bool v1 = in_bounds && has_t1 && (b < nv1);
    const bool need = (v0 || v1);

    const float4 k4 = need
        ? *reinterpret_cast<const float4*>(idx_pool + size_t(b) * 128u + size_t(lane) * 4u)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float* qt0 = idx_q + size_t(t0) * 512u;
    const float* qt1 = idx_q + size_t(t1) * 512u;

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    if (v0) {
        const float4 q00 = *reinterpret_cast<const float4*>(qt0 + 0u   + size_t(lane) * 4u);
        const float4 q01 = *reinterpret_cast<const float4*>(qt0 + 128u + size_t(lane) * 4u);
        const float4 q02 = *reinterpret_cast<const float4*>(qt0 + 256u + size_t(lane) * 4u);
        const float4 q03 = *reinterpret_cast<const float4*>(qt0 + 384u + size_t(lane) * 4u);
        d0_0 = k4.x * q00.x + k4.y * q00.y + k4.z * q00.z + k4.w * q00.w;
        d0_1 = k4.x * q01.x + k4.y * q01.y + k4.z * q01.z + k4.w * q01.w;
        d0_2 = k4.x * q02.x + k4.y * q02.y + k4.z * q02.z + k4.w * q02.w;
        d0_3 = k4.x * q03.x + k4.y * q03.y + k4.z * q03.z + k4.w * q03.w;
    }
    if (v1) {
        const float4 q10 = *reinterpret_cast<const float4*>(qt1 + 0u   + size_t(lane) * 4u);
        const float4 q11 = *reinterpret_cast<const float4*>(qt1 + 128u + size_t(lane) * 4u);
        const float4 q12 = *reinterpret_cast<const float4*>(qt1 + 256u + size_t(lane) * 4u);
        const float4 q13 = *reinterpret_cast<const float4*>(qt1 + 384u + size_t(lane) * 4u);
        d1_0 = k4.x * q10.x + k4.y * q10.y + k4.z * q10.z + k4.w * q10.w;
        d1_1 = k4.x * q11.x + k4.y * q11.y + k4.z * q11.z + k4.w * q11.w;
        d1_2 = k4.x * q12.x + k4.y * q12.y + k4.z * q12.z + k4.w * q12.w;
        d1_3 = k4.x * q13.x + k4.y * q13.y + k4.z * q13.z + k4.w * q13.w;
    }

    s_red[0][warp][0][lane] = d0_0;
    s_red[0][warp][1][lane] = d0_1;
    s_red[0][warp][2][lane] = d0_2;
    s_red[0][warp][3][lane] = d0_3;
    s_red[1][warp][0][lane] = d1_0;
    s_red[1][warp][1][lane] = d1_1;
    s_red[1][warp][2][lane] = d1_2;
    s_red[1][warp][3][lane] = d1_3;
    __syncthreads();

    if (lane < 4) {
        const float r0 = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[0][warp][lane]);
        s_red[0][warp][0][lane] = (r0 > 0.0f ? r0 : 0.0f);
    } else if (lane < 8) {
        const int h = lane - 4;
        const float r1 = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[1][warp][h]);
        s_red[1][warp][0][h] = (r1 > 0.0f ? r1 : 0.0f);
    }
    __syncthreads();

    if (in_bounds) {
        constexpr float inv_sqrt_d = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)
        if (lane == 0) {
            const float s0 = s_red[0][warp][0][0];
            const float s1 = s_red[0][warp][0][1];
            const float s2 = s_red[0][warp][0][2];
            const float s3 = s_red[0][warp][0][3];
            const float tot0 = ((s0 + s1) + s2) + s3;
            score[size_t(t0) * size_t(score_stride) + size_t(b)] = v0 ? (tot0 * inv_sqrt_d) : -INFINITY;
        }
        if (lane == 1 && has_t1) {
            const float s0 = s_red[1][warp][0][0];
            const float s1 = s_red[1][warp][0][1];
            const float s2 = s_red[1][warp][0][2];
            const float s3 = s_red[1][warp][0][3];
            const float tot1 = ((s0 + s1) + s2) + s3;
            score[size_t(t1) * size_t(score_stride) + size_t(b)] = v1 ? (tot1 * inv_sqrt_d) : -INFINITY;
        }
    }
}

// 0-shfl general scorer (rows == 1 or arbitrary idx_heads / idx_dim).
// Strictly convergent across all 256 threads (zero warp/block early return before __syncthreads).
__global__ void __launch_bounds__(256, 4)
q4_qsa_score_r1_musa_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                            float* __restrict__ score, int score_stride, int max_blocks,
                            int idx_heads, int idx_dim, int idx_block, long long pos,
                            const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[8][32]; // 1,024 B (+20 B base = 1,044 B <= 3,072 B cliff)
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const int t = int(blockIdx.y);
    const bool in_bounds = (b < max_blocks);

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    const bool valid = in_bounds && (b < nv);

    const float* kb = valid ? (idx_pool + size_t(b) * size_t(idx_dim)) : nullptr;
    const float* qt = idx_q + size_t(t) * size_t(idx_heads) * size_t(idx_dim);
#if defined(__MUSA_ARCH__)
    const float inv_sqrt_d = (idx_dim == 128) ? 0.08838834764831845f : __musa_rsqrt_rn_f(float(idx_dim));
#else
    const float inv_sqrt_d = (idx_dim == 128) ? 0.08838834764831845f : rsqrtf(float(idx_dim));
#endif

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = valid
            ? *reinterpret_cast<const float4*>(kb + size_t(lane) * 4u)
            : float4{0.0f, 0.0f, 0.0f, 0.0f};
        for (int h = 0; h < idx_heads; ++h) {
            float d = 0.0f;
            if (valid) {
                const float4 q4 = *reinterpret_cast<const float4*>(qt + size_t(h) * 128u + size_t(lane) * 4u);
                d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            s_red[warp][lane] = d;
            __syncthreads();
            if (lane == 0 && valid) {
                const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[warp]);
                total += (r > 0.0f ? r : 0.0f);
            }
            if (h + 1 < idx_heads) __syncthreads();
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            float d = 0.0f;
            if (valid) {
                const float* qh = qt + size_t(h) * size_t(idx_dim);
                for (int i = lane; i < idx_dim; i += 32) d = fmaf(kb[i], qh[i], d);
            }
            s_red[warp][lane] = d;
            __syncthreads();
            if (lane == 0 && valid) {
                const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[warp]);
                total += (r > 0.0f ? r : 0.0f);
            }
            if (h + 1 < idx_heads) __syncthreads();
        }
    }
    if (in_bounds && lane == 0) {
        score[size_t(t) * size_t(score_stride) + size_t(b)] = valid ? (total * inv_sqrt_d) : -INFINITY;
    }
}

__device__ __forceinline__ uint32_t q4_qsa_order_key_musa(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Wave X8-A: 0-atomic, 0-shfl, 0-ballot 4-bit SWAR 7-element chunk radix top-k + mathematical
// exact early exit (83 -> 14..17 barriers on b2_2200) + SMEM coalesced writeback (top_blocks <= 512).
// Raw static SMEM = 2,048 + 128 + 64 + 12 = 2,252 B (<= 2,500 B budget, 4-Cluster on mp_21, 0 LMEM).
// Exact element-for-element match vs upstream q4_qsa_topk_kernel (ascending order, tie-break, NaN, -0.0, tail).
__global__ void __launch_bounds__(256, 4)
q4_qsa_topk_musa_kernel(const float* __restrict__ score, int score_stride,
                        int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                        int top_blocks, int idx_block, long long pos,
                        const long long* __restrict__ at) {
    __shared__ union {
        struct {
            alignas(16) uint32_t lo[256];
            alignas(16) uint32_t hi[256];
        } h;
        struct {
            alignas(16) int a[256];
            alignas(16) int b[256];
        } scan;
        int32_t sel_b[512];
    } sm;
    __shared__ union {
        alignas(16) uint32_t blk[32];
        struct {
            int wsum_a[8];
            int wsum_b[8];
        } ps;
    } aux;
    __shared__ int s_hist[16];
    __shared__ int s_digit;
    __shared__ int s_above;
    __shared__ int s_done;

    const int qi = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = int(p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);

    if (top_blocks <= 0) {
        if (tid < n_tail) out[tid] = nv * idx_block + tid;
        if (tid == 0) sel_count[qi] = n_tail;
        return;
    }
    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + size_t(qi) * size_t(score_stride);
    const int per = (nv + 255) / 256;
    const int b0 = tid * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;
    const int cnt_local = (b1 > b0) ? (b1 - b0) : 0;

    // Register-cache up to 4 order_keys/thread for nv <= 1024 (1 DRAM read of score total; 0 LMEM).
    const bool cached = (per <= 4);
    uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
    if (cached) {
        if (cnt_local > 0) k0 = q4_qsa_order_key_musa(sc[b0 + 0]);
        if (cnt_local > 1) k1 = q4_qsa_order_key_musa(sc[b0 + 1]);
        if (cnt_local > 2) k2 = q4_qsa_order_key_musa(sc[b0 + 2]);
        if (cnt_local > 3) k3 = q4_qsa_order_key_musa(sc[b0 + 3]);
    }
    auto get_key = [&](int j) -> uint32_t {
        if (cached) {
            if (j == 0) return k0;
            if (j == 1) return k1;
            if (j == 2) return k2;
            return k3;
        }
        return q4_qsa_order_key_musa(sc[b0 + j]);
    };

    uint32_t prefix = 0u;
    int above = 0;
#pragma unroll 1
    for (int shift = 28; shift >= 0; shift -= 4) {
        const uint32_t hi_mask = (shift == 28) ? 0u : (0xffffffffu << (shift + 4));
        const uint32_t pref_hi = prefix & hi_mask;
#pragma unroll 1
        for (int j0 = 0; j0 < per; j0 += 7) {
            uint32_t h_lo = 0u;
            uint32_t h_hi = 0u;
            const int j_end = (j0 + 7 < per) ? (j0 + 7) : per;
#pragma unroll 1
            for (int j = j0; j < j_end; ++j) {
                if (j < cnt_local) {
                    const uint32_t k = get_key(j);
                    if ((k & hi_mask) == pref_hi) {
                        const uint32_t d = (k >> shift) & 15u;
                        if (d < 8u) h_lo += 1u << (d << 2);
                        else        h_hi += 1u << ((d - 8u) << 2);
                    }
                }
            }
            sm.h.lo[tid] = h_lo;
            sm.h.hi[tid] = h_hi;
            __syncthreads();

            if (tid < 32) {
                const int blk = tid >> 2;
                const int grp = tid & 3;
                const uint32_t* src = (grp < 2) ? (sm.h.lo + (blk << 5)) : (sm.h.hi + (blk << 5));
                uint32_t acc = 0u;
                if ((grp & 1) == 0) {
#pragma unroll
                    for (int u = 0; u < 32; u += 4) {
                        const uint32_t w0 = src[u + 0];
                        const uint32_t w1 = src[u + 1];
                        const uint32_t w2 = src[u + 2];
                        const uint32_t w3 = src[u + 3];
                        acc += (w0 & 0x0F0F0F0Fu) + (w1 & 0x0F0F0F0Fu)
                             + (w2 & 0x0F0F0F0Fu) + (w3 & 0x0F0F0F0Fu);
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 32; u += 4) {
                        const uint32_t w0 = src[u + 0];
                        const uint32_t w1 = src[u + 1];
                        const uint32_t w2 = src[u + 2];
                        const uint32_t w3 = src[u + 3];
                        acc += ((w0 >> 4) & 0x0F0F0F0Fu) + ((w1 >> 4) & 0x0F0F0F0Fu)
                             + ((w2 >> 4) & 0x0F0F0F0Fu) + ((w3 >> 4) & 0x0F0F0F0Fu);
                    }
                }
                aux.blk[tid] = acc;
            }
            __syncthreads();

            if (tid == 0) {
                const bool first_chunk = (j0 == 0);
#pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    uint32_t e16 = 0u;
                    uint32_t o16 = 0u;
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const uint32_t v = aux.blk[(b << 2) + grp];
                        e16 += v & 0x00FF00FFu;
                        o16 += (v >> 8) & 0x00FF00FFu;
                    }
                    const int base_bin = ((grp >> 1) << 3) | (grp & 1);
                    const int c0 = int(e16 & 0xFFFFu);
                    const int c2 = int(o16 & 0xFFFFu);
                    const int c4 = int(e16 >> 16);
                    const int c6 = int(o16 >> 16);
                    if (first_chunk) {
                        s_hist[base_bin + 0] = c0;
                        s_hist[base_bin + 2] = c2;
                        s_hist[base_bin + 4] = c4;
                        s_hist[base_bin + 6] = c6;
                    } else {
                        s_hist[base_bin + 0] += c0;
                        s_hist[base_bin + 2] += c2;
                        s_hist[base_bin + 4] += c4;
                        s_hist[base_bin + 6] += c6;
                    }
                }
                if (j_end >= per) {
                    int cum = above;
                    int d = 15;
                    for (; d > 0; --d) {
                        if (cum + s_hist[d] >= top_blocks) break;
                        cum += s_hist[d];
                    }
                    s_digit = d;
                    const uint32_t next_prefix = prefix | (uint32_t(d) << shift);
                    if (shift > 0 && (cum + s_hist[d] == top_blocks) && next_prefix > 0u) {
                        s_done = 1;
                        s_above = top_blocks;
                    } else {
                        s_done = 0;
                        s_above = cum;
                    }
                }
            }
            __syncthreads();
        }
        if (s_done != 0) {
            prefix = (prefix | (uint32_t(s_digit) << shift)) - 1u;
            above = top_blocks;
            break;
        }
        prefix |= uint32_t(s_digit) << shift;
        above = s_above;
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0;
    int eq = 0;
#pragma unroll 1
    for (int j = 0; j < cnt_local; ++j) {
        const uint32_t k = get_key(j);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }

    // 1-pass merged exclusive prefix sum over (gt, eq) using 8 parallel warps (32 + 8 steps).
    // Algebraic identity: total blocks selected before tid == excl_gt + min(eq_budget, excl_eq).
    sm.scan.a[tid] = gt;
    sm.scan.b[tid] = eq;
    __syncthreads();
    if (lane == 0) {
        int ag = 0;
        int ae = 0;
        const int base_i = wave * 32;
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
            const int g = sm.scan.a[base_i + i];
            const int e = sm.scan.b[base_i + i];
            sm.scan.a[base_i + i] = ag;
            sm.scan.b[base_i + i] = ae;
            ag += g;
            ae += e;
        }
        aux.ps.wsum_a[wave] = ag;
        aux.ps.wsum_b[wave] = ae;
    }
    __syncthreads();
    if (tid == 0) {
        int ag = 0;
        int ae = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int g = aux.ps.wsum_a[w];
            const int e = aux.ps.wsum_b[w];
            aux.ps.wsum_a[w] = ag;
            aux.ps.wsum_b[w] = ae;
            ag += g;
            ae += e;
        }
    }
    __syncthreads();

    const int excl_gt = sm.scan.a[tid] + aux.ps.wsum_a[wave];
    const int excl_eq = sm.scan.b[tid] + aux.ps.wsum_b[wave];
    int eq_left = eq_budget - excl_eq;
    if (eq_left < 0) eq_left = 0;
    if (eq_left > eq) eq_left = eq;
    const int prev_eq_used = (excl_eq < eq_budget) ? excl_eq : eq_budget;
    int blk_pos = excl_gt + prev_eq_used;

    if (top_blocks <= 512) {
        // Convergent WAR guard: all warps finish reading sm.scan before reusing union-aliased sm.sel_b!
        __syncthreads();
#pragma unroll 1
        for (int j = 0; j < cnt_local; ++j) {
            const uint32_t k = get_key(j);
            const int b = b0 + j;
            if (k > thr) {
                sm.sel_b[blk_pos++] = b;
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                sm.sel_b[blk_pos++] = b;
            }
        }
        __syncthreads();
        const int total_sel = top_blocks * idx_block;
        if (idx_block == 4) {
            for (int idx = tid; idx < total_sel; idx += 256) {
                out[idx] = (sm.sel_b[idx >> 2] << 2) + (idx & 3);
            }
        } else {
            for (int idx = tid; idx < total_sel; idx += 256) {
                const int sbi = idx / idx_block;
                out[idx] = sm.sel_b[sbi] * idx_block + (idx - sbi * idx_block);
            }
        }
    } else {
        int wpos = blk_pos * idx_block;
#pragma unroll 1
        for (int j = 0; j < cnt_local; ++j) {
            const uint32_t k = get_key(j);
            const int b = b0 + j;
            if (k > thr) {
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            }
        }
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}


// >4K QSA prefill tiled scorer (BM_q=16, BN=64, BK=4): 256 threads (16x16),
// sQ[64][4] + sK[64][4] = 2,048 B static SMEM (<= 2,500 B), 16 scalar FP32 accumulators/thread,
// 0 B LMEM, 0 shfl, 0 ballot, 0 atomic.
__global__ void __launch_bounds__(256, 4)
q4_qsa_prefill_tiled_score_musa_kernel(const float* __restrict__ idx_q,
                                       const float* __restrict__ idx_pool,
                                       float* __restrict__ score, int score_stride,
                                       int max_blocks, int idx_block, long long pos,
                                       int rows) {
    alignas(16) __shared__ float sQ[64][4]; // 1,024 B
    alignas(16) __shared__ float sK[64][4]; // 1,024 B (total 2,048 B <= 2,500 B)
    const int tid = int(threadIdx.x);
    const int ty = tid >> 4;   // 0..15 query within tile
    const int tx = tid & 15;   // 0..15 block-stripe within tile
    const int q_base = int(blockIdx.y) * 16;
    const int b_base = int(blockIdx.x) * 64;
    const int last_t = (q_base + 15 < rows) ? (q_base + 15) : (rows - 1);
    const long long nv_max = (last_t >= q_base) ? ((pos + last_t + 1) / idx_block) : 0;

    const int t = q_base + ty;
    const int b0 = b_base + tx;
    const int b1 = b0 + 16;
    const int b2 = b0 + 32;
    const int b3 = b0 + 48;

    // CTA-uniform zero-barrier early exit when all 64 blocks are >= nv_max.
    if (b_base >= nv_max) {
        if (t < rows) {
            float* sc_row = score + size_t(t) * size_t(score_stride);
            if (b0 < max_blocks) sc_row[b0] = -INFINITY;
            if (b1 < max_blocks) sc_row[b1] = -INFINITY;
            if (b2 < max_blocks) sc_row[b2] = -INFINITY;
            if (b3 < max_blocks) sc_row[b3] = -INFINITY;
        }
        return;
    }

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    const int load_r = tid >> 2;  // 0..63
    const int load_k = tid & 3;   // 0..3
    const int q_t = q_base + (load_r >> 2);
    const int q_h = load_r & 3;
    const bool q_in = (q_t < rows);
    const int k_b = b_base + load_r;
    const bool k_in = (k_b < max_blocks && k_b < nv_max);
    const float* q_ptr = q_in ? (idx_q + (size_t(q_t) * 4u + size_t(q_h)) * 128u) : nullptr;
    const float* k_ptr = k_in ? (idx_pool + size_t(k_b) * 128u) : nullptr;
    const int q_row_base = ty * 4;

#pragma unroll 1
    for (int k0 = 0; k0 < 128; k0 += 4) {
        sQ[load_r][load_k] = q_in ? q_ptr[k0 + load_k] : 0.0f;
        sK[load_r][load_k] = k_in ? k_ptr[k0 + load_k] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float q0 = sQ[q_row_base + 0][kk];
            const float q1 = sQ[q_row_base + 1][kk];
            const float q2 = sQ[q_row_base + 2][kk];
            const float q3 = sQ[q_row_base + 3][kk];
            const float k0v = sK[tx +  0][kk];
            const float k1v = sK[tx + 16][kk];
            const float k2v = sK[tx + 32][kk];
            const float k3v = sK[tx + 48][kk];
            a00 = fmaf(q0, k0v, a00);
            a01 = fmaf(q0, k1v, a01);
            a02 = fmaf(q0, k2v, a02);
            a03 = fmaf(q0, k3v, a03);
            a10 = fmaf(q1, k0v, a10);
            a11 = fmaf(q1, k1v, a11);
            a12 = fmaf(q1, k2v, a12);
            a13 = fmaf(q1, k3v, a13);
            a20 = fmaf(q2, k0v, a20);
            a21 = fmaf(q2, k1v, a21);
            a22 = fmaf(q2, k2v, a22);
            a23 = fmaf(q2, k3v, a23);
            a30 = fmaf(q3, k0v, a30);
            a31 = fmaf(q3, k1v, a31);
            a32 = fmaf(q3, k2v, a32);
            a33 = fmaf(q3, k3v, a33);
        }
        if (k0 + 4 < 128) __syncthreads();
    }

    if (t < rows) {
        const long long nv = (pos + t + 1) / idx_block;
        constexpr float inv_sqrt_d = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)
        float* sc_row = score + size_t(t) * size_t(score_stride);
        if (b0 < max_blocks) {
            const float s0 = (a00 > 0.0f ? a00 : 0.0f);
            const float s1 = (a10 > 0.0f ? a10 : 0.0f);
            const float s2 = (a20 > 0.0f ? a20 : 0.0f);
            const float s3 = (a30 > 0.0f ? a30 : 0.0f);
            sc_row[b0] = (b0 < nv) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b1 < max_blocks) {
            const float s0 = (a01 > 0.0f ? a01 : 0.0f);
            const float s1 = (a11 > 0.0f ? a11 : 0.0f);
            const float s2 = (a21 > 0.0f ? a21 : 0.0f);
            const float s3 = (a31 > 0.0f ? a31 : 0.0f);
            sc_row[b1] = (b1 < nv) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b2 < max_blocks) {
            const float s0 = (a02 > 0.0f ? a02 : 0.0f);
            const float s1 = (a12 > 0.0f ? a12 : 0.0f);
            const float s2 = (a22 > 0.0f ? a22 : 0.0f);
            const float s3 = (a32 > 0.0f ? a32 : 0.0f);
            sc_row[b2] = (b2 < nv) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b3 < max_blocks) {
            const float s0 = (a03 > 0.0f ? a03 : 0.0f);
            const float s1 = (a13 > 0.0f ? a13 : 0.0f);
            const float s2 = (a23 > 0.0f ? a23 : 0.0f);
            const float s3 = (a33 > 0.0f ? a33 : 0.0f);
            sc_row[b3] = (b3 < nv) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
    }
}

// >4K QSA wide coalesced radix top-k: 256 threads/CTA, 1 CTA/query row qi.
// 0 shfl, 0 ballot, 0 atomic, 0 B LMEM, static SMEM = 2,304 B (<= 2,500 B).
// Exact 0-ULP match to upstream qwen4.cu:600-710 (ascending order, tie-break, NaN, -0.0, tail).
__global__ void __launch_bounds__(256, 4)
q4_qsa_topk_wide_musa_kernel(const float* __restrict__ score, int score_stride,
                             int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                             int top_blocks, int idx_block, long long pos,
                             const long long* __restrict__ at) {
    alignas(16) __shared__ uint32_t s_lo[256];  // 1,024 B
    alignas(16) __shared__ uint32_t s_hi[256];  // 1,024 B
    alignas(16) __shared__ uint32_t s_ctrl[64]; //   256 B (total = 2,304 B <= 2,500 B)

    const int qi = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = int(p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);

    if (top_blocks <= 0) {
        const int emit_tail = (n_tail < sel_cap) ? n_tail : sel_cap;
        for (int idx = tid; idx < emit_tail; idx += 256) {
            out[idx] = nv * idx_block + idx;
        }
        if (tid == 0) sel_count[qi] = emit_tail;
        return;
    }
    if (nv <= top_blocks) {
        const int emit_kv = (n_kv < sel_cap) ? n_kv : sel_cap;
        if (tid == 0) sel_count[qi] = emit_kv;
        for (int j = tid; j < emit_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + size_t(qi) * size_t(score_stride);

    // Unpack and reduce 2 packed 16-bit counter pairs (4 bins) across all 256 threads into s_ctrl[out_base..+3].
    auto reduce4_packed = [&](uint32_t pa, uint32_t pb, int out_base) {
        s_lo[tid] = pa;
        s_hi[tid] = pb;
        __syncthreads();
        if (tid < 32) {
            const int w = tid >> 2;
            const int c = tid & 3;
            const uint32_t* src = (c < 2) ? (s_lo + (w << 5)) : (s_hi + (w << 5));
            uint32_t sum = 0u;
            if ((c & 1) == 0) {
#pragma unroll
                for (int u = 0; u < 32; ++u) sum += (src[u] & 0xFFFFu);
            } else {
#pragma unroll
                for (int u = 0; u < 32; ++u) sum += (src[u] >> 16);
            }
            s_ctrl[32 + tid] = sum;
        }
        __syncthreads();
        if (tid < 4) {
            uint32_t tot = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_ctrl[32 + (w << 2) + tid];
            s_ctrl[out_base + tid] = tot;
        }
        __syncthreads();
    };

    // Pass 0: coalesced striped scan tracking 4-bit top bins h0..h7, speculative 9-bit exponent
    // window [0x178..0x187] (e0..e7), and hi_cnt (key >= 0xC4000000u).
    uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u, h4 = 0u, h5 = 0u, h6 = 0u, h7 = 0u;
    uint32_t e0 = 0u, e1 = 0u, e2 = 0u, e3 = 0u, e4 = 0u, e5 = 0u, e6 = 0u, e7 = 0u;
    uint32_t hi_cnt = 0u;
#pragma unroll 1
    for (int b = tid; b < nv; b += 256) {
        const uint32_t k = q4_qsa_order_key_musa(sc[b]);
        const uint32_t hb = (k >> 28) & 15u;
        const uint32_t h_inc = (hb & 1u) ? 0x00010000u : 0x00000001u;
        const uint32_t hp = hb >> 1;
        h0 += (hp == 0u) ? h_inc : 0u;
        h1 += (hp == 1u) ? h_inc : 0u;
        h2 += (hp == 2u) ? h_inc : 0u;
        h3 += (hp == 3u) ? h_inc : 0u;
        h4 += (hp == 4u) ? h_inc : 0u;
        h5 += (hp == 5u) ? h_inc : 0u;
        h6 += (hp == 6u) ? h_inc : 0u;
        h7 += (hp == 7u) ? h_inc : 0u;

        if (k >= 0xC4000000u) {
            ++hi_cnt;
        } else if (k >= 0xBC000000u) {
            const uint32_t eb = (k >> 23) - 0x178u;
            const uint32_t e_inc = (eb & 1u) ? 0x00010000u : 0x00000001u;
            const uint32_t ep = eb >> 1;
            e0 += (ep == 0u) ? e_inc : 0u;
            e1 += (ep == 1u) ? e_inc : 0u;
            e2 += (ep == 2u) ? e_inc : 0u;
            e3 += (ep == 3u) ? e_inc : 0u;
            e4 += (ep == 4u) ? e_inc : 0u;
            e5 += (ep == 5u) ? e_inc : 0u;
            e6 += (ep == 6u) ? e_inc : 0u;
            e7 += (ep == 7u) ? e_inc : 0u;
        }
    }

    reduce4_packed(h0, h1,  0);
    reduce4_packed(h2, h3,  4);
    reduce4_packed(h4, h5,  8);
    reduce4_packed(h6, h7, 12);
    reduce4_packed(e0, e1, 16);
    reduce4_packed(e2, e3, 20);
    reduce4_packed(e4, e5, 24);
    reduce4_packed(e6, e7, 28);

    // Reduce hi_cnt across all 256 threads via 8 warps.
    s_lo[tid] = hi_cnt;
    __syncthreads();
    if (tid < 8) {
        const uint32_t* src = s_lo + (tid << 5);
        uint32_t sum = 0u;
#pragma unroll
        for (int u = 0; u < 32; ++u) sum += src[u];
        s_ctrl[32 + tid] = sum;
    }
    __syncthreads();

    int shift = 32;
    uint32_t prefix = 0u;
    int above = 0;
    bool exact_ge_mode = false;

    if (tid == 0) {
        int hi_tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) hi_tot += int(s_ctrl[32 + w]);
        int sum_e = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) sum_e += int(s_ctrl[16 + i]);

        if (hi_tot < top_blocks && hi_tot + sum_e >= top_blocks) {
            int cum = hi_tot;
            int d = 15;
            for (; d > 0; --d) {
                if (cum + int(s_ctrl[16 + d]) >= top_blocks) break;
                cum += int(s_ctrl[16 + d]);
            }
            const uint32_t next_prefix = (0x178u + uint32_t(d)) << 23;
            if (cum + int(s_ctrl[16 + d]) == top_blocks) {
                s_ctrl[48] = 1u;
                s_ctrl[49] = uint32_t(top_blocks);
                s_ctrl[50] = next_prefix;
                s_ctrl[51] = 0u;
            } else {
                s_ctrl[48] = 0u;
                s_ctrl[49] = uint32_t(cum);
                s_ctrl[50] = next_prefix;
                s_ctrl[51] = 23u;
            }
        } else {
            int cum = 0;
            int d = 15;
            for (; d > 0; --d) {
                if (cum + int(s_ctrl[d]) >= top_blocks) break;
                cum += int(s_ctrl[d]);
            }
            const uint32_t next_prefix = uint32_t(d) << 28;
            if (cum + int(s_ctrl[d]) == top_blocks) {
                s_ctrl[48] = 1u;
                s_ctrl[49] = uint32_t(top_blocks);
                s_ctrl[50] = next_prefix;
                s_ctrl[51] = 0u;
            } else {
                shift -= 4;
                s_ctrl[48] = 0u;
                s_ctrl[49] = uint32_t(cum);
                s_ctrl[50] = next_prefix;
                s_ctrl[51] = uint32_t(shift);
            }
        }
    }
    __syncthreads();
    exact_ge_mode = (s_ctrl[48] != 0u);
    above = int(s_ctrl[49]);
    prefix = s_ctrl[50];
    shift = int(s_ctrl[51]);
    __syncthreads();

    // Subsequent 5-bit passes (step = min(5, shift)) with scalar 16-bit packed counters r0..r15.
#pragma unroll 1
    while (shift > 0 && !exact_ge_mode) {
        const int step = (shift >= 5) ? 5 : shift;
        const int next_shift = shift - step;
        const int nbins = 1 << step;
        const uint32_t bin_mask = uint32_t(nbins - 1);
        const uint32_t hi_mask = 0xFFFFFFFFu << shift;

        uint32_t r0 = 0u,  r1 = 0u,  r2 = 0u,  r3 = 0u;
        uint32_t r4 = 0u,  r5 = 0u,  r6 = 0u,  r7 = 0u;
        uint32_t r8 = 0u,  r9 = 0u,  r10 = 0u, r11 = 0u;
        uint32_t r12 = 0u, r13 = 0u, r14 = 0u, r15 = 0u;
#pragma unroll 1
        for (int b = tid; b < nv; b += 256) {
            const uint32_t k = q4_qsa_order_key_musa(sc[b]);
            if ((k & hi_mask) == prefix) {
                const uint32_t rb = (k >> next_shift) & bin_mask;
                const uint32_t r_inc = (rb & 1u) ? 0x00010000u : 0x00000001u;
                const uint32_t rp = rb >> 1;
                r0  += (rp ==  0u) ? r_inc : 0u;
                r1  += (rp ==  1u) ? r_inc : 0u;
                r2  += (rp ==  2u) ? r_inc : 0u;
                r3  += (rp ==  3u) ? r_inc : 0u;
                r4  += (rp ==  4u) ? r_inc : 0u;
                r5  += (rp ==  5u) ? r_inc : 0u;
                r6  += (rp ==  6u) ? r_inc : 0u;
                r7  += (rp ==  7u) ? r_inc : 0u;
                r8  += (rp ==  8u) ? r_inc : 0u;
                r9  += (rp ==  9u) ? r_inc : 0u;
                r10 += (rp == 10u) ? r_inc : 0u;
                r11 += (rp == 11u) ? r_inc : 0u;
                r12 += (rp == 12u) ? r_inc : 0u;
                r13 += (rp == 13u) ? r_inc : 0u;
                r14 += (rp == 14u) ? r_inc : 0u;
                r15 += (rp == 15u) ? r_inc : 0u;
            }
        }

        reduce4_packed(r0,  r1,   0);
        reduce4_packed(r2,  r3,   4);
        if (nbins > 8) {
            reduce4_packed(r4,  r5,   8);
            reduce4_packed(r6,  r7,  12);
            reduce4_packed(r8,  r9,  16);
            reduce4_packed(r10, r11, 20);
            reduce4_packed(r12, r13, 24);
            reduce4_packed(r14, r15, 28);
        }

        if (tid == 0) {
            int cum = above;
            int d = nbins - 1;
            for (; d > 0; --d) {
                if (cum + int(s_ctrl[d]) >= top_blocks) break;
                cum += int(s_ctrl[d]);
            }
            const uint32_t next_prefix = prefix | (uint32_t(d) << next_shift);
            if (cum + int(s_ctrl[d]) == top_blocks) {
                s_ctrl[48] = 1u;
                s_ctrl[49] = uint32_t(top_blocks);
                s_ctrl[50] = next_prefix;
                s_ctrl[51] = 0u;
            } else {
                s_ctrl[48] = 0u;
                s_ctrl[49] = uint32_t(cum);
                s_ctrl[50] = next_prefix;
                s_ctrl[51] = uint32_t(next_shift);
            }
        }
        __syncthreads();
        exact_ge_mode = (s_ctrl[48] != 0u);
        above = int(s_ctrl[49]);
        prefix = s_ctrl[50];
        shift = int(s_ctrl[51]);
        __syncthreads();
    }

    // Coalesced 4096-wide super-tile ascending extraction.
    const uint32_t thr = prefix;
    int total_taken = 0;
    int rem_eq = exact_ge_mode ? 0 : (top_blocks - above);

#pragma unroll 1
    for (int super_base = 0; super_base < nv && total_taken < top_blocks; super_base += 4096) {
        if (tid < 16) s_ctrl[tid] = 0u;
        __syncthreads();

        uint32_t gt_mask = 0u;
        uint32_t eq_mask = 0u;
#pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            const int b = super_base + (j << 8) + tid;
            if (b < nv) {
                const uint32_t k = q4_qsa_order_key_musa(sc[b]);
                const bool is_gt = exact_ge_mode ? (k >= thr) : (k > thr);
                const bool is_eq = (!exact_ge_mode) && (k == thr);
                if (is_gt) {
                    gt_mask |= (1u << j);
                    s_ctrl[j] = 1u;
                } else if (is_eq && rem_eq > 0) {
                    eq_mask |= (1u << j);
                    s_ctrl[j] = 1u;
                }
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int j = 0; j < 16 && total_taken < top_blocks; ++j) {
            if (s_ctrl[j] == 0u) continue;
            const uint32_t g = (gt_mask >> j) & 1u;
            const uint32_t e = (eq_mask >> j) & 1u;
            s_lo[tid] = (g << 16) | e;
            __syncthreads();

            // 8-warp parallel exclusive prefix sum of packed ((is_gt << 16) | is_eq) in s_lo[256].
            if (lane == 0) {
                uint32_t acc = 0u;
                const int base_i = wave << 5;
#pragma unroll 1
                for (int i = 0; i < 32; ++i) {
                    const uint32_t v = s_lo[base_i + i];
                    s_lo[base_i + i] = acc;
                    acc += v;
                }
                s_ctrl[32 + wave] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t v = s_ctrl[32 + w];
                    s_ctrl[32 + w] = acc;
                    acc += v;
                }
                s_ctrl[40] = acc;
            }
            __syncthreads();

            const uint32_t pref = s_lo[tid] + s_ctrl[32 + wave];
            const int gt_off = int(pref >> 16);
            const int eq_off = int(pref & 0xFFFFu);
            const bool take = (g != 0u) || (e != 0u && eq_off < rem_eq);
            if (take) {
                const int take_off = gt_off + ((eq_off < rem_eq) ? eq_off : rem_eq);
                const int blk_slot = total_taken + take_off;
                const int b = super_base + (j << 8) + tid;
                const int cell_base = b * idx_block;
                const int out_base = blk_slot * idx_block;
                for (int c = 0; c < idx_block; ++c) {
                    if (out_base + c < sel_cap) out[out_base + c] = cell_base + c;
                }
            }
            const uint32_t tile_tot = s_ctrl[40];
            const int tile_gt = int(tile_tot >> 16);
            const int tile_eq = int(tile_tot & 0xFFFFu);
            const int eq_used = (tile_eq < rem_eq) ? tile_eq : rem_eq;
            total_taken += tile_gt + eq_used;
            rem_eq -= eq_used;
            __syncthreads();
        }
        __syncthreads();
    }

    const int base_sel = top_blocks * idx_block;
    for (int c = tid; c < n_tail; c += 256) {
        if (base_sel + c < sel_cap) {
            out[base_sel + c] = nv * idx_block + c;
        }
    }
    if (tid == 0) {
        const int tot = base_sel + n_tail;
        sel_count[qi] = (tot < sel_cap) ? tot : sel_cap;
    }
}


// Quantized idx_pool MUSA QSA score kernels (Q4G32 / Q8G16), 0-shfl, 0-ballot, 0-atomic, <= 2,048 B SMEM.
template <int Fmt>
__global__ void __launch_bounds__(64, 4)
q4_qsa_score_r2_64t_2bar_quant_musa_kernel(const float* __restrict__ idx_q,
                                           const uint8_t* __restrict__ idx_pool,
                                           float* __restrict__ score, int score_stride,
                                           int max_blocks, int idx_block, long long pos,
                                           int rows, const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[2][2][4][32]; // 2,048 B
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b_cta0 = int(blockIdx.x) * 2;
    const int b = b_cta0 + warp;
    const bool in_bounds = (b < max_blocks);

    const int t0 = int(blockIdx.y) * 2;
    const int t1 = t0 + 1;
    const bool has_t1 = (t1 < rows);
    const long long p_base = at ? at[0] : pos;
    const long long nv0 = (p_base + t0 + 1) / idx_block;
    const long long nv1 = has_t1 ? ((p_base + t1 + 1) / idx_block) : 0;
    const long long nv_max = (nv1 > nv0) ? nv1 : nv0;

    if (b_cta0 >= nv_max) {
        if (in_bounds) {
            if (lane == 0) score[size_t(t0) * size_t(score_stride) + size_t(b)] = -INFINITY;
            if (lane == 1 && has_t1) score[size_t(t1) * size_t(score_stride) + size_t(b)] = -INFINITY;
        }
        return;
    }

    const bool v0 = in_bounds && (b < nv0);
    const bool v1 = in_bounds && has_t1 && (b < nv1);
    const bool need = (v0 || v1);

    const float4 k4 = need
        ? herd::idx_pool_quant::decode_lane4(idx_pool + size_t(b) * kBlkBytes, lane, kFmt)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float* qt0 = idx_q + size_t(t0) * 512u;
    const float* qt1 = idx_q + size_t(t1) * 512u;

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    if (v0) {
        const float4 q00 = *reinterpret_cast<const float4*>(qt0 + 0u   + size_t(lane) * 4u);
        const float4 q01 = *reinterpret_cast<const float4*>(qt0 + 128u + size_t(lane) * 4u);
        const float4 q02 = *reinterpret_cast<const float4*>(qt0 + 256u + size_t(lane) * 4u);
        const float4 q03 = *reinterpret_cast<const float4*>(qt0 + 384u + size_t(lane) * 4u);
        d0_0 = k4.x * q00.x + k4.y * q00.y + k4.z * q00.z + k4.w * q00.w;
        d0_1 = k4.x * q01.x + k4.y * q01.y + k4.z * q01.z + k4.w * q01.w;
        d0_2 = k4.x * q02.x + k4.y * q02.y + k4.z * q02.z + k4.w * q02.w;
        d0_3 = k4.x * q03.x + k4.y * q03.y + k4.z * q03.z + k4.w * q03.w;
    }
    if (v1) {
        const float4 q10 = *reinterpret_cast<const float4*>(qt1 + 0u   + size_t(lane) * 4u);
        const float4 q11 = *reinterpret_cast<const float4*>(qt1 + 128u + size_t(lane) * 4u);
        const float4 q12 = *reinterpret_cast<const float4*>(qt1 + 256u + size_t(lane) * 4u);
        const float4 q13 = *reinterpret_cast<const float4*>(qt1 + 384u + size_t(lane) * 4u);
        d1_0 = k4.x * q10.x + k4.y * q10.y + k4.z * q10.z + k4.w * q10.w;
        d1_1 = k4.x * q11.x + k4.y * q11.y + k4.z * q11.z + k4.w * q11.w;
        d1_2 = k4.x * q12.x + k4.y * q12.y + k4.z * q12.z + k4.w * q12.w;
        d1_3 = k4.x * q13.x + k4.y * q13.y + k4.z * q13.z + k4.w * q13.w;
    }

    s_red[0][warp][0][lane] = d0_0;
    s_red[0][warp][1][lane] = d0_1;
    s_red[0][warp][2][lane] = d0_2;
    s_red[0][warp][3][lane] = d0_3;
    s_red[1][warp][0][lane] = d1_0;
    s_red[1][warp][1][lane] = d1_1;
    s_red[1][warp][2][lane] = d1_2;
    s_red[1][warp][3][lane] = d1_3;
    __syncthreads();

    if (lane < 4) {
        const float r0 = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[0][warp][lane]);
        s_red[0][warp][0][lane] = (r0 > 0.0f ? r0 : 0.0f);
    } else if (lane < 8) {
        const int h = lane - 4;
        const float r1 = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[1][warp][h]);
        s_red[1][warp][0][h] = (r1 > 0.0f ? r1 : 0.0f);
    }
    __syncthreads();

    if (in_bounds) {
        constexpr float inv_sqrt_d = 0.08838834764831845f;
        if (lane == 0) {
            const float tot0 = ((s_red[0][warp][0][0] + s_red[0][warp][0][1]) +
                                s_red[0][warp][0][2]) + s_red[0][warp][0][3];
            score[size_t(t0) * size_t(score_stride) + size_t(b)] = v0 ? (tot0 * inv_sqrt_d) : -INFINITY;
        }
        if (lane == 1 && has_t1) {
            const float tot1 = ((s_red[1][warp][0][0] + s_red[1][warp][0][1]) +
                                s_red[1][warp][0][2]) + s_red[1][warp][0][3];
            score[size_t(t1) * size_t(score_stride) + size_t(b)] = v1 ? (tot1 * inv_sqrt_d) : -INFINITY;
        }
    }
}

template <int Fmt>
__global__ void __launch_bounds__(256, 4)
q4_qsa_score_r1_quant_musa_kernel(const float* __restrict__ idx_q, const uint8_t* __restrict__ idx_pool,
                                  float* __restrict__ score, int score_stride, int max_blocks,
                                  int idx_heads, int idx_dim, int idx_block, long long pos,
                                  const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[8][32]; // 1,024 B
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const int t = int(blockIdx.y);
    const bool in_bounds = (b < max_blocks);

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    const bool valid = in_bounds && (b < nv);

    const uint8_t* kb = valid ? (idx_pool + size_t(b) * kBlkBytes) : nullptr;
    const float* qt = idx_q + size_t(t) * size_t(idx_heads) * size_t(idx_dim);
    constexpr float inv_sqrt_d = 0.08838834764831845f;

    const float4 k4 = valid
        ? herd::idx_pool_quant::decode_lane4(kb, lane, kFmt)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        float d = 0.0f;
        if (valid) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + size_t(h) * 128u + size_t(lane) * 4u);
            d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        }
        s_red[warp][lane] = d;
        __syncthreads();
        if (lane == 0 && valid) {
            const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[warp]);
            total += (r > 0.0f ? r : 0.0f);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }
    if (in_bounds && lane == 0) {
        score[size_t(t) * size_t(score_stride) + size_t(b)] = valid ? (total * inv_sqrt_d) : -INFINITY;
    }
}

template <int Fmt>
__global__ void __launch_bounds__(256, 4)
q4_qsa_prefill_tiled_score_quant_musa_kernel(const float* __restrict__ idx_q,
                                             const uint8_t* __restrict__ idx_pool,
                                             float* __restrict__ score, int score_stride,
                                             int max_blocks, int idx_block, long long pos,
                                             int rows) {
    alignas(16) __shared__ float sQ[64][4]; // 1,024 B
    alignas(16) __shared__ float sK[64][4]; // 1,024 B (total 2,048 B)
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    const int tid = int(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int q_base = int(blockIdx.y) * 16;
    const int b_base = int(blockIdx.x) * 64;
    const int last_t = (q_base + 15 < rows) ? (q_base + 15) : (rows - 1);
    const long long nv_max = (last_t >= q_base) ? ((pos + last_t + 1) / idx_block) : 0;

    const int t = q_base + ty;
    const int b0 = b_base + tx;
    const int b1 = b0 + 16;
    const int b2 = b0 + 32;
    const int b3 = b0 + 48;

    if (b_base >= nv_max) {
        if (t < rows) {
            float* sc_row = score + size_t(t) * size_t(score_stride);
            if (b0 < max_blocks) sc_row[b0] = -INFINITY;
            if (b1 < max_blocks) sc_row[b1] = -INFINITY;
            if (b2 < max_blocks) sc_row[b2] = -INFINITY;
            if (b3 < max_blocks) sc_row[b3] = -INFINITY;
        }
        return;
    }

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    const int load_r = tid >> 2;
    const int load_k = tid & 3;
    const int q_t = q_base + (load_r >> 2);
    const int q_h = load_r & 3;
    const bool q_in = (q_t < rows);
    const int k_b = b_base + load_r;
    const bool k_in = (k_b < max_blocks && k_b < nv_max);
    const float* q_ptr = q_in ? (idx_q + (size_t(q_t) * 4u + size_t(q_h)) * 128u) : nullptr;
    const uint8_t* k_blk = k_in ? (idx_pool + size_t(k_b) * kBlkBytes) : nullptr;
    const int q_row_base = ty * 4;

#pragma unroll 1
    for (int k0 = 0; k0 < 128; k0 += 4) {
        sQ[load_r][load_k] = q_in ? q_ptr[k0 + load_k] : 0.0f;
        sK[load_r][load_k] = k_in ? herd::idx_pool_quant::decode_elem(k_blk, k0 + load_k, kFmt) : 0.0f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float q0 = sQ[q_row_base + 0][kk];
            const float q1 = sQ[q_row_base + 1][kk];
            const float q2 = sQ[q_row_base + 2][kk];
            const float q3 = sQ[q_row_base + 3][kk];
            const float k0v = sK[tx +  0][kk];
            const float k1v = sK[tx + 16][kk];
            const float k2v = sK[tx + 32][kk];
            const float k3v = sK[tx + 48][kk];
            a00 = fmaf(q0, k0v, a00); a01 = fmaf(q0, k1v, a01); a02 = fmaf(q0, k2v, a02); a03 = fmaf(q0, k3v, a03);
            a10 = fmaf(q1, k0v, a10); a11 = fmaf(q1, k1v, a11); a12 = fmaf(q1, k2v, a12); a13 = fmaf(q1, k3v, a13);
            a20 = fmaf(q2, k0v, a20); a21 = fmaf(q2, k1v, a21); a22 = fmaf(q2, k2v, a22); a23 = fmaf(q2, k3v, a23);
            a30 = fmaf(q3, k0v, a30); a31 = fmaf(q3, k1v, a31); a32 = fmaf(q3, k2v, a32); a33 = fmaf(q3, k3v, a33);
        }
        if (k0 + 4 < 128) __syncthreads();
    }

    if (t < rows) {
        const long long nv = (pos + t + 1) / idx_block;
        constexpr float inv_sqrt_d = 0.08838834764831845f;
        float* sc_row = score + size_t(t) * size_t(score_stride);
        auto emit = [&](int b, float x0, float x1, float x2, float x3) {
            if (b < max_blocks) {
                const float s0 = x0 > 0.0f ? x0 : 0.0f;
                const float s1 = x1 > 0.0f ? x1 : 0.0f;
                const float s2 = x2 > 0.0f ? x2 : 0.0f;
                const float s3 = x3 > 0.0f ? x3 : 0.0f;
                sc_row[b] = (b < nv) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
            }
        };
        emit(b0, a00, a10, a20, a30);
        emit(b1, a01, a11, a21, a31);
        emit(b2, a02, a12, a22, a32);
        emit(b3, a03, a13, a23, a33);
    }
}

template <int Fmt>
__global__ void __launch_bounds__(256, 4)
q4_qsa_score_sibling_tree_quant_musa_kernel(const float* __restrict__ idx_q,
                                            const uint8_t* __restrict__ idx_pool,
                                            float* __restrict__ score, int score_stride,
                                            int max_blocks, int idx_heads, int idx_dim,
                                            int idx_block, long long base_pos,
                                            const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[8][32]; // 1,024 B
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const int t = int(blockIdx.y);
    const bool in_bounds = (b < max_blocks);

    const long long p_root = at ? at[0] : base_pos;
    const long long nv = (p_root >= 0) ? ((p_root + 1) / idx_block) : 0;
    const bool valid = in_bounds && (b < nv);

    const uint8_t* kb = valid ? (idx_pool + size_t(b) * kBlkBytes) : nullptr;
    const float* qt = idx_q + size_t(t) * size_t(idx_heads) * size_t(idx_dim);
    constexpr float inv_sqrt_d = 0.08838834764831845f;

    const float4 k4 = valid
        ? herd::idx_pool_quant::decode_lane4(kb, lane, kFmt)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        float d = 0.0f;
        if (valid) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + size_t(h) * 128u + size_t(lane) * 4u);
            d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        }
        s_red[warp][lane] = d;
        __syncthreads();
        if (lane == 0 && valid) {
            const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[warp]);
            total += (r > 0.0f ? r : 0.0f);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }
    if (in_bounds && lane == 0) {
        score[size_t(t) * size_t(score_stride) + size_t(b)] = valid ? (total * inv_sqrt_d) : -INFINITY;
    }
}


// ============================================================================
// RC-1 + RC-7: Persistent Grid-Stride 4-Thread-Per-Block QSA Score Kernels (MUSA mp_21)
// - 128 threads = 1 exact MTT S80 hardware warp (warpSize=128), 32 blocks/CTA/iter (4 threads/block)
// - Each thread owns 1 complete 32-element group (1 uint4 = 16 B aligned Q4G32 load, 2 uint4 Q8G16, 8 float4 FP32)
// - Zero local arrays + #pragma unroll 1 on word loop -> low VGPR (~48-64), strictly PRIV=0, high occupancy
// - Factored Q4 dot: fmaf(dot_nibble, s, mn * q_sum) reuses nibble->float 8x across 2 rows x 4 heads
// - Grid capped <= 256 CTAs; reads device at_d once for exact n_blocks (0.00 ms room(n) overscan)
// - 0-shfl, 0-ballot, 0-atomic, 0 LMEM, static SMEM = 2,048 B (<= 3,072 B 4-Cluster cliff)
// ============================================================================
__device__ __forceinline__ void q4_qsa_dot4_h4(
    const float* __restrict__ qt, size_t off,
    float f0, float f1, float f2, float f3,
    float& a0, float& a1, float& a2, float& a3) {
    const float4 q0 = *reinterpret_cast<const float4*>(qt + 0u   + off);
    a0 = fmaf(q0.x, f0, fmaf(q0.y, f1, fmaf(q0.z, f2, fmaf(q0.w, f3, a0))));
    const float4 q1 = *reinterpret_cast<const float4*>(qt + 128u + off);
    a1 = fmaf(q1.x, f0, fmaf(q1.y, f1, fmaf(q1.z, f2, fmaf(q1.w, f3, a1))));
    const float4 q2 = *reinterpret_cast<const float4*>(qt + 256u + off);
    a2 = fmaf(q2.x, f0, fmaf(q2.y, f1, fmaf(q2.z, f2, fmaf(q2.w, f3, a2))));
    const float4 q3 = *reinterpret_cast<const float4*>(qt + 384u + off);
    a3 = fmaf(q3.x, f0, fmaf(q3.y, f1, fmaf(q3.z, f2, fmaf(q3.w, f3, a3))));
}

template <int Fmt, bool TwoRow>
__device__ __forceinline__ void q4_qsa_score_g4_block_dot(
    const uint8_t* __restrict__ blk, int grp,
    const float* __restrict__ qt0, const float* __restrict__ qt1,
    float qs0_0, float qs0_1, float qs0_2, float qs0_3,
    float qs1_0, float qs1_1, float qs1_2, float qs1_3,
    bool v0, bool v1,
    float& d0_0, float& d0_1, float& d0_2, float& d0_3,
    float& d1_0, float& d1_1, float& d1_2, float& d1_3) {
    const int base_d = grp * 32;
    if constexpr (Fmt == 1) {
        // Q4G32 (80 B = 5 x uint4): 1 aligned uint4 load = 32 packed 4-bit nibbles for group grp
        const uint4 pk = *reinterpret_cast<const uint4*>(blk + size_t(grp) * 16u);
        const float s = herd::idx_pool_quant::f16_to_float(reinterpret_cast<const uint16_t*>(blk + 64)[grp]);
        const float mn = herd::idx_pool_quant::f16_to_float(reinterpret_cast<const uint16_t*>(blk + 72)[grp]);
        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
#pragma unroll 1
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t w = (wi == 0) ? pk.x : ((wi == 1) ? pk.y : ((wi == 2) ? pk.z : pk.w));
            const size_t off0 = size_t(base_d + wi * 8);
            {
                const float f0 = float(w & 0xFu);
                const float f1 = float((w >> 4) & 0xFu);
                const float f2 = float((w >> 8) & 0xFu);
                const float f3 = float((w >> 12) & 0xFu);
                if (v0) q4_qsa_dot4_h4(qt0, off0, f0, f1, f2, f3, a0_0, a0_1, a0_2, a0_3);
                if constexpr (TwoRow) {
                    if (v1) q4_qsa_dot4_h4(qt1, off0, f0, f1, f2, f3, a1_0, a1_1, a1_2, a1_3);
                }
            }
            {
                const float f4 = float((w >> 16) & 0xFu);
                const float f5 = float((w >> 20) & 0xFu);
                const float f6 = float((w >> 24) & 0xFu);
                const float f7 = float(w >> 28);
                if (v0) q4_qsa_dot4_h4(qt0, off0 + 4u, f4, f5, f6, f7, a0_0, a0_1, a0_2, a0_3);
                if constexpr (TwoRow) {
                    if (v1) q4_qsa_dot4_h4(qt1, off0 + 4u, f4, f5, f6, f7, a1_0, a1_1, a1_2, a1_3);
                }
            }
        }
        d0_0 = v0 ? fmaf(a0_0, s, mn * qs0_0) : 0.0f;
        d0_1 = v0 ? fmaf(a0_1, s, mn * qs0_1) : 0.0f;
        d0_2 = v0 ? fmaf(a0_2, s, mn * qs0_2) : 0.0f;
        d0_3 = v0 ? fmaf(a0_3, s, mn * qs0_3) : 0.0f;
        if constexpr (TwoRow) {
            d1_0 = v1 ? fmaf(a1_0, s, mn * qs1_0) : 0.0f;
            d1_1 = v1 ? fmaf(a1_1, s, mn * qs1_1) : 0.0f;
            d1_2 = v1 ? fmaf(a1_2, s, mn * qs1_2) : 0.0f;
            d1_3 = v1 ? fmaf(a1_3, s, mn * qs1_3) : 0.0f;
        }
    } else if constexpr (Fmt == 2) {
        // Q8G16 (144 B = 9 x uint4): 2 Q8 groups of 16 int8s = 2 aligned uint4 loads
        d0_0 = d0_1 = d0_2 = d0_3 = 0.0f;
        if constexpr (TwoRow) d1_0 = d1_1 = d1_2 = d1_3 = 0.0f;
#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int g8 = grp * 2 + sub;
            const uint4 pk = *reinterpret_cast<const uint4*>(blk + size_t(g8) * 16u);
            const float s = herd::idx_pool_quant::f16_to_float(reinterpret_cast<const uint16_t*>(blk + 128)[g8]);
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
#pragma unroll 1
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t w = (wi == 0) ? pk.x : ((wi == 1) ? pk.y : ((wi == 2) ? pk.z : pk.w));
                const float f0 = float(static_cast<int8_t>(w & 0xFFu));
                const float f1 = float(static_cast<int8_t>((w >> 8) & 0xFFu));
                const float f2 = float(static_cast<int8_t>((w >> 16) & 0xFFu));
                const float f3 = float(static_cast<int8_t>(w >> 24));
                const size_t off = size_t(g8 * 16 + wi * 4);
                if (v0) q4_qsa_dot4_h4(qt0, off, f0, f1, f2, f3, a0_0, a0_1, a0_2, a0_3);
                if constexpr (TwoRow) {
                    if (v1) q4_qsa_dot4_h4(qt1, off, f0, f1, f2, f3, a1_0, a1_1, a1_2, a1_3);
                }
            }
            if (v0) {
                d0_0 = fmaf(a0_0, s, d0_0); d0_1 = fmaf(a0_1, s, d0_1);
                d0_2 = fmaf(a0_2, s, d0_2); d0_3 = fmaf(a0_3, s, d0_3);
            }
            if constexpr (TwoRow) {
                if (v1) {
                    d1_0 = fmaf(a1_0, s, d1_0); d1_1 = fmaf(a1_1, s, d1_1);
                    d1_2 = fmaf(a1_2, s, d1_2); d1_3 = fmaf(a1_3, s, d1_3);
                }
            }
        }
    } else {
        // FP32 (512 B): 8 aligned float4 loads
        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        const float4* k4p = reinterpret_cast<const float4*>(blk) + grp * 8;
#pragma unroll 1
        for (int vi = 0; vi < 8; ++vi) {
            const float4 k4 = k4p[vi];
            const size_t off = size_t(base_d + vi * 4);
            if (v0) q4_qsa_dot4_h4(qt0, off, k4.x, k4.y, k4.z, k4.w, a0_0, a0_1, a0_2, a0_3);
            if constexpr (TwoRow) {
                if (v1) q4_qsa_dot4_h4(qt1, off, k4.x, k4.y, k4.z, k4.w, a1_0, a1_1, a1_2, a1_3);
            }
        }
        d0_0 = a0_0; d0_1 = a0_1; d0_2 = a0_2; d0_3 = a0_3;
        if constexpr (TwoRow) { d1_0 = a1_0; d1_1 = a1_1; d1_2 = a1_2; d1_3 = a1_3; }
    }
}

__device__ __forceinline__ float q4_qsa_group_qsum(const float* __restrict__ qt_h, int grp) {
    const float4* p = reinterpret_cast<const float4*>(qt_h + size_t(grp) * 32u);
    float s = 0.0f;
#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        const float4 v = p[i];
        s += (v.x + v.y) + (v.z + v.w);
    }
    return s;
}

template <int Fmt, bool TwoRow>
__global__ void __launch_bounds__(128, 8)
q4_qsa_score_persist256_musa_kernel(const float* __restrict__ idx_q,
                                    const uint8_t* __restrict__ idx_pool,
                                    float* __restrict__ score, int score_stride,
                                    int max_blocks, int idx_block, long long pos,
                                    int rows, const long long* __restrict__ at) {
    // 32 blocks x 4 heads x 4 groups = 2,048 B SMEM (<= 3,072 B 4-Cluster cliff!)
    alignas(16) __shared__ float s_red[32][4][4];
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    constexpr float inv_sqrt_d = 0.08838834764831845f;

    const int tid = int(threadIdx.x);
    const int blk_l = tid >> 2; // 0..31 (32 blocks/CTA/iter)
    const int grp = tid & 3;    // 0..3  (4 groups of 32 dims)

    const int t0 = TwoRow ? (int(blockIdx.y) * 2) : int(blockIdx.y);
    const int t1 = t0 + 1;
    const bool has_t1 = TwoRow && (t1 < rows);
    const long long p_base = at ? at[0] : pos;
    long long nv0 = (p_base + t0 + 1) / idx_block;
    if (nv0 < 0) nv0 = 0;
    if (nv0 > max_blocks) nv0 = max_blocks;
    long long nv1 = has_t1 ? ((p_base + t1 + 1) / idx_block) : 0;
    if (nv1 < 0) nv1 = 0;
    if (nv1 > max_blocks) nv1 = max_blocks;
    const int n_blocks = int((nv1 > nv0) ? nv1 : nv0);

    const int cta_start = int(blockIdx.x) * 32;
    if (cta_start >= n_blocks) return;

    const float* qt0 = idx_q + size_t(t0) * 512u;
    const float* qt1 = has_t1 ? (idx_q + size_t(t1) * 512u) : nullptr;

    float qs0_0 = 0.0f, qs0_1 = 0.0f, qs0_2 = 0.0f, qs0_3 = 0.0f;
    float qs1_0 = 0.0f, qs1_1 = 0.0f, qs1_2 = 0.0f, qs1_3 = 0.0f;
    if constexpr (Fmt == 1) {
        qs0_0 = q4_qsa_group_qsum(qt0 + 0u,   grp);
        qs0_1 = q4_qsa_group_qsum(qt0 + 128u, grp);
        qs0_2 = q4_qsa_group_qsum(qt0 + 256u, grp);
        qs0_3 = q4_qsa_group_qsum(qt0 + 384u, grp);
        if constexpr (TwoRow) {
            if (has_t1) {
                qs1_0 = q4_qsa_group_qsum(qt1 + 0u,   grp);
                qs1_1 = q4_qsa_group_qsum(qt1 + 128u, grp);
                qs1_2 = q4_qsa_group_qsum(qt1 + 256u, grp);
                qs1_3 = q4_qsa_group_qsum(qt1 + 384u, grp);
            }
        }
    }

    const int stride_b = int(gridDim.x) * 32;
#pragma unroll 1
    for (int b_cta = cta_start; b_cta < n_blocks; b_cta += stride_b) {
        const int b = b_cta + blk_l;
        const bool v0 = (b < int(nv0));
        const bool v1 = has_t1 && (b < int(nv1));
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        if (v0 || v1) {
            q4_qsa_score_g4_block_dot<Fmt, TwoRow>(
                idx_pool + size_t(b) * kBlkBytes, grp, qt0, qt1,
                qs0_0, qs0_1, qs0_2, qs0_3, qs1_0, qs1_1, qs1_2, qs1_3,
                v0, v1,
                d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }

        s_red[blk_l][0][grp] = d0_0;
        s_red[blk_l][1][grp] = d0_1;
        s_red[blk_l][2][grp] = d0_2;
        s_red[blk_l][3][grp] = d0_3;
        __syncthreads();
        if (grp == 0 && b < n_blocks) {
            float tot = 0.0f;
            if (v0) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float r = (s_red[blk_l][h][0] + s_red[blk_l][h][1]) +
                                    (s_red[blk_l][h][2] + s_red[blk_l][h][3]);
                    tot += (r > 0.0f ? r : 0.0f);
                }
            }
            score[size_t(t0) * size_t(score_stride) + size_t(b)] = v0 ? (tot * inv_sqrt_d) : -INFINITY;
        }
        if constexpr (TwoRow) {
            __syncthreads();
            s_red[blk_l][0][grp] = d1_0;
            s_red[blk_l][1][grp] = d1_1;
            s_red[blk_l][2][grp] = d1_2;
            s_red[blk_l][3][grp] = d1_3;
            __syncthreads();
            if (grp == 0 && has_t1 && b < n_blocks) {
                float tot = 0.0f;
                if (v1) {
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const float r = (s_red[blk_l][h][0] + s_red[blk_l][h][1]) +
                                        (s_red[blk_l][h][2] + s_red[blk_l][h][3]);
                        tot += (r > 0.0f ? r : 0.0f);
                    }
                }
                score[size_t(t1) * size_t(score_stride) + size_t(b)] = v1 ? (tot * inv_sqrt_d) : -INFINITY;
            }
        }
        __syncthreads();
    }
}

template <int Fmt>
__global__ void __launch_bounds__(256, 4)
q4_qsa_score_persist256_gen_musa_kernel(const float* __restrict__ idx_q,
                                        const uint8_t* __restrict__ idx_pool,
                                        float* __restrict__ score, int score_stride,
                                        int max_blocks, int idx_heads, int idx_dim,
                                        int idx_block, long long pos,
                                        const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[8][32]; // 1,024 B (<= 3,072 B cliff)
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);

    const int sw = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int t = int(blockIdx.y);
    const long long p = (at ? at[0] : pos) + t;
    long long nv = (p + 1) / idx_block;
    if (nv < 0) nv = 0;
    if (nv > max_blocks) nv = max_blocks;
    const int n_blocks = int(nv);

    const int cta_start = int(blockIdx.x) * 8;
    if (cta_start >= n_blocks) return;

    const float* qt = idx_q + size_t(t) * size_t(idx_heads) * size_t(idx_dim);
#if defined(__MUSA_ARCH__)
    const float inv_sqrt_d = (idx_dim == 128) ? 0.08838834764831845f : __musa_rsqrt_rn_f(float(idx_dim));
#else
    const float inv_sqrt_d = (idx_dim == 128) ? 0.08838834764831845f : rsqrtf(float(idx_dim));
#endif

    const int stride_b = int(gridDim.x) * 8;
#pragma unroll 1
    for (int b_cta = cta_start; b_cta < n_blocks; b_cta += stride_b) {
        const int b = b_cta + sw;
        const bool valid = (b < n_blocks);
        float total = 0.0f;
        if (idx_dim == 128) {
            const float4 k4 = valid
                ? ((Fmt == 0)
                       ? *reinterpret_cast<const float4*>(idx_pool + size_t(b) * 512u + size_t(lane) * 16u)
                       : herd::idx_pool_quant::decode_lane4(idx_pool + size_t(b) * kBlkBytes, lane, kFmt))
                : float4{0.0f, 0.0f, 0.0f, 0.0f};
            for (int h = 0; h < idx_heads; ++h) {
                float d = 0.0f;
                if (valid) {
                    const float4 q4 = *reinterpret_cast<const float4*>(qt + size_t(h) * 128u + size_t(lane) * 4u);
                    d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                }
                s_red[sw][lane] = d;
                __syncthreads();
                if (lane == 0 && valid) {
                    const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[sw]);
                    total += (r > 0.0f ? r : 0.0f);
                }
                __syncthreads();
            }
        } else {
            const float* kb = valid ? (reinterpret_cast<const float*>(idx_pool) + size_t(b) * size_t(idx_dim)) : nullptr;
            for (int h = 0; h < idx_heads; ++h) {
                float d = 0.0f;
                if (valid) {
                    const float* qh = qt + size_t(h) * size_t(idx_dim);
                    for (int i = lane; i < idx_dim; i += 32) d = fmaf(kb[i], qh[i], d);
                }
                s_red[sw][lane] = d;
                __syncthreads();
                if (lane == 0 && valid) {
                    const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[sw]);
                    total += (r > 0.0f ? r : 0.0f);
                }
                __syncthreads();
            }
        }
        if (valid && lane == 0) {
            score[size_t(t) * size_t(score_stride) + size_t(b)] = total * inv_sqrt_d;
        }
    }
}

template <int Fmt>
__global__ void __launch_bounds__(128, 8)
q4_qsa_score_seqs_musa_kernel(Q4QsaScoreSeqs seqs, int idx_heads, int idx_dim, int idx_block) {
    alignas(16) __shared__ float s_red[32][4][4]; // 2,048 B (<= 3,072 B 4-Cluster cliff!)
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    constexpr float inv_sqrt_d = 0.08838834764831845f;

    const int slot = int(blockIdx.y);
    if (slot >= seqs.n) return;
    const auto& sr = seqs.row[slot];
    if (sr.rows <= 0 || sr.max_blocks <= 0) return;

    const int tid = int(threadIdx.x);
    const int blk_l = tid >> 2;
    const int grp = tid & 3;
    const uint8_t* pool_u8 = reinterpret_cast<const uint8_t*>(sr.idx_pool);
    const long long p_base = sr.at ? sr.at[0] : sr.pos;

    if (idx_dim == 128 && idx_heads == 4) {
        const int cta_start = int(blockIdx.x) * 32;
        const int stride_b = int(gridDim.x) * 32;
#pragma unroll 1
        for (int t0 = 0; t0 < sr.rows; t0 += 2) {
            const int t1 = t0 + 1;
            const bool has_t1 = (t1 < sr.rows);
            long long nv0 = (p_base + t0 + 1) / idx_block;
            if (nv0 < 0) nv0 = 0;
            if (nv0 > sr.max_blocks) nv0 = sr.max_blocks;
            long long nv1 = has_t1 ? ((p_base + t1 + 1) / idx_block) : 0;
            if (nv1 < 0) nv1 = 0;
            if (nv1 > sr.max_blocks) nv1 = sr.max_blocks;
            const int n_blocks = int((nv1 > nv0) ? nv1 : nv0);
            if (cta_start >= n_blocks) continue;

            const float* qt0 = sr.idx_q + size_t(t0) * 512u;
            const float* qt1 = has_t1 ? (sr.idx_q + size_t(t1) * 512u) : nullptr;
            float qs0_0 = 0.0f, qs0_1 = 0.0f, qs0_2 = 0.0f, qs0_3 = 0.0f;
            float qs1_0 = 0.0f, qs1_1 = 0.0f, qs1_2 = 0.0f, qs1_3 = 0.0f;
            if constexpr (Fmt == 1) {
                qs0_0 = q4_qsa_group_qsum(qt0 + 0u,   grp);
                qs0_1 = q4_qsa_group_qsum(qt0 + 128u, grp);
                qs0_2 = q4_qsa_group_qsum(qt0 + 256u, grp);
                qs0_3 = q4_qsa_group_qsum(qt0 + 384u, grp);
                if (has_t1) {
                    qs1_0 = q4_qsa_group_qsum(qt1 + 0u,   grp);
                    qs1_1 = q4_qsa_group_qsum(qt1 + 128u, grp);
                    qs1_2 = q4_qsa_group_qsum(qt1 + 256u, grp);
                    qs1_3 = q4_qsa_group_qsum(qt1 + 384u, grp);
                }
            }

#pragma unroll 1
            for (int b_cta = cta_start; b_cta < n_blocks; b_cta += stride_b) {
                const int b = b_cta + blk_l;
                const bool v0 = (b < int(nv0));
                const bool v1 = has_t1 && (b < int(nv1));
                float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
                float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
                if (v0 || v1) {
                    q4_qsa_score_g4_block_dot<Fmt, true>(
                        pool_u8 + size_t(b) * kBlkBytes, grp, qt0, qt1,
                        qs0_0, qs0_1, qs0_2, qs0_3, qs1_0, qs1_1, qs1_2, qs1_3,
                        v0, v1,
                        d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
                }

                s_red[blk_l][0][grp] = d0_0;
                s_red[blk_l][1][grp] = d0_1;
                s_red[blk_l][2][grp] = d0_2;
                s_red[blk_l][3][grp] = d0_3;
                __syncthreads();
                if (grp == 0 && b < n_blocks) {
                    float tot = 0.0f;
                    if (v0) {
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            const float r = (s_red[blk_l][h][0] + s_red[blk_l][h][1]) +
                                            (s_red[blk_l][h][2] + s_red[blk_l][h][3]);
                            tot += (r > 0.0f ? r : 0.0f);
                        }
                    }
                    sr.score[size_t(t0) * size_t(sr.score_stride) + size_t(b)] = v0 ? (tot * inv_sqrt_d) : -INFINITY;
                }
                __syncthreads();
                if (has_t1) {
                    s_red[blk_l][0][grp] = d1_0;
                    s_red[blk_l][1][grp] = d1_1;
                    s_red[blk_l][2][grp] = d1_2;
                    s_red[blk_l][3][grp] = d1_3;
                    __syncthreads();
                    if (grp == 0 && b < n_blocks) {
                        float tot = 0.0f;
                        if (v1) {
#pragma unroll
                            for (int h = 0; h < 4; ++h) {
                                const float r = (s_red[blk_l][h][0] + s_red[blk_l][h][1]) +
                                                (s_red[blk_l][h][2] + s_red[blk_l][h][3]);
                                tot += (r > 0.0f ? r : 0.0f);
                            }
                        }
                        sr.score[size_t(t1) * size_t(sr.score_stride) + size_t(b)] = v1 ? (tot * inv_sqrt_d) : -INFINITY;
                    }
                    __syncthreads();
                }
            }
        }
        return;
    }

    // General idx_heads / idx_dim fallback (4 sub-warps of 32 lanes = 4 blocks/iter)
    const int sw = tid >> 5;
    const int lane = tid & 31;
    float* s_flat = &s_red[0][0][0];
    const int cta_start = int(blockIdx.x) * 4;
    const int stride_b = int(gridDim.x) * 4;
#if defined(__MUSA_ARCH__)
    const float inv_gen = (idx_dim == 128) ? inv_sqrt_d : __musa_rsqrt_rn_f(float(idx_dim));
#else
    const float inv_gen = (idx_dim == 128) ? inv_sqrt_d : rsqrtf(float(idx_dim));
#endif
    for (int t = 0; t < sr.rows; ++t) {
        long long nv = (p_base + t + 1) / idx_block;
        if (nv < 0) nv = 0;
        if (nv > sr.max_blocks) nv = sr.max_blocks;
        const int n_blocks = int(nv);
        if (cta_start >= n_blocks) continue;
        const float* qt = sr.idx_q + size_t(t) * size_t(idx_heads) * size_t(idx_dim);
        for (int b_cta = cta_start; b_cta < n_blocks; b_cta += stride_b) {
            const int b = b_cta + sw;
            const bool valid = (b < n_blocks);
            float total = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                float d = 0.0f;
                if (valid) {
                    if (idx_dim == 128) {
                        const float4 k4 = (Fmt == 0)
                            ? *reinterpret_cast<const float4*>(pool_u8 + size_t(b) * 512u + size_t(lane) * 16u)
                            : herd::idx_pool_quant::decode_lane4(pool_u8 + size_t(b) * kBlkBytes, lane, kFmt);
                        const float4 q4 = *reinterpret_cast<const float4*>(qt + size_t(h) * 128u + size_t(lane) * 4u);
                        d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    } else {
                        const float* kb = reinterpret_cast<const float*>(pool_u8) + size_t(b) * size_t(idx_dim);
                        const float* qh = qt + size_t(h) * size_t(idx_dim);
                        for (int i = lane; i < idx_dim; i += 32) d = fmaf(kb[i], qh[i], d);
                    }
                }
                s_flat[sw * 32 + lane] = d;
                __syncthreads();
                if (lane == 0 && valid) {
                    const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_flat + sw * 32);
                    total += (r > 0.0f ? r : 0.0f);
                }
                __syncthreads();
            }
            if (valid && lane == 0) {
                sr.score[size_t(t) * size_t(sr.score_stride) + size_t(b)] = total * inv_gen;
            }
        }
    }
}

// ============================================================================
// RC-2: Multi-CTA Zero-Atomic Parallel 7-Bit Radix Top-K (MUSA mp_21)
// - kQsaTopkParts = 64 CTAs/row, blockDim = 128 (1 full S80 warp)
// - Bank-conflict-free zero-atomic SMEM histogram: uint8_t s_hist[128][128] (16,384 B)
//   + uint32_t s_acc[128] (512 B) = 16,896 B (<= 28,672 B)
// - float4 loads, device-side state[row].done early-exit (100% MUSA-Graph safe)
// - Exact 0-ULP match to q4_qsa_topk_wide_musa_kernel on all edge cases
// ============================================================================
constexpr int kQsaTopkParts = 64;
constexpr int kQsaTopkBins = 128;
constexpr int kQsaTopkMaxRows = 32;
constexpr int kQsaTopkMaxDevs = 16;

struct alignas(32) QsaTopkRowState {
    uint32_t prefix;
    int32_t above;
    int32_t done;     // 0=radix active, 1=radix done (run scatter), 2=trivial done (skip scatter)
    int32_t exact_ge;
    int32_t nv;
    int32_t n_tail;
    int32_t n_kv;
    int32_t _pad;
};

struct QsaTopkFlatRow {
    const float* score;
    int32_t* sel_ids;
    int32_t* sel_count;
    const long long* at;
    int64_t pos;
    int row_in_seq;
    int score_stride;
    int sel_cap;
};

struct QsaTopkFlatBatch {
    int n_rows;
    QsaTopkFlatRow row[kQsaTopkMaxRows];
};

struct QsaTopkWs {
    void* base = nullptr;
    uint32_t* hist = nullptr;
    uint32_t* part_gt = nullptr;
    uint32_t* part_eq = nullptr;
    QsaTopkRowState* state = nullptr;
    bool ready = false;
};

static QsaTopkWs g_qsa_topk_ws[kQsaTopkMaxDevs];

static QsaTopkWs* qsa_topk_get_or_alloc_ws(int dev, bool allow_alloc) noexcept {
    if (dev < 0 || dev >= kQsaTopkMaxDevs) return nullptr;
    auto& ws = g_qsa_topk_ws[dev];
    if (ws.ready) return &ws;
    if (!allow_alloc) return nullptr;
    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
#if defined(__HIP_PLATFORM_AMD__)
    if (prev_dev != dev && hipSetDevice(dev) != hipSuccess) return nullptr;
#else
    if (prev_dev != dev && cudaSetDevice(dev) != cudaSuccess) return nullptr;
#endif
    const size_t hist_bytes = size_t(kQsaTopkMaxRows) * size_t(kQsaTopkParts) * size_t(kQsaTopkBins) * sizeof(uint32_t);
    const size_t part_bytes = size_t(kQsaTopkMaxRows) * size_t(kQsaTopkParts) * sizeof(uint32_t);
    const size_t state_bytes = size_t(kQsaTopkMaxRows) * sizeof(QsaTopkRowState);
    const size_t total_bytes = hist_bytes + 2u * part_bytes + state_bytes + 256u;
    void* ptr = nullptr;
    if (hipMalloc(&ptr, total_bytes) == hipSuccess && ptr != nullptr) {
        uint8_t* p = static_cast<uint8_t*>(ptr);
        ws.base = ptr;
        ws.hist = reinterpret_cast<uint32_t*>(p);
        p += hist_bytes;
        ws.part_gt = reinterpret_cast<uint32_t*>(p);
        p += part_bytes;
        ws.part_eq = reinterpret_cast<uint32_t*>(p);
        p += part_bytes;
        ws.state = reinterpret_cast<QsaTopkRowState*>(p);
        ws.ready = true;
    }
#if defined(__HIP_PLATFORM_AMD__)
    if (prev_dev >= 0 && prev_dev != dev) (void)hipSetDevice(prev_dev);
#else
    if (prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);
#endif
    return ws.ready ? &ws : nullptr;
}

template <int Pass, int Shift, int Nbins>
__global__ void __launch_bounds__(128, 2)
q4_qsa_topk_radix_count_musa_kernel(QsaTopkFlatBatch batch, int top_blocks, int idx_block,
                                    uint32_t* __restrict__ hist_all,
                                    const QsaTopkRowState* __restrict__ states) {
    alignas(16) __shared__ uint8_t s_hist[128][128]; // 16,384 B
    alignas(16) __shared__ uint32_t s_acc[128];      //    512 B (total = 16,896 B <= 28,672 B)

    const int part = int(blockIdx.x);
    const int qi = int(blockIdx.y);
    if (qi >= batch.n_rows) return;

    int nv = 0;
    uint32_t prefix = 0u;
    if constexpr (Pass == 0) {
        const auto& fr = batch.row[qi];
        const long long p = (fr.at ? fr.at[0] : fr.pos) + fr.row_in_seq;
        const int n_kv = int(p + 1);
        nv = n_kv / idx_block;
        if (nv < 0) nv = 0;
        if (nv > fr.score_stride) nv = fr.score_stride;
        if (top_blocks <= 0 || nv <= top_blocks) return;
    } else {
        const QsaTopkRowState st = states[qi];
        if (st.done != 0) return;
        nv = st.nv;
        prefix = st.prefix;
    }

    const int tid = int(threadIdx.x);
    {
        uint32_t* h32 = reinterpret_cast<uint32_t*>(s_hist);
        constexpr int kZeroWords = Nbins * 32;
#pragma unroll 8
        for (int i = tid; i < kZeroWords; i += 128) h32[i] = 0u;
    }
    s_acc[tid] = 0u;
    __syncthreads();

    const auto& fr = batch.row[qi];
    const float* sc = fr.score;
    const int chunk = (nv + kQsaTopkParts - 1) / kQsaTopkParts;
    const int begin = part * chunk;
    const int end = (begin + chunk < nv) ? (begin + chunk) : nv;

    constexpr uint32_t bin_mask = uint32_t(Nbins - 1);
    constexpr int kHiShift = (Pass == 0) ? 0 : (Shift + (Pass == 4 ? 4 : 7));
    constexpr uint32_t hi_mask = (Pass == 0) ? 0u : (0xFFFFFFFFu << kHiShift);

    auto flush_smem = [&]() {
        __syncthreads();
        if (tid < Nbins) {
            const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(s_hist[tid]);
            uint32_t sum = s_acc[tid];
#pragma unroll 8
            for (int w = 0; w < 32; ++w) {
                const uint32_t v = row_u32[w];
                sum += (v & 0xFFu) + ((v >> 8) & 0xFFu) + ((v >> 16) & 0xFFu) + (v >> 24);
            }
            s_acc[tid] = sum;
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_hist[tid]);
#pragma unroll 8
            for (int w = 0; w < 32; ++w) dst_u32[w] = 0u;
        }
        __syncthreads();
    };

    auto tally = [&](float val) {
        const uint32_t k = q4_qsa_order_key_musa(val);
        if constexpr (Pass == 0) {
            const uint32_t bin = (k >> Shift) & bin_mask;
            s_hist[bin][tid] = uint8_t(s_hist[bin][tid] + 1u);
        } else {
            if ((k & hi_mask) == prefix) {
                const uint32_t bin = (k >> Shift) & bin_mask;
                s_hist[bin][tid] = uint8_t(s_hist[bin][tid] + 1u);
            }
        }
    };

    if (begin < end) {
        // Align to 16-byte float4 boundary when sc is 16-byte aligned.
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u);
        int b4_start = aligned16 ? ((begin + 3) & ~3) : end;
        if (b4_start > end) b4_start = end;
        const int b4_end = aligned16 ? (end & ~3) : b4_start;

        int local_cnt = 0;
        // Scalar head [begin, b4_start) — uniform loop with flush_smem so unaligned sc never overflows uint8_t s_hist
#pragma unroll 1
        for (int b_base = begin; b_base < b4_start; b_base += 128) {
            const int b = b_base + tid;
            if (b < b4_start) tally(sc[b]);
            local_cnt += 1;
            if (local_cnt >= 252) {
                flush_smem();
                local_cnt = 0;
            }
        }

        // Vectorized float4 interior [b4_start, b4_end)
        const int n_vec4 = (b4_end > b4_start) ? ((b4_end - b4_start) >> 2) : 0;
        const float4* sc4 = reinterpret_cast<const float4*>(sc + b4_start);
#pragma unroll 1
        for (int v_base = 0; v_base < n_vec4; v_base += 128) {
            const int vi = v_base + tid;
            if (vi < n_vec4) {
                const float4 fv = sc4[vi];
                tally(fv.x);
                tally(fv.y);
                tally(fv.z);
                tally(fv.w);
            }
            local_cnt += 4;
            if (local_cnt >= 252) {
                flush_smem();
                local_cnt = 0;
            }
        }

        // Scalar tail [b4_end, end) (<= 3 elements)
        for (int b = b4_end + tid; b < end; b += 128) {
            tally(sc[b]);
        }
    }

    __syncthreads();
    if (tid < Nbins) {
        const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(s_hist[tid]);
        uint32_t sum = s_acc[tid];
#pragma unroll 8
        for (int w = 0; w < 32; ++w) {
            const uint32_t v = row_u32[w];
            sum += (v & 0xFFu) + ((v >> 8) & 0xFFu) + ((v >> 16) & 0xFFu) + (v >> 24);
        }
        hist_all[(size_t(qi) * size_t(kQsaTopkParts) + size_t(part)) * size_t(kQsaTopkBins) + size_t(tid)] = sum;
    }
}

template <int Pass, int Shift, int Nbins>
__global__ void __launch_bounds__(128, 4)
q4_qsa_topk_radix_prefix_musa_kernel(QsaTopkFlatBatch batch, int top_blocks, int idx_block,
                                     const uint32_t* __restrict__ hist_all,
                                     QsaTopkRowState* __restrict__ states) {
    alignas(16) __shared__ uint32_t s_bin[128]; // 512 B

    const int qi = int(blockIdx.x);
    if (qi >= batch.n_rows) return;
    const int tid = int(threadIdx.x);
    const auto& fr = batch.row[qi];

    if constexpr (Pass == 0) {
        const long long p = (fr.at ? fr.at[0] : fr.pos) + fr.row_in_seq;
        const int n_kv = int(p + 1);
        int nv = n_kv / idx_block;
        if (nv < 0) nv = 0;
        if (nv > fr.score_stride) nv = fr.score_stride;
        const int n_tail = (n_kv > nv * idx_block) ? (n_kv - nv * idx_block) : 0;
        if (top_blocks <= 0) {
            const int emit_tail = (n_tail < fr.sel_cap) ? n_tail : fr.sel_cap;
            for (int idx = tid; idx < emit_tail; idx += 128) {
                fr.sel_ids[idx] = nv * idx_block + idx;
            }
            if (tid == 0) {
                fr.sel_count[0] = emit_tail;
                states[qi] = QsaTopkRowState{0u, 0, 2, 0, nv, n_tail, n_kv, 0};
            }
            return;
        }
        if (nv <= top_blocks) {
            const int emit_kv = (n_kv < fr.sel_cap) ? n_kv : fr.sel_cap;
            for (int j = tid; j < emit_kv; j += 128) {
                fr.sel_ids[j] = j;
            }
            if (tid == 0) {
                fr.sel_count[0] = emit_kv;
                states[qi] = QsaTopkRowState{0u, 0, 2, 0, nv, n_tail, n_kv, 0};
            }
            return;
        }
        if (tid == 0) {
            states[qi] = QsaTopkRowState{0u, 0, 0, 0, nv, n_tail, n_kv, 0};
        }
        __syncthreads();
    } else {
        if (states[qi].done != 0) return;
    }

    if (tid < Nbins) {
        uint32_t sum = 0u;
        const size_t row_base = size_t(qi) * size_t(kQsaTopkParts) * size_t(kQsaTopkBins) + size_t(tid);
#pragma unroll 4
        for (int part = 0; part < kQsaTopkParts; ++part) {
            sum += hist_all[row_base + size_t(part) * size_t(kQsaTopkBins)];
        }
        s_bin[tid] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        QsaTopkRowState st = states[qi];
        int cum = st.above;
        int d = Nbins - 1;
        for (; d > 0; --d) {
            if (cum + int(s_bin[d]) >= top_blocks) break;
            cum += int(s_bin[d]);
        }
        const uint32_t next_prefix = st.prefix | (uint32_t(d) << Shift);
        if (cum + int(s_bin[d]) == top_blocks) {
            st.prefix = next_prefix;
            st.above = top_blocks;
            st.exact_ge = 1;
            st.done = 1;
        } else {
            st.prefix = next_prefix;
            st.above = cum;
            st.exact_ge = 0;
            st.done = (Shift == 0) ? 1 : 0;
        }
        states[qi] = st;
    }
}

__global__ void __launch_bounds__(128, 4)
q4_qsa_topk_radix_scatter_count_musa_kernel(QsaTopkFlatBatch batch,
                                            const QsaTopkRowState* __restrict__ states,
                                            uint32_t* __restrict__ part_gt,
                                            uint32_t* __restrict__ part_eq) {
    alignas(16) __shared__ uint32_t s_gt[128]; // 512 B
    alignas(16) __shared__ uint32_t s_eq[128]; // 512 B (total = 1,024 B)

    const int part = int(blockIdx.x);
    const int qi = int(blockIdx.y);
    if (qi >= batch.n_rows) return;
    const QsaTopkRowState st = states[qi];
    if (st.done == 2) return;

    const int tid = int(threadIdx.x);
    const int nv = st.nv;
    const uint32_t thr = st.prefix;
    const bool exact_ge = (st.exact_ge != 0);

    const float* sc = batch.row[qi].score;
    const int chunk = (nv + kQsaTopkParts - 1) / kQsaTopkParts;
    const int begin = part * chunk;
    const int end = (begin + chunk < nv) ? (begin + chunk) : nv;

    uint32_t gt = 0u, eq = 0u;
    auto check_val = [&](float val) {
        const uint32_t k = q4_qsa_order_key_musa(val);
        if (exact_ge) {
            if (k >= thr) ++gt;
        } else {
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
    };

    if (begin < end) {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u);
        int b4_start = aligned16 ? ((begin + 3) & ~3) : end;
        if (b4_start > end) b4_start = end;
        const int b4_end = aligned16 ? (end & ~3) : b4_start;
        for (int b = begin + tid; b < b4_start; b += 128) check_val(sc[b]);
        const int n_vec4 = (b4_end > b4_start) ? ((b4_end - b4_start) >> 2) : 0;
        const float4* sc4 = reinterpret_cast<const float4*>(sc + b4_start);
        for (int vi = tid; vi < n_vec4; vi += 128) {
            const float4 fv = sc4[vi];
            check_val(fv.x);
            check_val(fv.y);
            check_val(fv.z);
            check_val(fv.w);
        }
        for (int b = b4_end + tid; b < end; b += 128) check_val(sc[b]);
    }

    s_gt[tid] = gt;
    s_eq[tid] = eq;
    __syncthreads();

    if (tid == 0) {
        uint32_t tot_gt = 0u, tot_eq = 0u;
#pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            tot_gt += s_gt[i];
            tot_eq += s_eq[i];
        }
        const size_t idx = size_t(qi) * size_t(kQsaTopkParts) + size_t(part);
        part_gt[idx] = tot_gt;
        part_eq[idx] = tot_eq;
    }
}

__global__ void __launch_bounds__(128, 4)
q4_qsa_topk_radix_scatter_emit_musa_kernel(QsaTopkFlatBatch batch, int top_blocks, int idx_block,
                                           const QsaTopkRowState* __restrict__ states,
                                           const uint32_t* __restrict__ part_gt,
                                           const uint32_t* __restrict__ part_eq) {
    alignas(16) __shared__ uint32_t s_flags[128]; // 512 B
    alignas(16) __shared__ uint32_t s_wsum[8];    //  32 B
    alignas(16) __shared__ int32_t s_meta[4];     //  16 B (total = 560 B)

    const int part = int(blockIdx.x);
    const int qi = int(blockIdx.y);
    if (qi >= batch.n_rows) return;
    const QsaTopkRowState st = states[qi];
    if (st.done == 2) return;

    const int tid = int(threadIdx.x);
    const auto& fr = batch.row[qi];
    int32_t* out = fr.sel_ids;
    const int sel_cap = fr.sel_cap;
    const int nv = st.nv;
    const int n_tail = st.n_tail;
    const uint32_t thr = st.prefix;
    const bool exact_ge = (st.exact_ge != 0);
    const int total_rem_eq = exact_ge ? 0 : (top_blocks - st.above);

    if (tid == 0) {
        const size_t row_off = size_t(qi) * size_t(kQsaTopkParts);
        int base_gt = 0, base_eq = 0;
        for (int p = 0; p < part; ++p) {
            base_gt += int(part_gt[row_off + size_t(p)]);
            base_eq += int(part_eq[row_off + size_t(p)]);
        }
        const int my_gt = int(part_gt[row_off + size_t(part)]);
        const int my_eq = int(part_eq[row_off + size_t(part)]);
        const int eq_before = (base_eq < total_rem_eq) ? base_eq : total_rem_eq;
        const int rem_eq = total_rem_eq - eq_before;
        const int my_take_eq = (my_eq < rem_eq) ? my_eq : rem_eq;
        s_meta[0] = base_gt + eq_before; // out_blk_start
        s_meta[1] = rem_eq;
        s_meta[2] = my_gt + my_take_eq;
    }
    __syncthreads();

    int out_blk_start = s_meta[0];
    int rem_eq = s_meta[1];
    const int my_total_take = s_meta[2];

    if (my_total_take > 0) {
        const float* sc = fr.score;
        const int chunk = (nv + kQsaTopkParts - 1) / kQsaTopkParts;
        const int begin = part * chunk;
        const int end = (begin + chunk < nv) ? (begin + chunk) : nv;
        const int sw = tid >> 5;
        const int lane = tid & 31;

#pragma unroll 1
        for (int c_base = begin; c_base < end; c_base += 128) {
            const int b = c_base + tid;
            uint32_t g = 0u, e = 0u;
            if (b < end) {
                const uint32_t k = q4_qsa_order_key_musa(sc[b]);
                const bool is_gt = exact_ge ? (k >= thr) : (k > thr);
                const bool is_eq = (!exact_ge) && (k == thr);
                g = is_gt ? 1u : 0u;
                e = (is_eq && rem_eq > 0) ? 1u : 0u;
            }
            s_flags[tid] = (g << 16) | e;
            __syncthreads();

            if (lane == 0) {
                uint32_t acc = 0u;
                const int base_i = sw << 5;
#pragma unroll 1
                for (int i = 0; i < 32; ++i) {
                    const uint32_t v = s_flags[base_i + i];
                    s_flags[base_i + i] = acc;
                    acc += v;
                }
                s_wsum[sw] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t v = s_wsum[w];
                    s_wsum[w] = acc;
                    acc += v;
                }
                s_wsum[4] = acc;
            }
            __syncthreads();

            const uint32_t pref = s_flags[tid] + s_wsum[sw];
            const int gt_off = int(pref >> 16);
            const int eq_off = int(pref & 0xFFFFu);
            const bool take = (g != 0u) || (e != 0u && eq_off < rem_eq);
            if (take) {
                const int take_off = gt_off + ((eq_off < rem_eq) ? eq_off : rem_eq);
                const int blk_slot = out_blk_start + take_off;
                const int cell_base = b * idx_block;
                const int out_base = blk_slot * idx_block;
                for (int c = 0; c < idx_block; ++c) {
                    if (out_base + c < sel_cap) out[out_base + c] = cell_base + c;
                }
            }
            const uint32_t tile_tot = s_wsum[4];
            const int tile_gt = int(tile_tot >> 16);
            const int tile_eq = int(tile_tot & 0xFFFFu);
            const int eq_used = (tile_eq < rem_eq) ? tile_eq : rem_eq;
            out_blk_start += tile_gt + eq_used;
            rem_eq -= eq_used;
            __syncthreads();
        }
    }

    if (part == kQsaTopkParts - 1) {
        const int base_sel = top_blocks * idx_block;
        for (int c = tid; c < n_tail; c += 128) {
            if (base_sel + c < sel_cap) {
                out[base_sel + c] = nv * idx_block + c;
            }
        }
        if (tid == 0) {
            const int tot = base_sel + n_tail;
            fr.sel_count[0] = (tot < sel_cap) ? tot : sel_cap;
        }
    }
}

static bool q4_qsa_topk_radix_launch_musa(const QsaTopkFlatBatch& batch,
                                          dim3 g_cnt, int top_blocks, int idx_block,
                                          hipStream_t st) {
    if (batch.n_rows <= 0) return true;
    int dev = 0;
    (void)hipGetDevice(&dev);
#if defined(__HIP_PLATFORM_AMD__)
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    const bool capturing = (hipStreamIsCapturing(st, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone);
#else
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
#endif
    QsaTopkWs* ws = qsa_topk_get_or_alloc_ws(dev, /*allow_alloc=*/!capturing);
    if (!ws) return false;

    const dim3 g_pfx(unsigned(batch.n_rows));
    const dim3 b128(128u);

    hipLaunchKernelGGL((q4_qsa_topk_radix_count_musa_kernel<0, 25, 128>),  g_cnt, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);
    hipLaunchKernelGGL((q4_qsa_topk_radix_prefix_musa_kernel<0, 25, 128>), g_pfx, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);

    hipLaunchKernelGGL((q4_qsa_topk_radix_count_musa_kernel<1, 18, 128>),  g_cnt, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);
    hipLaunchKernelGGL((q4_qsa_topk_radix_prefix_musa_kernel<1, 18, 128>), g_pfx, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);

    hipLaunchKernelGGL((q4_qsa_topk_radix_count_musa_kernel<2, 11, 128>),  g_cnt, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);
    hipLaunchKernelGGL((q4_qsa_topk_radix_prefix_musa_kernel<2, 11, 128>), g_pfx, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);

    hipLaunchKernelGGL((q4_qsa_topk_radix_count_musa_kernel<3,  4, 128>),  g_cnt, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);
    hipLaunchKernelGGL((q4_qsa_topk_radix_prefix_musa_kernel<3,  4, 128>), g_pfx, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);

    hipLaunchKernelGGL((q4_qsa_topk_radix_count_musa_kernel<4,  0,  16>),  g_cnt, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);
    hipLaunchKernelGGL((q4_qsa_topk_radix_prefix_musa_kernel<4,  0,  16>), g_pfx, b128, 0, st, batch, top_blocks, idx_block, ws->hist, ws->state);

    hipLaunchKernelGGL(q4_qsa_topk_radix_scatter_count_musa_kernel, g_cnt, b128, 0, st, batch, ws->state, ws->part_gt, ws->part_eq);
    hipLaunchKernelGGL(q4_qsa_topk_radix_scatter_emit_musa_kernel,  g_cnt, b128, 0, st, batch, top_blocks, idx_block, ws->state, ws->part_gt, ws->part_eq);
    return true;
}

void prewarm_qsa_topk_ws(int dev) noexcept {
    (void)qsa_topk_get_or_alloc_ws(dev, /*allow_alloc=*/true);
}

void q4_qsa_score_musa(const float* idx_q, const float* idx_pool,
                       float* score, int score_stride, int max_blocks,
                       int idx_heads, int idx_dim, int idx_block,
                       int64_t pos, int rows, const long long* at, void* stream,
                       int idx_pool_fmt) {
    if (rows <= 0 || max_blocks <= 0) return;
    if (!idx_q || !idx_pool || !score || score_stride < max_blocks ||
        idx_heads <= 0 || idx_dim <= 0 || idx_block <= 0) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_score_musa arguments\n");
        std::abort();
    }
    const auto st = reinterpret_cast<hipStream_t>(stream);
    const auto* pool_u8 = reinterpret_cast<const uint8_t*>(idx_pool);
    const unsigned gx_needed_g4 = unsigned((max_blocks + 31) / 32);
    const unsigned gx_g4 = (gx_needed_g4 < 256u) ? gx_needed_g4 : 256u;
    const unsigned gx_needed = unsigned((max_blocks + 7) / 8);
    const unsigned gx = (gx_needed < 256u) ? gx_needed : 256u;

    auto launch_fmt = [&](auto tag_fmt) {
        constexpr int kF = decltype(tag_fmt)::value;
        if (!at && rows >= 4 && idx_dim == 128 && idx_heads == 4) {
            const unsigned gx_t = unsigned((max_blocks + 63) / 64);
            const unsigned gy_t = unsigned((rows + 15) / 16);
            if constexpr (kF == 0) {
                hipLaunchKernelGGL(q4_qsa_prefill_tiled_score_musa_kernel,
                                   dim3(gx_t, gy_t), dim3(256), 0, st,
                                   idx_q, idx_pool, score, score_stride, max_blocks,
                                   idx_block, static_cast<long long>(pos), rows);
            } else {
                hipLaunchKernelGGL((q4_qsa_prefill_tiled_score_quant_musa_kernel<kF>),
                                   dim3(gx_t, gy_t), dim3(256), 0, st,
                                   idx_q, pool_u8, score, score_stride, max_blocks,
                                   idx_block, static_cast<long long>(pos), rows);
            }
        } else if (rows >= 2 && idx_dim == 128 && idx_heads == 4) {
            const unsigned gy = unsigned((rows + 1) / 2);
            hipLaunchKernelGGL((q4_qsa_score_persist256_musa_kernel<kF, true>),
                               dim3(gx_g4, gy), dim3(128), 0, st,
                               idx_q, pool_u8, score, score_stride, max_blocks,
                               idx_block, static_cast<long long>(pos), rows, at);
        } else if (idx_dim == 128 && idx_heads == 4) {
            hipLaunchKernelGGL((q4_qsa_score_persist256_musa_kernel<kF, false>),
                               dim3(gx_g4, unsigned(rows)), dim3(128), 0, st,
                               idx_q, pool_u8, score, score_stride, max_blocks,
                               idx_block, static_cast<long long>(pos), rows, at);
        } else {
            hipLaunchKernelGGL((q4_qsa_score_persist256_gen_musa_kernel<kF>),
                               dim3(gx, unsigned(rows)), dim3(256), 0, st,
                               idx_q, pool_u8, score, score_stride, max_blocks,
                               idx_heads, idx_dim, idx_block, static_cast<long long>(pos), at);
        }
    };

    if (idx_pool_fmt == 1 && idx_dim == 128) launch_fmt(std::integral_constant<int, 1>{});
    else if (idx_pool_fmt == 2 && idx_dim == 128) launch_fmt(std::integral_constant<int, 2>{});
    else launch_fmt(std::integral_constant<int, 0>{});
    check_launch();
}

void q4_qsa_score_seqs_musa(const Q4QsaScoreSeqs& seqs,
                            int idx_heads, int idx_dim, int idx_block,
                            int idx_pool_fmt, void* stream) {
    if (seqs.n <= 0) return;
    if (seqs.n > Q4QsaScoreSeqs::kMax || idx_heads <= 0 || idx_dim <= 0 || idx_block <= 0) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_score_seqs_musa arguments\n");
        std::abort();
    }
    unsigned max_needed = 1u;
    const int b_per_cta = (idx_dim == 128 && idx_heads == 4) ? 32 : 4;
    for (int s = 0; s < seqs.n; ++s) {
        const unsigned need = unsigned((seqs.row[s].max_blocks + b_per_cta - 1) / b_per_cta);
        if (need > max_needed) max_needed = need;
    }
    const unsigned gx = (max_needed < 128u) ? max_needed : 128u;
    const auto st = reinterpret_cast<hipStream_t>(stream);
    if (idx_pool_fmt == 1 && idx_dim == 128) {
        hipLaunchKernelGGL((q4_qsa_score_seqs_musa_kernel<1>),
                           dim3(gx, unsigned(seqs.n)), dim3(128), 0, st,
                           seqs, idx_heads, idx_dim, idx_block);
    } else if (idx_pool_fmt == 2 && idx_dim == 128) {
        hipLaunchKernelGGL((q4_qsa_score_seqs_musa_kernel<2>),
                           dim3(gx, unsigned(seqs.n)), dim3(128), 0, st,
                           seqs, idx_heads, idx_dim, idx_block);
    } else {
        hipLaunchKernelGGL((q4_qsa_score_seqs_musa_kernel<0>),
                           dim3(gx, unsigned(seqs.n)), dim3(128), 0, st,
                           seqs, idx_heads, idx_dim, idx_block);
    }
    check_launch();
}

void q4_qsa_topk_musa(const float* score, int score_stride,
                      int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                      int top_blocks, int idx_block,
                      int64_t pos, int rows, const long long* at, void* stream) {
    if (rows <= 0) return;
    if (!score || !sel_ids || !sel_count || score_stride <= 0 || sel_cap <= 0 || idx_block <= 0) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_topk_musa arguments\n");
        std::abort();
    }
    const auto st = reinterpret_cast<hipStream_t>(stream);
    if (score_stride > 1024 && rows <= kQsaTopkMaxRows) {
        // Decode / speculative verify (rows <= 16): multi-CTA parallel radix top-k saturates all 32 S80 MPs.
        QsaTopkFlatBatch batch{};
        batch.n_rows = rows;
        for (int i = 0; i < rows; ++i) {
            batch.row[i] = QsaTopkFlatRow{
                score + size_t(i) * size_t(score_stride),
                sel_ids + size_t(i) * size_t(sel_cap),
                sel_count + i,
                at,
                pos,
                i,
                score_stride,
                sel_cap,
            };
        }
        const unsigned parts_u = unsigned(kQsaTopkParts);
        const unsigned chunk_u = unsigned(rows);
        if (!q4_qsa_topk_radix_launch_musa(batch, dim3(parts_u, chunk_u), top_blocks, idx_block, st)) {
            hipLaunchKernelGGL(q4_qsa_topk_wide_musa_kernel,
                               dim3(unsigned(rows)), dim3(256), 0, st,
                               score, score_stride, sel_ids, sel_cap, sel_count,
                               top_blocks, idx_block, static_cast<long long>(pos), at);
        }
    } else if (score_stride > 1024) {
        // Prefill (rows > 16, e.g. 128..512): 1 CTA/row already fills all 32 MPs in one single launch (2,336 B SMEM).
        hipLaunchKernelGGL(q4_qsa_topk_wide_musa_kernel,
                           dim3(unsigned(rows)), dim3(256), 0, st,
                           score, score_stride, sel_ids, sel_cap, sel_count,
                           top_blocks, idx_block, static_cast<long long>(pos), at);
    } else {
        hipLaunchKernelGGL(q4_qsa_topk_musa_kernel,
                           dim3(unsigned(rows)), dim3(256), 0, st,
                           score, score_stride, sel_ids, sel_cap, sel_count,
                           top_blocks, idx_block, static_cast<long long>(pos), at);
    }
    check_launch();
}

void q4_qsa_topk_seqs_musa(const Q4QsaTopkSeqs& seqs,
                           int top_blocks, int idx_block, void* stream) {
    if (seqs.n <= 0) return;
    if (seqs.n > Q4QsaTopkSeqs::kMax || idx_block <= 0) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_topk_seqs_musa arguments\n");
        std::abort();
    }
    const auto st = reinterpret_cast<hipStream_t>(stream);
    QsaTopkFlatBatch batch{};
    auto flush_batch = [&]() {
        if (batch.n_rows <= 0) return;
        if (!q4_qsa_topk_radix_launch_musa(batch, dim3(unsigned(kQsaTopkParts), unsigned(batch.n_rows)), top_blocks, idx_block, st)) {
            for (int i = 0; i < batch.n_rows; ++i) {
                const auto& fr = batch.row[i];
                q4_qsa_topk_musa(fr.score, fr.score_stride, fr.sel_ids, fr.sel_cap, fr.sel_count,
                                 top_blocks, idx_block, fr.pos + fr.row_in_seq, 1,
                                 fr.at ? (fr.at + 2 * fr.row_in_seq) : nullptr, stream);
            }
        }
        batch.n_rows = 0;
    };
    for (int s = 0; s < seqs.n; ++s) {
        const auto& sr = seqs.row[s];
        for (int r = 0; r < sr.rows; ++r) {
            if (batch.n_rows == kQsaTopkMaxRows) flush_batch();
            batch.row[batch.n_rows++] = QsaTopkFlatRow{
                sr.score + size_t(r) * size_t(sr.score_stride),
                sr.sel_ids + size_t(r) * size_t(sr.sel_cap),
                sr.sel_count + r,
                sr.at,
                sr.pos,
                r,
                sr.score_stride,
                sr.sel_cap,
            };
        }
    }
    flush_batch();
    check_launch();
}

// Wave X138 (Campaign 3): Standalone O-24 0-shfl/0-ballot/0-atomic sparse QSA sibling-tree scorer.
// Every row t in [0, rows) scores strictly against root pooled blocks [0, nv_root), where
// nv_root = (p_root + 1) / idx_block, never reading unpooled/stale idx_pool[nv_root].
__global__ void __launch_bounds__(256, 4)
q4_qsa_score_sibling_tree_musa_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                                      float* __restrict__ score, int score_stride, int max_blocks,
                                      int idx_heads, int idx_dim, int idx_block, long long base_pos,
                                      const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[8][32]; // 1,024 B (<= 3,072 B 4-Cluster cliff)
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const int t = int(blockIdx.y);
    const bool in_bounds = (b < max_blocks);

    const long long p_root = at ? at[0] : base_pos;
    const long long nv = (p_root >= 0) ? ((p_root + 1) / idx_block) : 0;
    const bool valid = in_bounds && (b < nv);

    const float* kb = valid ? (idx_pool + size_t(b) * size_t(idx_dim)) : nullptr;
    const float* qt = idx_q + size_t(t) * size_t(idx_heads) * size_t(idx_dim);
#if defined(__MUSA_ARCH__)
    const float inv_sqrt_d = (idx_dim == 128) ? 0.08838834764831845f : __musa_rsqrt_rn_f(float(idx_dim));
#else
    const float inv_sqrt_d = (idx_dim == 128) ? 0.08838834764831845f : rsqrtf(float(idx_dim));
#endif

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = valid
            ? *reinterpret_cast<const float4*>(kb + size_t(lane) * 4u)
            : float4{0.0f, 0.0f, 0.0f, 0.0f};
        for (int h = 0; h < idx_heads; ++h) {
            float d = 0.0f;
            if (valid) {
                const float4 q4 = *reinterpret_cast<const float4*>(qt + size_t(h) * 128u + size_t(lane) * 4u);
                d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            s_red[warp][lane] = d;
            __syncthreads();
            if (lane == 0 && valid) {
                const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[warp]);
                total += (r > 0.0f ? r : 0.0f);
            }
            if (h + 1 < idx_heads) __syncthreads();
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            float d = 0.0f;
            if (valid) {
                const float* qh = qt + size_t(h) * size_t(idx_dim);
                for (int i = lane; i < idx_dim; i += 32) d = fmaf(kb[i], qh[i], d);
            }
            s_red[warp][lane] = d;
            __syncthreads();
            if (lane == 0 && valid) {
                const float r = herd::musa_reduce::reduce32_sum_aligned_f4(s_red[warp]);
                total += (r > 0.0f ? r : 0.0f);
            }
            if (h + 1 < idx_heads) __syncthreads();
        }
    }
    if (in_bounds && lane == 0) {
        score[size_t(t) * size_t(score_stride) + size_t(b)] = valid ? (total * inv_sqrt_d) : -INFINITY;
    }
}

// Wave X138 (Campaign 3): Standalone O-24 0-atomic/0-shfl/0-ballot SWAR radix top-k for sibling-tree.
// Row qi == 0 selects top_blocks from [0, nv_root) + root tail [nv_root * idx_block .. p_root].
// Row qi >= 1 selects top_blocks from [0, nv_root) + root tail + ONLY self_slot = p_root + qi
// (strictly excluding sibling physical slots p_root + 1 .. p_root + qi - 1 and > p_root + qi).
__global__ void __launch_bounds__(256, 4)
q4_qsa_topk_sibling_tree_musa_kernel(const float* __restrict__ score, int score_stride,
                                     int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                                     int top_blocks, int idx_block, long long base_pos,
                                     const long long* __restrict__ at) {
    __shared__ union {
        struct {
            alignas(16) uint32_t lo[256];
            alignas(16) uint32_t hi[256];
        } h;
        struct {
            alignas(16) int a[256];
            alignas(16) int b[256];
        } scan;
        int32_t sel_b[512];
    } sm;
    __shared__ union {
        alignas(16) uint32_t blk[32];
        struct {
            int wsum_a[8];
            int wsum_b[8];
        } ps;
    } aux;
    __shared__ int s_hist[16];
    __shared__ int s_digit;
    __shared__ int s_above;
    __shared__ int s_done;

    const int qi = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const long long p_root = at ? at[0] : base_pos;
    const int n_kv_root = (p_root >= 0) ? int(p_root + 1) : 0;
    const int nv = n_kv_root / idx_block;
    const int n_tail = n_kv_root - nv * idx_block;
    const bool has_self = (qi > 0);
    const int32_t self_slot = int32_t(p_root + static_cast<long long>(qi));
    int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);

    if (top_blocks <= 0) {
        for (int idx = tid; idx < n_tail; idx += 256) {
            if (idx < sel_cap) out[idx] = nv * idx_block + idx;
        }
        if (has_self && tid == 0 && n_tail < sel_cap) {
            out[n_tail] = self_slot;
        }
        if (tid == 0) {
            const int cnt = n_tail + (has_self ? 1 : 0);
            sel_count[qi] = (cnt < sel_cap) ? cnt : sel_cap;
        }
        return;
    }
    if (nv <= top_blocks) {
        for (int j = tid; j < n_kv_root; j += 256) {
            if (j < sel_cap) out[j] = j;
        }
        if (has_self && tid == 0 && n_kv_root < sel_cap) {
            out[n_kv_root] = self_slot;
        }
        if (tid == 0) {
            const int cnt = n_kv_root + (has_self ? 1 : 0);
            sel_count[qi] = (cnt < sel_cap) ? cnt : sel_cap;
        }
        return;
    }

    const float* sc = score + size_t(qi) * size_t(score_stride);
    const int per = (nv + 255) / 256;
    const int b0 = tid * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;
    const int cnt_local = (b1 > b0) ? (b1 - b0) : 0;

    const bool cached = (per <= 4);
    uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
    if (cached) {
        if (cnt_local > 0) k0 = q4_qsa_order_key_musa(sc[b0 + 0]);
        if (cnt_local > 1) k1 = q4_qsa_order_key_musa(sc[b0 + 1]);
        if (cnt_local > 2) k2 = q4_qsa_order_key_musa(sc[b0 + 2]);
        if (cnt_local > 3) k3 = q4_qsa_order_key_musa(sc[b0 + 3]);
    }
    auto get_key = [&](int j) -> uint32_t {
        if (cached) {
            if (j == 0) return k0;
            if (j == 1) return k1;
            if (j == 2) return k2;
            return k3;
        }
        return q4_qsa_order_key_musa(sc[b0 + j]);
    };

    uint32_t prefix = 0u;
    int above = 0;
#pragma unroll 1
    for (int shift = 28; shift >= 0; shift -= 4) {
        const uint32_t hi_mask = (shift == 28) ? 0u : (0xffffffffu << (shift + 4));
        const uint32_t pref_hi = prefix & hi_mask;
#pragma unroll 1
        for (int j0 = 0; j0 < per; j0 += 7) {
            uint32_t h_lo = 0u;
            uint32_t h_hi = 0u;
            const int j_end = (j0 + 7 < per) ? (j0 + 7) : per;
#pragma unroll 1
            for (int j = j0; j < j_end; ++j) {
                if (j < cnt_local) {
                    const uint32_t k = get_key(j);
                    if ((k & hi_mask) == pref_hi) {
                        const uint32_t d = (k >> shift) & 15u;
                        if (d < 8u) h_lo += 1u << (d << 2);
                        else        h_hi += 1u << ((d - 8u) << 2);
                    }
                }
            }
            sm.h.lo[tid] = h_lo;
            sm.h.hi[tid] = h_hi;
            __syncthreads();

            if (tid < 32) {
                const int blk = tid >> 2;
                const int grp = tid & 3;
                const uint32_t* src = (grp < 2) ? (sm.h.lo + (blk << 5)) : (sm.h.hi + (blk << 5));
                uint32_t acc = 0u;
                if ((grp & 1) == 0) {
#pragma unroll
                    for (int u = 0; u < 32; u += 4) {
                        const uint32_t w0 = src[u + 0];
                        const uint32_t w1 = src[u + 1];
                        const uint32_t w2 = src[u + 2];
                        const uint32_t w3 = src[u + 3];
                        acc += (w0 & 0x0F0F0F0Fu) + (w1 & 0x0F0F0F0Fu)
                             + (w2 & 0x0F0F0F0Fu) + (w3 & 0x0F0F0F0Fu);
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 32; u += 4) {
                        const uint32_t w0 = src[u + 0];
                        const uint32_t w1 = src[u + 1];
                        const uint32_t w2 = src[u + 2];
                        const uint32_t w3 = src[u + 3];
                        acc += ((w0 >> 4) & 0x0F0F0F0Fu) + ((w1 >> 4) & 0x0F0F0F0Fu)
                             + ((w2 >> 4) & 0x0F0F0F0Fu) + ((w3 >> 4) & 0x0F0F0F0Fu);
                    }
                }
                aux.blk[tid] = acc;
            }
            __syncthreads();

            if (tid == 0) {
                const bool first_chunk = (j0 == 0);
#pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    uint32_t e16 = 0u;
                    uint32_t o16 = 0u;
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const uint32_t v = aux.blk[(b << 2) + grp];
                        e16 += v & 0x00FF00FFu;
                        o16 += (v >> 8) & 0x00FF00FFu;
                    }
                    const int base_bin = ((grp >> 1) << 3) | (grp & 1);
                    const int c0 = int(e16 & 0xFFFFu);
                    const int c2 = int(o16 & 0xFFFFu);
                    const int c4 = int(e16 >> 16);
                    const int c6 = int(o16 >> 16);
                    if (first_chunk) {
                        s_hist[base_bin + 0] = c0;
                        s_hist[base_bin + 2] = c2;
                        s_hist[base_bin + 4] = c4;
                        s_hist[base_bin + 6] = c6;
                    } else {
                        s_hist[base_bin + 0] += c0;
                        s_hist[base_bin + 2] += c2;
                        s_hist[base_bin + 4] += c4;
                        s_hist[base_bin + 6] += c6;
                    }
                }
                if (j_end >= per) {
                    int cum = above;
                    int d = 15;
                    for (; d > 0; --d) {
                        if (cum + s_hist[d] >= top_blocks) break;
                        cum += s_hist[d];
                    }
                    s_digit = d;
                    const uint32_t next_prefix = prefix | (uint32_t(d) << shift);
                    if (shift > 0 && (cum + s_hist[d] == top_blocks) && next_prefix > 0u) {
                        s_done = 1;
                        s_above = top_blocks;
                    } else {
                        s_done = 0;
                        s_above = cum;
                    }
                }
            }
            __syncthreads();
        }
        if (s_done != 0) {
            prefix = (prefix | (uint32_t(s_digit) << shift)) - 1u;
            above = top_blocks;
            break;
        }
        prefix |= uint32_t(s_digit) << shift;
        above = s_above;
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0;
    int eq = 0;
#pragma unroll 1
    for (int j = 0; j < cnt_local; ++j) {
        const uint32_t k = get_key(j);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }

    sm.scan.a[tid] = gt;
    sm.scan.b[tid] = eq;
    __syncthreads();
    if (lane == 0) {
        int ag = 0;
        int ae = 0;
        const int base_i = wave * 32;
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
            const int g = sm.scan.a[base_i + i];
            const int e = sm.scan.b[base_i + i];
            sm.scan.a[base_i + i] = ag;
            sm.scan.b[base_i + i] = ae;
            ag += g;
            ae += e;
        }
        aux.ps.wsum_a[wave] = ag;
        aux.ps.wsum_b[wave] = ae;
    }
    __syncthreads();
    if (tid == 0) {
        int ag = 0;
        int ae = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int g = aux.ps.wsum_a[w];
            const int e = aux.ps.wsum_b[w];
            aux.ps.wsum_a[w] = ag;
            aux.ps.wsum_b[w] = ae;
            ag += g;
            ae += e;
        }
    }
    __syncthreads();

    const int excl_gt = sm.scan.a[tid] + aux.ps.wsum_a[wave];
    const int excl_eq = sm.scan.b[tid] + aux.ps.wsum_b[wave];
    int eq_left = eq_budget - excl_eq;
    if (eq_left < 0) eq_left = 0;
    if (eq_left > eq) eq_left = eq;
    const int prev_eq_used = (excl_eq < eq_budget) ? excl_eq : eq_budget;
    int blk_pos = excl_gt + prev_eq_used;
    const int base_sel = top_blocks * idx_block;

    if (top_blocks <= 512) {
        __syncthreads();
#pragma unroll 1
        for (int j = 0; j < cnt_local; ++j) {
            const uint32_t k = get_key(j);
            const int b = b0 + j;
            if (k > thr) {
                sm.sel_b[blk_pos++] = b;
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                sm.sel_b[blk_pos++] = b;
            }
        }
        __syncthreads();
        const int write_sel = (base_sel < sel_cap) ? base_sel : sel_cap;
        if (idx_block == 4) {
            for (int idx = tid; idx < write_sel; idx += 256) {
                out[idx] = (sm.sel_b[idx >> 2] << 2) + (idx & 3);
            }
        } else {
            for (int idx = tid; idx < write_sel; idx += 256) {
                const int sbi = idx / idx_block;
                out[idx] = sm.sel_b[sbi] * idx_block + (idx - sbi * idx_block);
            }
        }
    } else {
        int wpos = blk_pos * idx_block;
#pragma unroll 1
        for (int j = 0; j < cnt_local; ++j) {
            const uint32_t k = get_key(j);
            const int b = b0 + j;
            if (k > thr) {
                for (int c = 0; c < idx_block; ++c) {
                    if (wpos < sel_cap) out[wpos] = b * idx_block + c;
                    ++wpos;
                }
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                for (int c = 0; c < idx_block; ++c) {
                    if (wpos < sel_cap) out[wpos] = b * idx_block + c;
                    ++wpos;
                }
            }
        }
    }
    for (int idx = tid; idx < n_tail; idx += 256) {
        if (base_sel + idx < sel_cap) {
            out[base_sel + idx] = nv * idx_block + idx;
        }
    }
    if (has_self && tid == 0 && (base_sel + n_tail) < sel_cap) {
        out[base_sel + n_tail] = self_slot;
    }
    if (tid == 0) {
        const int cnt = base_sel + n_tail + (has_self ? 1 : 0);
        sel_count[qi] = (cnt < sel_cap) ? cnt : sel_cap;
    }
}

void q4_qsa_score_sibling_tree_musa(const float* idx_q, const float* idx_pool,
                                    float* score, int score_stride, int max_blocks,
                                    int idx_heads, int idx_dim, int idx_block,
                                    int64_t base_pos, int rows, const long long* at, void* stream,
                                    int idx_pool_fmt) {
    if ((rows != 3 && rows != 4) || max_blocks <= 0 || !idx_q || !idx_pool || !score ||
        score_stride < max_blocks || idx_heads <= 0 || idx_dim <= 0 || idx_block <= 0 ||
        (!at && base_pos < 0)) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_score_sibling_tree_musa arguments (rows=%d)\n", rows);
        std::abort();
    }
    const unsigned gx = unsigned((max_blocks + 7) / 8);
    if (idx_pool_fmt != 0 && idx_dim == 128) {
        const auto* pool_u8 = reinterpret_cast<const uint8_t*>(idx_pool);
        if (idx_pool_fmt == 1) {
            hipLaunchKernelGGL((q4_qsa_score_sibling_tree_quant_musa_kernel<1>),
                               dim3(gx, unsigned(rows)), dim3(256), 0,
                               reinterpret_cast<hipStream_t>(stream),
                               idx_q, pool_u8, score, score_stride, max_blocks,
                               idx_heads, idx_dim, idx_block, static_cast<long long>(base_pos), at);
        } else {
            hipLaunchKernelGGL((q4_qsa_score_sibling_tree_quant_musa_kernel<2>),
                               dim3(gx, unsigned(rows)), dim3(256), 0,
                               reinterpret_cast<hipStream_t>(stream),
                               idx_q, pool_u8, score, score_stride, max_blocks,
                               idx_heads, idx_dim, idx_block, static_cast<long long>(base_pos), at);
        }
        check_launch();
        return;
    }
    hipLaunchKernelGGL(q4_qsa_score_sibling_tree_musa_kernel,
                       dim3(gx, unsigned(rows)), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       idx_q, idx_pool, score, score_stride, max_blocks,
                       idx_heads, idx_dim, idx_block, static_cast<long long>(base_pos), at);
    check_launch();
}

void q4_qsa_topk_sibling_tree_musa(const float* score, int score_stride,
                                   int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                                   int top_blocks, int idx_block,
                                   int64_t base_pos, int rows, const long long* at, void* stream) {
    if ((rows != 3 && rows != 4) || !score || !sel_ids || !sel_count ||
        score_stride <= 0 || sel_cap <= 0 || idx_block <= 0 || (!at && base_pos < 0)) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_topk_sibling_tree_musa arguments (rows=%d)\n", rows);
        std::abort();
    }
    hipLaunchKernelGGL(q4_qsa_topk_sibling_tree_musa_kernel,
                       dim3(unsigned(rows)), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       score, score_stride, sel_ids, sel_cap, sel_count,
                       top_blocks, idx_block, static_cast<long long>(base_pos), at);
    check_launch();
}
#endif

#if !defined(__MUSA_BUILD__)
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ uint32_t q4_qsa_order_key_rocm(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ROCm >4K QSA prefill tiled scorer (BM_q=32, BN=64, BK=8): 256 threads (16x16),
// LDS sQ[128][9] (4,608 B) + sK[64][9] (2,304 B) = 6,912 B,
// 2 queries x 4 heads x 4 blocks = 32 scalar FP32 accumulators/thread.
__global__ void __launch_bounds__(256, 2)
q4_qsa_score_prefill_rocm_kernel(const float* __restrict__ idx_q,
                                 const float* __restrict__ idx_pool,
                                 float* __restrict__ score, int score_stride,
                                 int max_blocks, int idx_block, long long pos,
                                 int rows) {
    __shared__ float sQ[128][9]; // 4,608 B
    __shared__ float sK[64][9];  // 2,304 B (total 6,912 B LDS)
    const int tid = int(threadIdx.x);
    const int ty = tid >> 4;     // 0..15 -> owns queries ty and ty + 16
    const int tx = tid & 15;     // 0..15 -> owns blocks tx + {0, 16, 32, 48}
    const int q_base = int(blockIdx.y) * 32;
    const int b_base = int(blockIdx.x) * 64;
    const int last_t = (q_base + 31 < rows) ? (q_base + 31) : (rows - 1);
    const long long nv_max = (last_t >= q_base) ? ((pos + last_t + 1) / idx_block) : 0;

    const int t0 = q_base + ty;
    const int t1 = t0 + 16;
    const int b0 = b_base + tx;
    const int b1 = b0 + 16;
    const int b2 = b0 + 32;
    const int b3 = b0 + 48;

    if (b_base >= nv_max) {
        if (t0 < rows) {
            float* sc0 = score + size_t(t0) * size_t(score_stride);
            if (b0 < max_blocks) sc0[b0] = -INFINITY;
            if (b1 < max_blocks) sc0[b1] = -INFINITY;
            if (b2 < max_blocks) sc0[b2] = -INFINITY;
            if (b3 < max_blocks) sc0[b3] = -INFINITY;
        }
        if (t1 < rows) {
            float* sc1 = score + size_t(t1) * size_t(score_stride);
            if (b0 < max_blocks) sc1[b0] = -INFINITY;
            if (b1 < max_blocks) sc1[b1] = -INFINITY;
            if (b2 < max_blocks) sc1[b2] = -INFINITY;
            if (b3 < max_blocks) sc1[b3] = -INFINITY;
        }
        return;
    }

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

    const int lr = tid >> 3; // 0..31
    const int lk = tid & 7;  // 0..7
    const int qa_base = ty * 4;
    const int qb_base = (ty + 16) * 4;

#pragma unroll 1
    for (int k0 = 0; k0 < 128; k0 += 8) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int qr = p * 32 + lr;
            const int qt = q_base + (qr >> 2);
            const int qh = qr & 3;
            sQ[qr][lk] = (qt < rows)
                ? idx_q[(size_t(qt) * 4u + size_t(qh)) * 128u + size_t(k0 + lk)]
                : 0.0f;
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int kr = p * 32 + lr;
            const int kb = b_base + kr;
            sK[kr][lk] = (kb < max_blocks && kb < nv_max)
                ? idx_pool[size_t(kb) * 128u + size_t(k0 + lk)]
                : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const float k0v = sK[tx +  0][kk];
            const float k1v = sK[tx + 16][kk];
            const float k2v = sK[tx + 32][kk];
            const float k3v = sK[tx + 48][kk];

            const float qa0 = sQ[qa_base + 0][kk];
            const float qa1 = sQ[qa_base + 1][kk];
            const float qa2 = sQ[qa_base + 2][kk];
            const float qa3 = sQ[qa_base + 3][kk];
            a00 = fmaf(qa0, k0v, a00); a01 = fmaf(qa0, k1v, a01); a02 = fmaf(qa0, k2v, a02); a03 = fmaf(qa0, k3v, a03);
            a10 = fmaf(qa1, k0v, a10); a11 = fmaf(qa1, k1v, a11); a12 = fmaf(qa1, k2v, a12); a13 = fmaf(qa1, k3v, a13);
            a20 = fmaf(qa2, k0v, a20); a21 = fmaf(qa2, k1v, a21); a22 = fmaf(qa2, k2v, a22); a23 = fmaf(qa2, k3v, a23);
            a30 = fmaf(qa3, k0v, a30); a31 = fmaf(qa3, k1v, a31); a32 = fmaf(qa3, k2v, a32); a33 = fmaf(qa3, k3v, a33);

            const float qb0 = sQ[qb_base + 0][kk];
            const float qb1 = sQ[qb_base + 1][kk];
            const float qb2 = sQ[qb_base + 2][kk];
            const float qb3 = sQ[qb_base + 3][kk];
            c00 = fmaf(qb0, k0v, c00); c01 = fmaf(qb0, k1v, c01); c02 = fmaf(qb0, k2v, c02); c03 = fmaf(qb0, k3v, c03);
            c10 = fmaf(qb1, k0v, c10); c11 = fmaf(qb1, k1v, c11); c12 = fmaf(qb1, k2v, c12); c13 = fmaf(qb1, k3v, c13);
            c20 = fmaf(qb2, k0v, c20); c21 = fmaf(qb2, k1v, c21); c22 = fmaf(qb2, k2v, c22); c23 = fmaf(qb2, k3v, c23);
            c30 = fmaf(qb3, k0v, c30); c31 = fmaf(qb3, k1v, c31); c32 = fmaf(qb3, k2v, c32); c33 = fmaf(qb3, k3v, c33);
        }
        if (k0 + 8 < 128) __syncthreads();
    }

    constexpr float inv_sqrt_d = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)
    if (t0 < rows) {
        const long long nv0 = (pos + t0 + 1) / idx_block;
        float* sc0 = score + size_t(t0) * size_t(score_stride);
        if (b0 < max_blocks) {
            const float s0 = (a00 > 0.0f ? a00 : 0.0f);
            const float s1 = (a10 > 0.0f ? a10 : 0.0f);
            const float s2 = (a20 > 0.0f ? a20 : 0.0f);
            const float s3 = (a30 > 0.0f ? a30 : 0.0f);
            sc0[b0] = (b0 < nv0) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b1 < max_blocks) {
            const float s0 = (a01 > 0.0f ? a01 : 0.0f);
            const float s1 = (a11 > 0.0f ? a11 : 0.0f);
            const float s2 = (a21 > 0.0f ? a21 : 0.0f);
            const float s3 = (a31 > 0.0f ? a31 : 0.0f);
            sc0[b1] = (b1 < nv0) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b2 < max_blocks) {
            const float s0 = (a02 > 0.0f ? a02 : 0.0f);
            const float s1 = (a12 > 0.0f ? a12 : 0.0f);
            const float s2 = (a22 > 0.0f ? a22 : 0.0f);
            const float s3 = (a32 > 0.0f ? a32 : 0.0f);
            sc0[b2] = (b2 < nv0) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b3 < max_blocks) {
            const float s0 = (a03 > 0.0f ? a03 : 0.0f);
            const float s1 = (a13 > 0.0f ? a13 : 0.0f);
            const float s2 = (a23 > 0.0f ? a23 : 0.0f);
            const float s3 = (a33 > 0.0f ? a33 : 0.0f);
            sc0[b3] = (b3 < nv0) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
    }
    if (t1 < rows) {
        const long long nv1 = (pos + t1 + 1) / idx_block;
        float* sc1 = score + size_t(t1) * size_t(score_stride);
        if (b0 < max_blocks) {
            const float s0 = (c00 > 0.0f ? c00 : 0.0f);
            const float s1 = (c10 > 0.0f ? c10 : 0.0f);
            const float s2 = (c20 > 0.0f ? c20 : 0.0f);
            const float s3 = (c30 > 0.0f ? c30 : 0.0f);
            sc1[b0] = (b0 < nv1) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b1 < max_blocks) {
            const float s0 = (c01 > 0.0f ? c01 : 0.0f);
            const float s1 = (c11 > 0.0f ? c11 : 0.0f);
            const float s2 = (c21 > 0.0f ? c21 : 0.0f);
            const float s3 = (c31 > 0.0f ? c31 : 0.0f);
            sc1[b1] = (b1 < nv1) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b2 < max_blocks) {
            const float s0 = (c02 > 0.0f ? c02 : 0.0f);
            const float s1 = (c12 > 0.0f ? c12 : 0.0f);
            const float s2 = (c22 > 0.0f ? c22 : 0.0f);
            const float s3 = (c32 > 0.0f ? c32 : 0.0f);
            sc1[b2] = (b2 < nv1) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
        if (b3 < max_blocks) {
            const float s0 = (c03 > 0.0f ? c03 : 0.0f);
            const float s1 = (c13 > 0.0f ? c13 : 0.0f);
            const float s2 = (c23 > 0.0f ? c23 : 0.0f);
            const float s3 = (c33 > 0.0f ? c33 : 0.0f);
            sc1[b3] = (b3 < nv1) ? ((((s0 + s1) + s2) + s3) * inv_sqrt_d) : -INFINITY;
        }
    }
}

// ROCm >4K QSA wide top-k: 256 threads/CTA, 1 CTA/row qi, 3-pass 11-bit coalesced radix
// (shift = 21, 10, 0; 2048/2048/1024 bins) with 2-way bank-replicated LDS histograms (16 KB)
// and 4096-wide super-tile coalesced ascending extraction. 0-ULP match to upstream qwen4.cu:600-710.
__global__ void __launch_bounds__(256, 2)
q4_qsa_topk_wide_rocm_kernel(const float* __restrict__ score, int score_stride,
                             int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                             int top_blocks, int idx_block, long long pos,
                             const long long* __restrict__ at) {
    __shared__ uint32_t s_hist[2][2048]; // 16,384 B (2-way bank-replicated LDS histogram)
    __shared__ uint32_t s_scan[256];     //  1,024 B (chunk reduction + super-tile prefix scan)
    __shared__ uint32_t s_ctrl[64];      //    256 B (hit markers, warp sums, broadcast state)

    const int qi = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = int(p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);

    if (top_blocks <= 0) {
        const int emit_tail = (n_tail < sel_cap) ? n_tail : sel_cap;
        for (int idx = tid; idx < emit_tail; idx += 256) {
            out[idx] = nv * idx_block + idx;
        }
        if (tid == 0) sel_count[qi] = emit_tail;
        return;
    }
    if (nv <= top_blocks) {
        const int emit_kv = (n_kv < sel_cap) ? n_kv : sel_cap;
        if (tid == 0) sel_count[qi] = emit_kv;
        for (int j = tid; j < emit_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + size_t(qi) * size_t(score_stride);
    const int bank = tid & 1;

    uint32_t prefix = 0u;
    int above = 0;
    bool exact_ge_mode = false;

    for (int pass = 0; pass < 3 && !exact_ge_mode; ++pass) {
        const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const int nbins = (pass < 2) ? 2048 : 1024;
        const uint32_t bin_mask = uint32_t(nbins - 1);
        const uint32_t hi_mask = (pass == 0) ? 0u : ((pass == 1) ? (0xFFFFFFFFu << 21) : (0xFFFFFFFFu << 10));

        for (int i = tid; i < nbins; i += 256) {
            s_hist[0][i] = 0u;
            s_hist[1][i] = 0u;
        }
        __syncthreads();

        for (int b = tid; b < nv; b += 256) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[b]);
            if ((k & hi_mask) == prefix) {
                const uint32_t bin = (k >> shift) & bin_mask;
                atomicAdd(&s_hist[bank][bin], 1u);
            }
        }
        __syncthreads();

        for (int i = tid; i < nbins; i += 256) {
            s_hist[0][i] += s_hist[1][i];
        }
        __syncthreads();

        const int chunk = nbins >> 8; // 8 for 2048 bins, 4 for 1024 bins
        const int cbase = tid * chunk;
        uint32_t csum = 0u;
        for (int u = 0; u < chunk; ++u) csum += s_hist[0][cbase + u];
        s_scan[tid] = csum;
        __syncthreads();

        if (tid == 0) {
            int cum = above;
            int c = 255;
            for (; c > 0; --c) {
                const int v = int(s_scan[c]);
                if (cum + v >= top_blocks) break;
                cum += v;
            }
            int d = c * chunk + chunk - 1;
            const int d_lo = c * chunk;
            for (; d > d_lo; --d) {
                const int v = int(s_hist[0][d]);
                if (cum + v >= top_blocks) break;
                cum += v;
            }
            const int cnt_d = int(s_hist[0][d]);
            const uint32_t next_prefix = prefix | (uint32_t(d) << shift);
            if (cum + cnt_d == top_blocks) {
                s_ctrl[48] = 1u;
                s_ctrl[49] = uint32_t(top_blocks);
                s_ctrl[50] = next_prefix;
            } else {
                s_ctrl[48] = 0u;
                s_ctrl[49] = uint32_t(cum);
                s_ctrl[50] = next_prefix;
            }
        }
        __syncthreads();
        exact_ge_mode = (s_ctrl[48] != 0u);
        above = int(s_ctrl[49]);
        prefix = s_ctrl[50];
        __syncthreads();
    }

    // Coalesced 4096-wide super-tile ascending extraction.
    const uint32_t thr = prefix;
    int total_taken = 0;
    int rem_eq = exact_ge_mode ? 0 : (top_blocks - above);

#pragma unroll 1
    for (int super_base = 0; super_base < nv && total_taken < top_blocks; super_base += 4096) {
        if (tid < 16) s_ctrl[tid] = 0u;
        __syncthreads();

        uint32_t gt_mask = 0u;
        uint32_t eq_mask = 0u;
#pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            const int b = super_base + (j << 8) + tid;
            if (b < nv) {
                const uint32_t k = q4_qsa_order_key_rocm(sc[b]);
                const bool is_gt = exact_ge_mode ? (k >= thr) : (k > thr);
                const bool is_eq = (!exact_ge_mode) && (k == thr);
                if (is_gt) {
                    gt_mask |= (1u << j);
                    s_ctrl[j] = 1u;
                } else if (is_eq && rem_eq > 0) {
                    eq_mask |= (1u << j);
                    s_ctrl[j] = 1u;
                }
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int j = 0; j < 16 && total_taken < top_blocks; ++j) {
            if (s_ctrl[j] == 0u) continue;
            const uint32_t g = (gt_mask >> j) & 1u;
            const uint32_t e = (eq_mask >> j) & 1u;
            s_scan[tid] = (g << 16) | e;
            __syncthreads();

            if (lane == 0) {
                uint32_t acc = 0u;
                const int base_i = wave << 5;
#pragma unroll 1
                for (int i = 0; i < 32; ++i) {
                    const uint32_t v = s_scan[base_i + i];
                    s_scan[base_i + i] = acc;
                    acc += v;
                }
                s_ctrl[32 + wave] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t v = s_ctrl[32 + w];
                    s_ctrl[32 + w] = acc;
                    acc += v;
                }
                s_ctrl[40] = acc;
            }
            __syncthreads();

            const uint32_t pref = s_scan[tid] + s_ctrl[32 + wave];
            const int gt_off = int(pref >> 16);
            const int eq_off = int(pref & 0xFFFFu);
            const bool take = (g != 0u) || (e != 0u && eq_off < rem_eq);
            if (take) {
                const int take_off = gt_off + ((eq_off < rem_eq) ? eq_off : rem_eq);
                const int blk_slot = total_taken + take_off;
                const int b = super_base + (j << 8) + tid;
                const int cell_base = b * idx_block;
                const int out_base = blk_slot * idx_block;
                for (int c = 0; c < idx_block; ++c) {
                    if (out_base + c < sel_cap) out[out_base + c] = cell_base + c;
                }
            }
            const uint32_t tile_tot = s_ctrl[40];
            const int tile_gt = int(tile_tot >> 16);
            const int tile_eq = int(tile_tot & 0xFFFFu);
            const int eq_used = (tile_eq < rem_eq) ? tile_eq : rem_eq;
            total_taken += tile_gt + eq_used;
            rem_eq -= eq_used;
            __syncthreads();
        }
        __syncthreads();
    }

    const int base_sel = top_blocks * idx_block;
    for (int c = tid; c < n_tail; c += 256) {
        if (base_sel + c < sel_cap) {
            out[base_sel + c] = nv * idx_block + c;
        }
    }
    if (tid == 0) {
        const int tot = base_sel + n_tail;
        sel_count[qi] = (tot < sel_cap) ? tot : sel_cap;
    }
}

bool q4_qsa_score_prefill_rocm(const float* idx_q, const float* idx_pool,
                               float* score, int score_stride, int max_blocks,
                               int idx_heads, int idx_dim, int idx_block,
                               int64_t pos, int rows, const long long* at, void* stream) {
    if (at || rows < 4 || idx_dim != 128 || idx_heads != 4 || max_blocks <= 0) return false;
    if (!idx_q || !idx_pool || !score || score_stride < max_blocks || idx_block <= 0) return false;
    const unsigned gx = unsigned((max_blocks + 63) / 64);
    const unsigned gy = unsigned((rows + 31) / 32);
    hipLaunchKernelGGL(q4_qsa_score_prefill_rocm_kernel,
                       dim3(gx, gy), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       idx_q, idx_pool, score, score_stride, max_blocks,
                       idx_block, static_cast<long long>(pos), rows);
    check_launch();
    return true;
}

namespace topk_par_detail {

constexpr int kParts = 64;
constexpr int kMaxWsRows = 64;
constexpr int kMaxSlots = 64;

struct TopkState {
    uint32_t prefix;
    uint32_t above;
    uint32_t exact_ge;
    uint32_t done;
    uint32_t nv;
    uint32_t n_tail;
};

struct TopkWsSlot {
    int dev;
    hipStream_t stream;
    bool used;
    bool wave32_ok;
    uint32_t* g_hist;
    TopkState* st;
    uint32_t* part_gt;
    uint32_t* part_eq;
    uint32_t* part_out_base;
    uint32_t* part_rem_eq;
};

static unsigned char g_ws_lock = 0;
static TopkWsSlot g_ws_slots[kMaxSlots] = {};

static TopkWsSlot* get_ws(hipStream_t stream) {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) return nullptr;

    while (__atomic_test_and_set(&g_ws_lock, __ATOMIC_ACQUIRE)) {}
    struct Guard {
        ~Guard() { __atomic_clear(&g_ws_lock, __ATOMIC_RELEASE); }
    } guard;

    int free_idx = -1;
    for (int i = 0; i < kMaxSlots; ++i) {
        if (g_ws_slots[i].used && g_ws_slots[i].dev == dev && g_ws_slots[i].stream == stream) {
            return g_ws_slots[i].wave32_ok ? &g_ws_slots[i] : nullptr;
        }
        if (!g_ws_slots[i].used && free_idx < 0) free_idx = i;
    }
    if (free_idx < 0) return nullptr;

    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) {
        return nullptr;
    }

    hipDeviceProp_t prop{};
    const bool is_w32 = (hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.warpSize == 32);
    if (!is_w32) {
        g_ws_slots[free_idx] = {};
        g_ws_slots[free_idx].dev = dev;
        g_ws_slots[free_idx].stream = stream;
        g_ws_slots[free_idx].used = true;
        g_ws_slots[free_idx].wave32_ok = false;
        return nullptr;
    }

    TopkWsSlot s{};
    s.dev = dev;
    s.stream = stream;
    s.wave32_ok = true;
    const size_t hist_bytes = size_t(kMaxWsRows) * 2048u * sizeof(uint32_t);
    const size_t st_bytes = size_t(kMaxWsRows) * sizeof(TopkState);
    const size_t part_bytes = size_t(kMaxWsRows) * size_t(kParts) * sizeof(uint32_t);
    const bool ok =
        (hipMalloc(&s.g_hist, hist_bytes) == hipSuccess) &&
        (hipMemset(s.g_hist, 0, hist_bytes) == hipSuccess) &&
        (hipMalloc(&s.st, st_bytes) == hipSuccess) &&
        (hipMalloc(&s.part_gt, part_bytes) == hipSuccess) &&
        (hipMalloc(&s.part_eq, part_bytes) == hipSuccess) &&
        (hipMalloc(&s.part_out_base, part_bytes) == hipSuccess) &&
        (hipMalloc(&s.part_rem_eq, part_bytes) == hipSuccess);
    if (!ok) {
        if (s.g_hist) (void)hipFree(s.g_hist);
        if (s.st) (void)hipFree(s.st);
        if (s.part_gt) (void)hipFree(s.part_gt);
        if (s.part_eq) (void)hipFree(s.part_eq);
        if (s.part_out_base) (void)hipFree(s.part_out_base);
        if (s.part_rem_eq) (void)hipFree(s.part_rem_eq);
        return nullptr;
    }
    s.used = true;
    g_ws_slots[free_idx] = s;
    return &g_ws_slots[free_idx];
}

// 64-CTA 3-pass 11-bit parallel radix top-k (8 KiB/row single global histogram,
// ~580 KiB per (device, stream) slot). Exact bit-for-bit parity with
// q4_qsa_topk_wide_rocm_kernel, including NaN/-0/+0/Inf ordering, ties,
// exact_ge_mode, top_blocks<=0, nv<=top_blocks, and sel_cap clamping.
template<int Pass>
__global__ void __launch_bounds__(256, 4)
tk_hist_1h(const float* __restrict__ score, int score_stride,
           uint32_t* __restrict__ g_hist, TopkState* __restrict__ st,
           int top_blocks, int idx_block, long long pos, const long long* __restrict__ at,
           int qi_base) {
    constexpr int shift = (Pass == 0) ? 21 : ((Pass == 1) ? 10 : 0);
    constexpr int nbins = (Pass < 2) ? 2048 : 1024;
    constexpr uint32_t bin_mask = uint32_t(nbins - 1);
    constexpr uint32_t hi_mask = (Pass == 0) ? 0u : ((Pass == 1) ? (0xFFFFFFFFu << 21) : (0xFFFFFFFFu << 10));

    const int qi_loc = int(blockIdx.y);
    const int part = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    int nv;
    uint32_t prefix = 0u;
    if constexpr (Pass == 0) {
        const long long p = (at ? at[0] : pos) + (qi_base + qi_loc);
        const int n_kv = int(p + 1);
        nv = n_kv / idx_block;
        if (top_blocks <= 0 || nv <= top_blocks) return;
    } else {
        const TopkState s = st[qi_loc];
        if (s.done || s.exact_ge) return;
        nv = int(s.nv);
        prefix = s.prefix;
    }

    const int lo = int((int64_t(nv) * part) / kParts);
    const int hi = int((int64_t(nv) * (part + 1)) / kParts);
    if (lo >= hi) return;

    __shared__ uint32_t s_hist[nbins];
    for (int i = tid; i < nbins; i += 256) s_hist[i] = 0u;
    __syncthreads();

    const float* sc = score + size_t(qi_base + qi_loc) * size_t(score_stride);
    const uintptr_t sc_addr = reinterpret_cast<uintptr_t>(sc);
    if (hi - lo >= 8 && (sc_addr & 3u) == 0u) {
        const int mis = int((sc_addr >> 2) & 3u);
        const int align_off = mis ? (4 - mis) : 0;
        int alo = lo;
        const int r = (alo - align_off) & 3;
        if (r) alo += (4 - r);
        int ahi = hi - ((hi - align_off) & 3);
        if (lo + tid < alo) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[lo + tid]);
            if (Pass == 0 || (k & hi_mask) == prefix) atomicAdd(&s_hist[(k >> shift) & bin_mask], 1u);
        }
        const int n4 = (ahi - alo) >> 2;
        const float4* sc4 = reinterpret_cast<const float4*>(sc + alo);
        for (int i = tid; i < n4; i += 256) {
            const float4 v = sc4[i];
            const uint32_t k0 = q4_qsa_order_key_rocm(v.x);
            const uint32_t k1 = q4_qsa_order_key_rocm(v.y);
            const uint32_t k2 = q4_qsa_order_key_rocm(v.z);
            const uint32_t k3 = q4_qsa_order_key_rocm(v.w);
            if (Pass == 0 || (k0 & hi_mask) == prefix) atomicAdd(&s_hist[(k0 >> shift) & bin_mask], 1u);
            if (Pass == 0 || (k1 & hi_mask) == prefix) atomicAdd(&s_hist[(k1 >> shift) & bin_mask], 1u);
            if (Pass == 0 || (k2 & hi_mask) == prefix) atomicAdd(&s_hist[(k2 >> shift) & bin_mask], 1u);
            if (Pass == 0 || (k3 & hi_mask) == prefix) atomicAdd(&s_hist[(k3 >> shift) & bin_mask], 1u);
        }
        if (ahi + tid < hi) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[ahi + tid]);
            if (Pass == 0 || (k & hi_mask) == prefix) atomicAdd(&s_hist[(k >> shift) & bin_mask], 1u);
        }
    } else {
        for (int b = lo + tid; b < hi; b += 256) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[b]);
            if (Pass == 0 || (k & hi_mask) == prefix) atomicAdd(&s_hist[(k >> shift) & bin_mask], 1u);
        }
    }
    __syncthreads();
    uint32_t* dst = g_hist + size_t(qi_loc) * 2048u;
    for (int i = tid; i < nbins; i += 256) {
        const uint32_t c = s_hist[i];
        if (c) atomicAdd(&dst[i], c);
    }
}

template<int Pass>
__global__ void __launch_bounds__(256, 2)
tk_pick_1h(uint32_t* __restrict__ g_hist, TopkState* __restrict__ st,
           int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
           int top_blocks, int idx_block, long long pos, const long long* __restrict__ at,
           int qi_base) {
    constexpr int shift = (Pass == 0) ? 21 : ((Pass == 1) ? 10 : 0);
    constexpr int nbins = (Pass < 2) ? 2048 : 1024;
    constexpr int chunk = nbins >> 8;

    const int qi_loc = int(blockIdx.x);
    const int qi = qi_base + qi_loc;
    const int tid = int(threadIdx.x);

    TopkState s;
    if constexpr (Pass == 0) {
        const long long p = (at ? at[0] : pos) + qi;
        const int n_kv = int(p + 1);
        const int nv = n_kv / idx_block;
        const int n_tail = n_kv - nv * idx_block;
        if (top_blocks <= 0) {
            int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);
            const int emit_tail = (n_tail < sel_cap) ? n_tail : sel_cap;
            for (int idx = tid; idx < emit_tail; idx += 256) out[idx] = nv * idx_block + idx;
            if (tid == 0) {
                sel_count[qi] = emit_tail;
                st[qi_loc] = TopkState{0u, 0u, 0u, 1u, uint32_t(nv), uint32_t(n_tail)};
            }
            return;
        }
        if (nv <= top_blocks) {
            int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);
            const int emit_kv = (n_kv < sel_cap) ? n_kv : sel_cap;
            for (int j = tid; j < emit_kv; j += 256) out[j] = j;
            if (tid == 0) {
                sel_count[qi] = emit_kv;
                st[qi_loc] = TopkState{0u, 0u, 0u, 1u, uint32_t(nv), uint32_t(n_tail)};
            }
            return;
        }
        s = TopkState{0u, 0u, 0u, 0u, uint32_t(nv), uint32_t(n_tail)};
    } else {
        s = st[qi_loc];
        if (s.done || s.exact_ge) return;
    }

    __shared__ uint32_t s_scan[256];
    __shared__ uint32_t s_bins[nbins];
    uint32_t* src = g_hist + size_t(qi_loc) * 2048u;
    const int cbase = tid * chunk;
    uint32_t csum = 0u;
    for (int u = 0; u < chunk; ++u) {
        const uint32_t v = src[cbase + u];
        src[cbase + u] = 0u;
        s_bins[cbase + u] = v;
        csum += v;
    }
    s_scan[tid] = csum;
    __syncthreads();

    if (tid == 0) {
        int cum = int(s.above);
        int c = 255;
        for (; c > 0; --c) {
            const int v = int(s_scan[c]);
            if (cum + v >= top_blocks) break;
            cum += v;
        }
        int d = c * chunk + chunk - 1;
        const int d_lo = c * chunk;
        for (; d > d_lo; --d) {
            const int v = int(s_bins[d]);
            if (cum + v >= top_blocks) break;
            cum += v;
        }
        const int cnt_d = int(s_bins[d]);
        const uint32_t next_prefix = s.prefix | (uint32_t(d) << shift);
        if (cum + cnt_d == top_blocks) {
            s.exact_ge = 1u;
            s.above = uint32_t(top_blocks);
            s.prefix = next_prefix;
        } else {
            s.exact_ge = 0u;
            s.above = uint32_t(cum);
            s.prefix = next_prefix;
        }
        st[qi_loc] = s;
    }
}

__global__ void __launch_bounds__(256, 4)
tk_count_1h(const float* __restrict__ score, int score_stride,
            const TopkState* __restrict__ st,
            uint32_t* __restrict__ part_gt, uint32_t* __restrict__ part_eq,
            int qi_base) {
    const int qi_loc = int(blockIdx.y);
    const int part = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const TopkState s = st[qi_loc];
    if (s.done) return;
    const int nv = int(s.nv);
    const uint32_t thr = s.prefix;
    const bool exact_ge = (s.exact_ge != 0u);
    const int lo = int((int64_t(nv) * part) / kParts);
    const int hi = int((int64_t(nv) * (part + 1)) / kParts);
    const float* sc = score + size_t(qi_base + qi_loc) * size_t(score_stride);

    uint32_t gt = 0u, eq = 0u;
    const uintptr_t sc_addr = reinterpret_cast<uintptr_t>(sc);
    if (hi - lo >= 8 && (sc_addr & 3u) == 0u) {
        const int mis = int((sc_addr >> 2) & 3u);
        const int align_off = mis ? (4 - mis) : 0;
        int alo = lo;
        const int r = (alo - align_off) & 3;
        if (r) alo += (4 - r);
        int ahi = hi - ((hi - align_off) & 3);
        if (lo + tid < alo) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[lo + tid]);
            if (exact_ge) gt += (k >= thr);
            else { gt += (k > thr); eq += (k == thr); }
        }
        const int n4 = (ahi - alo) >> 2;
        const float4* sc4 = reinterpret_cast<const float4*>(sc + alo);
        for (int i = tid; i < n4; i += 256) {
            const float4 v = sc4[i];
            const uint32_t k0 = q4_qsa_order_key_rocm(v.x);
            const uint32_t k1 = q4_qsa_order_key_rocm(v.y);
            const uint32_t k2 = q4_qsa_order_key_rocm(v.z);
            const uint32_t k3 = q4_qsa_order_key_rocm(v.w);
            if (exact_ge) {
                gt += (k0 >= thr) + (k1 >= thr) + (k2 >= thr) + (k3 >= thr);
            } else {
                gt += (k0 > thr) + (k1 > thr) + (k2 > thr) + (k3 > thr);
                eq += (k0 == thr) + (k1 == thr) + (k2 == thr) + (k3 == thr);
            }
        }
        if (ahi + tid < hi) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[ahi + tid]);
            if (exact_ge) gt += (k >= thr);
            else { gt += (k > thr); eq += (k == thr); }
        }
    } else {
        for (int b = lo + tid; b < hi; b += 256) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[b]);
            if (exact_ge) gt += (k >= thr);
            else { gt += (k > thr); eq += (k == thr); }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        gt += __shfl_down(gt, off, 32);
        eq += __shfl_down(eq, off, 32);
    }
    __shared__ uint32_t s_gt[8], s_eq[8];
    const int lane = tid & 31, wave = tid >> 5;
    if (lane == 0) { s_gt[wave] = gt; s_eq[wave] = eq; }
    __syncthreads();
    if (tid == 0) {
        uint32_t tgt = 0u, teq = 0u;
        for (int w = 0; w < 8; ++w) { tgt += s_gt[w]; teq += s_eq[w]; }
        part_gt[size_t(qi_loc) * size_t(kParts) + part] = tgt;
        part_eq[size_t(qi_loc) * size_t(kParts) + part] = teq;
    }
}

__global__ void __launch_bounds__(256, 2)
tk_scan_1h(const TopkState* __restrict__ st,
           const uint32_t* __restrict__ part_gt, const uint32_t* __restrict__ part_eq,
           uint32_t* __restrict__ part_out_base, uint32_t* __restrict__ part_rem_eq,
           int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
           int top_blocks, int idx_block, int qi_base) {
    const int qi_loc = int(blockIdx.x);
    const int qi = qi_base + qi_loc;
    const int tid = int(threadIdx.x);
    const TopkState s = st[qi_loc];
    if (s.done) return;
    if (tid == 0) {
        const uint32_t rem_eq = s.exact_ge ? 0u : uint32_t(top_blocks - int(s.above));
        uint32_t gt_off = 0u, eq_off = 0u;
        const size_t base = size_t(qi_loc) * size_t(kParts);
        for (int p = 0; p < kParts; ++p) {
            const uint32_t eq_taken_before = (eq_off < rem_eq) ? eq_off : rem_eq;
            part_out_base[base + p] = gt_off + eq_taken_before;
            part_rem_eq[base + p] = (rem_eq > eq_off) ? (rem_eq - eq_off) : 0u;
            gt_off += part_gt[base + p];
            eq_off += part_eq[base + p];
        }
    }
    const int nv = int(s.nv);
    const int n_tail = int(s.n_tail);
    const int base_sel = top_blocks * idx_block;
    int32_t* out = sel_ids + size_t(qi) * size_t(sel_cap);
    for (int c = tid; c < n_tail; c += 256) {
        if (base_sel + c < sel_cap) out[base_sel + c] = nv * idx_block + c;
    }
    if (tid == 0) {
        const int tot = base_sel + n_tail;
        sel_count[qi] = (tot < sel_cap) ? tot : sel_cap;
    }
}

__global__ void __launch_bounds__(256, 4)
tk_write_1h(const float* __restrict__ score, int score_stride,
            const TopkState* __restrict__ st,
            const uint32_t* __restrict__ part_gt, const uint32_t* __restrict__ part_eq,
            const uint32_t* __restrict__ part_out_base, const uint32_t* __restrict__ part_rem_eq,
            int32_t* __restrict__ sel_ids, int sel_cap,
            int top_blocks, int idx_block, int qi_base) {
    const int qi_loc = int(blockIdx.y);
    const int part = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const TopkState s = st[qi_loc];
    if (s.done) return;

    const size_t pbase = size_t(qi_loc) * size_t(kParts) + part;
    const uint32_t pgt = part_gt[pbase];
    const uint32_t peq = part_eq[pbase];
    uint32_t rem_eq = part_rem_eq[pbase];
    if (pgt == 0u && (peq == 0u || rem_eq == 0u)) return;

    const int nv = int(s.nv);
    const uint32_t thr = s.prefix;
    const bool exact_ge = (s.exact_ge != 0u);
    const int lo = int((int64_t(nv) * part) / kParts);
    const int hi = int((int64_t(nv) * (part + 1)) / kParts);
    int total_taken = int(part_out_base[pbase]);
    const float* sc = score + size_t(qi_base + qi_loc) * size_t(score_stride);
    int32_t* out = sel_ids + size_t(qi_base + qi_loc) * size_t(sel_cap);

    const int lane = tid & 31;
    const int wave = tid >> 5;
    __shared__ uint32_t s_wgt[8], s_weq[8];
    uint32_t left_gt = pgt;

    for (int base = lo; base < hi && total_taken < top_blocks && (left_gt > 0u || rem_eq > 0u); base += 256) {
        const int b = base + tid;
        bool is_gt = false, is_eq = false;
        if (b < hi) {
            const uint32_t k = q4_qsa_order_key_rocm(sc[b]);
            is_gt = exact_ge ? (k >= thr) : (k > thr);
            is_eq = (!exact_ge) && (k == thr);
        }
        const uint32_t mg = uint32_t(__ballot(is_gt));
        const uint32_t me = uint32_t(__ballot(is_eq));
        if (lane == 0) {
            s_wgt[wave] = uint32_t(__popc(mg));
            s_weq[wave] = uint32_t(__popc(me));
        }
        __syncthreads();
        uint32_t wg_off = 0u, we_off = 0u, tot_gt = 0u, tot_eq = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t g = s_wgt[w];
            const uint32_t e = s_weq[w];
            if (w < wave) { wg_off += g; we_off += e; }
            tot_gt += g; tot_eq += e;
        }
        if (tot_gt || (tot_eq && rem_eq > 0u)) {
            const uint32_t lane_mask = (1u << lane) - 1u;
            const uint32_t gt_off = wg_off + uint32_t(__popc(mg & lane_mask));
            const uint32_t eq_off = we_off + uint32_t(__popc(me & lane_mask));
            const bool take = is_gt || (is_eq && eq_off < rem_eq);
            if (take) {
                const int take_off = int(gt_off + ((eq_off < rem_eq) ? eq_off : rem_eq));
                const int blk_slot = total_taken + take_off;
                const int cell_base = b * idx_block;
                const int out_base = blk_slot * idx_block;
                for (int c = 0; c < idx_block; ++c) {
                    if (out_base + c < sel_cap) out[out_base + c] = cell_base + c;
                }
            }
            const uint32_t eq_used = (tot_eq < rem_eq) ? tot_eq : rem_eq;
            total_taken += int(tot_gt + eq_used);
            rem_eq -= eq_used;
            left_gt -= tot_gt;
        }
        __syncthreads();
    }
}

}  // namespace topk_par_detail

bool q4_qsa_topk_wide_rocm(const float* score, int score_stride,
                           int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                           int top_blocks, int idx_block,
                           int64_t pos, int rows, const long long* at, void* stream) {
    if (score_stride <= 1024 || top_blocks < 0 || idx_block <= 0 || rows <= 0) return false;
    if (!score || !sel_ids || !sel_count || sel_cap <= 0) return false;
    hipStream_t hs = reinterpret_cast<hipStream_t>(stream);
    const int64_t nv_est = at ? int64_t(score_stride) : ((pos + int64_t(rows)) / int64_t(idx_block));
    const bool want_par = (rows <= 16 && nv_est >= 8192) || (rows > 16 && nv_est >= 32768);
    if (want_par) {
        if (topk_par_detail::TopkWsSlot* ws = topk_par_detail::get_ws(hs)) {
            const long long p0 = static_cast<long long>(pos);
            for (int off = 0; off < rows; off += topk_par_detail::kMaxWsRows) {
                const int chunk = ((rows - off) < topk_par_detail::kMaxWsRows)
                                      ? (rows - off)
                                      : topk_par_detail::kMaxWsRows;
                const dim3 gp(topk_par_detail::kParts, unsigned(chunk));
                const dim3 gr{unsigned(chunk), 1u, 1u};
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_par_detail::tk_hist_1h<0>), gp, dim3(256), 0, hs,
                                   score, score_stride, ws->g_hist, ws->st, top_blocks, idx_block, p0, at, off);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_par_detail::tk_pick_1h<0>), gr, dim3(256), 0, hs,
                                   ws->g_hist, ws->st, sel_ids, sel_cap, sel_count, top_blocks, idx_block, p0, at, off);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_par_detail::tk_hist_1h<1>), gp, dim3(256), 0, hs,
                                   score, score_stride, ws->g_hist, ws->st, top_blocks, idx_block, p0, at, off);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_par_detail::tk_pick_1h<1>), gr, dim3(256), 0, hs,
                                   ws->g_hist, ws->st, sel_ids, sel_cap, sel_count, top_blocks, idx_block, p0, at, off);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_par_detail::tk_hist_1h<2>), gp, dim3(256), 0, hs,
                                   score, score_stride, ws->g_hist, ws->st, top_blocks, idx_block, p0, at, off);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_par_detail::tk_pick_1h<2>), gr, dim3(256), 0, hs,
                                   ws->g_hist, ws->st, sel_ids, sel_cap, sel_count, top_blocks, idx_block, p0, at, off);
                hipLaunchKernelGGL(topk_par_detail::tk_count_1h, gp, dim3(256), 0, hs,
                                   score, score_stride, ws->st, ws->part_gt, ws->part_eq, off);
                hipLaunchKernelGGL(topk_par_detail::tk_scan_1h, gr, dim3(256), 0, hs,
                                   ws->st, ws->part_gt, ws->part_eq, ws->part_out_base, ws->part_rem_eq,
                                   sel_ids, sel_cap, sel_count, top_blocks, idx_block, off);
                hipLaunchKernelGGL(topk_par_detail::tk_write_1h, gp, dim3(256), 0, hs,
                                   score, score_stride, ws->st, ws->part_gt, ws->part_eq,
                                   ws->part_out_base, ws->part_rem_eq, sel_ids, sel_cap,
                                   top_blocks, idx_block, off);
            }
            check_launch();
            return true;
        }
    }
    hipLaunchKernelGGL(q4_qsa_topk_wide_rocm_kernel,
                       dim3(unsigned(rows)), dim3(256), 0,
                       hs,
                       score, score_stride, sel_ids, sel_cap, sel_count,
                       top_blocks, idx_block, static_cast<long long>(pos), at);
    check_launch();
    return true;
}
#endif
#endif

#if defined(__HIP_PLATFORM_AMD__)

void rotate_query_yarn_h128(const float* input, const float* norm, float* output,
                            int heads, int n_rot, float theta_scale, float eps, int rows,
                            const long long* at, const strata::poly::RopeYarn& yarn, void* stream) {
    hipLaunchKernelGGL(yarn_q_h128, dim3(heads * kSawScalesPerHead, rows), dim3(kSawGroupDim),
                       0, reinterpret_cast<hipStream_t>(stream), input, norm, output,
                       n_rot, theta_scale, eps, at, yarn);
    check_launch();
}
#if defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
void test_rotate_rows(const float* input, int stride, const float* norm, float* output,
                      int heads, int n_rot, float theta_scale, float eps, int rows,
                      const long long* at, const strata::poly::RopeYarn& yarn, void* stream) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(yarn::detail::batched_rope<false>), dim3(heads, 1, rows), dim3(kHeadDim),
                       0, reinterpret_cast<hipStream_t>(stream), input, stride, norm, output,
                       kHeadDim, heads, n_rot, theta_scale, eps, at + 1, yarn);
    check_launch();
}
#endif
#endif

void gather_key(const void* codes, const uint16_t* scales, float* output, int width,
                int64_t first, int rows, void* stream, bool inverse_wht) {
    gather_impl(codes, scales, output, width, first, rows, stream, inverse_wht);
}

void gather_value(const void* codes, const uint16_t* scales, float* output, int width,
                  int64_t first, int rows, void* stream, bool inverse_wht) {
    gather_impl(codes, scales, output, width, first, rows, stream, inverse_wht);
}


namespace {

constexpr int kQ4IdxRawRing = 32;

__device__ __forceinline__ void pool_and_rope_block_quant(
    const float* __restrict__ raw_cur, const float* __restrict__ raw_ring,
    const float* __restrict__ w_k_norm, uint8_t* __restrict__ dst_blk,
    int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
    long long p_end, long long p0, long long turn_first, const int32_t* block_axis3,
    float eps, int idx_pool_fmt, float* s_vec, float* s_rot, float* s_part) {
    const int d = int(threadIdx.x);
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long long pk = p_end - (idx_block - 1 - k);
        const float* src = (pk >= p0)
            ? (raw_cur + size_t(pk - p0) * size_t(idx_dim))
            : (raw_ring + size_t(pk & (kQ4IdxRawRing - 1)) * size_t(idx_dim));
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    s_vec[d] = m * m;
    __syncthreads();
    if ((d & 31) == 0) {
        float acc = 0.0f;
        const int base = d;
        for (int i = 0; i < 32; ++i) acc += s_vec[base + i];
        s_part[d >> 5] = acc;
    }
    __syncthreads();
    const int n_warps = idx_dim >> 5;
    float total_ss = 0.0f;
    for (int w = 0; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrtf(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    __syncthreads();

    const int half = n_rot >> 1;
    if (idx_pool_fmt == 0 || idx_dim != 128) {
        float* dst_pool = reinterpret_cast<float*>(dst_blk);
        if (d < half) {
            const float rp = block_axis3 ? float(block_axis3[(d % sections) % 3]) : float(turn_first);
            const float theta = rp * powf(theta_scale, float(d));
            float s, c;
            sincosf(theta, &s, &c);
            const float x0 = s_vec[d], x1 = s_vec[d + half];
            dst_pool[d] = x0 * c - x1 * s;
            dst_pool[d + half] = x0 * s + x1 * c;
        } else if (d >= n_rot) {
            dst_pool[d] = s_vec[d];
        }
        return;
    }
    if (d < half) {
        const float rp = block_axis3 ? float(block_axis3[(d % sections) % 3]) : float(turn_first);
        const float theta = rp * powf(theta_scale, float(d));
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = s_vec[d], x1 = s_vec[d + half];
        s_rot[d] = x0 * c - x1 * s;
        s_rot[d + half] = x0 * s + x1 * c;
    } else if (d >= n_rot && d < 128) {
        s_rot[d] = s_vec[d];
    }
    __syncthreads();
    const auto fmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(idx_pool_fmt);
    herd::idx_pool_quant::encode_block_128_smem(s_rot, dst_blk, d, fmt);
}

__global__ void q4_idx_store_pool_small_quant_kernel(
    const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
    float* __restrict__ idx_raw_ring, uint8_t* __restrict__ idx_pool,
    int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
    long long pos, long long turn0, float eps, int idx_pool_fmt,
    const long long* __restrict__ at, const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_rot[128];
    __shared__ float s_part[8];
    const int t = int(blockIdx.x);
    const int d = int(threadIdx.x);
    const long long p0 = at ? at[0] : pos;
    const long long t0 = at ? at[1] : turn0;
    const long long p = p0 + t;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = t0 + t - (idx_block - 1);
        const int32_t* ax = block_axes ? (block_axes + size_t(t) * 3u) : nullptr;
        const size_t stride = (idx_pool_fmt != 0 && idx_dim == 128)
            ? herd::idx_pool_quant::block_bytes(idx_pool_fmt)
            : (size_t(idx_dim) * sizeof(float));
        pool_and_rope_block_quant(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + size_t(b) * stride,
                                  idx_dim, idx_block, n_rot, theta_scale, sections,
                                  p, p0, turn_first, ax, eps, idx_pool_fmt, s_vec, s_rot, s_part);
    }
    idx_raw_ring[size_t(p & (kQ4IdxRawRing - 1)) * size_t(idx_dim) + size_t(d)] =
        idx_kraw[size_t(t) * size_t(idx_dim) + size_t(d)];
}

__global__ void q4_idx_pool_only_quant_kernel(
    const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
    const float* __restrict__ idx_raw_ring, uint8_t* __restrict__ idx_pool,
    int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
    long long pos, long long turn0, float eps, int idx_pool_fmt,
    const long long* __restrict__ at, const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_rot[128];
    __shared__ float s_part[8];
    const int t = int(blockIdx.x);
    const long long p0 = at ? at[0] : pos;
    const long long t0 = at ? at[1] : turn0;
    const long long p = p0 + t;
    if (p % idx_block != idx_block - 1) return;
    const long long b = p / idx_block;
    const long long turn_first = t0 + t - (idx_block - 1);
    const int32_t* ax = block_axes ? (block_axes + size_t(t) * 3u) : nullptr;
    const size_t stride = (idx_pool_fmt != 0 && idx_dim == 128)
        ? herd::idx_pool_quant::block_bytes(idx_pool_fmt)
        : (size_t(idx_dim) * sizeof(float));
    pool_and_rope_block_quant(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + size_t(b) * stride,
                              idx_dim, idx_block, n_rot, theta_scale, sections,
                              p, p0, turn_first, ax, eps, idx_pool_fmt, s_vec, s_rot, s_part);
}

__global__ void q4_idx_save_tail_quant_kernel(
    const float* __restrict__ idx_kraw, float* __restrict__ idx_raw_ring,
    int idx_dim, int idx_block, long long pos, int rows,
    const long long* __restrict__ at) {
    const int d = int(threadIdx.x);
    const long long p0 = at ? at[0] : pos;
    const int keep = rows < (idx_block - 1) ? rows : (idx_block - 1);
    const int first = rows - keep;
    for (int t = first; t < rows; ++t) {
        const long long p = p0 + t;
        idx_raw_ring[size_t(p & (kQ4IdxRawRing - 1)) * size_t(idx_dim) + size_t(d)] =
            idx_kraw[size_t(t) * size_t(idx_dim) + size_t(d)];
    }
}

__global__ void q4_idx_store_pool_seqs4_quant_kernel(
    const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
    float* rr0, uint8_t* pl0, float* rr1, uint8_t* pl1,
    float* rr2, uint8_t* pl2, float* rr3, uint8_t* pl3,
    const long long* __restrict__ at, int idx_dim, int idx_block, int n_rot,
    float theta_scale, int sections, float eps, int idx_pool_fmt) {
    __shared__ float s_vec[256];
    __shared__ float s_rot[128];
    __shared__ float s_part[8];
    const int r = int(blockIdx.x);
    const int d = int(threadIdx.x);
    auto pick_rr = [&](int idx) -> float* {
        switch (idx) { case 0: return rr0; case 1: return rr1; case 2: return rr2; default: return rr3; }
    };
    auto pick_pl = [&](int idx) -> uint8_t* {
        switch (idx) { case 0: return pl0; case 1: return pl1; case 2: return pl2; default: return pl3; }
    };
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    float* ring = pick_rr(r);
    uint8_t* pool = pick_pl(r);
    if (!ring || !pool) return;
    int r0 = r;
    while (r0 > 0 && pick_rr(r0 - 1) == ring) --r0;
    const long long p0 = at[2 * r0];
    const float* raw_cur = idx_kraw + size_t(r0) * size_t(idx_dim);
    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = trn - (idx_block - 1);
        const size_t stride = (idx_pool_fmt != 0 && idx_dim == 128)
            ? herd::idx_pool_quant::block_bytes(idx_pool_fmt)
            : (size_t(idx_dim) * sizeof(float));
        pool_and_rope_block_quant(raw_cur, ring, w_k_norm, pool + size_t(b) * stride,
                                  idx_dim, idx_block, n_rot, theta_scale, sections,
                                  p, p0, turn_first, nullptr, eps, idx_pool_fmt, s_vec, s_rot, s_part);
    }
    ring[size_t(p & (kQ4IdxRawRing - 1)) * size_t(idx_dim) + size_t(d)] =
        idx_kraw[size_t(r) * size_t(idx_dim) + size_t(d)];
}

#if !defined(__MUSA_BUILD__)
template <int Fmt>
__global__ void __launch_bounds__(256)
q4_qsa_score_quant_kernel(const float* __restrict__ idx_q, const uint8_t* __restrict__ idx_pool,
                          float* __restrict__ score, int score_stride, int max_blocks,
                          int idx_heads, int idx_dim, int idx_block, long long pos,
                          const long long* __restrict__ at) {
    alignas(16) __shared__ float s_red[8][32];
    constexpr auto kFmt = static_cast<herd::idx_pool_quant::IdxPoolFmt>(Fmt);
    constexpr size_t kBlkBytes = herd::idx_pool_quant::block_bytes(kFmt);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const int t = int(blockIdx.y);
    const bool in_bounds = (b < max_blocks);

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    const bool valid = in_bounds && (b < nv);

    const uint8_t* kb = valid ? (idx_pool + size_t(b) * kBlkBytes) : nullptr;
    const float* qt = idx_q + size_t(t) * size_t(idx_heads) * size_t(idx_dim);
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    const float4 k4 = valid
        ? herd::idx_pool_quant::decode_lane4(kb, lane, kFmt)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        float d = 0.0f;
        if (valid) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + size_t(h) * 128u + size_t(lane) * 4u);
            d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        }
        s_red[warp][lane] = d;
        __syncthreads();
        if (lane == 0 && valid) {
            float r = 0.0f;
            for (int i = 0; i < 32; ++i) r += s_red[warp][i];
            total += (r > 0.0f ? r : 0.0f);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }
    if (in_bounds && lane == 0) {
        score[size_t(t) * size_t(score_stride) + size_t(b)] = valid ? (total * inv_sqrt_d) : -INFINITY;
    }
}
#endif

}  // namespace

void q4_idx_store_pool_quant(const float* idx_kraw, const float* w_k_norm,
                             float* idx_raw_ring, void* idx_pool,
                             int idx_dim, int idx_block, int n_rot,
                             float theta_scale, int sections,
                             int64_t pos, int64_t turn0, int rows, float eps,
                             int idx_pool_fmt, void* stream,
                             const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % 32) != 0) {
        std::fprintf(stderr, "SAW4: invalid q4_idx_store_pool_quant idx_dim=%d\n", idx_dim);
        std::abort();
    }
    auto* pool_u8 = static_cast<uint8_t*>(idx_pool);
    auto st = reinterpret_cast<hipStream_t>(stream);
    if (rows <= kQ4IdxRawRing - idx_block) {
        hipLaunchKernelGGL(q4_idx_store_pool_small_quant_kernel, dim3(unsigned(rows)), dim3(unsigned(idx_dim)), 0, st,
                           idx_kraw, w_k_norm, idx_raw_ring, pool_u8,
                           idx_dim, idx_block, n_rot, theta_scale, sections,
                           static_cast<long long>(pos), static_cast<long long>(turn0),
                           eps, idx_pool_fmt, at, block_axes);
    } else {
        hipLaunchKernelGGL(q4_idx_pool_only_quant_kernel, dim3(unsigned(rows)), dim3(unsigned(idx_dim)), 0, st,
                           idx_kraw, w_k_norm, idx_raw_ring, pool_u8,
                           idx_dim, idx_block, n_rot, theta_scale, sections,
                           static_cast<long long>(pos), static_cast<long long>(turn0),
                           eps, idx_pool_fmt, at, block_axes);
        hipLaunchKernelGGL(q4_idx_save_tail_quant_kernel, dim3(1), dim3(unsigned(idx_dim)), 0, st,
                           idx_kraw, idx_raw_ring, idx_dim, idx_block,
                           static_cast<long long>(pos), rows, at);
    }
    check_launch();
}

void q4_idx_store_pool_seqs_quant(const float* idx_kraw, const float* w_k_norm,
                                  const Q4IdxSeqsPtrs& seqs, const long long* at,
                                  int idx_dim, int idx_block, int n_rot,
                                  float theta_scale, int sections, int rows,
                                  float eps, int idx_pool_fmt, void* stream) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqsPtrs::kMax || idx_dim <= 0 || idx_dim > 256 || (idx_dim % 32) != 0) {
        std::fprintf(stderr, "SAW4: invalid q4_idx_store_pool_seqs_quant arguments\n");
        std::abort();
    }
    auto st = reinterpret_cast<hipStream_t>(stream);
    for (int base = 0; base < rows; ) {
        int chunk = (rows - base) >= 4 ? 4 : (rows - base);
        if (base + chunk < rows && seqs.raw_ring[base + chunk] &&
            seqs.raw_ring[base + chunk] == seqs.raw_ring[base + chunk - 1]) {
            chunk = 3;
        }
        auto rr = [&](int off) -> float* { return off < chunk ? seqs.raw_ring[base + off] : nullptr; };
        auto pl = [&](int off) -> uint8_t* { return off < chunk ? static_cast<uint8_t*>(seqs.pool[base + off]) : nullptr; };
        hipLaunchKernelGGL(q4_idx_store_pool_seqs4_quant_kernel, dim3(unsigned(chunk)), dim3(unsigned(idx_dim)), 0, st,
                           idx_kraw + size_t(base) * size_t(idx_dim), w_k_norm,
                           rr(0), pl(0), rr(1), pl(1), rr(2), pl(2), rr(3), pl(3),
                           at + 2 * base, idx_dim, idx_block, n_rot, theta_scale, sections,
                           eps, idx_pool_fmt);
        check_launch();
        base += chunk;
    }
}

void q4_qsa_score_quant(const float* idx_q, const void* idx_pool,
                        float* score, int score_stride, int max_blocks,
                        int idx_heads, int idx_dim, int idx_block,
                        int64_t pos, int rows, int idx_pool_fmt,
                        void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
#if defined(__MUSA_BUILD__)
    q4_qsa_score_musa(idx_q, static_cast<const float*>(idx_pool), score, score_stride, max_blocks,
                      idx_heads, idx_dim, idx_block, pos, rows, at, stream, idx_pool_fmt);
#else
    if (!idx_q || !idx_pool || !score || score_stride < max_blocks ||
        idx_heads <= 0 || idx_dim != 128 || idx_block <= 0) {
        std::fprintf(stderr, "SAW4: invalid q4_qsa_score_quant arguments\n");
        std::abort();
    }
    const unsigned gx = unsigned((max_blocks + 7) / 8);
    const auto* pool_u8 = static_cast<const uint8_t*>(idx_pool);
    auto st = reinterpret_cast<hipStream_t>(stream);
    if (idx_pool_fmt == 1) {
        hipLaunchKernelGGL((q4_qsa_score_quant_kernel<1>), dim3(gx, unsigned(rows)), dim3(256), 0, st,
                           idx_q, pool_u8, score, score_stride, max_blocks,
                           idx_heads, idx_dim, idx_block, static_cast<long long>(pos), at);
    } else if (idx_pool_fmt == 2) {
        hipLaunchKernelGGL((q4_qsa_score_quant_kernel<2>), dim3(gx, unsigned(rows)), dim3(256), 0, st,
                           idx_q, pool_u8, score, score_stride, max_blocks,
                           idx_heads, idx_dim, idx_block, static_cast<long long>(pos), at);
    } else {
        hipLaunchKernelGGL((q4_qsa_score_quant_kernel<0>), dim3(gx, unsigned(rows)), dim3(256), 0, st,
                           idx_q, pool_u8, score, score_stride, max_blocks,
                           idx_heads, idx_dim, idx_block, static_cast<long long>(pos), at);
    }
    check_launch();
#endif
}

}  // namespace herd::saw4

#if defined(__MUSA_BUILD__)
extern "C" __attribute__((visibility("default"))) void herd_musa_prewarm_qsa_topk_ws(int dev) noexcept {
    herd::saw4::prewarm_qsa_topk_ws(dev);
}
#endif
