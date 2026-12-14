#include "saw4_gpu.hpp"

#include <herd_gpu/runtime.hpp>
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
#if !defined(__MUSA_BUILD__)
__device__ __constant__ double kCandMult[3] = {1.0, 0.85, 0.72};
#endif
constexpr double kRmsStepMult = 0.3356;   // Max-1960 optimal uniform step ~ 0.3356 * rms
constexpr int kPeakCandidates = 3;
constexpr int kNumCandidates = kPeakCandidates + 1;

// One 128-thread workgroup per 128-element half-head. Shared memory keeps the WHT
// independent of hardware wave size (wave32 and wave64).
__device__ __forceinline__ void hadamard128(float* v, int lane) {
#if defined(__MUSA_BUILD__)
    // Wave G4: 32-lane warp-shuffle WHT for stages 1,2,4,8,16 (0 barriers) + SMEM for 32,64 (2 barriers vs 7!).
    // Bit-exact (max_abs_diff = 0 verified on mp_21).
    float x = v[lane];
#pragma unroll
    for (int h = 1; h <= 16; h <<= 1) {
        const float peer = __shfl_xor_sync(0xffffffffu, x, h);
        x = (lane & h) ? (peer - x) : (x + peer);
    }
    v[lane] = x;
    __syncthreads();
    {
        const float peer = v[lane ^ 32];
        x = (lane & 32) ? (peer - x) : (x + peer);
    }
    __syncthreads();
    v[lane] = x;
    __syncthreads();
    {
        const float peer = v[lane ^ 64];
        x = (lane & 64) ? (peer - x) : (x + peer);
    }
    v[lane] = x;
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

#if !defined(__MUSA_BUILD__)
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
    if (!isfinite(raw)) atomicOr(&s_bad, 1);
    __syncthreads();

    float y = 0.0f;
    if (s_bad == 0) {
        hadamard128(v, lane);
        y = v[lane] * (kInvSqrt128 * static_cast<float>(kSign2[lane]));
        if (!isfinite(y)) atomicOr(&s_bad, 1);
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
                              int width, int64_t pos, int rows, const long long* at) {
    const int lane = threadIdx.x;
    const int groups = width / kSawGroupDim;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = static_cast<int>(item % groups);
    const int64_t target = (at ? static_cast<int64_t>(*at) : pos) + row;
    if (target < 0) HERD_GPU_TRAP();
    const int64_t group_slot = target * groups + group;
    encode_half<Refine>(input + row * width + group * kSawGroupDim,
                codes + group_slot * kCodesBytesPerGroup,
                scales + group_slot,
                lane);
}

__device__ const RowCaches& row_caches(const RowCaches& caches) { return caches; }
__device__ const RowCaches& row_caches(const RowCaches* caches) { return *caches; }

__device__ __forceinline__ void encode_row_half(const float* input, const RowCaches& caches,
                                                int width, int groups, int64_t row, int group,
                                                const long long* at) {
    const int64_t target = static_cast<int64_t>(at[2 * row]);
    if (target < 0) HERD_GPU_TRAP();
    const int64_t group_slot = target * groups + group;
    encode_half(input + row * width + group * kSawGroupDim,
                static_cast<uint8_t*>(caches.codes[row]) + group_slot * kCodesBytesPerGroup,
                caches.scales[row] + group_slot, threadIdx.x);
}

template<class Caches>
__global__ void encode_rows_kernel(const float* input, Caches source, int width,
                                   int rows, const long long* at) {
    const int groups = width / kSawGroupDim;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    encode_row_half(input, row_caches(source), width, groups, row, static_cast<int>(item % groups), at);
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
                                 int width, int64_t pos, int rows, const long long* at) {
    const int lane = threadIdx.x;
    const int groups = width / kSawGroupDim;
    const int64_t item = blockIdx.x;
    const int64_t row = item / groups;
    if (row >= rows) return;
    const int group = static_cast<int>(item % groups);
    const int64_t target = (at ? static_cast<int64_t>(*at) : pos) + row;
    if (target < 0) HERD_GPU_TRAP();
    const int64_t group_slot = target * groups + group;
    const bool value = blockIdx.y != 0;
    encode_half<false>((value ? v : k) + row * width + group * kSawGroupDim,
                       (value ? v_codes : k_codes) + group_slot * kCodesBytesPerGroup,
                       (value ? v_scales : k_scales) + group_slot,
                       lane);
}

__global__ void encode_kv_rows(const float* k, const float* v, const RowCaches* kc, const RowCaches* vc,
                               int width, const long long* at) {
    const bool value = blockIdx.z != 0;
    encode_row_half(value ? v : k, *(value ? vc : kc), width, width / kSawGroupDim,
                    blockIdx.y, blockIdx.x, at);
}

#if !defined(__MUSA_BUILD__)
__global__ void encode_kv_rows_host(const float* k, const float* v, RowCaches kc, RowCaches vc,
                                    int width, const long long* at) {
    const bool value = blockIdx.z != 0;
    encode_row_half(value ? v : k, value ? vc : kc, width, width / kSawGroupDim,
                    blockIdx.y, blockIdx.x, at);
}
#endif

#if defined(__MUSA_BUILD__)
// Zero-local-memory scalar specializations for MUSA 4.3 Graph capture:
// Passing by-value RowCaches[32] (1024 B) spills to per-thread local memory on mp_21,
// causing musaGraphInstantiateWithFlags to permanently reserve ~232 MiB per graph node!
__global__ void encode_kv_rows_musa1(const float* k, const float* v,
                                     uint8_t* kc0, uint16_t* ks0,
                                     uint8_t* vc0, uint16_t* vs0,
                                     int width, const long long* at) {
    const bool value = blockIdx.z != 0;
    const int groups = width / kSawGroupDim;
    const int64_t target = static_cast<int64_t>(at[0]);
    if (target < 0) HERD_GPU_TRAP();
    const int64_t group_slot = target * groups + blockIdx.x;
    encode_half((value ? v : k) + blockIdx.x * kSawGroupDim,
                (value ? vc0 : kc0) + group_slot * kCodesBytesPerGroup,
                (value ? vs0 : ks0) + group_slot, threadIdx.x);
}

__global__ void encode_kv_rows_musa4(const float* k, const float* v,
                                     uint8_t* kc0, uint16_t* ks0, uint8_t* vc0, uint16_t* vs0,
                                     uint8_t* kc1, uint16_t* ks1, uint8_t* vc1, uint16_t* vs1,
                                     uint8_t* kc2, uint16_t* ks2, uint8_t* vc2, uint16_t* vs2,
                                     uint8_t* kc3, uint16_t* ks3, uint8_t* vc3, uint16_t* vs3,
                                     int width, const long long* at) {
    const bool value = blockIdx.z != 0;
    const int row = static_cast<int>(blockIdx.y);
    const int groups = width / kSawGroupDim;
    const int64_t target = static_cast<int64_t>(at[2 * row]);
    if (target < 0) HERD_GPU_TRAP();
    const int64_t group_slot = target * groups + blockIdx.x;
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
                int64_t pos, int rows, const long long* at, void* stream) {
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
                       static_cast<uint8_t*>(codes), scales, width, pos, rows, at);
    check_launch();
}

void store_rows_impl(const float* input, const RowCaches& caches, int width,
                     int rows, const long long* at, void* stream) {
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
    const int blocks = rows * (width / kSawGroupDim);
    hipLaunchKernelGGL(encode_rows_kernel, dim3(blocks), dim3(kSawGroupDim), 0,
                       reinterpret_cast<hipStream_t>(stream), input, caches, width, rows, at);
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
               int64_t pos, int rows, const long long* at, void* stream) {
    store_impl(input, k_codes, k_scales, width, pos, rows, at, stream);
}

void store_value(const float* input, void* v_codes, uint16_t* v_scales, int width,
                 int64_t pos, int rows, const long long* at, void* stream) {
    store_impl(input, v_codes, v_scales, width, pos, rows, at, stream);
}

void store_key_rows(const float* input, const RowCaches& caches, int width,
                    int rows, const long long* at, void* stream) {
    store_rows_impl(input, caches, width, rows, at, stream);
}

void store_value_rows(const float* input, const RowCaches& caches, int width,
                      int rows, const long long* at, void* stream) {
    store_rows_impl(input, caches, width, rows, at, stream);
}

void store_rows_device(const float* input, const RowCaches* caches, int width,
                       int rows, const long long* at, void* stream) {
    hipLaunchKernelGGL(encode_rows_kernel, dim3(rows * (width / kSawGroupDim)), dim3(kSawGroupDim),
                       0, reinterpret_cast<hipStream_t>(stream), input, caches, width, rows, at);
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
              const long long* at, void* stream) {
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
                       width, pos, rows, at);
    check_launch();
}

void store_kv_rows(const float* k, const float* v, const RowCaches& kc, const RowCaches& vc,
                   int width, int rows, const long long* at, void* stream) {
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
                               width, at + 2 * base);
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
                               width, at + 2 * base);
        }
        check_launch();
    }
    return;
#else
    hipLaunchKernelGGL(encode_kv_rows_host, dim3(width / kSawGroupDim, rows, 2), dim3(kSawGroupDim),
                       0, reinterpret_cast<hipStream_t>(stream), k, v, kc, vc, width, at);
    check_launch();
#endif
}

void store_kv_rows_device(const float* k, const float* v, const RowCaches* kc, const RowCaches* vc,
                          int width, int rows, const long long* at, void* stream) {
    hipLaunchKernelGGL(encode_kv_rows, dim3(width / kSawGroupDim, rows, 2), dim3(kSawGroupDim),
                       0, reinterpret_cast<hipStream_t>(stream), k, v, kc, vc, width, at);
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
    uint8_t s_q[2][kSawGroupDim]) {
    if (bad_flag != 0) y = 0.0f;

    float pk = fabsf(y);
    float sq = y * y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        pk = fmaxf(pk, __shfl_xor_sync(0xffffffffu, pk, off));
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    if ((lane & 31) == 0) {
        s_wpk[sub][lane >> 5] = pk;
        s_wss[sub][lane >> 5] = sq;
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
#pragma unroll
    for (int c = 0; c < kNumCandidates; ++c) {
        const float stored = __half2float(__ushort_as_half(cand_bits[sub][c]));
        const int qi = quantize_s4(y, stored);
        const float diff = y - static_cast<float>(qi) * stored;
        float e = diff * diff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
        if ((lane & 31) == 0) s_werr[sub][c][warp] = e;
    }
    __syncthreads();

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
    uint8_t s_q[2][kSawGroupDim]) {
    const size_t slot = size_t(row_p & 127);
    const uint16_t bits = hot_plane[(slot * size_t(kv_heads) + size_t(kvh)) * 256u + size_t(tid)];
    if (tid < 2) s_bad[tid] = 0;
    __syncthreads();
    const float y = __half2float(__ushort_as_half(bits));
    if (!isfinite(y)) atomicOr(&s_bad[sub], 1);
    __syncthreads();
    saw4_encode_y_256(y, s_bad[sub], codes_base, scales_base, kv_heads, kvh, row_p, sub, lane,
                      s_wpk, s_wss, s_werr, cand_bits, s_scale_bits, s_q);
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
    uint16_t* __restrict__ hot_v = nullptr) {
    constexpr int kKvEnd = N_HEAD + 2 * N_KV;
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;

    if constexpr (MODE == 0 || MODE == 1) {
    if (blk < N_HEAD) {
        const float* xr = qg_row + size_t(blk) * 512u;
        const float xval = xr[tid];
        float ss = xval * xval;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if ((tid & 31) == 0) sm.sw_r[tid >> 5] = ss;
        __syncthreads();
        ss = ((sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3])) +
             ((sm.sw_r[4] + sm.sw_r[5]) + (sm.sw_r[6] + sm.sw_r[7]));
        const float scale = 1.0f / sqrtf(ss * (1.0f / 256.0f) + eps);
        const int half = n_rot >> 1;
        float val;
        if (tid >= n_rot) {
            val = q_norm ? (xval * scale * q_norm[tid]) : (xval * scale);
        } else {
            const int j = (tid < half) ? tid : (tid - half);
            const float theta = float(turn_pos) * powf(theta_scale, float(j));
            const float x0 = q_norm ? (xr[j] * scale * q_norm[j]) : (xr[j] * scale);
            const float x1 = q_norm ? (xr[j + half] * scale * q_norm[j + half]) : (xr[j + half] * scale);
            float s, c;
            sincosf(theta, &s, &c);
            val = (tid < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }

        float x = val * static_cast<float>(kSign1[lane]);
#pragma unroll
        for (int h = 1; h <= 16; h <<= 1) {
            const float peer = __shfl_xor_sync(0xffffffffu, x, h);
            x = (lane & h) ? (peer - x) : (x + peer);
        }
        sm.sv[sub][lane] = x;
        __syncthreads();
        {
            const float peer = sm.sv[sub][lane ^ 32];
            x = (lane & 32) ? (peer - x) : (x + peer);
        }
        __syncthreads();
        sm.sv[sub][lane] = x;
        __syncthreads();
        {
            const float peer = sm.sv[sub][lane ^ 64];
            x = (lane & 64) ? (peer - x) : (x + peer);
        }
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
            float ss = xval * xval;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if ((tid & 31) == 0) sm.sw_r[tid >> 5] = ss;
            __syncthreads();
            ss = ((sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3])) +
                 ((sm.sw_r[4] + sm.sw_r[5]) + (sm.sw_r[6] + sm.sw_r[7]));
            const float scale = 1.0f / sqrtf(ss * (1.0f / 256.0f) + eps);
            const int half = n_rot >> 1;
            if (tid >= n_rot) {
                raw = k_norm ? (xval * scale * k_norm[tid]) : (xval * scale);
            } else {
                const int j = (tid < half) ? tid : (tid - half);
                const float theta = float(turn_pos) * powf(theta_scale, float(j));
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
        if (!isfinite(raw)) atomicOr(&sm.s_bad[sub], 1);
        float x = isfinite(raw) ? (raw * static_cast<float>(kSign1[lane])) : 0.0f;
#pragma unroll
        for (int h = 1; h <= 16; h <<= 1) {
            const float peer = __shfl_xor_sync(0xffffffffu, x, h);
            x = (lane & h) ? (peer - x) : (x + peer);
        }
        sm.sv[sub][lane] = x;
        __syncthreads();
        {
            const float peer = sm.sv[sub][lane ^ 32];
            x = (lane & 32) ? (peer - x) : (x + peer);
        }
        __syncthreads();
        sm.sv[sub][lane] = x;
        __syncthreads();
        {
            const float peer = sm.sv[sub][lane ^ 64];
            x = (lane & 64) ? (peer - x) : (x + peer);
        }
        float y = x * (kInvSqrt128 * static_cast<float>(kSign2[lane]));
        if (!isfinite(y)) atomicOr(&sm.s_bad[sub], 1);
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
                    saw4_encode_hot_row_256(hot_plane, dst_codes_base, dst_scales_base,
                                            /*kv_heads=*/N_KV, kvh, blk_start + i,
                                            tid, sub, lane,
                                            sm.s_bad, sm.s_wpk, sm.s_wss, sm.s_werr,
                                            sm.cand_bits, sm.s_scale_bits, sm.s_q);
                    __syncthreads();
                }
                // Wave M10-M2 + M10-N1: Archive the 64th (current) row directly from register hbits & cur_bad
                // (avoids const __restrict__ read-back aliasing on hot_plane[slot], avoids sm.s_bad
                // clobber from i=0..62, and folds FP16 overflow |y| > 65504.0f -> +-Inf into sm.s_bad[sub]
                // across lanes to stay 0-ULP identical to saw4_encode_hot_row_256).
                if (lane == 0) sm.s_bad[sub] = cur_bad;
                __syncthreads();
                const float y63 = (cur_bad != 0) ? 0.0f : __half2float(__ushort_as_half(hbits));
                if (!isfinite(y63)) atomicOr(&sm.s_bad[sub], 1);
                __syncthreads();
                saw4_encode_y_256(y63, sm.s_bad[sub], dst_codes_base, dst_scales_base,
                                  /*kv_heads=*/N_KV, kvh, target_pos, sub, lane,
                                  sm.s_wpk, sm.s_wss, sm.s_werr,
                                  sm.cand_bits, sm.s_scale_bits, sm.s_q);
                __syncthreads();
            }
            return;
        }
        } else {
        saw4_encode_y_256(y, sm.s_bad[sub], dst_codes_base, dst_scales_base,
                          /*kv_heads=*/N_KV, kvh, target_pos, sub, lane,
                          sm.s_wpk, sm.s_wss, sm.s_werr, sm.cand_bits, sm.s_scale_bits, sm.s_q);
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
            float ss = m * m;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if ((tid & 31) == 0) sm.sw_r[tid >> 5] = ss;
            __syncthreads();
            const float total_ss = (sm.sw_r[0] + sm.sw_r[1]) + (sm.sw_r[2] + sm.sw_r[3]);
            if (tid < kIdxDim) {
                const float inv = rsqrtf(total_ss * (1.0f / float(kIdxDim)) + eps);
                sm.sv[0][tid] = m * inv * idx_k_norm[tid];
            }
            __syncthreads();
            const long long b = target_pos / idx_block;
            float* dst_pool = idx_pool + size_t(b) * kIdxDim;
            const int half = n_rot >> 1;
            if (tid < half) {
                const long long turn_first = turn_pos - (idx_block - 1);
                const float theta = float(turn_first) * powf(theta_scale, float(tid));
                float s, c;
                sincosf(theta, &s, &c);
                const float x0 = sm.sv[0][tid], x1 = sm.sv[0][tid + half];
                dst_pool[tid] = x0 * c - x1 * s;
                dst_pool[tid + half] = x0 * s + x1 * c;
            } else if (tid >= n_rot && tid < kIdxDim) {
                dst_pool[tid] = sm.sv[0][tid];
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
                         uint16_t* __restrict__ hot_v) {
    __shared__ Q4Prep5in1Smem sm;
    const long long p = at ? at[0] : pos;
    const long long trn = at ? at[1] : turn0;
    q4_prep_5in1_body<USE_HOT, 0, N_HEAD, N_KV>(sm, qg, kraw, vraw, q_norm, k_norm, q_out,
                                                k_codes, k_scales, v_codes, v_scales,
                                                idx_kraw, idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                                                n_rot, theta_scale, p, p, trn, eps, hot_k, hot_v);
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
                                uint16_t* __restrict__ hot_v) {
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
                    n_rot, theta_scale, p, p, trn, eps, hot_k, hot_v);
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
                n_rot, theta_scale, p, p, trn, eps, nullptr, nullptr);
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
                n_rot, theta_scale, p, p0_idx, trn, eps, nullptr, nullptr);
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
                                     const long long* __restrict__ at) {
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
        n_rot, theta_scale, p, p0_idx, trn, eps);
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
                                    const long long* __restrict__ at) {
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
        n_rot, theta_scale, p, p0_idx, trn, eps);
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

    saw4_encode_hot_row_256(is_v ? hot_v : hot_k,
                            is_v ? v_codes : k_codes,
                            is_v ? v_scales : k_scales,
                            kv_heads, kvh, target_pos, tid, sub, lane,
                            s_bad, s_wpk, s_wss, s_werr, cand_bits, s_scale_bits, s_q);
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
    if (!isfinite(raw)) atomicOr(&s_bad[sub], 1);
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
    if (!isfinite(y)) atomicOr(&s_bad[sub], 1);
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
                       int n_head, int n_kv) {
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
            eps, at, kHot ? hot_k : nullptr, kHot ? hot_v : nullptr);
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
                              int n_head, int n_kv) {
    const bool is_half = q4_prep5in1_is_half_heads(n_head, n_kv, "q4_prep_5in1_window_musa");
    if (rows <= 0 || rows > 8) return;
    if (rows == 1) {
        q4_prep_5in1_musa(qg, kraw, vraw, q_norm, k_norm, q_out,
                          k_codes, k_scales, v_codes, v_scales,
                          idx_kraw, idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                          n_rot, theta_scale, pos, turn0, eps, at, stream, hot_k, hot_v,
                          n_head, n_kv);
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
            rows, eps, at, kHot ? hot_k : nullptr, kHot ? hot_v : nullptr);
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
                                   int n_head, int n_kv) {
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
            idx_block, n_rot, theta_scale, eps, at);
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
                                 int n_head, int n_kv) {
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
                has_idx ? idx_block : 0, n_rot, theta_scale, eps, at + 2 * base);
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

}  // namespace herd::saw4
