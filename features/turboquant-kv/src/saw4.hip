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

#include "saw4_musa_prep.cuh"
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

#include "saw4_musa_kernels.cuh"

#include "saw4_non_musa_kernels.cuh"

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
