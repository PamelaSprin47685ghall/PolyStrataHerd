#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__MUSACC__)
#include <musa_fp16.h>
#elif defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_fp16.h>
#elif defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__) || defined(__HIP__)
#define HERD_IDX_QUANT_HD __host__ __device__
#define HERD_IDX_QUANT_D __device__
#else
#define HERD_IDX_QUANT_HD
#define HERD_IDX_QUANT_D
#endif

namespace herd::idx_pool_quant {

enum class IdxPoolFmt : int {
    kFp32 = 0,
    kQ4G32 = 1,
    kQ8G16 = 2,
};

constexpr int kIdxDim = 128;
constexpr int kQ4GroupSize = 32;
constexpr int kQ4Groups = kIdxDim / kQ4GroupSize;  // 4
constexpr int kQ8GroupSize = 16;
constexpr int kQ8Groups = kIdxDim / kQ8GroupSize;  // 8

constexpr size_t kFp32BlockBytes = 512;  // 128 * 4
constexpr size_t kQ4G32BlockBytes = 80;  // 64 B packed u4 + 8 B f16 scales + 8 B f16 mins
constexpr size_t kQ8G16BlockBytes = 144; // 128 B i8 + 16 B f16 scales

HERD_IDX_QUANT_HD inline constexpr size_t block_bytes(IdxPoolFmt fmt) noexcept {
    switch (fmt) {
        case IdxPoolFmt::kQ4G32: return kQ4G32BlockBytes;
        case IdxPoolFmt::kQ8G16: return kQ8G16BlockBytes;
        case IdxPoolFmt::kFp32:
        default: return kFp32BlockBytes;
    }
}

HERD_IDX_QUANT_HD inline constexpr size_t block_bytes(int fmt) noexcept {
    return block_bytes(static_cast<IdxPoolFmt>(fmt));
}

inline IdxPoolFmt parse_env_fmt(int max_context = 0) noexcept {
    const char* v = std::getenv("HERD_IDX_POOL_FMT");
    if (v && v[0] != '\0') {
        if (std::strcmp(v, "fp32") == 0 || std::strcmp(v, "FP32") == 0 || std::strcmp(v, "0") == 0)
            return IdxPoolFmt::kFp32;
        if (std::strcmp(v, "q4") == 0 || std::strcmp(v, "Q4") == 0 ||
            std::strcmp(v, "q4g32") == 0 || std::strcmp(v, "1") == 0)
            return IdxPoolFmt::kQ4G32;
        if (std::strcmp(v, "q8") == 0 || std::strcmp(v, "Q8") == 0 ||
            std::strcmp(v, "q8g16") == 0 || std::strcmp(v, "2") == 0)
            return IdxPoolFmt::kQ8G16;
        // "auto" or unrecognized -> fall through to default policy.
    }
#if defined(__MUSA_BUILD__)
    return (max_context > 16384) ? IdxPoolFmt::kQ4G32 : IdxPoolFmt::kFp32;
#else
    (void)max_context;
    return IdxPoolFmt::kFp32;
#endif
}

// Host + device pure IEEE-754 binary16 conversion (round-to-nearest-even).
HERD_IDX_QUANT_HD inline uint16_t float_to_f16(float x) noexcept {
    uint32_t bits = 0;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || defined(__MUSA_ARCH__)
    bits = __float_as_uint(x);
#else
    std::memcpy(&bits, &x, sizeof(bits));
#endif
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits >= 0x7F800000u) {
        // Inf or NaN
        const uint32_t mant = bits & 0x007FFFFFu;
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
    }
    if (abs_bits > 0x477FEFFFu) {
        // Overflow -> Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_bits < 0x38800000u) {
        // Subnormal or underflow to zero
        if (abs_bits < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const int exp = static_cast<int>((abs_bits >> 23) & 0xFFu) - 127;
        const uint32_t mant = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const int shift = -14 - exp;  // in [1..11]
        const uint32_t half_lsb = 1u << (shift + 12);
        const uint32_t mask = (1u << (shift + 13)) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t h_mant = mant >> (shift + 13);
        if (rem > half_lsb || (rem == half_lsb && (h_mant & 1u))) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }
    const uint32_t exp = ((abs_bits >> 23) - 112u);
    const uint32_t mant = abs_bits & 0x007FFFFFu;
    const uint32_t rem = mant & 0x00001FFFu;
    uint32_t h = (exp << 10) | (mant >> 13);
    if (rem > 0x00001000u || (rem == 0x00001000u && (h & 1u))) {
        ++h;
    }
    return static_cast<uint16_t>(sign | h);
}

HERD_IDX_QUANT_HD inline float f16_to_float(uint16_t h) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || defined(__MUSA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

HERD_IDX_QUANT_HD inline int round_nearest_sym(float v) noexcept {
    return (v >= 0.0f) ? static_cast<int>(floorf(v + 0.5f))
                       : -static_cast<int>(floorf(-v + 0.5f));
}

inline void encode_block_128_host(const float* src, uint8_t* dst, IdxPoolFmt fmt) noexcept {
    if (fmt == IdxPoolFmt::kFp32) {
        std::memcpy(dst, src, kFp32BlockBytes);
        return;
    }
    if (fmt == IdxPoolFmt::kQ4G32) {
        uint8_t* scales_dst = dst + 64;
        uint8_t* mins_dst = dst + 72;
        for (int g = 0; g < kQ4Groups; ++g) {
            const float* xg = src + g * kQ4GroupSize;
            float vmin = xg[0];
            float vmax = xg[0];
            bool bad = !std::isfinite(xg[0]);
            for (int i = 1; i < kQ4GroupSize; ++i) {
                const float v = xg[i];
                if (!std::isfinite(v)) { bad = true; break; }
                if (v < vmin) vmin = v;
                if (v > vmax) vmax = v;
            }
            if (bad) {
                const uint16_t zero = 0;
                std::memcpy(scales_dst + g * 2, &zero, 2);
                std::memcpy(mins_dst + g * 2, &zero, 2);
                std::memset(dst + g * 16, 0, 16);
                continue;
            }
            const float vmin_c = vmin < -65504.0f ? -65504.0f : (vmin > 65504.0f ? 65504.0f : vmin);
            const uint16_t mn_h = float_to_f16(vmin_c);
            const float mn = f16_to_float(mn_h);
            const float span = vmax - mn;
            const float raw_s = span > 1e-30f ? (span * (1.0f / 15.0f)) : 0.0f;
            const uint16_t s_h = float_to_f16(raw_s > 65504.0f ? 65504.0f : raw_s);
            const float s = f16_to_float(s_h);
            const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
            std::memcpy(scales_dst + g * 2, &s_h, 2);
            std::memcpy(mins_dst + g * 2, &mn_h, 2);
            uint8_t* out = dst + g * 16;
            for (int i = 0; i < 16; ++i) {
                int q0 = static_cast<int>(floorf((xg[2 * i] - mn) * inv_s + 0.5f));
                int q1 = static_cast<int>(floorf((xg[2 * i + 1] - mn) * inv_s + 0.5f));
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                out[i] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
        return;
    }
    // IdxPoolFmt::kQ8G16
    uint8_t* scales_dst = dst + 128;
    for (int g = 0; g < kQ8Groups; ++g) {
        const float* xg = src + g * kQ8GroupSize;
        float amax = 0.0f;
        bool bad = false;
        for (int i = 0; i < kQ8GroupSize; ++i) {
            const float v = xg[i];
            if (!std::isfinite(v)) { bad = true; break; }
            const float av = fabsf(v);
            if (av > amax) amax = av;
        }
        if (bad) {
            const uint16_t zero = 0;
            std::memcpy(scales_dst + g * 2, &zero, 2);
            std::memset(dst + g * kQ8GroupSize, 0, kQ8GroupSize);
            continue;
        }
        const float raw_s = amax > 1e-30f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const uint16_t s_h = float_to_f16(raw_s > 65504.0f ? 65504.0f : raw_s);
        const float s = f16_to_float(s_h);
        const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
        std::memcpy(scales_dst + g * 2, &s_h, 2);
        int8_t* out = reinterpret_cast<int8_t*>(dst + g * kQ8GroupSize);
        for (int i = 0; i < kQ8GroupSize; ++i) {
            int q = round_nearest_sym(xg[i] * inv_s);
            if (q < -127) q = -127; else if (q > 127) q = 127;
            out[i] = static_cast<int8_t>(q);
        }
    }
}

inline void decode_block_128_host(const uint8_t* src, float* dst, IdxPoolFmt fmt) noexcept {
    if (fmt == IdxPoolFmt::kFp32) {
        std::memcpy(dst, src, kFp32BlockBytes);
        return;
    }
    if (fmt == IdxPoolFmt::kQ4G32) {
        for (int g = 0; g < kQ4Groups; ++g) {
            uint16_t s_h = 0, mn_h = 0;
            std::memcpy(&s_h, src + 64 + g * 2, 2);
            std::memcpy(&mn_h, src + 72 + g * 2, 2);
            const float s = f16_to_float(s_h);
            const float mn = f16_to_float(mn_h);
            const uint8_t* in = src + g * 16;
            float* out = dst + g * kQ4GroupSize;
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = in[i];
                out[2 * i] = fmaf(static_cast<float>(byte & 0xFu), s, mn);
                out[2 * i + 1] = fmaf(static_cast<float>(byte >> 4), s, mn);
            }
        }
        return;
    }
    // IdxPoolFmt::kQ8G16
    for (int g = 0; g < kQ8Groups; ++g) {
        uint16_t s_h = 0;
        std::memcpy(&s_h, src + 128 + g * 2, 2);
        const float s = f16_to_float(s_h);
        const int8_t* in = reinterpret_cast<const int8_t*>(src + g * kQ8GroupSize);
        float* out = dst + g * kQ8GroupSize;
        for (int i = 0; i < kQ8GroupSize; ++i) {
            out[i] = static_cast<float>(in[i]) * s;
        }
    }
}

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__) || defined(__HIP__)

// Zero-barrier, zero-SMEM, zero-shfl device encoder from already-synced 128-float SMEM buffer.
// Safe to call from any CTA with >= 128 threads (or even inside a block-uniform branch).
__device__ __forceinline__ void encode_block_128_smem(
    const float* __restrict__ s_vec, uint8_t* __restrict__ dst_blk,
    int tid, IdxPoolFmt fmt) noexcept {
    if (fmt == IdxPoolFmt::kFp32) {
        if (tid < kIdxDim) {
            reinterpret_cast<float*>(dst_blk)[tid] = s_vec[tid];
        }
        return;
    }
    if (fmt == IdxPoolFmt::kQ4G32) {
        if (tid < kQ4Groups) {
            const int g = tid;
            const float* xg = s_vec + g * kQ4GroupSize;
            float vmin = xg[0];
            float vmax = xg[0];
            bool bad = !isfinite(xg[0]);
            for (int i = 1; i < kQ4GroupSize; ++i) {
                const float v = xg[i];
                if (!isfinite(v)) { bad = true; break; }
                if (v < vmin) vmin = v;
                if (v > vmax) vmax = v;
            }
            uint8_t* out = dst_blk + g * 16;
            uint16_t* s_ptr = reinterpret_cast<uint16_t*>(dst_blk + 64) + g;
            uint16_t* m_ptr = reinterpret_cast<uint16_t*>(dst_blk + 72) + g;
            if (bad) {
                *s_ptr = 0u;
                *m_ptr = 0u;
                for (int i = 0; i < 16; ++i) out[i] = 0u;
                return;
            }
            const float vmin_c = vmin < -65504.0f ? -65504.0f : (vmin > 65504.0f ? 65504.0f : vmin);
            const uint16_t mn_h = float_to_f16(vmin_c);
            const float mn = f16_to_float(mn_h);
            const float span = vmax - mn;
            const float raw_s = span > 1e-30f ? (span * (1.0f / 15.0f)) : 0.0f;
            const uint16_t s_h = float_to_f16(raw_s > 65504.0f ? 65504.0f : raw_s);
            const float s = f16_to_float(s_h);
            const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
            *s_ptr = s_h;
            *m_ptr = mn_h;
            for (int i = 0; i < 16; ++i) {
                int q0 = static_cast<int>(floorf((xg[2 * i] - mn) * inv_s + 0.5f));
                int q1 = static_cast<int>(floorf((xg[2 * i + 1] - mn) * inv_s + 0.5f));
                q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                out[i] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
        return;
    }
    // IdxPoolFmt::kQ8G16
    if (tid < kQ8Groups) {
        const int g = tid;
        const float* xg = s_vec + g * kQ8GroupSize;
        float amax = 0.0f;
        bool bad = false;
        for (int i = 0; i < kQ8GroupSize; ++i) {
            const float v = xg[i];
            if (!isfinite(v)) { bad = true; break; }
            const float av = fabsf(v);
            if (av > amax) amax = av;
        }
        int8_t* out = reinterpret_cast<int8_t*>(dst_blk + g * kQ8GroupSize);
        uint16_t* s_ptr = reinterpret_cast<uint16_t*>(dst_blk + 128) + g;
        if (bad) {
            *s_ptr = 0u;
            for (int i = 0; i < kQ8GroupSize; ++i) out[i] = 0;
            return;
        }
        const float raw_s = amax > 1e-30f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const uint16_t s_h = float_to_f16(raw_s > 65504.0f ? 65504.0f : raw_s);
        const float s = f16_to_float(s_h);
        const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
        *s_ptr = s_h;
        for (int i = 0; i < kQ8GroupSize; ++i) {
            int q = round_nearest_sym(xg[i] * inv_s);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            out[i] = static_cast<int8_t>(q);
        }
    }
}

__device__ __forceinline__ float4 decode_lane4(
    const uint8_t* __restrict__ blk, int lane, IdxPoolFmt fmt) noexcept {
    if (fmt == IdxPoolFmt::kFp32) {
        return *reinterpret_cast<const float4*>(blk + size_t(lane) * 16u);
    }
    if (fmt == IdxPoolFmt::kQ4G32) {
        const int g = lane >> 3;
        const float s = f16_to_float(reinterpret_cast<const uint16_t*>(blk + 64)[g]);
        const float mn = f16_to_float(reinterpret_cast<const uint16_t*>(blk + 72)[g]);
        const uint16_t packed = reinterpret_cast<const uint16_t*>(blk)[lane];
        return make_float4(
            fmaf(static_cast<float>(packed & 0xFu), s, mn),
            fmaf(static_cast<float>((packed >> 4) & 0xFu), s, mn),
            fmaf(static_cast<float>((packed >> 8) & 0xFu), s, mn),
            fmaf(static_cast<float>((packed >> 12) & 0xFu), s, mn));
    }
    // IdxPoolFmt::kQ8G16
    const int g = lane >> 2;
    const float s = f16_to_float(reinterpret_cast<const uint16_t*>(blk + 128)[g]);
    const uint32_t packed = reinterpret_cast<const uint32_t*>(blk)[lane];
    const int8_t q0 = static_cast<int8_t>(packed & 0xFFu);
    const int8_t q1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
    const int8_t q2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
    const int8_t q3 = static_cast<int8_t>(packed >> 24);
    return make_float4(
        static_cast<float>(q0) * s,
        static_cast<float>(q1) * s,
        static_cast<float>(q2) * s,
        static_cast<float>(q3) * s);
}

__device__ __forceinline__ float decode_elem(
    const uint8_t* __restrict__ blk, int elem, IdxPoolFmt fmt) noexcept {
    if (fmt == IdxPoolFmt::kFp32) {
        return reinterpret_cast<const float*>(blk)[elem];
    }
    if (fmt == IdxPoolFmt::kQ4G32) {
        const int g = elem >> 5;
        const float s = f16_to_float(reinterpret_cast<const uint16_t*>(blk + 64)[g]);
        const float mn = f16_to_float(reinterpret_cast<const uint16_t*>(blk + 72)[g]);
        const uint8_t byte = blk[elem >> 1];
        const int q = (elem & 1) ? int(byte >> 4) : int(byte & 0xFu);
        return fmaf(static_cast<float>(q), s, mn);
    }
    // IdxPoolFmt::kQ8G16
    const int g = elem >> 4;
    const float s = f16_to_float(reinterpret_cast<const uint16_t*>(blk + 128)[g]);
    return static_cast<float>(reinterpret_cast<const int8_t*>(blk)[elem]) * s;
}

#endif  // device

}  // namespace herd::idx_pool_quant

#undef HERD_IDX_QUANT_HD
#undef HERD_IDX_QUANT_D
