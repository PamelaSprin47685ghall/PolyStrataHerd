#pragma once
// Independent K6V2_H128_V2asym_g32 KV plane layout & checked pack/unpack codec.
// Per 128-dim half-head (146 B total, 9.125 b/el, 1.75x vs FP16):
//   [0..95]    : 96 B packed 6-bit signed K codes (4 x 6b = 24b -> 3 B per 4 elems)
//   [96..97]   :  2 B K half-head scale (fp16-encoded as uint16_t)
//   [98..129]  : 32 B packed 2-bit V codes (4 x 2b = 8b -> 1 B per 4 elems)
//   [130..145] : 16 B V2asym_g32 params (4 groups x {lo: fp16, scale: fp16})
// Physical 256-dim head = 2 x 146 B = 292 B; distinct from K4V4 (264 B/head).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define K6V2_HD __host__ __device__ __forceinline__
#else
#define K6V2_HD inline
#endif

namespace herd::turbo_kv::k6v2 {

constexpr int kHalfDim = 128;
constexpr int kHeadDim = 256;
constexpr int kValGroup = 32;
constexpr int kValGroupsPerHalf = kHalfDim / kValGroup;  // 4

constexpr std::size_t kKeyCodeBytes = 96;
constexpr std::size_t kKeyScaleBytes = 2;
constexpr std::size_t kValCodeBytes = 32;
constexpr std::size_t kValScaleBytes = 16;
constexpr std::size_t kHalfHeadBytes = kKeyCodeBytes + kKeyScaleBytes + kValCodeBytes + kValScaleBytes;  // 146
constexpr std::size_t kHeadBytes = 2 * kHalfHeadBytes;  // 292

static_assert(kHalfHeadBytes == 146, "K6V2 half-head layout must be exactly 146 B");
static_assert(kHeadBytes == 292, "K6V2 physical head layout must be exactly 292 B");

K6V2_HD std::size_t row_bytes(int kv_heads) noexcept {
    return kv_heads > 0 ? static_cast<std::size_t>(kv_heads) * kHeadBytes : 0;
}

K6V2_HD bool checked_half_offset(
    std::size_t token, std::size_t head, int kv_heads, int half,
    std::size_t cap_tokens, std::size_t& out_offset) noexcept {
    if (kv_heads <= 0 || token >= cap_tokens || head >= static_cast<std::size_t>(kv_heads) ||
        (half != 0 && half != 1)) {
        return false;
    }
    const std::size_t rb = static_cast<std::size_t>(kv_heads) * kHeadBytes;
    if (cap_tokens > std::numeric_limits<std::size_t>::max() / rb) return false;
    out_offset = token * rb + head * kHeadBytes + static_cast<std::size_t>(half) * kHalfHeadBytes;
    return true;
}

// Software IEEE-754 binary16 encode/decode (host + device safe, zero extra deps).
K6V2_HD std::uint16_t f32_to_f16_bits(float x) noexcept {
    std::uint32_t f = 0;
    std::memcpy(&f, &x, 4);
    const std::uint32_t sign = (f >> 16) & 0x8000u;
    int exp = static_cast<int>((f >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<std::uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7BFFu);
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

K6V2_HD float f16_bits_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
    const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10) & 0x1Fu;
    std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x03FFu;
    std::uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            std::uint32_t e = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --e; }
            mant &= 0x03FFu;
            f = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}

K6V2_HD void encode_half_head_k6v2(
    const float* k128, const float* v128, std::uint8_t* dst146) noexcept {
    // 1. K6 symmetric per-half-head (codes biased +31 into [0, 62]).
    float amax_k = 0.0f;
    for (int i = 0; i < kHalfDim; ++i) {
        const float a = std::fabs(k128[i]);
        if (a > amax_k) amax_k = a;
    }
    const float ks_raw = (amax_k > 0.0f) ? (amax_k / 31.0f) : 0.0f;
    const std::uint16_t ks_bits = f32_to_f16_bits(ks_raw);
    const float ks = f16_bits_to_f32(ks_bits);
    const float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
    for (int g = 0; g < kHalfDim / 4; ++g) {
        std::uint32_t pack = 0;
        for (int j = 0; j < 4; ++j) {
            int q = static_cast<int>(std::llround(k128[g * 4 + j] * inv_ks));
            if (q > 31) q = 31;
            if (q < -31) q = -31;
            pack |= static_cast<std::uint32_t>(q + 31) << (j * 6);
        }
        dst146[g * 3 + 0] = static_cast<std::uint8_t>(pack & 0xFFu);
        dst146[g * 3 + 1] = static_cast<std::uint8_t>((pack >> 8) & 0xFFu);
        dst146[g * 3 + 2] = static_cast<std::uint8_t>((pack >> 16) & 0xFFu);
    }
    std::memcpy(dst146 + kKeyCodeBytes, &ks_bits, 2);

    // 2. V2 asymmetric per-32 group (4 groups x {lo: f16, scale: f16}).
    std::uint8_t* v_codes = dst146 + kKeyCodeBytes + kKeyScaleBytes;
    std::uint8_t* v_params = v_codes + kValCodeBytes;
    for (int grp = 0; grp < kValGroupsPerHalf; ++grp) {
        const int base = grp * kValGroup;
        float lo = v128[base];
        float hi = v128[base];
        for (int i = 1; i < kValGroup; ++i) {
            const float x = v128[base + i];
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
        const std::uint16_t lo_bits = f32_to_f16_bits(lo);
        const float lo_q = f16_bits_to_f32(lo_bits);
        const float sc_raw = (hi > lo_q) ? ((hi - lo_q) / 3.0f) : 0.0f;
        const std::uint16_t sc_bits = f32_to_f16_bits(sc_raw);
        const float sc_q = f16_bits_to_f32(sc_bits);
        const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
        std::memcpy(v_params + grp * 4 + 0, &lo_bits, 2);
        std::memcpy(v_params + grp * 4 + 2, &sc_bits, 2);
        for (int q4 = 0; q4 < kValGroup / 4; ++q4) {
            std::uint8_t b = 0;
            for (int j = 0; j < 4; ++j) {
                int q = static_cast<int>(std::llround((v128[base + q4 * 4 + j] - lo_q) * inv_sc));
                if (q > 3) q = 3;
                if (q < 0) q = 0;
                b |= static_cast<std::uint8_t>(q << (j * 2));
            }
            v_codes[grp * 8 + q4] = b;
        }
    }
}

K6V2_HD void decode_half_head_k6v2(
    const std::uint8_t* src146, float* k128_out, float* v128_out) noexcept {
    std::uint16_t ks_bits = 0;
    std::memcpy(&ks_bits, src146 + kKeyCodeBytes, 2);
    const float ks = f16_bits_to_f32(ks_bits);
    for (int g = 0; g < kHalfDim / 4; ++g) {
        const std::uint32_t pack =
            static_cast<std::uint32_t>(src146[g * 3 + 0]) |
            (static_cast<std::uint32_t>(src146[g * 3 + 1]) << 8) |
            (static_cast<std::uint32_t>(src146[g * 3 + 2]) << 16);
        for (int j = 0; j < 4; ++j) {
            const int q = static_cast<int>((pack >> (j * 6)) & 0x3Fu) - 31;
            k128_out[g * 4 + j] = static_cast<float>(q) * ks;
        }
    }
    const std::uint8_t* v_codes = src146 + kKeyCodeBytes + kKeyScaleBytes;
    const std::uint8_t* v_params = v_codes + kValCodeBytes;
    for (int grp = 0; grp < kValGroupsPerHalf; ++grp) {
        std::uint16_t lo_bits = 0, sc_bits = 0;
        std::memcpy(&lo_bits, v_params + grp * 4 + 0, 2);
        std::memcpy(&sc_bits, v_params + grp * 4 + 2, 2);
        const float lo_q = f16_bits_to_f32(lo_bits);
        const float sc_q = f16_bits_to_f32(sc_bits);
        const int base = grp * kValGroup;
        for (int q4 = 0; q4 < kValGroup / 4; ++q4) {
            const std::uint8_t b = v_codes[grp * 8 + q4];
            for (int j = 0; j < 4; ++j) {
                const int q = static_cast<int>((b >> (j * 2)) & 0x03u);
                v128_out[base + q4 * 4 + j] = lo_q + static_cast<float>(q) * sc_q;
            }
        }
    }
}

}  // namespace herd::turbo_kv::k6v2
