#pragma once
#include <cstdint>

namespace vision_q4km {
constexpr uint32_t q4k = 12, q6k = 14;
constexpr int block_values = 256;
#ifdef __CUDACC__
#define VISION_HD __host__ __device__
#else
#define VISION_HD
#endif

VISION_HD constexpr int block_bytes(uint32_t type) { return type == q4k ? 144 : type == q6k ? 210 : 0; }

// GGUF stores binary16 fields little-endian, including in its packed blocks.
template<class Half> VISION_HD float value(const uint8_t* b, int i, uint32_t type, Half half) {
    if (type == q4k) {
        const uint8_t* s = b + 4;
        const int j = i / 32;
        const int scale = j < 4 ? s[j] & 63 : (s[j+4] & 15) | ((s[j-4] >> 6) << 4);
        const int min = j < 4 ? s[j+4] & 63 : (s[j+4] >> 4) | ((s[j] >> 6) << 4);
        const int q = (b[16 + (i / 64) * 32 + i % 32] >> (4 * (j % 2))) & 15;
        const float d = half(b[0] | (b[1] << 8)) * scale;
        const float m = half(b[2] | (b[3] << 8)) * min;
        return d * q - m;
    }
    const int part = i / 128, group = (i / 32) % 4, lane = i % 32;
    const int lo = (b[part * 64 + (group % 2) * 32 + lane] >> (4 * (group / 2))) & 15;
    const int hi = (b[128 + part * 32 + lane] >> (2 * group)) & 3;
    return half(b[208] | (b[209] << 8)) * static_cast<int8_t>(b[192 + i / 16]) * ((lo | (hi << 4)) - 32);
}
#undef VISION_HD
} // namespace vision_q4km
