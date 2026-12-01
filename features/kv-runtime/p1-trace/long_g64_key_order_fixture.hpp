#pragma once

#include "herd_kv/long_g64_tiled_read.hpp"

#include <array>
#include <cmath>
#include <cstdint>

namespace herd::kv::long_g64::key_order_fixture {
inline constexpr std::size_t rows = 3;
inline constexpr unsigned layer = 7;
inline constexpr std::array<std::array<int, rows>, 2> amplitudes{{{{1,-1,2}},{{-1,2,1}}}};
inline constexpr std::array<std::array<int, rows>, 2> vbase{{{{-7,9,18}},{{22,-13,4}}}};
inline constexpr std::array<std::uint16_t,3> vscale_bits{{0x3c00,0x4000,0x3800}};

inline int rotated_code(std::size_t h, std::size_t row, std::size_t ch) noexcept {
    if (ch >= 16) return 0;
    return (h && (ch % 2)) ? -amplitudes[h][row] : amplitudes[h][row];
}
inline auto packed_key(std::size_t h, std::size_t row) noexcept {
    std::array<std::uint8_t, Layout::g64_codes> b{};
    for (std::size_t i = 0; i < b.size(); ++i) {
        const auto lo = static_cast<unsigned>(rotated_code(h,row,2*i)) & 15u;
        const auto hi = static_cast<unsigned>(rotated_code(h,row,2*i+1)) & 15u;
        b[i] = static_cast<std::uint8_t>(lo | (hi << 4));
    }
    return b;
}
inline int value_code(std::size_t h, std::size_t row, std::size_t ch) noexcept {
    return vbase[h][row] + static_cast<int>(ch / 32) - 2 + static_cast<int>(ch % 3);
}
inline std::size_t scale_index(std::size_t h, std::size_t row, std::size_t group) noexcept {
    return (row + 2*h + group) % 3;
}
inline auto packed_value(std::size_t h, std::size_t row) noexcept {
    std::array<std::int8_t, Layout::q8_codes> v{};
    for (std::size_t c = 0; c < v.size(); ++c) v[c] = static_cast<std::int8_t>(value_code(h,row,c));
    return v;
}
inline auto packed_value_scales(std::size_t h, std::size_t row) noexcept {
    std::array<std::uint16_t, Layout::q8_scales/2> v{};
    for (std::size_t g = 0; g < v.size(); ++g) v[g] = vscale_bits[scale_index(h,row,g)];
    return v;
}
inline double expected_value(std::size_t h, std::size_t row, std::size_t ch) noexcept {
    // Decode algebra when reachable scales are 2^0, 2^1 or 2^-1; do not
    // use HALF conversion of the packed witness or the device decoder.
    constexpr int exponents[]{0,1,-1};
    return std::ldexp(static_cast<double>(value_code(h,row,ch)), exponents[scale_index(h,row,ch/32)]);
}
inline double expected_result(std::size_t h, std::size_t end, std::size_t ch,
                              bool swapped_values = false) noexcept {
    double denom = 0, weighted = 0;
    for (std::size_t i = 0; i < end; ++i) {
        // H16 inverse of amplitude times Walsh row h gives 4*amplitude
        // at channel h; both queried components are 4, so dot/16=amplitude.
        const double w = std::exp(static_cast<double>(amplitudes[h][i]));
        const auto vrow = swapped_values && i < 2 ? 1-i : i;
        denom += w;
        weighted += w * expected_value(h,vrow,ch);
    }
    return weighted / denom;
}
inline TiledVector query() noexcept {
    TiledVector q{};
    q[0] = 4;
    q[1] = 4;
    return q;
}
} // namespace herd::kv::long_g64::key_order_fixture
