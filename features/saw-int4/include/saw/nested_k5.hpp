// Offline K5 reference. This is not a runtime selector or a G64 wire alias.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace herd::saw::nested_k5 {

inline constexpr std::string_view format_name = "Herd-SAW-K5-H16-G64-NestedF16/v1";
inline constexpr std::size_t channels = 256;
inline constexpr std::size_t group_size = 64;
inline constexpr std::size_t groups = channels / group_size;
inline constexpr std::size_t code_bytes = channels * 5 / 8;
inline constexpr std::size_t row_bytes = code_bytes + groups * 2;

using Key = std::array<float, channels>;
using Row = std::array<std::uint8_t, row_bytes>;
using NativeF16Key = std::array<std::uint16_t, channels>;

// Source is one FP32 post-RoPE key. Reject nonfinite intermediate values or
// an unrepresentable base scale. The FP32 butterflies require nearest-even.
[[nodiscard]] bool encode(const Key& input, Row& output) noexcept;

// Output contains native post-RoPE binary16 bit patterns in channel order.
// Reject invalid scale/code patterns and overflow. On any failure, neither
// operation publishes a partial output.
[[nodiscard]] bool decode(const Row& input, NativeF16Key& output) noexcept;

}  // namespace herd::saw::nested_k5
