#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace herd::saw {
// Explicit representation choices. Scale bytes in PackedRow are little-endian.
enum class Scale : std::uint8_t { f16, f32 };
enum class Domain : std::uint8_t { post_rope, rotated_post_rope, value, rotated_value };
struct Format {
    std::size_t hadamard = 16;
    std::size_t group = 256;
    Scale scale = Scale::f16;
};
struct PackedRow {
    Format format;
    Domain domain;
    std::vector<std::uint8_t> codes;
    std::vector<std::uint8_t> scales;
};
void validate_format(const Format& format, std::size_t channels);
std::vector<double> wht(const std::vector<double>& row, std::size_t block);
// Encodes a row already in the named domain.
PackedRow encode(const std::vector<double>& row, const Format& format, Domain domain);
PackedRow encode_key(const std::vector<double>& post_rope, const Format& format);
PackedRow encode_value(const std::vector<double>& value, const Format& format, bool rotate);
std::vector<double> decode(const PackedRow& row);
}  // namespace herd::saw
