#include "saw/nested_k5.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>

namespace herd::saw::nested_k5 {
namespace {

static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<float>::digits == 24 &&
              std::numeric_limits<float>::max_exponent == 128);
static_assert(std::numeric_limits<double>::digits >= 53);

constexpr unsigned max_half = 0x7bff;
constexpr float overflow_half_midpoint = 65520.f;

float expand_positive_half(unsigned bits) noexcept {
    const unsigned exponent = bits >> 10;
    const unsigned fraction = bits & 1023;
    if (!exponent) return std::ldexp(static_cast<float>(fraction), -24);
    return std::ldexp(static_cast<float>(1024 + fraction), static_cast<int>(exponent) - 25);
}

// Find the exact nearest finite half lattice value. Work against the
// original FP32 value rather than first dividing peak by seven, which can
// manufacture a fake midpoint through double rounding. Adjacent half
// values, their midpoint, and the product of that midpoint with seven are
// exactly representable in binary64; the endpoint overflow tie is separate.
unsigned nearest_half(float value, unsigned multiplier) noexcept {
    unsigned lo = 0, hi = max_half;
    while (lo < hi) {
        const unsigned low_bits = lo + (hi - lo) / 2;
        const double boundary =
            (static_cast<double>(expand_positive_half(low_bits)) +
             expand_positive_half(low_bits + 1)) * (0.5 * multiplier);
        if (value < boundary || (value == boundary && !(low_bits & 1))) hi = low_bits;
        else lo = low_bits + 1;
    }
    return lo;
}

bool hadamard(Key& row) noexcept {
    // Exactly the G64 GPU butterfly orientation: for the high lane use
    // low minus high, rather than high minus low. Every operation stays
    // within an H16 block and rounds to FP32 before the next stage.
    for (std::size_t width = 1; width < 16; width *= 2)
        for (std::size_t base = 0; base < channels; base += 2 * width)
            for (std::size_t lane = 0; lane < width; ++lane) {
                const float a = row[base + lane];
                const float b = row[base + lane + width];
                row[base + lane] = a + b;
                row[base + lane + width] = a - b;
            }
    for (float& value : row) {
        value *= .25f;
        if (!std::isfinite(value)) return false;
    }
    return true;
}

int nearest_code(float value, float step) noexcept {
    const float magnitude = std::fabs(value);
    // Only [0,14], never convert an unbounded quotient to int. Comparison
    // to the half-step thresholds is exact for a half-derived scale and
    // these small integer/half-integer multipliers.
    int lo = 0, hi = 14;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        const float boundary = (static_cast<float>(mid) + .5f) * step;
        if (magnitude < boundary || (magnitude == boundary && !(mid & 1))) hi = mid;
        else lo = mid + 1;
    }
    return value < 0.f ? -lo : lo;
}

}  // namespace

bool encode(const Key& input, Row& output) noexcept {
    if (std::fegetround() != FE_TONEAREST ||
        !std::all_of(input.begin(), input.end(), [](float x) { return std::isfinite(x); }))
        return false;
    auto rotated = input;
    if (!hadamard(rotated)) return false;

    Row row{};
    for (std::size_t group = 0; group < groups; ++group) {
        const std::size_t base = group * group_size;
        float peak = 0;
        for (std::size_t i = base; i < base + group_size; ++i)
            peak = std::max(peak, std::fabs(rotated[i]));
        if (peak >= 7.f * overflow_half_midpoint) return false;
        const unsigned scale = peak == 0.f ? 0x3c00u : std::max(1u, nearest_half(peak, 7));
        const std::size_t scale_off = code_bytes + group * 2;
        row[scale_off] = static_cast<std::uint8_t>(scale & 255u);
        row[scale_off + 1] = static_cast<std::uint8_t>(scale >> 8);
        const float step = .5f * expand_positive_half(scale);
        for (std::size_t i = base; i < base + group_size; i += 8) {
            std::uint64_t word = 0;
            for (unsigned lane = 0; lane < 8; ++lane) {
                const auto code = static_cast<unsigned>(nearest_code(rotated[i + lane], step));
                word |= static_cast<std::uint64_t>(code & 31u) << (5 * lane);
            }
            for (unsigned byte = 0; byte < 5; ++byte)
                row[i / 8 * 5 + byte] = static_cast<std::uint8_t>(word >> (8 * byte));
        }
    }
    output = row;
    return true;
}

bool decode(const Row& input, NativeF16Key& output) noexcept {
    if (std::fegetround() != FE_TONEAREST) return false;
    Key rotated{};
    for (std::size_t group = 0; group < groups; ++group) {
        const std::size_t scale_off = code_bytes + group * 2;
        const unsigned scale = static_cast<unsigned>(input[scale_off]) |
                               (static_cast<unsigned>(input[scale_off + 1]) << 8);
        if (scale == 0 || scale > max_half) return false;
        const float step = .5f * expand_positive_half(scale);
        const std::size_t base = group * group_size;
        for (std::size_t i = base; i < base + group_size; i += 8) {
            std::uint64_t word = 0;
            for (unsigned byte = 0; byte < 5; ++byte)
                word |= static_cast<std::uint64_t>(input[i / 8 * 5 + byte]) << (8 * byte);
            for (unsigned lane = 0; lane < 8; ++lane) {
                const int w = static_cast<int>((word >> (5 * lane)) & 31u);
                const int code = w < 16 ? w : w - 32;
                if (code < -14 || code > 14) return false;
                rotated[i + lane] = static_cast<float>(code) * step;
            }
        }
    }
    if (!hadamard(rotated)) return false;

    NativeF16Key result{};
    for (std::size_t i = 0; i < channels; ++i) {
        const float magnitude = std::fabs(rotated[i]);
        if (magnitude >= overflow_half_midpoint) return false;
        const unsigned sign = std::signbit(rotated[i]) ? 0x8000u : 0;
        result[i] = static_cast<std::uint16_t>(sign | nearest_half(magnitude, 1));
    }
    output = result;
    return true;
}

}  // namespace herd::saw::nested_k5
