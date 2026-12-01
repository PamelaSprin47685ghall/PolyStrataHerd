#include "saw/codec.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace herd::saw {
namespace {
bool block_valid(std::size_t n) { return n == 16 || n == 32 || n == 64; }
void validate_domain(Domain domain) {
    switch (domain) {
        case Domain::post_rope:
        case Domain::rotated_post_rope:
        case Domain::value:
        case Domain::rotated_value: return;
    }
    throw std::invalid_argument("SAW: invalid row domain");
}
void validate_finite(const std::vector<double>& row) {
    for (double x : row)
        if (!std::isfinite(x)) throw std::domain_error("SAW: nonfinite row element");
}
double round_even(double x) {
    const double i = std::floor(x), frac = x - i;
    return i + (frac > .5 || (frac == .5 && std::fmod(i, 2.) != 0.) ? 1. : 0.);
}
// Direct binary64-to-binary16/32 narrowing, with deterministic ties-to-even.
std::uint32_t to_scale_bits(double x, Scale scale) {
    const int mantissa = scale == Scale::f16 ? 10 : 23;
    const int bias = scale == Scale::f16 ? 15 : 127;
    if (x == 0.) return 1;  // A nonzero binary64 input may underflow upon division.
    int e = 0;
    std::frexp(x, &e);
    --e;
    if (e > bias) throw std::overflow_error("SAW: scale overflow");
    if (e < 1 - bias)
        return static_cast<std::uint32_t>(std::max(1., round_even(std::ldexp(x, bias - 1 + mantissa))));
    auto sig = static_cast<std::uint32_t>(round_even(std::ldexp(x, mantissa - e)));
    const std::uint32_t hidden = 1u << mantissa;
    if (sig == hidden * 2u) {
        ++e;
        sig = hidden;
    }
    if (e > bias) throw std::overflow_error("SAW: scale overflow");
    return (static_cast<std::uint32_t>(e + bias) << mantissa) | (sig - hidden);
}
double from_scale_bits(std::uint32_t bits, Scale scale) {
    const int mantissa = scale == Scale::f16 ? 10 : 23;
    const int bias = scale == Scale::f16 ? 15 : 127;
    const std::uint32_t hidden = 1u << mantissa;
    const std::uint32_t frac = bits & (hidden - 1u), e = bits >> mantissa;
    if (e >= static_cast<std::uint32_t>(2 * bias + 1) || (e == 0 && frac == 0))
        throw std::domain_error("SAW: invalid stored scale");
    return std::ldexp(static_cast<double>(e == 0 ? frac : hidden + frac),
                      (e == 0 ? 1 : static_cast<int>(e)) - bias - mantissa);
}
std::size_t scale_bytes(Scale s) { return s == Scale::f16 ? 2 : 4; }
}  // namespace

void validate_format(const Format& f, std::size_t n) {
    if (!block_valid(f.hadamard) || (f.group != 32 && f.group != 64 && f.group != 256) ||
        (f.scale != Scale::f16 && f.scale != Scale::f32) || n == 0 ||
        n % f.hadamard != 0 || n % f.group != 0)
        throw std::invalid_argument("SAW: unsupported format or row geometry");
}
std::vector<double> wht(const std::vector<double>& row, std::size_t block) {
    if (!block_valid(block) || row.empty() || row.size() % block != 0)
        throw std::invalid_argument("SAW: invalid WHT geometry");
    validate_finite(row);
    auto out = row;
    for (std::size_t base = 0; base < out.size(); base += block)
        for (std::size_t stride = 1; stride < block; stride *= 2)
            for (std::size_t j = 0; j < block; j += 2 * stride)
                for (std::size_t i = base + j; i < base + j + stride; ++i) {
                    const double a = out[i], b = out[i + stride];
                    out[i] = a + b;
                    out[i + stride] = a - b;
                }
    const double norm = 1. / std::sqrt(static_cast<double>(block));
    for (double& v : out) v *= norm;
    validate_finite(out);
    return out;
}
PackedRow encode(const std::vector<double>& row, const Format& f, Domain domain) {
    validate_format(f, row.size());
    validate_domain(domain);
    validate_finite(row);
    PackedRow packed{f, domain, std::vector<std::uint8_t>(row.size() / 2), {}};
    packed.scales.reserve(row.size() / f.group * scale_bytes(f.scale));
    for (std::size_t base = 0; base < row.size(); base += f.group) {
        double peak = 0.;
        for (std::size_t i = base; i < base + f.group; ++i) peak = std::max(peak, std::abs(row[i]));
        const auto bits = to_scale_bits(peak == 0. ? 1. : peak / 7., f.scale);
        const double stored = from_scale_bits(bits, f.scale);
        for (std::size_t i = 0; i < scale_bytes(f.scale); ++i)
            packed.scales.push_back(static_cast<std::uint8_t>(bits >> (8 * i)));
        for (std::size_t i = base; i < base + f.group; ++i) {
            const double magnitude = std::min(7., std::abs(row[i]) / stored);
            int code = static_cast<int>(round_even(magnitude));
            if (row[i] < 0.) code = -code;
            packed.codes[i / 2] |= static_cast<std::uint8_t>(
                (static_cast<unsigned>(code) & 15u) << (4u * (i % 2)));
        }
    }
    return packed;
}
PackedRow encode_key(const std::vector<double>& row, const Format& f) {
    validate_format(f, row.size());
    return encode(wht(row, f.hadamard), f, Domain::rotated_post_rope);
}
PackedRow encode_value(const std::vector<double>& row, const Format& f, bool rotate) {
    validate_format(f, row.size());
    return encode(rotate ? wht(row, f.hadamard) : row, f,
                  rotate ? Domain::rotated_value : Domain::value);
}
std::vector<double> decode(const PackedRow& row) {
    if (row.codes.size() > std::numeric_limits<std::size_t>::max() / 2)
        throw std::invalid_argument("SAW: packed row length overflow");
    const auto n = row.codes.size() * 2;
    const auto& f = row.format;
    validate_format(f, n);
    validate_domain(row.domain);
    if (row.scales.size() != n / f.group * scale_bytes(f.scale))
        throw std::invalid_argument("SAW: incorrect scale buffer length");
    std::vector<double> decoded(n);
    std::size_t scale_pos = 0;
    for (std::size_t base = 0; base < n; base += f.group) {
        std::uint32_t bits = 0;
        for (std::size_t j = 0; j < scale_bytes(f.scale); ++j)
            bits |= static_cast<std::uint32_t>(row.scales[scale_pos++]) << (8u * j);
        const double scale = from_scale_bits(bits, f.scale);
        for (std::size_t i = base; i < base + f.group; ++i) {
            int code = (row.codes[i / 2] >> (4u * (i % 2))) & 15;
            if (code == 8) throw std::domain_error("SAW: reserved S4 code");
            if (code > 8) code -= 16;
            decoded[i] = scale * code;
        }
    }
    return decoded;
}
}  // namespace herd::saw
