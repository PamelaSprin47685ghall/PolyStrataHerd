// Independent K5 CPU oracle: dense Sylvester signs, exhaustive nearest-level
// comparisons, and scalar bit addressing; no codec helpers are reused.
#include "saw/nested_k5.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace k5 = herd::saw::nested_k5;
namespace {
constexpr unsigned width = 256, block = 16, group = 64, code_bytes = 160;
using Logical = std::array<long double, width>;
using Codes = std::array<int, width>;
using Scales = std::array<std::uint16_t, 4>;

void require(bool v, const char* message) {
    if (!v) throw std::runtime_error(message);
}

long double half(std::uint16_t u) {
    const unsigned exp = (u >> 10) & 31u;
    const unsigned significand = (u & 1023u) + (exp ? 1024u : 0u);
    return std::ldexp(static_cast<long double>(significand), exp ? static_cast<int>(exp) - 25 : -24);
}

std::uint16_t nearest_half(long double value, unsigned lower = 0) {
    require(std::isfinite(value), "nonfinite oracle argument");
    const auto mag = std::abs(value);
    if (mag >= 65520.L) return 0x7c00u;
    // Use lower_bound on a table of exact positive dyadic half values and
    // compare actual absolute distances, not a host float/half conversion.
    static const auto exact = [] {
        std::vector<long double> v(0x7c00);
        for (unsigned i = 0; i < v.size(); ++i) v[i] = half(static_cast<std::uint16_t>(i));
        return v;
    }();
    const auto p = std::lower_bound(exact.begin() + lower, exact.end(), mag);
    unsigned best = static_cast<unsigned>(p - exact.begin());
    if (p == exact.end()) --best;
    else if (best > lower) {
        const auto left = mag - p[-1], right = *p - mag;
        if (left < right || (left == right && (best & 1u))) --best;
    }
    return static_cast<std::uint16_t>(best | (std::signbit(value) ? 0x8000u : 0u));
}

int nearest_code(long double z, long double step, int cap) {
    int best = -cap;
    long double error = std::abs(z - best * step);
    for (int c = -cap + 1; c <= cap; ++c) {
        const auto next = std::abs(z - c * step);
        if (next < error || (next == error && c % 2 == 0)) {
            best = c;
            error = next;
        }
    }
    return best;
}

bool odd_parity(unsigned v) {
    bool odd = false;
    for (; v; v &= v - 1) odd = !odd;
    return odd;
}

Logical h16(const Logical& in) {
    Logical out{};
    for (unsigned base = 0; base < width; base += block) {
        for (unsigned r = 0; r < block; ++r) {
            long double sum = 0;
            for (unsigned c = 0; c < block; ++c)
                sum += (odd_parity(r & c) ? -1 : 1) * in[base + c];
            out[base + r] = sum / 4;
        }
    }
    return out;
}

k5::Row pack(const Codes& codes, const Scales& scales) {
    k5::Row result{};
    for (unsigned i = 0; i < width; ++i)
        for (unsigned b = 0; b < 5; ++b)
            if ((static_cast<unsigned>(codes[i]) >> b) & 1u) {
                const unsigned bit = 5 * i + b;
                result[bit / 8] |= static_cast<std::uint8_t>(1u << (bit % 8));
            }
    for (unsigned g = 0; g < scales.size(); ++g) {
        result[code_bytes + 2 * g] = static_cast<std::uint8_t>(scales[g] & 255u);
        result[code_bytes + 2 * g + 1] = static_cast<std::uint8_t>(scales[g] >> 8);
    }
    return result;
}

bool expected_native(const Codes& codes, const Scales& scales, k5::NativeF16Key& target) {
    Logical restored{};
    for (unsigned i = 0; i < width; ++i) restored[i] = codes[i] * half(scales[i / group]) / 2;
    const auto native = h16(restored);
    for (unsigned i = 0; i < width; ++i) {
        target[i] = nearest_half(native[i]);
        if ((target[i] & 0x7c00u) == 0x7c00u) return false;
    }
    return true;
}

void compare_encoded(const Logical& rotated) {
    const auto exact_raw = h16(rotated);
    k5::Key raw{};
    for (unsigned i = 0; i < width; ++i) {
        raw[i] = static_cast<float>(exact_raw[i]);
        require(raw[i] == exact_raw[i], "fixture is not exactly representable in FP32");
    }
    Codes codes{};
    Scales scales{};
    for (unsigned g = 0; g < scales.size(); ++g) {
        long double peak = 0;
        for (unsigned i = g * group; i < (g + 1) * group; ++i)
            peak = std::max(peak, std::abs(rotated[i]));
        scales[g] = peak == 0 ? 0x3c00u : nearest_half(peak / 7, 1);
        const auto s = half(scales[g]);
        for (unsigned i = g * group; i < (g + 1) * group; ++i) {
            const auto z = rotated[i];
            const auto coarse = nearest_code(z, s, 7);
            codes[i] = nearest_code(z, s / 2, 14);
            require(std::abs(z - codes[i] * (s / 2)) <= std::abs(z - coarse * s),
                    "nested fixed-input error regressed");
        }
    }
    k5::Row actual{};
    require(k5::encode(raw, actual), "expected K5 encoding to succeed");
    require(actual == pack(codes, scales), "packed K5 bytes differ from oracle");
    k5::NativeF16Key have{}, want{};
    const bool representable = expected_native(codes, scales, want);
    require(k5::decode(actual, have) == representable, "native half representability differs");
    if (representable) require(have == want, "native half reconstruction bits differ");
}

void exact_lattice_and_scale_edges() {
    constexpr std::array<int, 4> exponents{-24, -6, 0, 11};
    Logical rotated{};
    for (unsigned g = 0; g < exponents.size(); ++g) {
        const auto s = std::ldexp(1.L, exponents[g]);
        const unsigned start = g * group;
        rotated[start] = 7 * s;
        for (int i = 1; i < 64; ++i) {
            // Signed half-step ties, including sign/boundary crossings.
            rotated[start + static_cast<unsigned>(i)] = ((i % 55) - 27) * s / 4;
        }
    }
    compare_encoded(rotated);
    rotated.fill(0);
    compare_encoded(rotated);
    rotated[0] = std::ldexp(10.L, -24);  // minimum half scale clips at 7*s
    rotated[16] = -std::ldexp(10.L, -24);
    rotated[64] = 7.L + std::ldexp(7.L, -11);  // exact half-scale midpoint
    rotated[128] = 7.L + std::ldexp(21.L, -11); // next midpoint rounds up to even
    compare_encoded(rotated);

    // FP32 neighbors around a scale tie, in independent H16 blocks.
    for (const float source : {std::nextafter(7.00341796875f, 0.f),
                               std::nextafter(7.00341796875f, 8.f)}) {
        rotated.fill(0);
        rotated[0] = source;
        compare_encoded(rotated);
    }
}

void deterministic_varied_scale_rows() {
    for (unsigned seed : {11u, 0x5b33217bu}) {
        std::uint32_t state = seed;
        for (unsigned v = 0; v < 20; ++v) {
            Logical rotated{};
            for (unsigned i = 0; i < width; ++i) {
                state = state * UINT32_C(1664525) + UINT32_C(1013904223);
                const auto x = static_cast<int>((state >> 17) & 8191u) - 4096;
                const int exponent = static_cast<int>((v * 5 + i / group * 7) % 26) - 33;
                rotated[i] = std::ldexp(static_cast<long double>(x), exponent);
            }
            compare_encoded(rotated);
        }
    }
}

void actual_fp32_transform_underflow() {
    // A real FP32 H16 output is zero here, unlike the exact-real
    // transform of the same inputs. The zero group must use scale 1.
    k5::Key input{};
    input[15] = std::numeric_limits<float>::denorm_min();
    k5::Row row{};
    require(k5::encode(input, row), "finite FP32 transform underflow was refused");
    require(row == pack(Codes{}, Scales{0x3c00u, 0x3c00u, 0x3c00u, 0x3c00u}),
            "scale derived from an exact-real instead of effective FP32 transform");
}

void every_code_and_failure_atomicity() {
    constexpr Scales scales{0x0001u, 0x3000u, 0x3c00u, 0x4000u};
    for (unsigned bits = 0; bits < 32; ++bits) {
        Codes c{};
        c[7] = c[127] = c[192] = c[255] = static_cast<int>(bits) - (bits >= 16 ? 32 : 0);
        k5::NativeF16Key before{}, have{}, want{};
        before.fill(0xaaaa);
        have = before;
        const bool allowed = bits != 15 && bits != 16 && bits != 17;
        require(k5::decode(pack(c, scales), have) == allowed, "reserved 5-bit code policy differs");
        if (allowed) {
            require(expected_native(c, scales, want), "valid code fixture unexpectedly overflows");
            require(have == want, "code sign, placement or inverse differs");
        } else require(have == before, "rejected packed code changed destination");
    }

    auto row = pack(Codes{}, scales);
    for (unsigned invalid : {0u, 0x7c00u, 0x7e00u, 0x8000u, 0xbc00u}) {
        row[164] = static_cast<std::uint8_t>(invalid);
        row[165] = static_cast<std::uint8_t>(invalid >> 8);
        k5::NativeF16Key have{};
        have.fill(0xbbbb);
        const auto before = have;
        require(!k5::decode(row, have) && have == before, "invalid scale was not atomic rejection");
    }
    Codes clipping{};
    std::fill_n(clipping.begin(), 16, 14);
    k5::NativeF16Key have{};
    have.fill(0xeeee);
    const auto before = have;
    require(!k5::decode(pack(clipping, Scales{0x7bffu, 1u, 1u, 1u}), have) && have == before,
            "native half overflow was not atomic rejection");

    k5::Row encoded{};
    encoded.fill(0x55);
    const auto prior = encoded;
    for (const auto value : {std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::infinity(), 458640.f * 4}) {
        k5::Key input{};
        input[0] = value;
        require(!k5::encode(input, encoded) && encoded == prior, "bad input changed output");
    }
    k5::Key overflow{};
    overflow.fill(std::numeric_limits<float>::max());
    require(!k5::encode(overflow, encoded) && encoded == prior, "FP32 H16 overflow was not rejected");
    const int rounding = std::fegetround();
    require(std::fesetround(FE_DOWNWARD) == 0, "could not set test rounding mode");
    const bool accepted = k5::encode(k5::Key{}, encoded);
    require(std::fesetround(rounding) == 0, "could not restore rounding mode");
    require(!accepted && encoded == prior, "non-RN FP32 transform was not rejected");
}
}

int main() {
    static_assert(k5::Key{}.size() == width && k5::Row{}.size() == 168);
    try {
        exact_lattice_and_scale_edges();
        deterministic_varied_scale_rows();
        actual_fp32_transform_underflow();
        every_code_and_failure_atomicity();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
