#pragma once

#include "saw/attention.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace herd::saw::diagnostic {
using DenseRow = std::vector<double>;
using KeyHeads = std::vector<std::vector<PackedRow>>;
using ValueHeads = std::vector<std::vector<DenseRow>>;

// Independent, bounded diagnostic. The caller supplies projected V in its
// original domain (no RoPE/WHT), either raw binary32 widened to double, or
// decoded from the candidate higher-precision representation. The same
// rotated S4 K semantics and causal visibility apply to every V arm.
// Validate the addresses/geometry of visible rows only; unreadable future
// payloads intentionally do not influence the current prefix.
inline DenseRow attend_s4_dense_v(const DenseRow& post_rope_q,
                                  const std::vector<PackedRow>& keys,
                                  const std::vector<DenseRow>& native_values,
                                  const std::vector<std::uint64_t>& positions,
                                  std::uint64_t query_position,
                                  std::size_t keys_per_split = 256) {
    if (keys.empty() || keys.size() != native_values.size() ||
        keys.size() != positions.size() || !keys_per_split ||
        std::adjacent_find(positions.begin(), positions.end(), std::greater_equal<std::uint64_t>{})
            != positions.end())
        throw std::invalid_argument("SAW V diagnostic: invalid shapes, split, or key positions");
    const auto visible = static_cast<std::size_t>(
        std::upper_bound(positions.begin(), positions.end(), query_position) - positions.begin());
    if (!visible) throw std::invalid_argument("SAW V diagnostic: no visible key");
    const auto& format = keys.front().format;
    validate_format(format, post_rope_q.size());
    const auto q = wht(post_rope_q, format.hadamard);
    const auto scale = 1. / std::sqrt(static_cast<double>(q.size()));
    Partial total, shard;
    for (std::size_t row = 0; row < visible; ++row) {
        const auto& key = keys[row];
        const auto& value = native_values[row];
        if (key.domain != Domain::rotated_post_rope || key.format.hadamard != format.hadamard ||
            key.format.scale != format.scale || key.format.group != format.group ||
            key.codes.size() != q.size() / 2 || value.size() != q.size())
            throw std::invalid_argument("SAW V diagnostic: wrong visible row width, domain, or format");
        const auto k = decode(key);
        const auto score = std::inner_product(q.begin(), q.end(), k.begin(), 0.) * scale;
        accumulate(shard, score, value);
        if ((row + 1) % keys_per_split == 0) {
            total = merge(total, shard);
            shard = Partial{};
        }
    }
    return finalize(merge(total, shard));
}

inline std::vector<DenseRow> attend_s4_dense_v_gqa(
    const std::vector<DenseRow>& queries, const KeyHeads& keys, const ValueHeads& values,
    const std::vector<std::uint64_t>& positions, std::uint64_t query_position,
    std::size_t keys_per_split = 256) {
    if (keys.empty() || keys.size() != values.size() || queries.empty() ||
        queries.size() % keys.size())
        throw std::invalid_argument("SAW V diagnostic: invalid GQA geometry");
    const std::size_t grouping = queries.size() / keys.size();
    std::vector<DenseRow> result;
    result.reserve(queries.size());
    for (std::size_t h = 0; h < queries.size(); ++h) {
        const auto physical = h / grouping;
        result.push_back(attend_s4_dense_v(queries[h], keys[physical], values[physical],
                                          positions, query_position, keys_per_split));
    }
    return result;
}

// Decode one physical head from pinned resident PolyStrata Q8_0 storage.
// Do not pass strata::kernels's separate 64-channel paged format.
inline DenseRow decode_poly_q8_v(const std::vector<std::int8_t>& codes,
                                  const std::vector<std::uint16_t>& scale_bits) {
    constexpr std::size_t group = 32;
    if (codes.empty() || codes.size() % group || scale_bits.size() != codes.size() / group)
        throw std::invalid_argument("SAW V diagnostic: invalid Q8 V dimensions");
    DenseRow value(codes.size());
    for (std::size_t g = 0; g < scale_bits.size(); ++g) {
        const auto bits = scale_bits[g];
        if (bits >= 0x7c00u)
            throw std::domain_error("SAW V diagnostic: invalid Q8 scale");
        const auto exponent = (bits >> 10u) & 31u;
        const auto mantissa = bits & 0x3ffu;
        const double scale = exponent ? std::ldexp(double(1024 + mantissa), int(exponent) - 25)
                                      : std::ldexp(double(mantissa), -24);
        for (std::size_t i = 0; i < group; ++i) {
            const std::size_t channel = g * group + i;
            if (codes[channel] == -128)
                throw std::domain_error("SAW V diagnostic: invalid native Q8 code");
            // Zero stored scale may occur on tiny nonzero blocks; upstream
            // derives codes from the pre-rounded FP32 scale so don't reject it.
            value[channel] = scale * double(codes[channel]);
        }
    }
    return value;
}
}  // namespace herd::saw::diagnostic
