#pragma once

#include "saw/value_precision_diagnostic.hpp"

#include <array>
#include <string_view>

namespace herd::saw::diagnostic {

// Diagnostic identity only, not the existing S4/v1 packed row or a serving
// selector. Serialization: 128 packed INT4 code bytes, then four FP16 scales
// (ascending 64-channel groups, little endian). INT4 low nibble comes first.
inline constexpr std::string_view fine_key_name = "Herd-SAW-K4-H16-G64-F16/v1";
inline constexpr std::size_t fine_key_channels = 256;
inline constexpr Format fine_key_format{16,64,Scale::f16};
inline constexpr std::size_t fine_key_code_bytes = fine_key_channels/2;
inline constexpr std::size_t fine_key_bytes = fine_key_code_bytes + 2*fine_key_channels/fine_key_format.group;
using FineKey = std::array<std::uint8_t,fine_key_bytes>;

inline FineKey encode_fine_key(const DenseRow& post_rope_key) {
    if (post_rope_key.size() != fine_key_channels)
        throw std::invalid_argument("fine SAW K: requires one 256-channel physical head");
    const auto p = encode_key(post_rope_key,fine_key_format);
    FineKey packed{};
    std::copy(p.codes.begin(),p.codes.end(),packed.begin());
    std::copy(p.scales.begin(),p.scales.end(),packed.begin()+fine_key_code_bytes);
    return packed;
}

inline PackedRow unpack_fine_key(const FineKey& key) {
    return {fine_key_format,Domain::rotated_post_rope,
        {key.begin(),key.begin()+fine_key_code_bytes},
        {key.begin()+fine_key_code_bytes,key.end()}};
}

inline double fine_key_score(const DenseRow& post_rope_query, const FineKey& key) {
    if (post_rope_query.size() != fine_key_channels)
        throw std::invalid_argument("fine SAW K: requires one 256-channel query head");
    const auto rotated_query = wht(post_rope_query,fine_key_format.hadamard);
    const auto k = decode(unpack_fine_key(key));
    const auto score = std::inner_product(rotated_query.begin(),rotated_query.end(),k.begin(),0.) / 16.;
    if (!std::isfinite(score)) throw std::overflow_error("fine SAW K: invalid score");
    return score;
}

inline DenseRow attend_fine_key_dense_v(const DenseRow& post_rope_query,
        const std::vector<FineKey>& keys, const std::vector<DenseRow>& native_values,
        const std::vector<std::uint64_t>& positions, std::uint64_t query_position,
        std::size_t keys_per_split = 256) {
    std::vector<PackedRow> rows;
    rows.reserve(keys.size());
    for (const auto& key : keys) rows.push_back(unpack_fine_key(key));
    // Shared CPU oracle validates and decodes visible rows only; malformed
    // future payload must not change the result of a causal query.
    return attend_s4_dense_v(post_rope_query,rows,native_values,positions,query_position,keys_per_split);
}

}  // namespace herd::saw::diagnostic
