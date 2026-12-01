#pragma once
#include "saw/codec.hpp"
#include <limits>

namespace herd::saw {
// m=max(scores), l=sum(exp(score-m)), u=weighted value sum.
struct Partial {
    double m = -std::numeric_limits<double>::infinity();
    double l = 0.;
    std::vector<double> u;
};
void accumulate(Partial& p, double score, const std::vector<double>& value);
Partial merge(const Partial& a, const Partial& b);
std::vector<double> finalize(const Partial& p);

// One query and its physical KV head. K rows must be in the rotated
// post-RoPE domain; V rows must be consistently rotated or unrotated.
// Positions are strictly increasing and keys later than the query are masked.
// Sharding changes reduction order only. Returns native-domain V output.
std::vector<double> attention(
    const std::vector<double>& post_rope_q,
    const std::vector<PackedRow>& keys,
    const std::vector<PackedRow>& values,
    const std::vector<std::uint64_t>& positions,
    std::uint64_t query_position,
    std::size_t keys_per_split = 256);
}  // namespace herd::saw
