#include "../private/group_same_support.hpp"
#include "hachiware/gqa_map.hpp"
#include "hachiware/reference.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace h = herd::hachiware;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; std::abort(); } } while (false)

int main() {
    // 1. Balanced GQA map validation and group enumeration.
    h::GqaMap map{16, 2, {}};
    for (std::uint32_t q = 0; q < 16; ++q) map.q_to_kv.push_back(q / 8);
    CHECK(h::validate_gqa(map));
    const auto g0 = h::query_heads_for(map, 0);
    const auto g1 = h::query_heads_for(map, 1);
    CHECK(g0.size() == 8 && g1.size() == 8);
    for (std::uint32_t i = 0; i < 8; ++i) {
        CHECK(g0[i] == i);
        CHECK(g1[i] == 8 + i);
    }

    // Unbalanced / malformed maps must be rejected.
    CHECK(!h::validate_gqa(h::GqaMap{16, 2, {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1}}));
    CHECK(!h::validate_gqa(h::GqaMap{3, 2, {0, 0, 1}}));
    CHECK(!h::validate_gqa(h::GqaMap{16, 2, std::vector<std::uint32_t>(16, 0)}));
    CHECK(h::query_heads_for(map, 5).empty());

    // 2. One physical KV head: 8 tokens x 16 channels, full-rank factor.
    constexpr std::size_t n = 8, channels = 16, rank = 8;
    h::Matrix keys{n, channels, std::vector<double>(n * channels, 0.0)};
    h::Matrix values{n, channels, std::vector<double>(n * channels, 0.0)};
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t c = 0; c < channels; ++c) {
            keys.elements[i * channels + c] =
                std::sin(0.3 + 0.1 * static_cast<double>(i) + 0.07 * static_cast<double>(c)) +
                0.5 * std::cos(0.2 * static_cast<double>(c));
            values.elements[i * channels + c] =
                std::cos(0.5 + 0.13 * static_cast<double>(i) - 0.05 * static_cast<double>(c)) -
                0.3 * std::sin(0.4 * static_cast<double>(i));
        }
    }
    const auto key_factor = h::factorize(keys, rank);
    const auto value_factor = h::factorize(values, rank);

    // 8 distinct query vectors, one per mapped query head.
    std::vector<std::vector<double>> queries(8);
    for (std::uint32_t hq = 0; hq < 8; ++hq) {
        queries[hq].resize(channels);
        for (std::size_t c = 0; c < channels; ++c)
            queries[hq][c] = std::sin(0.11 * static_cast<double>(hq) +
                                      0.23 * static_cast<double>(c)) +
                             0.4 * std::cos(0.17 * static_cast<double>(c));
    }

    const auto support = h::compare_group_same_support(
        map, 0, key_factor, value_factor, keys, values, queries);
    CHECK(support);
    CHECK(support->kv_head == 0);
    CHECK(support->q_heads.size() == 8);
    CHECK(support->max_abs_error.size() == 8);

    // Full-rank reconstruction is near-exact; every mapped head must agree.
    constexpr long double kTolerance = 1e-9L;
    CHECK(support->worst_error < kTolerance);
    for (const auto error : support->max_abs_error) {
        CHECK(error >= 0.0L);
        CHECK(error < kTolerance);
    }

    // Geometry mismatch between partner head ordering and queries is rejected.
    std::vector<std::vector<double>> short_queries(7, std::vector<double>(channels, 0.0));
    CHECK(!h::compare_group_same_support(map, 0, key_factor, value_factor,
                                          keys, values, short_queries));

    std::cout << "HACHI_GROUP_ROUTING_PASS heads=" << support->q_heads.size()
              << " worst=" << static_cast<double>(support->worst_error) << "\n";
}
