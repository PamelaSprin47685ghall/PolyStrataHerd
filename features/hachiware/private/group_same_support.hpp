#pragma once

#include "hachiware/gqa_map.hpp"
#include "hachiware/reference.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

namespace herd::hachiware {

// Host-only differential result for one physical KV head. Every query head in
// the GQA group reads the SAME low-rank factorized K/V, so each head's
// attention output must agree with an exact K/V read to within tolerance. This
// generalizes the single-Q-head Q57 proof to the whole physical group.
struct GroupSameSupport {
    std::uint32_t kv_head = 0;
    std::vector<std::uint32_t> q_heads;
    std::vector<long double> max_abs_error; // per q head, max channel error
    long double worst_error = 0.0L;
};

namespace group_detail {

inline bool stable_softmax(std::vector<long double>& score) {
    for (const auto x : score)
        if (!std::isfinite(x)) return false;
    const auto mx = *std::max_element(score.begin(), score.end());
    long double sum = 0.0L;
    for (auto& x : score) {
        x = std::exp((x - mx) / 16.0L);
        sum += x;
    }
    if (!std::isfinite(sum) || sum <= 0.0L) return false;
    for (auto& x : score) x /= sum;
    return true;
}

// Reconstruct head 0 of a single-head factor: [rows][rank] * [rank][channels].
inline std::vector<double> reconstruct_single(const Factor& f, std::size_t row,
                                              std::size_t channels) {
    return reconstruct_head(f, row, 0, channels);
}

} // namespace group_detail

// Compare exact vs factorized attention outputs for one query over a single
// physical KV head. Both arms share the same query and the same low-rank V;
// only the K/V source (exact vs reconstructed) differs. Returns nullopt on
// malformed geometry or non-finite intermediate values.
inline std::optional<std::pair<std::vector<long double>, std::vector<long double>>>
attention_exact_vs_factor(const Factor& key_factor, const Factor& value_factor,
                          const Matrix& exact_keys, const Matrix& exact_values,
                          const std::vector<double>& query) {
    const auto n = exact_keys.rows;
    const auto channels = exact_keys.cols;
    if (n == 0 || channels == 0 || query.size() != channels ||
        exact_values.rows != n || exact_values.cols != channels ||
        key_factor.a.rows != n || value_factor.a.rows != n)
        return std::nullopt;

    std::vector<long double> score_exact(n), score_factor(n);
    std::vector<std::vector<double>> fac_keys(n);
    for (std::size_t i = 0; i < n; ++i) {
        fac_keys[i] = group_detail::reconstruct_single(key_factor, i, channels);
        if (fac_keys[i].size() != channels) return std::nullopt;
        long double e = 0.0L, f = 0.0L;
        for (std::size_t c = 0; c < channels; ++c) {
            const long double q = static_cast<long double>(query[c]);
            e += q * static_cast<long double>(exact_keys.elements[i * channels + c]);
            f += q * static_cast<long double>(fac_keys[i][c]);
        }
        score_exact[i] = e;
        score_factor[i] = f;
    }
    if (!group_detail::stable_softmax(score_exact) ||
        !group_detail::stable_softmax(score_factor))
        return std::nullopt;

    std::vector<long double> out_exact(channels, 0.0L), out_factor(channels, 0.0L);
    for (std::size_t i = 0; i < n; ++i) {
        auto fac_values = group_detail::reconstruct_single(value_factor, i, channels);
        if (fac_values.size() != channels) return std::nullopt;
        for (std::size_t c = 0; c < channels; ++c) {
            out_exact[c] += score_exact[i] *
                static_cast<long double>(exact_values.elements[i * channels + c]);
            out_factor[c] += score_factor[i] *
                static_cast<long double>(fac_values[c]);
        }
    }
    for (const auto x : out_exact)
        if (!std::isfinite(static_cast<double>(x))) return std::nullopt;
    for (const auto x : out_factor)
        if (!std::isfinite(static_cast<double>(x))) return std::nullopt;
    return std::make_pair(std::move(out_exact), std::move(out_factor));
}

// Full physical KV group check: every query head mapped to kv_head reads the
// same factorized K/V. queries[h] must be the query for q_heads[h].
inline std::optional<GroupSameSupport> compare_group_same_support(
        const GqaMap& map, std::uint32_t kv_head,
        const Factor& key_factor, const Factor& value_factor,
        const Matrix& exact_keys, const Matrix& exact_values,
        const std::vector<std::vector<double>>& queries) {
    if (!validate_gqa(map) || kv_head >= map.kv_heads) return std::nullopt;
    const auto heads = query_heads_for(map, kv_head);
    if (heads.empty() || queries.size() != heads.size()) return std::nullopt;

    GroupSameSupport out;
    out.kv_head = kv_head;
    out.q_heads = heads;
    out.max_abs_error.assign(heads.size(), 0.0L);
    for (std::size_t h = 0; h < heads.size(); ++h) {
        auto pair = attention_exact_vs_factor(key_factor, value_factor,
                                              exact_keys, exact_values, queries[h]);
        if (!pair) return std::nullopt;
        long double worst = 0.0L;
        for (std::size_t c = 0; c < pair->first.size(); ++c) {
            const auto err = std::abs(pair->first[c] - pair->second[c]);
            if (!std::isfinite(static_cast<double>(err))) return std::nullopt;
            worst = std::max(worst, err);
        }
        out.max_abs_error[h] = worst;
        out.worst_error = std::max(out.worst_error, worst);
    }
    return out;
}

} // namespace herd::hachiware
