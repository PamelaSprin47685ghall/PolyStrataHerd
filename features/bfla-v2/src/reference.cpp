#include "bfla_v2/reference.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace herd::bfla_v2 {
namespace {
using std::invalid_argument;

bool finite_vector(const std::vector<double>& v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

struct Candidate {
    Position id;
    Position first;
    double score;
    bool mandatory;
};

bool better(const Candidate& a, const Candidate& b) {
    return a.score != b.score ? a.score > b.score : a.id < b.id;
}

struct Softmax {
    explicit Softmax(std::size_t d) : weighted(d, 0.0) {}
    double max = 0.0;
    double mass = 0.0;
    std::vector<double> weighted;

    void add(double score, const std::vector<double>& v) {
        const double next = mass == 0.0 ? score : std::max(score, max);
        const double old = mass == 0.0 ? 0.0 : std::exp(max - next);
        const double weight = std::exp(score - next);
        for (std::size_t i = 0; i < weighted.size(); ++i)
            weighted[i] = old * weighted[i] + weight * v[i];
        mass = mass * old + weight;
        max = next;
    }
};
}  // namespace

Support plan_support(const Config& cfg, const Request& req,
                     const std::vector<Block>& blocks, const std::vector<double>& scores) {
    if (!cfg.block_size || !std::isfinite(cfg.ratio) || cfg.ratio < 0 || cfg.ratio > 1 ||
        cfg.min_blocks > cfg.max_blocks || req.first_query > req.last_query ||
        (req.prompt_last && *req.prompt_last < req.last_query) || scores.size() != blocks.size())
        throw invalid_argument("invalid sparse attention request or configuration");

    std::vector<Candidate> candidates;
    candidates.reserve(blocks.size());
    Position previous = 0;
    const Position first_query_block = req.first_query / cfg.block_size;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const Block& b = blocks[i];
        if ((i && b.logical_id <= previous) || b.min_position > b.max_position ||
            b.min_position / cfg.block_size != b.logical_id ||
            b.max_position / cfg.block_size != b.logical_id ||
            b.valid_count > std::uint64_t{b.max_position} - b.min_position + 1)
            throw invalid_argument("invalid sparse index block");
        previous = b.logical_id;
        if (!b.valid_count || b.min_position > req.last_query) continue;
        if (b.epoch != req.epoch) throw invalid_argument("stale sparse index epoch");
        if (!std::isfinite(scores[i])) throw invalid_argument("non-finite visible block score");
        // Partial/current blocks never rely on ranking from aggregate data beyond
        // the first query in the tile. Their tokens are still masked individually.
        const bool required = b.logical_id >= first_query_block ||
                              b.valid_count != cfg.block_size;
        candidates.push_back({b.logical_id, b.min_position, scores[i], required});
    }
    if (candidates.empty() || candidates.front().first > req.first_query)
        throw invalid_argument("first query has no visible key");

    for (std::size_t i = 0; i < candidates.size(); ++i)
        if (i < cfg.sink_blocks || candidates.size() - i <= cfg.recent_blocks)
            candidates[i].mandatory = true;
    // Even with no configured sink, retain a key visible to the earliest row.
    if (!std::any_of(candidates.begin(), candidates.end(), [&](const auto& c) {
            return c.mandatory && c.first <= req.first_query;
        }))
        candidates.front().mandatory = true;

    DenseReason reason = DenseReason::none;
    if (req.mode != CallMode::prefill) reason = DenseReason::not_prefill;
    else if (cfg.protected_tail_rows) {
        if (!req.prompt_last) reason = DenseReason::unknown_prompt_end;
        else if (std::uint64_t{*req.prompt_last} - req.last_query < cfg.protected_tail_rows)
            reason = DenseReason::protected_tail;
    }
    Support result{req.first_query, req.last_query, req.epoch, cfg.block_size,
                   candidates.size(), 0, reason, {}};
    std::vector<Candidate> optional;
    for (const Candidate& c : candidates) {
        result.mandatory_blocks += c.mandatory;
        if (c.mandatory || reason != DenseReason::none) result.logical_ids.push_back(c.id);
        else optional.push_back(c);
    }
    if (reason != DenseReason::none) return result;

    // Ratio uses the absolute logical bound; holes reduce actual available blocks.
    const auto visible_bound = std::uint64_t{req.last_query} / cfg.block_size + 1;
    const auto scaled = std::ceil(cfg.ratio * static_cast<double>(visible_bound));
    const auto fractional = static_cast<std::size_t>(
        std::min(scaled, static_cast<double>(candidates.size())));
    const auto nominal = std::min(candidates.size(), std::clamp(fractional, cfg.min_blocks, cfg.max_blocks));
    const auto target = std::max(result.mandatory_blocks, nominal);
    if (target == candidates.size()) {
        result.dense = DenseReason::full_support;
        result.logical_ids.clear();
        for (const Candidate& c : candidates) result.logical_ids.push_back(c.id);
        return result;
    }
    const std::size_t take = target - result.mandatory_blocks;
    std::partial_sort(optional.begin(), optional.begin() + take, optional.end(), better);
    for (std::size_t i = 0; i < take; ++i) result.logical_ids.push_back(optional[i].id);
    std::sort(result.logical_ids.begin(), result.logical_ids.end());
    return result;
}

std::vector<double> compact_reference(const std::vector<double>& rows,
                                      std::size_t d, std::size_t k) {
    if (!d || !k || k > d || rows.empty() || rows.size() % d || !finite_vector(rows))
        throw invalid_argument("invalid compact index input");
    std::vector<double> result(k, 0.0);
    const double count = static_cast<double>(rows.size() / d);
    for (std::size_t r = 0; r < rows.size(); r += d)
        for (std::size_t j = 0; j < d; ++j)
            result[j % k] += ((j / k) % 2 ? -1 : 1) * rows[r + j] / count;
    if (!finite_vector(result)) throw invalid_argument("non-finite compact index output");
    return result;
}

Result attention_reference(Position qpos, const std::vector<double>& q,
                           const std::vector<KeyValue>& rows, const Support& support,
                           std::uint32_t block_size, double scale, Epoch epoch) {
    const auto& ids = support.logical_ids;
    if (!block_size || block_size != support.block_size || q.empty() || !finite_vector(q) || !std::isfinite(scale) || scale <= 0 ||
        rows.empty() || rows.front().value.empty() || ids.empty() || support.epoch != epoch ||
        qpos < support.first_query || qpos > support.last_query ||
        !std::is_sorted(ids.begin(), ids.end()) ||
        std::adjacent_find(ids.begin(), ids.end()) != ids.end())
        throw invalid_argument("invalid sparse attention view or support");

    Softmax dense(0), sparse(rows.front().value.size());
    Position prev = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        if (i && row.position <= prev) throw invalid_argument("unordered attention rows");
        prev = row.position;
        if (row.position > qpos) continue;
        if (row.key.size() != q.size() || row.value.size() != sparse.weighted.size() ||
            !finite_vector(row.key) || !finite_vector(row.value))
            throw invalid_argument("invalid visible attention row");
        double score = 0.0;
        for (std::size_t j = 0; j < q.size(); ++j) score = std::fma(q[j], row.key[j], score);
        score *= scale;
        if (!std::isfinite(score)) throw invalid_argument("non-finite attention score");
        dense.add(score, row.value);
        if (std::binary_search(ids.begin(), ids.end(), row.position / block_size))
            sparse.add(score, row.value);
        else if (support.dense != DenseReason::none)
            throw invalid_argument("dense support omits a visible block");
    }
    if (!(sparse.mass > 0.0) || !(dense.mass > 0.0))
        throw invalid_argument("attention row has no selected visible key");
    for (double& v : sparse.weighted) v /= sparse.mass;
    if (!finite_vector(sparse.weighted)) throw invalid_argument("non-finite attention output");
    const double mass = std::min(1.0, std::exp(sparse.max - dense.max) * sparse.mass / dense.mass);
    return {std::move(sparse.weighted), mass};
}
}  // namespace herd::bfla_v2
