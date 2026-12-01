#include "hachiware/reference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace herd::hachiware {
namespace {
constexpr std::size_t kMaxRows = 512;
constexpr std::size_t kMaxCols = 64;
constexpr std::uint64_t kTokenLimit = std::uint64_t{1} + std::numeric_limits<TokenId>::max();

bool finite(const std::vector<double>& values) {
    return std::all_of(values.begin(), values.end(), [](double x) { return std::isfinite(x); });
}

bool shape(const Matrix& matrix) {
    return matrix.rows != 0 && matrix.cols != 0 &&
           matrix.cols <= matrix.elements.max_size() / matrix.rows &&
           matrix.elements.size() == matrix.rows * matrix.cols;
}

bool before(HeadId a, HeadId b) {
    return std::tie(a.layer, a.kv_head) < std::tie(b.layer, b.kv_head);
}

void validate_visibility(std::uint64_t visible_exclusive) {
    if (visible_exclusive == 0 || visible_exclusive > kTokenLimit)
        throw std::invalid_argument("hachiware: invalid logical visibility");
}

std::set<TokenId> visible_set(const std::vector<TokenId>& values, std::uint64_t limit) {
    std::set<TokenId> out;
    for (const auto id : values) {
        if (id >= limit || !out.insert(id).second)
            throw std::invalid_argument("hachiware: repeated or non-causal logical position");
    }
    return out;
}

void validate_bank(const ActiveBank& bank) {
    validate_visibility(bank.visible_exclusive);
    if (bank.heads.empty()) throw std::invalid_argument("hachiware: empty active bank");
    std::set<std::pair<std::uint32_t, std::uint32_t>> unique;
    for (const auto& head : bank.heads) {
        if (!unique.emplace(head.head.layer, head.head.kv_head).second ||
            head.channels == 0 || head.positions.empty() ||
            head.channels > head.keys.max_size() / head.positions.size() ||
            head.keys.size() != head.channels * head.positions.size() ||
            head.keys.size() != head.values.size() ||
            !finite(head.keys) || !finite(head.values) ||
            !std::is_sorted(head.positions.begin(), head.positions.end()) ||
            std::adjacent_find(head.positions.begin(), head.positions.end()) != head.positions.end() ||
            head.positions.back() >= bank.visible_exclusive)
            throw std::invalid_argument("hachiware: invalid active head rows");
    }
}
} // namespace

Factor factorize(const Matrix& input, std::size_t rank) {
    const auto n = input.rows;
    const auto d = input.cols;
    if (n > kMaxRows || d > kMaxCols || !shape(input) || !finite(input.elements) ||
        rank == 0 || rank > std::min(n, d))
        throw std::invalid_argument("hachiware: invalid or oversized CPU factorization");

    // One-sided Jacobi directly orthogonalizes X's columns, without squaring
    // the condition number in an explicitly formed Gram matrix.
    double scale = 0.;
    for (const auto x : input.elements) scale = std::max(scale, std::abs(x));
    auto work = input.elements;
    if (scale != 0.) for (auto& x : work) x /= scale;
    std::vector<double> right(d * d);
    for (std::size_t j = 0; j < d; ++j) right[j * d + j] = 1.;
    constexpr auto tolerance = 32. * std::numeric_limits<double>::epsilon();
    const auto norm2 = [&](std::size_t col) {
        long double sum = 0.;
        for (std::size_t i = 0; i < n; ++i) {
            const auto x = static_cast<long double>(work[i * d + col]);
            sum += x * x;
        }
        return sum;
    };
    const auto rotate = [d](std::vector<double>& m, std::size_t rows, std::size_t p,
                             std::size_t q, double c, double s) {
        for (std::size_t i = 0; i < rows; ++i) {
            const auto x = m[i * d + p];
            const auto y = m[i * d + q];
            m[i * d + p] = c * x - s * y;
            m[i * d + q] = s * x + c * y;
        }
    };
    bool converged = false;
    for (unsigned sweep = 0; sweep < 64; ++sweep) {
        auto maximum = 0.L;
        for (std::size_t j = 0; j < d; ++j) maximum = std::max(maximum, norm2(j));
        const auto floor = maximum * tolerance * tolerance;
        bool changed = false;
        for (std::size_t p = 0; p < d; ++p) {
            for (std::size_t q = p + 1; q < d; ++q) {
                const auto pp = norm2(p);
                const auto qq = norm2(q);
                if (pp <= floor || qq <= floor) continue;
                long double pq = 0.;
                for (std::size_t i = 0; i < n; ++i)
                    pq += static_cast<long double>(work[i * d + p]) * work[i * d + q];
                if (std::abs(pq) <= tolerance * std::sqrt(pp) * std::sqrt(qq)) continue;
                const auto tau = (qq - pp) / (2.L * pq);
                const auto t = std::copysign(1.L, tau) / (std::abs(tau) + std::hypot(1.L, tau));
                const auto c = static_cast<double>(1.L / std::hypot(1.L, t));
                const auto s = static_cast<double>(t * c);
                rotate(work, n, p, q, c, s);
                rotate(right, d, p, q, c, s);
                changed = true;
            }
        }
        if (!changed) { converged = true; break; }
    }
    if (!converged) throw std::runtime_error("hachiware: CPU Jacobi factorization did not converge");
    std::vector<std::pair<long double, std::size_t>> ordered;
    for (std::size_t j = 0; j < d; ++j) ordered.emplace_back(norm2(j), j);
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const auto& x, const auto& y) { return x.first > y.first; });
    Factor f{{n, rank, std::vector<double>(n * rank)},
             {rank, d, std::vector<double>(rank * d)}};
    const auto largest = std::sqrt(ordered.front().first);
    for (std::size_t k = 0; k < rank; ++k) {
        const auto [squared, col] = ordered[k];
        const auto sigma = std::sqrt(squared);
        if (sigma > largest * tolerance) {
            for (std::size_t i = 0; i < n; ++i)
                f.a.elements[i * rank + k] = static_cast<double>(work[i * d + col] / sigma);
            for (std::size_t j = 0; j < d; ++j)
                f.b.elements[k * d + j] = static_cast<double>(sigma * scale * right[j * d + col]);
        } else {
            // Complete the numerical null basis so A is still orthonormal.
            bool found = false;
            for (std::size_t axis = 0; axis < n && !found; ++axis) {
                std::vector<double> v(n);
                v[axis] = 1.;
                for (unsigned pass = 0; pass < 2; ++pass) {
                    for (std::size_t prev = 0; prev < k; ++prev) {
                        double dot = 0.;
                        for (std::size_t i = 0; i < n; ++i)
                            dot += v[i] * f.a.elements[i * rank + prev];
                        for (std::size_t i = 0; i < n; ++i)
                            v[i] -= dot * f.a.elements[i * rank + prev];
                    }
                }
                double squared_norm = 0.;
                for (const auto x : v) squared_norm += x * x;
                if (squared_norm > tolerance) {
                    for (std::size_t i = 0; i < n; ++i)
                        f.a.elements[i * rank + k] = v[i] / std::sqrt(squared_norm);
                    found = true;
                }
            }
            if (!found) throw std::runtime_error("hachiware: cannot complete CPU factor basis");
        }
    }
    if (!finite(f.b.elements)) throw std::overflow_error("hachiware: factor result overflows");
    return f;
}

FactorPair factorize_kv(const Matrix& keys, const Matrix& values,
                       std::size_t channels, std::size_t rank_k, std::size_t rank_v) {
    if (channels == 0 || keys.cols % channels != 0 ||
        keys.rows != values.rows || keys.cols != values.cols)
        throw std::invalid_argument("hachiware: K/V shape or head geometry mismatch");
    return {factorize(keys, rank_k), factorize(values, rank_v), channels};
}

std::vector<double> reconstruct_head(const Factor& f, std::size_t row,
                                     std::size_t head, std::size_t channels) {
    if (!shape(f.a) || !shape(f.b) || f.a.cols != f.b.rows || row >= f.a.rows ||
        channels == 0 || f.b.cols % channels != 0 || head >= f.b.cols / channels)
        throw std::invalid_argument("hachiware: invalid factor view");
    std::vector<double> result(channels);
    for (std::size_t j = 0; j < channels; ++j) {
        long double sum = 0.;
        for (std::size_t k = 0; k < f.b.rows; ++k)
            sum += static_cast<long double>(f.a.elements[row * f.a.cols + k]) *
                   f.b.elements[k * f.b.cols + head * channels + j];
        result[j] = static_cast<double>(sum);
    }
    if (!finite(result)) throw std::overflow_error("hachiware: invalid reconstruction");
    return result;
}

bool operator==(HeadId a, HeadId b) noexcept {
    return a.layer == b.layer && a.kv_head == b.kv_head;
}

std::vector<HeadScore> aggregate_scores(const std::vector<QueryScore>& scores,
                                        std::size_t query_heads, std::size_t kv_heads) {
    if (scores.empty() || query_heads == 0 || kv_heads == 0 || query_heads % kv_heads != 0)
        throw std::invalid_argument("hachiware: invalid calibrated GQA geometry");
    struct Layer {
        std::set<std::uint32_t> seen;
        std::map<std::uint32_t, std::vector<double>> per_head;
    };
    std::map<std::uint32_t, Layer> layers;
    for (const auto& entry : scores) {
        auto& layer = layers[entry.layer];
        if (entry.q_head >= query_heads || entry.kv_head >= kv_heads ||
            !std::isfinite(entry.score) || entry.score < 0. || entry.score > 1. ||
            entry.samples == 0 || !layer.seen.insert(entry.q_head).second)
            throw std::invalid_argument("hachiware: invalid calibrated query score");
        layer.per_head[entry.kv_head].push_back(entry.score);
    }
    std::vector<HeadScore> result;
    for (const auto& [layer_id, layer] : layers) {
        if (layer.seen.size() != query_heads || layer.per_head.size() != kv_heads)
            throw std::invalid_argument("hachiware: incomplete calibrated layer");
        for (const auto& [kv_head, group] : layer.per_head) {
            if (group.size() != query_heads / kv_heads)
                throw std::invalid_argument("hachiware: invalid per-head GQA mapping");
            // Order-independent score accumulation for deterministic ranking.
            auto values = group;
            std::sort(values.begin(), values.end());
            long double sum = 0.;
            for (const auto value : values) sum += value;
            const auto mean = sum / values.size();
            long double variance = 0.;
            for (const auto value : values) {
                const auto delta = value - mean;
                variance += delta * delta;
            }
            result.push_back({{layer_id, kv_head}, static_cast<double>(mean), values.back(),
                              static_cast<double>(variance / values.size())});
        }
    }
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        return a.mean == b.mean ? before(a.id, b.id) : a.mean > b.mean;
    });
    return result;
}

std::vector<HeadId> choose_anchors(const std::vector<HeadScore>& scb,
                                   std::size_t min_count, std::size_t max_count,
                                   double max_relative_gap) {
    if (min_count == 0 || max_count < min_count ||
        !std::isfinite(max_relative_gap) || max_relative_gap < 0. || max_relative_gap > 1.)
        throw std::invalid_argument("hachiware: invalid anchor policy");
    std::map<std::uint32_t, std::vector<HeadScore>> by_layer;
    std::set<std::pair<std::uint32_t, std::uint32_t>> seen;
    for (const auto& head : scb) {
        if (!std::isfinite(head.mean) || head.mean < 0. || head.mean > 1. ||
            !seen.emplace(head.id.layer, head.id.kv_head).second)
            throw std::invalid_argument("hachiware: invalid SCB head score");
        by_layer[head.id.layer].push_back(head);
    }
    std::vector<HeadId> selected;
    double best = -1.;
    for (auto& [layer, heads] : by_layer) {
        (void)layer;
        std::sort(heads.begin(), heads.end(), [](const auto& a, const auto& b) {
            return a.mean == b.mean ? before(a.id, b.id) : a.mean > b.mean;
        });
        for (auto count = min_count; count <= std::min(max_count, heads.size()); ++count) {
            const auto strongest = heads.front().mean;
            const auto weakest = heads[count - 1].mean;
            if (strongest - weakest > strongest * max_relative_gap) continue;
            const auto merit = weakest * std::sqrt(static_cast<double>(count));
            if (merit <= best) continue; // ties: earliest layer, then smallest count
            best = merit;
            selected.clear();
            for (std::size_t i = 0; i < count; ++i) selected.push_back(heads[i].id);
        }
    }
    if (selected.empty()) throw std::invalid_argument("hachiware: no eligible same-layer anchor");
    return selected;
}

std::vector<TokenId> anchor_order(const std::vector<Affinity>& affinity,
                                  const std::vector<TokenId>& mandatory,
                                  std::uint64_t limit) {
    validate_visibility(limit);
    const auto required = visible_set(mandatory, limit);
    if (affinity.empty()) throw std::invalid_argument("hachiware: empty affinity coverage");
    std::set<TokenId> seen;
    std::vector<Affinity> optional;
    for (const auto& item : affinity) {
        if (item.id >= limit || !std::isfinite(item.score) || !seen.insert(item.id).second)
            throw std::invalid_argument("hachiware: invalid anchor affinity");
        if (!required.count(item.id)) optional.push_back(item);
    }
    for (const auto id : required)
        if (!seen.count(id)) throw std::invalid_argument("hachiware: mandatory affinity missing");
    std::sort(optional.begin(), optional.end(), [](const auto& a, const auto& b) {
        return a.score == b.score ? a.id < b.id : a.score > b.score;
    });
    std::vector<TokenId> result(required.begin(), required.end());
    result.reserve(affinity.size());
    for (const auto& item : optional) result.push_back(item.id);
    return result;
}

std::vector<TokenId> gather_retained(const std::vector<TokenId>& order,
                                     const std::vector<TokenId>& retained,
                                     const std::vector<TokenId>& mandatory,
                                     std::size_t budget, std::uint64_t limit) {
    validate_visibility(limit);
    const auto allowed = visible_set(retained, limit);
    const auto required = visible_set(mandatory, limit);
    const auto ordered = visible_set(order, limit);
    if (budget == 0 || required.size() > budget || allowed.empty())
        throw std::invalid_argument("hachiware: invalid EB budget");
    for (const auto id : required)
        if (!allowed.count(id) || !ordered.count(id))
            throw std::invalid_argument("hachiware: mandatory EB position unavailable");
    const auto goal = std::min(budget, allowed.size());
    std::vector<TokenId> result(required.begin(), required.end());
    result.reserve(goal);
    for (const auto id : order) {
        if (result.size() == goal) break;
        if (allowed.count(id) && !required.count(id)) result.push_back(id);
    }
    if (result.size() != goal)
        throw std::invalid_argument("hachiware: insufficient shared order coverage");
    return result;
}

HeadRows reconstruct_active(const FactorPair& factors, HeadId head, std::size_t factor_head,
                            const std::vector<TokenId>& factor_positions,
                            const std::vector<TokenId>& selected, std::uint64_t limit,
                            const RopeTransform& apply_rope) {
    validate_visibility(limit);
    if (!apply_rope || factor_positions.empty() || selected.empty() ||
        factor_positions.size() != factors.keys.a.rows ||
        factor_positions.size() != factors.values.a.rows ||
        factors.keys.b.cols != factors.values.b.cols ||
        !std::is_sorted(factor_positions.begin(), factor_positions.end()))
        throw std::invalid_argument("hachiware: invalid factor-to-position manifest");
    (void)visible_set(factor_positions, limit);
    const auto positions = visible_set(selected, limit);
    HeadRows rows{head, factors.channels_per_head, {positions.begin(), positions.end()}, {}, {}};
    for (const auto id : rows.positions) {
        const auto at = std::lower_bound(factor_positions.begin(), factor_positions.end(), id);
        if (at == factor_positions.end() || *at != id)
            throw std::invalid_argument("hachiware: factor position not found");
        const auto token_row = static_cast<std::size_t>(at - factor_positions.begin());
        auto key = reconstruct_head(factors.keys, token_row, factor_head, rows.channels);
        auto value = reconstruct_head(factors.values, token_row, factor_head, rows.channels);
        apply_rope(id, key);
        if (key.size() != rows.channels || !finite(key))
            throw std::invalid_argument("hachiware: invalid post-RoPE key");
        rows.keys.insert(rows.keys.end(), key.begin(), key.end());
        rows.values.insert(rows.values.end(), value.begin(), value.end());
    }
    return rows;
}

HeadRows gather_eb_rows(const HeadRows& retained, const std::vector<TokenId>& order,
                       const std::vector<TokenId>& mandatory,
                       std::size_t budget, std::uint64_t limit) {
    validate_visibility(limit);
    if (retained.channels == 0 || retained.positions.empty() ||
        retained.channels > retained.keys.max_size() / retained.positions.size() ||
        retained.keys.size() != retained.positions.size() * retained.channels ||
        retained.keys.size() != retained.values.size() || !std::is_sorted(retained.positions.begin(),
        retained.positions.end()) || !finite(retained.keys) || !finite(retained.values))
        throw std::invalid_argument("hachiware: invalid EB head storage");
    const auto selected = gather_retained(order, retained.positions, mandatory, budget, limit);
    HeadRows rows{retained.head, retained.channels, selected, {}, {}};
    std::sort(rows.positions.begin(), rows.positions.end());
    for (const auto id : rows.positions) {
        const auto index = static_cast<std::size_t>(std::lower_bound(retained.positions.begin(),
            retained.positions.end(), id) - retained.positions.begin());
        const auto first = static_cast<std::ptrdiff_t>(index * rows.channels);
        const auto last = first + static_cast<std::ptrdiff_t>(rows.channels);
        rows.keys.insert(rows.keys.end(), retained.keys.begin() + first, retained.keys.begin() + last);
        rows.values.insert(rows.values.end(), retained.values.begin() + first, retained.values.begin() + last);
    }
    return rows;
}

ActiveBanks::ActiveBanks(ActiveBank initial) {
    validate_bank(initial);
    current_ = std::make_shared<const ActiveBank>(std::move(initial));
}

std::shared_ptr<const ActiveBank> ActiveBanks::acquire() const {
    const std::lock_guard<std::mutex> guard(mutex_);
    return current_;
}

bool ActiveBanks::publish(const std::shared_ptr<const ActiveBank>& captured, ActiveBank next,
                          CommittedBoundary commit) {
    if (!captured || captured->epoch == std::numeric_limits<std::uint64_t>::max() ||
        next.generation != captured->generation || next.generation != commit.generation ||
        next.epoch != commit.epoch || next.visible_exclusive != commit.visible_exclusive ||
        next.epoch != captured->epoch + 1 || next.visible_exclusive < captured->visible_exclusive)
        return false;
    validate_bank(next);
    // Preserve the manifest's physical geometry across active refreshes.
    if (next.heads.size() != captured->heads.size()) return false;
    for (std::size_t i = 0; i < next.heads.size(); ++i) {
        if (!(next.heads[i].head == captured->heads[i].head) ||
            next.heads[i].channels != captured->heads[i].channels) return false;
    }
    auto ready = std::make_shared<const ActiveBank>(std::move(next));
    const std::lock_guard<std::mutex> guard(mutex_);
    if (captured != current_) return false;
    current_ = std::move(ready);
    return true;
}
} // namespace herd::hachiware
