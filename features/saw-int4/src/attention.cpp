#include "saw/attention.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace herd::saw {
namespace {
bool same_format(const Format& a, const Format& b) {
    return a.hadamard == b.hadamard && a.group == b.group && a.scale == b.scale;
}
void validate_partial(const Partial& p) {
    if (p.l == 0.) {
        if (p.m != -std::numeric_limits<double>::infinity() ||
            std::any_of(p.u.begin(), p.u.end(), [](double u) { return u != 0.; }))
            throw std::invalid_argument("SAW: invalid empty softmax partial");
    } else if (!std::isfinite(p.m) || !std::isfinite(p.l) || p.l < 1. || p.u.empty() ||
               std::any_of(p.u.begin(), p.u.end(), [](double u) { return !std::isfinite(u); })) {
        throw std::domain_error("SAW: invalid nonempty softmax partial");
    }
}
}  // namespace
Partial merge(const Partial& a, const Partial& b) {
    validate_partial(a);
    validate_partial(b);
    if (!a.u.empty() && !b.u.empty() && a.u.size() != b.u.size())
        throw std::invalid_argument("SAW: inconsistent partial width");
    if (a.l == 0.) return b;
    if (b.l == 0.) return a;
    const auto m = std::max(a.m, b.m);
    const auto aw = std::exp(a.m - m), bw = std::exp(b.m - m);
    Partial out{m, a.l * aw + b.l * bw, std::vector<double>(a.u.size())};
    for (std::size_t i = 0; i < out.u.size(); ++i) out.u[i] = aw * a.u[i] + bw * b.u[i];
    validate_partial(out);
    return out;
}
void accumulate(Partial& p, double score, const std::vector<double>& value) {
    p = merge(p, Partial{score, 1., value});
}
std::vector<double> finalize(const Partial& p) {
    validate_partial(p);
    if (p.l == 0.) throw std::invalid_argument("SAW: no visible key");
    auto out = p.u;
    for (double& x : out) x /= p.l;
    return out;
}
std::vector<double> attention(
    const std::vector<double>& q,
    const std::vector<PackedRow>& keys,
    const std::vector<PackedRow>& values,
    const std::vector<std::uint64_t>& positions,
    std::uint64_t query_position,
    std::size_t keys_per_split) {
    if (keys.empty() || keys.size() != values.size() || keys.size() != positions.size() || !keys_per_split)
        throw std::invalid_argument("SAW: invalid attention shape");
    if (std::adjacent_find(positions.begin(), positions.end(), std::greater_equal<std::uint64_t>{})
        != positions.end())
        throw std::invalid_argument("SAW: positions must be strictly increasing");
    const auto n = static_cast<std::size_t>(
        std::upper_bound(positions.begin(), positions.end(), query_position) - positions.begin());
    if (!n) throw std::invalid_argument("SAW: no visible key");
    validate_format(keys[0].format, q.size());
    validate_format(values[0].format, q.size());
    const bool rotated_v = values[0].domain == Domain::rotated_value;
    if (!rotated_v && values[0].domain != Domain::value)
        throw std::invalid_argument("SAW: invalid value domain");
    const auto rotated_q = wht(q, keys[0].format.hadamard);
    const auto inv_sqrt_dim = 1. / std::sqrt(static_cast<double>(q.size()));
    Partial total, shard;
    for (std::size_t i = 0; i < n; ++i) {
        const auto& k = keys[i];
        const auto& v = values[i];
        if (k.domain != Domain::rotated_post_rope || v.domain != values[0].domain ||
            !same_format(k.format, keys[0].format) || !same_format(v.format, values[0].format) ||
            k.codes.size() != q.size() / 2 || v.codes.size() != q.size() / 2)
            throw std::invalid_argument("SAW: attention domain/format mismatch");
        const auto decoded_k = decode(k);
        const auto score = std::inner_product(rotated_q.begin(), rotated_q.end(), decoded_k.begin(), 0.)
            * inv_sqrt_dim;
        accumulate(shard, score, decode(v));
        if ((i + 1) % keys_per_split == 0) {
            total = merge(total, shard);
            shard = Partial{};
        }
    }
    auto out = finalize(merge(total, shard));
    return rotated_v ? wht(out, values[0].format.hadamard) : out;
}
}  // namespace herd::saw
