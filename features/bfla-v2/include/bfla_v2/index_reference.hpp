#pragma once

// CPU equation reference for arXiv:2605.12193v2. No runtime policy/defaults.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace herd::bfla_v2::index_reference {
using std::invalid_argument;
using Index = std::uint64_t;

inline Index ceil_div(Index a, Index b) { return a / b + (a % b != 0); }

inline Index checked_mul(Index a, Index b) {
    if (a && b > std::numeric_limits<Index>::max() / a)
        throw invalid_argument("packed row span overflow");
    return a*b;
}

// Explicit token-wise head-major input, already post-RoPE. Paper eq. 2–5.
inline std::vector<double> feature(const std::vector<double>& rows, std::size_t heads,
                                   std::size_t d, std::size_t di, double eps) {
    if (!heads || !d || !di || (di & (di-1)) || d % di || rows.size() % d ||
        rows.size()/d != heads || !std::isfinite(eps) || eps <= 0)
        throw invalid_argument("invalid feature geometry");
    const auto group = d/di;
    std::vector<long double> f(di, 0);
    for (std::size_t h = 0; h < heads; ++h) {
        const auto begin = rows.begin() + h*d;
        long double sq = 0;
        for (std::size_t k = 0; k < d; ++k) {
            const long double x = begin[k];
            if (!std::isfinite(x)) throw invalid_argument("non-finite feature input");
            sq += x*x;
        }
        const long double denom =
            std::sqrt(sq/d + eps) * std::sqrt(static_cast<long double>(group)) * heads;
        for (std::size_t k = 0; k < d; ++k) f[k/group] += begin[k]/denom;
    }
    long double sq = 0;
    for (const auto x : f) sq += x*x;
    const long double scale = 1 / (std::sqrt(sq/di + eps) * std::sqrt(static_cast<long double>(di)));
    for (auto& x : f) x *= scale; // includes orthonormal WHT scale
    for (std::size_t step = 1; step < di; step *= 2) {
        for (std::size_t base = 0; base < di; base += step*2) {
            for (std::size_t k = base; k < base+step; ++k) {
                const auto a = f[k], b = f[k+step];
                f[k] = a+b;
                f[k+step] = a-b;
            }
        }
    }
    return {f.begin(),f.end()};
}

inline double decode_e4m3fn(std::uint8_t bits) {
    const unsigned b = bits & 0x7f;
    if (b == 0x7f) throw invalid_argument("non-finite FP8 code");
    const unsigned exp = b >> 3, mantissa = b & 7;
    const double x = exp == 0 ? std::ldexp(double(mantissa), -9)
                              : std::ldexp(double(mantissa+8), int(exp)-10);
    return bits & 0x80 ? -x : x;
}

// Finite E4M3FN with nearest-even and saturation. Never emits the NaN code.
inline std::uint8_t encode_e4m3fn(double x) {
    if (!std::isfinite(x)) throw invalid_argument("non-finite FP8 input");
    const auto sign = std::signbit(x) ? 0x80u : 0u;
    const auto value = std::abs(x);
    unsigned lo = 0, hi = 126;
    while (lo < hi) {
        const unsigned mid = (lo+hi)/2;
        if (decode_e4m3fn(mid) < value) lo = mid+1;
        else hi = mid;
    }
    if (lo && decode_e4m3fn(lo) != value) {
        const double below = value-decode_e4m3fn(lo-1);
        const double above = decode_e4m3fn(lo)-value;
        if (below < above || (below == above && (lo & 1))) --lo;
    }
    return static_cast<std::uint8_t>(lo | sign);
}

struct BlockFeature {
    std::vector<std::uint8_t> codes;
    double scale;
};

// Paper eq. 6, with the released generalized kernel's explicit 1e-6 floor.
inline BlockFeature pool(const std::vector<double>& features, std::size_t di) {
    if (features.empty() || !di || features.size()%di)
        throw invalid_argument("invalid pooled features");
    std::vector<long double> means(di,0);
    for (std::size_t i = 0; i < features.size(); ++i) {
        if (!std::isfinite(features[i])) throw invalid_argument("non-finite pooled feature");
        means[i%di] += features[i];
    }
    long double peak = 1.e-6L;
    for (auto& m : means) {
        m /= features.size()/di;
        peak = std::max(peak,std::abs(m));
    }
    BlockFeature result{{}, static_cast<double>(peak / 448)};
    for (auto m : means) result.codes.push_back(encode_e4m3fn(static_cast<double>(m/result.scale)));
    return result;
}

// Packed rows [first,last) relative to the selection segment, not the prompt.
struct PackedTile { Index first; Index last; Index first_position; Index last_position; };

inline PackedTile tile(Index segment_start, Index segment_length,
                       Index group, Index tile_rows, Index tile_id) {
    if (!segment_length || !group || !tile_rows ||
        segment_length-1 > std::numeric_limits<Index>::max()-segment_start)
        throw invalid_argument("invalid tile geometry");
    const Index span = checked_mul(segment_length,group);
    const Index start = checked_mul(tile_rows,tile_id);
    if (start >= span) throw invalid_argument("tile has no rows");
    const Index end = start+std::min(tile_rows,span-start);
    return {start,end,segment_start+start/group,segment_start+(end-1)/group};
}

// Paper eq. 8. Repeated heads contribute multiplicity to log-sum-exp.
inline double score(const std::vector<double>& compact_queries, const BlockFeature& key,
                    const PackedTile& t, Index group) {
    const auto di = key.codes.size();
    if (!group || !di || compact_queries.size()%di || t.first >= t.last ||
        (t.last-1)/group >= compact_queries.size()/di ||
        !std::isfinite(key.scale) || key.scale <= 0)
        throw invalid_argument("invalid tile score geometry");
    std::vector<double> restored;
    for (const auto code : key.codes) restored.push_back(decode_e4m3fn(code));
    double peak=0, mass=0;
    for (Index r = t.first; r < t.last;) {
        const auto token = r/group;
        const auto row_count = std::min(t.last-r,group-r%group);
        double dot = 0;
        for (std::size_t j = 0; j < di; ++j) {
            const auto x = compact_queries[token*di+j];
            if (!std::isfinite(x)) throw invalid_argument("non-finite query feature");
            dot += x*restored[j];
        }
        const double u = std::max(dot,0.0) * (key.scale/std::sqrt(double(di)));
        if (!std::isfinite(u)) throw invalid_argument("non-finite index score");
        const double max = std::max(peak,u);
        mass = mass * std::exp(peak-max) + double(row_count)*std::exp(u-max);
        peak = max;
        r += row_count;
    }
    return peak+std::log(mass);
}

// Exact rational eta avoids binary floating ceil artefacts at integer boundaries.
// To keep arithmetic portable, reject unsupported multiplication overflow.
struct Ratio { Index numerator; Index denominator; };

inline Index quota(Index visible, Index block, Ratio eta, Index minimum,
                   std::optional<Index> maximum) {
    if (!visible || !block || !eta.numerator || eta.numerator > eta.denominator ||
        !minimum || (maximum && *maximum < minimum))
        throw invalid_argument("invalid token-unit budget");
    Index k = ceil_div(checked_mul(visible,eta.numerator),eta.denominator);
    if (maximum) k=std::min(k,*maximum);
    return ceil_div(std::min(visible,std::max(k,minimum)),block);
}

inline Index protected_from(Index prompt, Index group, Index reference_rows,
                            Index tail_groups, Index short_threshold) {
    if (!prompt || !group || !reference_rows || !short_threshold)
        throw invalid_argument("invalid tail geometry");
    if (!tail_groups) return prompt;
    if (prompt <= short_threshold) return 0;
    const Index n = ceil_div(checked_mul(prompt,group),reference_rows);
    return n <= tail_groups ? 0 : checked_mul(n-tail_groups,reference_rows)/group;
}

// Paper Appendix A; each scores entry is one available dense-prefix block.
// Unlike the B0 adaptation, infeasible mandatory quotas are rejected.
inline std::vector<Index> select(const PackedTile& t, Index block, Index quota_blocks,
                                  Index sink, Index local_alignment, Index local_windows,
                                  const std::vector<double>& scores) {
    if (!block || !local_alignment || !local_windows || t.first_position>t.last_position)
        throw invalid_argument("invalid selection geometry");
    const Index last_block=t.last_position/block;
    if (scores.empty() || scores.size()-1 != last_block || quota_blocks > scores.size())
        throw invalid_argument("scores do not cover the causal candidate prefix");
    const auto f=t.first_position/local_alignment;
    const auto aligned=local_alignment*(f >= local_windows-1 ? f-(local_windows-1) : 0);
    const auto local=std::min(t.first_position/block,aligned/block);
    std::vector<Index> fixed, free;
    for (Index j=0;j<scores.size();++j) {
        if (j < ceil_div(sink,block) || j >= local) fixed.push_back(j);
        else {
            if (!std::isfinite(scores[j])) throw invalid_argument("non-finite optional score");
            free.push_back(j);
        }
    }
    if (fixed.size() > quota_blocks) throw invalid_argument("mandatory support exceeds quota");
    const auto choose = quota_blocks-fixed.size();
    std::partial_sort(free.begin(),free.begin()+choose,free.end(),[&](Index l,Index r){
        return scores[l] != scores[r] ? scores[l] > scores[r] : l < r;
    });
    fixed.insert(fixed.end(),free.begin(),free.begin()+choose);
    std::sort(fixed.begin(),fixed.end());
    return fixed;
}
}  // namespace herd::bfla_v2::index_reference
