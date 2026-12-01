#pragma once

// Isolated CPU diagnostic; never modifies the engine, router, or quality gates.
#include "bfla_v2/stage3_q8_full.hpp"

namespace herd::bfla_v2::approx {
using stage3::Index;
using Vector=std::array<long double,stage3::width>;
struct Request {
    Index query_position;
    std::size_t query_head;
    std::size_t physical_kv_head;
    // Fixed pre-softmax scores of this query/head, in absolute row order.
    // The producer, not this host helper, attests score/representation identity.
    const std::vector<double>& scores;
    const std::vector<Index>& kept, mandatory;
};
struct Result {
    long double omitted_mass=0;
    bool dropped_nonempty=false;
    Vector full{}, retained{}, dropped{}, bound{};
    long double max_identity_residual=0, max_bound_excess=0;
};

inline Result diagnose(const stage3::Backing& b, const Request& r) {
    constexpr Index max_rows=524288;
    if (!b.ready_exclusive || b.ready_exclusive>max_rows || r.query_position>=b.ready_exclusive ||
        r.query_head>=stage3::q_heads || r.physical_kv_head!=r.query_head/(stage3::q_heads/stage3::kv_heads) ||
        r.scores.size()!=b.ready_exclusive || r.kept.empty() ||
        !b.value.codes || !b.value.scales ||
        b.value.code_count<b.ready_exclusive*stage3::code_stride ||
        b.value.scale_count<b.ready_exclusive*stage3::scale_stride)
        throw std::invalid_argument("bad BFLA approximation geometry/GQA");
    const Index n=r.query_position+1;
    auto ordered=[n](const auto& v) {
        return (v.empty() || v.back()<n) && std::adjacent_find(v.begin(),v.end(),[](Index a, Index b) {
            return a>=b;
        })==v.end();
    };
    if (!ordered(r.kept) || !ordered(r.mandatory) ||
        !std::includes(r.kept.begin(),r.kept.end(),r.mandatory.begin(),r.mandatory.end()))
        throw std::invalid_argument("invalid BFLA kept/mandatory support");
    // Structural validation completes before reading any scores or values.
    const auto inf=std::numeric_limits<long double>::infinity();
    std::array<long double,2> peak{-inf,-inf}, local{}, common{};
    auto member=r.kept.begin();
    for (Index i=0;i<n;++i) {
        const auto x=static_cast<long double>(r.scores[i]);
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite visible score");
        const bool kept=member!=r.kept.end() && *member==i;
        if (kept) ++member;
        auto& m=peak[kept?0:1];
        m=std::max(m,x);
    }
    Result out;
    out.dropped_nonempty=r.kept.size()!=n;
    std::array<Vector,2> grouped{};
    Vector full_sum{}, low{}, high{};
    low.fill(inf);
    high.fill(-inf);
    const auto common_peak=std::max(peak[0],peak[1]);
    member=r.kept.begin();
    for (Index i=0;i<n;++i) {
        const bool kept=member!=r.kept.end() && *member==i;
        if (kept) ++member;
        const auto g=kept?0:1;
        const auto x=static_cast<long double>(r.scores[i]);
        const auto wc=std::exp(x-common_peak), wg=std::exp(x-peak[g]);
        common[g]+=wc;
        local[g]+=wg;
        for (std::size_t j=0;j<stage3::width;++j) {
            const auto v=static_cast<long double>(stage3::sample(b.value,i,r.physical_kv_head,j));
            low[j]=std::min(low[j],v);
            high[j]=std::max(high[j],v);
            full_sum[j]+=wc*v;
            grouped[g][j]+=wg*v;
        }
    }
    const auto mass=common[0]+common[1];
    out.omitted_mass=common[1]/mass;
    for (std::size_t j=0;j<stage3::width;++j) {
        out.full[j]=full_sum[j]/mass;
        out.retained[j]=grouped[0][j]/local[0];
        if (out.dropped_nonempty) out.dropped[j]=grouped[1][j]/local[1];
        const auto change=out.full[j]-out.retained[j];
        const auto predicted=out.omitted_mass*(out.dropped[j]-out.retained[j]);
        out.bound[j]=out.omitted_mass*(high[j]-low[j]);
        out.max_identity_residual=std::max(out.max_identity_residual,std::abs(change-predicted));
        out.max_bound_excess=std::max(out.max_bound_excess,std::abs(change)-out.bound[j]);
    }
    return out;
}
} // namespace herd::bfla_v2::approx
