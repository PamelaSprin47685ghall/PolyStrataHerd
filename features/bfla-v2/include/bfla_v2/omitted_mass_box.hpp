#pragma once
// Diagnostic only. No numerical certification or routing decision.
#include "bfla_v2/sparse_stage3_diagnostic.hpp"

namespace herd::bfla_v2::omission_box {
using stage3::Index;
struct Domain {
    const void *engine,*block,*stream;
    std::uint64_t generation;
    unsigned layer;
    Index first,rows;
    friend bool operator==(Domain a,Domain b) {
        return a.engine==b.engine && a.block==b.block && a.stream==b.stream &&
               a.generation==b.generation && a.layer==b.layer && a.first==b.first && a.rows==b.rows;
    }
};
enum class Scores { pure_decoded_dot, unsupported };
// A trusted caller attests identity and immutability for each live evaluation.
// No cached extrema are accepted: decode directly within the causal domain.
struct KeySource { Domain domain; stage3::Plane key; Index ready_exclusive; };
struct Request {
    Domain live;
    Index query;
    std::size_t query_head,kv_head;
    const stage3::Query& q;
    const stage2::Policy& policy;
    const std::vector<stage2::Occupancy>& keep;
    long double scale;
    Scores scores;
};
struct Result {
    Index omitted=0;
    std::vector<stage2::Occupancy> dropped;
    // Absent when unrepresentable or numerically indistinguishable from 1.
    // Present is a real-arithmetic upper-bound formula evaluated in floating
    // point, NOT an outward-rounded upper bound or safe gate.
    std::optional<long double> floating_upper;
};
inline Result estimate(const KeySource& src,const Request& r) {
    if (!(src.domain==r.live) || !r.live.engine || !r.live.block || !r.live.stream ||
        !r.live.generation || r.live.layer<3 || r.live.layer>39 || r.live.layer%4!=3 ||
        !r.live.rows || r.live.first>=stage1::Shadow::cap ||
        r.live.rows>stage1::Shadow::cap-r.live.first ||
        src.ready_exclusive!=r.live.first+r.live.rows ||
        r.query<r.live.first || r.query>=src.ready_exclusive ||
        r.query_head>=stage3::q_heads || r.kv_head!=r.query_head/(stage3::q_heads/stage3::kv_heads) ||
        r.scores!=Scores::pure_decoded_dot || !std::isfinite(r.scale) || r.scale<0)
        throw std::invalid_argument("unattested box-bound domain or score model");
    const auto support=sparse_diagnostic::check_support(r.policy,r.query,src.ready_exclusive,r.keep);
    const auto n=src.ready_exclusive;
    if (!src.key.codes || !src.key.scales || src.key.code_count!=n*stage3::code_stride ||
        src.key.scale_count!=n*stage3::scale_stride)
        throw std::invalid_argument("noncanonical Q8 bound source");
    using Vec=approx::Vector;
    Vec q{};
    for (std::size_t j=0;j<q.size();++j) {
        q[j]=r.q[r.query_head*stage3::width+j];
        if (!std::isfinite(q[j])) throw std::invalid_argument("nonfinite box-bound query");
    }
    const auto visible=r.query+1;
    Result out;
    out.omitted=visible-support.keep.size();
    if (!out.omitted) { out.floating_upper=0; return out; }
    const auto rows=r.policy.block_rows;
    auto it=r.keep.begin();
    for (Index begin=0;begin<visible;begin+=rows) {
        if (it!=r.keep.end() && it->first==begin) { ++it; continue; }
        const auto end=begin+std::min(rows,visible-begin);
        out.dropped.push_back({begin/rows,begin,end});
    }
    const auto inf=std::numeric_limits<long double>::infinity();
    auto peak=-inf;
    std::vector<long double> kept;
    for (const auto row:support.keep) {
        long double dot=0;
        for (std::size_t j=0;j<q.size();++j)
            dot+=q[j]*stage3::sample(src.key,row,r.kv_head,j);
        kept.push_back(dot*r.scale);
        if (!std::isfinite(kept.back())) return out;
        peak=std::max(peak,kept.back());
    }
    std::vector<long double> upper;
    for (const auto span:out.dropped) {
        Vec lo{},hi{};
        lo.fill(inf); hi.fill(-inf);
        for (auto row=span.first;row<span.exclusive;++row)
            for (std::size_t j=0;j<q.size();++j) {
                const auto val=static_cast<long double>(stage3::sample(src.key,row,r.kv_head,j));
                lo[j]=std::min(lo[j],val);
                hi[j]=std::max(hi[j],val);
            }
        long double dot=0;
        for (std::size_t j=0;j<q.size();++j) dot+=q[j]*(q[j]<0?lo[j]:hi[j]);
        upper.push_back(dot*r.scale);
        if (!std::isfinite(upper.back())) return out;
        peak=std::max(peak,upper.back());
    }
    long double zl=0,zu=0;
    for (auto x:kept) {
        const auto e=std::exp(x-peak);
        if (!(e>0)) return out;
        zl+=e;
    }
    for (std::size_t i=0;i<upper.size();++i) {
        const auto e=std::exp(upper[i]-peak);
        if (!(e>0)) return out;
        zu+=(out.dropped[i].exclusive-out.dropped[i].first)*e;
    }
    if (zl>0 && zu>0 && std::isfinite(zl+zu)) {
        const auto mass=zu/(zu+zl);
        if (mass>0 && mass<1) out.floating_upper=mass;
    }
    return out;
}
} // namespace herd::bfla_v2::omission_box
