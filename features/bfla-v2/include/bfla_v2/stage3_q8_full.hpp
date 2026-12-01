#pragma once

// Private CPU pre-gate tensor oracle over externally captured native Q8.
// Full support is the only admitted policy; does not hook/read live GPU.
#include "bfla_v2/stage2_prefix.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace herd::bfla_v2::stage3 {
using index_reference::Index;
constexpr std::size_t width=256, q_heads=16, kv_heads=2, groups=width/32,
                      code_stride=kv_heads*width, scale_stride=kv_heads*groups;
using Query=std::array<float,q_heads*width>;
using PreGate=Query;
struct Plane {
    const std::int8_t* codes;
    const std::uint16_t* scales;
    std::size_t code_count, scale_count;
};
struct Backing {
    Plane key, value;
    // Captured complete-row horizon, not allocation capacity. Producer
    // guarantees exact contiguous prefix, matching layer, stream and generation.
    Index ready_exclusive;
};
struct Coverage { Index first, exclusive, rows_per_head; };

inline double scale_value(std::uint16_t h) {
    const unsigned e=(h>>10)&31, m=h&1023;
    if ((h&0x8000) || e==31) throw std::invalid_argument("invalid native Q8 scale");
    return e ? std::ldexp(1024.0+m,static_cast<int>(e)-25) : std::ldexp(double(m),-24);
}

inline double sample(const Plane& plane, Index row, std::size_t head, std::size_t j) {
    const auto c=plane.codes[row*code_stride + head*width+j];
    if (c==-128) throw std::invalid_argument("invalid native Q8 code");
    return c*scale_value(plane.scales[row*scale_stride+head*groups+j/32]);
}

inline Coverage evaluate_full(const Backing& kv, const Query& q, Index query_position, Index block_rows,
                              const std::vector<stage2::Occupancy>& occupancy, PreGate& dst) {
    constexpr Index max_host_rows=524288; // arithmetic bound only, not device capacity.
    if (kv.ready_exclusive==0 || kv.ready_exclusive>max_host_rows ||
        query_position>=kv.ready_exclusive || block_rows==0 || block_rows>max_host_rows)
        throw std::invalid_argument("invalid Stage3 full-support geometry");
    for (const auto& p:{kv.key,kv.value})
        if (!p.codes || !p.scales || p.code_count < kv.ready_exclusive*code_stride ||
            p.scale_count < kv.ready_exclusive*scale_stride)
            throw std::invalid_argument("invalid Stage3 Q8 plane extents");
    for (float x:q) if (!std::isfinite(x)) throw std::invalid_argument("nonfinite Stage3 query");

    const auto visible=query_position+1;
    const auto blocks=index_reference::ceil_div(visible,block_rows);
    if (occupancy.size()!=blocks)
        throw std::invalid_argument("Stage3 requires full support; sparse route disabled");
    for (Index b=0;b<blocks;++b) {
        const auto at=b*block_rows;
        if (!(occupancy[b]==stage2::Occupancy{b,at,at+std::min(visible-at,block_rows)}))
            throw std::invalid_argument("Stage3 incomplete, reordered, padded or future occupancy");
    }

    PreGate candidate{};
    std::array<double,width> acc{};
    for (std::size_t h=0;h<q_heads;++h) {
        const auto kv_head=h/(q_heads/kv_heads);
        acc.fill(0.0);
        double mx=-std::numeric_limits<double>::infinity(), mass=0.0;
        Index seen=0;
        for (const auto& span:occupancy)
            for (Index row=span.first;row<span.exclusive;++row) {
                double dot=0;
                for (std::size_t j=0;j<width;++j)
                    dot += static_cast<double>(q[h*width+j])*sample(kv.key,row,kv_head,j);
                const auto logit=dot/16.0; // 1/sqrt(256)
                if (!std::isfinite(logit)) throw std::invalid_argument("nonfinite Stage3 score");
                const auto next=std::max(mx,logit);
                const auto old=std::exp(mx-next), weight=std::exp(logit-next);
                mass=old*mass+weight;
                for (std::size_t j=0;j<width;++j)
                    acc[j]=old*acc[j]+weight*sample(kv.value,row,kv_head,j);
                mx=next;
                ++seen;
            }
        if (seen!=visible || !std::isfinite(mass) || mass<=0)
            throw std::logic_error("invalid Stage3 normalization/coverage");
        for (std::size_t j=0;j<width;++j) {
            const auto x=acc[j]/mass;
            if (!std::isfinite(x) || std::abs(x)>std::numeric_limits<float>::max())
                throw std::invalid_argument("nonfinite Stage3 pre-gate output");
            candidate[h*width+j]=static_cast<float>(x);
        }
    }
    dst=candidate;  // Observer-visible only after every head has succeeded.
    return {0,visible,visible};
}

struct Difference { double max_abs, rms; };
inline Difference compare_pre_gate(const PreGate& observed,const PreGate& reference) {
    double maximum=0, sq=0;
    for (std::size_t i=0;i<observed.size();++i) {
        if (!std::isfinite(observed[i]) || !std::isfinite(reference[i]))
            throw std::invalid_argument("nonfinite Stage3 tensor comparison");
        const auto d=static_cast<double>(observed[i])-reference[i];
        maximum=std::max(maximum,std::abs(d));
        sq+=d*d;
    }
    return {maximum,std::sqrt(sq/observed.size())};
}
} // namespace herd::bfla_v2::stage3
