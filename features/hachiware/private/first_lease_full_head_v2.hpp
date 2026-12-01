#pragma once

#include "full_head_attention_diagnostic.hpp"
#include "full_head_mixed_output.hpp"

namespace herd::hachiware::sage::row_gram {

struct FullHeadRankV2 {
    std::size_t rank{};
    MixedDifference joined, key_only, value_only;
};
struct FirstLeaseFullHeadV2 {
    PublicationTicket source;
    BoundTextRope rope;
    std::array<FullHeadRankV2,2> ranks;
};

// Host-only observer composition. A future native caller must independently
// attribute the ordinary causal route, model, rotary policy and selected Q
// layer. Call synchronously while the accepted completion ticket is live.
inline std::optional<FirstLeaseFullHeadV2> diagnose_first_lease_full_head_v2(
        const CaptureBridge& bridge,const PublicationTicket& ticket,const BoundTextRope& rope) {
    static_assert(max_rows==8 && width==256);
    constexpr std::size_t n=8, query_head=9, kv_head=1, layer=39;
    constexpr TokenId query_pos=n-1;
    constexpr double scale=1./16;
    if(ticket.base.committed!=0 || ticket.frontier.committed!=57) return std::nullopt;
    // Reuse pinned V1 provenance/geometry and observed-rotation checks without
    // altering its source or interpreting its one-coordinate metric as V2.
    const TextCoordinateRequest admission{{layer,kv_head},query_head,255,query_pos,
        {0,1,2,3,4,5,6,7},rope,scale,n,n};
    if(!diagnose_first_lease_prefix(bridge,ticket,admission)) return std::nullopt;

    std::array<float,query_width> q{};
    if(bridge.accepted_anchor_query(ticket,layer,query_pos,q)!=kv::Status::ok)
        return std::nullopt;
    const auto* query=q.data()+query_head*width;
    Matrix key{};
    MixedInput native{};
    constexpr auto off=kv_head*width;
    for(std::size_t i=0;i<n;++i) {
        KvRow row{};
        if(bridge.read(layer,i,row)!=kv::Status::ok) return std::nullopt;
        native.positions[i]=i;
        for(std::size_t j=0;j<width;++j) {
            key[i*width+j]=row.normalized_pre_rope_k[off+j];
            native.values[i*width+j]=row.original_v[off+j];
            native.scores[i]+=double(query[j])*row.native_post_rope_k[off+j];
        }
    }
    const auto rank_result=[&](std::size_t rank)->std::optional<FullHeadRankV2> {
        Fit k{},v{};
        if(detail::solve(key,n,rank,k)!=Result::ok ||
           detail::solve(native.values,n,rank,v)!=Result::ok) return std::nullopt;
        const auto value=[](const Fit& f,std::size_t row,std::size_t col) {
            double x=0;
            for(std::size_t p=0;p<f.rank;++p) x+=f.u[row*max_rows+p]*f.thin[p*width+col];
            return x;
        };
        auto key_only=native, value_only=native;
        const auto rotation=static_cast<std::size_t>(rope.dimensions), half=rotation/2;
        for(std::size_t i=0;i<n;++i) {
            key_only.scores[i]=0;
            // Native Q and native K are already post-RoPE. Apply the
            // externally attributed split rotation only to reconstructed K.
            for(std::size_t j=0;j<half;++j) {
                const float angle=float(i)*std::pow(rope.theta_scale,float(j));
                const double c=std::cos(angle),s=std::sin(angle);
                const double a=value(k,i,j),b=value(k,i,j+half);
                key_only.scores[i]+=query[j]*(a*c-b*s)+query[j+half]*(a*s+b*c);
            }
            for(std::size_t j=rotation;j<width;++j)
                key_only.scores[i]+=query[j]*value(k,i,j);
            for(std::size_t j=0;j<width;++j)
                value_only.values[i*width+j]=value(v,i,j);
        }
        auto joined=value_only;
        joined.scores=key_only.scores;
        const auto kdiff=compare_mixed_head(native,key_only,n,query_pos,scale);
        const auto vdiff=compare_mixed_head(native,value_only,n,query_pos,scale);
        const auto both=compare_mixed_head(native,joined,n,query_pos,scale);
        if(!kdiff || !vdiff || !both) return std::nullopt;
        return FullHeadRankV2{rank,*both,*kdiff,*vdiff};
    };
    const auto rank1=rank_result(1),rank8=rank_result(n);
    if(!rank1 || !rank8 || !bridge.publication_ready(ticket)) return std::nullopt;
    return FirstLeaseFullHeadV2{ticket,rope,{*rank1,*rank8}};
}

} // namespace herd::hachiware::sage::row_gram
