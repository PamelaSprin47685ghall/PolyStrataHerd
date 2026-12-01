#pragma once
#include "full_head_row_gram.hpp"
#include "capture_bound_factors.hpp"
#include "native_text_rope_check.hpp"
#include "softmax_tv_bound.hpp"
#include <cstring>

namespace herd::hachiware::sage::row_gram {

struct TextCoordinateRequest {
    HeadId kv_head;
    std::size_t query_head, coordinate;
    TokenId query;
    std::vector<TokenId> support; // exact ordered IDs of the declared evidence branch
    BoundTextRope rope;          // independently qualified externally
    double scale;               // single common scale of this local diagnostic
    std::size_t key_rank, value_rank;
};

namespace detail {
template<class FitSource>
std::optional<CoordinateBound> diagnose_same_capture(const CaptureBridge& bridge,
        const std::array<float,query_width>& q, const TextCoordinateRequest& r, FitSource fit) {
    const auto& m=r.rope;
    const auto digest=[](const kv::Digest& d) {return std::any_of(d.begin(),d.end(),[](auto x){return x!=0;});};
    if (r.query>=128 || r.query_head>=query_heads ||
        r.kv_head.kv_head!=r.query_head/(query_heads/kv_heads) || r.coordinate>=width ||
        r.support.empty() || r.support.size()>max_rows || r.support.back()>r.query ||
        !std::is_sorted(r.support.begin(),r.support.end()) ||
        std::adjacent_find(r.support.begin(),r.support.end())!=r.support.end() ||
        !std::isfinite(r.scale) || r.scale<=0 || !m.ordinary_text || m.axes || m.freq || m.yarn ||
        m.recorded || m.dimensions<2 || m.dimensions%2 || m.dimensions>int(width) ||
        !std::isfinite(m.theta_scale) || m.theta_scale<=0 || m.theta_scale>1 ||
        !digest(m.model) || !digest(m.policy)) return std::nullopt;
    const auto* const query=q.data()+r.query_head*width;
    for(std::size_t j=0;j<width;++j) if(!std::isfinite(query[j])) return std::nullopt;
    const auto n=r.support.size(), rot=std::size_t(m.dimensions), half=rot/2;
    std::array<std::array<double,width>,max_rows> trig{}; // interleaved cos/sin pair coefficients
    std::array<CoordinateRow,max_rows> native{}, rebuilt{};
    bool informative=false;
    // Independent source sanity check: every pair against observed native
    // post-RoPE K, with the exact untouched tail. K reconstruction uses the
    // normalized PRE arm below (and only there applies the rotation).
    for(std::size_t i=0;i<n;++i) {
        KvRow row{};
        const auto pos=r.support[i];
        if(bridge.read(r.kv_head.layer,pos,row)!=kv::Status::ok) return std::nullopt;
        const auto off=r.kv_head.kv_head*width;
        const auto* a=row.normalized_pre_rope_k.data()+off;
        const auto* b=row.native_post_rope_k.data()+off;
        if(std::memcmp(a+rot,b+rot,(width-rot)*sizeof(float))!=0) return std::nullopt;
        double score=0;
        for(std::size_t j=0;j<width;++j) {
            if(!std::isfinite(a[j]) || !std::isfinite(b[j])) return std::nullopt;
            score+=double(query[j])*b[j];
        }
        for(std::size_t j=0;j<half;++j) {
            const float angle=float(pos)*std::pow(m.theta_scale,float(j));
            const double c=std::cos(angle),s=std::sin(angle);
            trig[i][2*j]=c; trig[i][2*j+1]=s;
            const double x=a[j]*c-a[j+half]*s, y=a[j]*s+a[j+half]*c;
            const auto tol=rope_pair_tolerance*std::max({1.,std::abs(double(a[j])),std::abs(double(a[j+half]))});
            if(std::abs(x-b[j])>tol || std::abs(y-b[j+half])>tol) return std::nullopt;
            informative |= std::max(std::abs(x-a[j]),std::abs(y-a[j+half]))>16*tol;
        }
        native[i]={pos,score,row.original_v[off+r.coordinate]};
    }
    if(!informative) return std::nullopt;
    Fit k{},v{};
    if (!fit(k,v)) return std::nullopt;
    const auto at=[](const Fit& f,std::size_t i,std::size_t j) {
        double z=0;
        for(std::size_t p=0;p<f.rank;++p) z+=f.u[i*max_rows+p]*f.thin[p*width+j];
        return z;
    };
    for(std::size_t i=0;i<n;++i) {
        double score=0;
        for(std::size_t j=0;j<half;++j) {
            const double a=at(k,i,j), b=at(k,i,j+half);
            const double c=trig[i][2*j],s=trig[i][2*j+1];
            score+=query[j]*(a*c-b*s)+query[j+half]*(a*s+b*c);
        }
        for(std::size_t j=rot;j<width;++j) score+=query[j]*at(k,i,j);
        rebuilt[i]={native[i].position,score,at(v,i,r.coordinate)};
    }
    return softmax_tv_coordinate_bound({native.data(),n},{rebuilt.data(),n},r.query,r.scale,r.scale);
}

} // namespace detail

inline std::optional<CoordinateBound> diagnose_text_coordinate(const CaptureBridge& bridge,
        const std::shared_ptr<const ActiveBank>& snapshot, const TextCoordinateRequest& r) {
    const auto epoch=bridge.epoch();
    if (!snapshot || snapshot!=bridge.acquire_bank() || snapshot->epoch!=epoch.revision ||
        snapshot->visible_exclusive!=epoch.committed) return std::nullopt;
    const auto it=std::find_if(snapshot->heads.begin(),snapshot->heads.end(),
                              [&](const auto& h){return h.head==r.kv_head;});
    if(it==snapshot->heads.end() || it->positions!=r.support) return std::nullopt;
    std::array<float,query_width> q{};
    std::uint64_t anchor=0;
    if(bridge.last_anchor_query(r.kv_head.layer,anchor,q)!=kv::Status::ok || anchor!=r.query)
        return std::nullopt;
    return detail::diagnose_same_capture(bridge,q,r,[&](Fit& k,Fit& v) {
        auto key=fit_exact_active_head(bridge,snapshot,r.kv_head,r.query,r.key_rank,Domain::normalized_pre_rope_k);
        auto val=fit_exact_active_head(bridge,snapshot,r.kv_head,r.query,r.value_rank,Domain::original_v);
        if (!key.second || !val.second) return false;
        k=std::move(key.second->fit); v=std::move(val.second->fit);
        return true;
    });
}

struct AcceptedPrefixDiagnostic {
    PublicationTicket source;
    TextCoordinateRequest request;
    CoordinateBound bound;
};

// Private event-backed no-bank entry. The set is exactly the newly accepted
// lease prefix ending at query, never the entire frontier merely because the
// accepted event covers it. It is not the model's complete attention support.
inline std::optional<AcceptedPrefixDiagnostic> diagnose_accepted_prefix(const CaptureBridge& bridge,
        const PublicationTicket& ticket, const TextCoordinateRequest& r) {
    if (!bridge.publication_ready(ticket) || r.query<ticket.base.committed ||
        r.query>=ticket.frontier.committed || r.query>=128 ||
        r.support.size()!=std::uint64_t(r.query)-ticket.base.committed+1 ||
        r.support.empty() || r.support.size()>max_rows) return std::nullopt;
    for (std::size_t i=0;i<r.support.size();++i)
        if(r.support[i]!=ticket.base.committed+i) return std::nullopt;
    std::array<float,query_width> q{};
    if(bridge.accepted_anchor_query(ticket,r.kv_head.layer,r.query,q)!=kv::Status::ok)
        return std::nullopt;
    const auto bound=detail::diagnose_same_capture(bridge,q,r,[&](Fit& k,Fit& v) {
        Matrix x{};
        const auto fetch=[&](bool key) {
            for(std::size_t i=0;i<r.support.size();++i) {
                KvRow row{};
                if(bridge.read(r.kv_head.layer,r.support[i],row)!=kv::Status::ok) return false;
                const auto& src=key?row.normalized_pre_rope_k:row.original_v;
                std::copy_n(src.data()+r.kv_head.kv_head*width,width,x.data()+i*width);
            }
            return true;
        };
        return fetch(true) && detail::solve(x,r.support.size(),r.key_rank,k)==Result::ok &&
               fetch(false) && detail::solve(x,r.support.size(),r.value_rank,v)==Result::ok;
    });
    if (!bound) return std::nullopt;
    return AcceptedPrefixDiagnostic{ticket,r,*bound};
}

// This branch has no prior rows excluded: the exact lease prefix starts at
// position zero. Calling this "full attention support" additionally requires
// an upstream ordinary causal mask with no window or other excluded rows;
// that native route must be separately attributed by the caller.
inline std::optional<AcceptedPrefixDiagnostic> diagnose_first_lease_prefix(
        const CaptureBridge& bridge, const PublicationTicket& ticket,
        const TextCoordinateRequest& request) {
    if (ticket.base.committed!=0) return std::nullopt;
    return diagnose_accepted_prefix(bridge,ticket,request);
}

} // namespace herd::hachiware::sage::row_gram
