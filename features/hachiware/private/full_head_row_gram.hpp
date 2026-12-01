#pragma once
#include "committed_eviction_oracle.hpp"
#include <limits>

namespace herd::hachiware::sage::row_gram {
constexpr std::size_t max_rows=8, width=channels;
using Matrix=std::array<double,max_rows*width>;
using Square=std::array<double,max_rows*max_rows>;

enum class Result { ok, invalid_source, zero_rank, ambiguous_gap, uncertified };
enum class Domain { normalized_pre_rope_k, original_v };
struct Fit {
    Square u{};       // row-major left basis, only first rank columns live.
    Matrix thin{};   // T=U^T X, only first rank rows live.
    double residual{}, orthogonality{}, cutoff_gap{};
    std::size_t n{}, rank{};
};
struct Certificate { Fit fit; HeadId head; Domain domain; kv::Epoch epoch; std::vector<TokenId> rows; std::shared_ptr<const ActiveBank> snapshot; };

namespace detail {
inline Result solve(const Matrix& x, std::size_t n, std::size_t rank, Fit& fit) {
    if (!n || n>max_rows || rank>n) return Result::invalid_source;
    if (!rank) return Result::zero_rank;
    const auto idx=[](std::size_t i,std::size_t j){return max_rows*i+j;};
    double scale=0;
    for(std::size_t k=0;k<n*width;++k) {
        if(!std::isfinite(x[k])) return Result::invalid_source;
        scale=std::max(scale,std::abs(x[k]));
    }
    if (!scale) return Result::zero_rank;
    Square g{}, h{}, v{};
    double inf_norm=0;
    for(std::size_t i=0;i<n;++i) {
        v[idx(i,i)]=1;
        for(std::size_t j=0;j<=i;++j) {
            double sum=0;
            for(std::size_t k=0;k<width;++k)
                sum+=(x[i*width+k]/scale)*(x[j*width+k]/scale);
            g[idx(i,j)]=g[idx(j,i)]=sum;
        }
    }
    for(std::size_t i=0;i<n;++i) {
        double sum=0;
        for(std::size_t j=0;j<n;++j) sum+=std::abs(g[idx(i,j)]);
        inf_norm=std::max(inf_norm,sum);
    }
    constexpr auto eps=std::numeric_limits<double>::epsilon();
    const auto threshold=eps*inf_norm*double(16*width+32*n);
    const auto stop=eps*inf_norm*2;
    h=g;
    for(unsigned sweep=0;sweep<32;++sweep) {
        bool changed=false;
        for(std::size_t a=0;a<n;++a) for(std::size_t b=a+1;b<n;++b) {
            const double w=h[idx(a,b)];
            if(std::abs(w)<=stop) continue;
            changed=true;
            // This angle is bounded and neither division by a small entry nor a singular value is needed.
            const double diff=h[idx(a,a)]-h[idx(b,b)];
            const double theta=.5*std::atan2(diff<0?-2*w:2*w,std::abs(diff));
            const double c=std::cos(theta),s=std::sin(theta);
            const double aa=h[idx(a,a)],bb=h[idx(b,b)];
            h[idx(a,a)]=c*c*aa+2*c*s*w+s*s*bb;
            h[idx(b,b)]=s*s*aa-2*c*s*w+c*c*bb;
            h[idx(a,b)]=h[idx(b,a)]=0;
            for(std::size_t i=0;i<n;++i) {
                if(i!=a&&i!=b) {
                    const double ia=h[idx(i,a)],ib=h[idx(i,b)];
                    h[idx(i,a)]=h[idx(a,i)]=c*ia+s*ib;
                    h[idx(i,b)]=h[idx(b,i)]=-s*ia+c*ib;
                }
                const double ia=v[idx(i,a)],ib=v[idx(i,b)];
                v[idx(i,a)]=c*ia+s*ib;
                v[idx(i,b)]=-s*ia+c*ib;
            }
        }
        if(!changed) break;
    }
    std::array<std::size_t,max_rows> order{};
    for(std::size_t i=0;i<n;++i) order[i]=i;
    std::sort(order.begin(),order.begin()+n,[&](auto a,auto b){
        return h[idx(a,a)]==h[idx(b,b)] ? a<b : h[idx(a,a)]>h[idx(b,b)];
    });
    Fit out{};
    // Row-sum norms of full eigensystem defects, not just each fitted column.
    for(std::size_t i=0;i<n;++i) {
        double residual=0,orth=0;
        for(std::size_t j=0;j<n;++j) {
            double gv=0,vtv=0;
            for(std::size_t k=0;k<n;++k) {
                gv+=g[idx(i,k)]*v[idx(k,j)];
                vtv+=v[idx(k,i)]*v[idx(k,j)];
            }
            residual+=std::abs(gv-v[idx(i,j)]*h[idx(j,j)]);
            orth+=std::abs(vtv-double(i==j));
        }
        out.residual=std::max(out.residual,residual);
        out.orthogonality=std::max(out.orthogonality,orth);
    }
    if (!std::isfinite(out.residual) || !std::isfinite(out.orthogonality) ||
        out.residual>threshold/16 || out.orthogonality>64*n*eps ||
        h[idx(order[n-1],order[n-1])]<-threshold) return Result::uncertified;
    const auto least=h[idx(order[rank-1],order[rank-1])];
    if (least<=threshold) return Result::zero_rank;
    if (rank<n) {
        out.cutoff_gap=least-h[idx(order[rank],order[rank])];
        if(out.cutoff_gap<=2*threshold) return Result::ambiguous_gap;
    }
    out.n=n; out.rank=rank;
    for(std::size_t k=0;k<rank;++k) {
        for(std::size_t i=0;i<n;++i) out.u[idx(i,k)]=v[idx(i,order[k])];
        for(std::size_t j=0;j<width;++j) {
            double z=0;
            for(std::size_t i=0;i<n;++i) z+=out.u[idx(i,k)]*(x[i*width+j]/scale);
            out.thin[k*width+j]=z*scale;
            if(!std::isfinite(out.thin[k*width+j])) return Result::uncertified;
        }
    }
    fit=out;
    return Result::ok;
}
} // namespace detail

// Caller serializes the bridge and keeps the real live snapshot pinned. Inputs
// are never taken from caller-supplied matrices, nor is output ever published.
inline std::pair<Result,std::optional<Certificate>> fit_exact_active_head(const CaptureBridge& bridge,
        const std::shared_ptr<const ActiveBank>& snapshot, HeadId head, TokenId query, std::size_t rank,
        Domain domain) {
    const auto fail=[](Result r){return std::make_pair(r,std::optional<Certificate>{});};
    const auto epoch=bridge.epoch();
    if (!snapshot || snapshot!=bridge.acquire_bank() || snapshot->visible_exclusive!=epoch.committed ||
        snapshot->epoch!=epoch.revision || query>=epoch.committed ||
        (domain!=Domain::normalized_pre_rope_k && domain!=Domain::original_v))
        return fail(Result::invalid_source);
    const auto it=std::find_if(snapshot->heads.begin(),snapshot->heads.end(),
                               [&](const auto& rows){return rows.head==head;});
    if(it==snapshot->heads.end()) return fail(Result::invalid_source);
    const auto& rows=*it;
    const auto n=rows.positions.size();
    if (!n || n>max_rows || rows.channels!=width || rows.keys.size()!=n*width ||
        rows.values.size()!=n*width || rows.positions.back()>query ||
        head.kv_head>=kv_heads || !std::is_sorted(rows.positions.begin(),rows.positions.end()) ||
        std::adjacent_find(rows.positions.begin(),rows.positions.end())!=rows.positions.end())
        return fail(Result::invalid_source);
    Matrix x{};
    for(std::size_t i=0;i<n;++i) {
        KvRow native{};
        if(bridge.read(head.layer,rows.positions[i],native)!=kv::Status::ok) return fail(Result::invalid_source);
        for(std::size_t j=0;j<width;++j) {
            const auto k=i*width+j, d=head.kv_head*width+j;
            const double pk=native.native_post_rope_k[d], ov=native.original_v[d];
            if (!std::isfinite(pk) || !std::isfinite(ov) || pk!=rows.keys[k] || ov!=rows.values[k] ||
                std::signbit(pk)!=std::signbit(rows.keys[k]) || std::signbit(ov)!=std::signbit(rows.values[k]))
                return fail(Result::invalid_source);
            x[k]=domain==Domain::normalized_pre_rope_k? native.normalized_pre_rope_k[d]:ov;
        }
    }
    Certificate c{{},head,domain,epoch,rows.positions,snapshot};
    const auto status=detail::solve(x,n,rank,c.fit);
    if(status!=Result::ok) return fail(status);
    return {status,std::move(c)};
}
} // namespace herd::hachiware::sage::row_gram
