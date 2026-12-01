#pragma once

// Independent CPU evidence path. No device fit, installation, runtime route,
// or new gate is implied by a successful diagnostic.
#include "bfla_v2/omitted_mass.hpp"

namespace herd::bfla_v2::sparse_diagnostic {
using stage3::Index;
using stage2::Occupancy;
using stage2::Policy;
using stage1::Phase;
constexpr Index block_rows=stage1::Shadow::block_rows;
struct SupportRows { std::vector<Index> keep, mandatory; };

inline SupportRows check_support(const Policy& p, Index query, Index ready,
                                 const std::vector<Occupancy>& spans) {
    if (p.block_rows!=block_rows || p.packed_group!=8 || !p.local_alignment || !p.local_windows ||
        !ready || ready>stage1::Shadow::cap || query>=ready)
        throw std::invalid_argument("invalid BFLA bounded support evidence geometry");
    const auto visible=query+1, current=query/block_rows;
    if (spans.size()!=index_reference::quota(visible,block_rows,p.keep,p.min_tokens,p.max_tokens))
        throw std::invalid_argument("unproven BFLA support quota");
    SupportRows out;
    Index prev=0;
    bool first=true;
    for (auto s:spans) {
        if ((!first && s.block<=prev) || s.block>current)
            throw std::invalid_argument("duplicate, reordered or future BFLA block");
        const auto begin=s.block*block_rows;
        const auto end=begin+std::min(block_rows,visible-begin);
        if (s.first!=begin || s.exclusive!=end)
            throw std::invalid_argument("BFLA occupancy gap, padding or wrong causal tail");
        for (auto at=begin;at<end;++at) out.keep.push_back(at);
        prev=s.block;
        first=false;
    }
    const auto aligned=query/p.local_alignment;
    const auto back=p.local_windows-1;
    const auto local=(aligned>=back?(aligned-back)*p.local_alignment:0)/block_rows;
    const auto sinks=index_reference::ceil_div(p.sink_tokens,block_rows);
    for (Index at=0;at<visible;++at) {
        const auto b=at/block_rows;
        if (b<sinks || b>=local || b==current) out.mandatory.push_back(at);
    }
    if (!std::includes(out.keep.begin(),out.keep.end(),out.mandatory.begin(),out.mandatory.end()))
        throw std::invalid_argument("BFLA support omitted mandatory sink/local/current rows");
    return out;
}

// Same-call native host capture after the matching store has completed.
// It excludes graph/ring/multiple sequence or installed sparse routes.
// The owner supplies live immutable allocated pointer spans; metadata is not
// a device fence, a cryptographic raw-byte provenance claim, or a HIP fit.
enum class Source { native_q8_bytes_cpu_copy, unsupported };
struct Frame {
    const void *engine, *block, *stream;
    int layer;
    Index first, rows, query;
    Source source;
    const stage3::Query& post_rope_query; // exactly one absolute query, not a tile
    stage3::Backing copied_q8;
};
struct Report {
    Index query, copied_exclusive, causal_exclusive, protected_start;
    std::vector<Occupancy> selected;
    stage3::PreGate full{}, kept{};
    std::array<long double,stage3::q_heads> omitted{};
    long double max_identity_residual=0, max_coordinate_bound_excess=0;
};

class Session {
public:
    class Ticket {
        friend class Session;
        explicit Ticket(const stage1::Shadow::PrefixLease& p) : lease_(p) {}
        stage1::Shadow::PrefixLease lease_;
    };
    Session(const void* engine,const void* stream,int prompt,int forced,Policy p)
        :engine_(engine),stream_(stream),prompt_(prompt),policy_(p),shadow_(engine,prompt,forced) {
        if (!stream || policy_.block_rows!=block_rows || policy_.packed_group!=8 ||
            !policy_.reference_packed_rows || !policy_.short_prompt || !policy_.local_alignment || !policy_.local_windows)
            throw std::invalid_argument("unsupported BFLA private diagnostic policy");
        (void)index_reference::quota(1,block_rows,policy_.keep,policy_.min_tokens,policy_.max_tokens);
    }
    Session(const Session&)=delete;
    Session& operator=(const Session&)=delete;

    template<class Eval,class Position>
    auto eval(const void* e,Phase phase,int pos,int n,Eval&& native_eval,Position&& actual) {
        return shadow_.eval(e,phase,pos,n,std::forward<Eval>(native_eval),std::forward<Position>(actual));
    }
    template<class Attend>
    void attend(const void* e,const void* b,int il,std::int64_t pos,int n,Attend&& native_attend) {
        shadow_.attend(e,b,il,pos,n,std::forward<Attend>(native_attend));
    }
    template<class Store,class Capture,class Witness>
    void store(const void* e,const void* b,std::int64_t pos,int n,
               Store&& native_store,Capture&& stage1_capture,Witness&& cpu_witness) {
        shadow_.store_with_prefix(e,b,pos,n,std::forward<Store>(native_store),std::forward<Capture>(stage1_capture),
            [&](const auto& lease){ cpu_witness(Ticket(lease)); });
    }

    Report inspect(const Ticket& t,const Frame& f) const {
        if (f.engine!=engine_ || f.stream!=stream_ || f.source!=Source::native_q8_bytes_cpu_copy ||
            !f.rows || f.rows>stage1::Shadow::max_eval_rows || f.first>=static_cast<Index>(prompt_) ||
            f.rows>static_cast<Index>(prompt_)-f.first || f.query<f.first || f.query-f.first>=f.rows ||
            f.copied_q8.ready_exclusive!=f.first+f.rows)
            throw std::invalid_argument("BFLA copied backing provenance does not match prompt scope");
        const auto cut=index_reference::protected_from(prompt_,policy_.packed_group,policy_.reference_packed_rows,
                                                       policy_.protected_groups,policy_.short_prompt);
        if (f.first+f.rows>cut)
            throw std::invalid_argument("BFLA protected/straddling eval is unsupported by sparse diagnostic");

        // Revalidate the actual inherited live scope before reading payload.
        const auto history=shadow_.copy_historical_prefix(t.lease_,f.engine,f.block,f.layer,f.first,
                                                          static_cast<int>(f.rows),f.query);
        const auto& captured=f.copied_q8;
        for (auto p:{captured.key,captured.value})
            if (!p.codes || !p.scales || p.code_count!=captured.ready_exclusive*stage3::code_stride ||
                p.scale_count!=captured.ready_exclusive*stage3::scale_stride)
                throw std::invalid_argument("BFLA capture must have exact native Q8 plane bounds");

        // Compact one logical Q with global native Q-head averaging. Decode
        // its same original Q/K/V exactly once per formula, no hidden route.
        const std::vector<double> q(f.post_rope_query.begin(),f.post_rope_query.end());
        const auto compact=index_reference::feature(q,stage3::q_heads,stage3::width,stage1::Shadow::feature_width,1.e-6);
        const auto selected=stage2::select(policy_,{Phase::prompt,static_cast<Index>(prompt_),f.first,f.rows,f.query},
                                          {history.blocks,static_cast<Index>(history.exclusive)},compact);
        if (selected.route!=stage2::Route::sparse || selected.protected_start!=cut)
            throw std::logic_error("BFLA Stage2 did not produce admitted diagnostic support");
        const auto support=check_support(policy_,f.query,captured.ready_exclusive,selected.read);

        const auto visible=f.query+1;
        auto b=captured;
        b.ready_exclusive=visible;
        for (auto* plane:{&b.key,&b.value}) {
            plane->code_count=visible*stage3::code_stride;
            plane->scale_count=visible*stage3::scale_stride;
        }
        Report out{};
        out.query=f.query;
        out.copied_exclusive=captured.ready_exclusive;
        out.causal_exclusive=visible;
        out.protected_start=cut;
        out.selected=selected.read;
        std::vector<double> scores(visible);
        for (std::size_t h=0;h<stage3::q_heads;++h) {
            const auto g=h/(stage3::q_heads/stage3::kv_heads);
            for (Index at=0;at<visible;++at) {
                double dot=0;
                for (std::size_t j=0;j<stage3::width;++j)
                    dot+=q[h*stage3::width+j]*stage3::sample(b.key,at,g,j);
                scores[at]=dot/16.0;
            }
            const auto d=approx::diagnose(b,{f.query,h,g,scores,support.keep,support.mandatory});
            for (std::size_t j=0;j<stage3::width;++j) {
                out.full[h*stage3::width+j]=static_cast<float>(d.full[j]);
                out.kept[h*stage3::width+j]=static_cast<float>(d.retained[j]);
            }
            out.omitted[h]=d.omitted_mass;
            out.max_identity_residual=std::max(out.max_identity_residual,d.max_identity_residual);
            out.max_coordinate_bound_excess=std::max(out.max_coordinate_bound_excess,d.max_bound_excess);
        }
        return out;
    }
private:
    const void *engine_, *stream_;
    const int prompt_;
    const Policy policy_;
    stage1::Shadow shadow_;
};
} // namespace herd::bfla_v2::sparse_diagnostic
