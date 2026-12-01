#pragma once
// Isolated host protocol; does not call or connect to a native route or device.
#include "bfla_v2/sparse_stage3_diagnostic.hpp"
#include "stage3_pregate_boundary.hpp"

namespace herd::bfla_v2::stage3::sparse_dry_run {
using stage1::Phase;
struct Range { std::uintptr_t first, end; };
template<class T> Range range(const T* base, std::size_t n) {
    const auto at=reinterpret_cast<std::uintptr_t>(base);
    if (!at || at%alignof(T) || !n || n>(std::numeric_limits<std::uintptr_t>::max()-at)/sizeof(T))
        throw std::invalid_argument("invalid dry-run buffer extent");
    return {at,at+n*sizeof(T)};
}
inline bool intersects(Range a,Range b) { return a.first<b.end && b.first<a.end; }

enum class Dispatch { pinned_resident_staged_q8_half, unsupported };
struct Frame {
    const void *engine,*block,*stream;
    int layer;
    Index first,rows,query;
    Dispatch dispatch; // must be independently attested by a future trusted producer
    Backing packed;
    const Query* query_tile; // host copy of the exact post-RoPE tile
    Range native_output,native_scratch,isolated_scratch;
};
struct Receipt {
    int layer;
    Index query,staged_exclusive,causal_exclusive;
    std::vector<stage2::Occupancy> occupancy;
};
struct Counters { std::size_t original_stores=0,eligible=0,rejected=0; };

class Protocol {
public:
    Protocol(const void* e,const void* stream,int prompt,int forced,stage2::Policy p)
        : e_(e),s_(stream),prompt_(prompt),p_(p),shadow_(e,prompt,forced) {
        if (!s_ || prompt<=0 || prompt>static_cast<int>(pregate::max_context) ||
            p_.block_rows!=stage1::Shadow::block_rows || p_.packed_group!=8)
            throw std::invalid_argument("invalid dry-run profile");
    }
    Protocol(const Protocol&)=delete;
    Protocol& operator=(const Protocol&)=delete;
    template<class Eval,class Position>
    std::vector<Receipt> eval(Phase phase,int pos,int n,Eval&& f,Position&& actual) {
        if (running_) throw std::logic_error("reentered dry-run eval");
        running_=true;
        phase_=phase;
        try {
            shadow_.eval(e_,phase,pos,n,std::forward<Eval>(f),std::forward<Position>(actual));
            counts_.eligible+=pending_.size();
            counts_.rejected+=pending_rejected_;
            running_=false;
            pending_rejected_=0;
            return std::exchange(pending_,{});
        } catch (...) {
            pending_.clear();
            pending_rejected_=0;
            running_=false;
            throw;
        }
    }
    template<class Attend>
    void attend(const void* block,int layer,int pos,int n,Attend&& f) {
        shadow_.attend(e_,block,layer,pos,n,std::forward<Attend>(f));
    }
    template<class Store,class Capture>
    void store(int native_pos,int native_rows,const void* native_block,const Frame& f,Store&& native,Capture&& capture) {
        std::optional<Receipt> out;
        shadow_.store_with_prefix(e_,native_block,native_pos,native_rows,
            [&]{ native(); ++counts_.original_stores; },std::forward<Capture>(capture),
            [&](const auto& t) {
                try { out=inspect(phase_,f,t); }
                catch(const std::logic_error&) { /* explicit rejected receipt, no replacement */ }
            });
        if (out) pending_.push_back(std::move(*out)); else ++pending_rejected_;
    }
    Counters counts() const { return counts_; }
private:
    Receipt inspect(Phase phase,const Frame& f,const stage1::Shadow::PrefixLease& t) const {
        if (phase!=Phase::prompt || f.dispatch!=Dispatch::pinned_resident_staged_q8_half ||
            f.engine!=e_ || f.stream!=s_ || f.rows<pregate::min_staged_rows ||
            f.rows>pregate::max_rows || f.first>=static_cast<Index>(prompt_) ||
            f.rows>static_cast<Index>(prompt_)-f.first || f.query<f.first || f.query-f.first>=f.rows ||
            f.packed.ready_exclusive!=f.first+f.rows)
            throw std::invalid_argument("inadmissible dry-run route");
        const auto cutoff=index_reference::protected_from(prompt_,p_.packed_group,p_.reference_packed_rows,
                                                           p_.protected_groups,p_.short_prompt);
        if (f.first+f.rows>cutoff) throw std::invalid_argument("protected dry-run");
        const auto prefix=shadow_.copy_historical_prefix(t,e_,f.block,f.layer,f.first,
                                                        static_cast<int>(f.rows),f.query);
        const auto n=f.packed.ready_exclusive;
        const auto& k=f.packed.key;
        const auto& v=f.packed.value;
        if (k.code_count!=n*code_stride || v.code_count!=n*code_stride ||
            k.scale_count!=n*scale_stride || v.scale_count!=n*scale_stride)
            throw std::invalid_argument("incorrect packed extent");
        const Range ranges[]{range(k.codes,k.code_count),range(k.scales,k.scale_count),
                             range(v.codes,v.code_count),range(v.scales,v.scale_count),
                             range(f.query_tile,f.rows),f.native_output,f.native_scratch,f.isolated_scratch};
        for (std::size_t i=0;i<8;++i) {
            if (!ranges[i].first || ranges[i].end<=ranges[i].first)
                throw std::invalid_argument("empty dry-run range");
            for (std::size_t j=0;j<i;++j)
                if (intersects(ranges[i],ranges[j])) throw std::invalid_argument("dry-run buffer alias");
        }
        if (f.native_output.end-f.native_output.first!=f.rows*sizeof(Query))
            throw std::invalid_argument("wrong native output extent");
        const auto& q=f.query_tile[f.query-f.first];
        const std::vector<double> values(q.begin(),q.end());
        const auto compact=index_reference::feature(values,q_heads,width,stage1::Shadow::feature_width,1.e-6);
        const auto selected=stage2::select(p_,{phase,static_cast<Index>(prompt_),f.first,f.rows,f.query},
                                          {prefix.blocks,static_cast<Index>(prefix.exclusive)},compact);
        if (selected.route!=stage2::Route::sparse)
            throw std::invalid_argument("protected or forced dry-run");
        (void)sparse_diagnostic::check_support(p_,f.query,n,selected.read);
        return {f.layer,f.query,n,f.query+1,selected.read};
    }
    const void *e_,*s_;
    int prompt_;
    stage2::Policy p_;
    stage1::Shadow shadow_;
    Counters counts_{};
    bool running_=false;
    Phase phase_{};
    std::vector<Receipt> pending_;
    std::size_t pending_rejected_=0;
};
} // namespace herd::bfla_v2::stage3::sparse_dry_run
