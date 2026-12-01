#pragma once
// Host-only plan for a future private observation; never enters a native route.
#include "bfla_v2/sparse_stage3_diagnostic.hpp"
#include "stage3_pregate_boundary.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <optional>

namespace herd::bfla_v2::stage3::actual_sparse_shadow {
namespace d=sparse_diagnostic;
constexpr Index prompt_rows=8160, forced_rows=32, first=384, rows=128, query=400, visible=query+1;
constexpr int layer=3;
inline stage2::Policy policy() { return {128,8,256,2,64,1,128,1,{3,4},1,{}}; }
inline std::vector<Index> prompt_partition() {
    std::vector<Index> chunks;
    for (Index pos=0;pos<prompt_rows-1;) {
        const auto n=std::min<Index>(128,prompt_rows-1-pos);
        chunks.push_back(n);
        pos+=n;
    }
    chunks.push_back(1);
    return chunks;
}

struct GateCapture {
    const void *engine,*block,*stream;
    int layer;
    Index first,rows,query;
    pregate::Route route;
    const Query& q;
    Backing clipped;
    const PreGate& native_pre_gate; // caller attests the real original dense boundary
};
struct HeadOmission {
    long double mass;
    double max_abs, rms;
    std::optional<std::size_t> first_max_channel; // empty for an exact head
};
// Measurements are pre-gate and compare only the two same-packed oracles,
// never the native accumulator. Index is the logical query head.
inline std::array<HeadOmission,q_heads> per_head_omission(const d::Report& r) {
    std::array<HeadOmission,q_heads> heads{};
    for (std::size_t h=0;h<q_heads;++h) {
        const auto mass=r.omitted[h];
        if (!std::isfinite(mass) || mass<0 || mass>=1)
            throw std::invalid_argument("invalid same-packed omitted mass");
        auto& head=heads[h];
        head.mass=mass;
        double sum_sq=0;
        for (std::size_t c=0;c<width;++c) {
            const auto i=h*width+c;
            if (!std::isfinite(r.full[i]) || !std::isfinite(r.kept[i]))
                throw std::invalid_argument("nonfinite same-packed pre-gate readout");
            const double delta=static_cast<double>(r.full[i])-r.kept[i];
            sum_sq+=delta*delta;
            if (const auto gap=std::abs(delta); gap>head.max_abs) {
                head.max_abs=gap;
                head.first_max_channel=c;
            }
        }
        head.rms=std::sqrt(sum_sq/width);
    }
    return heads;
}
struct Report {
    d::Report shadow;
    // Native vs same backing full, then hypothetical kept vs the same full.
    // The second comparison does not subtract native arithmetic from sparsity.
    decltype(compare_pre_gate(PreGate{},PreGate{})) native_vs_cpu_full,kept_vs_cpu_full;
    std::array<HeadOmission,q_heads> kept_vs_cpu_full_by_head;
};

class Sample {
    friend class Replay;
public:
    Sample()=default;
private:
    Sample(const Sample&)=delete;
    Sample& operator=(const Sample&)=delete;
    void after_store(const d::Session& session,const d::Session::Ticket& t,const d::Frame& f) {
        if (state_!=State::empty) fail("duplicate sparse shadow store");
        state_=State::failed;
        if (f.first!=first || f.rows!=rows || f.query!=query || f.layer!=layer)
            fail("unadmitted sparse shadow scope");
        auto result=session.inspect(t,f);
        // Output-independent, exact one-block omission, two optional candidates.
        const auto support=d::check_support(policy(),query,first+rows,result.selected);
        if (support.keep.size()!=visible-128 || result.protected_start!=8096)
            fail("fixture lacks exact nonempty omission");
        for (const auto m:result.omitted)
            if (!(m>0 && m<1)) fail("unrepresentable omitted-mass witness");
        engine_=f.engine; block_=f.block; stream_=f.stream;
        q_=f.post_rope_query;
        snapshot(k_,f.copied_q8.key);
        snapshot(v_,f.copied_q8.value);
        report_=std::move(result);
        state_=State::stored;
    }
    void before_gate(const GateCapture& g) {
        if (state_!=State::stored || g.engine!=engine_ || g.block!=block_ || g.stream!=stream_ ||
            g.layer!=layer || g.first!=first || g.rows!=rows || g.query!=query ||
            g.route!=pregate::Route::staged_q8_f16_work || g.clipped.ready_exclusive!=visible ||
            std::memcmp(g.q.data(),q_.data(),q_.size()*sizeof(float)) ||
            !matches(k_,g.clipped.key) || !matches(v_,g.clipped.value))
            fail("native dense pre-gate observation does not match the selected store");
        state_=State::failed;
        native_vs_full_=compare_pre_gate(g.native_pre_gate,report_.full);
        kept_vs_full_=compare_pre_gate(report_.kept,report_.full);
        state_=State::observed;
    }
    // Owner must call only after the same enclosing native eval is accepted.
    // Failed eval destroys Sample without an export or a retry.
    Report finish_accepted() {
        if (state_!=State::observed) fail("incomplete sparse shadow observation");
        state_=State::failed;
        const auto heads=per_head_omission(report_);
        return {std::move(report_),native_vs_full_,kept_vs_full_,heads};
    }
private:
    enum class State { empty,stored,observed,failed };
    struct Copy { std::vector<std::int8_t> codes; std::vector<std::uint16_t> scales; };
    static void snapshot(Copy& c,const Plane& p) {
        c.codes.assign(p.codes,p.codes+visible*code_stride);
        c.scales.assign(p.scales,p.scales+visible*scale_stride);
    }
    static bool matches(const Copy& c,const Plane& p) {
        return p.codes && p.scales && p.code_count==c.codes.size() && p.scale_count==c.scales.size() &&
            !std::memcmp(c.codes.data(),p.codes,c.codes.size()*sizeof(*p.codes)) &&
            !std::memcmp(c.scales.data(),p.scales,c.scales.size()*sizeof(*p.scales));
    }
    [[noreturn]] void fail(const char* why) { state_=State::failed; throw std::logic_error(why); }
    State state_=State::empty;
    const void *engine_=nullptr,*block_=nullptr,*stream_=nullptr;
    Copy k_,v_;
    Query q_{};
    d::Report report_{};
    decltype(compare_pre_gate(PreGate{},PreGate{})) native_vs_full_{},kept_vs_full_{};
};
class Replay {
public:
    Replay(const void* engine,const void* stream) : engine_(engine),session_(engine,stream,prompt_rows,forced_rows,policy()) {}
    Replay(const Replay&)=delete;
    Replay& operator=(const Replay&)=delete;
    template<class Eval,class Position>
    std::optional<Report> eval(stage1::Phase phase,int pos,int n,Eval&& fn,Position&& current) {
        if (busy_ || failed_) throw std::logic_error("inactive or reentrant sparse actual shadow");
        busy_=true;
        try {
            if (phase==stage1::Phase::prompt &&
                (prompt_chunk_>=part_.size() || n!=static_cast<int>(part_[prompt_chunk_])))
                throw std::logic_error("sparse actual fixture schedule drift");
            if (phase==stage1::Phase::prompt && pos==static_cast<int>(first)) {
                if (n!=static_cast<int>(rows)) throw std::logic_error("sparse actual replay fixture partition drift");
                sample_.emplace();
            }
            session_.eval(engine_,phase,pos,n,std::forward<Eval>(fn),std::forward<Position>(current));
            std::optional<Report> result;
            if (sample_) result=sample_->finish_accepted();
            sample_.reset();
            if (phase==stage1::Phase::prompt) ++prompt_chunk_;
            busy_=false;
            return result;
        } catch (...) {
            sample_.reset();
            busy_=false;
            failed_=true;
            throw;
        }
    }
    template<class Attend>
    void attend(const void* block,int il,int pos,int n,Attend&& native) {
        session_.attend(engine_,block,il,pos,n,[&]{
            active_block_=block;
            active_layer_=il;
            try { native(); }
            catch (...) { active_block_=nullptr; active_layer_=0; throw; }
            active_block_=nullptr;
            active_layer_=0;
        });
    }
    template<class Store,class Capture,class Frame>
    void store(const void* block,int il,int pos,int n,Store&& native,Capture&& capture,Frame&& frame) {
        store_with_frame(block,il,pos,n,std::forward<Store>(native),std::forward<Capture>(capture),
            [&](auto&& consume){ consume(frame()); });
    }
    template<class Store,class Capture,class WithFrame>
    void store_with_frame(const void* block,int il,int pos,int n,Store&& native,Capture&& capture,WithFrame&& frame) {
        session_.store(engine_,block,pos,n,std::forward<Store>(native),std::forward<Capture>(capture),
            [&](const auto& ticket) {
                if (sample_ && il==layer)
                    frame([&](const d::Frame& f){ sample_->after_store(session_,ticket,f); });
            });
    }
    void before_gate(const GateCapture& g) {
        if (!sample_ || active_block_!=g.block || active_layer_!=layer)
            throw std::logic_error("unarmed sparse actual shadow gate");
        sample_->before_gate(g);
    }
private:
    const void* engine_;
    d::Session session_;
    const std::vector<Index> part_=prompt_partition();
    std::size_t prompt_chunk_=0;
    bool busy_=false,failed_=false;
    const void* active_block_=nullptr;
    int active_layer_=0;
    std::optional<Sample> sample_;
};
} // namespace herd::bfla_v2::stage3::actual_sparse_shadow
