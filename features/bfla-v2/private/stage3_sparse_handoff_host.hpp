#pragma once
// Synthetic host protocol; no enabled route and no real native gate.
#include "bfla_v2/stage3_q8_full.hpp"
#include <memory>

namespace herd::bfla_v2::stage3::handoff_host {
struct Domain {
    const void *engine,*block,*stream;
    std::uint64_t revision;
    Index first,rows,query;
    unsigned layer;
    friend bool operator==(Domain a,Domain b) {
        return a.engine==b.engine && a.block==b.block && a.stream==b.stream && a.revision==b.revision &&
               a.first==b.first && a.rows==b.rows && a.query==b.query && a.layer==b.layer;
    }
};
using Heads=std::array<unsigned,q_heads>;
inline Heads native_heads() {
    Heads m{};
    for (unsigned h=0;h<q_heads;++h) m[h]=h/(q_heads/kv_heads);
    return m;
}
enum class Path { original, hypothetical };
struct Publication {
    Path path;
    PreGate gated; // detached output, never an alias to original att_
};
inline bool finite(const PreGate& tensor) {
    return std::all_of(tensor.begin(),tensor.end(),[](float x){return std::isfinite(x);});
}

class Scope {
    struct Identity {};
public:
    class Observation {
        friend class Scope;
        Observation(const std::shared_ptr<Identity>& owner,Domain d)
            :owner_(owner),domain_(d){}
        std::weak_ptr<Identity> owner_;
        Domain domain_;
    };
    class Candidate {
        friend class Scope;
        Domain domain;
        Heads heads;
        PreGate tentative;
        Candidate(const std::shared_ptr<Identity>& owner,Domain d,Heads h,const PreGate& x)
            :domain(d),heads(h),tentative(x),owner_(owner) {}
        std::weak_ptr<Identity> owner_;
    };
    Scope(Domain exact,const PreGate& original)
        :exact_(exact),original_(original),identity_(std::make_shared<Identity>()) {
        if (!exact.engine || !exact.block || !exact.stream || !exact.revision ||
            exact.layer<3 || exact.layer>39 || exact.layer%4!=3 ||
            exact.rows<32 || exact.rows>128 || exact.first>=8192 ||
            exact.rows>8192-exact.first || exact.query<exact.first ||
            exact.query-exact.first>=exact.rows || !finite(original_))
            throw std::invalid_argument("unadmitted handoff scope");
    }
    Scope(const Scope&)=delete;
    Scope& operator=(const Scope&)=delete;

    // Only a trusted owner can provide the fence callback. Neither a stream
    // pointer nor a successful host callback independently attests a device.
    template<class Verify>
    Observation observe(Domain observed,Verify&& checked_same_stream_fence) {
        if (state_!=State::fresh) throw std::logic_error("reentered handoff observation");
        state_=State::terminal; // fail closed before calling external code
        if (!(observed==exact_) || !checked_same_stream_fence(exact_.stream))
            throw std::invalid_argument("unverified same-stream observation");
        state_=State::ready;
        return Observation(identity_,observed);
    }

    Candidate stage_candidate(const Observation& t,Domain producer,Heads heads,const PreGate& tentative) const {
        if (state_!=State::ready || t.owner_.lock()!=identity_ || !(t.domain_==exact_))
            throw std::invalid_argument("unverified tentative producer");
        return Candidate(identity_,producer,heads,tentative);
    }

    // A verified one-shot can select the untouched original on invalid
    // candidate input; in either case the modeled original gate receives
    // a detached tile. A late failure never retries or publishes a tile.
    // An invalid/stale *observation* is terminal and no gate is safe.
    template<class Gate>
    Publication finish(const Observation& t,const Candidate& c,Gate&& original_gate) {
        if (state_!=State::ready) throw std::logic_error("expired or reentered handoff");
        state_=State::terminal; // callback recursion/retry cannot run gate twice
        if (t.owner_.lock()!=identity_ || !(t.domain_==exact_))
            throw std::invalid_argument("stale handoff observation");
        const bool valid=c.owner_.lock()==identity_ && c.domain==exact_ && c.heads==native_heads() && finite(c.tentative);
        Publication out{valid?Path::hypothetical:Path::original,valid?c.tentative:original_};
        ++gate_calls_;
        original_gate(out.gated);
        if (!finite(out.gated)) throw std::logic_error("nonfinite detached gate output");
        return out;
    }
    unsigned gate_calls() const {return gate_calls_;}
private:
    enum class State { fresh,ready,terminal };
    Domain exact_;
    const PreGate original_;
    const std::shared_ptr<Identity> identity_;
    State state_=State::fresh;
    unsigned gate_calls_=0;
};
} // namespace herd::bfla_v2::stage3::handoff_host
