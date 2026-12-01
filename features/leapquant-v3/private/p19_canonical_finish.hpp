#pragma once

#include <cstdint>

namespace herd::leapquant::sage::probe::p19_canonical_finish {

// Host ordering only. An adapter must provide actual owner/recordings,
// issue writes only after its explicit permit, and fail-stop the isolated
// process on poison. No native buffer is held or written here.
struct Scope {
    std::uintptr_t engine,stream,matrix,gated;
    std::uint64_t generation;
    std::uint32_t device,layer,first,rows;
    friend bool operator==(const Scope&,const Scope&)=default;
};
struct Candidate {
    Scope scope;
    std::uint64_t import_event,terminal_event;
    bool both_retired,independent_decoded_pin,verified_output_policy;
};
struct Commit {
    Scope scope;
    std::uint64_t event;
    bool retired;
};
enum class Decision { stock_once, enqueue_candidate, enqueue_canonical, continue_native, accepted, fail_stop };

class Gate final {
public:
    Gate(Scope pinned,bool externally_exclusive) noexcept
        :scope_(pinned),phase_(externally_exclusive && pinned.engine && pinned.stream &&
            pinned.matrix && pinned.gated && pinned.matrix!=pinned.gated && pinned.generation &&
            pinned.layer==0 && pinned.first==19 && pinned.rows==1 ? Phase::armed : Phase::poisoned) {}
    Gate(const Gate&)=delete;
    Gate& operator=(const Gate&)=delete;

    Decision choose_stock(Scope observed) noexcept {
        if (!at(observed,Phase::armed)) return fail();
        phase_=Phase::stock_pending;
        return Decision::stock_once;
    }
    Decision begin_candidate(Scope observed) noexcept {
        if (!at(observed,Phase::armed)) return fail();
        phase_=Phase::candidate_pending; // mark before the very first enqueue
        return Decision::enqueue_candidate;
    }
    Decision authorize_write(const Candidate& proof) noexcept {
        if (!at(proof.scope,Phase::candidate_pending) || !proof.import_event ||
            !proof.terminal_event || proof.import_event==proof.terminal_event ||
            !proof.both_retired || !proof.independent_decoded_pin || !proof.verified_output_policy)
            return fail();
        imported_=proof.import_event;
        terminal_=proof.terminal_event;
        phase_=Phase::canonical_pending; // mark uncertainty before any write
        return Decision::enqueue_canonical;
    }
    Decision retire_write(const Commit& proof) noexcept {
        if (!at(proof.scope,Phase::canonical_pending) || !proof.retired || !proof.event ||
            proof.event==imported_ || proof.event==terminal_)
            return fail();
        phase_=Phase::outer_pending;
        return Decision::continue_native;
    }
    Decision stock_returned(Scope observed,bool real_original_returned) noexcept {
        if (!at(observed,Phase::stock_pending) || !real_original_returned) return fail();
        phase_=Phase::outer_pending;
        return Decision::continue_native;
    }
    Decision finish(Scope observed,std::uint32_t native_endpoint,
                    bool stream_retired,bool remained_exclusive) noexcept {
        if (!at(observed,Phase::outer_pending) || native_endpoint!=20 ||
            !stream_retired || !remained_exclusive) return fail();
        phase_=Phase::accepted;
        return Decision::accepted;
    }
    // External save/load/snapshot/reader access is not supported by the
    // trial object. Only private post-finish inspection is admitted.
    bool private_inspect() const noexcept {return phase_==Phase::accepted;}
    static constexpr bool external_access() noexcept {return false;}
    Decision io_unknown() noexcept {return fail();}

private:
    enum class Phase {armed,stock_pending,candidate_pending,canonical_pending,outer_pending,accepted,poisoned};
    bool at(Scope observed,Phase allowed) const noexcept {return phase_==allowed && observed==scope_;}
    Decision fail() noexcept {phase_=Phase::poisoned;return Decision::fail_stop;}
    const Scope scope_;
    Phase phase_;
    std::uint64_t imported_=0,terminal_=0;
};

} // namespace herd::leapquant::sage::probe::p19_canonical_finish
