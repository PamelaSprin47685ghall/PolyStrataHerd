#pragma once

#include "hachiware/publication_event_slot.hpp"
#include <functional>
#include <type_traits>
#include <utility>

namespace herd::hachiware::sage {

// Private, serialized, no-bank diagnostic adapter. Only a trusted
// sequencer may supply the two producer callbacks. Their success means
// actual enqueue on this exact stream (with explicit joins for other
// producers); the class cannot authenticate arbitrary callbacks.
// No caller-visible "done" bit or constructible milestone is accepted.
template<class Bridge, class Backend>
class ProducerMilestoneGate final {
public:
    explicit ProducerMilestoneGate(Backend& backend) noexcept : slot_(backend) {}
    ProducerMilestoneGate(const ProducerMilestoneGate&)=delete;
    ProducerMilestoneGate& operator=(const ProducerMilestoneGate&)=delete;

    struct Command {
        PublicationTicket ticket;
        unsigned device;
        std::uintptr_t stream;
    };

    kv::Status begin(Bridge& bridge, const PublicationTicket& t, unsigned device,
                     std::uintptr_t stream) noexcept {
        if (phase_!=Phase::idle) return kv::Status::busy;
        if (!stream || !t.sequence.engine_generation || !t.sequence.sequence_generation ||
            !t.lease_id || !t.serial || !t.base.layout_generation ||
            t.frontier.layout_generation!=t.base.layout_generation ||
            t.frontier.revision<=t.base.revision || t.frontier.revision-t.base.revision!=1 ||
            t.frontier.committed<=t.base.committed) return kv::Status::invalid;
        // A single gate belongs to one bridge/sequence lifetime. The event
        // slot owns monotonically increasing recording IDs across retries.
        if (owner_ && (owner_!=std::addressof(bridge) || !(sequence_==t.sequence) ||
                       t.serial<=last_serial_ || device!=device_ || stream!=stream_)) return kv::Status::stale;
        owner_=std::addressof(bridge); sequence_=t.sequence; last_serial_=t.serial;
        ticket_=t; device_=device; stream_=stream; observed_=false; phase_=Phase::await_copy;
        return kv::Status::ok;
    }

    template<class Enqueue>
    kv::Status final_copy(const PublicationTicket& t, Enqueue&& enqueue) noexcept {
        return producer(t,Phase::await_copy,Phase::await_replay,std::forward<Enqueue>(enqueue));
    }

    template<class Enqueue>
    kv::Status accepted_replay_and_record(const PublicationTicket& t, Enqueue&& enqueue) noexcept {
        const auto status=producer(t,Phase::await_replay,Phase::sealed,std::forward<Enqueue>(enqueue));
        return status==kv::Status::ok?record(t):status;
    }

    kv::Status record(const PublicationTicket& t) noexcept {
        if (!matches(t)) return kv::Status::stale;
        if (phase_!=Phase::sealed) return kv::Status::unvalidated;
        // Consume exactly once even if recording or bridge binding fails.
        phase_=Phase::recording;
        const auto status=slot_.record(*owner_,*ticket_,device_,stream_);
        phase_=status==kv::Status::ok?Phase::recorded:Phase::cleanup;
        return status;
    }

    kv::Status observe(const PublicationTicket& t) noexcept {
        if (!matches(t) || phase_==Phase::cleanup) return kv::Status::stale;
        if (phase_!=Phase::recorded) return kv::Status::unvalidated;
        phase_=Phase::recording;
        const auto status=slot_.observe(*owner_,*ticket_);
        if (status==kv::Status::ok) observed_=true;
        phase_=status==kv::Status::ok || status==kv::Status::unvalidated ? Phase::recorded : Phase::cleanup;
        return status;
    }

    bool diagnostic_ready(const PublicationTicket& t) const noexcept {
        return matches(t) && phase_==Phase::recorded && observed_ && owner_->publication_ready(*ticket_);
    }

    // Serialized read-only use of the gate's own bridge and exact ticket.
    // Callers must not retain references or invoke any writer from read.
    template<class Read>
    auto read_ready(const PublicationTicket& t, Read&& read) const
        -> std::invoke_result_t<Read,const Bridge&,const PublicationTicket&> {
        if (!diagnostic_ready(t)) return {};
        return std::invoke(std::forward<Read>(read),std::as_const(*owner_),*ticket_);
    }

    kv::Status detach(const PublicationTicket& t) noexcept {
        if (!matches(t)) return kv::Status::stale;
        if (phase_!=Phase::recorded && phase_!=Phase::cleanup) return kv::Status::unvalidated;
        phase_=Phase::cleanup;
        return slot_.revoke(*owner_,*ticket_);
    }

    kv::Status drain(const PublicationTicket& t) noexcept {
        if (!matches(t)) return kv::Status::stale;
        if (phase_!=Phase::cleanup) return kv::Status::unvalidated;
        return slot_.drain(*ticket_);
    }

    kv::Status retire(const PublicationTicket& t, bool consumers_retired) noexcept {
        if (!matches(t)) return kv::Status::stale;
        if (phase_!=Phase::cleanup) return kv::Status::unvalidated;
        const auto status=slot_.retire(*ticket_,consumers_retired);
        if (status==kv::Status::ok) { phase_=Phase::idle; ticket_.reset(); }
        return status;
    }

private:
    enum class Phase { idle, await_copy, in_producer, await_replay, sealed,
                       recording, recorded, cleanup, quarantined };
    bool matches(const PublicationTicket& t) const noexcept {
        return ticket_ && ticket_->sequence==t.sequence && ticket_->base==t.base &&
               ticket_->frontier==t.frontier && ticket_->serial==t.serial && ticket_->lease_id==t.lease_id;
    }
    template<class Enqueue>
    kv::Status producer(const PublicationTicket& t, Phase before, Phase after, Enqueue&& enqueue) noexcept {
        static_assert(std::is_nothrow_invocable_r_v<bool,Enqueue,const Command&>,
                      "trusted producer must report enqueue success without throwing");
        if (!matches(t)) return kv::Status::stale;
        if (phase_!=before) return kv::Status::unvalidated;
        phase_=Phase::in_producer; // Reject callback reentry and overlapping begin.
        const Command info{*ticket_,device_,stream_};
        const bool success=std::invoke(std::forward<Enqueue>(enqueue),info);
        // False may mean partially enqueued device work. No continuation or
        // reuse: caller must fence/dispose externally, not reuse this gate.
        phase_=success?after:Phase::quarantined;
        return success?kv::Status::ok:kv::Status::poisoned;
    }

    PublicationEventSlot<Backend> slot_;
    Bridge* owner_=nullptr;
    kv::SeqKey sequence_{};
    std::uint64_t last_serial_=0;
    std::optional<PublicationTicket> ticket_;
    unsigned device_=0;
    std::uintptr_t stream_=0;
    Phase phase_=Phase::idle;
    bool observed_=false;
};

} // namespace herd::hachiware::sage
