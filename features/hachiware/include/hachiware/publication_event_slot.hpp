#pragma once

#include "hachiware/publication_ticket.hpp"

#include <memory>
#include <optional>

namespace herd::hachiware::sage {

// Serialized adapter for one exclusively owned runtime event handle.
// Backend::record_system_scope(device,stream) returns true ONLY if:
// - the event was created without hipEventDisableSystemFence;
// - the non-null real compute stream and its device were verified;
// - hipEventRecord succeeded on that stream, after all producer work.
// Backend::query() maps the HIP status to EventObservation on that device.
// Backend and this slot must remain alive until device work is drained, even
// after revocation. No automatic device call occurs in the slot destructor.
template<class Backend>
class PublicationEventSlot final {
public:
    explicit PublicationEventSlot(Backend& backend) noexcept : backend_(backend) {}
    PublicationEventSlot(const PublicationEventSlot&) = delete;
    PublicationEventSlot& operator=(const PublicationEventSlot&) = delete;
    bool idle() const noexcept {return !event_ && !quarantined_;}

    // Bridge may be CaptureBridge or a facade with the same record/observe
    // methods. Recording IDs increase across generations of this slot; callers
    // must use one slot (or a common monotone ID allocator) per bridge.
    template<class Bridge>
    kv::Status record(Bridge& bridge, const PublicationTicket& t, unsigned device,
                      std::uintptr_t stream) noexcept {
        if (quarantined_) return kv::Status::poisoned;
        if (event_) return kv::Status::busy;
        if (!stream || !t.serial || !t.sequence.engine_generation ||
            !t.sequence.sequence_generation) return kv::Status::invalid;
        std::uint64_t next;
        if (!kv::checked_add(serial_, std::uint64_t{1}, next)) return kv::Status::overflow;
        if (!backend_.record_system_scope(device, stream)) {
            // Failed/ambiguous device calls are not proof that work retired.
            quarantined_ = true;
            return kv::Status::poisoned;
        }
        serial_ = next;
        event_ = OrderedEvent{device, stream, serial_};
        ticket_ = t;
        bridge_ = std::addressof(bridge);
        const auto status = bridge.record_publication(t, *event_);
        bound_ = status == kv::Status::ok;
        return status;
    }

    template<class Bridge>
    kv::Status observe(Bridge& bridge, const PublicationTicket& t) noexcept {
        if (!matches(t) || bridge_ != std::addressof(bridge) || !bound_ || revoked_) return kv::Status::stale;
        const auto state = query_recorded();
        const auto status = bridge.observe_publication(t, *event_, state);
        if (status != kv::Status::ok && status != kv::Status::unvalidated) revoked_ = true;
        return status;
    }

    // Revoke bridge authorization and the matching slot together. Drain may
    // still query for retirement, but can never report completion to bridge.
    template<class Bridge>
    kv::Status revoke(Bridge& bridge, const PublicationTicket& t) noexcept {
        if (!matches(t) || bridge_ != std::addressof(bridge) || revoked_) return kv::Status::stale;
        revoked_ = true;
        return bound_ ? bridge.revoke_publication(t) : kv::Status::ok;
    }

    kv::Status drain(const PublicationTicket& t) noexcept {
        if (!matches(t)) return kv::Status::stale;
        switch (query_recorded()) {
        case EventObservation::not_ready: return kv::Status::unvalidated;
        case EventObservation::completed: return kv::Status::ok;
        case EventObservation::failed: return kv::Status::poisoned;
        }
        return kv::Status::invalid;
    }

    // The caller knows that every consumer has released the event and its
    // resources. For a bound slot, first call revoke: after successful bank
    // publication this detaches the slot even if the bridge already consumed
    // its ticket and reports stale. An
    // already quarantined slot cannot be reused: fence/dispose externally.
    kv::Status retire(const PublicationTicket& t, bool consumers_retired) noexcept {
        if (!matches(t)) return kv::Status::stale;
        if (quarantined_) return kv::Status::poisoned;
        if (!completed_ || !consumers_retired || (bound_ && !revoked_)) return kv::Status::busy;
        event_.reset();
        ticket_.reset();
        bridge_ = nullptr;
        bound_ = revoked_ = completed_ = false;
        return kv::Status::ok;
    }

private:
    bool matches(const PublicationTicket& t) const noexcept {
        return ticket_ && ticket_->sequence == t.sequence && ticket_->base == t.base &&
               ticket_->frontier == t.frontier && ticket_->serial == t.serial &&
               ticket_->lease_id == t.lease_id;
    }

    EventObservation query_recorded() noexcept {
        if (quarantined_) return EventObservation::failed;
        if (completed_) return EventObservation::completed;
        // This private function is reached only with a matching ticket, which
        // is installed together with event_ after an actually successful record.
        const auto state = backend_.query();
        if (state == EventObservation::completed) completed_ = true;
        if (state == EventObservation::failed) quarantined_ = true;
        return state;
    }

    Backend& backend_;
    const void* bridge_ = nullptr;
    std::optional<OrderedEvent> event_;
    std::optional<PublicationTicket> ticket_;
    std::uint64_t serial_ = 0;
    bool bound_ = false, revoked_ = false, completed_ = false, quarantined_ = false;
};

} // namespace herd::hachiware::sage
