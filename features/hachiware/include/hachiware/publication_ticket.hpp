#pragma once

#include "herd_kv/contract.hpp"

#include <cstdint>
#include <optional>

namespace herd::hachiware::sage {

// Host bookkeeping only. An adapter must allocate one gate per live sequence,
// serialize calls, record its event after all capture/accepted-replay work on
// the actual stream, and observe it (or wait) before reporting success.
struct PublicationTicket {
    kv::SeqKey sequence;
    kv::Epoch base;
    kv::Epoch frontier;
    std::uint64_t lease_id;
    std::uint64_t serial;
};

struct OrderedEvent {
    std::uint32_t device;
    std::uintptr_t stream;
    std::uint64_t recording; // Don't use a recycled raw event handle as this ID.
    friend bool operator==(OrderedEvent a, OrderedEvent b) noexcept {
        return a.device == b.device && a.stream == b.stream && a.recording == b.recording;
    }
};

enum class EventObservation { not_ready, completed, failed };

class PublicationGate final {
public:
    explicit PublicationGate(kv::SeqKey sequence) noexcept : sequence_(sequence) {}
    PublicationGate(const PublicationGate&) = delete;
    PublicationGate& operator=(const PublicationGate&) = delete;

    kv::Status reserve(const kv::Lease& lease, const kv::Epoch current, std::uint64_t keep,
                       PublicationTicket& out) noexcept {
        if (!(sequence_ == lease.seq) || !(current == lease.base)) return kv::Status::stale;
        if (pending_) return kv::Status::busy;
        if (!sequence_.engine_generation || !sequence_.sequence_generation || !current.layout_generation ||
            !lease.id || !keep || keep > lease.reserved.count ||
            current.committed != lease.reserved.first) return kv::Status::invalid;
        std::uint64_t end, rev, serial;
        if (!kv::checked_add(current.committed, keep, end) ||
            !kv::checked_add(current.revision, std::uint64_t{1}, rev) ||
            !kv::checked_add(serial_, std::uint64_t{1}, serial)) return kv::Status::overflow;
        serial_ = serial;
        out = {sequence_, current, {current.layout_generation, rev, end}, lease.id, serial};
        pending_ = Pending{out, std::nullopt, false, false};
        return kv::Status::ok;
    }

    kv::Status record(const PublicationTicket& t, OrderedEvent event) noexcept {
        if (!matches(t)) return kv::Status::stale;
        if (!event.recording) return kv::Status::invalid;
        if (pending_->event) return kv::Status::busy;
        // Tokens are monotonically allocated by this sequence's adapter, even
        // if the HIP event object itself is recycled.
        if (event.recording <= last_recording_) return kv::Status::stale;
        last_recording_ = event.recording;
        pending_->event = event;
        return kv::Status::ok;
    }

    kv::Status observe(const PublicationTicket& t, OrderedEvent event,
                       EventObservation observation) noexcept {
        if (!matches(t) || !pending_->event || !(*pending_->event == event)) return kv::Status::stale;
        switch (observation) {
        case EventObservation::failed:
            pending_.reset();
            return kv::Status::poisoned;
        case EventObservation::not_ready: return kv::Status::unvalidated;
        case EventObservation::completed:
            pending_->completed = true;
            return kv::Status::ok;
        }
        return kv::Status::invalid;
    }

    kv::Status authorize(const PublicationTicket& t, kv::SeqKey sequence,
                         kv::Epoch accepted) noexcept {
        if (!matches(t) || !(sequence_ == sequence)) return kv::Status::stale;
        if (!(accepted == t.frontier)) {
            // A different accepted revision/prefix is never interchangeable.
            // Seeing only the base means acceptance has not occurred yet.
            if (accepted == t.base) return kv::Status::unvalidated;
            pending_.reset();
            return kv::Status::stale;
        }
        pending_->accepted = true;
        return kv::Status::ok;
    }

    bool ready(const PublicationTicket& t, kv::Epoch current) const noexcept {
        return matches(t) && current == t.frontier && pending_->accepted && pending_->completed;
    }

    kv::Status revoke(const PublicationTicket& t) noexcept {
        if (!matches(t)) return kv::Status::stale;
        pending_.reset();
        return kv::Status::ok;
    }

    void revoke_lease(const kv::Lease& lease) noexcept {
        if (pending_ && pending_->ticket.sequence == lease.seq && pending_->ticket.base == lease.base &&
            pending_->ticket.lease_id == lease.id) pending_.reset();
    }

private:
    struct Pending {
        PublicationTicket ticket;
        std::optional<OrderedEvent> event;
        bool accepted, completed;
    };
    bool matches(const PublicationTicket& t) const noexcept {
        if (!pending_) return false;
        const auto& key = pending_->ticket;
        return key.sequence == t.sequence && key.base == t.base && key.frontier == t.frontier &&
               key.lease_id == t.lease_id && key.serial == t.serial;
    }
    kv::SeqKey sequence_;
    std::optional<Pending> pending_;
    std::uint64_t serial_ = 0, last_recording_ = 0;
};

} // namespace herd::hachiware::sage
