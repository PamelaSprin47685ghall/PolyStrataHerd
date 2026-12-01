#pragma once
#include "capture_bound_factors.hpp"
#include "factor_packet_format.hpp"

namespace herd::hachiware::sage {

// Private, serialized host composition. One D256 head is materialized from
// bound factors; the other heads preserve exact captured K/V. This class
// grants only a fixed-frontier diagnostic read, not future-query coverage
// or authority to drop native rows in a serving route.
class FactorizedHeadBank final {
    struct Retained {
        FactorSource source;
        FactorPair factors;
        PublicationTicket ticket;
    };
public:
    static std::optional<FactorizedHeadBank> publish(CaptureBridge& bridge,
            const PublicationTicket& ticket, const std::shared_ptr<const ActiveBank>& old,
            const RetainedPositions& selected, const FactorSource& source,
            std::size_t rank_k, std::size_t rank_v) {
        if (!bridge.publication_ready(ticket) || bridge.acquire_bank()!=old ||
            source.channels_covered!=channels || source.head.layer>=layers ||
            source.head.layer%4!=3 || source.head.kv_head>=kv_heads ||
            !source.epoch.committed) return std::nullopt;
        auto factors=CaptureBoundFactors::build(bridge,ticket,source,rank_k,rank_v);
        if (!factors) return std::nullopt;
        const auto index=source.head.layer/4*kv_heads+source.head.kv_head;
        const auto query=static_cast<TokenId>(source.epoch.committed-1);
        auto factored=factors->materialize(bridge,ticket,source,query,selected[index]);
        if (!factored) return std::nullopt;
        auto next=exact_bank_from_capture(bridge,ticket,selected);
        if (!next) return std::nullopt;
        next->heads[index]=std::move(*factored);
        // Save the original fitted rank-1 operands, not an approximation
        // rebuilt from HeadRows. Other ranks keep the prior materialized
        // behavior without making a new compressed-bank assertion.
        std::shared_ptr<const Retained> retained;
        if (rank_k==1 && rank_v==1)
            retained=std::make_shared<const Retained>(
                Retained{std::move(factors->source_),std::move(factors->factors_),ticket});
        const bool wrote=old ? bridge.publish(ticket,old,std::move(*next))
                             : bridge.initialize_bank(ticket,std::move(*next));
        if (!wrote) return std::nullopt;
        return FactorizedHeadBank(bridge,ticket.sequence,source.epoch,index,query,
                                  bridge.acquire_bank(),std::move(retained));
    }

    // Fail-closed format gate in front of publish(): a packet that does not match
    // the expected KV layout / model / rotary / channels / rank is refused BEFORE
    // publish() runs, so a live bank is never mutated by a mismatched packet. Kept as
    // a separate entry point so the existing publish() signature and tests are intact.
    static std::optional<FactorizedHeadBank> publish_with_format(
            const FactorPacketFormat& packet, const ExpectedPacketFormat& expected,
            CaptureBridge& bridge, const PublicationTicket& ticket,
            const std::shared_ptr<const ActiveBank>& old,
            const RetainedPositions& selected, const FactorSource& source,
            std::size_t rank_k, std::size_t rank_v) {
        if (validate_packet(packet, expected) != PacketReject::none) return std::nullopt;
        return publish(bridge, ticket, old, selected, source, rank_k, rank_v);
    }

    // A reader acquires while serialized with the bridge and then owns
    // these immutable bytes to its completion. This models logical slot
    // replacement, not device fences or recycling in GPU memory.
    class ReadLease final {
    public:
        const HeadRows& rows() const noexcept { return snapshot_->heads[index_]; }
        const FactorSource* factor_source() const noexcept {
            return retained_ ? &retained_->source : nullptr;
        }
        const FactorPair* factor_pair() const noexcept {
            return retained_ ? &retained_->factors : nullptr;
        }
        const PublicationTicket* factor_ticket() const noexcept {
            return retained_ ? &retained_->ticket : nullptr;
        }
    private:
        friend class FactorizedHeadBank;
        ReadLease(std::shared_ptr<const ActiveBank> snapshot,std::size_t index,
                  std::shared_ptr<const Retained> retained)
            : snapshot_(std::move(snapshot)),index_(index),retained_(std::move(retained)) {}
        std::shared_ptr<const ActiveBank> snapshot_;
        std::size_t index_;
        std::shared_ptr<const Retained> retained_;
    };

    std::optional<ReadLease> acquire(const CaptureBridge& bridge, kv::SeqKey sequence,
                                     TokenId query) const {
        if (&bridge!=bridge_ || !(sequence==sequence_) || query!=query_ ||
            !(bridge.epoch()==epoch_))
            return std::nullopt;
        auto current=bridge.acquire_bank();
        if (!current || current!=snapshot_.lock()) return std::nullopt;
        return ReadLease(std::move(current),index_,retained_);
    }

    // A rejected read always calls the original route exactly once and
    // never passes it data from the rejected bank. Return by value; callers
    // retaining a bank row must retain the owning ReadLease explicitly.
    template<class Bank, class Native> auto dispatch(const CaptureBridge& bridge,
            kv::SeqKey sequence,TokenId query,Bank&& bank,Native&& native) const {
        const auto lease=acquire(bridge,sequence,query);
        if (lease) return std::forward<Bank>(bank)(*lease);
        return std::forward<Native>(native)();
    }

private:
    FactorizedHeadBank(const CaptureBridge& bridge, kv::SeqKey sequence,kv::Epoch epoch,
                       std::size_t index,TokenId query,std::shared_ptr<const ActiveBank> snapshot,
                       std::shared_ptr<const Retained> retained)
        : bridge_(&bridge),sequence_(sequence),epoch_(epoch),index_(index),query_(query),
          snapshot_(std::move(snapshot)),retained_(std::move(retained)) {}
    const CaptureBridge* bridge_;
    kv::SeqKey sequence_;
    kv::Epoch epoch_;
    std::size_t index_;
    TokenId query_;
    std::weak_ptr<const ActiveBank> snapshot_;
    std::shared_ptr<const Retained> retained_;
};

} // namespace herd::hachiware::sage
