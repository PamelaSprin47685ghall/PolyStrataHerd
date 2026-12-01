#pragma once

#include "hachiware/sage_capture_bridge.hpp"

namespace herd::hachiware::sage {

using RetainedPositions = std::array<std::vector<TokenId>, attention_layers * kv_heads>;

// Private exact-copy oracle, not Hachi factorization/selection policy, device
// ownership, or publication. The serialized caller must still invoke the
// ticket-gated publish/initialize API and detach/drain the exact event slot.
inline std::optional<ActiveBank> exact_bank_from_capture(const CaptureBridge& bridge,
        const PublicationTicket& ticket, const RetainedPositions& selected) {
    if (!bridge.publication_ready(ticket)) return std::nullopt;
    const auto boundary=bridge.epoch();
    ActiveBank out{ticket.sequence.sequence_generation,boundary.revision,boundary.committed,{}};
    out.heads.reserve(selected.size());
    for (std::size_t i=0;i<selected.size();++i) {
        const auto& ids=selected[i];
        if (ids.empty() || !std::is_sorted(ids.begin(),ids.end()) ||
            std::adjacent_find(ids.begin(),ids.end())!=ids.end() ||
            ids.back()>=boundary.committed) return std::nullopt;
        const auto layer=static_cast<std::uint32_t>(4*(i/kv_heads)+3);
        const auto head=static_cast<std::uint32_t>(i%kv_heads);
        HeadRows rows{{layer,head},channels,ids,{},{}};
        std::size_t elements=0;
        if (!kv::checked_mul(ids.size(),channels,elements) || elements>rows.keys.max_size() ||
            elements>rows.values.max_size()) return std::nullopt;
        rows.keys.reserve(elements);
        rows.values.reserve(elements);
        for (const auto id: ids) {
            KvRow data{};
            if (bridge.read(layer,id,data)!=kv::Status::ok) return std::nullopt;
            const auto off=head*channels;
            const auto* k=data.native_post_rope_k.data()+off;
            const auto* v=data.original_v.data()+off;
            rows.keys.insert(rows.keys.end(),k,k+channels);
            rows.values.insert(rows.values.end(),v,v+channels);
        }
        out.heads.push_back(std::move(rows));
    }
    return out;
}
// Convenience compositions keep untrusted values out of the publish call:
// callers supply positions and previous snapshot, never mutable K/V.
inline bool initialize_exact_from_capture(CaptureBridge& bridge, const PublicationTicket& ticket,
                                          const RetainedPositions& selected) {
    auto bank=exact_bank_from_capture(bridge,ticket,selected);
    return bank && bridge.initialize_bank(ticket,std::move(*bank));
}
inline bool publish_exact_from_capture(CaptureBridge& bridge, const PublicationTicket& ticket,
                                       const std::shared_ptr<const ActiveBank>& old,
                                       const RetainedPositions& selected) {
    auto bank=exact_bank_from_capture(bridge,ticket,selected);
    return bank && bridge.publish(ticket,old,std::move(*bank));
}
} // namespace herd::hachiware::sage
