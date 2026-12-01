#pragma once

#include "full_head_attention_diagnostic.hpp"
#include "producer_milestone_gate.hpp"

namespace herd::hachiware::sage::row_gram {

// A saved receipt is not accepted as authorization. The gate owns the only
// bridge and exact ticket from which this composition can read current
// evidence under caller serialization. There is no bank or writer here.
template<class Backend>
std::optional<AcceptedPrefixDiagnostic> diagnose_milestoned_prefix(
        const ProducerMilestoneGate<CaptureBridge,Backend>& gate,
        const PublicationTicket& ticket, const TextCoordinateRequest& request) {
    return gate.read_ready(ticket,[&](const CaptureBridge& bridge, const PublicationTicket& current) {
        return diagnose_accepted_prefix(bridge,current,request);
    });
}

} // namespace herd::hachiware::sage::row_gram
