// Negative architectural witness: the raw host ticket API proves identity,
// accepted frontier and event completion, not placement in the command stream.
#include "../private/committed_eviction_oracle.hpp"
#include "hachiware/publication_event_slot.hpp"
#include <iostream>
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)

namespace s=herd::hachiware::sage;
namespace k=herd::kv;
struct FakeStream {
    unsigned submitted=0, recorded=0, completed=0;
    unsigned records=0, queries=0;
    bool record_system_scope(unsigned,std::uintptr_t) noexcept {
        recorded=submitted; ++records; return true;
    }
    s::EventObservation query() noexcept {
        ++queries;
        return completed>=recorded ? s::EventObservation::completed : s::EventObservation::not_ready;
    }
};

int main() {
    using k::Status;
    constexpr s::Profile profile{40,10,16,2,256,true,true,false,false,false,false};
    s::CaptureBridge bridge(profile,{1,1,0},1,2,2*s::floats_per_token*sizeof(float),39,true);
    FakeStream stream;
    s::PublicationEventSlot<FakeStream> slot(stream);
    k::Lease lease{};
    s::PublicationTicket ticket{};
    const auto start=[&] {
        return bridge.reserve(bridge.epoch(),1,lease)==Status::ok &&
               bridge.reserve_publication(lease,1,ticket)==Status::ok;
    };
    const auto capture=[&](unsigned from,unsigned to) {
        std::array<float,s::kv_width> k{};
        std::array<float,s::query_width> q{};
        const s::HostRows rows{k.data(),k.size()};
        for(unsigned layer=from;layer<=to;layer+=4) {
            if (bridge.capture(lease,{layer,lease.reserved.first,1,rows,rows,rows,
                    layer==39?s::HostRows{q.data(),q.size()}:s::HostRows{},true})!=Status::ok) return false;
        }
        return true;
    };

    // Valid host copies eventually exist, but this event was recorded
    // before the final copy and native accepted-replay enqueue. Capture
    // commits, so completion+frontier facts alone cannot detect the mistake.
    CHECK(start() && capture(3,35));
    stream.submitted=1;
    CHECK(slot.record(bridge,ticket,0,1)==Status::ok && stream.records==1);
    CHECK(bridge.commit(lease,1,1)==Status::unvalidated);
    stream.submitted=2; // final copy
    stream.completed=2; // host independently waited for correct final copy
    CHECK(capture(39,39));
    stream.submitted=3; // accepted replay work still outstanding (engine knows logical position)
    CHECK(bridge.commit(lease,1,1)==Status::ok);
    CHECK(slot.observe(bridge,ticket)==Status::ok && stream.recorded<stream.submitted);
    CHECK(bridge.publication_ready(ticket)); // known raw-API insufficiency, NOT invariant to preserve
    CHECK(stream.completed<stream.submitted);
    // Test deliberately never initializes/publishes any bank.
    CHECK(!bridge.acquire_bank());
    CHECK(slot.revoke(bridge,ticket)==Status::ok && slot.retire(ticket,true)==Status::ok);

    // Record the genuine last producer in a later lease and discard while
    // the recording is in flight. Its late success may only retire its slot.
    CHECK(start());
    ++stream.submitted;
    CHECK(slot.record(bridge,ticket,0,1)==Status::ok);
    const auto stale=ticket;
    CHECK(bridge.discard(lease,false)==Status::ok);
    CHECK(start());
    CHECK(ticket.base==stale.base && ticket.frontier==stale.frontier &&
          ticket.lease_id!=stale.lease_id && ticket.serial!=stale.serial);
    CHECK(capture(3,39));
    CHECK(bridge.commit(lease,1,2)==Status::ok);
    stream.completed=stream.submitted;
    CHECK(slot.observe(bridge,stale)==Status::stale);
    CHECK(!bridge.publication_ready(stale) && !bridge.publication_ready(ticket));
    CHECK(slot.drain(stale)==Status::ok && slot.retire(stale,true)==Status::ok);
    CHECK(!bridge.publication_ready(ticket));
    std::cout << "raw API early current event insufficiency reproduced; stale lease success drain-only\n";
}
