#include "hachiware/publication_event_slot.hpp"

#include <iostream>

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)
namespace s = herd::hachiware::sage;
namespace k = herd::kv;

struct FakeBackend {
    // Mimic HIP's success on a never-recorded event.
    s::EventObservation result = s::EventObservation::completed;
    bool success = true;
    int records = 0, queries = 0;
    bool record_system_scope(unsigned, std::uintptr_t) noexcept { ++records; return success; }
    s::EventObservation query() noexcept { ++queries; return result; }
};
struct Bridge {
    k::SeqKey key;
    s::PublicationGate gate{key};
    k::Status record_publication(const s::PublicationTicket& t, s::OrderedEvent e) noexcept {
        return gate.record(t, e);
    }
    k::Status observe_publication(const s::PublicationTicket& t, s::OrderedEvent e,
                                  s::EventObservation o) noexcept { return gate.observe(t, e, o); }
    k::Status revoke_publication(const s::PublicationTicket& t) noexcept { return gate.revoke(t); }
};

int main() {
    using k::Status;
    const k::Epoch base{1,0,0};
    Bridge bridge{{1,1,0}}, impostor{{1,1,0}}, reset{{1,2,0}};
    const k::Lease l{bridge.key,base,{0,1},1}, next{reset.key,base,{0,1},1};
    s::PublicationTicket t{}, clone{}, fresh{};
    CHECK(bridge.gate.reserve(l,base,1,t)==Status::ok);
    CHECK(impostor.gate.reserve(l,base,1,clone)==Status::ok);
    CHECK(reset.gate.reserve(next,base,1,fresh)==Status::ok);
    FakeBackend backend;
    s::PublicationEventSlot<FakeBackend> slot(backend);
    CHECK(bridge.gate.authorize(t,bridge.key,t.frontier)==Status::ok);
    CHECK(slot.observe(bridge,t)==Status::stale);
    CHECK(slot.drain(t)==Status::stale);
    CHECK(!bridge.gate.ready(t,t.frontier) && backend.queries==0);
    CHECK(slot.record(bridge,t,0,0)==Status::invalid && backend.records==0);
    CHECK(slot.record(bridge,t,0,42)==Status::ok);
    backend.result=s::EventObservation::not_ready;
    CHECK(slot.record(bridge,t,0,42)==Status::busy && backend.records==1);
    CHECK(slot.observe(impostor,clone)==Status::stale && backend.queries==0);
    CHECK(slot.observe(reset,fresh)==Status::stale && backend.queries==0);
    CHECK(slot.observe(bridge,t)==Status::unvalidated && backend.queries==1);
    CHECK(!bridge.gate.ready(t,t.frontier));
    CHECK(slot.retire(t,true)==Status::busy);
    CHECK(slot.revoke(bridge,t)==Status::ok);
    backend.result=s::EventObservation::completed;
    CHECK(slot.observe(bridge,t)==Status::stale && backend.queries==1);
    CHECK(slot.drain(t)==Status::ok && backend.queries==2);
    CHECK(!bridge.gate.ready(t,t.frontier));
    CHECK(slot.retire(t,false)==Status::busy);
    CHECK(slot.record(reset,fresh,0,42)==Status::busy && backend.records==1);
    CHECK(slot.retire(t,true)==Status::ok);
    CHECK(slot.record(reset,fresh,0,42)==Status::ok);
    CHECK(slot.observe(bridge,t)==Status::stale);
    CHECK(slot.observe(reset,fresh)==Status::ok && backend.queries==3);
    CHECK(!reset.gate.ready(fresh,fresh.frontier));
    CHECK(reset.gate.authorize(fresh,reset.key,fresh.frontier)==Status::ok);
    CHECK(reset.gate.ready(fresh,fresh.frontier));
    CHECK(slot.retire(fresh,true)==Status::busy);
    CHECK(slot.revoke(reset,fresh)==Status::ok);
    CHECK(slot.retire(fresh,true)==Status::ok);

    s::PublicationEventSlot<FakeBackend> ambiguous(backend);
    backend.success=false;
    CHECK(ambiguous.record(bridge,t,0,42)==Status::poisoned);
    CHECK(ambiguous.observe(bridge,t)==Status::stale);
    backend.success=true;
    CHECK(ambiguous.record(bridge,t,0,42)==Status::poisoned);

    Bridge failing{{1,3,0}};
    s::PublicationTicket failed_ticket{};
    const k::Lease failing_lease{failing.key,base,{0,1},1};
    CHECK(failing.gate.reserve(failing_lease,base,1,failed_ticket)==Status::ok);
    CHECK(failing.gate.authorize(failed_ticket,failing.key,failed_ticket.frontier)==Status::ok);
    s::PublicationEventSlot<FakeBackend> failed_event(backend);
    CHECK(failed_event.record(failing,failed_ticket,0,42)==Status::ok);
    backend.result=s::EventObservation::failed;
    CHECK(failed_event.observe(failing,failed_ticket)==Status::poisoned);
    CHECK(!failing.gate.ready(failed_ticket,failed_ticket.frontier));
    CHECK(failed_event.retire(failed_ticket,true)==Status::poisoned);
    backend.result=s::EventObservation::completed;
    CHECK(failed_event.observe(failing,failed_ticket)==Status::stale);

    // Actual runtime write succeeded, but stale bridge binding failed. Its
    // event slot remains occupied until drained; it may not publish.
    s::PublicationEventSlot<FakeBackend> unbound(backend);
    CHECK(unbound.record(bridge,t,0,42)==Status::stale);
    CHECK(unbound.observe(bridge,t)==Status::stale);
    backend.result=s::EventObservation::failed;
    CHECK(unbound.drain(t)==Status::poisoned);
    CHECK(unbound.retire(t,true)==Status::poisoned);
}
