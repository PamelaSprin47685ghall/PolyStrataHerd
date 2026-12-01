#include "hachiware/publication_event_slot.hpp"
#include "hachiware/sage_capture_bridge.hpp"

#include <array>
#include <iostream>

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)
namespace s = herd::hachiware::sage;
namespace k = herd::kv;
struct MockStreamEvent {
    bool recorded = false;
    s::EventObservation status = s::EventObservation::completed;
    bool record_system_scope(unsigned, std::uintptr_t) noexcept {
        recorded = true;
        return true;
    }
    s::EventObservation query() noexcept { return status; }
};

int main() {
    using k::Status;
    s::CaptureBridge bridge({40,10,16,2,256,true,true,false,false,false,false},
                            {1,1,0}, 1, 3, 3*s::floats_per_token*sizeof(float), 39, true);
    MockStreamEvent backend;
    s::PublicationEventSlot<MockStreamEvent> slot(backend);
    k::Lease lease{};
    s::PublicationTicket ticket{};
    std::array<float,s::kv_width> pre{}, val{}, post{};
    std::array<float,s::query_width> q{};
    pre.fill(2.f); val.fill(3.f); post.fill(4.f); q.fill(5.f);
    auto capture = [&](unsigned layer, unsigned first) {
        return bridge.capture(lease, {layer,first,1,{pre.data(),pre.size()}, {val.data(),val.size()},
            {post.data(),post.size()}, layer == 39 ? s::HostRows{q.data(),q.size()}
                                                  : s::HostRows{nullptr,0}, true});
    };
    CHECK(bridge.reserve(bridge.epoch(),1,lease)==Status::ok);
    CHECK(bridge.reserve_publication(lease,1,ticket)==Status::ok);
    CHECK(slot.observe(bridge,ticket)==Status::stale && !backend.recorded);
    CHECK(capture(3,1)==Status::invalid);
    CHECK(capture(3,0)==Status::ok);
    CHECK(capture(3,0)==Status::busy);
    CHECK(bridge.commit(lease,1,1)==Status::unvalidated);
    for(unsigned layer=7; layer<40; layer+=4) CHECK(capture(layer,0)==Status::ok);
    s::KvRow loaded{};
    CHECK(bridge.read(3,0,loaded)==Status::invalid);
    CHECK(slot.record(bridge,ticket,0,7)==Status::ok && backend.recorded);
    CHECK(slot.observe(bridge,ticket)==Status::ok);
    CHECK(bridge.commit(lease,1,1)==Status::ok);
    CHECK(slot.revoke(bridge,ticket)==Status::ok);
    CHECK(slot.retire(ticket,true)==Status::ok);
    CHECK(bridge.read(3,0,loaded)==Status::ok);
    CHECK(loaded.normalized_pre_rope_k==pre && loaded.original_v==val && loaded.native_post_rope_k==post);
    CHECK(bridge.read(39,1,loaded)==Status::invalid);
    std::uint64_t pos = 7;
    decltype(q) anchor{};
    CHECK(bridge.last_anchor_query(pos,anchor)==Status::ok && pos==0 && anchor==q);

    CHECK(bridge.reserve(bridge.epoch(),1,lease)==Status::ok);
    CHECK(bridge.reserve_publication(lease,1,ticket)==Status::ok);
    for(unsigned layer=3; layer<40; layer+=4) CHECK(capture(layer,1)==Status::ok);
    CHECK(slot.record(bridge,ticket,0,7)==Status::ok);
    backend.status=s::EventObservation::failed;
    CHECK(slot.observe(bridge,ticket)==Status::poisoned);
    CHECK(bridge.discard(lease,true)==Status::ok);
    CHECK(bridge.epoch().committed==1);
    CHECK(bridge.read(3,1,loaded)==Status::poisoned);
    CHECK(slot.retire(ticket,true)==Status::poisoned);
}
