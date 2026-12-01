#include "hachiware/sage_capture_bridge.hpp"

#include <iostream>
#include <limits>
#include <vector>

namespace h = herd::hachiware;
namespace s = h::sage;
namespace k = herd::kv;

#define CHECK(expr) do { if (!(expr)) { std::cerr << __LINE__ << ": " #expr "\n"; return 1; } } while (false)

h::ActiveBank bank(k::SeqKey seq, k::Epoch e) {
    h::ActiveBank b{seq.sequence_generation, e.revision, e.committed, {}};
    for (std::uint32_t l = 3; l < 40; l += 4)
        for (std::uint32_t head = 0; head < 2; ++head)
            b.heads.push_back({{l,head}, 256, {0}, std::vector<double>(256), std::vector<double>(256)});
    return b;
}

bool capture_all(s::CaptureBridge& b, const k::Lease& l) {
    std::vector<float> k(l.reserved.count * s::kv_width, 1);
    std::vector<float> q(l.reserved.count * s::query_width, 2);
    for (std::uint32_t layer = 3; layer < 40; layer += 4) {
        const s::HostRows kv{k.data(), k.size()}, aq{q.data(), q.size()};
        if (b.capture(l, {layer, l.reserved.first, l.reserved.count,
                         kv, kv, kv, layer == 7 ? aq : s::HostRows{}, true}) != k::Status::ok) return false;
    }
    return true;
}

int main() {
    constexpr k::SeqKey seq{1,2,0}, reset_seq{1,3,0};
    constexpr s::Profile profile{40,10,16,2,256,true,true,false,false,false,false};
    constexpr auto capacity = 4u;
    constexpr auto bytes = capacity * s::floats_per_token * sizeof(float);
    s::CaptureBridge bridge(profile, seq, 3, capacity, bytes, 7, true);
    k::Lease lease{};
    s::PublicationTicket first{}, second{}, pending{};
    constexpr s::OrderedEvent a{0,0x40,1}, b{0,0x40,2}, late{0,0x40,3};

    CHECK(bridge.reserve(bridge.epoch(), 1, lease) == k::Status::ok);
    CHECK(bridge.reserve_publication(lease, 1, first) == k::Status::ok);
    CHECK(!bridge.initialize_bank(bank(seq,first.frontier)));
    CHECK(bridge.observe_publication(first,a,s::EventObservation::completed) == k::Status::stale);
    CHECK(bridge.record_publication(first,a) == k::Status::ok);
    CHECK(capture_all(bridge,lease));
    CHECK(bridge.commit(lease,1,1) == k::Status::ok);
    CHECK(!bridge.initialize_bank(first,bank(seq,bridge.epoch())));
    CHECK(!bridge.acquire_bank());
    CHECK(bridge.observe_publication(first,a,s::EventObservation::not_ready) == k::Status::unvalidated);
    CHECK(bridge.observe_publication(first,{1,a.stream,a.recording},s::EventObservation::completed) == k::Status::stale);
    CHECK(bridge.observe_publication(first,{0,0x41,a.recording},s::EventObservation::completed) == k::Status::stale);
    CHECK(bridge.observe_publication(first,a,s::EventObservation::completed) == k::Status::ok);
    CHECK(bridge.initialize_bank(first,bank(seq,bridge.epoch())));
    CHECK(bridge.observe_publication(first,a,s::EventObservation::completed) == k::Status::stale);
    auto old = bridge.acquire_bank();
    CHECK(old && old->visible_exclusive == 1);

    CHECK(bridge.reserve(bridge.epoch(), 1, lease) == k::Status::ok);
    CHECK(bridge.reserve_publication(lease,1,second) == k::Status::ok);
    CHECK(bridge.record_publication(second,a) == k::Status::stale);
    CHECK(bridge.record_publication(second,b) == k::Status::ok);
    CHECK(bridge.observe_publication(second,b,s::EventObservation::completed) == k::Status::ok);
    CHECK(!bridge.publish(second,old,bank(seq,second.frontier)));
    CHECK(bridge.acquire_bank() == old);
    CHECK(capture_all(bridge,lease));
    CHECK(bridge.commit(lease,1,2) == k::Status::ok);
    auto wrong = second;
    wrong.frontier.layout_generation++;
    CHECK(!bridge.publish(wrong,old,bank(seq,bridge.epoch())));
    CHECK(!bridge.publish(old,bank(seq,bridge.epoch())));
    CHECK(bridge.publish(second,old,bank(seq,bridge.epoch())));
    CHECK(old->visible_exclusive == 1 && bridge.acquire_bank()->visible_exclusive == 2);

    CHECK(bridge.reserve(bridge.epoch(), 2, lease) == k::Status::ok);
    CHECK(bridge.reserve_publication(lease,2,pending) == k::Status::ok);
    CHECK(bridge.record_publication(pending,late) == k::Status::ok);
    CHECK(capture_all(bridge,lease));
    CHECK(bridge.commit(lease,1,3) == k::Status::ok); // Short accept revokes full-prefix ticket.
    CHECK(bridge.observe_publication(pending,late,s::EventObservation::completed) == k::Status::stale);
    CHECK(bridge.acquire_bank()->visible_exclusive == 2);

    CHECK(bridge.reserve(bridge.epoch(), 1, lease) == k::Status::ok);
    CHECK(bridge.reserve_publication(lease,1,pending) == k::Status::ok);
    CHECK(bridge.record_publication(pending,{0,0x40,4}) == k::Status::ok);
    CHECK(bridge.observe_publication(pending,{0,0x40,4},s::EventObservation::failed) == k::Status::poisoned);
    CHECK(bridge.observe_publication(pending,{0,0x40,4},s::EventObservation::completed) == k::Status::stale);
    CHECK(bridge.discard(lease,true) == k::Status::ok);
    CHECK(!bridge.acquire_bank());

    s::CaptureBridge reset(profile,reset_seq,4,capacity,bytes,7,true);
    CHECK(reset.reserve(reset.epoch(), 1, lease) == k::Status::ok);
    CHECK(reset.reserve_publication(lease,1,first) == k::Status::ok);
    CHECK(reset.record_publication(first,a) == k::Status::ok);
    CHECK(reset.observe_publication(pending,a,s::EventObservation::completed) == k::Status::stale);
    CHECK(!reset.initialize_bank(pending,bank(reset_seq,first.frontier)));

    // Direct gate rejects arithmetic overflow and a mismatched accepted epoch.
    s::PublicationGate g(seq);
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    k::Lease wide{seq,{2,1,max},{max,1},1};
    CHECK(g.reserve(wide,wide.base,1,first) == k::Status::overflow);
    k::Lease next{seq,{2,1,0},{0,1},1};
    CHECK(g.reserve(next,next.base,1,first) == k::Status::ok);
    CHECK(g.authorize(first,seq,next.base) == k::Status::unvalidated);
    CHECK(g.authorize(first,seq,{2,3,1}) == k::Status::stale);
    CHECK(g.record(first,a) == k::Status::stale);
    return 0;
}
