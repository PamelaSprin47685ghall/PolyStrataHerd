#include "../private/producer_milestone_gate.hpp"
#include "hachiware/sage_capture_bridge.hpp"
#include <iostream>
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)
namespace s=herd::hachiware::sage;
namespace k=herd::kv;
struct Backend {
    unsigned queued=0, completed=0, records=0, latest=0;
    bool record_system_scope(unsigned device,std::uintptr_t stream) noexcept {
        if (device!=2 || stream!=13) return false;
        ++records; latest=queued;
        return true;
    }
    s::EventObservation query() noexcept {
        return completed>=latest?s::EventObservation::completed:s::EventObservation::not_ready;
    }
};
int main() {
    using k::Status;
    constexpr s::Profile profile{40,10,16,2,256,true,true,false,false,false,false};
    s::CaptureBridge b(profile,{1,2,0},7,3,3*s::floats_per_token*sizeof(float),39,true);
    Backend stream;
    s::ProducerMilestoneGate<s::CaptureBridge,Backend> gate(stream);
    k::Lease lease{};
    s::PublicationTicket t{};
    const auto reserve=[&] {
        return b.reserve(b.epoch(),1,lease)==Status::ok &&
               b.reserve_publication(lease,1,t)==Status::ok;
    };
    const auto capture=[&] {
        std::array<float,s::kv_width> k{};
        std::array<float,s::query_width> q{};
        const s::HostRows rows{k.data(),k.size()};
        for(unsigned l=3;l<40;l+=4)
            if (b.capture(lease,{l,lease.reserved.first,1,rows,rows,rows,
                    l==39?s::HostRows{q.data(),q.size()}:s::HostRows{},true})!=Status::ok) return false;
        return true;
    };
    const auto submit=[&](const auto& cmd) noexcept {
        if (cmd.device!=2 || cmd.stream!=13 || cmd.ticket.lease_id!=t.lease_id ||
            !(cmd.ticket.frontier==t.frontier) || gate.record(t)!=Status::unvalidated ||
            gate.begin(b,t,2,13)!=Status::busy) return false;
        ++stream.queued;
        return true;
    };
    CHECK(reserve() && gate.begin(b,t,2,13)==Status::ok);
    auto fabricated=t; ++fabricated.lease_id;
    CHECK(gate.record(fabricated)==Status::stale && gate.final_copy(fabricated,submit)==Status::stale);
    CHECK(gate.record(t)==Status::unvalidated && gate.accepted_replay_and_record(t,submit)==Status::unvalidated);
    CHECK(stream.records==0 && stream.queued==0);
    CHECK(gate.final_copy(t,submit)==Status::ok && gate.record(t)==Status::unvalidated);
    CHECK(gate.final_copy(t,submit)==Status::unvalidated);
    stream.completed=1;
    CHECK(gate.accepted_replay_and_record(t,submit)==Status::ok && stream.queued==2);
    CHECK(stream.latest==2 && stream.records==1);
    CHECK(gate.record(t)==Status::unvalidated && gate.final_copy(t,submit)==Status::unvalidated);
    CHECK(capture() && b.commit(lease,1,1)==Status::ok);
    CHECK(gate.observe(t)==Status::unvalidated && !gate.diagnostic_ready(t));
    stream.completed=2;
    CHECK(gate.observe(t)==Status::ok && gate.diagnostic_ready(t));
    CHECK(gate.detach(t)==Status::ok && !gate.diagnostic_ready(t));
    CHECK(gate.retire(t,false)==Status::busy && gate.retire(t,true)==Status::ok);
    CHECK(gate.begin(b,t,2,13)==Status::stale);

    // Late old success cannot advance or prepare the replacement's state.
    CHECK(reserve() && gate.begin(b,t,2,13)==Status::ok);
    CHECK(gate.final_copy(t,submit)==Status::ok && gate.accepted_replay_and_record(t,submit)==Status::ok);
    CHECK(stream.records==2 && stream.latest==4);
    const auto old=t;
    CHECK(b.discard(lease,false)==Status::ok && reserve());
    CHECK(t.base==old.base && t.frontier==old.frontier);
    CHECK(gate.begin(b,t,2,13)==Status::busy);
    stream.completed=4;
    CHECK(gate.observe(old)==Status::stale && !gate.diagnostic_ready(old) && !gate.diagnostic_ready(t));
    CHECK(gate.drain(old)==Status::ok && gate.retire(old,true)==Status::ok);

    CHECK(gate.begin(b,t,2,14)==Status::stale); // the gate owns one stream lifetime
    CHECK(gate.begin(b,t,2,13)==Status::ok);
    CHECK(gate.final_copy(old,submit)==Status::stale && gate.record(t)==Status::unvalidated);
    CHECK(gate.final_copy(t,submit)==Status::ok && gate.accepted_replay_and_record(t,submit)==Status::ok);
    CHECK(stream.latest==6 && stream.records==3);
    CHECK(capture() && b.commit(lease,1,2)==Status::ok);
    CHECK(gate.observe(t)==Status::unvalidated);
    stream.completed=6;
    CHECK(gate.observe(t)==Status::ok && gate.diagnostic_ready(t));
    CHECK(gate.detach(t)==Status::ok && gate.retire(t,true)==Status::ok);

    CHECK(reserve() && gate.begin(b,t,2,13)==Status::ok);
    const auto ambiguous=[](const auto&) noexcept {return false;};
    CHECK(gate.final_copy(t,ambiguous)==Status::poisoned);
    CHECK(gate.record(t)==Status::unvalidated && stream.records==3 && !gate.diagnostic_ready(t));
    CHECK(b.discard(lease,false)==Status::ok);
    CHECK(!b.acquire_bank());
    std::cout << "private trusted milestone gate: monotonically ordered copy/replay/event, no bank\n";
}
