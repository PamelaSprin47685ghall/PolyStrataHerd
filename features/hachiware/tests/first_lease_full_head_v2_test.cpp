#include "../private/first_lease_full_head_v2.hpp"
#include "hachiware/publication_event_slot.hpp"
#include <iostream>

namespace s=herd::hachiware::sage;
namespace g=s::row_gram;
namespace k=herd::kv;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while(false)

struct Event {
    s::EventObservation state=s::EventObservation::not_ready;
    bool record_system_scope(unsigned,std::uintptr_t) noexcept { return true; }
    s::EventObservation query() noexcept { return state; }
};
int main() {
    constexpr std::size_t n=57;
    constexpr s::Profile p{40,10,16,2,256,true,true,false,false,false,false};
    const auto trial=[&](bool changed_suffix)->std::optional<g::FirstLeaseFullHeadV2> {
        s::CaptureBridge bridge(p,{1,2,0},7,n,n*s::floats_per_token*sizeof(float),39,true);
        k::Lease lease{};
        s::PublicationTicket ticket{};
        Event event;
        s::PublicationEventSlot<Event> slot(event);
#define REQUIRE(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return std::nullopt; } } while(false)
        using k::Status;
        REQUIRE(bridge.reserve(bridge.epoch(),n,lease)==Status::ok);
        REQUIRE(bridge.reserve_publication(lease,n,ticket)==Status::ok);
        std::vector<float> pre(n*s::kv_width), post(pre.size()), v(pre.size());
        std::vector<float> q(n*s::query_width);
        for(std::size_t i=0;i<n;++i) {
            const auto off=i*s::kv_width+g::width;
            const float delta=changed_suffix && i>=8 ? 800.f : 0.f;
            pre[off]=1;
            pre[off+8]=i%2 ? 1.f:-1.f;
            pre[off+9]=8+delta;
            pre[off+20+i]=.125f;
            std::copy_n(pre.data()+off,g::width,post.data()+off);
            post[off]=std::cos(float(i));
            post[off+2]=std::sin(float(i));
            v[off+7]=i%2 ? 1.f:-1.f;
            v[off+30+i]=.125f;
            v[off+255]=5+delta;
            q[i*s::query_width+9*g::width+8]=32+delta;
        }
        for (unsigned layer=3;layer<40;layer+=4)
            REQUIRE(bridge.capture(lease,{layer,0,n,{pre.data(),pre.size()},
                    {v.data(),v.size()},{post.data(),post.size()},
                    layer==39 ? s::HostRows{q.data(),q.size()}:s::HostRows{},true})==Status::ok);
        s::BoundTextRope rope{{},{},4,.5f,true,false,false,false,false};
        rope.model[0]=1;
        rope.policy[0]=2;
        REQUIRE(slot.record(bridge,ticket,0,20)==Status::ok);
        REQUIRE(bridge.commit(lease,n,n)==Status::ok);
        REQUIRE(!g::diagnose_first_lease_full_head_v2(bridge,ticket,rope));
        event.state=s::EventObservation::completed;
        REQUIRE(slot.observe(bridge,ticket)==Status::ok);
        auto bad=rope;
        bad.axes=true;
        REQUIRE(!g::diagnose_first_lease_full_head_v2(bridge,ticket,bad));
        auto forged=ticket;
        ++forged.serial;
        REQUIRE(!g::diagnose_first_lease_full_head_v2(bridge,forged,rope));
        const auto result=g::diagnose_first_lease_full_head_v2(bridge,ticket,rope);
        REQUIRE(result && result->source.serial==ticket.serial && result->source.frontier.committed==n);
        REQUIRE(!bridge.acquire_bank());
        REQUIRE(slot.revoke(bridge,ticket)==Status::ok);
        REQUIRE(slot.retire(ticket,true)==Status::ok);
        REQUIRE(!g::diagnose_first_lease_full_head_v2(bridge,ticket,rope));
        return result;
#undef REQUIRE
    };
    const auto one=trial(false), modified=trial(true);
    CHECK(one && modified);
    const auto& a=one->ranks[0];
    const auto& b=one->ranks[1];
    CHECK(a.rank==1 && b.rank==8);
    CHECK(a.key_only.observed_weight_tv>.4 && a.key_only.first_max_channel==7);
    CHECK(a.value_only.observed_weight_tv==0 && a.value_only.first_max_channel==7);
    CHECK(a.joined.max_abs>.9 && a.value_only.max_abs>.9);
    CHECK(b.joined.max_abs<1e-12 && b.joined.l2<1e-12);
    for(std::size_t i=0;i<2;++i) {
        CHECK(one->ranks[i].joined.l2==modified->ranks[i].joined.l2);
        CHECK(one->ranks[i].key_only.l2==modified->ranks[i].key_only.l2);
        CHECK(one->ranks[i].value_only.l2==modified->ranks[i].value_only.l2);
    }
    std::cout<<"HACHI_FIRST_LEASE_FULL_HEAD_V2_CPU_PASS\n";
}
