#include "../private/committed_eviction_oracle.hpp"
#include "hachiware/publication_event_slot.hpp"

#include <iostream>

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)
namespace s = herd::hachiware::sage;
namespace k = herd::kv;

struct FakeEvent {
    bool record_system_scope(unsigned,std::uintptr_t) noexcept { return true; }
    s::EventObservation state=s::EventObservation::not_ready;
    s::EventObservation query() noexcept { return state; }
};

int main() {
    using k::Status;
    constexpr s::Profile profile{40,10,16,2,256,true,true,false,false,false,false};
    constexpr k::SeqKey sequence{1,2,0};
    constexpr auto cap=4u;
    s::CaptureBridge b(profile,sequence,7,cap,cap*s::floats_per_token*sizeof(float),39,true);
    FakeEvent event;
    s::PublicationEventSlot<FakeEvent> slot(event);
    k::Lease l{};
    s::PublicationTicket t{};
    const auto capture=[&] {
        std::vector<float> pre(l.reserved.count*s::kv_width), post(pre.size()), v(pre.size());
        std::vector<float> q(l.reserved.count*s::query_width);
        for (std::uint32_t layer=3; layer<40; layer+=4) {
            for (std::size_t row=0;row<l.reserved.count;++row) {
                const auto pos=l.reserved.first+row;
                for(std::size_t d=0;d<s::kv_width;++d) {
                    const auto n=row*s::kv_width+d;
                    post[n]=float(1000*pos+10*layer+d/s::channels);
                    pre[n]=post[n]+100.f;
                    v[n]=-post[n];
                }
                std::fill_n(q.data()+row*s::query_width,s::query_width,float(100*pos+layer));
            }
            if (b.capture(l,{layer,l.reserved.first,l.reserved.count,{pre.data(),pre.size()},
                    {v.data(),v.size()},{post.data(),post.size()},
                    layer==39 ? s::HostRows{q.data(),q.size()}:s::HostRows{},true})!=Status::ok)
                return false;
        }
        return true;
    };
    s::RetainedPositions selected;
    for (auto& ids:selected) ids={0};
    CHECK(b.reserve(b.epoch(),1,l)==Status::ok);
    CHECK(b.reserve_publication(l,1,t)==Status::ok);
    CHECK(capture());
    CHECK(slot.record(b,t,0,20)==Status::ok);
    CHECK(b.commit(l,1,1)==Status::ok);
    CHECK(!s::exact_bank_from_capture(b,t,selected)); // accepted, not completed
    event.state=s::EventObservation::completed;
    CHECK(slot.observe(b,t)==Status::ok);
    CHECK(s::initialize_exact_from_capture(b,t,selected));
    CHECK(slot.revoke(b,t)==Status::stale); // publication consumed exact ticket; slot still detaches
    CHECK(slot.retire(t,false)==Status::busy);
    CHECK(slot.retire(t,true)==Status::ok);
    const auto old=b.acquire_bank();
    const auto old_ticket=t;
    CHECK(old && old->visible_exclusive==1);

    CHECK(b.reserve(b.epoch(),3,l)==Status::ok); // prepared positions 1,2,3
    CHECK(b.reserve_publication(l,2,t)==Status::ok); // plan exact accepted prefix positions 1,2
    CHECK(capture());
    CHECK(slot.record(b,t,0,20)==Status::ok);
    CHECK(slot.observe(b,t)==Status::ok);
    for (auto& ids:selected) ids={1,2};
    CHECK(!s::exact_bank_from_capture(b,t,selected)); // completed, not accepted
    CHECK(b.acquire_bank()==old);
    CHECK(b.commit(l,2,3)==Status::ok);
    auto bad=selected;
    bad.back().push_back(3); // physically captured suffix is never qualified
    CHECK(!s::exact_bank_from_capture(b,t,bad));
    bad=selected; bad.back()={2,2};
    CHECK(!s::exact_bank_from_capture(b,t,bad));
    bad=selected; bad.back()={2,1};
    CHECK(!s::exact_bank_from_capture(b,t,bad));
    CHECK(!s::exact_bank_from_capture(b,old_ticket,selected));
    CHECK(b.acquire_bank()==old);
    auto next=s::exact_bank_from_capture(b,t,selected);
    CHECK(next && next->visible_exclusive==3);
    for (std::size_t h=0;h<next->heads.size();++h) {
        const auto& rows=next->heads[h];
        const double tag=10*rows.head.layer+rows.head.kv_head;
        CHECK(rows.positions==selected[h]);
        CHECK(rows.keys[0]==1000+tag && rows.keys[s::channels]==2000+tag);
        CHECK(rows.values[0]==-rows.keys[0] && rows.values[s::channels]==-rows.keys[s::channels]);
    }
    CHECK(!s::publish_exact_from_capture(b,t,{},selected)); // wrong source snapshot, ticket remains
    CHECK(s::publish_exact_from_capture(b,t,old,selected));
    CHECK(old->visible_exclusive==1 && old->heads.front().positions.front()==0);
    CHECK(b.acquire_bank()->visible_exclusive==3 && b.acquire_bank()!=old);
    CHECK(!s::exact_bank_from_capture(b,t,selected));
    CHECK(slot.observe(b,t)==Status::stale);
    CHECK(slot.retire(t,true)==Status::ok);
    std::uint64_t anchor=0;
    std::array<float,s::query_width> q{};
    CHECK(b.last_anchor_query(anchor,q)==Status::ok && anchor==2 && q[0]==239.f);
    s::KvRow suffix{};
    CHECK(b.read(39,3,suffix)==Status::invalid);

    // A clean rollback preserves the same logical base. Retry gets a new
    // lease, recording and serial; an identical frontier is not enough.
    CHECK(b.reserve(b.epoch(),1,l)==Status::ok);
    CHECK(b.reserve_publication(l,1,t)==Status::ok);
    CHECK(capture());
    CHECK(slot.record(b,t,0,20)==Status::ok);
    const auto discarded=t;
    CHECK(b.discard(l,false)==Status::ok);
    CHECK(slot.revoke(b,t)==Status::stale);
    CHECK(slot.drain(t)==Status::ok);
    CHECK(slot.retire(t,true)==Status::ok);
    CHECK(b.reserve(b.epoch(),1,l)==Status::ok);
    CHECK(b.reserve_publication(l,1,t)==Status::ok);
    CHECK(t.base==discarded.base && t.frontier==discarded.frontier &&
          t.lease_id!=discarded.lease_id && t.serial!=discarded.serial);
    CHECK(capture());
    CHECK(slot.record(b,t,0,20)==Status::ok);
    CHECK(slot.observe(b,discarded)==Status::stale);
    CHECK(slot.observe(b,t)==Status::ok);
    CHECK(b.commit(l,1,4)==Status::ok);
    CHECK(!s::exact_bank_from_capture(b,discarded,selected));
    CHECK(s::exact_bank_from_capture(b,t,selected));
    CHECK(slot.revoke(b,t)==Status::ok);
    CHECK(slot.retire(t,true)==Status::ok);
}
