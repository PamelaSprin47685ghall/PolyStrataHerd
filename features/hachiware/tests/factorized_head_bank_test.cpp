#include "../private/factorized_head_bank.hpp"
#include <cstdlib>
#include <iostream>

namespace h=herd::hachiware;
namespace s=h::sage;
namespace k=herd::kv;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; std::abort(); } } while (false)

struct Fixture {
    static constexpr s::Profile profile{40,10,16,2,256,true,true,false,false,false,false};
    const k::SeqKey sequence;
    s::CaptureBridge bridge{profile,sequence,7,2,2*s::floats_per_token*sizeof(float),39,true};

    std::optional<s::FactorizedHeadBank> stage(h::TokenId pos, float value,bool check_failed) {
        const auto old=bridge.acquire_bank();
        k::Lease lease{};
        s::PublicationTicket ticket{};
        CHECK(bridge.reserve(bridge.epoch(),1,lease)==k::Status::ok);
        CHECK(bridge.reserve_publication(lease,1,ticket)==k::Status::ok);
        std::array<float,s::kv_width> pre{},post{},v{};
        std::array<float,s::query_width> q{};
        pre[s::channels]=1.f;
        post[s::channels]=99.f; // Do not confuse the native control with factorized K.
        v[s::kv_width-1]=value;
        for(std::uint32_t layer=3;layer<40;layer+=4)
            CHECK(bridge.capture(lease,{layer,pos,1,{pre.data(),pre.size()},{v.data(),v.size()},
                {post.data(),post.size()},layer==39?s::HostRows{q.data(),q.size()}:s::HostRows{},true})==k::Status::ok);
        k::Digest model{},rope{}; model[0]=1; rope[0]=2;
        const s::FactorSource source{sequence,ticket.frontier,{3,1},256,
            s::FactorDomain::normalized_pre_rope_key,s::FactorDomain::original_value,
            {model,rope,256,0.1f,true,false,false,false,false},{pos}};
        s::RetainedPositions ids;
        for(auto& each:ids) each={pos};
        const s::OrderedEvent event{0,1,static_cast<std::uint64_t>(pos)+1};
        CHECK(bridge.record_publication(ticket,event)==k::Status::ok);
        CHECK(bridge.commit(lease,1,static_cast<std::uint64_t>(pos)+1)==k::Status::ok);
        if (check_failed) {
            CHECK(!s::FactorizedHeadBank::publish(bridge,ticket,old,ids,source,1,1));
            CHECK(bridge.acquire_bank()==old); // A pending producer has not changed publication.
        }
        CHECK(bridge.observe_publication(ticket,event,s::EventObservation::completed)==k::Status::ok);
        auto result=s::FactorizedHeadBank::publish(bridge,ticket,old,ids,source,1,1);
        CHECK(result);
        CHECK(!s::FactorizedHeadBank::publish(bridge,ticket,old,ids,source,1,1));
        return result;
    }
};

int main() {
    // Cross-generation reuse and in-flight reader lifetime, deliberately
    // independent. Reuse here is logical slot 0, not a GPU allocation.
    for(bool change_generation:{false,true}) for(bool outstanding:{false,true}) {
        Fixture first{{1,2,0}}, replacement{{1,3,0}};
        auto old=first.stage(0,17.f,true);
        CHECK(old);
        std::weak_ptr<const h::ActiveBank> old_weak=first.bridge.acquire_bank();
        auto held=outstanding ? old->acquire(first.bridge,first.sequence,0) : std::nullopt;
        CHECK(outstanding==bool(held));
        auto& destination=change_generation ? replacement : first;
        const h::TokenId next_pos=change_generation ? 0 : 1;
        const auto next_tag=change_generation ? 99.f : 29.f;
        auto next=destination.stage(next_pos,next_tag,true);
        CHECK(next);
        unsigned ordinary_calls=0,bank_calls=0;
        const auto native=[&]{++ordinary_calls;return -7.;};
        const auto factorized=[&](const s::FactorizedHeadBank::ReadLease& read){
            ++bank_calls;
            CHECK(read.rows().head==(h::HeadId{3,1}) && read.rows().channels==256);
            return read.rows().values[255];
        };
        CHECK(old->dispatch(destination.bridge,destination.sequence,next_pos,factorized,native)==-7.);
        CHECK(ordinary_calls==1 && bank_calls==0);
        CHECK(next->dispatch(destination.bridge,destination.sequence,next_pos,factorized,native)==next_tag);
        CHECK(ordinary_calls==1 && bank_calls==1);
        if(held) CHECK(held->rows().values[255]==17.);
        if(!change_generation) {
            CHECK(old_weak.expired()!=outstanding);
            held.reset();
            CHECK(old_weak.expired());
        }
    }
    std::cout << "HACHI_FACTORIZED_HEAD_BANK_UBSAN_PASS matrix=4\n";
}
