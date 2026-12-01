#include "../private/milestoned_prefix_diagnostic.hpp"
#include "hachiware/publication_event_slot.hpp"

#include <iostream>

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)
namespace s = herd::hachiware::sage;
namespace k = herd::kv;
namespace g = s::row_gram;

struct FakeEvent {
    unsigned producer_tail=0, recorded_tail=0;
    bool record_system_scope(unsigned,std::uintptr_t) noexcept {
        recorded_tail=producer_tail;
        return true;
    }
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
    const auto capture=[&](s::CaptureBridge& dst,float value_scale=1.f,bool mutate_suffix=false) {
        std::vector<float> pre(l.reserved.count*s::kv_width), post(pre.size()), v(pre.size());
        std::vector<float> q(l.reserved.count*s::query_width);
        for (std::uint32_t layer=3; layer<40; layer+=4) {
            for (std::size_t row=0;row<l.reserved.count;++row) {
                const auto pos=l.reserved.first+row;
                for(std::size_t h=0;h<s::kv_heads;++h) {
                    const auto k=row*s::kv_width+h*s::channels;
                    const float suffix=mutate_suffix && pos>1 ? 4.f:1.f;
                    const float amp=suffix*float(pos+1)*(h==1?1.f:2.f);
                    for(std::size_t j=0;j<2;++j) {
                        const float angle=float(pos)*(j?0.5f:1.0f);
                        pre[k+j]=amp;
                        post[k+j]=amp*std::cos(angle);
                        post[k+j+2]=amp*std::sin(angle);
                    }
                    pre[k+255]=post[k+255]=amp; // exercise physical width
                    v[k+(pos==1?255:254)]=suffix*value_scale*(pos==1?1.f:3.f);
                }
                q[row*s::query_width+9*s::channels+1]=1;
                q[row*s::query_width+9*s::channels+255]=mutate_suffix && pos>1 ? 500.f:.125f;
            }
            if (dst.capture(l,{layer,l.reserved.first,l.reserved.count,{pre.data(),pre.size()},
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
    CHECK(capture(b));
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
    CHECK(capture(b));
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
    // Ticket authorizes accepted positions 1 and 2, but query 1 may only
    // fit row 1. With full-ticket rank-one V, row 2 has norm 3 in channel
    // 254 and would erase row 1's independent unit channel 255.
    g::TextCoordinateRequest prefix{{39,1},9,255,1,{1},{{},{},4,0.5f,true,false,false,false,false},
                                    1./16,1,1};
    prefix.rope.model[0]=1; prefix.rope.policy[0]=2;
    const auto earlier=g::diagnose_accepted_prefix(b,t,prefix);
    CHECK(earlier && earlier->request.support==prefix.support &&
          earlier->source.serial==t.serial && earlier->source.lease_id==t.lease_id &&
          earlier->bound.max_value_error<1e-12);
    CHECK(!g::diagnose_first_lease_prefix(b,t,prefix)); // row zero belongs to another lease
    auto overfit=prefix; overfit.support={1,2};
    CHECK(!g::diagnose_accepted_prefix(b,t,overfit)); // accepted but future for this query
    overfit.query=2;
    const auto later=g::diagnose_accepted_prefix(b,t,overfit);
    CHECK(later && std::abs(later->bound.max_value_error-1)<1e-12);
    overfit.support={2};
    CHECK(!g::diagnose_accepted_prefix(b,t,overfit)); // omitted prior kept row
    overfit.support={1,2,3}; overfit.query=3;
    CHECK(!g::diagnose_accepted_prefix(b,t,overfit)); // unaccepted suffix
    overfit.support={0,1}; overfit.query=1;
    CHECK(!g::diagnose_accepted_prefix(b,t,overfit)); // unrelated prior transaction
    auto forged=t; ++forged.serial;
    CHECK(!g::diagnose_accepted_prefix(b,forged,prefix));
    CHECK(b.acquire_bank()==old); // no publication by the proof path
    CHECK(s::publish_exact_from_capture(b,t,old,selected));
    CHECK(!g::diagnose_accepted_prefix(b,t,prefix)); // cannot reuse a consumed ticket
    CHECK(slot.observe(b,t)==Status::stale && slot.retire(t,true)==Status::ok);
    const auto now=b.acquire_bank();
    g::TextCoordinateRequest r{{39,1},9,255,2,{1,2},{{},{},4,0.5f,true,false,false,false,false},
                               1./16,1,1};
    r.rope.model[0]=1; r.rope.policy[0]=2;
    const auto result=g::diagnose_text_coordinate(b,now,r);
    CHECK(result && result->tv<1e-8 && std::abs(result->max_value_error-1)<1e-12 &&
          std::abs(result->attention_error-1)<1e-8);
    r.value_rank=2;
    const auto exact=g::diagnose_text_coordinate(b,now,r);
    CHECK(exact && exact->attention_error<1e-8);
    const auto reject=[&](const auto& request){return !g::diagnose_text_coordinate(b,now,request);};
    CHECK(!g::diagnose_text_coordinate(b,old,r));
    auto invalid=r; invalid.rope.axes=true; CHECK(reject(invalid));
    invalid=r; invalid.rope.theta_scale=.25f; CHECK(reject(invalid)); // wrong nonzero pair
    invalid=r; invalid.rope.dimensions=2; CHECK(reject(invalid)); // wrong pairing/tail
    invalid=r; invalid.query=1; CHECK(reject(invalid)); // future fitting support
    invalid=r; invalid.query_head=7; CHECK(reject(invalid)); // wrong GQA group
    invalid=r; invalid.kv_head.layer=35; CHECK(reject(invalid)); // Q captured at 39 only
    invalid=r; invalid.support={1}; CHECK(reject(invalid)); // no dropping admitted rows
    invalid=r; invalid.support={1,3}; CHECK(reject(invalid)); // rejected capture suffix
    invalid=r; invalid.rope.policy={}; CHECK(reject(invalid));
    invalid=r; invalid.scale=0; CHECK(reject(invalid));
    // Separate never-initialized bank: join the gate and diagnostic with a
    // physically successful old recording and identical-frontier retry.
    s::CaptureBridge private_bridge(profile,{1,3,0},8,cap,cap*s::floats_per_token*sizeof(float),39,true);
    FakeEvent device;
    s::ProducerMilestoneGate<s::CaptureBridge,FakeEvent> gate(device);
    const auto reserve=[&](std::uint64_t n) {
        return private_bridge.reserve(private_bridge.epoch(),n,l)==Status::ok &&
               private_bridge.reserve_publication(l,n,t)==Status::ok;
    };
    const auto final_copy=[&](const auto& cmd) noexcept {
        if(cmd.device!=0 || cmd.stream!=20 || cmd.ticket.lease_id!=l.id) return false;
        ++device.producer_tail;
        return true;
    };
    const auto accepted_replay=[&](const auto& cmd) noexcept {
        if(cmd.device!=0 || cmd.stream!=20 || cmd.ticket.lease_id!=l.id) return false;
        ++device.producer_tail;
        return true;
    };
    auto request=r; request.value_rank=1;
    CHECK(reserve(1) && capture(private_bridge) && private_bridge.commit(l,1,1)==Status::ok);
    CHECK(reserve(2) && capture(private_bridge) && gate.begin(private_bridge,t,0,20)==Status::ok);
    CHECK(gate.record(t)==Status::unvalidated && device.recorded_tail==0);
    CHECK(!g::diagnose_milestoned_prefix(gate,t,request));
    CHECK(gate.final_copy(t,final_copy)==Status::ok);
    CHECK(gate.record(t)==Status::unvalidated && device.recorded_tail==0);
    CHECK(gate.accepted_replay_and_record(t,accepted_replay)==Status::ok && device.recorded_tail==2);
    device.state=s::EventObservation::completed;
    CHECK(gate.observe(t)==Status::ok);
    CHECK(!g::diagnose_milestoned_prefix(gate,t,request)); // completed, not accepted
    const auto discarded=t;
    CHECK(private_bridge.discard(l,false)==Status::ok && reserve(2) && capture(private_bridge,2.f));
    CHECK(discarded.base==t.base && discarded.frontier==t.frontier &&
          discarded.serial!=t.serial && discarded.lease_id!=t.lease_id);
    CHECK(gate.observe(discarded)==Status::stale);
    CHECK(!g::diagnose_milestoned_prefix(gate,discarded,request) &&
          !g::diagnose_milestoned_prefix(gate,t,request));
    CHECK(gate.drain(discarded)==Status::ok && gate.retire(discarded,true)==Status::ok);
    CHECK(gate.begin(private_bridge,t,0,20)==Status::ok);
    CHECK(gate.final_copy(t,final_copy)==Status::ok);
    device.state=s::EventObservation::not_ready;
    CHECK(gate.accepted_replay_and_record(t,accepted_replay)==Status::ok && device.recorded_tail==4);
    CHECK(private_bridge.commit(l,2,3)==Status::ok);
    CHECK(!g::diagnose_milestoned_prefix(gate,t,request)); // accepted, old success is insufficient
    CHECK(gate.observe(t)==Status::unvalidated);
    // The raw bridge can be made ready by a fabricated completion with
    // knowledge of its event ID; the composition requires its own slot query.
    CHECK(private_bridge.observe_publication(t,{0,20,2},s::EventObservation::completed)==Status::ok);
    CHECK(private_bridge.publication_ready(t) && !g::diagnose_milestoned_prefix(gate,t,request));
    CHECK(gate.observe(t)==Status::unvalidated);

    device.state=s::EventObservation::completed;
    CHECK(gate.observe(t)==Status::ok);
    const auto fresh=g::diagnose_milestoned_prefix(gate,t,request);
    CHECK(fresh && fresh->source.lease_id==t.lease_id && fresh->source.serial==t.serial &&
          std::abs(fresh->bound.max_value_error-2)<1e-12);
    CHECK(!g::diagnose_milestoned_prefix(gate,discarded,request));
    CHECK(gate.detach(t)==Status::ok && gate.retire(t,true)==Status::ok);
    CHECK(!g::diagnose_milestoned_prefix(gate,fresh->source,request));
    CHECK(!private_bridge.acquire_bank());

    // For a strictly causal first lease, the model can see the first two
    // rows at query one. A native event and a commit also cover row two;
    // altering that accepted future row (and rejected row three) must not
    // change this earlier query's actual K/V fit, Q, or bounded result.
    const auto first_eval=[&](bool mutate)->std::optional<g::AcceptedPrefixDiagnostic> {
        s::CaptureBridge first(profile,{1,4,0},9,cap,cap*s::floats_per_token*sizeof(float),39,true);
        FakeEvent producer;
        s::PublicationEventSlot<FakeEvent> first_slot(producer);
        if(first.reserve(first.epoch(),4,l)!=Status::ok ||
           first.reserve_publication(l,3,t)!=Status::ok || !capture(first,1.f,mutate) ||
           first_slot.record(first,t,0,20)!=Status::ok) return std::nullopt;
        producer.state=s::EventObservation::completed;
        if(first_slot.observe(first,t)!=Status::ok || first.commit(l,3,3)!=Status::ok) return std::nullopt;
        auto first_req=prefix;
        first_req.support={0,1};
        auto result=g::diagnose_first_lease_prefix(first,t,first_req);
        if(first_slot.revoke(first,t)!=Status::ok || first_slot.retire(t,true)!=Status::ok ||
           first.acquire_bank() || g::diagnose_first_lease_prefix(first,t,first_req)) return std::nullopt;
        return result;
    };
    const auto first_plain=first_eval(false), first_other=first_eval(true);
    CHECK(first_plain && first_other && first_plain->source.base.committed==0 &&
          first_plain->source.frontier.committed==3 && first_plain->request.query==1 &&
          first_plain->bound.max_value_error>.9 &&
          first_plain->bound.tv==first_other->bound.tv &&
          first_plain->bound.attention_error==first_other->bound.attention_error &&
          first_plain->bound.max_value_error==first_other->bound.max_value_error);
    std::cout << "one full-width capture-bound anchor coordinate; exact support and RoPE once\n";
}
