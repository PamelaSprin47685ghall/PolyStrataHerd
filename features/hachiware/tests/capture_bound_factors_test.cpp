#include "../private/capture_bound_factors.hpp"

#include <iostream>
#include <limits>

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)
namespace s=herd::hachiware::sage;
namespace k=herd::kv;

int main() {
    using k::Status;
    constexpr k::SeqKey seq{1,2,0};
    s::CaptureBridge bridge({40,10,16,2,256,true,true,false,false,false,false},
        seq,8,5,5*s::floats_per_token*sizeof(float),39,true);
    k::Lease lease{};
    s::PublicationTicket ticket{};
    CHECK(bridge.reserve(bridge.epoch(),4,lease)==Status::ok);
    CHECK(bridge.reserve_publication(lease,3,ticket)==Status::ok);
    for (std::uint32_t layer=3;layer<40;layer+=4) {
        std::vector<float> pre(4*s::kv_width),v(pre.size()),post(pre.size(),33.f),anchor(4*s::query_width);
        for (unsigned pos=0;pos<4;++pos)
            for (unsigned head=0;head<s::kv_heads;++head) {
                const auto row=pos*s::kv_width+head*s::channels;
                pre[row]=float(pos+1);
                v[row]=float(pos==3 ? 99 : 5+pos);
                if(head==1) { pre[row]*=2.f; v[row]*=2.f; }
                v[row+s::channels-1]=3.f*v[row]; // Distinct evidence outside the old 64-channel slice.
            }
        CHECK(bridge.capture(lease,{layer,0,4,{pre.data(),pre.size()},{v.data(),v.size()},
                    {post.data(),post.size()},layer==39?s::HostRows{anchor.data(),anchor.size()}:s::HostRows{},true})==Status::ok);
    }
    const s::OrderedEvent event{0,1,1};
    CHECK(bridge.record_publication(ticket,event)==Status::ok);
    const auto kd=s::FactorDomain::normalized_pre_rope_key, vd=s::FactorDomain::original_value;
    k::Digest model{}, rope{}; model[0]=1; rope[0]=2;
    const s::FactorSource request{seq,ticket.frontier,{3,1},64,kd,vd,
                                   {model,rope,64,0.1f,true,false,false,false,false},{1,2}};
    CHECK(!s::CaptureBoundFactors::build(bridge,ticket,request,1,1)); // Pending source.
    CHECK(bridge.commit(lease,3,3)==Status::ok);
    CHECK(!s::CaptureBoundFactors::build(bridge,ticket,request,1,1)); // Uncompleted source.
    CHECK(bridge.observe_publication(ticket,event,s::EventObservation::completed)==Status::ok);
    auto bad=request;
    bad.row_ids={1,3}; // Finite physically captured but rejected suffix.
    CHECK(!s::CaptureBoundFactors::build(bridge,ticket,bad,1,1));
    bad=request; bad.key_domain=s::FactorDomain::native_post_rope_key;
    CHECK(!s::CaptureBoundFactors::build(bridge,ticket,bad,1,1));
    bad=request; bad.value_domain=kd;
    CHECK(!s::CaptureBoundFactors::build(bridge,ticket,bad,1,1));
    bad=request; bad.channels_covered=128;
    CHECK(!s::CaptureBoundFactors::build(bridge,ticket,bad,1,1)); // No generic widening of the CPU factorizer.
    bad=request; bad.channels_covered=32;
    CHECK(!s::CaptureBoundFactors::build(bridge,ticket,bad,1,1)); // Must cover both RoPE components.
    bad=request; bad.rope.yarn=true;
    CHECK(!s::CaptureBoundFactors::build(bridge,ticket,bad,1,1));
    auto factors=s::CaptureBoundFactors::build(bridge,ticket,request,1,1);
    CHECK(factors);
    const auto got=factors->materialize(bridge,ticket,request,2,{2});
    CHECK(got && got->head==request.head && got->channels==64 && got->positions==std::vector<herd::hachiware::TokenId>{2});
    // The declared layer/head is bound, K starts from pre-RoPE and V is not rotated.
    CHECK(std::abs(got->keys[0]-6.*std::cos(2.))<1e-12);
    CHECK(std::abs(got->keys[32]-6.*std::sin(2.))<1e-12);
    CHECK(std::abs(got->values[0]-14.)<1e-12 && got->values[32]==0.);
    CHECK(!factors->materialize(bridge,ticket,request,1,{2})); // committed but future to query
    // Selecting only the earlier row does not remove later-row influence
    // from the low-rank basis fitted jointly on absolute rows 1 and 2.
    CHECK(!factors->materialize(bridge,ticket,request,1,{1}));
    CHECK(!factors->materialize(bridge,ticket,request,2,{0})); // accepted but never factorized
    CHECK(!factors->materialize(bridge,ticket,request,2,{2,1}));
    CHECK(!factors->materialize(bridge,ticket,request,2,{2,2}));
    auto full=request;
    full.channels_covered=256;
    full.rope.dimensions=256;
    auto wide=s::CaptureBoundFactors::build(bridge,ticket,full,1,1);
    CHECK(wide);
    const auto got_full=wide->materialize(bridge,ticket,full,2,{2});
    CHECK(got_full && got_full->channels==256 && got_full->positions==got->positions);
    CHECK(std::abs(got_full->keys[0]-6.*std::cos(2.))<1e-12);
    CHECK(std::abs(got_full->keys[128]-6.*std::sin(2.))<1e-12);
    CHECK(std::abs(got_full->values[0]-14.)<1e-12);
    CHECK(std::abs(got_full->values[255]-42.)<1e-12);
    CHECK(!wide->materialize(bridge,ticket,full,1,{1})); // Fitting on future is refused at full width.
    CHECK(!wide->materialize(bridge,ticket,request,2,{2})); // Shape/rotary identity still bound.
    CHECK(!s::CaptureBoundFactors::build(bridge,ticket,full,2,1)); // Requested K rank is zero-energy.
    CHECK(!s::CaptureBoundFactors::build(bridge,ticket,full,1,2)); // Requested V rank is zero-energy.
    // Same shape and finite values cannot make a different identity acceptable.
    for(unsigned i=0;i<11;++i) {
        bad=request;
        switch(i) {
        case 0: ++bad.sequence.sequence_generation; break;
        case 1: ++bad.epoch.layout_generation; break;
        case 2: ++bad.epoch.revision; break;
        case 3: bad.head.kv_head=0; break;
        case 4: bad.head.layer=7; break;
        case 5: bad.rope.model[0]=3; break;
        case 6: bad.rope.policy[0]=4; break;
        case 7: bad.row_ids={0,2}; break;
        case 8: bad.key_domain=s::FactorDomain::native_post_rope_key; break;
        case 9: bad.rope.theta_scale=0.2f; break;
        case 10: bad.channels_covered=32; break;
        }
        CHECK(!factors->materialize(bridge,ticket,bad,2,{2}));
    }
    auto stale=ticket; ++stale.serial;
    CHECK(!factors->materialize(bridge,stale,request,2,{2}));
    CHECK(bridge.reserve(bridge.epoch(),1,lease)==Status::ok);
    CHECK(!factors->materialize(bridge,ticket,request,2,{2})); // superseded at same committed end
    CHECK(!wide->materialize(bridge,ticket,full,2,{2}));
    CHECK(bridge.discard(lease,false)==Status::ok);
}
