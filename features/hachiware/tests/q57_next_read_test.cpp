#include "../private/q57_same_support.hpp"
#include <cstdlib>
#include <iostream>

namespace h=herd::hachiware;
namespace s=h::sage;
namespace k=herd::kv;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; std::abort(); } } while (false)

namespace {
constexpr k::SeqKey sequence{1,2,0};
constexpr s::Profile profile{40,10,16,2,256,true,true,false,false,false,false};
constexpr auto capacity=58;
void capture(s::CaptureBridge& bridge,const k::Lease& lease,std::uint32_t layer) {
    const auto cells=lease.reserved.count*s::kv_width;
    std::vector<float> pre(cells),post(cells),v(cells);
    std::vector<float> q(lease.reserved.count*s::query_width);
    for (std::size_t i=0;i<lease.reserved.count;++i) {
        const auto pos=lease.reserved.first+i, base=i*s::kv_width;
        pre[base+s::channels]=float(pos+1);
        post[base+s::channels]=float(120+pos);
        v[base+s::kv_width-1]=float(1000+pos);
        q[i*s::query_width+9*s::channels+1]=float(500+pos); // Orthogonal to every K here.
        if (pos==57) v[base+s::channels+11]=9.f; // Only self contributes at channel 11.
    }
    CHECK(bridge.capture(lease,{layer,lease.reserved.first,lease.reserved.count,
        {pre.data(),pre.size()},{v.data(),v.size()},{post.data(),post.size()},
        layer==39 ? s::HostRows{q.data(),q.size()}:s::HostRows{},true})==k::Status::ok);
}
}

int main() {
    s::CaptureBridge bridge(profile,sequence,7,capacity,capacity*s::floats_per_token*sizeof(float),39,true);
    s::CaptureBridge foreign(profile,sequence,7,capacity,capacity*s::floats_per_token*sizeof(float),39,true);
    k::Lease first{},other{};
    s::PublicationTicket ticket{},foreign_ticket{};
    const auto qualify=[&](s::CaptureBridge& b,k::Lease& l,s::PublicationTicket& t) {
        CHECK(b.reserve(b.epoch(),57,l)==k::Status::ok);
        CHECK(b.reserve_publication(l,57,t)==k::Status::ok);
        for (std::uint32_t layer=3;layer<40;layer+=4) capture(b,l,layer);
        constexpr s::OrderedEvent event{0,1,1};
        CHECK(b.record_publication(t,event)==k::Status::ok);
        CHECK(b.observe_publication(t,event,s::EventObservation::completed)==k::Status::ok);
        CHECK(b.commit(l,57,57)==k::Status::ok);
    };
    qualify(bridge,first,ticket);
    qualify(foreign,other,foreign_ticket);
    k::Digest model{},rope{};
    model[0]=1; rope[0]=2;
    const std::vector<h::TokenId> ids{49,50,51,52,53,54,55,56};
    const s::FactorSource src{sequence,ticket.frontier,{39,1},256,
        s::FactorDomain::normalized_pre_rope_key,s::FactorDomain::original_value,
        {model,rope,64,0.5f,true,false,false,false,false},ids};
    s::RetainedPositions selected;
    for(auto& per_head:selected) per_head=ids;
    const auto bank=s::FactorizedHeadBank::publish(bridge,ticket,{},selected,src,1,1);
    CHECK(bank);
    const auto original_factor_read=bank->acquire(bridge,sequence,56);
    CHECK(original_factor_read && original_factor_read->factor_source() &&
          original_factor_read->factor_source()->row_ids==ids &&
          original_factor_read->factor_source()->epoch==ticket.frontier);
    const auto* immutable=original_factor_read->factor_pair();
    CHECK(immutable);
    const auto doubles=immutable->keys.a.elements.size()+immutable->keys.b.elements.size()+
                       immutable->values.a.elements.size()+immutable->values.b.elements.size();
    CHECK(doubles*sizeof(double)==4224 && doubles<2*8*256);
    k::Lease next{},next_foreign{};
    CHECK(bridge.reserve(bridge.epoch(),1,next)==k::Status::ok);
    CHECK(foreign.reserve(foreign.epoch(),1,next_foreign)==k::Status::ok);
    CHECK(!s::Q57NextRead::prepare(bridge,*bank,next)); // original store/copy not ready
    capture(bridge,next,39);
    capture(foreign,next_foreign,39);
    CHECK(!s::Q57NextRead::prepare(foreign,*bank,next_foreign)); // same metadata, foreign owner
    auto bad=next;
    ++bad.id;
    CHECK(!s::Q57NextRead::prepare(bridge,*bank,bad));
    bad=next;
    bad.reserved.count=2; // matching ID alone is not authority for self
    CHECK(!s::Q57NextRead::prepare(bridge,*bank,bad));
    const auto good=s::Q57NextRead::prepare(bridge,*bank,next);
    CHECK(good && good->committed_rows().positions==ids && good->self_k()[0]==177.f &&
          good->self_v()[255]==1057.f && good->post_rope_query()[1]==557.f);
    CHECK(good->pending_lease().id==next.id && bridge.epoch().committed==57 &&
          good->still_current(bridge,*bank));
    const auto pair=s::compare_q57_same_support(bridge,*bank,*good);
    CHECK(pair); // Uniform nine-term weights; excluding/duplicating self cannot give 1.
    CHECK(std::abs(pair->exact_retained_with_self[11]-1.L)<1e-15L);
    CHECK(std::abs(pair->factorized_retained_with_self[11]-1.L)<1e-15L);
    CHECK(std::abs(pair->exact_retained_with_self[255]-1053.L)<1e-12L);
    const auto direct=good->contract_retained(bridge,*bank);
    CHECK(direct);
    for(unsigned c=0;c<s::channels;++c)
        CHECK(std::abs((*direct)[c]-pair->factorized_retained_with_self[c])<1e-12L);
    const auto same_factor_read=bank->acquire(bridge,sequence,56);
    CHECK(same_factor_read && same_factor_read->factor_pair()==immutable);
    s::KvRow pending{};
    CHECK(bridge.read(39,57,pending)==k::Status::invalid); // No general pending exposure.
    CHECK(bridge.discard(next,false)==k::Status::ok);
    CHECK(!s::Q57NextRead::prepare(bridge,*bank,next));
    CHECK(!good->still_current(bridge,*bank));
    CHECK(!s::compare_q57_same_support(bridge,*bank,*good));
    CHECK(!good->contract_retained(bridge,*bank));
    std::cout << "HACHI_Q57_RETAINED_FACTORS_MICRO_PASS rows=9 payload=4224\n";
}
