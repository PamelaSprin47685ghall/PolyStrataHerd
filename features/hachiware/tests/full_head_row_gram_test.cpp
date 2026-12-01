#include "../private/full_head_row_gram.hpp"
#include "hachiware/publication_event_slot.hpp"

#include <iostream>

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; return 1; } } while (false)
namespace s = herd::hachiware::sage;
namespace k = herd::kv;
namespace g = s::row_gram;

bool numeric() {
    g::Matrix x{};
    g::Fit fit;
    x[0]=1; x[g::width+1]=1; x[2*g::width+2]=2;
    if (g::detail::solve(x,3,2,fit)!=g::Result::ambiguous_gap ||
        g::detail::solve(x,3,3,fit)!=g::Result::ok) return false;
    if(g::detail::solve({},3,1,fit)!=g::Result::zero_rank ||
       g::detail::solve(x,3,0,fit)!=g::Result::zero_rank ||
       g::detail::solve(x,9,1,fit)!=g::Result::invalid_source) return false;
    for(std::size_t i=0;i<8;++i) for(std::size_t j=0;j<g::width;++j)
        x[i*g::width+j]=double((i*19+j*(i+3))%29)-14;
    if (g::detail::solve(x,8,8,fit)!=g::Result::ok ||
        fit.residual>1e-10 || fit.orthogonality>1e-13) return false;
    for(std::size_t i=0;i<8;++i) for(std::size_t j=0;j<g::width;++j) {
        double y=0;
        for(std::size_t k=0;k<8;++k)
            y+=fit.u[i*g::max_rows+k]*fit.thin[k*g::width+j];
        if(std::abs(y-x[i*g::width+j])>2e-12) return false;
    }
    x[0]=std::numeric_limits<double>::infinity();
    return g::detail::solve(x,8,1,fit)==g::Result::invalid_source;
}

struct FakeEvent {
    bool record_system_scope(unsigned,std::uintptr_t) noexcept { return true; }
    s::EventObservation state=s::EventObservation::not_ready;
    s::EventObservation query() noexcept { return state; }
};

int main() {
    using k::Status;
    CHECK(numeric());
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

    const auto current=b.acquire_bank();
    const auto key=g::Domain::normalized_pre_rope_k;
    const auto fit=[&](auto bank,herd::hachiware::HeadId head,herd::hachiware::TokenId query,std::size_t rank,g::Domain domain) {
        return g::fit_exact_active_head(b,bank,head,query,rank,domain);
    };
    const auto kfit=fit(current,{39,1},2,1,key);
    const auto vfit=fit(current,{39,1},2,1,g::Domain::original_v);
    CHECK(kfit.first==g::Result::ok && kfit.second);
    CHECK(vfit.first==g::Result::ok && vfit.second);
    CHECK(kfit.second->snapshot==current && kfit.second->rows==std::vector<herd::hachiware::TokenId>({1,2}));
    CHECK(kfit.second->epoch==b.epoch() && kfit.second->domain==key);
    for(std::size_t i=0;i<2;++i) for(std::size_t j=0;j<g::width;++j) {
        const auto kval=kfit.second->fit.u[i*g::max_rows]*kfit.second->fit.thin[j];
        const auto vval=vfit.second->fit.u[i*g::max_rows]*vfit.second->fit.thin[j];
        const double base=1000.*double(i+1)+391.;
        CHECK(std::abs(kval-(base+100.))<1e-11 && std::abs(vval+base)<1e-11);
    }
    CHECK(fit(current,{39,1},2,2,key).first==g::Result::zero_rank);
    CHECK(fit(current,{39,1},1,1,key).first==g::Result::invalid_source); // future fitted row
    CHECK(fit(old,{39,1},2,1,key).first==g::Result::invalid_source);
    const auto lookalike=std::make_shared<herd::hachiware::ActiveBank>(*current);
    CHECK(fit(lookalike,{39,1},2,1,key).first==g::Result::invalid_source);
    // A geometrically valid, current but wrong raw bank cannot certify the head.
    CHECK(b.reserve(b.epoch(),1,l)==Status::ok);
    CHECK(b.reserve_publication(l,1,t)==Status::ok);
    CHECK(capture() && slot.record(b,t,0,20)==Status::ok);
    CHECK(slot.observe(b,t)==Status::ok && b.commit(l,1,4)==Status::ok);
    CHECK(fit(current,{39,1},2,1,key).first==g::Result::invalid_source);
    auto wrong=s::exact_bank_from_capture(b,t,selected);
    CHECK(wrong);
    wrong->heads.back().values.back()+=1;
    CHECK(b.publish(t,current,std::move(*wrong)));
    CHECK(fit(b.acquire_bank(),{39,1},2,1,key).first==g::Result::invalid_source);
    CHECK(slot.observe(b,t)==Status::stale && slot.retire(t,true)==Status::ok);
    std::cout << "full-head D256 n1..8 CPU, fixed arithmetic arrays bytes="
              << sizeof(g::Matrix)+3*sizeof(g::Square)+sizeof(g::Fit)+g::max_rows*sizeof(std::size_t)
              << " (excluding output object, native row, call frames and library)\n";
}
