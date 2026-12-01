#include "../private/stage3_sparse_handoff_host.hpp"
#include <iostream>
#include <cstring>
namespace h=herd::bfla_v2::stage3::handoff_host;
using herd::bfla_v2::stage3::PreGate;
template<class F> void rejects(F f) { try { f(); } catch(const std::logic_error&) {return;} throw std::runtime_error("not rejected"); }
void check(bool x) { if (!x) throw std::runtime_error("handoff invariant"); }
int main() {
    int e=0,b=0,s=0,different=0;
    const h::Domain domain{&e,&b,&s,1,384,128,400,3};
    const auto fence=[&](const void* stream){return stream==&s;};
    PreGate original{};
    original.fill(17.f);
    original[0]=-0.0f;
    const auto untouched=original;
    PreGate tentative{};
    tentative.fill(4.f);
    unsigned calls=0;
    const auto gate=[&](PreGate& t){++calls; t[3]+=1.f; check(t.data()!=original.data());};
    h::Scope happy(domain,original);
    const auto ticket=happy.observe(domain,fence);
    const auto good=happy.stage_candidate(ticket,domain,h::native_heads(),tentative);
    auto out=happy.finish(ticket,good,gate);
    check(out.path==h::Path::hypothetical && out.gated[3]==5 && happy.gate_calls()==1);
    rejects([&]{happy.finish(ticket,good,gate);});
    for (auto fault:{0,1,2,3,4,5}) {
        h::Scope scope(domain,original);
        const auto obs=scope.observe(domain,fence);
        auto producer=domain;
        auto heads=h::native_heads();
        auto payload=tentative;
        if (fault==0) producer.query++;
        if (fault==1) heads[8]=0;
        if (fault==2) payload.back()=std::numeric_limits<float>::quiet_NaN();
        if (fault==3) producer.revision++;
        if (fault==4) producer.stream=&different;
        // fault 5 has same public metadata but foreign scope identity.
        const auto c=fault==5 ? good : scope.stage_candidate(obs,producer,heads,payload);
        out=scope.finish(obs,c,[&](auto& t){
            check(!std::memcmp(t.data(),untouched.data(),sizeof(untouched)));
            gate(t);
        });
        check(out.path==h::Path::original && out.gated[3]==18 && scope.gate_calls()==1);
    }
    h::Scope early(domain,original);
    auto wrong=domain; wrong.stream=&different;
    rejects([&]{early.observe(wrong,fence);});
    rejects([&]{early.observe(domain,fence);});
    check(!early.gate_calls());
    h::Scope rejected_fence(domain,original);
    rejects([&]{rejected_fence.observe(domain,[](const void*){return false;});});
    check(!rejected_fence.gate_calls());
    h::Scope stale(domain,original);
    (void)stale.observe(domain,fence);
    rejects([&]{stale.finish(ticket,good,gate);});
    check(!stale.gate_calls());
    for (auto issue:{0,1,2}) {
        h::Scope late(domain,original);
        const auto obs=late.observe(domain,fence);
        const auto fresh=late.stage_candidate(obs,domain,h::native_heads(),tentative);
        rejects([&]{ late.finish(obs,fresh,[&](auto& t){
            t[0]=3;
            if (issue==0) throw std::logic_error("late failure");
            if (issue==1) t[1]=std::numeric_limits<float>::infinity();
            if (issue==2) late.finish(obs,good,gate);
        }); });
        rejects([&]{late.finish(obs,good,gate);});
        check(late.gate_calls()==1 && original==untouched);
    }
    check(calls==7 && !std::memcmp(original.data(),untouched.data(),sizeof(original)));
    std::cout<<"BFLA_SPARSE_HOST_HANDOFF_PASS\n";
}
