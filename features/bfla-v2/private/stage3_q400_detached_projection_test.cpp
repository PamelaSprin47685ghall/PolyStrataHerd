#include "stage3_q400_detached_projection.hpp"
#include <cassert>

using namespace herd::bfla_v2::stage3;
using namespace q400_projection;
template<class Error, class F> void throws(F f) {
    try { f(); } catch (const Error&) { return; }
    assert(false);
}
int main() {
    int engine,block,stream,wo;
    const Domain d{&engine,&block,&stream,1,first,rows,query,layer};
    std::vector<float> stock(elements);
    float out=0;
    for (size_t i=0;i<elements;++i) stock[i]=float(i);
    const Projection lin{&engine,&wo,stock.data(),&out,128,nullptr,0};
    Candidate c{d,horizon,handoff_host::native_heads(),{}};
    c.gated.fill(-17);
    auto make_scope=[&]{ return Scope(d,&wo,stock.data(),&out); };
    int checks=0,calls=0;
    auto ready=[&](Domain x){assert(x==d); ++checks; return true;};
    auto verify=[&](Projection p, bool chosen){
        assert(p.engine==lin.engine && p.weight==lin.weight && p.output==lin.output &&
               p.n==lin.n && p.xq==nullptr && p.rows_per_x==0 &&
               (p.input!=lin.input)==chosen);
        for (size_t i=0;i<elements;++i) {
            assert(stock[i]==float(i));
            assert(p.input[i]==((chosen && i>=offset && i<offset+stride)?-17:float(i)));
        }
        ++calls;
    };
    {
        auto s=make_scope();
        assert(s.finish(d,lin,elements,&c,ready,[&](Projection p){
            assert(checks==1);
            throws<std::logic_error>([&]{s.finish(d,lin,elements,&c,ready,[](Projection){});});
            verify(p,true);
        })==Path::hypothetical);
        assert(checks==1 && calls==1);
    }
    for (int i=0;i<5;++i) {
        auto s=make_scope();
        Candidate invalid=c;
        if (i==1) ++invalid.domain.revision;
        if (i==2) ++invalid.causal_exclusive;
        if (i==3) ++invalid.heads[0];
        if (i==4) invalid.gated[100]=std::numeric_limits<float>::quiet_NaN();
        assert(s.finish(d,lin,elements,i?&invalid:nullptr,ready,[&](Projection p){verify(p,false);})==Path::original);
    }
    assert(checks==6 && calls==6);
    for (int i=0;i<8;++i) {
        auto s=make_scope();
        auto observed=d; auto call=lin;
        if (i==1) ++observed.revision;
        if (i==2) ++call.n;
        if (i==3) call.engine=&block;
        if (i==4) call.weight=&block;
        if (i==5) call.xq=&block;
        if (i==6) ++call.rows_per_x;
        throws<std::invalid_argument>([&]{s.finish(observed,call,elements-(i==7),&c,
            [&](Domain){assert(i==0); return false;},[](Projection){assert(false);});});
        throws<std::logic_error>([&]{s.finish(d,lin,elements,&c,ready,[](Projection){assert(false);});});
    }
    {
        auto s=make_scope();
        throws<std::runtime_error>([&]{s.finish(d,lin,elements,&c,ready,[&](Projection p){
            verify(p,true); throw std::runtime_error("WO failure");
        });});
        throws<std::logic_error>([&]{s.finish(d,lin,elements,nullptr,ready,[](Projection){assert(false);});});
        assert(calls==7);
    }
}
