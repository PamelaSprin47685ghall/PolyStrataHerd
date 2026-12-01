#include "bfla_v2/omitted_mass_box.hpp"
#include <iostream>
namespace b=herd::bfla_v2;
namespace s=b::stage3;
namespace o=b::omission_box;
void check(bool x) {if(!x) throw std::runtime_error("box diagnostic invariant");}
template<class F> void rejects(F f) {
    try {f();} catch(const std::invalid_argument&) {return;}
    throw std::runtime_error("expected rejection");
}
int main() {
    constexpr s::Index qpos=400,n=402;
    int engine=0,block=0,stream=0;
    std::vector<std::int8_t> kc(n*s::code_stride),vc(kc.size(),1);
    std::vector<std::uint16_t> ks(n*s::scale_stride,0x3c00),vs(ks);
    for (auto i=128u;i<256;++i) {
        kc[i*s::code_stride]=(i%2)?4:0;
        kc[i*s::code_stride+1]=(i%2)?4:0;
        kc[i*s::code_stride+s::width]=(i%2)?2:-1;
        kc[i*s::code_stride+s::width+1]=(i%2)?-3:1;
    }
    ks[(qpos+1)*s::scale_stride]=0x7e00; // future in live domain, never read
    const s::Plane key{kc.data(),ks.data(),kc.size(),ks.size()},value{vc.data(),vs.data(),vc.size(),vs.size()};
    const o::Domain live{&engine,&block,&stream,2,3,384,18};
    const o::KeySource src{live,key,n};
    b::stage2::Policy p{128,8,256,2,64,1,128,1,{3,4},1,{}};
    std::vector<b::stage2::Occupancy> spans{{0,0,128},{2,256,384},{3,384,401}};
    s::Query q{};
    for (auto h:{0u,8u}) { q[h*s::width]=1; q[h*s::width+1]=-1; }
    o::Request r{live,qpos,0,0,q,p,spans,1.L/16,o::Scores::pure_decoded_dot};
    const auto support=b::sparse_diagnostic::check_support(p,qpos,n,spans);
    for (auto h:{0u,8u}) {
        r.query_head=h; r.kv_head=h/8;
        const auto box=o::estimate(src,r);
        check(box.omitted==128 && box.dropped==std::vector<b::stage2::Occupancy>{{1,128,256}});
        std::vector<double> scores(n,std::numeric_limits<double>::quiet_NaN());
        for (s::Index i=0;i<=qpos;++i) scores[i]=(s::sample(key,i,h/8,0)-s::sample(key,i,h/8,1))/16.;
        const auto exact=b::approx::diagnose({key,value,n},{qpos,h,h/8,scores,support.keep,support.mandatory});
        check(box.floating_upper && *box.floating_upper>exact.omitted_mass+1.e-3L);
    }
    r.kv_head=0; rejects([&]{o::estimate(src,r);}); r.query_head=0;
    --r.live.generation; rejects([&]{o::estimate(src,r);}); r.live=live;
    r.live.layer=7; rejects([&]{o::estimate(src,r);}); r.live=live;
    r.scores=o::Scores::unsupported; rejects([&]{o::estimate(src,r);});r.scores=o::Scores::pure_decoded_dot;
    r.scale=-1; rejects([&]{o::estimate(src,r);});
    r.scale=0;
    check(std::abs(*o::estimate(src,r).floating_upper-128.L/401)<1.e-16L);
    r.scale=1.e10L; check(!o::estimate(src,r).floating_upper); // dominant box/underflow yields no report
    r.scale=1.L/16;
    ++spans.back().exclusive; rejects([&]{o::estimate(src,r);}); --spans.back().exclusive;
    r.query++; ++spans.back().exclusive; rejects([&]{o::estimate(src,r);});
    r.query--; --spans.back().exclusive;
    spans[1]=spans[0]; rejects([&]{o::estimate(src,r);});
    spans={{0,0,128},{1,128,256},{2,256,384}}; rejects([&]{o::estimate(src,r);}); // cannot omit partial current
    p.keep={1,1}; spans.push_back({3,384,401});
    check(o::estimate(src,r).floating_upper==0);
    std::cout<<"BFLA_OMISSION_BOX_PASS\n";
}
