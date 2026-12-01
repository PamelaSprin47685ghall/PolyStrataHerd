#include "bfla_v2/sparse_stage3_diagnostic.hpp"
#include <iostream>

namespace s=herd::bfla_v2::stage3;
namespace d=herd::bfla_v2::sparse_diagnostic;
using herd::bfla_v2::stage1::Phase;
using herd::bfla_v2::stage1::Shadow;
void check(bool p,const char* msg) { if (!p) throw std::runtime_error(msg); }
template<class F> void reject(F f) {
    try { f(); } catch(const std::logic_error&) { return; }
    throw std::runtime_error("expected fail-closed diagnostic");
}

struct Fixture {
    int engine=0, stream=0, wrong=0, block=0, pos=0;
    unsigned stores=0,captures=0;
    const d::Policy policy{128,8,256,2,64,1,128,1,{3,4},1,{}};
    d::Session session{&engine,&stream,600,1,policy};
    std::optional<d::Session::Ticket> retained;
    s::Query q{};
    std::vector<std::int8_t> k,v;
    std::vector<std::uint16_t> ks,vs;
    Fixture() {
        for (std::size_t i=0;i<q.size();++i) q[i]=float(int(i*5%33)-16)/64;
    }
    void fill(int ready) {
        k.resize(ready*s::code_stride);v.resize(k.size());
        ks.assign(ready*s::scale_stride,0x3400);vs.assign(ks.size(),0x3800);
        for (int row=0;row<ready;++row)
            for (std::size_t h=0;h<s::kv_heads;++h)
                for (std::size_t j=0;j<s::width;++j) {
                    const auto at=row*s::code_stride+h*s::width+j;
                    k[at]=static_cast<std::int8_t>(int((row*19+h*11+j)%17)-8);
                    v[at]=static_cast<std::int8_t>((h?-1:1)*int(1+(row*5+j)%23));
                }
    }
    d::Frame frame(int layer,int rows,int sample) {
        return {&engine,&block,&stream,layer,static_cast<s::Index>(pos),static_cast<s::Index>(rows),
                static_cast<s::Index>(sample),d::Source::native_q8_bytes_cpu_copy,q,
                {{k.data(),ks.data(),k.size(),ks.size()},{v.data(),vs.data(),v.size(),vs.size()},
                 static_cast<s::Index>(pos+rows)}};
    }
    template<class F> void advance(Phase phase,int n,F observer) {
        session.eval(&engine,phase,pos,n,[&]{
            for (int il=3;il<=39;il+=4)
                session.attend(&engine,&block,il,pos,n,[&] {
                    session.store(&engine,&block,pos,n,[&]{ ++stores; },
                        [&](float* x,std::size_t len) {
                            ++captures;
                            for (std::size_t j=0;j<len;++j)
                                x[j]=static_cast<float>(int((pos+j/Shadow::key_width+j+il)%67)-33);
                        },
                        [&](const auto& t){ observer(il,t); });
                });
            pos+=n;
        },[&]{ return pos; });
    }
};
int main() try {
    Fixture f;
    const auto nothing=[](int,const auto&) {};
    f.advance(Phase::prompt,128,nothing);
    f.advance(Phase::prompt,128,nothing);
    f.advance(Phase::prompt,94,nothing);
    f.fill(430);
    bool witnessed=false;
    f.advance(Phase::prompt,80,[&](int il,const auto& t) {
        if (il!=3) return;
        witnessed=true;
        f.retained=t;
        const auto frame=f.frame(il,80,400);
        const auto base=f.session.inspect(t,frame);
        check(base.causal_exclusive==401 && base.copied_exclusive==430 && base.query==400 &&
              base.protected_start==544 && base.selected.size()==3,"absolute live causal/ready geometry");
        check(base.selected.front()==d::Occupancy{0,0,128} &&
              base.selected.back()==d::Occupancy{3,384,401},"sink/current occupancy");
        check(base.full[0]>0 && base.full[8*s::width]<0 && base.kept[0]>0 &&
              base.kept[8*s::width]<0,"both exact physical KV heads");
        for (auto m:base.omitted) check(m>0 && m<1,"compressed support has nonzero omitted mass");
        check(base.max_identity_residual<1e-12L && base.max_coordinate_bound_excess<1e-12L,
              "independent approximate arithmetic diagnostics");

        const std::vector<d::Occupancy> dense{{0,0,128},{1,128,256},{2,256,384},{3,384,401}};
        s::PreGate dense_result{};
        (void)s::evaluate_full(frame.copied_q8,f.q,400,128,dense,dense_result);
        check(s::compare_pre_gate(base.full,dense_result).max_abs<1e-5,"same packed-Q8 dense oracle agrees");
        const auto prior=f.session.inspect(t,f.frame(il,80,383));
        check(prior.selected.back()==d::Occupancy{2,256,384},"same completed block is current at query 383");

        for (int at=401;at<430;++at) {
            f.k[at*s::code_stride]=-128;
            f.vs[at*s::scale_stride+8]=0x7e00;
        }
        const auto changed=f.session.inspect(t,frame);
        check(changed.selected==base.selected && changed.full==base.full && changed.kept==base.kept &&
              changed.omitted==base.omitted,"future poisoned raw K/V cannot change sample");
        reject([&]{ (void)f.session.inspect(t,f.frame(il,80,401)); }); // same byte poison is now visible

        const auto wrong=[&](auto change) {
            auto bad=frame;
            change(bad);
            reject([&]{ (void)f.session.inspect(t,bad); });
        };
        wrong([&](auto& bad){ bad.stream=&f.wrong; });
        wrong([&](auto& bad){ bad.block=&f.wrong; });
        wrong([](auto& bad){ bad.layer=7; });
        wrong([](auto& bad){ bad.first=351; });
        wrong([](auto& bad){ bad.copied_q8.ready_exclusive=429; });
        wrong([](auto& bad){ ++bad.copied_q8.key.code_count; });
        wrong([](auto& bad){ bad.source=d::Source::unsupported; });
    });
    check(witnessed && f.retained.has_value(),"explicit same-call bridge did not run");
    auto stale=f.frame(3,80,400);
    stale.first=350;
    stale.copied_q8.ready_exclusive=430;
    reject([&]{ (void)f.session.inspect(*f.retained,stale); });

    const std::vector<std::vector<d::Occupancy>> malformed{
        {{0,0,128},{1,128,256},{2,256,384}}, // missing current
        {{1,128,256},{2,256,384},{3,384,401}}, // missing sink
        {{0,0,128},{0,0,128},{3,384,401}}, // duplicate
        {{1,128,256},{0,0,128},{3,384,401}}, // reordered
        {{0,0,127},{1,128,256},{3,384,401}}, // gapped block
        {{0,0,128},{1,128,256},{3,384,402}}, // future in last block
        {{0,0,128},{1,128,256},{4,512,513}}, // future block
        {{0,0,128},{3,384,401}}, // wrong exact quota
    };
    for (const auto& x:malformed) reject([&]{ (void)d::check_support(f.policy,400,430,x); });
    auto require_local=f.policy;
    require_local.local_windows=2;
    reject([&]{ (void)d::check_support(require_local,400,430,{{0,0,128},{1,128,256},{3,384,401}}); });

    f.fill(550);
    f.advance(Phase::prompt,120,[&](int il,const auto& t) {
        if (il==3) reject([&]{ (void)f.session.inspect(t,f.frame(il,120,520)); });
    });
    f.advance(Phase::prompt,50,nothing);
    const unsigned before=f.captures;
    f.advance(Phase::forced,1,[&](int,const auto&){ throw std::runtime_error("leased forced decode"); });
    check(f.captures==before && f.stores==70,"original store, no forced capture/route");
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
