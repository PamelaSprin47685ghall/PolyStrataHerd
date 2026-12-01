#include "stage3_pregate_boundary.hpp"
#include <iostream>

namespace s=herd::bfla_v2::stage3;
namespace b=s::pregate;
void check(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void reject(F&& fn) {
    try { fn(); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("expected logic_error");
}
struct Fixture {
    int engine=1, block=2, stream=3, wrong=4;
    unsigned n, begin=3;
    std::vector<float> q,g,out;
    std::vector<std::int8_t> code;
    std::vector<std::uint16_t> scales;
    unsigned stores=0,gates=0,witnessed=0;
    explicit Fixture(unsigned rows):n(rows),q(n*s::q_heads*s::width,1.f),g(2*q.size(),0.f),
        out(q.size(),-1.f),code((begin+n)*s::code_stride),scales((begin+n)*s::scale_stride) {}
    b::Call call() {
        const s::Plane p{code.data(),scales.data(),code.size(),scales.size()};
        return {&engine,&block,&stream,3,begin,n,begin+n/2,q.data(),g.data(),out.data(),{p,p,begin+n}};
    }
    b::Gate gate() {
        return {out.data(),g.data()+s::width,static_cast<int>(s::width),
                static_cast<int>(n*s::q_heads),static_cast<int>(2*s::width),false,&stream};
    }
    void store(b::Scope& scope) {
        scope.store(&engine,&block,begin,n,[&]{ ++stores; });
    }
};
int main() try {
    const auto no_witness=[](const b::Packet&) {};
    for (unsigned n:{1,31,32,128}) {
        Fixture f(n);
        const auto plan=f.call();
        b::Scope scope(plan);
        f.store(scope);
        const auto offset=(plan.sample-plan.begin)*s::q_heads*s::width;
        // Stand-in for native reader completion, before anyone mutates it.
        f.out[offset]=3.5f;
        scope.gate(f.gate(),[&](const b::Packet& p) {
            ++f.witnessed;
            check(f.stores==1 && f.gates==0 && p.native_pre_gate==f.out.data()+offset &&
                  p.native_pre_gate[0]==3.5f,"observe native output before the gate");
            check(p.query==f.q.data()+offset && p.stream==&f.stream &&
                  p.route==(n>=32?b::Route::staged_q8_f16_work:b::Route::short_q8),"query row and route");
            check(p.read_only_q8.ready_exclusive==plan.sample+1 &&
                  p.read_only_q8.key.code_count==(plan.sample+1)*s::code_stride &&
                  p.read_only_q8.value.scale_count==(plan.sample+1)*s::scale_stride &&
                  p.read_only_q8.key.codes==f.code.data(),"same native bytes, exact causal horizon");
        },[&] {
            check(f.witnessed==1,"gate ran before witness");
            ++f.gates;
            f.out[offset]=-2.f;
        });
        scope.finish();
        reject([&]{ scope.gate(f.gate(),no_witness,[&]{++f.gates;}); });
        check(f.gates==1 && f.out[offset]==-2.f,"one original gate only");
    }
    for (unsigned err=0;err<9;++err) {
        Fixture f(32);
        b::Scope scope(f.call());
        if (err) f.store(scope);
        auto g=f.gate();
        switch (err) {
        case 0: break;
        case 1: ++g.output; break;
        case 2: ++g.gate; break;
        case 3: --g.width; break;
        case 4: --g.rows; break;
        case 5: --g.stride; break;
        case 6: g.one_gate=true; break;
        case 7: g.stream=&f.wrong; break;
        case 8: reject([&]{ f.store(scope); }); break;
        }
        reject([&] { scope.gate(g,[&](const auto&){++f.witnessed;},[&]{++f.gates;}); });
        reject([&] { scope.finish(); });
        check(f.witnessed==0 && f.gates==0 && f.stores<=1,"wrong boundary cannot forward");
    }
    Fixture mismatch(1);
    b::Scope bad(mismatch.call());
    reject([&]{ bad.store(&mismatch.wrong,&mismatch.block,mismatch.begin,1,[&]{++mismatch.stores;}); });
    check(mismatch.stores==0,"wrong engine cannot invoke store");

    Fixture abort(1);
    b::Scope failed(abort.call());
    abort.store(failed);
    reject([&] { failed.gate(abort.gate(),[](const auto&){ throw std::logic_error("capture"); },
                              [&]{++abort.gates;}); });
    reject([&] { failed.finish(); });
    check(abort.gates==0,"capture failure aborts instead of falsely qualifying output");
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
