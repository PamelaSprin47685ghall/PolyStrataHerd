#include "native_saw_q51_prepared_projection.hpp"

#include <cstdlib>
#include <iostream>
#include <memory>

using namespace herd::kv;
using namespace herd::kv::p1;
namespace g=herd::kv::long_g64;
using Gate=Q51PreparedProjection;
#define CHECK(x) do { if (!(x)) { std::cerr<<__LINE__<<": "<<#x<<'\n'; std::abort(); } } while (false)

namespace {
struct Fixture {
    int engine{},stream{},block{},wo{};
    NativeCaptureOwner owner{&engine,&stream,0};
    SeqKey seq{1,2,0};
    NativeSawCapture c{owner,seq,1};
    std::optional<g::Layout> layout;
    std::unique_ptr<std::byte[]> arena;
    std::array<float,Gate::input_cells> original{},candidate{},q{},host{};
    std::array<float,2*Gate::input_cells> gates{};
    std::array<float,1024> live{};
    std::array<float,19*NativeSawCapture::width> keys{},vals{};
    Fixture() {
        CHECK(g::Layout::make(g::Layout::min_rows,SIZE_MAX,layout)==Status::ok);
        arena.reset(new std::byte[layout->arena_bytes()]);
        for (unsigned at=0;at<51;) {
            const auto n=at ? 1u : 19u;
            reserve(at,n,true);
            CHECK(c.publish({owner,seq,at+n,true})==Status::ok);
            at+=n;
        }
    }
    void reserve(unsigned at,unsigned n,bool prepare) {
        CHECK(c.begin(at,n)==Status::ok);
        if (!prepare) return;
        const auto receipt=[](const NativeF32Capture&) noexcept {
            return NativeShadowEncodeReceipt{Status::ok,true};
        };
        for (int layer=3;layer<=39;layer+=4)
            CHECK(c.capture({owner,seq,layer,{at,n},keys.data(),vals.data(),
                NativeSawCapture::width,n*NativeSawCapture::width,n*NativeSawCapture::width},receipt)
                ==Status::ok);
    }
    Gate::Binding binding() const noexcept {
        auto alloc=[](const auto& a) {
            return Gate::Allocation{a.data(),std::size(a)*sizeof(a[0])};
        };
        return {owner,seq,c.ledger().epoch(),&block,&wo,alloc(original),alloc(candidate),
            alloc(q),alloc(gates),alloc(live),{arena.get(),layout->arena_bytes()}};
    }
    Gate::Call call() noexcept {
        return {owner,&block,&wo,original.data(),live.data(),39,51,1,nullptr,0};
    }
    Gate::Observed observed(std::uint64_t lease) const noexcept {
        Gate::Observed r{binding(),lease,Gate::Work::retired_ready,{},host};
        for (unsigned i=0;i<16;++i) r.heads[i]={i,i/8,256,52,true};
        return r;
    }
};

void matrix() {
    for (bool complete:{false,true}) for (bool fresh:{false,true}) {
        Fixture f;
        f.reserve(51,1,true);
        Gate g(f.c,*f.layout,f.binding());
        Gate::Geometry geometry{};
        std::uint64_t id=0;
        CHECK(g.collect(geometry,id)==Status::ok && id!=0);
        CHECK(g.claim_stage(f.binding(),id,geometry)==Status::ok);
        CHECK(g.claim_stage(f.binding(),id,geometry)==Status::invalid);
        CHECK(geometry[0][6].kv_head==0 && geometry[1][6].kv_head==1);
        CHECK(geometry[1][6].rows.first==48 && geometry[1][6].rows.count==4);
        auto r=f.observed(id);
        if (!complete) r.heads[15].cells=255;
        if (!fresh) {
            CHECK(f.c.cancel(true)==Status::ok);
            f.reserve(51,1,true);
        }
        auto unrelated=f.call(); unrelated.wo=nullptr;
        CHECK(g.select_and_start(unrelated,r).route==Gate::Choice::unrelated);
        auto selected=g.select_and_start(f.call(),r);
        CHECK(selected.route==(complete&&fresh ? Gate::Choice::candidate : Gate::Choice::native));
        CHECK(selected.input==(complete&&fresh ? f.candidate.data() : f.original.data()));
        if (complete&&fresh)
            CHECK(g.select_and_start(f.call(),r).route==Gate::Choice::terminal);
        CHECK(f.c.publish({f.owner,f.seq,52,true})==Status::ok);
        CHECK(g.finish({f.owner,f.seq,52,true},true)==!(complete&&fresh));
        CHECK(g.select_and_start(f.call(),r).route==Gate::Choice::terminal);
    }
}

void rejects() {
    Fixture f;
    Gate g(f.c,*f.layout,f.binding());
    Gate::Geometry geometry{};
    std::uint64_t id=9;
    f.reserve(51,2,true);
    CHECK(g.collect(geometry,id)==Status::stale && !id);
    CHECK(f.c.cancel(true)==Status::ok);
    f.reserve(51,1,false);
    CHECK(g.collect(geometry,id)==Status::unvalidated && !id);
    CHECK(f.c.cancel(true)==Status::ok);
    f.reserve(51,1,true);
    CHECK(g.collect(geometry,id)==Status::ok && id);
    CHECK(g.claim_stage(f.binding(),id,geometry)==Status::ok);
    auto r=f.observed(id);
    r.lease_id--;
    CHECK(g.select_and_start(f.call(),r).route==Gate::Choice::terminal);
    r=f.observed(id);
    CHECK(g.select_and_start(f.call(),r).route==Gate::Choice::terminal);
}

void endpoint_and_unknown() {
    for (bool drained:{false,true}) {
        Fixture f;
        f.reserve(51,1,true);
        Gate g(f.c,*f.layout,f.binding());
        Gate::Geometry geometry{};
        std::uint64_t id=0;
        CHECK(g.collect(geometry,id)==Status::ok);
        CHECK(g.claim_stage(f.binding(),id,geometry)==Status::ok);
        auto r=f.observed(id);
        if (!drained) r.work=Gate::Work::unknown;
        CHECK(g.select_and_start(f.call(),r).route==
              (drained ? Gate::Choice::candidate : Gate::Choice::terminal));
        auto e=NativeAcceptedEndpoint{f.owner,f.seq,52,true};
        CHECK(!g.finish(e,true)); // An endpoint struct alone is not a ledger commit.
        CHECK(g.select_and_start(f.call(),r).route==Gate::Choice::terminal);
    }
}
}
int main() {
    matrix(); rejects(); endpoint_and_unknown();
    std::cout<<"SAW_Q51_PREPARED_PROJECTION_PASS\n";
}
