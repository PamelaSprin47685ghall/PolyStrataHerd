#include "native_saw_resident_gate.hpp"
#include "native_saw_replay_scope.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>

namespace p=herd::kv::p1;
namespace g=herd::kv::long_g64;
using herd::kv::Status;
#define CHECK(v) do { if (!(v)) throw std::logic_error(#v); } while(false)

static p::ResidentHeadReceipt receipt(const g::Layout& layout,p::ResidentBinding b,
     std::uint64_t first,std::uint64_t count,int layer,std::size_t head) {
    p::ResidentHeadReceipt r{b,layer,head,{first,count},{0x21000000,count*2048},
                            {0x22000000,count*2048},{},true};
    using Plane=g::Layout::Plane;
    constexpr Plane planes[]{Plane::key_codes,Plane::key_scales,Plane::value_codes,Plane::value_scales};
    for (std::size_t j=0;j<4;++j)
        CHECK(layout.slice(layer,head,planes[j],r.rows,r.planes[j])==Status::ok);
    return r;
}
int main() try {
    std::optional<g::Layout> layout;
    CHECK(g::Layout::make(8192,SIZE_MAX,layout)==Status::ok);
    int engine=0,stream=0;
    constexpr auto pack=p::ResidentShadowGate::encoder_bytes;
    constexpr std::size_t tile_bytes=2*2564;
    const p::ResidentBinding b{{&engine,&stream,0},{2,5,0},3,
        {0x10000000,layout->arena_bytes()},{0x20000000,pack},{0x20100000,tile_bytes}};
    const auto make=[&](p::ResidentBinding x,std::size_t ab,std::size_t sb) {
        return p::ResidentShadowGate(*layout,x,2,ab,sb);
    };
    const auto make_good=[&](p::ResidentBinding x) { return make(x,b.arena.bytes,pack+tile_bytes); };
    auto gate=make_good(b);
    CHECK(gate.ready());
    CHECK(!make(b,b.arena.bytes-1,pack+tile_bytes).ready());
    CHECK(!make(b,SIZE_MAX,pack+tile_bytes-1).ready());
    auto bad=b; bad.tile.base=bad.pack.base+4;
    CHECK(!make_good(bad).ready());
    bad=b; bad.arena.base=UINTPTR_MAX-3;
    CHECK(!make_good(bad).ready());
    CHECK(gate.begin(b,0,129)==Status::limit);
    bad=b; ++bad.layout_generation;
    CHECK(gate.begin(bad,0,19)==Status::stale);
    bad=b; bad.arena.base+=4;
    CHECK(gate.begin(bad,0,19)==Status::stale);

    p::SawReplayScope fixture;
    std::optional<g::TiledRead> reader;
    CHECK(g::TiledRead::make(2,SIZE_MAX,reader)==Status::ok);
    std::vector<float> ws(reader->workspace_floats());
    g::TiledVector q{},out{},sentinel{};
    sentinel.fill(-3);
    out=sentinel;
    const auto step=[&](p::SawReplayPhase phase,const std::int32_t* tokens,int n,bool logits) {
        const auto pos=fixture.next();
        CHECK(fixture.admit(phase,pos,tokens,n,logits));
        CHECK(gate.begin(b,pos,n)==Status::ok);
        for (int layer=3;layer<40;layer+=4)
            for (std::size_t h=0;h<2;++h)
                CHECK(gate.note(receipt(*layout,b,pos,n,layer,h))==Status::ok);
        std::optional<g::TiledRead::PreparedView> view;
        CHECK(gate.prepare(b,view)==Status::ok);
        std::size_t visited=0;
        const auto geometry=[&](const p::ResidentBinding& backing,const g::ReadTile& t) {
            CHECK(backing==b && t.layer==39 && t.kv_head==1 && t.rows.first==visited &&
                  t.rows.count==std::min<std::uint64_t>(2,pos+n-visited));
            const auto expected=receipt(*layout,b,t.rows.first,t.rows.count,t.layer,t.kv_head);
            for(std::size_t i=0;i<t.planes.size();++i) {
                const auto x=t.planes[i], y=expected.planes[i];
                CHECK(x.offset==y.offset && x.stride==y.stride && x.row_bytes==y.row_bytes &&
                      x.count==y.count && x.extent==y.extent);
            }
            visited+=t.rows.count;
            return Status::ok;
        };
        CHECK(gate.visit_tiles(b,*reader,nullptr,39,15,pos+n-1,geometry)==Status::limit && visited==0);
        CHECK(gate.visit_tiles(b,*reader,&*view,39,15,pos+n-1,geometry)==Status::ok && visited==pos+n);
        visited=0;
        const auto load=[&](const p::ResidentBinding& backing,const g::ReadTile& t,float* k,float* v) {
            CHECK(backing==b && t.kv_head==1 && t.rows.first==visited && t.rows.count<=2);
            visited+=t.rows.count;
            CHECK(visited<=pos+n);
            std::fill_n(k,t.rows.count*256,0.f);
            std::fill_n(v,t.rows.count*256,6.f);
            return Status::ok;
        };
        out=sentinel;
        CHECK(gate.attend(b,*reader,nullptr,39,15,pos+n-1,q,ws.data(),ws.size(),out,load)==Status::limit);
        CHECK(out==sentinel && visited==0);
        CHECK(gate.attend(b,*reader,&*view,39,15,pos+n-1,q,ws.data(),ws.size(),out,load)==Status::ok);
        CHECK(out[0]==6.f && visited==pos+n);
        CHECK(gate.accept(b,{b.owner,b.seq,pos+static_cast<unsigned>(n),true})==Status::ok);
        CHECK(fixture.accept(pos+n) && gate.epoch().committed==fixture.next());
        visited=0;
        CHECK(gate.visit_tiles(b,*reader,&*view,39,15,pos+n-1,geometry)==Status::stale && visited==0);
        CHECK(gate.visit_tiles(b,*reader,nullptr,39,15,pos+n-1,geometry)==Status::ok && visited==pos+n);
        visited=0;
        CHECK(gate.attend(b,*reader,&*view,39,15,pos+n-1,q,ws.data(),ws.size(),out,load)==Status::stale);
        CHECK(visited==0);
        CHECK(gate.attend(b,*reader,nullptr,39,15,pos+n-1,q,ws.data(),ws.size(),out,load)==Status::ok);
        CHECK(out[0]==6.f && visited==pos+n);
    };
    step(p::SawReplayPhase::prefill,fixture.prompt.data(),19,false);
    step(p::SawReplayPhase::prompt_last,&fixture.prompt.back(),1,true);
    for (const auto& token:fixture.forced) step(p::SawReplayPhase::forced,&token,1,true);
    CHECK(gate.epoch().committed==52);
    // Binding can change between tiles: acceptable numeric data still cannot publish.
    auto remapped=b;
    out=sentinel;
    unsigned tentative=0;
    CHECK(gate.visit_tiles(remapped,*reader,nullptr,39,15,4,
        [&](const auto&,const auto&) {
            if (++tentative==2) ++remapped.layout_generation;
            return Status::ok;
        })==Status::stale && tentative==2);
    remapped=b;
    CHECK(gate.attend(remapped,*reader,nullptr,39,15,2,q,ws.data(),ws.size(),out,
        [&](const auto&,const g::ReadTile& t,float* k,float* v) {
            std::fill_n(k,t.rows.count*256,0.f);
            std::fill_n(v,t.rows.count*256,2.f);
            if (t.rows.first==2) ++remapped.layout_generation;
            return Status::ok;
        })==Status::stale && out==sentinel);

    auto faulty=make_good(b);
    CHECK(faulty.begin(b,0,19)==Status::ok);
    CHECK(faulty.note(receipt(*layout,b,0,19,3,0))==Status::ok);
    std::optional<g::TiledRead::PreparedView> view;
    CHECK(faulty.prepare(b,view)==Status::unvalidated);
    CHECK(faulty.accept(b,{b.owner,b.seq,19,true})==Status::unvalidated);
    CHECK(faulty.begin(b,0,19)==Status::ok);
    auto r=receipt(*layout,b,0,19,3,0);
    r.native_k.base=b.arena.base;
    CHECK(faulty.note(r)==Status::invalid && !faulty.poisoned());
    CHECK(faulty.begin(b,0,19)==Status::ok);
    CHECK(faulty.note(receipt(*layout,b,0,19,3,0))==Status::ok);
    r=receipt(*layout,b,0,19,3,1);
    r.native_v.base+=4;
    CHECK(faulty.note(r)==Status::invalid && !faulty.poisoned());
    CHECK(faulty.begin(b,0,19)==Status::ok);
    r=receipt(*layout,b,0,19,3,0);
    r.planes[2].offset+=r.planes[2].stride;
    CHECK(faulty.note(r)==Status::invalid && !faulty.poisoned());
    CHECK(faulty.begin(b,0,19)==Status::ok);
    r=receipt(*layout,b,0,19,3,0);
    r.binding.layout_generation++;
    CHECK(faulty.note(r)==Status::poisoned && faulty.poisoned());
    CHECK(faulty.begin(b,0,19)==Status::poisoned);
    std::cout << "SAW_RESIDENT_GATE_CPU PASS endpoint=52 spans=34 head_receipts=680\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "SAW_RESIDENT_GATE_CPU FAIL " << e.what() << '\n';
    return 1;
}
