#include "native_saw_device_merge_contract.hpp"
#include "long_g64_key_order_fixture.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>
namespace p=herd::kv::p1;
namespace g=herd::kv::long_g64;
namespace f=g::key_order_fixture;
using herd::kv::Status;
#define CHECK(x) do { if (!(x)) throw std::logic_error(#x); } while(false)

static void report(p::ResidentShadowGate& gate,const p::ResidentBinding& binding,
                   std::uint64_t first,std::uint64_t n) {
    CHECK(gate.begin(binding,first,n)==Status::ok);
    constexpr g::Layout::Plane planes[]={g::Layout::Plane::key_codes,g::Layout::Plane::key_scales,
        g::Layout::Plane::value_codes,g::Layout::Plane::value_scales};
    for (int layer=3;layer<40;layer+=4)
        for (std::size_t h=0;h<2;++h) {
            p::ResidentHeadReceipt r{binding,layer,h,{first,n},{0x21000000,n*2048},
                                    {0x22000000,n*2048},{},true};
            for (std::size_t i=0;i<4;++i)
                CHECK(gate.layout().slice(layer,h,planes[i],r.rows,r.planes[i])==Status::ok);
            CHECK(gate.note(r)==Status::ok);
        }
}

int main() try {
    std::optional<g::Layout> layout;
    std::optional<g::TiledRead> reader;
    CHECK(g::Layout::make(8192,SIZE_MAX,layout)==Status::ok);
    CHECK(g::TiledRead::make(2,SIZE_MAX,reader)==Status::ok);
    int engine=0,stream=0;
    constexpr auto pack=p::ResidentShadowGate::encoder_bytes;
    constexpr auto scratch=2*2564;
    const p::ResidentBinding binding{{&engine,&stream,0},{1,2,0},3,
        {0x10000000,layout->arena_bytes()},{0x20000000,pack},{0x20100000,scratch}};
    p::ResidentShadowGate gate(*layout,binding,2,layout->arena_bytes(),pack+scratch);
    CHECK(gate.ready());
    report(gate,binding,0,2);
    CHECK(gate.accept(binding,{binding.owner,binding.seq,2,true})==Status::ok);
    report(gate,binding,2,1);
    std::optional<g::TiledRead::PreparedView> view;
    CHECK(gate.prepare(binding,view)==Status::ok);

    const auto q=f::query();
    p::ShadowVector sentinel{};
    sentinel.fill(-199);
    const g::ReadTile first{f::layer,0,{0,2},{}}, last{f::layer,0,{2,1},{}};
    std::vector<float> zeros(2*f::rows*256,0.f);
    const auto checked=[&](g::ReadTile t,Status status,Status expected) {
        p::DeviceMergeContract s(f::layer,0,3,2);
        auto out=sentinel;
        CHECK(s.candidate(out)==Status::unvalidated && out==sentinel);
        CHECK(s.reduce(first,q,zeros.data(),zeros.data(),Status::ok)==Status::ok);
        CHECK(s.candidate(out)==Status::unvalidated && out==sentinel);
        CHECK(s.reduce(t,q,zeros.data(),zeros.data(),status)==expected);
        CHECK(s.candidate(out)==expected && out==sentinel);
        CHECK(s.reduce(last,q,zeros.data(),zeros.data(),Status::ok)==expected); // Sticky.
    };
    checked(first,Status::ok,Status::invalid); // Duplicate/reordered.
    auto wrong=last;wrong.kv_head=1;
    checked(wrong,Status::ok,Status::invalid);
    wrong=last;wrong.rows.count=2;
    checked(wrong,Status::ok,Status::invalid);
    checked(last,Status::poisoned,Status::poisoned);
    checked(last,Status::invalid,Status::invalid);
    p::DeviceMergeContract short_tile(f::layer,0,3,2);
    wrong=first;wrong.rows.count=1;
    CHECK(short_tile.reduce(wrong,q,zeros.data(),zeros.data(),Status::ok)==Status::invalid);
    p::DeviceMergeContract invalid_last(f::layer,0,3,2);
    CHECK(invalid_last.reduce(first,q,zeros.data(),zeros.data(),Status::ok)==Status::ok);
    zeros[0]=std::numeric_limits<float>::quiet_NaN();
    CHECK(invalid_last.reduce(last,q,zeros.data(),zeros.data(),Status::ok)==Status::invalid);
    auto invalid_candidate=sentinel;
    CHECK(invalid_last.candidate(invalid_candidate)==Status::invalid && invalid_candidate==sentinel);

    std::vector<float> ws(reader->workspace_floats());
    const auto test=[&](std::size_t h,const g::TiledRead::PreparedView* capability,
                        std::uint64_t end,bool change_binding) {
        auto current=binding;
        p::DeviceMergeContract summary(f::layer,h,end,2);
        p::ShadowVector external=sentinel, gate_result=sentinel, candidate=sentinel;
        std::size_t callbacks=0;
        const auto load=[&](const p::ResidentBinding& observed,const g::ReadTile& t,float* k,float* v) {
            CHECK(observed==binding && t.kv_head==h && t.rows.first==2*callbacks++);
            for (std::size_t j=0;j<t.rows.count;++j) {
                const auto r=t.rows.first+j;
                std::fill_n(k+j*256,256,0.f);
                k[j*256+h]=4.f*f::amplitudes[h][r];
                for (std::size_t c=0;c<256;++c) v[j*256+c]=static_cast<float>(f::expected_value(h,r,c));
            }
            const auto status=summary.reduce(t,q,k,v,Status::ok);
            CHECK(external==sentinel); // Device state stays tentative.
            if (change_binding && t.rows.first==2) {
                // Complete math is not ownership evidence. In future GPU use
                // this would happen before any pointer-authority swap.
                CHECK(summary.candidate(candidate)==Status::ok);
                ++current.layout_generation;
            }
            return status;
        };
        const auto status=gate.attend(current,*reader,capability,f::layer,8*h,end-1,q,
                                      ws.data(),ws.size(),gate_result,load);
        if (status==Status::ok && summary.candidate(candidate)==Status::ok) external=candidate;
        if (change_binding) {
            CHECK(status==Status::stale && gate_result==sentinel && external==sentinel);
        } else {
            CHECK(status==Status::ok && callbacks==(end+1)/2 && external==gate_result);
            for (std::size_t c=0;c<external.size();++c)
                CHECK(external[c]==static_cast<float>(f::expected_result(h,end,c)));
        }
    };
    for (std::size_t h=0;h<2;++h) {
        test(h,nullptr,2,false);
        test(h,&*view,3,false);
        test(h,&*view,3,true);
    }
    CHECK(gate.accept(binding,{binding.owner,binding.seq,3,true})==Status::ok);
    for (std::size_t h=0;h<2;++h) test(h,nullptr,3,false);
    std::cout << "SAW_DEVICE_MERGE_CPU PASS tile=2 heads=2\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "SAW_DEVICE_MERGE_CPU FAIL " << e.what() << '\n';
    return 1;
}
