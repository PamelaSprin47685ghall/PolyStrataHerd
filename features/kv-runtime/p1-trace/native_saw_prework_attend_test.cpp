#include "native_saw_prework_attend.hpp"
#include <cstdlib>
#include <iostream>
#include <vector>
using namespace herd::kv;
using namespace herd::kv::p1;
using Gate=NativeSawPreworkAttend;
using Route=Gate::Route;
#define CHECK(x) do { if (!(x)) { std::cerr<<__LINE__<<": "<<#x<<'\n'; std::abort(); } } while(false)

namespace {
struct Provider {
    bool admit=true, retired=true, wrong=false;
    unsigned pre=0, launches=0;
};
void arm(unsigned fault,Route expected) {
    int engine{},stream{};
    NativeCaptureOwner own{&engine,&stream,0}; SeqKey seq{1,1,0};
    NativeSawCapture cap{own,seq,1,NativeSawCapture::FormalSingle640{}};
    std::optional<long_g64::Layout> layout;
    CHECK(long_g64::Layout::make(8192,SIZE_MAX,layout)==Status::ok);
    std::vector<float> k(128*NativeSawCapture::width),v(k.size());
    const auto produce=[&](int layer,std::size_t first,std::size_t n) {
        auto cells=n*NativeSawCapture::width;
        CHECK(cap.capture({own,seq,layer,{first,n},k.data(),v.data(),NativeSawCapture::width,cells,cells},
            [](const auto&) noexcept {return NativeShadowEncodeReceipt{Status::ok,true};})==Status::ok);
    };
    CHECK(cap.begin(0,128)==Status::ok);
    for (int l=3;l<=39;l+=4) produce(l,0,128);
    CHECK(cap.publish({own,seq,128,true})==Status::ok);
    auto epoch=cap.ledger().epoch();
    CHECK(cap.begin(128,1)==Status::ok); produce(3,128,1);
    std::array<float,4096> q{},out{},scratch{};
    std::array<std::int8_t,512> kc{},vc{};
    std::array<std::uint16_t,16> ks{},vs{};
    Gate::Q8 kb{kc.data(),ks.data(),0,0}, vb{vc.data(),vs.data(),0,0};
    Provider p{fault!=1,fault!=5,fault==6};
    if (fault==3) --epoch.revision;
    Gate gate(cap,*layout,{0x1000,own,seq,epoch,fault==4?7:3,
                     q.data(),scratch.data(),out.data(),1,4096,kb,vb},&p,
        [](void* raw,const auto&,const auto&) noexcept {
            auto& x=*static_cast<Provider*>(raw); ++x.pre; return x.admit;
        },
        [](void* raw,const auto&,const auto&,std::uint64_t lease) noexcept {
            auto& x=*static_cast<Provider*>(raw); ++x.launches;
            return Gate::Completion{x.retired,true,lease+unsigned(x.wrong),129};
        });
    Gate::Call call{q.data(),nullptr,nullptr,128,1,scratch.data(),1,fault==2?scratch.data():out.data(),
                    256,16,2,0.0625f,&stream,0,0,false,nullptr,0,0,kb,vb,nullptr,4096,nullptr};
    constexpr auto pc=0x1000u+Gate::ordinary_return_offset;
    CHECK(gate.route(pc+1,call)==Route::unrelated && !p.pre);
    CHECK(gate.route(pc,call)==expected);
    unsigned launches=expected!=Route::stock;
    CHECK(p.launches==launches);
    CHECK(gate.route(pc,call)==Route::terminal && p.launches==launches);
}
}
int main() {
    arm(0,Route::packed);
    for (unsigned f=1;f<=4;++f) arm(f,Route::stock);
    arm(5,Route::terminal); arm(6,Route::terminal);
    std::cout<<"SAW_PREWORK_ATTEND_CPU_PASS exact_pc=1 preadmit_stock_only=1 no_late_fallback=1\n";
}
