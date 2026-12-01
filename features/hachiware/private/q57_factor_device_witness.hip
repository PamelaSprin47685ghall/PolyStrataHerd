// Standalone compile stage; one future guarded run, no model/engine link.
#include "q57_factor_device_provider.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace h=herd::hachiware;
namespace c=h::sage::q57_contract;
namespace g=h::sage::q57_factor_device;

namespace {
void need(bool ok,const char* why) {if(!ok) throw std::runtime_error(why);}
void api(hipError_t r,const char* why) {
    if(r==hipSuccess) return;
    std::fprintf(stderr,"%s: %s\n",why,hipGetErrorString(r)); std::_Exit(2);
}
struct Stream {
    hipStream_t p{};
    Stream(){api(hipStreamCreateWithFlags(&p,hipStreamNonBlocking),"writer stream");}
    ~Stream(){api(hipStreamSynchronize(p),"writer drain"); api(hipStreamDestroy(p),"writer close");}
};
void run() {
    int n=0; char pci[32]{};
    api(hipGetDeviceCount(&n),"visible HIP devices");
    need(n==1,"wrong visible GPU count");
    api(hipSetDevice(0),"private device");
    api(hipDeviceGetPCIBusId(pci,sizeof(pci),0),"PCI");
    need(std::string_view(pci)=="0000:07:00.0","wrong physical device");
    const std::array<h::TokenId,c::rows> ids{49,50,51,52,53,54,55,56};
    h::FactorPair bank{{{c::rows,1,{}},{1,c::width,{}}},
                       {{c::rows,1,{}},{1,c::width,{}}},c::width};
    for(unsigned i=0;i<c::rows;++i) {
        bank.keys.a.elements.push_back(.25*(int(i)-3));
        bank.values.a.elements.push_back(.5*(i+1));
    }
    c::FloatHead q{},k{},v{};
    for(unsigned j=0;j<c::width;++j) {
        bank.keys.b.elements.push_back(.125*(int(j%7)-3));
        bank.values.b.elements.push_back(.25*(int(j%11)-5));
        q[j]=.125f*(int(j%9)-4);
        k[j]=.125f*(int(j%5)-2);
        v[j]=.5f*(int(j%3)-1);
    }
    q[0]=20.f; bank.keys.b.elements[32]=2.; v[11]=9.f;
    const auto reference=c::contract(bank,ids,64,.5f,q,k,v);
    auto omit=v; omit[11]=0;
    const auto wrong_self=c::contract(bank,ids,64,.5f,q,k,omit);
    const auto packet=c::packet(bank,ids,64,.5f,q,k,v);
    need(reference && wrong_self && packet &&
         std::abs((*reference)[11]-(*wrong_self)[11])>.005L,
         "fixture cannot distinguish exact self");
    g::Provider good,bad;
    Stream writer;
    need(good.open() && bad.open(),"fixture packet/event allocation");
    auto kept=good.run(*packet,writer.p,0);
    need(bool(kept),"valid detached rank-1 output missing");
    for(unsigned i=0;i<c::width;++i)
        need(std::abs((*kept)[i]-(*reference)[i])<=5e-12L*(1+std::abs((*reference)[i])),
             "nonuniform per-row RoPE reference differs");
    auto invalid=*packet;
    invalid.self_value[255]=std::numeric_limits<float>::quiet_NaN();
    need(!bad.run(invalid,writer.p,0) && bad.retired_rejection(),
         "last self channel did not retire as explicit invalid input");
    need(!good.run(*packet,writer.p,0),"one-shot event was recorded twice");
    // No engine destination exists; a retired original candidate is
    // separate from the failed one-shot source/result allocation.
    need(std::abs((*kept)[11]-(*reference)[11])<=5e-12L,"prior candidate destroyed by failure");
}
}

int main(int argc,char** argv) {
    if(argc!=2 || std::string_view(argv[1])!="--authorized-idle-gpu") return 2;
    try {run();}
    catch(const std::exception& e){std::fprintf(stderr,"Hachi direct witness: %s\n",e.what());return 1;}
    std::puts("HACHI_Q57_FACTOR_DIRECT_DEVICE_PASS rank=1 rows=8+1 h2d=7336 d2h=2056");
}
