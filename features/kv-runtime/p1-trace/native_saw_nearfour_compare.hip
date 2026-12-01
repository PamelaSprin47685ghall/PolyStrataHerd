// Private, model-free comparator. Nothing here installs a module/hook.
#include "native_saw_nearfour.hpp"
#include <strata/poly/kernels.hpp>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace p=herd::kv::p1;
namespace n=p::nearfour;
namespace stock=strata::poly;
using herd::kv::Status;
using herd::kv::SeqKey;
using herd::kv::long_g64::Layout;
constexpr unsigned layer=3, channels=256, queries=16, groups=2, chunk=128, cap=640;
constexpr unsigned cells=queries*channels, physical=groups*channels;
constexpr auto row_bytes=cells*sizeof(float);
constexpr std::uint16_t half1=0x3c00;
constexpr unsigned measured=6;
constexpr std::array<unsigned,measured> order{0,1,1,0,0,1}; // 3 AB and 3 BA
#define REQUIRE(x) do { if (!(x)) throw std::logic_error(#x); } while(false)
void ok(hipError_t e) { if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
void retired(hipError_t e) noexcept {
    if (e!=hipSuccess) { std::fputs("SAW comparator retirement unproved\n",stderr);std::_Exit(1); }
}
struct Stream {
    hipStream_t s=nullptr;
    Stream(){ok(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));}
    ~Stream(){retired(hipStreamSynchronize(s)); retired(hipStreamDestroy(s));}
};
template<class T>
struct Buf {
    Stream& stream; std::size_t count;
    T* ptr=nullptr;
    Buf(Stream& owner,std::size_t n):stream(owner),count(n){ok(hipMalloc(&ptr,count*sizeof(T)));}
    ~Buf(){retired(hipStreamSynchronize(stream.s));retired(hipFree(ptr));}
    void put(const T* input) {
        ok(hipMemcpyAsync(ptr,input,count*sizeof(T),hipMemcpyHostToDevice,stream.s));
        retired(hipStreamSynchronize(stream.s));
    }
    std::vector<T> get() const {
        std::vector<T> out(count);
        const auto copied=hipMemcpyAsync(out.data(),ptr,count*sizeof(T),hipMemcpyDeviceToHost,stream.s);
        retired(hipStreamSynchronize(stream.s));
        ok(copied);
        return out;
    }
};
constexpr int amplitude(unsigned h,unsigned r) noexcept {
    return static_cast<int>((r*13+2*h)%7)-3;
}
constexpr int value_code(unsigned h,unsigned r,unsigned c) noexcept {
    return static_cast<int>((r*17+5*h+3*c)%61)-30;
}
constexpr unsigned vgroup(unsigned h,unsigned r) noexcept { return (r+h)%3; }
constexpr std::array<double,3> scales{.25,.5,1.};
constexpr std::array<std::uint16_t,3> scale_bits{0x3400,0x3800,half1};
constexpr double qamp(unsigned q) noexcept {return .25*(1+q%8);}
constexpr double gate_value(unsigned h,unsigned c) noexcept {
    return .25*(static_cast<int>((h+c)%9)-4);
}
struct Host {
    unsigned prefix;
    std::array<float,cells> q{};
    std::array<float,cells*2> g{};
    std::array<std::vector<std::uint8_t>,groups> k;
    std::array<std::vector<std::uint16_t>,groups> ks;
    std::array<std::vector<std::int8_t>,groups> v;
    std::array<std::vector<std::uint16_t>,groups> vs;
    std::vector<std::int8_t> native_k,native_v;
    std::vector<std::uint16_t> native_ks,native_vs;
    std::vector<float> authored_k,authored_v;
    explicit Host(unsigned p):prefix(p),native_k(p*physical),native_v(p*physical),
       native_ks(p*physical/32,half1),native_vs(p*physical/32),
       authored_k(p*physical),authored_v(p*physical) {
        for (unsigned j=0;j<queries;++j) {
            q[j*channels+j/8]=static_cast<float>(qamp(j));
            // Opposite lane is deliberately nonzero for physical routing.
            q[j*channels+1-j/8]=-.125f;
            for (unsigned c=0;c<channels;++c) g[(2*j+1)*channels+c]=static_cast<float>(gate_value(j,c));
        }
        for (unsigned h=0;h<groups;++h) {
            k[h].resize(p*128); ks[h].resize(p*4,half1);
            v[h].resize(p*channels); vs[h].resize(p*8);
            for (unsigned r=0;r<p;++r) {
                const int a=amplitude(h,r);
                const unsigned lo=static_cast<unsigned>(a)&15u;
                const unsigned hi=static_cast<unsigned>(h ? -a : a)&15u;
                std::fill_n(k[h].data()+128*r,8,static_cast<std::uint8_t>(lo|(hi<<4)));
                const auto at=r*physical+h*channels;
                native_k[at+h]=static_cast<std::int8_t>(4*a);
                authored_k[at+h]=static_cast<float>(4*a);
                const auto group=vgroup(h,r);
                std::fill_n(vs[h].data()+8*r,8,scale_bits[group]);
                std::fill_n(native_vs.data()+at/32,8,scale_bits[group]);
                for (unsigned c=0;c<channels;++c) {
                    const auto code=static_cast<std::int8_t>(value_code(h,r,c));
                    v[h][r*channels+c]=native_v[at+c]=code;
                    authored_v[at+c]=static_cast<float>(code*scales[group]);
                }
            }
        }
    }
    double expected(unsigned h,unsigned c) const {
        double sum=0., weight=0.;
        const unsigned kv=h/8;
        for (unsigned r=0;r<prefix;++r) {
            const double w=std::exp(qamp(h)*amplitude(kv,r)/4.);
            sum+=w*(value_code(kv,r,c)*scales[vgroup(kv,r)]);
            weight+=w;
        }
        return (sum/weight)/(1.+std::exp(-gate_value(h,c)));
    }
};
void cpu_scope() {
    REQUIRE(n::workspace_bytes(0)==0 && n::workspace_bytes(641)==0);
    REQUIRE(n::workspace_bytes(129)==165264 && n::workspace_bytes(640)==660864);
    REQUIRE(std::count(order.begin(),order.end(),0)==3);
    for (unsigned p:{129u,640u}) {
        Host h(p);
        REQUIRE(h.expected(0,0)!=h.expected(8,0) && h.expected(7,31)!=h.expected(0,31));
        for (unsigned r=0;r<p;++r) for (unsigned g=0;g<groups;++g) {
            const auto at=r*physical+g*channels;
            REQUIRE(h.native_k[at+g]==4*amplitude(g,r));
            for (unsigned c=0;c<channels;++c) {
                REQUIRE(h.native_v[at+c]==h.v[g][r*channels+c]);
                REQUIRE(h.native_vs[(at+c)/32]==scale_bits[vgroup(g,r)]);
            }
        }
    }
}
void run_prefix(unsigned P) {
    Host host(P);
    Stream stream;
    auto s=stream.s;
    std::optional<Layout> layout;
    REQUIRE(Layout::make(Layout::min_rows,SIZE_MAX,layout)==Status::ok);
    Buf<std::byte> arena(stream,layout->arena_bytes()),scratch(stream,n::workspace_bytes(P));
    Buf<float> q(stream,cells),g(stream,cells*2),out(stream,cells),detached(stream,cells),
               score(stream,chunk*queries*cap);
    Buf<std::int8_t> nk(stream,host.native_k.size()),nv(stream,host.native_v.size());
    Buf<std::uint16_t> nks(stream,host.native_ks.size()),nvs(stream,host.native_vs.size());
    q.put(host.q.data());g.put(host.g.data());nk.put(host.native_k.data());nv.put(host.native_v.data());
    nks.put(host.native_ks.data());nvs.put(host.native_vs.data());
    constexpr std::array<Layout::Plane,4> planes{Layout::Plane::key_codes,Layout::Plane::key_scales,
                                             Layout::Plane::value_codes,Layout::Plane::value_scales};
    int device=-1;ok(hipGetDevice(&device));
    const p::NativeCaptureOwner owner{&host,s,device};
    constexpr SeqKey seq{1,1,0};
    p::NativeSawCapture cap_owner(owner,seq,1,p::NativeSawCapture::FormalSingle640{});
    auto transfer=[&](unsigned L,unsigned first,unsigned count) {
        for (unsigned h=0;h<groups;++h) {
            const void* src[]{host.k[h].data()+first*128,host.ks[h].data()+first*4,
                              host.v[h].data()+first*channels,host.vs[h].data()+first*8};
            for (unsigned i=0;i<planes.size();++i) {
                Layout::Slice sl{};
                REQUIRE(layout->slice(L,h,planes[i],{first,count},sl)==Status::ok);
                ok(hipMemcpy2DAsync(arena.ptr+sl.offset,sl.stride,src[i],sl.row_bytes,
                                    sl.row_bytes,count,hipMemcpyHostToDevice,s));
            }
        }
        retired(hipStreamSynchronize(s));
        const auto* key=host.authored_k.data()+first*physical;
        const auto* val=host.authored_v.data()+first*physical;
        REQUIRE(cap_owner.capture({owner,seq,static_cast<int>(L),{first,count},key,val,
                                   physical,count*physical,count*physical},
                   [](const auto&) noexcept {return p::NativeShadowEncodeReceipt{Status::ok,true};})
                ==Status::ok);
    };
    for (unsigned first=0;first<P-1;) {
        const auto count=std::min(chunk,P-1-first);
        REQUIRE(cap_owner.begin(first,count)==Status::ok);
        for (unsigned L=3;L<=39;L+=4) transfer(L,first,count);
        first+=count;
        REQUIRE(cap_owner.publish({owner,seq,first,true})==Status::ok);
    }
    REQUIRE(cap_owner.begin(P-1,1)==Status::ok);
    transfer(layer,P-1,1);
    std::optional<p::NativeSawCapture::LayerSelfRead> view; std::uint64_t lease=0;
    REQUIRE(cap_owner.prepare_exact_layer_self_read(owner,seq,cap_owner.ledger().epoch(),*layout,
                   layer,{P-1,1},view,lease)==Status::ok && view && lease);
    auto candidate=[&] {
        return n::submit(cap_owner,owner,*layout,*view,layer,P-1,arena.ptr,arena.count,q.ptr,
                         detached.ptr,scratch.ptr,scratch.count);
    };
    auto native=[&] {
        stock::attend(q.ptr,nullptr,nullptr,P-1,1,score.ptr,chunk,out.ptr,channels,queries,groups,.0625f,
            s,0,0,false,nullptr,0,0,{nk.ptr,nks.ptr,physical},{nv.ptr,nvs.ptr,physical},
            nullptr,score.count);
        ok(hipGetLastError());
    };
    auto route=[&](bool packed){
        const auto start=std::chrono::steady_clock::now();
        if (packed) {
            REQUIRE(candidate()==Status::ok);
            ok(hipMemcpyAsync(out.ptr,detached.ptr,row_bytes,hipMemcpyDeviceToDevice,s));
            retired(hipStreamSynchronize(s)); // actual custody before native gate
        } else native(); // exact stock output destination; no fictitious copy
        stock::mul_sigmoid(out.ptr,g.ptr+channels,channels,queries,2*channels,false,s);
        ok(hipGetLastError());
        retired(hipStreamSynchronize(s));
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                     std::chrono::steady_clock::now()-start).count();
    };
    for (bool packed:{false,true}) {
        static_cast<void>(route(packed));
        const auto bytes=out.get();
        for (unsigned j=0;j<queries;++j) for (unsigned c=0;c<channels;++c) {
            const auto actual=bytes[j*channels+c];
            const auto ref=host.expected(j,c);
            REQUIRE(std::isfinite(actual) && std::abs(actual-ref)<=
                    (packed ? 2.e-6 : 3.e-5)+5.e-6*std::abs(ref));
        }
    }
    for (unsigned j=0;j<2;++j) {static_cast<void>(route(false));static_cast<void>(route(true));}
    for (unsigned i=0;i<order.size();++i)
        for (unsigned j=0;j<2;++j) {
            const bool pack=static_cast<bool>(order[i]^j);
            const auto ns=route(pack);
            REQUIRE(ns>0);
            std::cout<<"SAW_NEARFOUR_SAMPLE prefix="<<P<<" block="<<i<<" ordinal="<<j
                     <<" route="<<(pack?"packed":"stock")<<" ns="<<ns<<'\n';
        }
    std::array<float,cells> untouched{}; untouched.fill(-511.f);out.put(untouched.data());
    Layout::Slice end{};
    REQUIRE(layout->slice(layer,1,Layout::Plane::value_codes,{P-1,1},end)==Status::ok);
    const std::int8_t poison=-128;
    const auto copied=hipMemcpyAsync(arena.ptr+end.offset+channels-1,&poison,sizeof(poison),
                                    hipMemcpyHostToDevice,s);
    retired(hipStreamSynchronize(s));
    ok(copied);
    REQUIRE(candidate()==Status::invalid);
    const auto current=out.get();
    REQUIRE(std::equal(current.begin(),current.end(),untouched.begin(),untouched.end()));
    REQUIRE(cap_owner.cancel(true)==Status::ok);
}
int main(int argc,char** argv) try {
    cpu_scope();
    if (argc==2 && std::string_view(argv[1])=="--cpu-only") {
        std::cout<<"SAW_NEARFOUR_COMPARE_CPU_PASS prefixes=129,640 model=0 hip=0\n";return 0;
    }
    REQUIRE(argc==2 && std::string_view(argv[1])=="--fixed-device-compare");
    REQUIRE(!std::getenv("STRATA_HIP_SPLIT_ATTEND") && !std::getenv("STRATA_HIP_VALUE_SPLIT"));
    for (unsigned p:{129u,640u}) run_prefix(p);
    std::cout<<"SAW_NEARFOUR_COMPARE_PASS prefixes=129,640 cells=4096 all_arms=4 poison=isolated balanced_blocks=6\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';return 1;
}
