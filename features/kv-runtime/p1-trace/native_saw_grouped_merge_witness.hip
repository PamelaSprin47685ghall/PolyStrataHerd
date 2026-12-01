// Distinct bounded non-model grouped launch fixture. No engine linkage.
#include "native_saw_device_merge_kernel.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace dm=herd::kv::p1::device_merge;
namespace sg=herd::saw::gpu;
using Span=std::uint64_t;
constexpr auto width=dm::width;
constexpr unsigned rows=12, tile=8, q_heads=16, kv_heads=2;
#define REQUIRE(x) do { if (!(x)) throw std::logic_error(#x); } while(false)
void check(hipError_t e) { if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
void retire(hipError_t e) noexcept {
    if (e!=hipSuccess) { std::fputs("grouped fixture retirement unproved\n",stderr); std::_Exit(1); }
}
struct Stream {
    hipStream_t s=nullptr;
    Stream(){check(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));}
    ~Stream(){retire(hipStreamSynchronize(s));retire(hipStreamDestroy(s));}
};
template<class T,std::size_t n>
struct Device {
    Stream& stream;
    T* p=nullptr;
    explicit Device(Stream& s):stream(s) { check(hipMalloc(&p,sizeof(T)*n)); }
    ~Device(){retire(hipStreamSynchronize(stream.s));retire(hipFree(p));}
    void put(const std::array<T,n>& host) {check(hipMemcpy(p,host.data(),sizeof(T)*n,hipMemcpyHostToDevice));}
    auto get() {
        std::array<T,n> out{};
        check(hipMemcpy(out.data(),p,sizeof(T)*n,hipMemcpyDeviceToHost));
        return out;
    }
};

constexpr int key_amp(unsigned h,unsigned r) { return static_cast<int>((r+2*h)%7)-3; }
constexpr int val_code(unsigned h,unsigned r,unsigned c) {
    return (h?17:-19)+3*static_cast<int>(r)+static_cast<int>(c%11);
}
constexpr double query_amp(unsigned i){return (i%8+1)*0.5;}
double oracle(unsigned i,unsigned c) {
    double sum=0,mass=0;
    const auto h=i/8;
    for (unsigned r=0;r<rows;++r) {
        // Signed 16-lane Walsh row's inverse has sole component
        // 4*amplitude at physical h. Head i queries that component.
        const auto w=std::exp(key_amp(h,r)*query_amp(i)/4.);
        mass+=w;
        sum+=w*val_code(h,r,c);
    }
    return sum/mass;
}

int main() try {
    Stream stream;
    const auto s=stream.s;
    Device<std::uint8_t,kv_heads*rows*128> kc(stream);
    Device<std::uint16_t,kv_heads*rows*4> ks(stream);
    Device<std::int8_t,kv_heads*rows*256> vc(stream);
    Device<std::uint16_t,kv_heads*rows*8> vs(stream);
    Device<std::uint16_t,tile*width> decoded(stream);
    Device<sg::Status,tile> decode_status(stream);
    Device<dm::Summary,q_heads> sums(stream);
    Device<float,q_heads*width> query(stream),candidate(stream),stock(stream);
    std::array<std::uint8_t,kv_heads*rows*128> kcode{};
    std::array<std::uint16_t,kv_heads*rows*4> kscale{};
    std::array<std::int8_t,kv_heads*rows*256> vcode{};
    std::array<std::uint16_t,kv_heads*rows*8> vscale{};
    std::array<float,q_heads*width> q{},sentinel{};
    sentinel.fill(-511.f); kscale.fill(0x3c00); vscale.fill(0x3c00);
    for (unsigned i=0;i<q_heads;++i) q[i*width+i/8]=static_cast<float>(query_amp(i));
    for (unsigned h=0;h<kv_heads;++h) for (unsigned r=0;r<rows;++r) {
        const auto lo=static_cast<unsigned>(key_amp(h,r))&15u;
        const auto hi=static_cast<unsigned>(h ? -key_amp(h,r) : key_amp(h,r))&15u;
        std::fill_n(kcode.begin()+128*(h*rows+r),8,static_cast<std::uint8_t>(lo|(hi<<4)));
        for (unsigned c=0;c<width;++c)
            vcode[width*(h*rows+r)+c]=static_cast<std::int8_t>(val_code(h,r,c));
    }
    kc.put(kcode);ks.put(kscale);vs.put(vscale);query.put(q);stock.put(sentinel);
    for (bool bad:{false,true}) {
        if (bad) vcode.back()=-128;
        vc.put(vcode);candidate.put(sentinel);
        check(hipMemsetAsync(sums.p,0,sizeof(dm::Summary)*q_heads,s));
        unsigned calls=0;
        for (unsigned h=0;h<kv_heads;++h) for (unsigned first:{0u,tile}) {
            const auto n=std::min(tile,rows-first);
            const auto at=h*rows+first;
            const sg::ConstFineKeyRows key{kc.p+128*at,ks.p+4*at,n};
            const dm::PolyQ8ValueHead value{vc.p+width*at,vs.p+8*at,width,8,n};
            check(sg::decode_fine_key_g64_native_f16(key,0,n,decoded.p,width,decode_status.p,s));
            ++calls;
            hipLaunchKernelGGL((dm::merge_group8<tile>),dim3(8),dim3(width),0,s,
                sums.p+h*8,query.p+h*8*width,decoded.p,decode_status.p,value,
                static_cast<Span>(first),n,rows);
            check(hipGetLastError());
            ++calls;
        }
        for (unsigned i=0;i<q_heads;++i) {
            hipLaunchKernelGGL(dm::normalize_candidate,dim3(1),dim3(width),0,s,
                sums.p+i,rows,candidate.p+i*width);
            check(hipGetLastError());
            ++calls;
        }
        retire(hipStreamSynchronize(s));
        REQUIRE(calls==24); // 2×2 physical tiles × (decode + grouped merge) + 16 normalize
        const auto state=sums.get();
        const bool admissible=std::all_of(state.begin(),state.end(),[](const auto& v){
            return !v.error && v.next==rows && v.mass>0. && std::isfinite(v.mass);
        });
        REQUIRE(admissible==!bad);
        const auto output=admissible ? candidate.get() : stock.get();
        REQUIRE(stock.get()==sentinel);
        if (!bad) {
            for (unsigned i=0;i<q_heads;++i) for (unsigned c=0;c<width;++c) {
                const double ref=oracle(i,c);
                REQUIRE(std::fabs(output[i*width+c]-ref)<=std::max(2.e-6,2.e-6*std::fabs(ref)));
            }
        } else {
            REQUIRE(output==sentinel);
            for (unsigned i=0;i<8;++i) REQUIRE(!state[i].error && state[i].next==rows);
            for (unsigned i=8;i<16;++i) REQUIRE(state[i].error && state[i].next==tile);
        }
    }
    std::cout<<"SAW_GROUPED_Q8_COMBINATION_PASS rows=12 heads=16 kv=2 launches_per_arm=24 arms=2\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
