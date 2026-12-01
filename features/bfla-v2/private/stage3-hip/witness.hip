#include "q8_full_device.hpp"

#include <array>
#include <iostream>
#include <vector>

namespace s=herd::bfla_v2::stage3;
namespace hr=s::hip_reference;
using Span=herd::bfla_v2::stage2::Occupancy;
void check(bool ok,const char* reason) { if (!ok) throw std::runtime_error(reason); }
void ok(hipError_t r) { if (r!=hipSuccess) throw std::runtime_error(hipGetErrorString(r)); }

struct Stream {
    hipStream_t s=nullptr;
    Stream() { ok(hipStreamCreateWithFlags(&s,hipStreamNonBlocking)); }
    ~Stream() { (void)hipStreamDestroy(s); }
    Stream(const Stream&)=delete;
    Stream& operator=(const Stream&)=delete;
};
template<class T> struct Device {
    T* p=nullptr;
    std::size_t count;
    explicit Device(std::size_t n):count(n) { ok(hipMalloc(&p,n*sizeof(T))); }
    ~Device() { (void)hipFree(p); }
    template<class Sequence> void upload(const Sequence& src) {
        check(src.size()==count,"bad witness input extent");
        ok(hipMemcpy(p,src.data(),count*sizeof(T),hipMemcpyHostToDevice));
    }
    template<class Sequence> void download(Sequence& dst) const {
        check(dst.size()==count,"bad witness output extent");
        ok(hipMemcpy(dst.data(),p,count*sizeof(T),hipMemcpyDeviceToHost));
    }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};
template<class F> void expect_host_reject(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid range not rejected by host");
}

int main() try {
    int devices=0;
    const auto available=hipGetDeviceCount(&devices);
    if (available==hipErrorNoDevice || (available==hipSuccess&&devices==0)) return 77;
    ok(available);
    Stream stream;
    constexpr unsigned rows=4;
    std::array<std::int8_t,rows*s::code_stride> k{},v{};
    std::array<std::uint16_t,rows*s::scale_stride> ks{},vs{};
    constexpr std::array<std::uint16_t,5> half{0x3800,0x3c00,0x4000,0x0001,0x0000};
    for (unsigned r=0;r<rows;++r) {
        for (unsigned h=0;h<2;++h)
            for (unsigned j=0;j<s::width;++j) {
                const auto i=r*s::code_stride+h*s::width+j;
                k[i]=static_cast<std::int8_t>(int((13*r+7*h+j)%23)-11);
                v[i]=static_cast<std::int8_t>((h?-1:1)*int(1+(17*r+5*j)%31));
            }
        for (unsigned j=0;j<s::scale_stride;++j) {
            ks[r*s::scale_stride+j]=half[(r+j)%half.size()];
            vs[r*s::scale_stride+j]=half[(3*r+2*j)%half.size()];
        }
    }
    s::Query q{};
    for (std::size_t j=0;j<q.size();++j) q[j]=float(int(j*7%43)-21)/64;
    const auto host=[&] {
        return s::Backing{{k.data(),ks.data(),k.size(),ks.size()},{v.data(),vs.data(),v.size(),vs.size()},rows};
    };
    Device<std::int8_t> dk(k.size()),dv(v.size());
    Device<std::uint16_t> dks(ks.size()),dvs(vs.size());
    Device<float> dq(q.size()),out(q.size()),tentative(q.size());
    Device<int> status(1);
    Device<Span> ds(2);
    dk.upload(k); dv.upload(v); dks.upload(ks); dvs.upload(vs); dq.upload(q);
    const s::Backing backing{{dk.p,dks.p,k.size(),ks.size()},{dv.p,dvs.p,v.size(),vs.size()},rows};
    const hr::Workspace w{tentative.p,status.p};
    const std::vector<Span> tail{{0,0,2},{1,2,3}}, all{{0,0,2},{1,2,4}};
    const auto compare=[&](s::Index pos,const std::vector<Span>& spans) {
        ds.upload(spans);
        auto r=hr::evaluate(backing,dq.p,pos,2,ds.p,spans.size(),w,out.p,stream.s);
        check(r==hr::Status::pass,"expected accepted GPU tensor");
        s::PreGate observed{}, reference{};
        out.download(observed);
        const auto coverage=s::evaluate_full(host(),q,pos,2,spans,reference);
        check(coverage.exclusive==pos+1 && coverage.rows_per_head==pos+1,"bad oracle coverage");
        const auto diff=s::compare_pre_gate(observed,reference);
        check(diff.max_abs<1.0e-5 && diff.rms<1.0e-6,"GPU/CPU discrepancy on same decoded backing");
        check(observed[0]>0 && observed[8*s::width]<0 && observed[0]!=observed[s::width],
              "nonzero query/value or GQA grouping not witnessed");
        std::cout << "BFLA_STAGE3_SYNTHETIC context=" << pos+1 << " max_abs=" << diff.max_abs
                  << " rms=" << diff.rms << '\n';
    };
    const auto sentinel=[] { s::PreGate f{}; f.fill(-119.f); return f; }();
    const auto unchanged=[&] { s::PreGate f{}; out.download(f); check(f==sentinel,"rejected input published output"); };
    const auto reject=[&](s::Index pos,const std::vector<Span>& spans) {
        out.upload(sentinel);
        ds.upload(spans);
        check(hr::evaluate(backing,dq.p,pos,2,ds.p,spans.size(),w,out.p,stream.s)==hr::Status::rejected,
              "malformed device input was not rejected");
        unchanged();
    };
    compare(3,all);
    // Future poisoning should be invisible at pos=2, rejected when visible.
    // Poison only physical head 1 to ensure head 0 cannot publish alone.
    vs[3*s::scale_stride+8]=0x7e00;
    dvs.upload(vs);
    compare(2,tail);
    reject(3,all);
    reject(2,all);                         // future/padding
    reject(2,{{1,2,3},{0,0,2}});          // unordered
    reject(2,{{0,0,2},{0,2,3}});          // duplicate logical ID
    reject(2,{{0,0,1},{1,2,3}});          // gap
    out.upload(sentinel);
    auto short_backing=backing;
    --short_backing.key.code_count;
    expect_host_reject([&] { (void)hr::evaluate(short_backing,dq.p,2,2,ds.p,2,w,out.p,stream.s); });
    unchanged();
    expect_host_reject([&] { (void)hr::evaluate(backing,dq.p,2,2,ds.p,1,w,out.p,stream.s); });
    unchanged();
    expect_host_reject([&] { (void)hr::evaluate(backing,dq.p,2,2,ds.p,2,{out.p,status.p},out.p,stream.s); });
    unchanged();
    q.back()=std::numeric_limits<float>::quiet_NaN();
    dq.upload(q);
    reject(2,tail);
    std::cout << "BFLA_STAGE3_SYNTHETIC_PASS\n";
    return 0;
} catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
