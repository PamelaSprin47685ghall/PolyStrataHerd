#include "q8_packed_gemm_pipeline.hpp"
#include <hip/hip_fp16.h>
#include <strata/poly/kernels.hpp>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

namespace p=herd::bfla_v2::stage3::packed_gemm;
namespace b=herd::bfla_v2::stage3;
namespace {
constexpr std::size_t cells=p::tile_rows*b::q_heads*b::width;
void need(bool s,const char* m) { if (!s) throw std::runtime_error(m); }
void ok(hipError_t e) { if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
void blas(hipblasStatus_t s) { need(s==HIPBLAS_STATUS_SUCCESS,"fixture HIPBLAS status"); }
template<class T> struct Device {
    T* p=nullptr;
    std::size_t n;
    explicit Device(std::size_t count):n(count) { ok(hipMalloc(&p,n*sizeof(T))); }
    ~Device() { if (hipFree(p)!=hipSuccess) std::terminate(); }
    Device(const Device&)=delete;
    void upload(const std::vector<T>& x) { need(x.size()==n,"upload extent"); ok(hipMemcpy(p,x.data(),n*sizeof(T),hipMemcpyHostToDevice)); }
    void download(std::vector<T>& x) const { need(x.size()==n,"download extent"); ok(hipMemcpy(x.data(),p,n*sizeof(T),hipMemcpyDeviceToHost)); }
};
struct Owner {
    hipStream_t s=nullptr;
    hipblasHandle_t h=nullptr;
    Owner() {
        ok(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
        blas(hipblasCreate(&h));
        blas(hipblasSetStream(h,s));
        blas(hipblasSetPointerMode(h,HIPBLAS_POINTER_MODE_HOST));
    }
    ~Owner() {
        if (hipStreamSynchronize(s)!=hipSuccess || hipblasDestroy(h)!=HIPBLAS_STATUS_SUCCESS ||
            hipStreamDestroy(s)!=hipSuccess) std::terminate();
    }
};
int kvalue(std::size_t r,unsigned g) {
    return (g?-1:1)*(r==400?124:int(r%31)-15);
}
int vvalue(std::size_t r,unsigned g,unsigned j) {
    return int(r%23)+int(g)*21+int(j%11)+(r==400?55:0);
}
float rounded(float x) { return __half2float(__float2half(x)); }
constexpr float fixture_abs_budget=2.e-4f; // bounded f32 reduction differences, never model criterion
struct Fixture {
    std::vector<std::int8_t> k=std::vector<std::int8_t>(p::tile_end*b::code_stride), v=k;
    std::vector<std::uint16_t> ks=std::vector<std::uint16_t>(p::tile_end*b::scale_stride,0x3c00), vs=ks;
    std::vector<float> q=std::vector<float>(cells);
    Fixture() {
        for (std::size_t r=0;r<p::tile_end;++r) for (unsigned g=0;g<b::kv_heads;++g)
            for (unsigned j=0;j<b::width;++j) {
                const auto i=r*b::code_stride+g*b::width+j;
                k[i]=static_cast<std::int8_t>(j?0:kvalue(r,g));
                v[i]=static_cast<std::int8_t>(vvalue(r,g,j));
            }
        for (unsigned qh=0;qh<p::tile_rows*b::q_heads;++qh)
            q[qh*b::width]=(1+int(qh%19))*.062531f; // not every value fits half exactly
    }
    void oracle(bool missing,std::vector<float>& expected) const {
        bool rejects_rerounding=false, rejects_early_normalization=false, sensitive_cutoff=false;
        for (std::size_t qh=0;qh<p::tile_rows*b::q_heads;++qh) {
            const auto g=(qh%b::q_heads)/8, pos=p::tile_begin+qh/b::q_heads;
            const auto x=rounded(q[qh*b::width]);
            const auto score=[&](std::size_t r){return (x*kvalue(r,g))*(1.f/16);};
            const auto take=[&](std::size_t r){return !missing || r<128 || r>=256;};
            float peak=-INFINITY;
            for (std::size_t r=0;r<=pos;++r) if (take(r)) peak=std::max(peak,score(r));
            double mass=0, moment=0, exact_mass=0;
            for (std::size_t r=0;r<=pos;++r) if (take(r)) {
                const float exp=std::exp(score(r)-peak);
                const float w=rounded(exp);
                mass+=w; exact_mass+=exp; moment+=double(w)*vvalue(r,g,0);
            }
            need(mass>=1 && mass<=512,"invalid oracle mass");
            const float first=static_cast<float>(moment/mass);
            double early=0;
            for (std::size_t r=0;r<=pos;++r) if (take(r))
                early+=double(rounded(std::exp(score(r)-peak)/exact_mass))*vvalue(r,g,0);
            rejects_early_normalization|=std::abs(early-first)>2*fixture_abs_budget;
            rejects_rerounding|=std::abs(rounded(first)-first)>2*fixture_abs_budget;
            if (pos==399 && !g)
                sensitive_cutoff|=score(400)>peak && vvalue(400,g,0)>first+20;
            for (unsigned j=0;j<b::width;++j)
                expected[qh*b::width+j]=static_cast<float>(moment/mass+int(j%11));
        }
        need(rejects_rerounding && rejects_early_normalization && sensitive_cutoff,
             "fixture cannot distinguish causal cutoff or either incorrect rounding");
    }
};
float compare(const std::vector<float>& a,const std::vector<float>& b_) {
    float max=0;
    for (std::size_t i=0;i<cells;++i) {
        need(std::isfinite(a[i]) && std::isfinite(b_[i]),"nonfinite fixture result");
        max=std::max(max,std::abs(a[i]-b_[i]));
    }
    need(max<=fixture_abs_budget,"packed/stock/reference fixture discrepancy");
    return max;
}
}

int main(int argc,char** argv) try {
    if (argc!=2) return 2;
    const std::string_view mode(argv[1]);
    if (mode!="--cpu-only" && mode!="--fixed-stock-packed-device") return 2;
    Fixture f;
    std::vector<float> want_full(cells),want_kept(cells),got(cells),actual_stock(cells);
    f.oracle(false,want_full); f.oracle(true,want_kept);
    if (mode=="--cpu-only") { std::cout<<"BFLA_PACKED_STOCK_CPU_ORACLE_PASS\n"; return 0; }
    need(!std::getenv("STRATA_HIP_PREFILL_FP32"),"nondefault stock route refused");
    Owner owner;
    const auto& fp=p::full;
    constexpr std::size_t kv_planes=p::tile_end*p::kv_width;
    Device<float> q(cells),published(cells),stock_output(cells),stock_score(fp.score_bytes/sizeof(float)*2),
          stock_work((fp.grouped_q_half_bytes+fp.projected_f32_bytes)/sizeof(float)+p::tile_rows*b::q_heads*3),
          score(fp.score_bytes/sizeof(float)),mass(p::tile_rows*b::q_heads),grouped(cells),tentative(cells);
    Device<std::int8_t> k(f.k.size()),v(f.v.size());
    Device<std::uint16_t> ks(f.ks.size()),vs(f.vs.size()),k_work(kv_planes),v_work(kv_planes),q_work(cells),
                          weight(fp.weight_half_bytes/sizeof(std::uint16_t));
    Device<b::Index> absolute(p::tile_end);
    Device<int> invalid(1);
    const b::Backing backing{{k.p,ks.p,k.n,ks.n},{v.p,vs.p,v.n,vs.n},p::tile_end};
    const p::Scratch ws{absolute.p,k_work.p,v_work.p,q_work.p,weight.p,score.p,mass.p,grouped.p,tentative.p,invalid.p};
    q.upload(f.q); k.upload(f.k); v.upload(f.v); ks.upload(f.ks); vs.upload(f.vs);
    const auto clocked=[](auto fn) {
        const auto start=std::chrono::steady_clock::now(); fn();
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
    };
    const auto stock_ns=clocked([&]{
        // score/2:1, kAttendResults (8MiB) and work_halves admit 128 queries
        // and the entire 512-row K/V product as one block on this fixture.
        strata::poly::attend_batch(owner.h,q.p,nullptr,nullptr,p::tile_begin,p::tile_rows,stock_score.p,stock_score.n,
            stock_work.p,stock_output.p,b::width,b::q_heads,b::kv_heads,1.f/16,owner.s,0,0,false,
            {k.p,ks.p},{v.p,vs.p},k_work.p,v_work.p,k_work.n);
        ok(hipStreamSynchronize(owner.s));
    });
    stock_output.download(actual_stock);
    const float stock_error=compare(actual_stock,want_full);
    const auto full_ns=clocked([&]{need(p::publish_fixed(owner.h,owner.s,backing,q.p,false,ws,published.p),"packed full refused");});
    published.download(got);
    const float parity=compare(got,actual_stock);
    const float full_error=compare(got,want_full);
    const auto kept_ns=clocked([&]{need(p::publish_fixed(owner.h,owner.s,backing,q.p,true,ws,published.p),"packed kept refused");});
    published.download(got);
    const float kept_error=compare(got,want_kept);
    std::cout<<"BFLA_PACKED_STOCK_DEVICE_PASS cells_per_route="<<cells<<" stock_max="<<stock_error
             <<" full_vs_stock_max="<<parity<<" full_vs_oracle_max="<<full_error<<" kept_vs_oracle_max="<<kept_error
             <<" stock_ns="<<stock_ns<<" packed_full_ns="<<full_ns<<" packed_kept_ns="<<kept_ns<<'\n';
    return 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
