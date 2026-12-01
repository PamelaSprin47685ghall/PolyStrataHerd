#include "p19_codec_activation.hpp"
#include "p19_restore_handoff.hpp"
#include "strata/poly/kernels.hpp"
#include <dobby.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace herd::leapquant::sage::probe {
namespace {
using S=Qwen35P19Observation;
using Q=S::Qwen;
namespace f=p19_canonical_finish;
constexpr auto P=S::lengths[S::start_past], M=S::lengths[S::start_matrix], R=S::lengths[S::gated];
constexpr auto C=S::lengths[S::proj], H=S::lengths[S::alpha];
constexpr auto eps=std::bit_cast<float>(std::uint32_t{0x358637bd});
constexpr double row_oracle_cap=2.e-6, matrix_delta_cap=2.8e-4; // fixed diagnostic, not model-quality gate
using Kernel=decltype(&strata::poly::gdn_step);
extern "C" void real_step(float*,float*,float*,const float*,const float*,float*,const float*,
    const float*,float*,int,int,int,int,float,void*,float*,std::size_t,unsigned)
    asm("__real__ZN6strata4poly8gdn_stepEPfS1_S1_PKfS3_S1_S3_S3_S1_iiiifPvS1_mj");
extern "C" void wrap_step(float*,float*,float*,const float*,const float*,float*,const float*,
    const float*,float*,int,int,int,int,float,void*,float*,std::size_t,unsigned)
    asm("__wrap__ZN6strata4poly8gdn_stepEPfS1_S1_PKfS3_S1_S3_S3_S1_iiiifPvS1_mj");
static_assert(std::is_same_v<Kernel,decltype(&wrap_step)>);
Kernel volatile linked_step=&strata::poly::gdn_step;
std::uintptr_t id(const void* p){return reinterpret_cast<std::uintptr_t>(p);}
const float* native_f32(const strata::poly::Dev& d){return static_cast<const float*>(d.p);}
void req(bool b,const char* x){if(!b)throw std::logic_error(x);}
void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
constexpr std::size_t bytes(std::size_t n){return n*sizeof(float);}
[[noreturn]] void stop(const char* x) noexcept {
    std::fprintf(stderr,"private canonical p19 fail-stop: %s\n",x);
    std::_Exit(3);
}
bool same(const float* a,const float* b,std::size_t n){
    return std::memcmp(a,b,bytes(n))==0;
}
struct Work {
    hipStream_t st;
    float* matrix=nullptr; float* qkv=nullptr; float* alpha=nullptr; float* beta=nullptr; float* gated=nullptr;
    float* decoded_host=nullptr;
    std::array<hipEvent_t,3> ev{};
    bool queued=false;
    explicit Work(hipStream_t s):st(s){}
    ~Work(){
        if(queued && hipStreamSynchronize(st)!=hipSuccess) stop("scratch retirement unknown");
        for(auto p:{matrix,qkv,alpha,beta,gated}) if(p)(void)hipFree(p);
        if(decoded_host)(void)hipHostFree(decoded_host);
        for(auto e:ev)if(e)(void)hipEventDestroy(e);
    }
    void allocate(){
        check(hipMalloc(&matrix,bytes(M))); check(hipMalloc(&qkv,bytes(C)));
        check(hipMalloc(&alpha,bytes(H))); check(hipMalloc(&beta,bytes(H))); check(hipMalloc(&gated,bytes(R)));
        check(hipHostMalloc(&decoded_host,bytes(M)));
        for(auto& e:ev) check(hipEventCreateWithFlags(&e,hipEventDisableTiming));
        req(ev[0]&&ev[1]&&ev[2]&&ev[0]!=ev[1]&&ev[0]!=ev[2]&&ev[1]!=ev[2],"event collision");
    }
    void transfer(float* to,const float* from,std::size_t n,hipMemcpyKind kind){
        queued=true;
        check(hipMemcpyAsync(to,from,bytes(n),kind,st));
    }
    void retire(std::size_t at){
        check(hipEventRecord(ev[at],st)); check(hipEventSynchronize(ev[at]));
        check(hipStreamSynchronize(st)); queued=false;
    }
};
struct Trial {
    Q& q; const P19CodecActivation::Controls& ctl; f::Scope scope;
    f::Gate gate;
    S::NativeGdn original=nullptr;
    bool selected=false,seen=false;
    P19CodecActivation::Receipt report;
    Trial(Q& model,const P19CodecActivation::Controls& c,int dev)
        :q(model),ctl(c),scope{id(&q),id(q.st_),id(q.blocks_[0].s),id(q.gated_),
            2,static_cast<std::uint32_t>(dev),0,19,1},gate(scope,true){}
    auto stream() const {return static_cast<hipStream_t>(q.st_);}
    void exact(const float* dev,const float* want,std::size_t n){
        std::vector<float> x(n);
        check(hipMemcpy(x.data(),dev,bytes(n),hipMemcpyDeviceToHost));
        req(same(x.data(),want,n),"live/independent artifact bytes differ");
    }
    void dispatch(Q* who,S::Block& b,int n) {
        req(who==&q && !selected && q.pos()==19 && id(q.st_)==scope.stream && b.gdn && n==1,
            "private GDN owner or scope lost");
        if(&b!=&q.blocks_[0]){original(who,b,n);return;}
        req(!seen && b.past==q.state_ && b.s==q.state_+P && id(b.s)==scope.matrix,
            "wrong canonical p19 state");
        check(hipStreamSynchronize(stream()));
        exact(b.past,ctl.native.data(),P);
        exact(b.s,ctl.native.data()+P,M);
        selected=true;
        original(who,b,n);
        selected=false;
        req(seen,"selected GDN skipped stock step");
    }
    void step(float* x,float* alpha,float* beta,const float* dt,const float* a,float* matrix,
              const float* z,const float* norm,float* out,int dim,int vh,int kh,int n,float e,
              void* st,float* snap,std::size_t stride,unsigned flags) {
        const auto& b=q.blocks_[0];
        req(selected && !seen && q.pos()==19 && st==q.st_ && x==q.qkv_ && alpha==q.alpha_ &&
            beta==q.beta_ && dt==native_f32(b.dt) && a==native_f32(b.a) && matrix==b.s && z==q.z_ &&
            norm==native_f32(b.o_norm) && out==q.gated_ && id(matrix)==scope.matrix && id(out)==scope.gated &&
            dim==128 && vh==32 && kh==16 && n==1 && e==eps && !snap && stride==q.rec_n_ && !flags,
            "wrong active GDN-step binding");
        seen=true;
        check(hipStreamSynchronize(stream()));
        const auto* frozen=ctl.native.data();
        for (const auto& [plane,source]:std::array<std::pair<S::Plane,const float*>,8>{{
                {S::proj,q.proj_},{S::z,z},{S::alpha,alpha},{S::beta,beta},{S::conv_weight,native_f32(b.conv)},
                {S::dt,dt},{S::a,a},{S::norm,norm}}})
            exact(source,frozen+S::offset(plane),S::lengths[plane]);
        exact(b.past,frozen+S::offset(S::end_past),P); // stock conv is already causal at p20

        Work w(stream());
        w.allocate();
        namespace ranges=p19_restore_handoff;
        const std::array<ranges::Region,10> all{{
            {id(w.matrix),bytes(M)},{id(w.qkv),bytes(C)},{id(w.alpha),bytes(H)},{id(w.beta),bytes(H)},
            {id(w.gated),bytes(R)},{id(matrix),bytes(M)},{id(x),bytes(C)},{id(alpha),bytes(H)},
            {id(beta),bytes(H)},{id(out),bytes(R)}}};
        for(std::size_t i=0;i<all.size();++i){
            req(ranges::room(all[i],all[i].bytes),"bad native/candidate workspace range");
            for(std::size_t j=0;j<i;++j)
                req(!ranges::overlap(all[i],all[j]),"native/candidate workspace aliases");
        }
        std::copy_n(ctl.decoded_matrix.data(),M,w.decoded_host);
        req(gate.begin_candidate(scope)==f::Decision::enqueue_candidate,"candidate start refused");
        w.transfer(w.matrix,w.decoded_host,M,hipMemcpyHostToDevice);
        w.transfer(w.qkv,x,C,hipMemcpyDeviceToDevice);
        w.transfer(w.alpha,alpha,H,hipMemcpyDeviceToDevice);
        w.transfer(w.beta,beta,H,hipMemcpyDeviceToDevice);
        w.retire(0);
        exact(w.matrix,ctl.decoded_matrix.data(),M);
        w.queued=true;
        real_step(w.qkv,w.alpha,w.beta,dt,a,w.matrix,z,norm,w.gated,128,32,16,1,eps,st,nullptr,0,0);
        check(hipGetLastError()); w.retire(1);
        report.canonical_matrix.resize(M); report.active_row.resize(R);
        check(hipMemcpy(report.canonical_matrix.data(),w.matrix,bytes(M),hipMemcpyDeviceToHost));
        check(hipMemcpy(report.active_row.data(),w.gated,bytes(R),hipMemcpyDeviceToHost));
        bool changed=false;
        for(std::size_t i=0;i<M;++i){
            const auto delta=std::abs(static_cast<double>(report.canonical_matrix[i])-frozen[S::offset(S::end_matrix)+i]);
            req(std::isfinite(delta)&&delta<=matrix_delta_cap,"candidate matrix diagnostic refused");
            changed|=delta!=0;
        }
        for(std::size_t i=0;i<R;++i)
            req(std::isfinite(report.active_row[i]) &&
                std::abs(report.active_row[i]-ctl.predicted_row[i])<=row_oracle_cap,
                "candidate row oracle diagnostic refused");
        req(changed && q.pos()==19 && q.st_==st && b.s==matrix && q.gated_==out &&
            gate.authorize_write({scope,id(w.ev[0]),id(w.ev[1]),true,true,true})==
            f::Decision::enqueue_canonical,"verified canonical write refused");
        w.transfer(matrix,w.matrix,M,hipMemcpyDeviceToDevice);
        w.transfer(out,w.gated,R,hipMemcpyDeviceToDevice);
        w.retire(2);
        exact(matrix,report.canonical_matrix.data(),M);
        std::vector<float> canonical_row(R);
        check(hipMemcpy(canonical_row.data(),out,bytes(R),hipMemcpyDeviceToHost));
        req(same(canonical_row.data(),report.active_row.data(),R),"canonical gated readback mismatch");
        req(gate.retire_write({scope,id(w.ev[2]),true})==f::Decision::continue_native,
            "canonical write did not retire");
        report.active_row=std::move(canonical_row);
        report.events={id(w.ev[0]),id(w.ev[1]),id(w.ev[2])};
        // The returning stock GDN invokes its own W_o using this gated_.
    }
};
Trial* active=nullptr;
bool installed=false;
void gdn_hook(Q* q,S::Block& b,int n) {
    if(!active)stop("GDN out of private transaction");
    try { active->dispatch(q,b,n); } catch(const std::exception& e){stop(e.what());}
      catch(...){stop("unknown GDN failure");}
}
extern "C" void wrap_step(float* x,float* alpha,float* beta,const float* dt,const float* a,float* matrix,
    const float* z,const float* norm,float* out,int dim,int vh,int kh,int n,float eps_arg,void* st,
    float* snap,std::size_t stride,unsigned flags) {
    if(!active || !active->selected){
        real_step(x,alpha,beta,dt,a,matrix,z,norm,out,dim,vh,kh,n,eps_arg,st,snap,stride,flags);
        return;
    }
    try { active->step(x,alpha,beta,dt,a,matrix,z,norm,out,dim,vh,kh,n,eps_arg,st,snap,stride,flags); }
    catch(const std::exception& e){stop(e.what());} catch(...){stop("unknown step failure");}
}
void prepare(Trial& t){
#if !defined(__x86_64__) || !defined(__GXX_ABI_VERSION) || !defined(__linux__)
#error Private activation requires Linux x86-64 Itanium ABI
#endif
    const auto method=&Q::gdn;
    struct Encoding{std::uintptr_t addr;std::ptrdiff_t shift;} m{};
    static_assert(sizeof(m)==sizeof(method));
    std::memcpy(&m,&method,sizeof(m));
    auto* native=reinterpret_cast<void*>(m.addr);
    const auto* text=reinterpret_cast<const unsigned char*>(native);
    req(!active&&!installed&&m.addr&&!(m.addr&1)&&!m.shift&&linked_step==&wrap_step&&
        &real_step!=&wrap_step&&std::all_of(text,text+16,[](unsigned char x){return x==0x90;}),
        "unqualified exact GDN hook/wrap");
    void* orig=nullptr;
    installed=true;
    if(DobbyHook(native,reinterpret_cast<void*>(&gdn_hook),&orig)!=0 || !orig||orig==native||
       orig==reinterpret_cast<void*>(&gdn_hook)||orig==reinterpret_cast<void*>(&wrap_step)||
       orig==reinterpret_cast<void*>(&real_step))stop("original GDN hook refused");
    t.original=reinterpret_cast<S::NativeGdn>(orig);
}
} // namespace

P19CodecActivation::Receipt P19CodecActivation::run_once(Q& q,const Controls& c){
    int dev=-1;
    check(hipGetDevice(&dev));
    const auto& o=q.opt_;
    req(dev==0 && q.device_==dev && q.pos()==19 && c.token==13 && q.st_ &&
        q.blocks_.size()==40 && q.blocks_[0].gdn && q.state_ && q.rec_n_==30*(P+M) && q.state_n_>=q.rec_n_ &&
        q.blocks_[0].past==q.state_ && q.blocks_[0].s==q.state_+P && q.n_vocab()==248320 &&
        q.s_dim_==128 && q.k_heads_==16 && q.v_heads_==32 && q.conv_dim_==8192 &&
        q.rms_eps_==eps && !q.gdn_mma_.enabled() && q.sequences()==1 && q.max_context()==128 &&
        q.max_rows()==128 && !q.rows_of_ && !q.recording_ && !q.snap_bits_ && !q.win_ &&
        !q.next_ && !q.split_ && !q.draft_ && !q.kv_ring() && q.images_.empty() &&
        !o.batch && !o.graphs && !o.draft && o.window==1 && o.prompt_batch==128 &&
        o.kv_format==strata::poly::KvFmt::kQ8_0 && o.kv_grow && !o.kv_resident &&
        !o.expert_swaps && o.cpu_share==0 && q.cached_experts()==9500 && q.expert_cap_==9500 &&
        q.freeze_experts_ && c.native.size()==S::offset(S::count) &&
        c.decoded_matrix.size()==M && c.predicted_row.size()==R,"unsupported private activation profile or controls");
    hipStreamCaptureStatus capture{};
    check(hipStreamIsCapturing(static_cast<hipStream_t>(q.st_),&capture));
    req(capture==hipStreamCaptureStatusNone,"activation forbids graph capture");
    Trial t(q,c,dev);
    prepare(t);
    active=&t;
    try {
        q.eval(&c.token,1,false);
        check(hipStreamSynchronize(t.stream()));
        req(q.pos()==20 && t.seen && !t.selected && q.st_==reinterpret_cast<void*>(t.scope.stream) &&
            q.blocks_[0].past==q.state_ && q.blocks_[0].s==q.state_+P &&
            id(q.blocks_[0].s)==t.scope.matrix &&
            t.gate.finish(t.scope,20,true,true)==f::Decision::accepted,"outer canonical p20 not accepted");
        t.report.canonical_past.resize(P);
        check(hipMemcpy(t.report.canonical_past.data(),q.blocks_[0].past,bytes(P),hipMemcpyDeviceToHost));
        std::vector<float> canonical_end_matrix(M);
        check(hipMemcpy(canonical_end_matrix.data(),q.blocks_[0].s,bytes(M),hipMemcpyDeviceToHost));
        req(same(t.report.canonical_past.data(),c.native.data()+S::offset(S::end_past),P) &&
            same(canonical_end_matrix.data(),t.report.canonical_matrix.data(),M),
            "outer canonical state changed after commit");
        t.report.canonical_matrix=std::move(canonical_end_matrix);
        active=nullptr;
        return std::move(t.report);
    } catch(const std::exception& e){stop(e.what());} catch(...){stop("unknown outer failure");}
}

} // namespace herd::leapquant::sage::probe
