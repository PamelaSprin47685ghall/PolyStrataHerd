// Standalone experiment driver; do not link product main/module registrar.
// Link with the exact --wrap gate symbol recorded in the companion note.
#include "native_long_input.hpp"
#include "qwen35_actual_sparse_capture.hpp"
#include <strata/poly/kernels.hpp>
#ifndef HERD_BFLA_Q400_CONTROL
#include <dobby.h>
#endif
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <unistd.h>

extern char** environ;
#ifndef HERD_BFLA_Q400_CONTROL
extern "C" void __real__ZN6strata4poly11mul_sigmoidEPfPKfiiibPv(
    float*,const float*,int,int,int,bool,void*);
#endif
namespace {
using namespace herd::bfla_v2::stage3;
using namespace herd::bfla_v2::stage3::pregate;
using namespace herd::kv::p1_native_long;
using namespace strata::poly;
namespace trial=herd::bfla_v2::stage3::actual_sparse_shadow;
using Phase=herd::bfla_v2::stage1::Phase;
using Q=Qwen35;
using B=Q::Block;
using Attend=void(*)(Q*,B&,int,std::int64_t,int);
using Store=void(*)(Q*,B&,std::int64_t,int);
constexpr unsigned fixed_experts=9200, prompt_count=trial::prompt_rows, selected_layer=trial::layer;
constexpr std::uint64_t fixed_fingerprint=0x73f0fcdbcfa784f5ULL;
constexpr std::string_view prompt_sha="fd6be47688cd2bc478717cc4b478a077811b76fceb30eeb0935aa20074aa0feb";
constexpr std::string_view forced_sha="320bca5b5be024f00c8abe4789e227867b2113aad61c83a7359f9ea132221707";
constexpr std::string_view prompt_le="4ae58f04b19cd0836d5aeec1b6a49720b4a7c912a966cebc4d598cd9d68122c6";
constexpr std::string_view forced_le="d98207304d087f0274c4566686c6bcc1d1226dda7997d58a6674e2e60db4471a";
#ifndef HERD_BFLA_Q400_CONTROL
Attend original_attend=nullptr;
Store original_store=nullptr;
#endif

void hip_check(hipError_t err) {
    if (err!=hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}

std::uint64_t attest(const Q& q) {
    int device=-1;
    hip_check(hipGetDevice(&device));
    const auto& o=q.opt_;
    if (device!=0 || q.device_!=0 || !q.freeze_experts_ || q.expert_cap_!=fixed_experts ||
        q.total_experts()!=10240 || q.cached_experts()!=fixed_experts || q.n_vocab()!=248320 ||
        q.n_layer_!=40 || q.n_attn_!=10 || q.n_gdn_!=30 || q.row_bytes()!=10880 ||
        o.prompt_batch!=128 || o.expert_swaps || o.cpu_share!=0)
        throw std::logic_error("Stage3 wrong effective Sage expert/device/layout profile");
    std::uint64_t h=14695981039346656037ULL;
    unsigned n=0;
    for (std::size_t il=0;il<q.layers_.size();++il)
        for (std::size_t expert=0;expert<q.layers_[il].slot.size();++expert)
            if (q.layers_[il].slot[expert]) {
                for (const auto v:{il,expert}) h=(h^static_cast<std::uint32_t>(v))*1099511628211ULL;
                ++n;
            }
    if (n!=fixed_experts || h!=fixed_fingerprint)
        throw std::logic_error("Stage3 effective expert placement differs from fixed 9200 profile");
    return h;
}
#ifndef HERD_BFLA_Q400_CONTROL
struct Session {
    Q& engine;
    trial::Replay replay;
    std::optional<trial::NativeCapture> scope;
    Phase phase=Phase::prompt;
    int begin=0,rows=0,layer=0;
    unsigned accepted=0;
    B* block=nullptr;
    explicit Session(Q& q):engine(q),replay(&q,q.st_) {}
    void attention(Q* q,B& b,int il,std::int64_t pos,int n) {
        if (q!=&engine || pos!=begin || n!=rows || block || scope || il<3 || il>39 ||
            il%4!=3 || &b!=&q->blocks_.at(static_cast<std::size_t>(il)) || b.gdn)
            throw std::logic_error("q400 unexpected native attention");
        replay.attend(&b,il,begin,rows,[&] {
            block=&b;
            layer=il;
            if (phase==Phase::prompt && pos==static_cast<int>(trial::first) && il==trial::layer)
                scope.emplace(*q,b,il,begin,rows);
            original_attend(q,b,il,pos,n);
            if (scope) { scope->finish(); scope.reset(); }
            block=nullptr;
            layer=0;
        });
    }
    void store(Q* q,B& b,std::int64_t pos,int n) {
        if (q!=&engine || &b!=block || pos!=begin || n!=rows)
            throw std::logic_error("q400 unexpected native store");
        const auto native=[&]{ original_store(q,b,pos,n); };
        if (scope) return scope->selected_store(*q,b,begin,rows,replay,native);
        replay.store(&b,layer,begin,rows,native,
            [&](float* dst,std::size_t extent) {
                if (!q->k_ || extent!=static_cast<std::size_t>(n)*herd::bfla_v2::stage1::Shadow::key_width)
                    throw std::logic_error("q400 incorrect historical Stage1 K tile");
                hip_check(hipStreamSynchronize(static_cast<hipStream_t>(q->st_)));
                hip_check(hipMemcpy(dst,q->k_,extent*sizeof(float),hipMemcpyDeviceToHost));
            },[]() -> trial::d::Frame { throw std::logic_error("unexpected q400 capture"); });
    }
    void gate(float* out,const float* g,int dim,int r,int step,bool one,void* stream) {
        const auto forward=[&]{ __real__ZN6strata4poly11mul_sigmoidEPfPKfiiibPv(out,g,dim,r,step,one,stream); };
        if (!scope) return forward();
        scope->original_gate({out,g,dim,r,step,one,stream},replay,forward);
    }
    void eval(bool prompt,const std::int32_t* ids,int n,bool logits) {
        if (!ids || block || scope || engine.pos()!=begin)
            throw std::logic_error("q400 unexpected eval start");
        rows=n;
        phase=prompt?Phase::prompt:Phase::forced;
        auto report=replay.eval(phase,begin,n,[&]{ engine.eval(ids,n,logits); },[&]{
            hip_check(hipStreamSynchronize(static_cast<hipStream_t>(engine.st_)));
            attest(engine);
            return engine.pos();
        });
        if (block || scope || (prompt && begin==static_cast<int>(trial::first))!=report.has_value())
            throw std::logic_error("q400 bad capture count");
        if (report) {
            ++accepted;
            const auto& r=*report;
            std::cout<<std::setprecision(21)<<"BFLA_Q400_OBS layer=3 begin=384 rows=128 query=400"
                <<" staged_exclusive="<<r.shadow.copied_exclusive<<" causal_exclusive="<<r.shadow.causal_exclusive
                <<" protected_start="<<r.shadow.protected_start<<" omitted_rows=128 forced_captures=0"
                <<" spans=";
            for (const auto span:r.shadow.selected) std::cout<<span.block<<':'<<span.first<<':'<<span.exclusive<<',';
            std::cout<<" native_max_abs="<<r.native_vs_cpu_full.max_abs<<" native_rms="<<r.native_vs_cpu_full.rms
                <<" kept_max_abs="<<r.kept_vs_cpu_full.max_abs<<" kept_rms="<<r.kept_vs_cpu_full.rms<<" omitted_mass=";
            for (auto m:r.shadow.omitted) std::cout<<m<<',';
            std::cout<<std::endl;
        }
        begin+=n;
    }
};
Session* active=nullptr;
void hook_attn(Q* q,B& b,int layer,std::int64_t pos,int n) {
    if (!active || !original_attend) throw std::logic_error("Stage3 no private attention scope");
    active->attention(q,b,layer,pos,n);
}
void hook_store(Q* q,B& b,std::int64_t pos,int n) {
    if (!active || !original_store) throw std::logic_error("Stage3 no private store scope");
    active->store(q,b,pos,n);
}

template<typename PMF> void* address(PMF f) {
#if !defined(__x86_64__) || !defined(__GXX_ABI_VERSION) || !defined(__linux__)
#error Private Stage3 currently requires Linux x86-64 Itanium C++ ABI
#endif
    struct Encoding { std::uintptr_t entry; std::ptrdiff_t adjust; } x{};
    static_assert(sizeof(x)==sizeof(f));
    std::memcpy(&x,&f,sizeof(x));
    if (!x.entry || (x.entry&1) || x.adjust) throw std::logic_error("Stage3 invalid native hook resolution");
    return reinterpret_cast<void*>(x.entry);
}
void install_exclusive() {
    const std::array<void*,2> target{address(&Q::attn),address(&Q::attn_store)};
    const std::array<void*,2> replacement{reinterpret_cast<void*>(&hook_attn),reinterpret_cast<void*>(&hook_store)};
    const auto gate=reinterpret_cast<void*>(&__real__ZN6strata4poly11mul_sigmoidEPfPKfiiibPv);
    if (!gate || target[0]==target[1] || replacement[0]==replacement[1] ||
        target[0]==gate || target[1]==gate || replacement[0]==gate || replacement[1]==gate ||
        std::any_of(target.begin(),target.end(),[&](auto t){
            return std::find(replacement.begin(),replacement.end(),t)!=replacement.end();}))
        throw std::logic_error("Stage3 overlapping private targets");
    std::array<void*,2> from{};
    for (std::size_t i=0;i<target.size();++i)
        if (DobbyHook(target[i],replacement[i],&from[i]) || !from[i] || from[i]==gate ||
            std::find(target.begin(),target.end(),from[i])!=target.end() ||
            std::find(replacement.begin(),replacement.end(),from[i])!=replacement.end() ||
            (i&&from[i]==from[0])) {
            std::fputs("Stage3 partial install failure; terminating private process\n",stderr);
            std::_Exit(1);
        }
    original_attend=reinterpret_cast<Attend>(from[0]);
    original_store=reinterpret_cast<Store>(from[1]);
}

#endif // !HERD_BFLA_Q400_CONTROL

void preflight_env() {
    bool locked=false;
    for (const char*const* p=environ;*p;++p) {
        const std::string_view e(*p);
        if (e=="STRATA_GPU_EXPERTS=9200") {
            if (locked) throw std::invalid_argument("duplicate expert pin");
            locked=true;
        } else if (e.substr(0,7)=="STRATA_" || e.substr(0,5)=="HERD_" ||
                   e.substr(0,11)=="LD_PRELOAD=" || e.substr(0,9)=="LD_AUDIT=")
            throw std::invalid_argument("unexpected Stage3 environment option");
    }
    if (!locked) throw std::invalid_argument("require STRATA_GPU_EXPERTS=9200");
}
} // namespace

#ifndef HERD_BFLA_Q400_CONTROL
extern "C" void __wrap__ZN6strata4poly11mul_sigmoidEPfPKfiiibPv(
    float* out,const float* g,int dim,int rows,int stride,bool one,void* stream) {
    if (active) return active->gate(out,g,dim,rows,stride,one,stream);
    __real__ZN6strata4poly11mul_sigmoidEPfPKfiiibPv(out,g,dim,rows,stride,one,stream);
}

#endif

int main(int argc,char** argv) try {
    if (argc!=9 || std::string_view(argv[1])!="--model" || std::string_view(argv[3])!="--prompt" ||
        std::string_view(argv[5])!="--forced" || std::string_view(argv[7])!="--out")
        throw std::invalid_argument("expected --model FILE --prompt EXPOSED8160.csv --forced FORCED32.csv --out FRESH");
    for (int i:{2,4,6,8}) {
        const std::string_view x(argv[i]);
        if (x.empty() || x.substr(0,2)=="--" || x.find_first_of("\r\n")!=std::string_view::npos)
            throw std::invalid_argument("unexpected Stage3 pathname");
    }
    preflight_env();
    const auto prompt=read_tokens(argv[4],prompt_count,prompt_sha);
    const auto forced=read_tokens(argv[6],forced_count,forced_sha);
    if (prompt.ids_le32_sha256!=prompt_le || forced.ids_le32_sha256!=forced_le)
        throw std::invalid_argument("parsed long fixture digest mismatch");
    const auto fd=::open(argv[8],O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
    if (fd<0) throw std::runtime_error("cannot reserve fresh output");
    auto* raw=::fdopen(fd,"wb");
    if (!raw) { (void)::close(fd); throw std::runtime_error("cannot create output stream"); }
    const auto close=[](FILE* f){ (void)std::fclose(f); };
    std::unique_ptr<FILE,decltype(close)> out(raw,close);
    Options o;
    o.model=argv[2]; o.kv_format=KvFmt::kQ8_0; o.batch=0; o.max_context=8192; o.prompt_batch=128;
    o.kv_grow=false; o.kv_resident=0; o.graphs=false; o.window=1; o.draft=false;
    o.cpu_share=0; o.expert_swaps=0; o.vram_reserve_mib=1024;
    auto engine=Engine::open(o);
    auto* q=dynamic_cast<Q*>(engine.get());
    if (!q || q->pos()!=0) throw std::logic_error("expected fresh native Qwen35");
    const auto fnv=attest(*q);
    // Validate the selected actual post-load layout/dispatch before patching.
    (void)native_call(*q,q->blocks_.at(selected_layer),selected_layer,0,128,0);
    std::cout << "BFLA_Q400_READY experts=9200 fnv=" << std::hex << fnv << std::dec
              << " prompt_sha=" << prompt.raw_sha256 << " forced_sha=" << forced.raw_sha256
              << " prompt_le32=" << prompt.ids_le32_sha256 << " forced_le32=" << forced.ids_le32_sha256 << std::endl;

#ifndef HERD_BFLA_Q400_CONTROL
    install_exclusive();
    Session session(*q);
    struct Active {
        explicit Active(Session& s) { active=&s; }
        ~Active() { active=nullptr; }
    } guard(session);
#else
    std::int64_t control_position=0;
#endif
    unsigned samples=0;
    const auto eval=[&](bool capture,const std::int32_t* ids,int rows,bool logits) {
#ifndef HERD_BFLA_Q400_CONTROL
        session.eval(capture,ids,rows,logits);
#else
        if (engine->pos()!=control_position || !ids ||
            (capture!=(control_position<prompt_count)) || (!capture && rows!=1))
            throw std::logic_error("unexpected original control eval schedule");
        engine->eval(ids,rows,logits);
        control_position+=rows;
        if (engine->pos()!=control_position) throw std::logic_error("original control position mismatch");
        attest(*q);
#endif
        if (!logits) return;
        const auto* row=engine->logits();
        if (!row || !std::all_of(row,row+vocab,[](float x){ return std::isfinite(x); }) ||
            std::fwrite(row,sizeof(float),vocab,out.get())!=vocab)
            throw std::runtime_error("missing or invalid original logits");
        ++samples;
    };
    std::size_t pos=0;
    for (const auto chunk:trial::prompt_partition()) {
        eval(true,prompt.ids.data()+pos,static_cast<int>(chunk),pos+chunk==prompt.ids.size());
        pos+=chunk;
    }
    for (const auto& tok:forced.ids) eval(false,&tok,1,true);
#ifndef HERD_BFLA_Q400_CONTROL
    if (session.accepted!=1) throw std::runtime_error("q400 missing sole accepted observation");
#endif
    if (pos!=prompt_count || samples!=33 || engine->pos()!=8192 || std::fclose(out.release()))
        throw std::runtime_error("incomplete original replay");
    std::cout << "BFLA_Q400_DONE pos=8192 samples=33 bytes=" << samples*vocab*sizeof(float) << std::endl;
    return 0;
} catch(const std::exception& e) { std::cerr << "BFLA Stage3 replay: " << e.what() << '\n'; return 1; }
