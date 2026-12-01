// Standalone experiment driver; do not link product main/module registrar.
// Link with the exact --wrap gate symbol recorded in the companion note.
#include "native_long_input.hpp"
#include "qwen35_stage3_pregate.hpp"
#include <strata/poly/kernels.hpp>
#ifndef HERD_BFLA_STAGE3_NATIVE_CONTROL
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
#ifndef HERD_BFLA_STAGE3_NATIVE_CONTROL
extern "C" void __real__ZN6strata4poly11mul_sigmoidEPfPKfiiibPv(
    float*,const float*,int,int,int,bool,void*);
#endif
namespace {
using namespace herd::bfla_v2::stage3;
using namespace herd::bfla_v2::stage3::pregate;
using namespace herd::kv::p1_native_long;
using namespace strata::poly;
using Q=Qwen35;
using B=Q::Block;
using Attend=void(*)(Q*,B&,int,std::int64_t,int);
using Store=void(*)(Q*,B&,std::int64_t,int);
constexpr unsigned fixed_experts=9200, prompt_count=58, selected_layer=3;
constexpr std::uint64_t fixed_fingerprint=0x73f0fcdbcfa784f5ULL;
constexpr std::string_view prompt_sha="9163f015ce3dbbe42aaf3c7da1a0380bff179baeb36f480532b65102c0b93895";
constexpr std::string_view forced_sha="65d65429df12e25abc12305c266617ca72cb9dd0db290bfe74cb4346ca100e04";
#ifndef HERD_BFLA_STAGE3_NATIVE_CONTROL
Attend original_attend=nullptr;
Store original_store=nullptr;
#endif

void hip_check(hipError_t err) {
    if (err!=hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}

template<class T,class Container> void copy(const T* src,Container& dst) {
    hip_check(hipMemcpy(dst.data(),src,dst.size()*sizeof(T),hipMemcpyDeviceToHost));
}
template<class Container> auto digest(const Container& a) {
    return sha256({reinterpret_cast<const char*>(a.data()),a.size()*sizeof(typename Container::value_type)});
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
#ifndef HERD_BFLA_STAGE3_NATIVE_CONTROL
struct Receipt {
    Route route;
    unsigned sample, rows;
    Difference delta;
    std::array<std::string,6> hashes;
};

Receipt observe(const Packet& p) {
    if (p.sample>=prompt_count || p.read_only_q8.ready_exclusive!=p.sample+1)
        throw std::logic_error("Stage3 candidate exceeded bounded short-fixture capture");
    const auto stream=static_cast<hipStream_t>(const_cast<void*>(p.stream));
    hip_check(hipPeekAtLastError());
    // The actual read is enqueued ahead of this gate call; its output is not
    // yet gated. Fence first, then use bounded synchronous read-only copies.
    // No engine work buffer is lent to the comparator or modified by it.
    hip_check(hipStreamSynchronize(stream));
    Query query{};
    PreGate measured{}, as_reference{};
    copy(p.query,query);
    copy(p.native_pre_gate,measured);
    const auto& device=p.read_only_q8;
    std::vector<std::int8_t> k(device.key.code_count),v(device.value.code_count);
    std::vector<std::uint16_t> ks(device.key.scale_count),vs(device.value.scale_count);
    copy(device.key.codes,k);
    copy(device.key.scales,ks);
    copy(device.value.codes,v);
    copy(device.value.scales,vs);
    const Backing host{{k.data(),ks.data(),k.size(),ks.size()},
                       {v.data(),vs.data(),v.size(),vs.size()},device.ready_exclusive};
    const auto visible=host.ready_exclusive;
    std::vector<herd::bfla_v2::stage2::Occupancy> spans{{0,0,visible}}; // one clipped 128-token block
    const auto coverage=evaluate_full(host,query,p.sample,128,spans,as_reference);
    if (coverage.first || coverage.exclusive!=visible || coverage.rows_per_head!=visible)
        throw std::logic_error("Stage3 failed same-backing causal comparison");
    return {p.route,p.sample,p.rows,compare_pre_gate(measured,as_reference),
            {digest(query),digest(measured),digest(k),digest(ks),digest(v),digest(vs)}};
}

struct Session {
    Q& engine;
    bool in_eval=false,prompt=false;
    std::int64_t begin=0,sample=0;
    int rows=0;
    std::optional<Scope> scope;
    std::optional<Receipt> pending;
    explicit Session(Q& q):engine(q) {}
    void attention(Q* q,B& b,int layer,std::int64_t pos,int n) {
        if (q!=&engine || !in_eval || pos!=begin || n!=rows || scope)
            throw std::logic_error("Stage3 unexpected native attention dispatch");
        if (!prompt || layer!=static_cast<int>(selected_layer))
            return original_attend(q,b,layer,pos,n);
        if (pending) throw std::logic_error("Stage3 repeated selected layer");
        scope.emplace(native_call(*q,b,layer,pos,n,sample));
        try {
            original_attend(q,b,layer,pos,n);
            scope->finish();
            scope.reset();
        } catch(...) { scope.reset(); pending.reset(); throw; }
    }
    void store(Q* q,B& b,std::int64_t pos,int n) {
        if (q!=&engine || !in_eval || pos!=begin || n!=rows)
            throw std::logic_error("Stage3 unexpected store dispatch");
        if (!scope) return original_store(q,b,pos,n);
        scope->store(q,&b,static_cast<unsigned>(pos),static_cast<unsigned>(n),
                     [&]{ original_store(q,b,pos,n); });
    }
    void gate(float* out,const float* g,int dim,int r,int step,bool one,void* stream) {
        const auto forward=[&]{ __real__ZN6strata4poly11mul_sigmoidEPfPKfiiibPv(out,g,dim,r,step,one,stream); };
        if (!scope) return forward();
        scope->gate({out,g,dim,r,step,one,stream},[&](const auto& p){ pending=observe(p); },forward);
    }
    void eval(bool capture,const std::int32_t* ids,int n,bool logits) {
        if (in_eval || scope || pending || !ids || (capture && !((begin==0&&n==57)||(begin==57&&n==1))) ||
            (!capture && (begin<prompt_count || begin>=static_cast<std::int64_t>(prompt_count+forced_count) || n!=1)))
            throw std::logic_error("unexpected private Stage3 eval schedule");
        rows=n;
        prompt=capture;
        sample=begin==0 ? 30 : begin; // staged q=30 must not read cached rows 31..56
        in_eval=true;
        try {
            engine.eval(ids,n,logits);
            if (engine.pos()!=begin+n || capture!=pending.has_value())
                throw std::logic_error("Stage3 native eval receipt mismatch");
            attest(engine);
            if (pending) {
                const auto& r=*pending;
                std::cout << "BFLA_STAGE3_NATIVE layer=3 pos=" << begin << " rows=" << r.rows
                    << " query=" << r.sample << " visible=" << r.sample+1
                    << " route=" << (r.route==Route::short_q8?"short_q8":"staged_q8_f16_work")
                    << std::setprecision(17) << " max_abs=" << r.delta.max_abs << " rms=" << r.delta.rms
                    << " q_sha=" << r.hashes[0] << " native_pre_gate_sha=" << r.hashes[1]
                    << " k_codes_sha=" << r.hashes[2] << " k_scales_sha=" << r.hashes[3]
                    << " v_codes_sha=" << r.hashes[4] << " v_scales_sha=" << r.hashes[5] << std::endl;
            }
            begin+=n;
            in_eval=false;
            pending.reset();
        } catch(...) { scope.reset(); pending.reset(); in_eval=false; throw; }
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

#endif // !HERD_BFLA_STAGE3_NATIVE_CONTROL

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

#ifndef HERD_BFLA_STAGE3_NATIVE_CONTROL
extern "C" void __wrap__ZN6strata4poly11mul_sigmoidEPfPKfiiibPv(
    float* out,const float* g,int dim,int rows,int stride,bool one,void* stream) {
    if (active) return active->gate(out,g,dim,rows,stride,one,stream);
    __real__ZN6strata4poly11mul_sigmoidEPfPKfiiibPv(out,g,dim,rows,stride,one,stream);
}

#endif

int main(int argc,char** argv) try {
    if (argc!=9 || std::string_view(argv[1])!="--model" || std::string_view(argv[3])!="--prompt" ||
        std::string_view(argv[5])!="--forced" || std::string_view(argv[7])!="--out")
        throw std::invalid_argument("expected --model FILE --prompt STAGED58.csv --forced FORCED32.csv --out FRESH");
    for (int i:{2,4,6,8}) {
        const std::string_view x(argv[i]);
        if (x.empty() || x.substr(0,2)=="--" || x.find_first_of("\r\n")!=std::string_view::npos)
            throw std::invalid_argument("unexpected Stage3 pathname");
    }
    preflight_env();
    const auto prompt=read_tokens(argv[4],prompt_count,prompt_sha);
    const auto forced=read_tokens(argv[6],forced_count,forced_sha);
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
    (void)native_call(*q,q->blocks_.at(selected_layer),selected_layer,0,57,30);
    std::cout << "BFLA_STAGE3_NATIVE_READY experts=9200 fnv=" << std::hex << fnv << std::dec
              << " prompt_sha=" << prompt.raw_sha256 << " forced_sha=" << forced.raw_sha256 << std::endl;

#ifndef HERD_BFLA_STAGE3_NATIVE_CONTROL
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
#ifndef HERD_BFLA_STAGE3_NATIVE_CONTROL
        session.eval(capture,ids,rows,logits);
#else
        if (engine->pos()!=control_position || !ids ||
            (capture && !((control_position==0&&rows==57)||(control_position==57&&rows==1))) ||
            (!capture && (control_position<prompt_count ||
                          control_position>=static_cast<std::int64_t>(prompt_count+forced_count) || rows!=1)))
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
    eval(true,prompt.ids.data(),57,false);
    eval(true,&prompt.ids.back(),1,true);
    for (const auto& tok:forced.ids) eval(false,&tok,1,true);
    if (samples!=33 || engine->pos()!=90 || std::fclose(out.release()))
        throw std::runtime_error("incomplete original replay");
    std::cout << "BFLA_STAGE3_NATIVE_DONE pos=90 samples=33 bytes=" << samples*vocab*sizeof(float) << std::endl;
    return 0;
} catch(const std::exception& e) { std::cerr << "BFLA Stage3 replay: " << e.what() << '\n'; return 1; }
