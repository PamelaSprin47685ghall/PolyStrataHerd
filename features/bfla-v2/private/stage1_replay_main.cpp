// Private non-serving Sage observer. No runtime module selectors are linked.
#include "native_long_input.hpp"
#include "qwen35_stage1_tracepoint.hpp"
#include "stage1_replay_protocol.hpp"
#include <dobby.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <memory>
#include <string_view>
#include <unistd.h>

extern char** environ;
namespace {
using namespace strata::poly;
using namespace herd::kv::p1_native_long;
using namespace herd::bfla_v2::stage1;
using Qwen = Qwen35Tracepoint::Qwen;
using Block = Qwen35Tracepoint::Block;
Qwen35Tracepoint* active = nullptr;

void attend_hook(Qwen* q,Block& b,int layer,std::int64_t pos,int n) {
    if (!active) throw std::logic_error("BFLA attention outside private replay");
    active->attend(q,b,layer,pos,n);
}
void store_hook(Qwen* q,Block& b,std::int64_t pos,int n) {
    if (!active) throw std::logic_error("BFLA store outside private replay");
    active->store(q,b,pos,n);
}

template<typename Member>
void* native_address(Member method) {
#if !defined(__x86_64__) || !defined(__GXX_ABI_VERSION) || !defined(__linux__)
#error BFLA private hook resolution requires the pinned Linux x86-64 Itanium C++ ABI
#endif
    struct Encoding { std::uintptr_t code; std::ptrdiff_t adjust; } value{};
    static_assert(sizeof(value)==sizeof(method));
    std::memcpy(&value,&method,sizeof(value));
    if (!value.code || (value.code & 1) || value.adjust)
        throw std::runtime_error("unexpected virtual/adjusted private hook target");
    return reinterpret_cast<void*>(value.code);
}

struct Originals {
    Qwen35Tracepoint::NativeAttention attention;
    Qwen35Tracepoint::NativeStore store;
};

Originals install_private_hooks() {
    const std::array<void*,2> target{native_address(&Qwen::attn),native_address(&Qwen::attn_store)};
    const std::array<void*,2> replacement{reinterpret_cast<void*>(&attend_hook),reinterpret_cast<void*>(&store_hook)};
    if (target[0]==target[1] || replacement[0]==replacement[1] ||
        target[0]==replacement[0] || target[0]==replacement[1] ||
        target[1]==replacement[0] || target[1]==replacement[1])
        throw std::runtime_error("BFLA hook targets are not exclusive");
    std::array<void*,2> origin{};
    for (std::size_t i=0;i<target.size();++i) {
        if (DobbyHook(target[i],replacement[i],&origin[i]) != 0 || !origin[i] ||
            origin[i]==target[0] || origin[i]==target[1] ||
            origin[i]==replacement[0] || origin[i]==replacement[1] ||
            (i && origin[i]==origin[0])) {
            // Do not unwind through unknown or partially installed code.
            std::fputs("BFLA private hook installation failed; terminating isolated image\n",stderr);
            std::_Exit(1);
        }
    }
    return {reinterpret_cast<Qwen35Tracepoint::NativeAttention>(origin[0]),
            reinterpret_cast<Qwen35Tracepoint::NativeStore>(origin[1])};
}

unsigned pinned_experts() {
    constexpr std::string_view prefix="STRATA_GPU_EXPERTS=";
    unsigned n=0;
    for (const char* const* p=environ;*p;++p) {
        const std::string_view e=*p;
        if (e.substr(0,prefix.size())==prefix) {
            if (n || !uint_canonical(e.substr(prefix.size()),n) || !n || n>10240)
                throw std::runtime_error("invalid STRATA_GPU_EXPERTS");
        } else if (e.substr(0,7)=="STRATA_" || e.substr(0,5)=="HERD_")
            throw std::runtime_error("BFLA rejects all other STRATA_/HERD_ options");
    }
    if (!n) throw std::runtime_error("require one STRATA_GPU_EXPERTS pin");
    return n;
}

void run(int argc,char** argv) {
    constexpr std::array<std::string_view,6> names{"--model","--prompt","--prompt-sha256","--forced","--forced-sha256","--out"};
    std::array<std::string_view,names.size()> values{};
    if (argc!=static_cast<int>(2*names.size()+1))
        throw std::runtime_error("require --model FILE --prompt FILE --prompt-sha256 SHA --forced FILE --forced-sha256 SHA --out FILE");
    for (int i=1;i<argc;i+=2) {
        const auto it=std::find(names.begin(),names.end(),argv[i]);
        const std::string_view value=argv[i+1];
        if (it==names.end() || value.empty() || value.substr(0,2)=="--" ||
            value.find_first_of("\r\n")!=std::string_view::npos || !values[it-names.begin()].empty())
            throw std::runtime_error("unknown, repeated, or invalid private replay argument");
        values[it-names.begin()]=value;
    }
    const auto experts=pinned_experts();
    const auto prompt=read_tokens(std::string(values[1]),8160,values[2]);
    const auto forced=read_tokens(std::string(values[3]),32,values[4]);
    const auto fd=::open(std::string(values[5]).c_str(),O_CLOEXEC|O_CREAT|O_EXCL|O_WRONLY,0600);
    if (fd<0) throw std::runtime_error("cannot reserve fresh logits file");
    auto* stream=::fdopen(fd,"wb");
    if (!stream) { (void)::close(fd); throw std::runtime_error("cannot open logits stream"); }
    const auto close=[](FILE* f){ (void)std::fclose(f); };
    std::unique_ptr<FILE,decltype(close)> output(stream,close);
    protocol::input(std::cout,prompt,forced,experts);

    Options o;
    o.model=values[0]; o.kv_format=KvFmt::kQ8_0; o.batch=0; o.max_context=8192; o.prompt_batch=128;
    o.kv_grow=false; o.kv_resident=0; o.graphs=false; o.window=1; o.draft=false;
    o.cpu_share=0; o.expert_swaps=0; o.vram_reserve_mib=1024;
    auto engine=Engine::open(o);
    auto* q=dynamic_cast<Qwen*>(engine.get());
    if (!q) throw std::runtime_error("BFLA private replay requires a native Qwen35 engine");
    const auto original=install_private_hooks();
    Qwen35Tracepoint observer(*q,static_cast<int>(experts),original.attention,original.store);
    // The tracepoint constructor has checked the post-load profile and
    // actual backend before issuing this receipt. Read the loaded engine,
    // not either the Options request or the ambient expert pin string.
    const auto& actual=q->opt_;
    if (q->kv_format()!=static_cast<int>(KvFmt::kQ8_0))
        throw std::logic_error("BFLA Stage1 effective KV format changed after admission");
    protocol::ready(std::cout,{q->max_context(),q->max_rows(),actual.batch,actual.graphs,
        actual.draft || q->drafts(),q->max_window(),"q8_0",actual.kv_grow,actual.kv_resident,
        q->n_vocab(),q->cached_experts()});
    struct ActiveGuard {
        explicit ActiveGuard(Qwen35Tracepoint& s) { active=&s; }
        ~ActiveGuard() { active=nullptr; }
    } guard(observer);

    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    std::size_t samples=0;
    const auto eval=[&](Phase phase,const std::int32_t* ids,int n,bool logits) {
        observer.eval(phase,ids,n,logits);
        if (!logits) return;
        const auto* row=engine->logits();
        if (!row || !std::all_of(row,row+vocab,[](float x){ return std::isfinite(x); }) ||
            std::fwrite(row,sizeof(float),vocab,output.get())!=vocab)
            throw std::runtime_error("expected a full finite logits row");
        ++samples;
    };
    for (std::size_t at=0;at<prompt.ids.size()-1;) {
        const auto n=std::min<std::size_t>(128,prompt.ids.size()-1-at);
        eval(Phase::prompt,prompt.ids.data()+at,static_cast<int>(n),false);
        at+=n;
    }
    eval(Phase::prompt,&prompt.ids.back(),1,true);
    for (const auto& token:forced.ids) eval(Phase::forced,&token,1,true);
    if (samples!=33 || engine->pos()!=8192 || std::fclose(output.release()))
        throw std::runtime_error("incomplete private BFLA replay");
    std::cout << "BFLA_STAGE1_DONE pos=8192 samples=33 bytes=" << samples*vocab*sizeof(float) << std::endl;
}
}
int main(int argc,char** argv) {
    try { run(argc,argv); return 0; }
    catch (const std::exception& e) { std::cerr << "BFLA Stage1 replay: " << e.what() << '\n'; return 1; }
}
