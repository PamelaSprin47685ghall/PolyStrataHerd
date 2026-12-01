// Private Sage observer; an independent image with no product registry.
#include "native_saw_observer_glue.hpp"
#include <dobby.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <memory>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

extern char** environ;
namespace {
using namespace herd::kv::p1;
using namespace strata::poly;
namespace g=herd::kv::long_g64;
using Qwen=NativeSawObserver::Qwen;
using Block=NativeSawObserver::Block;

constexpr const char* model_path="/home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf";
constexpr std::uint64_t model_size=14841232768;
constexpr const char* model_sha="6d1d51f92eb52b1c0b31353962810dc92384f9bce0051e681eca1464e7545f97";
constexpr unsigned experts=9500, vocab=248320;
constexpr const char* fixture_sha="3dd080ef92f9c8a2964943e525e0e3614b8992a1c3102faed522805908358ba2";
NativeSawObserver* active=nullptr;

[[noreturn]] void fatal(const char* text) noexcept { std::fputs(text,stderr); std::_Exit(1); }
void attention(Qwen* q,Block& b,int layer,std::int64_t pos,int n) {
    if (!active) fatal("SAW attention outside selected private replay\n");
    active->attend(q,b,layer,pos,n);
}
void store(Qwen* q,Block& b,std::int64_t pos,int n) {
    if (!active) fatal("SAW store outside selected private replay\n");
    active->store(q,b,pos,n);
}

template<class Method> void* address(Method m) {
#if !defined(__linux__) || !defined(__x86_64__) || !defined(__GXX_ABI_VERSION)
#error SAW private target resolution requires the pinned Linux x86-64 Itanium C++ ABI
#endif
    struct Encoded { std::uintptr_t code; std::ptrdiff_t adjust; } p{};
    static_assert(sizeof(p)==sizeof(m));
    std::memcpy(&p,&m,sizeof(p));
    if (!p.code || (p.code&1u) || p.adjust)
        throw std::runtime_error("unexpected SAW private native target ABI");
    return reinterpret_cast<void*>(p.code);
}
bool pristine(const void* at) {
    const auto* p=static_cast<const unsigned char*>(at);
    return std::all_of(p,p+16,[](unsigned char byte){return byte==0x90u;});
}
struct Targets {
    std::array<void*,2> original,replacement;
};
Targets preflight_targets() {
    Targets t{{address(&Qwen::attn),address(&Qwen::attn_store)},
              {reinterpret_cast<void*>(&attention),reinterpret_cast<void*>(&store)}};
    // This standalone image has no product descriptors, registry or other
    // patch users. Confirm both exact native patch windows remain pristine.
    if (active || !exclusive_saw_targets({t.original[0],t.original[1]},nullptr,0) ||
        !exclusive_saw_targets({t.replacement[0],t.replacement[1]},nullptr,0) ||
        t.original[0]==t.replacement[0] || t.original[0]==t.replacement[1] ||
        t.original[1]==t.replacement[0] || t.original[1]==t.replacement[1] ||
        !pristine(t.original[0]) || !pristine(t.original[1]))
        throw std::runtime_error("SAW target alias or already-modified/noncanonical patch window");
    return t;
}

struct OriginalCalls { NativeSawObserver::Attn attention; NativeSawObserver::Store store; };
OriginalCalls install(const Targets& t) {
    std::array<void*,2> trampoline{};
    for (std::size_t i=0;i<2;++i) {
        if (DobbyHook(t.original[i],t.replacement[i],&trampoline[i])!=0 || !trampoline[i] ||
            std::find(t.original.begin(),t.original.end(),trampoline[i])!=t.original.end() ||
            std::find(t.replacement.begin(),t.replacement.end(),trampoline[i])!=t.replacement.end() ||
            (i && trampoline[i]==trampoline[0]))
            fatal("SAW private hook installation incomplete; isolate and terminate\n");
    }
    return {reinterpret_cast<NativeSawObserver::Attn>(trampoline[0]),
            reinterpret_cast<NativeSawObserver::Store>(trampoline[1])};
}

void environment() {
    bool pinned=false;
    for (const char* const* p=environ;*p;++p) {
        std::string_view e=*p;
        if (e=="STRATA_GPU_EXPERTS=9500") {
            if (pinned) throw std::runtime_error("duplicate SAW expert pin");
            pinned=true;
        } else if (e.starts_with("STRATA_") || e.starts_with("HERD_") ||
                   e.starts_with("LD_PRELOAD=") || e.starts_with("LD_AUDIT="))
            throw std::runtime_error("unsupported SAW ambient override");
    }
    if (!pinned) throw std::runtime_error("require STRATA_GPU_EXPERTS=9500");
}
void hip_check(hipError_t e) {
    if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
struct DeviceBuffer {
    void* ptr=nullptr;
    explicit DeviceBuffer(std::size_t bytes) { hip_check(hipMalloc(&ptr,bytes)); }
    DeviceBuffer(const DeviceBuffer&)=delete;
    ~DeviceBuffer(){ if (hipFree(ptr)!=hipSuccess) fatal("SAW device resource release failed\n"); }
};

bool safe_path(std::string_view p) {
    return !p.empty() && p.front()=='/' && std::all_of(p.begin(),p.end(),[](unsigned char c){
        return c=='/' || c=='.' || c=='_' || c=='-' || (c>='0' && c<='9') ||
            (c>='a' && c<='z') || (c>='A' && c<='Z');
    });
}
bool same_file(const struct stat& a,const struct stat& b) noexcept {
    return a.st_dev==b.st_dev && a.st_ino==b.st_ino && a.st_size==b.st_size &&
        a.st_mtim.tv_sec==b.st_mtim.tv_sec && a.st_mtim.tv_nsec==b.st_mtim.tv_nsec &&
        a.st_ctim.tv_sec==b.st_ctim.tv_sec && a.st_ctim.tv_nsec==b.st_ctim.tv_nsec;
}
void file_identity(const char* label,const struct stat& st) {
    std::cout << ' ' << label << "_dev=" << st.st_dev << ' ' << label << "_ino=" << st.st_ino
              << ' ' << label << "_size=" << st.st_size
              << ' ' << label << "_mtime_s=" << st.st_mtim.tv_sec
              << ' ' << label << "_mtime_ns=" << st.st_mtim.tv_nsec
              << ' ' << label << "_ctime_s=" << st.st_ctim.tv_sec
              << ' ' << label << "_ctime_ns=" << st.st_ctim.tv_nsec;
}

void replay(const char* output,bool shadow) {
    // Runtime caller separately verifies pinned immutable SHA-256. Use the
    // admitted regular file descriptor for engine open, not a reopened path.
    const auto fd=::open(model_path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    if (fd<0) throw std::runtime_error("SAW pinned model descriptor unavailable");
    struct File { int fd; ~File(){ (void)::close(fd); } } model{fd};
    struct stat sb{};
    if (::fstat(fd,&sb) || !S_ISREG(sb.st_mode) || sb.st_size<0 ||
        static_cast<std::uint64_t>(sb.st_size)!=model_size)
        throw std::runtime_error("SAW pinned model shape refused");
    std::array<char,4096> path_buf{};
    const auto len=::readlink("/proc/self/exe",path_buf.data(),path_buf.size()-1);
    struct stat exe{}, out_info{};
    if (len<=0 || !safe_path(std::string_view(path_buf.data(),static_cast<std::size_t>(len))) ||
        ::stat("/proc/self/exe",&exe) || !S_ISREG(exe.st_mode))
        throw std::runtime_error("SAW immutable executable identity unavailable");
    const auto out_fd=::open(output,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
    if (out_fd<0) throw std::runtime_error("SAW requires fresh exclusive output");
    if (::fstat(out_fd,&out_info) || !S_ISREG(out_info.st_mode)) {
        (void)::close(out_fd);
        throw std::runtime_error("SAW fresh regular output identity unavailable");
    }
    auto* stream=::fdopen(out_fd,"wb");
    if (!stream) { (void)::close(out_fd); throw std::runtime_error("SAW open output stream failed"); }
    const auto close=[](FILE* f){(void)std::fclose(f);};
    std::unique_ptr<FILE,decltype(close)> rows(stream,close);
    Options o;
    o.model="/proc/self/fd/"+std::to_string(model.fd);
    o.kv_format=KvFmt::kQ8_0; o.batch=0; o.max_context=128; o.prompt_batch=128;
    o.kv_grow=true; o.kv_resident=0; o.graphs=false; o.draft=false; o.window=1;
    o.expert_swaps=0; o.cpu_share=0; o.vram_reserve_mib=1024;
    auto engine=Engine::open(o);
    auto* q=dynamic_cast<Qwen*>(engine.get());
    if (!q || q->pos()!=0) throw std::runtime_error("SAW requires native Qwen35 at exact initial position");
    verify_native_saw_observer_qwen(*q,experts);
    std::optional<g::Layout> layout;
    std::unique_ptr<DeviceBuffer> arena,stage,flags;
    constexpr std::size_t arena_budget=64u*1024*1024;
    constexpr auto stage_floats=NativeSawCapture::limit*NativeSawCapture::channels;
    if (shadow) {
        if (g::Layout::make(g::Layout::min_rows,arena_budget,layout)!=herd::kv::Status::ok)
            throw std::runtime_error("SAW private layout budget refused");
        arena=std::make_unique<DeviceBuffer>(layout->arena_bytes());
        stage=std::make_unique<DeviceBuffer>(stage_floats*sizeof(float));
        flags=std::make_unique<DeviceBuffer>(NativeSawCapture::limit*sizeof(herd::saw::gpu::Status));
    }
    const auto targets=preflight_targets();
    // Same linked executable and options in both arms. The native control
    // does not call install, allocate shadow backing or enter a hook.
    // Once installed, terminate instead of unwinding unknown live backing.
    try {
        std::optional<NativeSawObserver> observer;
        if (shadow) {
            const auto original=install(targets);
            observer.emplace(*q,herd::kv::SeqKey{1,1,0},1,experts,original.attention,original.store,
                SawObserverStorage{*layout,arena->ptr,layout->arena_bytes(),
                    static_cast<float*>(stage->ptr),stage_floats,
                    static_cast<herd::saw::gpu::Status*>(flags->ptr),NativeSawCapture::limit});
            active=&*observer;
        }
        const auto* role=shadow ? "observer" : "native";
        const auto& effective=q->opt_;
        std::cout << "SAW_PAIR_INPUT role=" << role << " model=" << model_path
                  << " model_sha_pin=" << model_sha << " exe=" << path_buf.data()
                  << " output=" << output << " output_dev=" << out_info.st_dev
                  << " output_ino=" << out_info.st_ino;
        file_identity("model",sb);
        file_identity("exe",exe);
        std::cout << '\n';
        std::cout << "SAW_PAIR_READY role=" << role << " fixture=" << fixture_sha
                  << " context=" << q->max_context() << " max_rows=" << q->max_rows()
                  << " prompt_batch=" << effective.prompt_batch << " batch=" << effective.batch
                  << " vocab=" << q->n_vocab() << " window=" << q->max_window()
                  << " kv_grow=" << effective.kv_grow << " kv_resident=" << effective.kv_resident
                  << " graphs=" << effective.graphs << " draft=" << effective.draft
                  << " experts=" << q->cached_experts() << " native_q8=1\n";
        SawReplayScope native_scope;
        std::size_t samples=0;
        auto eval=[&](SawReplayPhase phase,const std::int32_t* ids,int n,bool logits) {
            SawObserverReceipt receipt{};
            if (shadow) {
                receipt=observer->eval(phase,ids,n,logits);
                // eval() returns only after all ten ordered layer
                // captures and the exact completed endpoint commit.
                for (int layer=3;layer<40;layer+=4)
                    std::cout << "SAW_PAIR_LAYER first=" << receipt.first
                              << " accepted=" << receipt.accepted << " layer=" << layer << '\n';
            } else {
                verify_native_saw_observer_qwen(*q,experts);
                if (!native_scope.admit(phase,q->pos(),ids,n,logits))
                    throw std::logic_error("SAW native control fixture or phase mismatch");
                const auto first=static_cast<std::uint64_t>(q->pos());
                q->eval(ids,n,logits);
                NativeAcceptedEndpoint endpoint{};
                if (qwen35_capture_endpoint(*q,{1,1,0},endpoint)!=herd::kv::Status::ok ||
                    !native_scope.accept(endpoint.accepted))
                    throw std::logic_error("SAW native control endpoint incomplete");
                receipt={phase,first,endpoint.accepted};
            }
            std::cout << "SAW_PAIR_SPAN role=" << role << " phase=" << static_cast<int>(receipt.phase)
                      << " first=" << receipt.first << " accepted=" << receipt.accepted << '\n';
            if (!logits) return;
            const auto* line=q->logits();
            if (!line || !std::all_of(line,line+vocab,[](float x){return std::isfinite(x);}) ||
                std::fwrite(line,sizeof(float),vocab,rows.get())!=vocab)
                throw std::runtime_error("SAW requires complete finite native logits");
            ++samples;
        };
        static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
        eval(SawReplayPhase::prefill,SawReplayScope::prompt.data(),19,false);
        eval(SawReplayPhase::prompt_last,&SawReplayScope::prompt.back(),1,true);
        for (const auto& token:SawReplayScope::forced) eval(SawReplayPhase::forced,&token,1,true);
        struct stat end_model{}, end_exe{};
        if (samples!=33 || q->pos()!=52 ||
            ::fstat(model.fd,&end_model) || !same_file(sb,end_model) ||
            ::stat("/proc/self/exe",&end_exe) || !same_file(exe,end_exe) ||
            hipStreamSynchronize(static_cast<hipStream_t>(q->st_))!=hipSuccess ||
            ::fflush(rows.get()) || ::fsync(::fileno(rows.get())) || std::fclose(rows.release()))
            fatal("SAW incomplete final fence, output or accepted frontier\n");
        // Native-only arm proves its exact windows remained pristine.
        if (!shadow) (void)preflight_targets();
        std::cout << "SAW_PAIR_DONE role=" << role << " fixture=" << fixture_sha
                  << " pos=52 samples=33 bytes=" << samples*vocab*sizeof(float)
                  << " context=" << q->max_context() << " experts=" << q->cached_experts()
                  << " pristine=" << (shadow ? 0 : 1) << "\n" << std::flush;
        // Hooks cannot be active after their owner dies. The isolated
        // process ends directly after successful fences and published output.
        std::_Exit(std::cout.good() ? 0 : 1);
    } catch (const std::exception& e) {
        std::fprintf(stderr,"SAW post-install terminal failure: %s\n",e.what());
        std::_Exit(1);
    } catch (...) { fatal("SAW post-install terminal nonstandard failure\n"); }
}

void run(int argc,char** argv) {
    if (argc==2 && std::string_view(argv[1])=="--preflight-only") {
        environment();
        (void)preflight_targets();
        std::cout << "SAW_OBSERVER_PREFLIGHT_PASS fixture=" << fixture_sha
                  << " prompt=20 forced=32 expected_rows=33 cap=128 experts=9500 hooks=0 model=0 gpu=0\n";
        return;
    }
    const auto mode=argc>1 ? std::string_view(argv[1]) : std::string_view{};
    if (argc!=3 || (mode!="--out" && mode!="--native-out") || !safe_path(argv[2]))
        throw std::runtime_error("require --preflight-only, --out FRESH_FILE, or --native-out FRESH_FILE");
    environment();
    (void)preflight_targets();
    replay(argv[2],mode=="--out");
}
} // namespace
int main(int argc,char** argv) {
    try { run(argc,argv); return 0; }
    catch (const std::exception& e) { std::cerr<<"SAW native observer: "<<e.what()<<'\n'; return 1; }
}
