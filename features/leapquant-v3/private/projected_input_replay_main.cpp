// Isolated source-input observer. No module startup, state restore or server.
#include "native_long_input.hpp"
#include "projected_input_export.hpp"
#include "qwen35_projection_tracepoint.hpp"
#include "strata/poly/kernels.hpp"
#include <dobby.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string_view>

extern char** environ;
namespace {
using namespace strata::poly;
using namespace herd::kv::p1_native_long;
using namespace herd::leapquant::sage::probe;
using Qwen=Qwen35ProjectionTracepoint::Qwen;
using Block=Qwen35ProjectionTracepoint::Block;

Qwen35ProjectionTracepoint* active=nullptr;
constexpr std::string_view fixed_prefix="33e534cc01118457ee0a4fa646e3fffc7514b9ce7b0c3a8746adcde1c6d2581a";
extern "C" void real_conv(const float*,float*,const float*,float*,int,int,void*,float*,std::size_t,unsigned)
    asm("__real__ZN6strata4poly10conv4_siluEPKfPfS2_S3_iiPvS3_mj");
extern "C" void wrap_conv(const float*,float*,const float*,float*,int,int,void*,float*,std::size_t,unsigned)
    asm("__wrap__ZN6strata4poly10conv4_siluEPKfPfS2_S3_iiPvS3_mj");

extern "C" void wrap_conv(const float* x,float* s,const float* w,float* o,int ch,int n,void* stream,
                          float* snap,std::size_t stride,unsigned snaps) {
    if (!active) throw std::logic_error("convolution outside private projected-input eval");
    active->conv(x,s,w,o,ch,n,stream,snap,stride,snaps);
}
void gdn_hook(Qwen* q,Block& b,int n) {
    if (!active) throw std::logic_error("GDN outside private projected-input eval");
    active->gdn(q,b,n);
}
// A volatile loaded pointer prevents constant folding a source-language
// distinction between these two linker-resolved function symbols.
Qwen35ProjectionTracepoint::NativeConv volatile linked_conv=&conv4_silu;
void* preflight() {
#if !defined(__x86_64__) || !defined(__GXX_ABI_VERSION) || !defined(__linux__)
#error This private target requires Linux x86-64 Itanium member-pointer ABI
#endif
    const auto method=&Qwen::gdn;
    struct Encoding {std::uintptr_t code; std::ptrdiff_t adjust;} bits{};
    static_assert(sizeof(bits)==sizeof(method));
    std::memcpy(&bits,&method,sizeof(bits));
    const auto* text=reinterpret_cast<const unsigned char*>(bits.code);
    const std::array<std::uintptr_t,4> addrs{bits.code,reinterpret_cast<std::uintptr_t>(&gdn_hook),
      reinterpret_cast<std::uintptr_t>(&real_conv),reinterpret_cast<std::uintptr_t>(&wrap_conv)};
    // Taking the ordinary symbol address here creates a cross-object
    // relocation, which --wrap must resolve to the wrapper, never real_conv.
    if (active || !bits.code || (bits.code&1) || bits.adjust || linked_conv!=&wrap_conv)
        throw std::logic_error("projection hook or GNU wrap binding is ineligible");
    for (std::size_t i=0;i<addrs.size();++i)
        for (std::size_t j=0;j<i;++j)
            if (addrs[i]==addrs[j]) throw std::logic_error("nonexclusive projected-input entry binding");
    for (unsigned i=0;i<16;++i)
        if (text[i]!=0x90) throw std::logic_error("native GDN lacks untouched 16-byte patch entry");
    return reinterpret_cast<void*>(bits.code);
}
Qwen35ProjectionTracepoint::NativeGdn install_gdn(void* target) {
    void* original=nullptr;
    if (DobbyHook(target,reinterpret_cast<void*>(&gdn_hook),&original)!=0 ||
        !original || original==target || original==reinterpret_cast<void*>(&gdn_hook) ||
        original==reinterpret_cast<void*>(&real_conv) || original==reinterpret_cast<void*>(&wrap_conv)) {
        std::fputs("Projected-input private GDN hook failure; isolated image exiting\n",stderr);
        std::_Exit(1);
    }
    return reinterpret_cast<Qwen35ProjectionTracepoint::NativeGdn>(original);
}
void check_env() {
    bool seen=false;
    for (const char* const* p=environ;*p;++p) {
      std::string_view e=*p;
      if (e=="STRATA_GPU_EXPERTS=9500" && !seen) seen=true;
      else if (e.starts_with("STRATA_") || e.starts_with("HERD_"))
          throw std::invalid_argument("projection requires only STRATA_GPU_EXPERTS=9500");
    }
    if (!seen) throw std::invalid_argument("projection needs an exact 9500-expert pin");
}
void run(int argc,char** argv) {
    constexpr std::array<std::string_view,3> names{"--model","--prefix","--out"};
    std::array<std::string_view,3> values{};
    if (argc!=7) throw std::invalid_argument("explicit --model FILE --prefix FILE --out FRESH_DIR required");
    for (int i=1;i<argc;i+=2) {
        const auto it=std::find(names.begin(),names.end(),argv[i]);
        const std::string_view v=argv[i+1];
        if (it==names.end() || v.empty() || v.starts_with("--") ||
            v.find_first_of("\r\n")!=std::string_view::npos || !values[it-names.begin()].empty())
            throw std::invalid_argument("unknown, repeated or malformed projection option");
        values[it-names.begin()]=v;
    }
    check_env();
    const auto input=read_tokens(std::string(values[1]),projection::rows,fixed_prefix);
    const auto target=preflight();
    if (std::filesystem::symlink_status(std::string(values[2])).type()!=std::filesystem::file_type::not_found)
        throw std::invalid_argument("projection output must be fresh");
    const File model(::open(std::string(values[0]).c_str(),O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC));
    struct stat before{},after{};
    if (model.fd<0 || !read_stat(model.fd,before) || !S_ISREG(before.st_mode))
        throw std::invalid_argument("projection requires explicit regular single-file model");

    Options o;
    o.model="/proc/self/fd/"+std::to_string(model.fd); o.kv_format=KvFmt::kQ8_0;
    o.batch=0; o.max_context=128; o.prompt_batch=128; o.graphs=false; o.window=1;
    o.draft=false; o.kv_grow=true; o.kv_resident=0; o.expert_swaps=0; o.cpu_share=0;
    o.vram_reserve_mib=1024;
    auto engine=Engine::open(o);
    auto* q=dynamic_cast<Qwen*>(engine.get());
    if (!q) throw std::logic_error("projection observer requires pinned native Qwen35 shape");
    const auto installed=install_gdn(target); // only the padded GDN method is patched
    Qwen35ProjectionTracepoint probe(*q,0,1,1,1,installed,&real_conv);
    struct Scope {
        explicit Scope(Qwen35ProjectionTracepoint& p) {active=&p;}
        ~Scope() {active=nullptr;}
    };
    auto image=[&] {Scope scope(probe); return probe.eval57(input.ids.data());}();
    if (!read_stat(model.fd,after) || !same_stat(before,after))
        throw std::runtime_error("projection model descriptor changed");
    std::ostringstream record;
    const auto& who=image->origin;
    record << "{\"kind\":\"leap-projected-capture-v1\",\"fenced\":true,\"layer\":"
           << who.layer << ",\"device\":" << who.device << ",\"engine\":" << who.engine
           << ",\"stream\":" << who.stream << ",\"run\":" << who.run << ",\"generation\":"
           << who.generation << ",\"capture_serial\":" << who.capture_serial
           << ",\"accepted\":[0," << image->accepted_end << "],\"native_gdn_calls\":"
           << image->native_gdn_calls << ",\"f32_values\":" << image->packed.size()
           << ",\"prefix_sha256\":\"" << input.raw_sha256
           << "\",\"prefix_ids_le32_sha256\":\"" << input.ids_le32_sha256 << "\"}\n";
    projection::publish(std::string(values[2]),image,record.str());
    std::cout << "LEAP_PROJECTED_CAPTURE_DONE layer=0 pos=57 native_calls=30 f32_values="
              << image->packed.size() << std::endl;
    if (!std::cout) throw std::runtime_error("projection completion receipt stream failed");
}
}
int main(int argc,char** argv) {
    try {run(argc,argv); return 0;}
    catch(const std::exception& e) {std::cerr << "Leap projected input: " << e.what() << '\n'; return 1;}
}
