// Standalone research image: no module registrar, product or server.
#include "native_long_input.hpp"
#include "native_text_rope_check.hpp"
#include "qwen35_capture_observer.hpp"
#if defined(HERD_HACHI_PRIVATE_SINGLETON_DIAG) || defined(HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG)
#include "full_head_attention_diagnostic.hpp"
#include <bit>
#endif
#ifdef HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG
#include <iomanip>
#endif
#include <dobby.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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
using namespace herd::hachiware::sage;
using Qwen = Qwen35CaptureObserver::Qwen;
using Block = Qwen35CaptureObserver::Block;
constexpr unsigned prompt_rows=58, forced_rows=32;
constexpr std::string_view prompt_sha="9163f015ce3dbbe42aaf3c7da1a0380bff179baeb36f480532b65102c0b93895";
constexpr std::string_view forced_sha="65d65429df12e25abc12305c266617ca72cb9dd0db290bfe74cb4346ca100e04";
Qwen35CaptureObserver* active = nullptr;

void attend_hook(Qwen* q,Block& b,int layer,std::int64_t pos,int n) {
    if (!active) throw std::logic_error("Hachi attention outside private replay");
    active->attend(q,b,layer,pos,n);
}
void store_hook(Qwen* q,Block& b,std::int64_t pos,int n) {
    if (!active) throw std::logic_error("Hachi store outside private replay");
    active->store(q,b,pos,n);
}

template<typename Member>
void* native_address(Member method) {
#if !defined(__x86_64__) || !defined(__GXX_ABI_VERSION) || !defined(__linux__)
#error Hachi private replay requires GNU-compatible Linux x86-64 Itanium C++ ABI
#endif
    struct Encoding { std::uintptr_t code; std::ptrdiff_t adjust; } value{};
    static_assert(sizeof(value)==sizeof(method));
    std::memcpy(&value,&method,sizeof(value));
    if (!value.code || (value.code & 1u) || value.adjust)
        throw std::runtime_error("unexpected virtual/adjusted Hachi hook target");
    return reinterpret_cast<void*>(value.code);
}

struct HookPlan {
    std::array<void*,2> targets;
    std::array<void*,2> replacements;
};
HookPlan preflight() {
    const HookPlan plan{{native_address(&Qwen::attn), native_address(&Qwen::attn_store)},
                        {reinterpret_cast<void*>(&attend_hook), reinterpret_cast<void*>(&store_hook)}};
    if (active || plan.targets[0]==plan.targets[1] || plan.replacements[0]==plan.replacements[1])
        throw std::runtime_error("Hachi hook ownership is not exclusive");
    for (const auto* target : plan.targets) {
        for (const auto* replacement : plan.replacements)
            if (target == replacement) throw std::runtime_error("Hachi hook alias");
        const auto* bytes = static_cast<const unsigned char*>(target);
        if (!std::all_of(bytes,bytes+16,[](unsigned char b){ return b==0x90; }))
            throw std::runtime_error("Hachi method lacks untouched GNU 16-NOP patch entry");
    }
    return plan;
}

struct Originals {
    Qwen35CaptureObserver::NativeAttention attention;
    Qwen35CaptureObserver::NativeStore store;
};
Originals install() {
    // Revalidate both entries immediately before the first write. No other
    // registrar or concurrent installer exists in this private image.
    const auto plan = preflight();
    std::array<void*,2> origin{};
    for (std::size_t i=0;i<plan.targets.size();++i) {
        if (DobbyHook(plan.targets[i],plan.replacements[i],&origin[i]) != 0 ||
            !origin[i] || origin[i]==plan.targets[0] || origin[i]==plan.targets[1] ||
            origin[i]==plan.replacements[0] || origin[i]==plan.replacements[1] ||
            (i && origin[i]==origin[0])) {
            // Partial installation is possible. Do not unwind into that image.
            std::fputs("Hachi isolated installation failed; terminating private image\n",stderr);
            std::_Exit(1);
        }
    }
    return {reinterpret_cast<Qwen35CaptureObserver::NativeAttention>(origin[0]),
            reinterpret_cast<Qwen35CaptureObserver::NativeStore>(origin[1])};
}

unsigned expert_pin() {
    constexpr std::string_view prefix="STRATA_GPU_EXPERTS=";
    unsigned n=0;
    for (const char* const* p=environ;*p;++p) {
        const std::string_view e=*p;
        if (e.starts_with(prefix)) {
            if (n || !uint_canonical(e.substr(prefix.size()),n) || !n || n>10240)
                throw std::invalid_argument("invalid or duplicate STRATA_GPU_EXPERTS");
        } else if (e.starts_with("STRATA_") || e.starts_with("HERD_"))
            throw std::invalid_argument("Hachi replay rejects all other STRATA_/HERD_ options");
    }
    if (!n) throw std::invalid_argument("Hachi replay requires an explicit expert pin");
    return n;
}

#if defined(HERD_HACHI_PRIVATE_SINGLETON_DIAG) || defined(HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG)
herd::kv::Digest parse_identity(std::string_view hex) {
    if (!sha_hex(hex) || hex.find_first_not_of('0')==std::string_view::npos)
        throw std::invalid_argument(
#ifdef HERD_HACHI_PRIVATE_SINGLETON_DIAG
            "private singleton requires nonzero qualified model SHA-256"
#else
            "private first lease requires nonzero qualified model SHA-256"
#endif
        );
    const auto nibble=[](char x){return x<='9'?x-'0':x-'a'+10;};
    herd::kv::Digest digest{};
    for(std::size_t i=0;i<digest.size();++i)
        digest[i]=static_cast<std::uint8_t>(nibble(hex[2*i])*16+nibble(hex[2*i+1]));
    return digest;
}
#endif
#ifdef HERD_HACHI_PRIVATE_SINGLETON_DIAG
constexpr herd::hachiware::TokenId singleton_pos=prompt_rows+forced_rows-1;
struct SingletonContext {
    Qwen* q;
    std::string_view externally_qualified_model;
    std::optional<row_gram::AcceptedPrefixDiagnostic> diagnostic;
    std::string policy;
};
void singleton_witness(const CaptureBridge& bridge, const PublicationTicket& ticket, void* context) {
    auto& state=*static_cast<SingletonContext*>(context);
    const auto& q=*state.q;
    if (state.diagnostic || !bridge.publication_ready(ticket) || ticket.base.committed!=singleton_pos ||
        ticket.frontier.committed!=singleton_pos+1 || q.pos()!=singleton_pos+1 ||
        q.turn(singleton_pos)!=singleton_pos || !q.images_.empty() || q.recording_ || q.rows_of_ ||
        q.head_dim_!=channels || q.n_head_!=query_heads || q.n_kv_!=kv_heads)
        throw std::runtime_error("private Hachi singleton fixture or phase mismatch");
    state.policy=sha256("d62dfacbe185dfbb447e79c5fb1091ae189afc64/qwen35/text-split-rope/abs/"
                       +std::to_string(q.n_rot_)+"/theta-f32-bits/"
                       +std::to_string(std::bit_cast<std::uint32_t>(q.theta_scale_)));
    const row_gram::TextCoordinateRequest request{
        {39,1},9,255,singleton_pos,{singleton_pos},
        {parse_identity(state.externally_qualified_model),parse_identity(state.policy),
         q.n_rot_,q.theta_scale_,true,false,false,false,false},
        1./std::sqrt(double(channels)),1,1};
    state.diagnostic=row_gram::diagnose_accepted_prefix(bridge,ticket,request);
    if (!state.diagnostic)
        throw std::runtime_error("private Hachi singleton causal head diagnostic unsupported or invalid");
}
#endif
#ifdef HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG
constexpr int first_lease_rows=Qwen35CaptureObserver::first_lease_rows;
static_assert(first_lease_rows==prompt_rows-1);
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
struct Q56Context {
    const Qwen35CaptureObserver& observer;
    const Qwen& q;
    std::optional<std::array<float,channels>> native;
    std::optional<std::array<long double,4>> deltas;
    std::array<double,channels> exact_retained{}, factorized_retained{};
};
void q56_witness(const CaptureBridge& bridge,const PublicationTicket& t,void* context) {
    auto& state=*static_cast<Q56Context*>(context);
    const auto* row=state.observer.q56_pre_gate();
    if (state.native || !row || !bridge.publication_ready(t) ||
        t.base.committed!=0 || t.base.revision!=0 || t.frontier.committed!=first_lease_rows ||
        t.frontier.revision!=1 || t.lease_id!=1 || t.serial!=1 || state.q.pos()!=first_lease_rows ||
        state.q.turn(56)!=56)
        throw std::runtime_error("Hachi q56 original pre-gate snapshot failed exact accepted witness");
    state.native.emplace();
    std::copy_n(row,channels,state.native->begin());
}
void q56_compare(Q56Context& state) {
    auto held=state.observer.q56_bank_read();
    if (!held || !state.native)
        throw std::runtime_error("Hachi q56 private read lease unavailable after producer detach");
    const auto& fit=held->rows();
    const std::vector<herd::hachiware::TokenId> ids{49,50,51,52,53,54,55,56};
    if (fit.head!=herd::hachiware::HeadId{39,1} || fit.channels!=channels || fit.positions!=ids ||
        fit.keys.size()!=ids.size()*channels || fit.values.size()!=fit.keys.size())
        throw std::runtime_error("Hachi q56 private bank position or extent mismatch");
    const auto& bridge=state.observer.captured();
    std::array<float,query_width> q{};
    std::uint64_t pos=0;
    if (bridge.last_anchor_query(39,pos,q)!=herd::kv::Status::ok || pos!=56)
        throw std::runtime_error("Hachi q56 same-query capture missing");
    const auto mix=[&](bool factored) {
        std::array<long double,8> weights{};
        std::array<double,8*channels> values{};
        for (std::size_t i=0;i<ids.size();++i) {
            KvRow original{};
            if (!factored && bridge.read(39,ids[i],original)!=herd::kv::Status::ok)
                throw std::runtime_error("Hachi q56 exact retained row missing");
            for (std::size_t c=0;c<channels;++c) {
                const double key=factored ? fit.keys[i*channels+c] : original.native_post_rope_k[channels+c];
                const double value=factored ? fit.values[i*channels+c] : original.original_v[channels+c];
                if (!std::isfinite(key) || !std::isfinite(value) || !std::isfinite(q[9*channels+c]))
                    throw std::runtime_error("Hachi q56 retained comparison has nonfinite input");
                weights[i]+=static_cast<long double>(q[9*channels+c])*key;
                values[i*channels+c]=value;
            }
        }
        const auto center=*std::max_element(weights.begin(),weights.end());
        long double norm=0;
        for (auto& w:weights) { w=std::exp((w-center)/16); norm+=w; }
        std::array<long double,channels> out{};
        for (std::size_t c=0;c<channels;++c)
            for (std::size_t i=0;i<ids.size();++i)
                out[c]+=(weights[i]/norm)*values[i*channels+c];
        return out;
    };
    const auto exact=mix(false),factored=mix(true);
    std::array<long double,4> delta{};
    for (std::size_t c=0;c<channels;++c) {
        // Measure from the same rounded exact bytes the checker receives.
        state.exact_retained[c]=static_cast<double>(exact[c]);
        state.factorized_retained[c]=static_cast<double>(factored[c]);
        const auto pruning_and_packing=std::abs(static_cast<long double>((*state.native)[c])
                                                -state.exact_retained[c]);
        const auto approximation=std::abs(static_cast<long double>(state.exact_retained[c])
                                          -state.factorized_retained[c]);
        if (!std::isfinite(pruning_and_packing) || !std::isfinite(approximation))
            throw std::runtime_error("Hachi q56 retained comparison has nonfinite output");
        delta[0]=std::max(delta[0],pruning_and_packing);
        delta[1]=std::hypot(delta[1],pruning_and_packing);
        delta[2]=std::max(delta[2],approximation);
        delta[3]=std::hypot(delta[3],approximation);
    }
    state.deltas=delta;
}
template<class Float,std::size_t Count> std::string q56_little_bytes(const std::array<Float,Count>& xs) {
    static_assert(std::numeric_limits<Float>::is_iec559 && (sizeof(Float)==4 || sizeof(Float)==8));
    using Bits=std::conditional_t<sizeof(Float)==4,std::uint32_t,std::uint64_t>;
    std::string packed;
    packed.reserve(xs.size()*sizeof(Float));
    for (const auto x:xs) {
        const auto bits=std::bit_cast<Bits>(x);
        for (unsigned j=0;j<sizeof(Float);++j) packed.push_back(static_cast<char>((bits>>(8*j))&0xff));
    }
    return packed;
}
std::string q56_hex(std::string_view bytes) {
    constexpr char digit[]="0123456789abcdef";
    std::string hex;
    hex.reserve(2*bytes.size());
    for (unsigned char c:bytes) {
        hex.push_back(digit[c>>4]);
        hex.push_back(digit[c&15]);
    }
    return hex;
}
#else
constexpr herd::hachiware::TokenId first_query=7;
struct FirstLeaseContext {
    Qwen* q;
    std::string_view externally_qualified_model;
    std::array<std::optional<row_gram::AcceptedPrefixDiagnostic>,2> diagnostics;
    std::string policy;
};
void first_lease_witness(const CaptureBridge& bridge, const PublicationTicket& t, void* context) {
    auto& state=*static_cast<FirstLeaseContext*>(context);
    const auto& q=*state.q;
    if (state.diagnostics[0] || state.diagnostics[1] || !bridge.publication_ready(t) ||
        t.base.committed!=0 || t.base.revision!=0 || t.frontier.committed!=first_lease_rows ||
        t.frontier.revision!=1 || t.lease_id!=1 || t.serial!=1 || q.pos()!=first_lease_rows ||
        !q.images_.empty() || q.recording_ || q.rows_of_ || q.kv_ring() || q.opt_.window!=1 ||
        q.head_dim_!=channels || q.n_head_!=query_heads || q.n_kv_!=kv_heads)
        throw std::runtime_error("private Hachi first lease fixture or causal phase mismatch");
    for (int pos=0;pos<first_lease_rows;++pos)
        if (q.turn(pos)!=pos) throw std::runtime_error("private Hachi first lease text turn mismatch");
    state.policy=sha256("d62dfacbe185dfbb447e79c5fb1091ae189afc64/qwen35/text-split-rope/abs/"
                       +std::to_string(q.n_rot_)+"/theta-f32-bits/"
                       +std::to_string(std::bit_cast<std::uint32_t>(q.theta_scale_)));
    row_gram::TextCoordinateRequest request{
        {39,1},9,255,first_query,{0,1,2,3,4,5,6,7},
        {parse_identity(state.externally_qualified_model),parse_identity(state.policy),
         q.n_rot_,q.theta_scale_,true,false,false,false,false},
        1./std::sqrt(double(channels)),1,1};
    auto rank1=row_gram::diagnose_first_lease_prefix(bridge,t,request);
    request.key_rank=request.value_rank=8;
    auto rank8=row_gram::diagnose_first_lease_prefix(bridge,t,request);
    if (!rank1 || !rank8)
        throw std::runtime_error("private Hachi first lease lacks both predeclared certified rank fits");
    state.diagnostics={std::move(rank1),std::move(rank8)};
}
#endif
#endif

void run(int argc,char** argv) {
    if (argc==2 && std::string_view(argv[1])=="--help") {
        std::cout << "Usage: herd-hachi-capture-replay --preflight\n"
                  << "       herd-hachi-capture-replay [--check-rope] --model FILE --prompt FIXED_CSV --forced FIXED_CSV --out NEW_FILE\n"
#ifdef HERD_HACHI_PRIVATE_SINGLETON_DIAG
                  << "       candidate only: replace --check-rope with --singleton-model-sha QUALIFIED_SHA256\n"
#endif
#ifdef HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
#if defined(HERD_HACHI_PRIVATE_Q57_RESIDENT_DEVICE_OBSERVATION) && defined(HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION)
                  << "       q57 resident selected projection image requires --q57-resident-project-model-sha QUALIFIED_SHA256 before the fixed replay arguments\n"
#elif defined(HERD_HACHI_PRIVATE_Q57_RESIDENT_DEVICE_OBSERVATION)
                  << "       q57 resident factors image requires --q57-resident-factors-model-sha QUALIFIED_SHA256 before the fixed replay arguments\n"
#elif defined(HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION)
                  << "       q57 selected projection image requires --q57-compact-project-model-sha QUALIFIED_SHA256 before the fixed replay arguments\n"
#elif defined(HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION)
                  << "       q57 compact factor device image requires --q57-factor-device-model-sha QUALIFIED_SHA256 before the fixed replay arguments\n"
#elif defined(HERD_HACHI_PRIVATE_Q57_DEVICE_OBSERVATION)
                  << "       q57 detached device image requires --q57-device-model-sha QUALIFIED_SHA256 before the fixed replay arguments\n"
#else
                  << "       q57 private image requires --q57-model-sha QUALIFIED_SHA256 before the fixed replay arguments\n"
#endif
#else
                  << "       q56 private image requires --q56-model-sha QUALIFIED_SHA256 before the fixed replay arguments\n"
#endif
#else
                  << "       candidate only: replace --check-rope with --first-lease-model-sha QUALIFIED_SHA256\n"
#endif
#endif
                  << "Fixed exposed Sage staged 58+32 replay; requires STRATA_GPU_EXPERTS for model execution.\n";
        return;
    }
    if (argc==2 && std::string_view(argv[1])=="--preflight") {
        (void)preflight();
        std::cout << "HACHI_CAPTURE_PREFLIGHT targets=2 untouched=2 installed=0\n";
        return;
    }
    constexpr std::array<std::string_view,4> names{"--model","--prompt","--forced","--out"};
    std::array<std::string_view,names.size()> values{};
    const bool rope_check=argc>1 && std::string_view(argv[1])=="--check-rope";
    int first=rope_check ? 2 : 1;
#ifdef HERD_HACHI_PRIVATE_SINGLETON_DIAG
    std::string_view singleton_model;
    if (argc>2 && std::string_view(argv[1])=="--singleton-model-sha") {
        singleton_model=argv[2];
        (void)parse_identity(singleton_model);
        first=3;
    }
#endif
#ifdef HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG
    std::string_view first_lease_model;
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
#if defined(HERD_HACHI_PRIVATE_Q57_RESIDENT_DEVICE_OBSERVATION) && defined(HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION)
    if (argc<=2 || std::string_view(argv[1])!="--q57-resident-project-model-sha")
        throw std::invalid_argument("private q57 resident selected projection image requires --q57-resident-project-model-sha");
#elif defined(HERD_HACHI_PRIVATE_Q57_RESIDENT_DEVICE_OBSERVATION)
    if (argc<=2 || std::string_view(argv[1])!="--q57-resident-factors-model-sha")
        throw std::invalid_argument("private q57 resident factors image requires --q57-resident-factors-model-sha");
#elif defined(HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION)
    if (argc<=2 || std::string_view(argv[1])!="--q57-compact-project-model-sha")
        throw std::invalid_argument("private q57 selected projection image requires --q57-compact-project-model-sha");
#elif defined(HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION)
    if (argc<=2 || std::string_view(argv[1])!="--q57-factor-device-model-sha")
        throw std::invalid_argument("private q57 compact factor device image requires --q57-factor-device-model-sha");
#elif defined(HERD_HACHI_PRIVATE_Q57_DEVICE_OBSERVATION)
    if (argc<=2 || std::string_view(argv[1])!="--q57-device-model-sha")
        throw std::invalid_argument("private q57 device image requires --q57-device-model-sha");
#else
    if (argc<=2 || std::string_view(argv[1])!="--q57-model-sha")
        throw std::invalid_argument("private q57 image requires --q57-model-sha");
#endif
#else
    if (argc<=2 || std::string_view(argv[1])!="--q56-model-sha")
        throw std::invalid_argument("private q56 image requires --q56-model-sha");
#endif
    first_lease_model=argv[2];
    (void)parse_identity(first_lease_model);
    first=3;
#else
    if (argc>2 && std::string_view(argv[1])=="--first-lease-model-sha") {
        first_lease_model=argv[2];
        (void)parse_identity(first_lease_model);
        first=3;
    }
#endif
#endif
    if (argc!=first+static_cast<int>(2*names.size()))
        throw std::invalid_argument("require [--check-rope] --model FILE --prompt FIXED_CSV --forced FIXED_CSV --out NEW_FILE");
    for (int i=first;i<argc;i+=2) {
        const auto it=std::find(names.begin(),names.end(),argv[i]);
        const std::string_view v=argv[i+1];
        if (it==names.end() || v.empty() || v.starts_with("--") ||
            v.find_first_of("\r\n")!=std::string_view::npos || !values[it-names.begin()].empty())
            throw std::invalid_argument("unknown, repeated, or invalid Hachi replay argument");
        values[it-names.begin()]=v;
    }
    const auto experts=expert_pin();
    const auto prompt=read_tokens(std::string(values[1]),prompt_rows,prompt_sha);
    const auto forced=read_tokens(std::string(values[2]),forced_rows,forced_sha);
    (void)preflight();

    const auto fd=::open(std::string(values[3]).c_str(),O_CLOEXEC|O_CREAT|O_EXCL|O_WRONLY,0600);
    if (fd<0) throw std::runtime_error("cannot reserve fresh Hachi logits file");
    auto* file=::fdopen(fd,"wb");
    if (!file) { (void)::close(fd); throw std::runtime_error("cannot open Hachi logits stream"); }
    const auto close = [](FILE* f) { (void)std::fclose(f); };
    std::unique_ptr<FILE,decltype(close)> output(file,close);
    std::cout << "HACHI_CAPTURE_INPUT fixture=exposed-staged prompt_rows=" << prompt_rows
              << " forced_rows=" << forced_rows << " prompt_sha256=" << prompt_sha
              << " forced_sha256=" << forced_sha << " experts=" << experts << std::endl;

    Options o;
    o.model=values[0];
    o.kv_format=KvFmt::kQ8_0; o.batch=0; o.max_context=Qwen35CaptureObserver::cap;
    o.prompt_batch=Qwen35CaptureObserver::eval_rows; o.kv_grow=true; o.kv_resident=0;
    o.graphs=false; o.window=1; o.draft=false; o.cpu_share=0; o.expert_swaps=0;
    o.vram_reserve_mib=1024;
    auto engine=Engine::open(o);
    auto* q=dynamic_cast<Qwen*>(engine.get());
    if (!q) throw std::runtime_error("Hachi replay requires a native Qwen35 engine");
    const auto original=install();
    Qwen35CaptureObserver observer(*q,{1,1,0},1,experts,39,original.attention,original.store);
    struct ActiveGuard {
        explicit ActiveGuard(Qwen35CaptureObserver& v) { active=&v; }
        ~ActiveGuard() { active=nullptr; }
    } guard(observer);

    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    std::size_t samples=0;
#ifdef HERD_HACHI_PRIVATE_SINGLETON_DIAG
    SingletonContext singleton{q,singleton_model,{},{}};
#endif
#ifdef HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
    Q56Context q56{observer,*q,std::nullopt,std::nullopt,{},{}};
    const auto q56_rope=sha256("d62dfacbe185dfbb447e79c5fb1091ae189afc64/qwen35/text-split-rope/abs/"
                              +std::to_string(q->n_rot_)+"/theta-f32-bits/"
                              +std::to_string(std::bit_cast<std::uint32_t>(q->theta_scale_)));
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
    std::optional<Qwen35CaptureObserver::Q57Observation> q57;
#endif
#else
    FirstLeaseContext first_lease{q,first_lease_model,{},{}};
#endif
#endif
    auto eval=[&](const std::int32_t* ids,int n,bool logits) {
#ifdef HERD_HACHI_PRIVATE_SINGLETON_DIAG
        if (!singleton_model.empty() && engine->pos()==singleton_pos) {
            if (n!=1 || !logits) throw std::logic_error("expected final forced singleton");
            observer.eval_with_witness(ids,singleton_witness,&singleton);
        } else
#endif
#ifdef HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG
        if (!first_lease_model.empty() && engine->pos()==0) {
            if (n!=first_lease_rows || logits) throw std::logic_error("expected unmodified first prompt eval");
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
            observer.eval_q56_with_bank_witness(ids,parse_identity(first_lease_model),
                                               parse_identity(q56_rope),q56_witness,&q56);
            q56_compare(q56);
#else
            observer.eval_first_lease_with_witness(ids,first_lease_witness,&first_lease);
#endif
        } else
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
        if (engine->pos()==57) {
            if (n!=1 || !logits || q57) throw std::logic_error("expected unmodified q57 prompt-last singleton");
            q57=observer.eval_q57_singleton(ids);
        } else
#endif
            observer.eval(ids,n,logits);
        if (!logits) return;
        const auto* row=engine->logits();
        if (!row || !std::all_of(row,row+vocab,[](float x){ return std::isfinite(x); }) ||
            std::fwrite(row,sizeof(float),vocab,output.get())!=vocab)
            throw std::runtime_error("expected full finite native Hachi logits row");
        ++samples;
    };
    eval(prompt.ids.data(),prompt_rows-1,false);
    eval(&prompt.ids.back(),1,true);
    for (const auto& id : forced.ids) eval(&id,1,true);
    const auto& captured=observer.captured();
    if (engine->pos()!=prompt_rows+forced_rows || captured.epoch().committed!=prompt_rows+forced_rows ||
        captured.epoch().revision!=34 || samples!=33)
        throw std::runtime_error("incomplete native Hachi capture replay");
    if (rope_check) {
        constexpr auto pos=prompt_rows+forced_rows-1;
        // Source qualification: the pinned ordinary Qwen35::attn_store
        // calls head_norm_rope<false> with no frequency tensor, and an
        // image-free unrecorded call has no axes or dynamic position.
        const NativeTextRopeProfile profile{q->n_rot_,pos,q->turn(pos),
            !q->images_.empty(),false,false,q->recording_};
        unsigned checked=0, informative=0;
        for (unsigned layer=3;layer<layers;layer+=4) {
            KvRow row{};
            if (captured.read(layer,pos,row)!=herd::kv::Status::ok)
                throw std::runtime_error("Hachi semantic check cannot read committed K");
            const auto result=check_native_text_rope(row,profile);
            switch(result.status) {
            case NativeTextRopeStatus::unsupported:
                throw std::runtime_error("Hachi semantic check unsupported native text RoPE shape");
            case NativeTextRopeStatus::nonfinite:
                throw std::runtime_error("Hachi semantic check nonfinite K");
            case NativeTextRopeStatus::tail_mismatch:
                throw std::runtime_error("Hachi semantic check changed untouched K tail");
            case NativeTextRopeStatus::pair_mismatch:
                throw std::runtime_error("Hachi semantic check inconsistent K pair/turn/orientation");
            case NativeTextRopeStatus::valid:
                break;
            }
            checked+=result.checked_pairs;
            informative+=result.informative_pairs;
        }
        if (checked!=attention_layers*kv_heads || !informative)
            throw std::runtime_error("Hachi semantic check has incomplete or uninformative pairs");
        std::cout << "HACHI_ROPE_CHECK pos=" << pos << " layers=" << attention_layers
                  << " checked_pairs=" << checked << " informative_pairs=" << informative << std::endl;
    }
#ifdef HERD_HACHI_PRIVATE_SINGLETON_DIAG
    if (!singleton_model.empty() && !singleton.diagnostic)
        throw std::runtime_error("private Hachi singleton witness missing");
#endif
#ifdef HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
    if (!q56.native || !q56.deltas)
        throw std::runtime_error("private Hachi q56 native snapshot or private bank comparison missing");
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
    if (!q57) throw std::runtime_error("missing exact q57 singleton observation");
#endif
#else
    if (!first_lease_model.empty() && (!first_lease.diagnostics[0] || !first_lease.diagnostics[1]))
        throw std::runtime_error("private Hachi first lease witness missing");
#endif
#endif
    if (std::fclose(output.release())) throw std::runtime_error("cannot close complete Hachi logits");
#ifdef HERD_HACHI_PRIVATE_SINGLETON_DIAG
    if (singleton.diagnostic) {
        const auto& d=*singleton.diagnostic;
        std::cout << "HACHI_SINGLETON_DIAG pos=" << d.request.query << " layer=" << d.request.kv_head.layer
                  << " kv_head=" << d.request.kv_head.kv_head << " q_head=" << d.request.query_head
                  << " width=256 coordinate=" << d.request.coordinate << " rank_k=1 rank_v=1 support=89"
                  << " support_scope=lease-local prior_context_rows_excluded=89 compression_quality=not-assessed"
                  << " base=" << d.source.base.committed << " frontier=" << d.source.frontier.committed
                  << " lease=" << d.source.lease_id << " serial=" << d.source.serial
                  << " model_sha256_external=" << singleton_model << " rotary_policy_sha256=" << singleton.policy
                  << " tv=" << d.bound.tv << " v_error=" << d.bound.max_value_error
                  << " coordinate_bound=" << d.bound.attention_error << std::endl;
    }
#endif
#ifdef HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
    // Fixed little-endian bytes, independent of host display formatting.
    const auto native_bytes=q56_little_bytes(*q56.native);
    const auto exact_bytes=q56_little_bytes(q56.exact_retained);
    const auto factored_bytes=q56_little_bytes(q56.factorized_retained);
    std::cout << "HACHI_Q56_PRE_GATE pos=56 layer=39 q_head=9 kv_head=1 width=256 "
              << "base=0 frontier=57 lease=1 serial=1 scope=original-retained-private-bank "
              << "model_sha256_external=" << first_lease_model << " vector_sha256=" << sha256(native_bytes)
              << " rotary_policy_sha256=" << q56_rope << " retained=49:57 rank_k=1 rank_v=1"
              << std::setprecision(std::numeric_limits<long double>::max_digits10)
              << " full_native_vs_exact_retained_max=" << (*q56.deltas)[0]
              << " full_native_vs_exact_retained_l2=" << (*q56.deltas)[1]
              << " exact_vs_factorized_retained_max=" << (*q56.deltas)[2]
              << " exact_vs_factorized_retained_l2=" << (*q56.deltas)[3]
              << " vector_f32le_hex=" << q56_hex(native_bytes)
              << " exact_retained_sha256=" << sha256(exact_bytes)
              << " exact_retained_f64le_hex=" << q56_hex(exact_bytes)
              << " factorized_retained_sha256=" << sha256(factored_bytes)
              << " factorized_retained_f64le_hex=" << q56_hex(factored_bytes) << std::endl;
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
    {
        std::array<double,channels> exact57{},factor57{};
        for (std::size_t c=0;c<channels;++c) {
            exact57[c]=static_cast<double>(q57->same_support.exact_retained_with_self[c]);
            factor57[c]=static_cast<double>(q57->same_support.factorized_retained_with_self[c]);
            if (!std::isfinite(exact57[c]) || !std::isfinite(factor57[c]))
                throw std::runtime_error("q57 conversion to serialized binary64 overflowed");
        }
        const auto native57=q56_little_bytes(q57->stock_pre_gate);
        const auto exact57_bytes=q56_little_bytes(exact57);
        const auto factor57_bytes=q56_little_bytes(factor57);
        std::cout << "HACHI_Q57_PRE_GATE pos=57 layer=39 q_head=9 kv_head=1 width=256 "
                  << "prior=0:57 prior_revision=1 pending=57:58 lease=2 accepted=58 event=retired "
                  << "retained=49:58 rank_k=1 rank_v=1 scope=ordinary-q8-singleton-private "
                  << "model_sha256_external=" << first_lease_model << " rotary_policy_sha256=" << q56_rope
                  << " vector_sha256=" << sha256(native57) << " vector_f32le_hex=" << q56_hex(native57)
                  << " exact_retained_sha256=" << sha256(exact57_bytes)
                  << " exact_retained_f64le_hex=" << q56_hex(exact57_bytes)
                  << " factorized_retained_sha256=" << sha256(factor57_bytes)
                  << " factorized_retained_f64le_hex=" << q56_hex(factor57_bytes) << std::endl;
#ifdef HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION
        static_assert(std::endian::native==std::endian::little);
        static_assert(std::is_trivially_copyable_v<q57_contract::RankOnePacket>);
        const auto device57=q56_little_bytes(q57->detached_device);
        const std::string_view factor_packet(
            reinterpret_cast<const char*>(&q57->factor_source),sizeof(q57->factor_source));
#ifdef HERD_HACHI_PRIVATE_Q57_RESIDENT_DEVICE_OBSERVATION
        std::cout << "HACHI_Q57_RESIDENT_DEVICE pos=57 layer=39 q_head=9 kv_head=1 width=256 "
                  << "prior=49:57 self=57:58 lease=2 prior_revision=1 writer=retired reader=retired "
                  << "scope=resident-factor-direct publish_h2d=4264 query_h2d=3072 d2h=2056 "
                  << "cpu_factor_sha256=" << sha256(factor57_bytes)
                  << " device_sha256=" << sha256(device57)
                  << " device_f64le_hex=" << q56_hex(device57)
                  << " proof_packet_sha256=" << sha256(factor_packet)
                  << " proof_packet_le_hex=" << q56_hex(factor_packet) << std::endl;
#else
        std::cout << "HACHI_Q57_FACTOR_DEVICE pos=57 layer=39 q_head=9 kv_head=1 width=256 "
                  << "prior=49:57 self=57:58 lease=2 writer=retired scope=detached-factor-direct "
                  << "h2d=7336 d2h=2056 cpu_factor_sha256=" << sha256(factor57_bytes)
                  << " device_sha256=" << sha256(device57)
                  << " device_f64le_hex=" << q56_hex(device57)
                  << " source_sha256=" << sha256(factor_packet)
                  << " source_le_hex=" << q56_hex(factor_packet) << std::endl;
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION
        const auto stock_projection=q56_little_bytes(q57->stock_projection);
        const auto selected_projection=q56_little_bytes(q57->selected_projection);
        std::cout << "HACHI_Q57_PROJECTION pos=57 layer=39 q_head=9 cells=4096 lease=2 "
                  << "scope=private-single-selected-head lin_calls=1 writer=retired consumer=retired "
                  << "stock_sha256=" << sha256(stock_projection)
                  << " selected_sha256=" << sha256(selected_projection)
                  << " stock_f32le_hex=" << q56_hex(stock_projection)
                  << " selected_f32le_hex=" << q56_hex(selected_projection) << std::endl;
#endif
#elif defined(HERD_HACHI_PRIVATE_Q57_DEVICE_OBSERVATION)
        const auto device57=q56_little_bytes(q57->detached_device);
        std::cout << "HACHI_Q57_DEVICE pos=57 layer=39 q_head=9 kv_head=1 width=256 "
                  << "prior=49:57 self=57:58 lease=2 writer=retired scope=detached-private "
                  << "cpu_factor_sha256=" << sha256(factor57_bytes)
                  << " device_sha256=" << sha256(device57)
                  << " device_f64le_hex=" << q56_hex(device57) << std::endl;
#endif
    }
#endif
#else
    if (first_lease.diagnostics[0]) {
        const auto& d=*first_lease.diagnostics[0];
        std::cout << "HACHI_FIRST_LEASE_DIAG_V1 pos=" << d.request.query
                  << " layer=" << d.request.kv_head.layer << " kv_head=" << d.request.kv_head.kv_head
                  << " q_head=" << d.request.query_head << " width=256 coordinate=" << d.request.coordinate
                  << " support=0,1,2,3,4,5,6,7 support_scope=first-lease-prefix native_route=ordinary-causal"
                  << " base=" << d.source.base.committed << " frontier=" << d.source.frontier.committed
                  << " lease=" << d.source.lease_id << " serial=" << d.source.serial
                  << " model_sha256_external=" << first_lease_model << " rotary_policy_sha256=" << first_lease.policy
                  << std::setprecision(std::numeric_limits<long double>::max_digits10);
        for (const auto& witness : first_lease.diagnostics) {
            const auto& result=*witness;
            const auto rank=result.request.key_rank;
            std::cout << " rank" << rank << "_tv=" << result.bound.tv
                      << " rank" << rank << "_v_error=" << result.bound.max_value_error
                      << " rank" << rank << "_coordinate_bound=" << result.bound.attention_error;
        }
        std::cout << std::endl;
    }
#endif
#endif
    std::cout << "HACHI_CAPTURE_DONE pos=" << (prompt_rows+forced_rows)
              << " captures=34 samples=33 bytes=" << samples*vocab*sizeof(float) << std::endl;
}
} // namespace
int main(int argc,char** argv) {
    try { run(argc,argv); return 0; }
    catch (const std::exception& e) { std::cerr << "Hachi private replay: " << e.what() << '\n'; return 1; }
}
