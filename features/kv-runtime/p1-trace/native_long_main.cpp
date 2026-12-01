// Opt-in, native-only Q8 diagnostic. No cache-owner seams, server entry,
// sampling, reset, or strategy selection is reachable from this program.
#include "native_long_input.hpp"
#include <qwen35.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>

extern char** environ;

namespace {
using namespace strata::poly;
using namespace herd::kv::p1_native_long;

struct Input {
    std::string model, out;
    unsigned context, experts;
    Artifact prompt, forced;
};

unsigned experts_requested() {
    constexpr std::string_view allowed="STRATA_GPU_EXPERTS=";
    unsigned value=0;
    bool found=false;
    for (const char* const* v=environ; *v; ++v) {
        const std::string_view entry(*v);
        if (entry.substr(0,allowed.size())==allowed) {
            if (found || !uint_canonical(entry.substr(allowed.size()),value) || value<1 || value>10240)
                throw std::runtime_error("require one canonical STRATA_GPU_EXPERTS=1..10240");
            found=true;
        } else if (entry.substr(0,7)=="STRATA_" || entry.substr(0,5)=="HERD_")
            throw std::runtime_error("refuse other STRATA_ or HERD_ environment overrides");
    }
    if (!found) throw std::runtime_error("require STRATA_GPU_EXPERTS pin");
    return value;
}

Input parse(int argc,char** argv) {
    constexpr std::array<std::string_view,8> names{"--model","--context","--prompt","--prompt-count",
        "--prompt-sha256","--forced","--forced-sha256","--out"};
    if (argc != static_cast<int>(2*names.size()+1))
        throw std::runtime_error("expected --model FILE --context {128,8192} --prompt FILE --prompt-count N "
                                 "--prompt-sha256 HEX --forced FILE --forced-sha256 HEX --out FILE");
    std::array<std::string_view,names.size()> values{};
    for (int i=1; i<argc; i+=2) {
        const auto it=std::find(names.begin(),names.end(),argv[i]);
        const std::string_view value(argv[i+1]);
        if (it==names.end() || value.empty() || value.substr(0,2)=="--" ||
            value.find_first_of("\r\n")!=std::string_view::npos)
            throw std::runtime_error("unexpected flag or empty/invalid argument");
        auto& dest=values[static_cast<std::size_t>(it-names.begin())];
        if (!dest.empty()) throw std::runtime_error("duplicate argument");
        dest=value;
    }
    unsigned context=0, np=0;
    if (!uint_canonical(values[1],context) || (context!=128 && context!=8192) ||
        !uint_canonical(values[3],np) || np<2 || np>context-forced_count ||
        (context==8192 && np!=context-forced_count))
        throw std::runtime_error("require 2..96 prompt IDs at 128 or exactly 8160 at 8192, plus 32 forced");
    if (values[7]==values[0] || values[7]==values[2] || values[7]==values[5])
        throw std::runtime_error("output must differ from inputs");
    const auto experts=experts_requested();
    auto prompt=read_tokens(std::string(values[2]),np,values[4]);
    auto forced=read_tokens(std::string(values[5]),forced_count,values[6]);
    return {std::string(values[0]),std::string(values[7]),context,experts,std::move(prompt),std::move(forced)};
}

struct CloseFile { void operator()(FILE* p) const { (void)std::fclose(p); } };
using Output=std::unique_ptr<FILE,CloseFile>;

Output fresh_output(const std::string& path) {
    const auto fd=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
    if (fd<0) throw std::runtime_error("cannot open fresh output");
    auto* const file=::fdopen(fd,"wb");
    if (!file) {
        (void)::close(fd);
        throw std::runtime_error("cannot open output stream");
    }
    return Output(file);
}

void attest_effective(Engine& e,const Input& in,bool grow) {
    const auto* q=dynamic_cast<const Qwen35*>(&e);
    if (!q || e.pos()!=0 || e.n_vocab()!=static_cast<int>(vocab) ||
        e.max_context()!=static_cast<int>(in.context) || e.max_rows()<1 || e.max_rows()>128 ||
        e.sequences()!=1 || e.drafts() || e.max_window()!=1 ||
        e.kv_format()!=static_cast<int>(KvFmt::kQ8_0) || e.row_bytes()!=10880 ||
        e.total_experts()!=10240 || e.cached_experts()!=static_cast<int>(in.experts))
        throw std::runtime_error("unexpected effective native Sage profile");
    const auto& o=q->opt_;
    if (o.batch || o.graphs || o.draft || o.window!=1 || o.kv_grow!=grow || o.kv_resident ||
        o.prompt_batch!=128 || o.cpu_share!=0 || o.expert_swaps ||
        q->n_head_!=16 || q->n_kv_!=2 || q->head_dim_!=256 || q->n_layer_!=40 ||
        q->n_attn_!=10 || q->n_gdn_!=30 || q->kv_ring() || q->split_ || q->next_ ||
        q->fattn_ || q->fdec_ || !q->images_.empty() || q->recording_ || !q->st_ ||
        !q->freeze_experts_ || q->expert_cap_!=static_cast<int>(in.experts))
        throw std::runtime_error("unexpected effective Sage geometry, backend, or expert placement");
    for (int il=0; il<40; ++il) {
        const auto& b=q->blocks_.at(static_cast<std::size_t>(il));
        const bool attention=il%4==3;
        if (!q->runs(il) || b.gdn==attention ||
            (attention && !(b.k_codes && b.k_scales && b.v_codes && b.v_scales)))
            throw std::runtime_error("unexpected native attention/recurrent layer layout");
    }
}

void phase(Engine& e,const char* name,unsigned experts) {
    if (e.cached_experts()!=static_cast<int>(experts))
        throw std::runtime_error("expert count changed during eval");
    std::cout << "P1_LONG_PHASE {\"phase\":\"" << name << "\",\"pos\":" << e.pos()
              << ",\"vram_free_mib\":" << e.vram_free_mib() << '}' << std::endl;
}

void run(const Input& in) {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
#if !defined(STRATA_USE_HIP)
    throw std::runtime_error("native Q8 8K diagnostic is qualified for HIP only");
#endif
    const bool grow=in.context==128;
    auto out=fresh_output(in.out);
    std::cout << "P1_LONG_INPUT {\"context\":" << in.context << ",\"prompt_count\":" << in.prompt.ids.size()
              << ",\"forced_count\":" << in.forced.ids.size()
              << ",\"prompt_sha256\":\"" << in.prompt.raw_sha256
              << "\",\"forced_sha256\":\"" << in.forced.raw_sha256
              << "\",\"prompt_ids_le32_sha256\":\"" << in.prompt.ids_le32_sha256
              << "\",\"forced_ids_le32_sha256\":\"" << in.forced.ids_le32_sha256 << "\"}" << std::endl;
    Options o;
    o.model=in.model;
    o.kv_format=KvFmt::kQ8_0;
    o.batch=0;
    o.max_context=static_cast<int>(in.context);
    o.prompt_batch=128;
    o.vram_reserve_mib=1024;
    o.kv_grow=grow;
    o.kv_resident=0;
    o.graphs=false;
    o.window=1;
    o.draft=false;
    o.cpu_share=0;
    o.expert_swaps=0;
    auto engine=Engine::open(o);
    attest_effective(*engine,in,grow);
    std::cout << "P1_LONG_READY {\"context\":" << engine->max_context() << ",\"max_rows\":" << engine->max_rows()
              << ",\"batch\":0,\"kv_grow\":" << (grow?"true":"false")
              << ",\"kv_resident\":0,\"vocab\":" << engine->n_vocab() << ",\"experts\":" << engine->cached_experts()
              << ",\"vram_free_mib\":" << engine->vram_free_mib() << '}' << std::endl;
    std::int64_t position=0;
    std::size_t samples=0;
    const auto eval=[&](const std::int32_t* ids,int n,bool logits) {
        if (engine->pos()!=position || n<1 || n>engine->max_rows() ||
            position+n>engine->max_context() || (logits && n!=1))
            throw std::runtime_error("invalid planned native eval position, rows, or bound");
        std::cout << "P1_LONG_EVAL {\"pos\":" << position << ",\"rows\":" << n
                  << ",\"logits\":" << (logits?"true":"false") << '}' << std::endl;
        engine->eval(ids,n,logits);
        position+=n;
        if (engine->pos()!=position) throw std::runtime_error("native eval position mismatch");
        if (!logits) return;
        const auto* row=engine->logits();
        if (!row || !std::all_of(row,row+vocab,[](float x){return std::isfinite(x);}))
            throw std::runtime_error("native eval did not produce full finite logits");
        if (std::fwrite(row,sizeof(float),vocab,out.get())!=vocab)
            throw std::runtime_error("cannot write full native logits row");
        ++samples;
    };
    for (std::size_t at=0, limit=in.prompt.ids.size()-1; at<limit;) {
        const auto n=std::min(limit-at,static_cast<std::size_t>(engine->max_rows()));
        eval(in.prompt.ids.data()+at,static_cast<int>(n),false);
        at+=n;
    }
    eval(&in.prompt.ids.back(),1,true);
    phase(*engine,"prefill",in.experts);
    for (const auto& token:in.forced.ids) eval(&token,1,true);
    phase(*engine,"decode",in.experts);
    if (samples!=forced_count+1 || position!=static_cast<std::int64_t>(in.prompt.ids.size()+in.forced.ids.size()) ||
        engine->pos()!=position || std::fclose(out.release()))
        throw std::runtime_error("incomplete native logits output");
    std::cout << "P1_LONG_DONE {\"pos\":" << position << ",\"samples\":" << samples
              << ",\"vocab\":" << vocab << ",\"bytes\":" << samples*vocab*sizeof(float) << '}' << std::endl;
}
}  // namespace

int main(int argc,char** argv) {
    try {
        run(parse(argc,argv));
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << "kv-p1 native long: " << failure.what() << '\n';
        return 1;
    }
}
