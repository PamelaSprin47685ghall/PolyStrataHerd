// Restricted private Sage/Q8 vs SAW teacher-forcing executable. No server,
// speculative evaluator, sampling, or batch API is reachable from this entry.
#include <engine.hpp>
#include "resident_replay.hpp"
#include "effective_profile.hpp"
#include <herd_kv/p1_admission.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <unistd.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern char** environ;
extern "C" void herd_p1_logits_driver() {}

namespace {
constexpr int cap = herd::kv::p1::sage_rows, sage_vocab = herd::kv::p1::sage_vocabulary;
std::vector<int32_t> tokens(std::string_view csv) {
    std::vector<int32_t> result;
    for (;;) {
        int id = 0;
        const auto comma = csv.find(',');
        if (!herd::kv::p1_detail::uint_arg(csv.substr(0,comma),id) || id >= sage_vocab ||
            result.size() == cap)
            throw std::runtime_error("invalid or overlong Sage token list");
        result.push_back(id);
        if (comma == std::string_view::npos) return result;
        csv.remove_prefix(comma+1);
    }
}

void emit_ids(const std::vector<int32_t>& ids) {
    for (std::size_t i=0; i<ids.size(); ++i)
        std::cout << (i ? "," : "") << ids[i];
}
struct Case {
    std::vector<int32_t> prompt, forced;
    std::string path;
    std::int64_t length() const { return static_cast<std::int64_t>(prompt.size()+forced.size()); }
};

Case parse_case(std::string_view prompt_ids, std::string_view forced_ids, std::string_view output) {
    Case result{tokens(prompt_ids),tokens(forced_ids),std::string(output)};
    if (result.prompt.size() < 2 || result.length() > cap)
        throw std::runtime_error("requires >=2 prompt tokens and <=128 total prompt + forced tokens");
    return result;
}

struct CloseFile { void operator()(FILE* p) const { (void) std::fclose(p); } };
using Output = std::unique_ptr<FILE,CloseFile>;
Output open_output(const std::string& path) {
    const int fd = ::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
    if (fd < 0) throw std::runtime_error("cannot create fresh logits output");
    auto* const file = ::fdopen(fd,"wb");
    if (!file) {
        ::close(fd);
        throw std::runtime_error("cannot open logits output stream");
    }
    return Output(file);
}

void run_case(strata::poly::Engine& engine,const Case& data,Output out) {
    const auto& prompt = data.prompt;
    const auto& forced = data.forced;
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::cout << "P1_INPUT {\"prompt_ids\":[";
    emit_ids(prompt);
    std::cout << "],\"forced_ids\":[";
    emit_ids(forced);
    std::cout << "],\"batch\":0}" << std::endl;
    if (!out) out = open_output(data.path); // preserves legacy output timing.
    const auto dump = [&] {
        const float* row = engine.logits();
        if (!row) throw std::runtime_error("null logits");
        if (std::fwrite(row,sizeof(float),sage_vocab,out.get()) != sage_vocab)
            throw std::runtime_error("failed writing logits");
    };

    // The final prompt token has a separate eval, just like the legacy
    // replay and witnessed native generation; forced tokens stay serial.
    for (std::size_t at=0, limit=prompt.size()-1; at<limit;) {
        const int n = static_cast<int>(std::min(limit-at,static_cast<std::size_t>(engine.max_rows())));
        engine.eval(prompt.data()+at,n,false);
        at += static_cast<std::size_t>(n);
    }
    engine.eval(&prompt.back(),1,true);
    dump();
    for (const auto token : forced) {
        engine.eval(&token,1,true);
        dump();
    }
    if (std::fclose(out.release()) || engine.pos() != data.length())
        throw std::runtime_error("incomplete logits output or engine position");
    std::cout << "vocab=" << sage_vocab << " samples=" << forced.size()+1
              << " output=" << data.path << std::endl;
}

struct ResidentCleanup {
    strata::poly::Engine* engine;
    ~ResidentCleanup() { if (engine) herd::kv::p1::resident_finish(*engine); }
};
}

int main(int argc,char** argv) {
    try {
        constexpr std::array<std::string_view,9> names{"--model","--tokens","--decode","--out",
            "--tokens-b","--decode-b","--out-a1","--out-b","--out-a2"};
        std::array<std::string_view,names.size()> values{};
        const bool resident = argc == 17;
        if (argc != 9 && !resident)
            throw std::runtime_error("expected --model FILE --tokens IDS --decode IDS --out FILE");
        for (int i=1; i<argc; i+=2) {
            const auto index = std::find(names.begin(),names.end(),argv[i])-names.begin();
            if (index == static_cast<std::ptrdiff_t>(names.size()) ||
                !values.at(index).empty() || !argv[i+1][0] || std::string_view(argv[i+1]).substr(0,2) == "--")
                throw std::runtime_error("unexpected, duplicate, or empty argument");
            values.at(index) = argv[i+1];
        }
        for (std::size_t i=0;i<values.size();++i) {
            const bool required = i<3 || (resident ? i>3 : i==3);
            if (values[i].empty() == required)
                throw std::runtime_error("unexpected or missing mode-specific argument");
        }
        const auto a = parse_case(values[1],values[2],values[resident ? 6 : 3]);
        Case b, repeat;
        std::array<Output,3> outputs;
        const int experts = herd::kv::p1::parse_expert_pin(environ);
        if (resident) {
            if (!experts)
                throw std::runtime_error("resident replay requires canonical STRATA_GPU_EXPERTS=1..10240");
            b = parse_case(values[4],values[5],values[7]);
            repeat = a;
            repeat.path = values[8];
            if (b.prompt.size() <= a.prompt.size() || b.length() <= a.length() ||
                std::equal(a.prompt.begin(),a.prompt.end(),b.prompt.begin()))
                throw std::runtime_error("resident B must be longer and not extend the exact A prompt");
            if (a.path == b.path || a.path == repeat.path || b.path == repeat.path ||
                values[0] == b.path || values[0] == repeat.path)
                throw std::runtime_error("resident outputs and model must be distinct paths");
        }
        if (values[0] == a.path)
            throw std::runtime_error("model and output must be different paths");
        if (resident) {
            for (const auto* path : std::array<const std::string*,3>{&a.path,&b.path,&repeat.path})
                if (path->find_first_of("\r\n") != std::string::npos)
                    throw std::runtime_error("resident logits paths must fit one receipt line");
            // Atomically reserve each path before any engine work. Keep
            // failed outputs untrusted; only a full successful replay counts.
            outputs[0] = open_output(a.path);
            outputs[1] = open_output(b.path);
            outputs[2] = open_output(repeat.path);
        }

        using namespace strata::poly;
        Options options;
        options.model = values[0];
        options.kv_format = KvFmt::kQ8_0;
        options.batch = 0;
        options.max_context = cap;
        options.prompt_batch = cap;
        options.vram_reserve_mib = 1024;
        options.graphs = false;
        options.window = 1;
        options.draft = false;
        options.cpu_share = 0;
        options.expert_swaps = 0;
        auto engine = Engine::open(options);
        const ResidentCleanup cleanup{resident ? engine.get() : nullptr};
        if (engine->n_vocab() != sage_vocab || engine->max_rows() < 1)
            throw std::runtime_error("unexpected Sage vocabulary or eval row limit");

        if (experts) herd::kv::p1::attest_effective_profile(*engine,experts);
        if (!resident) {
            run_case(*engine,a,{});
            if (experts) herd::kv::p1::attest_pinned_experts(*engine,experts);
            return 0;
        }
        const std::array<const Case*,3> cases{&a,&b,&repeat};
        constexpr std::array<const char*,3> labels{"A1","B","A2"};
        herd::kv::p1::resident_check(*engine,0);
        for (std::size_t i=0; i<cases.size(); ++i) {
            std::fprintf(stderr,"P1_REPLAY_BEGIN case=%s pos=0\n",labels[i]);
            run_case(*engine,*cases[i],std::move(outputs[i]));
            herd::kv::p1::attest_pinned_experts(*engine,experts);
            herd::kv::p1::resident_check(*engine,cases[i]->length());
            std::fprintf(stderr,"P1_REPLAY_END case=%s pos=%lld\n",labels[i],
                         static_cast<long long>(engine->pos()));
            if (i+1 < cases.size()) {
                herd::kv::p1::resident_reset(*engine,cases[i]->length());
                std::fprintf(stderr,"P1_REPLAY_RESET from=%s pos=0\n",labels[i]);
            }
        }
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << "kv-p1 logits: " << failure.what() << '\n';
        return 1;
    }
}
