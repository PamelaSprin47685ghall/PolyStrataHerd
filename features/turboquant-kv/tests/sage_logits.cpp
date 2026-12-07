// Teacher-forced q8_0 logits: native-endian IEEE binary32, one vocabulary row
// after the full prompt and one after each --decode token, with no header.
// Run with identical arguments under HERD_MODULES=none and turboquant-kv;
// pass the printed vocabulary size to compare_logits.py.
// With HERD_BUILD_TESTS=ON, run the Turbo6 invocation with
// HERD_TURBOQUANT_DIAG_V=1 HERD_MODULES=turboquant-kv to log, on stderr,
// per-attention-layer actual V input versus decoded cache statistics. The
// first and last row of each store are sampled (including absolute token 0).
// This synchronous diagnostic requires graphs disabled, as this driver does.
#include <engine.hpp>

extern const bool herd_yarn_no_session = true;

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
std::vector<int32_t> parse_tokens(const std::string& value, const char* option) {
    std::vector<int32_t> tokens;
    std::string_view remaining(value);
    while (true) {
        const auto comma = remaining.find(',');
        const auto part = remaining.substr(0, comma);
        int32_t token = 0;
        const auto result = std::from_chars(part.data(), part.data() + part.size(), token);
        if (part.empty() || result.ec != std::errc{} || result.ptr != part.data() + part.size() || token < 0)
            throw std::runtime_error(std::string(option) + " requires a nonempty comma-separated list of nonnegative integer token IDs");
        tokens.push_back(token);
        if (comma == std::string_view::npos) break;
        remaining.remove_prefix(comma + 1);
    }
    return tokens;
}

std::vector<int32_t> read_tokens_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open tokens file: " + path);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto is_separator = [](char c) {
        return c == ',' || c == ' ' || c == '\n' || c == '\r' || c == '\t';
    };
    std::vector<int32_t> tokens;
    size_t pos = 0;
    while (true) {
        while (pos < text.size() && is_separator(text[pos])) ++pos;
        if (pos >= text.size()) break;
        const size_t begin = pos;
        while (pos < text.size() && !is_separator(text[pos])) ++pos;
        const std::string_view part(text.data() + begin, pos - begin);
        int32_t token = 0;
        const auto result = std::from_chars(part.data(), part.data() + part.size(), token);
        if (result.ec != std::errc{} || result.ptr != part.data() + part.size() || token < 0)
            throw std::runtime_error("tokens file contains an invalid token ID: " + std::string(part));
        tokens.push_back(token);
    }
    if (tokens.empty()) throw std::runtime_error("tokens file contains no token IDs: " + path);
    return tokens;
}

void usage(const char* program) {
    std::cerr << "Usage: " << program << " --model FILE (--tokens ID[,ID...] | --tokens-file FILE) --decode ID[,ID...] --out FILE\n"
              << "  optional: --max-context N --vram-reserve-mib N --expert-gpu-reserve-mib N\n"
              << "Writes native-endian float32 logits for the prompt and each teacher-forced decode token.\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model, prompt_arg, decode_arg, tokens_file_arg, out_path;
        int max_context_arg = -1;
        int vram_reserve_arg = -1;
        int expert_reserve_arg = -1;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--help") { usage(argv[0]); return 0; }
            std::string* target = nullptr;
            if (arg == "--model") target = &model;
            else if (arg == "--tokens") target = &prompt_arg;
            else if (arg == "--decode") target = &decode_arg;
            else if (arg == "--tokens-file") target = &tokens_file_arg;
            else if (arg == "--out") target = &out_path;
            if (target) {
                if (!target->empty()) throw std::runtime_error("duplicate argument: " + arg);
                if (++i == argc || argv[i][0] == '\0') throw std::runtime_error("missing value for " + arg);
                *target = argv[i];
                continue;
            }
            int* number = nullptr;
            if (arg == "--max-context") number = &max_context_arg;
            else if (arg == "--vram-reserve-mib") number = &vram_reserve_arg;
            else if (arg == "--expert-gpu-reserve-mib") number = &expert_reserve_arg;
            if (!number) throw std::runtime_error("unknown argument: " + arg);
            if (*number != -1) throw std::runtime_error("duplicate argument: " + arg);
            if (++i == argc || argv[i][0] == '\0') throw std::runtime_error("missing value for " + arg);
            const std::string_view value(argv[i]);
            int parsed = 0;
            const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
            if (value.empty() || result.ec != std::errc{} || result.ptr != value.data() + value.size() || parsed < 0)
                throw std::runtime_error(arg + " requires a nonnegative integer");
            if (arg == "--max-context" && parsed == 0)
                throw std::runtime_error("--max-context requires a positive integer");
            *number = parsed;
        }
        const bool have_tokens = !prompt_arg.empty();
        const bool have_tokens_file = !tokens_file_arg.empty();
        if (have_tokens == have_tokens_file)
            throw std::runtime_error("exactly one of --tokens or --tokens-file is required");
        if (model.empty() || decode_arg.empty() || out_path.empty())
            throw std::runtime_error("--model, --decode and --out are required");
        const auto prompt = have_tokens_file ? read_tokens_file(tokens_file_arg) : parse_tokens(prompt_arg, "--tokens");
        const auto decode = parse_tokens(decode_arg, "--decode");
        const int max_context = max_context_arg > 0 ? max_context_arg : 32768;
        const size_t context = static_cast<size_t>(max_context);
        if (prompt.size() > context || decode.size() > context - prompt.size())
            throw std::runtime_error("--tokens plus --decode exceeds max_context " + std::to_string(max_context));

        strata::poly::Options options;
        options.model = model;
        options.kv_format = strata::poly::KvFmt::kQ8_0;
        options.batch = 2;
        options.max_context = max_context;
        options.vram_reserve_mib = vram_reserve_arg >= 0 ? vram_reserve_arg : 1024;
        if (expert_reserve_arg >= 0) options.expert_gpu_reserve_mib = expert_reserve_arg;
        options.graphs = false;
        options.dump = std::getenv("HERD_DIAG_LAYERS") != nullptr;
        options.window = 1;
        options.draft = false;
        options.cpu_share = 0;
        options.expert_swaps = 0;
        auto engine = strata::poly::Engine::open(options);
        const int vocab = engine->n_vocab();
        if (vocab <= 0) throw std::runtime_error("model has invalid vocabulary size");
        for (const auto* list : {&prompt, &decode})
            for (int32_t token : *list)
                if (token >= vocab) throw std::runtime_error("token ID " + std::to_string(token) + " is outside vocabulary size " + std::to_string(vocab));
        const int max_rows = engine->max_rows();
        if (max_rows <= 0) throw std::runtime_error("engine reported invalid maximum prefill rows");
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "requires IEEE binary32 float");
        std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot open output file: " + out_path);
        auto write_logits = [&] {
            const float* logits = engine->logits();
            if (!logits) throw std::runtime_error("engine returned null logits");
            out.write(reinterpret_cast<const char*>(logits), static_cast<std::streamsize>(vocab) * sizeof(float));
            if (!out) throw std::runtime_error("failed writing logits to: " + out_path);
        };
        for (size_t at = 0; at < prompt.size();) {
            const int n = static_cast<int>(std::min(prompt.size() - at, static_cast<size_t>(max_rows)));
            const bool last = at + n == prompt.size();
            engine->eval(prompt.data() + at, n, last);
            at += n;
        }
        write_logits();
        for (const int32_t token : decode) {
            engine->eval(&token, 1, true);
            write_logits();
        }
        out.close();
        if (!out) throw std::runtime_error("failed closing output file: " + out_path);
        std::cout << "vocab=" << vocab << " samples=" << decode.size() + 1 << " output=" << out_path << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "sage_logits: " << e.what() << '\n';
        usage(argv[0]);
        return 1;
    }
}
