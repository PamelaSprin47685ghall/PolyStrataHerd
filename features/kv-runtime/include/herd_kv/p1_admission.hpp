#pragma once

#include <array>
#include <cstddef>
#include <limits>
#include <string_view>

namespace herd::kv {

inline constexpr std::string_view p1_trace_owner = "kv-p1-trace";

enum class P1Admission {
    disabled, accepted, not_sole_owner, malformed_cli, duplicate_flag,
    unsupported_flag, missing_input, not_hip, wrong_geometry, not_native_q8,
    nonresident, batched, graphs, lookup, draft, window, split, not_offline_text
};

constexpr std::string_view p1_admission_reason(P1Admission state) noexcept {
    switch (state) {
    case P1Admission::disabled: return "disabled";
    case P1Admission::accepted: return "accepted";
    case P1Admission::not_sole_owner: return "explicit-sole-owner-required";
    case P1Admission::malformed_cli: return "malformed-cli";
    case P1Admission::duplicate_flag: return "duplicate-cli-flag";
    case P1Admission::unsupported_flag: return "unsupported-cli-flag";
    case P1Admission::missing_input: return "model-and-offline-tokens-required";
    case P1Admission::not_hip: return "hip-required";
    case P1Admission::wrong_geometry: return "unsupported-model-geometry";
    case P1Admission::not_native_q8: return "native-q8-required";
    case P1Admission::nonresident: return "resident-only";
    case P1Admission::batched: return "single-sequence-required";
    case P1Admission::graphs: return "graphs-must-be-off";
    case P1Admission::lookup: return "lookup-must-be-off";
    case P1Admission::draft: return "draft-must-be-off";
    case P1Admission::window: return "window-must-be-one";
    case P1Admission::split: return "layer-split-unsupported";
    case P1Admission::not_offline_text: return "offline-text-only";
    }
    return "invalid-admission-state";
}

struct P1Profile {
    bool hip = false;
    std::string_view architecture;
    int query_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;

    // Defaults at the pinned upstream CLI, before Options normalization.
    bool native_q8 = false;
    int kv_resident = 0;
    int batch = 0;
    bool graphs = true;
    int lookup = 3;
    bool draft = true;
    int window = 0; // automatic upstream (not equivalent to --window 1)
    bool batch_mtp = false; // also validate after upstream env processing
    bool external_draft = false;
    bool layer_split = false;
    bool text_only = false;
    bool offline_tokens = false;
};

namespace p1_detail {
constexpr bool space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

constexpr std::string_view trim(std::string_view s) noexcept {
    while (!s.empty() && space(s.front())) s.remove_prefix(1);
    while (!s.empty() && space(s.back())) s.remove_suffix(1);
    return s;
}

// Exact unmodified selector only; builds of the experiment may also contain
// other modules. Do not turn "all", default selection, or selector composition
// into permission to activate the tracer.
constexpr bool mentions_implicit_trace(std::string_view selection) noexcept {
    while (!selection.empty()) {
        const auto pos = selection.find_first_of(",;");
        auto token = trim(selection.substr(0, pos));
        if (!token.empty() && token.front() == '+') {
            token.remove_prefix(1);
            token = trim(token);
        }
        if (token == p1_trace_owner || token == "all") return true;
        if (pos == std::string_view::npos) break;
        selection.remove_prefix(pos + 1);
    }
    return false;
}

constexpr P1Admission check_mode(const P1Profile& p) noexcept {
    if (!p.native_q8) return P1Admission::not_native_q8;
    if (p.kv_resident != 0) return P1Admission::nonresident;
    if (p.batch != 0 || p.batch_mtp) return P1Admission::batched;
    if (p.graphs) return P1Admission::graphs;
    if (p.lookup != 0) return P1Admission::lookup;
    if (p.draft || p.external_draft) return P1Admission::draft;
    if (p.window != 1) return P1Admission::window;
    if (p.layer_split) return P1Admission::split;
    if (!p.text_only || !p.offline_tokens) return P1Admission::not_offline_text;
    return P1Admission::accepted;
}

constexpr bool uint_arg(std::string_view s, int& out) noexcept {
    if (s.empty()) return false;
    int value = 0;
    for (const char c : s) {
        if (c < '0' || c > '9') return false;
        const int digit = c - '0';
        if (value > (std::numeric_limits<int>::max() - digit) / 10) return false;
        value = value * 10 + digit;
    }
    out = value;
    return true;
}

enum class Flag {
    model, tokens, no_graphs, no_draft, kv, lookup, window, batch, kv_resident,
    kv_whole, max_context, max_new, vram_reserve, expert_reserve, prompt_batch,
    threads, temperature, seed, top_k, top_probs, eos_ids, count
};

constexpr Flag identify(std::string_view a) noexcept {
    if (a == "--model") return Flag::model;
    if (a == "--tokens") return Flag::tokens;
    if (a == "--no-graphs") return Flag::no_graphs;
    if (a == "--no-draft") return Flag::no_draft;
    if (a == "--kv") return Flag::kv;
    if (a == "--lookup") return Flag::lookup;
    if (a == "--window") return Flag::window;
    if (a == "--batch" || a == "--slots") return Flag::batch;
    if (a == "--kv-resident") return Flag::kv_resident;
    if (a == "--kv-whole") return Flag::kv_whole;
    if (a == "--max-context") return Flag::max_context;
    if (a == "--max-new") return Flag::max_new;
    if (a == "--vram-reserve-mib") return Flag::vram_reserve;
    if (a == "--expert-gpu-reserve-mib") return Flag::expert_reserve;
    if (a == "--prompt-batch") return Flag::prompt_batch;
    if (a == "--threads") return Flag::threads;
    if (a == "--temperature") return Flag::temperature;
    if (a == "--seed") return Flag::seed;
    if (a == "--top-k") return Flag::top_k;
    if (a == "--top-probs") return Flag::top_probs;
    if (a == "--eos-ids") return Flag::eos_ids;
    return Flag::count;
}
} // namespace p1_detail

constexpr P1Admission admit_p1_trace(std::string_view raw_modules, const P1Profile& p) noexcept {
    if (raw_modules != p1_trace_owner)
        return p1_detail::mentions_implicit_trace(raw_modules) ? P1Admission::not_sole_owner : P1Admission::disabled;
    if (!p.hip) return P1Admission::not_hip;
    if (p.architecture != "qwen35moe" || p.query_heads != 16 || p.kv_heads != 2 || p.head_dim != 256)
        return P1Admission::wrong_geometry;
    return p1_detail::check_mode(p);
}

// Raw CLI evidence complements (never replaces) the independent effective
// Engine::Options/GGUF check. For an executable wrapper, argv[0] is its name.
// Refuse unlisted options, malformed values and duplicate aliases rather than
// let flag position or upstream normalizers quietly broaden the trace profile.
// A failure leaves out untouched. argv validation does not open model files
// or @FILE token lists; native CLI still parses content and bounds the prompt.
inline P1Admission inspect_p1_cli(int argc, const char* const* argv, P1Profile& out) noexcept {
    using p1_detail::Flag;
    if (argc < 1 || !argv || !argv[0] || !argv[0][0]) return P1Admission::malformed_cli;
    auto p = out;
    const P1Profile defaults;
    p.native_q8 = defaults.native_q8;
    p.kv_resident = defaults.kv_resident;
    p.batch = defaults.batch;
    p.graphs = defaults.graphs;
    p.lookup = defaults.lookup;
    p.draft = defaults.draft;
    p.window = defaults.window;
    p.text_only = false;
    p.offline_tokens = false;
    std::array<bool, static_cast<std::size_t>(Flag::count)> seen{};
    const auto had = [&](Flag f) { return seen[static_cast<std::size_t>(f)]; };
    for (int i = 1; i < argc; ++i) {
        if (!argv[i]) return P1Admission::malformed_cli;
        const auto flag = p1_detail::identify(argv[i]);
        if (flag == Flag::count) return P1Admission::unsupported_flag;
        auto& present = seen[static_cast<std::size_t>(flag)];
        if (present) return P1Admission::duplicate_flag;
        present = true;
        switch (flag) {
        case Flag::no_graphs: p.graphs = false; continue;
        case Flag::no_draft: p.draft = false; continue;
        case Flag::kv_whole: continue;
        default: break;
        }
        if (++i >= argc || !argv[i]) return P1Admission::malformed_cli;
        const std::string_view value(argv[i]);
        if (value.empty() || value.substr(0, 2) == "--") return P1Admission::malformed_cli;
        if (flag == Flag::model || flag == Flag::tokens || flag == Flag::eos_ids) continue;
        if (flag == Flag::kv) {
            p.native_q8 = value == "q8_0";
            continue;
        }
        if (flag == Flag::temperature) {
            if (value != "0" && value != "0.0") return P1Admission::malformed_cli;
            continue;
        }
        int n = 0;
        if (!p1_detail::uint_arg(value, n)) return P1Admission::malformed_cli;
        switch (flag) {
        case Flag::lookup: p.lookup = n; break;
        case Flag::window: p.window = n; break;
        case Flag::batch: p.batch = n; break;
        case Flag::kv_resident: p.kv_resident = n; break;
        case Flag::max_context:
        case Flag::max_new:
        case Flag::prompt_batch:
            if (n == 0) return P1Admission::malformed_cli;
            break;
        default: break;
        }
    }
    if (!had(Flag::model) || !had(Flag::tokens)) return P1Admission::missing_input;
    p.text_only = true;
    p.offline_tokens = true;
    const auto mode = p1_detail::check_mode(p);
    if (mode != P1Admission::accepted) return mode;
    out = p;
    return P1Admission::accepted;
}

} // namespace herd::kv
