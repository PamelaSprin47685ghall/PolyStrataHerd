#include <dflash2/source_plan.hpp>

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>

namespace herd {
namespace dflash2 {
namespace {

// Reads one variable, distinguishing "not set" from "set to nothing". An empty
// value is kept: every field refuses it on its own, and a service that exported
// an empty string did state something, so silently reading the default would
// hide the export.
std::optional<std::string> read(const EnvLookup& get, const char* name) {
    if (!get) return std::nullopt;
    return get(name);
}

bool parse_float(const std::string& text, float* out) {
    if (text.empty()) return false;
    char* end = nullptr;
    const float parsed = std::strtof(text.c_str(), &end);
    // strtof accepts "nan", "inf" and "-inf"; all three are refused, because a
    // temperature that is not a number makes every selection a coin flip the
    // operator never asked for.
    if (end != text.c_str() + text.size()) return false;
    if (!std::isfinite(parsed) || parsed < 0.0f || parsed > 100.0f) return false;
    *out = parsed;
    return true;
}

bool parse_int(const std::string& text, long* out) {
    if (text.empty()) return false;
    char* end = nullptr;
    const long parsed = std::strtol(text.c_str(), &end, 10);
    if (end != text.c_str() + text.size()) return false;
    *out = parsed;
    return true;
}

bool parse_u64(const std::string& text, uint64_t* out) {
    if (text.empty()) return false;
    char* end = nullptr;
    // strtoull accepts a leading '-' and wraps it; a seed that silently becomes
    // its own two's complement is the kind of value a run cannot be reproduced
    // with, so the sign is refused before the conversion.
    if (text.front() == '-') return false;
    errno = 0;
    const unsigned long long parsed = std::strtoull(text.c_str(), &end, 10);
    // A value past 2^64-1 comes back as ULLONG_MAX with ERANGE set: that is a
    // number the operator did not state, so it is refused rather than clamped.
    if (errno == ERANGE) return false;
    if (end != text.c_str() + text.size()) return false;
    *out = static_cast<uint64_t>(parsed);
    return true;
}

std::string quote(const std::string& text) { return "\"" + text + "\""; }

}  // namespace

std::optional<SourcePlan> plan_from_env(const EnvLookup& get, std::string* why) {
    auto refuse = [why](std::string message) -> std::optional<SourcePlan> {
        if (why) *why = std::move(message);
        return std::nullopt;
    };

    SourcePlan plan;

    const std::optional<std::string> checkpoint = get ? get("HERD_DFLASH2_CHECKPOINT") : std::nullopt;
    if (!checkpoint || checkpoint->empty()) {
        return refuse("HERD_DFLASH2_CHECKPOINT is not set: the DFlash2 drafter has no default checkpoint, "
                      "so a process that installs the lookup seam without it would draft nothing");
    }
    plan.checkpoint = *checkpoint;

    std::error_code ec;
    const bool exists = std::filesystem::exists(plan.checkpoint, ec);
    if (ec || !exists) {
        // Checked here, not only at load time: an environment that names a file
        // that is not there is a configuration mistake, and it should be reported
        // once at startup instead of once per service restart inside a round.
        return refuse("HERD_DFLASH2_CHECKPOINT names no readable file: " + quote(plan.checkpoint) +
                      (ec ? " (" + ec.message() + ")" : ""));
    }

    if (const std::optional<std::string> text = read(get, "HERD_DFLASH2_TEMPERATURE")) {
        float parsed = 0.0f;
        if (!parse_float(*text, &parsed)) {
            return refuse("HERD_DFLASH2_TEMPERATURE must be a finite value in 0..100, got " + quote(*text));
        }
        plan.config.temperature = parsed;
    }

    if (const std::optional<std::string> text = read(get, "HERD_DFLASH2_TOP_K")) {
        long parsed = 0;
        if (!parse_int(*text, &parsed) || parsed < 1 || parsed > 256) {
            // The upper bound is the checkpoint's own selector width ceiling; the
            // lower one is that a shortlist of zero selects nothing.
            return refuse("HERD_DFLASH2_TOP_K must be an integer in 1..256, got " + quote(*text));
        }
        plan.config.top_k = static_cast<int>(parsed);
    }

    if (const std::optional<std::string> text = read(get, "HERD_DFLASH2_SEED")) {
        uint64_t parsed = 0;
        if (!parse_u64(*text, &parsed)) {
            return refuse("HERD_DFLASH2_SEED must be an unsigned decimal, got " + quote(*text));
        }
        plan.config.seed = parsed;
    }

    return plan;
}

std::optional<std::string> refuse_reason(const SourcePlan& plan, const TargetPorts& ports) {
    if (plan.checkpoint.empty()) {
        return std::string("the draft plan names no checkpoint");
    }
    if (ports.io == nullptr) {
        return std::string("the target lent no token table: embeddings and logits are unavailable, "
                           "so the drafter could propose nothing");
    }
    if (!ports.prefix) {
        return std::string("the target lent no prefix provider: no captured feature rows, "
                           "so every proposal would be empty");
    }
    return std::nullopt;
}

}  // namespace dflash2
}  // namespace herd
