// The startup decision for the DFlash2 drafter: read the environment, decide
// whether a seam may be installed, say so in one line.
//
// The reason this is a separate unit rather than three lines inside the seam:
// the seam cannot tell a working install from an inert one. `DobbyHook` succeeds
// on any patchable entry, and a binary whose hooked translation unit was never
// padded still hooks something - just not an entry the round can survive. The
// build decides that, so the build states it as a macro, and this unit refuses
// to plan an install when the macro is absent. A refusal here costs one line of
// startup output; the alternative costs a decode measured against the wrong
// explanation.
#include <dflash2/startup.hpp>

#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace herd::dflash2 {
namespace {

// A decimal integer, all digits, no sign, no whitespace, and inside 1..7.
// std::strtol would accept " 7x" and "0x7", and a row count that large is not a
// rounding error: 8 rows is the window, and kLookupMaxRows is one less.
bool parse_rows(const char* text, int* out) noexcept {
    if (text == nullptr || text[0] == '\0') return false;
    int value = 0;
    for (const char* p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        value = value * 10 + (*p - '0');
        if (value > kLookupMaxRows) return false;   // no overflow: rejected first
    }
    if (value < 1) return false;
    *out = value;
    return true;
}

const char* basename_of(const std::string& path) noexcept {
    const std::size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path.c_str() : path.c_str() + slash + 1;
}

} // namespace

const char* refusal_text(StartupRefusal refusal) noexcept {
    switch (refusal) {
        case StartupRefusal::none:
            return "the seam may be installed";
        case StartupRefusal::disabled:
            return "HERD_DFLASH2_CHECKPOINT is unset or empty: no drafter is carried";
        case StartupRefusal::bad_max_rows:
            return "HERD_DFLASH2_MAX_ROWS must be an integer in 1..7: no drafter is carried";
        case StartupRefusal::entry_not_patchable:
            return "this build did not pad src/spec/suffix_drafter.cpp: the seam would install "
                   "into an entry the round cannot reach, so no drafter is carried";
    }
    return "unknown refusal";
}

StartupPlan plan_startup(const StartupEnv& env) noexcept {
    StartupPlan plan;
    plan.env = env;
    if (env.checkpoint.empty()) {
        plan.refusal = StartupRefusal::disabled;
        return plan;
    }
#ifndef HERD_DFLASH2_LOOKUP_PATCHABLE
    plan.refusal = StartupRefusal::entry_not_patchable;
    return plan;
#else
    if (env.max_rows < 1 || env.max_rows > kLookupMaxRows) {
        plan.refusal = StartupRefusal::bad_max_rows;
        return plan;
    }
    plan.refusal = StartupRefusal::none;
    return plan;
#endif
}

StartupPlan plan_startup(GetenvFn get) noexcept {
    StartupEnv env;
    if (get != nullptr) {
        const char* checkpoint = get("HERD_DFLASH2_CHECKPOINT");
        if (checkpoint != nullptr) env.checkpoint = checkpoint;
        const char* rows = get("HERD_DFLASH2_MAX_ROWS");
        if (rows != nullptr && rows[0] != '\0') {
            int parsed = 0;
            if (!parse_rows(rows, &parsed)) {
                // Keep the stated text in the refusal: the operator can see which
                // value was rejected instead of guessing at the default.
                StartupPlan plan;
                plan.env = env;
                plan.refusal = StartupRefusal::bad_max_rows;
                return plan;
            }
            env.max_rows = parsed;
        }
    }
    return plan_startup(env);
}

std::string describe(const StartupPlan& plan, bool live, const LookupSeamStats& stats) {
    std::string line = "dflash2: ";
    if (!plan.should_install()) {
        line += "off (";
        line += refusal_text(plan.refusal);
        line += ")";
        return line;
    }
    line += "checkpoint ";
    line += basename_of(plan.env.checkpoint);
    line += ", up to ";
    line += std::to_string(plan.env.max_rows);
    line += " guess(es) per round, ";
    line += live ? "entry patched" : "entry NOT patched";
    // The counters separate the two silent failures an operator cannot tell
    // apart from the outside: a round that never asked (lookup off, or `most`
    // resolved to 1) and a drafter that always declined (empty prefix).
    line += "; rounds ";
    line += std::to_string(stats.calls);
    line += ", drafted ";
    line += std::to_string(stats.drafted);
    line += ", fell back ";
    line += std::to_string(stats.fell_back);
    if (live && stats.calls == 0)
        line += " (no round asked for a proposal: --lookup N with N >= 1 is required, and the "
                "lookup round is the single-sequence round, so a --batch service that serves "
                "through its slot loop never reaches it)";
    else if (live && stats.drafted == 0 && stats.fell_back > 0)
        // Two different faults print the same counters: a drafter that always
        // declined, and a draft source that never built (its factory refused the
        // checkpoint). The seam cannot tell them apart, so the line names both
        // instead of implying the drafter ran and lost.
        line += " (every asking round fell back: either the source proposed no rows, or it "
                "was never built - its factory's message is on the source's own stats)";
    return line;
}

} // namespace herd::dflash2
