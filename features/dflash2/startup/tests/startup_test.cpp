// The startup decision is a pure function of an environment, so every refusal
// is covered here without a device, a checkpoint, or Dobby. What is asserted is
// the property an operator relies on: a plan never says "install" while some
// condition that makes the install pointless is true, and every refusal names
// the condition instead of degrading into a silent one-token round.
//
// This translation unit deliberately does not call install_planned(): that one
// names the engine's own symbol, which is the whole reason it cannot be part of
// a decision test.
#include <dflash2/startup.hpp>
#include <dflash2/target_gate.hpp>

#include <cstdio>
#include <cstring>
#include <string>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

// A table stands in for the process environment: the parser must read exactly
// the two names it documents and nothing else.
const char* fake_getenv(const char* name) {
    if (std::strcmp(name, "HERD_DFLASH2_CHECKPOINT") == 0) return "/models/q4_k_m.gguf";
    if (std::strcmp(name, "HERD_DFLASH2_MAX_ROWS") == 0) return "3";
    return nullptr;
}

const char* empty_checkpoint(const char* name) {
    if (std::strcmp(name, "HERD_DFLASH2_CHECKPOINT") == 0) return "";
    return nullptr;
}

const char* bad_rows(const char* name) {
    if (std::strcmp(name, "HERD_DFLASH2_CHECKPOINT") == 0) return "/models/q4_k_m.gguf";
    if (std::strcmp(name, "HERD_DFLASH2_MAX_ROWS") == 0) return "8";
    return nullptr;
}

const char* non_numeric_rows(const char* name) {
    if (std::strcmp(name, "HERD_DFLASH2_CHECKPOINT") == 0) return "/models/q4_k_m.gguf";
    if (std::strcmp(name, "HERD_DFLASH2_MAX_ROWS") == 0) return "x7";
    return nullptr;
}

bool contains(const std::string& text, const char* needle) {
    return text.find(needle) != std::string::npos;
}

}  // namespace

int main() {
    using namespace herd::dflash2;

    expect(target_refusal(true, false, false, false) == nullptr, "Qwen35 without native draft is eligible");
    expect(std::strstr(target_refusal(false, false, false, false), "Inkling2") != nullptr,
           "Inkling2 is named before capture setup");
    expect(std::strstr(target_refusal(false, true, false, false), "DSpark") != nullptr,
           "draft-model is named before capture setup");
    expect(target_refusal(true, false, true, false) != nullptr, "native MTP is refused");
    expect(target_refusal(true, false, false, true) != nullptr, "native block drafter is refused");

    // No environment at all is the ordinary shippable state: the feature is
    // present in the binary and carries nothing, which must not look like a
    // failure.
    {
        const StartupPlan plan = plan_startup(nullptr);
        expect(!plan.should_install(), "a null getenv installs nothing");
        expect(plan.refusal == StartupRefusal::disabled, "null getenv reads as disabled");
        expect(plan.env.checkpoint.empty(), "no environment leaves the checkpoint unset");
        expect(plan.env.max_rows == kLookupMaxRows, "the default row count is the largest window allows");
        expect(std::strlen(refusal_text(plan.refusal)) > 0, "every refusal has text");
    }

    // An empty value is the same as an unset one: an empty string in a service
    // unit is the usual way an operator clears the variable.
    {
        const StartupPlan plan = plan_startup(empty_checkpoint);
        expect(plan.refusal == StartupRefusal::disabled, "an empty checkpoint is disabled");
    }

    // A checkpoint with a stated row count is read back exactly.
    {
        const StartupPlan plan = plan_startup(fake_getenv);
        expect(plan.env.checkpoint == "/models/q4_k_m.gguf", "the checkpoint is carried");
        expect(plan.env.max_rows == 3, "the stated row count is parsed");
        expect(plan.should_install() || plan.refusal == StartupRefusal::entry_not_patchable,
               "a complete environment is installable or refused for padding only");
    }

    // A row count outside 1..7 is refused, never clamped: seven is the largest
    // proposal the eight-row window can carry, and clamping would hide the
    // operator's mistake behind a correct-looking number.
    {
        const StartupPlan plan = plan_startup(bad_rows);
        expect(!plan.should_install(), "eight rows is refused");
        expect(plan.refusal == StartupRefusal::bad_max_rows, "an oversized row count names the row count");
    }
    {
        const StartupPlan plan = plan_startup(non_numeric_rows);
        expect(!plan.should_install(), "a non-numeric row count is refused");
        expect(plan.refusal == StartupRefusal::bad_max_rows, "a malformed value names the row count");
    }

    // The plan overload and the environment overload must agree, because the
    // installer only sees the plan.
    {
        StartupEnv env;
        env.checkpoint = "/models/q4_k_m.gguf";
        env.max_rows = 7;
        const StartupPlan direct = plan_startup(env);
        expect(direct.env.max_rows == 7, "the plan keeps the environment it decided on");
#ifdef HERD_DFLASH2_LOOKUP_PATCHABLE
        expect(direct.should_install(), "seven rows is installable in a padded build");
#else
        expect(direct.refusal == StartupRefusal::entry_not_patchable,
               "an unpadded build refuses even a complete environment");
#endif
    }
    {
        StartupEnv env;
        env.checkpoint = "/models/q4_k_m.gguf";
        env.max_rows = 0;
        const StartupPlan plan = plan_startup(env);
        expect(!plan.should_install(), "zero rows is refused");
    }
    {
        StartupEnv env;
        env.checkpoint = "/models/q4_k_m.gguf";
        env.max_rows = 9;
        const StartupPlan plan = plan_startup(env);
        expect(!plan.should_install(), "nine rows is refused");
    }
    {
        StartupEnv env;  // no checkpoint, but a plausible row count
        env.max_rows = 4;
        const StartupPlan plan = plan_startup(env);
        expect(plan.refusal == StartupRefusal::disabled, "a row count without a checkpoint stays disabled");
    }

    // The status line is the only thing an operator sees. It must name the
    // refusal when there is one, and when a drafter is planned it must name the
    // checkpoint, the row count and whether the entry is patched - the three
    // facts that decide whether anything will be drafted.
    {
        const StartupPlan off = plan_startup(nullptr);
        const std::string line = describe(off, false, LookupSeamStats{});
        expect(contains(line, "off"), "a refused plan says off");
        expect(contains(line, "HERD_DFLASH2_CHECKPOINT"), "the refusal names the variable");
    }
    {
        StartupEnv env;
        env.checkpoint = "/models/q4_k_m.gguf";
        env.max_rows = 7;
        const StartupPlan plan = plan_startup(env);
        if (plan.should_install()) {
            LookupSeamStats stats;
            stats.calls = 12;
            stats.drafted = 11;
            stats.fell_back = 1;
            const std::string line = describe(plan, true, stats);
            expect(contains(line, "q4_k_m.gguf"), "the status names the checkpoint");
            expect(contains(line, "7"), "the status states the row count");
            expect(contains(line, "entry patched"), "the status states whether the entry is patched");
            expect(contains(line, "drafted 11"), "the status carries the drafter counter");
            expect(contains(line, "fell back 1"), "the status carries the fallback counter");
            // A patched entry with no round asking is the one silent failure an
            // operator cannot see from the outside, so the line says it.
            const std::string idle = describe(plan, true, LookupSeamStats{});
            expect(contains(idle, "--lookup"), "an idle patch names the missing switch");
        } else {
            const std::string line = describe(plan, false, LookupSeamStats{});
            expect(contains(line, "off"), "an unpadded build says off");
        }
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("herd.dflash2_startup: all checks passed\n");
    return 0;
}
