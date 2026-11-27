// Host-only: the plan a service states and the reasons it is refused.
//
// Nothing here needs a card or a checkpoint: the rules decide whether a service
// drafts at all, so a machine that cannot run the drafter must still be able to
// check that it would refuse for the stated reason instead of failing later
// inside a round.
#include <dflash2/source_plan.hpp>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <string>

using namespace herd::dflash2;  // the test states the plan's names as a service would

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

// An environment built from a literal table, so the test states exactly what a
// service would have exported.
struct Env {
    std::map<std::string, std::string> values;
    std::optional<std::string> operator()(const char* name) const {
        auto it = values.find(name);
        if (it == values.end()) return std::nullopt;
        return it->second;
    }
};

std::string temp_checkpoint() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::filesystem::path file = dir / "herd-dflash2-source-plan-test.gguf";
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out << "not a real checkpoint";
    out.close();
    return file.string();
}

}  // namespace

int main() {
    const std::string checkpoint = temp_checkpoint();
    Env base;
    base.values["HERD_DFLASH2_CHECKPOINT"] = checkpoint;

    // --- the checkpoint is the one thing with no default ---
    {
        std::string why;
        Env env;
        check(!plan_from_env(env, &why).has_value(), "an unset checkpoint plans nothing");
        check(why.find("HERD_DFLASH2_CHECKPOINT") != std::string::npos,
              "the refusal names the variable");
    }
    {
        std::string why;
        Env env;
        env.values["HERD_DFLASH2_CHECKPOINT"] = "";
        check(!plan_from_env(env, &why).has_value(), "an empty checkpoint plans nothing");
        check(why.find("HERD_DFLASH2_CHECKPOINT") != std::string::npos,
              "an empty checkpoint names the variable");
    }
    {
        std::string why;
        Env env;
        env.values["HERD_DFLASH2_CHECKPOINT"] = "/nonexistent/herd/dflash2.gguf";
        check(!plan_from_env(env, &why).has_value(), "a missing checkpoint file plans nothing");
        check(why.find("/nonexistent/herd/dflash2.gguf") != std::string::npos,
              "the refusal names the path it was given");
    }

    // --- defaults: greedy, the checkpoint's own width, one fixed seed ---
    {
        std::string why;
        auto plan = plan_from_env(base, &why);
        check(plan.has_value(), "a present checkpoint plans a build");
        if (plan) {
            check(plan->checkpoint == checkpoint, "the plan keeps the checkpoint it was given");
            check(plan->config.temperature == 0.0f, "the default temperature is greedy");
            check(plan->config.top_k == 16, "the default shortlist is the checkpoint's width");
        }
    }

    // --- a numeric field is parsed to its end, and nothing else is accepted ---
    for (const char* text : {"abc", "nan", "inf", "-0.5", "100.01", "0.5x", ""}) {
        std::string why;
        Env env = base;
        env.values["HERD_DFLASH2_TEMPERATURE"] = text;
        check(!plan_from_env(env, &why).has_value(),
              "a temperature outside finite 0..100 plans nothing");
        check(why.find("HERD_DFLASH2_TEMPERATURE") != std::string::npos,
              "the temperature refusal names the variable");
    }
    {
        std::string why;
        Env env = base;
        env.values["HERD_DFLASH2_TEMPERATURE"] = "0.7";
        auto plan = plan_from_env(env, &why);
        check(plan && plan->config.temperature == 0.7f, "a stated temperature is kept");
    }

    {
        std::string why;
        Env env = base;
        env.values["HERD_DFLASH2_TEMPERATURE"] = "100";
        auto plan = plan_from_env(env, &why);
        check(plan && plan->config.temperature == 100.0f, "the maximum temperature is accepted");
    }

    for (const char* text : {"0", "257", "-1", "16x", ""}) {
        std::string why;
        Env env = base;
        env.values["HERD_DFLASH2_TOP_K"] = text;
        check(!plan_from_env(env, &why).has_value(), "a shortlist outside 1..256 plans nothing");
        check(why.find("HERD_DFLASH2_TOP_K") != std::string::npos,
              "the shortlist refusal names the variable");
    }
    {
        std::string why;
        Env env = base;
        env.values["HERD_DFLASH2_TOP_K"] = "32";
        auto plan = plan_from_env(env, &why);
        check(plan && plan->config.top_k == 32, "a stated shortlist is kept");
    }

    for (const char* text : {"-1", "1x", "", "18446744073709551616"}) {
        std::string why;
        Env env = base;
        env.values["HERD_DFLASH2_SEED"] = text;
        const bool planned = plan_from_env(env, &why).has_value();
        // A value past 2^64-1 is accepted by strtoull as ULLONG_MAX with errno
        // set; that is a seed the operator did not state, so only an exact
        // conversion is a seed. The test therefore rejects it too.
        check(!planned, "a seed that is not an exact unsigned decimal plans nothing");
        check(why.find("HERD_DFLASH2_SEED") != std::string::npos, "the seed refusal names the variable");
    }
    {
        std::string why;
        Env env = base;
        env.values["HERD_DFLASH2_SEED"] = "42";
        auto plan = plan_from_env(env, &why);
        check(plan && plan->config.seed == 42, "a stated seed is kept");
    }

    // --- ports: the two refusals an operator would otherwise misread ---
    {
        SourcePlan plan;
        plan.checkpoint = checkpoint;
        TargetPorts ports;
        check(refuse_reason(plan, ports).has_value(), "no ports at all is a refusal");
        check(refuse_reason(plan, ports)->find("token table") != std::string::npos,
              "the refusal names the missing token table first");
    }
    {
        SourcePlan plan;
        plan.checkpoint = checkpoint;
        TargetPorts ports;
        ports.io = reinterpret_cast<TargetTokenIO*>(0x1);  // never dereferenced
        check(refuse_reason(plan, ports).has_value(), "a missing prefix provider is a refusal");
        check(refuse_reason(plan, ports)->find("prefix provider") != std::string::npos,
              "the refusal names the missing prefix provider");
    }
    {
        SourcePlan plan;
        plan.checkpoint = checkpoint;
        TargetPorts ports;
        ports.io = reinterpret_cast<TargetTokenIO*>(0x1);
        ports.prefix = [](int64_t) { return PrefixContext{}; };
        check(!refuse_reason(plan, ports).has_value(), "both ports are enough to build");
    }
    {
        SourcePlan plan;  // no checkpoint
        TargetPorts ports;
        ports.io = reinterpret_cast<TargetTokenIO*>(0x1);
        ports.prefix = [](int64_t) { return PrefixContext{}; };
        check(refuse_reason(plan, ports).has_value(), "a plan without a checkpoint is a refusal");
        check(refuse_reason(plan, ports)->find("checkpoint") != std::string::npos,
              "the refusal names the checkpoint");
    }

    std::error_code ec;
    std::filesystem::remove(checkpoint, ec);

    if (failures != 0) {
        std::fprintf(stderr, "herd.dflash2_source_plan: %d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("herd.dflash2_source_plan: all checks passed\n");
    return EXIT_SUCCESS;
}
