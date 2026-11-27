#include <dflash2/source_plan.hpp>

#include <dflash2/gguf_draft_source.hpp>
#include <dflash2/ports_assembly.hpp>

#include <stdexcept>
#include <utility>

namespace herd {
namespace dflash2 {

// The plan's defaults must be the drafter's defaults: a plan that quietly used a
// different seed or shortlist would make two runs of one service unreproducible
// and would blame the checkpoint for the difference.
namespace {
constexpr GgufDraftSource::Config kDrafterDefaults{};
static_assert(DraftConfig{}.temperature == kDrafterDefaults.temperature,
              "DraftConfig::temperature must match GgufDraftSource::Config");
static_assert(DraftConfig{}.top_k == kDrafterDefaults.top_k,
              "DraftConfig::top_k must match GgufDraftSource::Config");
static_assert(DraftConfig{}.seed == kDrafterDefaults.seed,
              "DraftConfig::seed must match GgufDraftSource::Config");
}  // namespace

std::unique_ptr<DraftSource> build_source(const SourcePlan& plan, const TargetPorts& ports) {
    if (std::optional<std::string> why = refuse_reason(plan, ports)) {
        throw std::invalid_argument(*why);
    }
    GgufDraftSource::Config config;
    config.temperature = plan.config.temperature;
    config.top_k = plan.config.top_k;
    config.seed = plan.config.seed;
    return std::make_unique<GgufDraftSource>(*ports.io, plan.checkpoint, ports.prefix, config);
}

std::unique_ptr<DraftSource> build_owned_source(const SourcePlan& plan,
                                               std::shared_ptr<PortsAssembly> assembly) {
    if (!assembly)
        throw std::invalid_argument(
            "the drafter was handed no target assembly, so it has nothing to read and nothing to keep alive");
    // The ports come from the same object that will keep them alive. Reading them
    // from a copy - or from a second assembly built over the same engine - would
    // give the source references into an object it does not own, which is the
    // dangling-target case `OwnedDraftSource` exists to remove.
    return std::make_unique<OwnedDraftSource>(assembly, build_source(plan, assembly->ports()));
}

SourceFactory make_source_factory(SourcePlan plan, AssemblyProvider assembly) {
    // Both are moved in and never read again: the factory is total over the round
    // that calls it, and a captured plan that could change between rounds would
    // let one service draft under two different configurations.
    //
    // What it does not capture is a borrow of the target. The provider hands out
    // the owning `shared_ptr`, and the source keeps its own reference, so a caller
    // may destroy this factory the moment it has the source.
    return [plan = std::move(plan), assembly = std::move(assembly)](
               strata::poly::Engine& engine) -> std::unique_ptr<DraftSource> {
        if (!assembly) {
            throw std::invalid_argument(
                "no assembly provider was supplied, so the engine cannot lend a token table or a prefix");
        }
        return build_owned_source(plan, assembly(engine));
    };
}

}  // namespace dflash2
}  // namespace herd
