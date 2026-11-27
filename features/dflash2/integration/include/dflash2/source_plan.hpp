#pragma once

#include <dflash2/live_source.hpp>
#include <dflash2/prefix_context.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace strata::poly { class Engine; }

namespace herd {
namespace dflash2 {

class TargetTokenIO;
class PortsAssembly;

// The drafter's selection settings, restated here so the plan can be parsed and
// refused without the drafter's own headers. source_factory.cpp asserts at
// compile time that these defaults are the drafter's, so a change on one side
// cannot silently keep the other's value.
struct DraftConfig {
    float temperature = 0.0f;
    int top_k = 16;
    uint64_t seed = 0x5dece1fe5eedull;
};

// What the target must lend the drafter: the token table and output matrix, and
// the captured feature ring laid out as rows ending before a position.
//
// It is a pair of injected references, not an engine handle, because turning an
// engine into these two is the only part that needs the upstream engine's private
// headers, and it must stay in a translation unit of its own. A builder that
// cannot produce both throws with a message; it must not return a half port,
// because a drafter with logits but no prefix silently proposes nothing and reads
// downstream as a poor acceptance rate.
struct TargetPorts {
    TargetTokenIO* io = nullptr;
    std::function<PrefixContext(int64_t position)> prefix;
};

// For a ports-only consumer (diagnostics, a test that inspects the two halves).
// It cannot be what builds a draft source: `TargetPorts` is a pair of
// references, and the owner of the object they point into is not named here, so
// a source built from one may outlive the target it reads.
using PortsProvider = std::function<TargetPorts(strata::poly::Engine&)>;

// The assembly itself, which owns both halves and therefore keeps the target
// alive for as long as anyone holds it. This is what `make_source_factory` takes,
// because a plain `PortsProvider` cannot express that guarantee.
using AssemblyProvider = std::function<std::shared_ptr<PortsAssembly>(strata::poly::Engine&)>;

// Asks `get` for one environment variable. A null reply means "not set"; an
// empty string means "set to nothing", which every field treats as a refused
// value rather than as absent. The service's own environment is the real one;
// this signature is what makes the parsing testable without one.
using EnvLookup = std::function<std::optional<std::string>(const char* name)>;

// The stated plan, before any checkpoint is mapped or any device buffer is
// allocated.
struct SourcePlan {
    std::string checkpoint;  // the DFlash2 Q4_K_M GGUF
    DraftConfig config;
};

// The plan a service states through its environment, or nothing plus a reason.
//
//   HERD_DFLASH2_CHECKPOINT     required; the drafter has no default checkpoint
//   HERD_DFLASH2_TEMPERATURE    optional float 0..100, default 0 (greedy)
//   HERD_DFLASH2_TOP_K          optional integer 1..256, default 16
//   HERD_DFLASH2_SEED           optional unsigned decimal, default the built-in
//
// Every field is parsed to its end: a trailing character, a nan, an infinity or
// an out-of-range value is a refusal that names the variable. A service that
// half-read its own configuration would draft under a temperature nobody chose,
// and the acceptance rate would report the error as a model property.
std::optional<SourcePlan> plan_from_env(const EnvLookup& get, std::string* why);

// Why these ports cannot build the real drafter, or nothing when they can.
//
// Separate from construction so the rule is testable on a machine with no card
// and no checkpoint: the two refusals here are the ones an operator would
// otherwise read as "the drafter ran and always declined".
std::optional<std::string> refuse_reason(const SourcePlan& plan, const TargetPorts& ports);

// The real source, built from ports someone else resolved. The returned source
// holds raw references into whoever owns `ports`, so the caller must keep that
// owner alive; `build_owned_source` is the overload that makes that automatic.
// Throws std::invalid_argument carrying refuse_reason() when the ports or the
// plan cannot produce one, and lets a checkpoint that is not this geometry throw
// from GgufDraftSource unchanged: the reason a load failed is the loader's to
// state, not this factory's to paraphrase.
std::unique_ptr<DraftSource> build_source(const SourcePlan& plan, const TargetPorts& ports);

// The real source, co-owning the assembly it reads from.
//
// This is the form a service uses, and the distinction is not cosmetic:
// `GgufDraftSource` stores a `TargetTokenIO&` and a prefix callback that captures
// the assembly's own `this`, so the assembly must outlive the source. Building
// from a bare `TargetPorts` gives the source nothing to hold on to, which makes
//
//     auto source = make_source_factory(plan, some_provider)(engine);
//
// a use-after-free of the entire target as soon as the factory is gone.
// `OwnedDraftSource` carries a `shared_ptr<PortsAssembly>`, so the target lives
// exactly as long as the last source built from it.
std::unique_ptr<DraftSource> build_owned_source(const SourcePlan& plan,
                                               std::shared_ptr<PortsAssembly> assembly);

// The SourceFactory LiveSource calls on the first round that asks. The whole of
// its logic is resolving the assembly and handing it to build_owned_source(),
// because a factory that also decided whether to draft would be a second place
// where the drafter's geometry is assumed.
SourceFactory make_source_factory(SourcePlan plan, AssemblyProvider assembly);

}  // namespace dflash2
}  // namespace herd
