#pragma once

#include <dflash2/committed_rows.hpp>
#include <dflash2/draft_output.hpp>
#include <dflash2/source_plan.hpp>

#include <memory>

namespace strata::poly { class Engine; }

namespace herd::dflash2 {

// The two things the drafter borrows from the target, held in one object that
// outlives them.
//
// `TargetPorts` is a pair of non-owning references, so someone must own both
// halves for as long as the draft source lives. Expressing that as a plain
// pointer in the provider would make a dangling `TargetTokenIO` a matter of
// documentation; holding both here and handing out a `shared_ptr` makes it a
// matter of the type system. The factory captures the `shared_ptr`, so the
// target half cannot die before the drafter that reads it.
//
// Constructing this is what needs the engine: `TargetTokenIO` validates the
// target's geometry (single stream, unscaled embeddings, output matrix present)
// and throws otherwise, so a target this drafter cannot read is refused once,
// here, instead of proposing nothing every round. The assembly also remembers
// which engine it was built from, because its token table and output matrix are
// that engine's: a second engine's round would be read against the first one's
// embeddings, and the drafter would propose plausible tokens for a different
// model.
class PortsAssembly {
public:
    // Throws whatever `TargetTokenIO` throws for a target the drafter cannot
    // read, and std::invalid_argument if capacity cannot fit the 2047 visible
    // history rows plus one maximum eight-row verification window.
    explicit PortsAssembly(strata::poly::Engine& engine,
                           int capacity = CommittedRows::kDefaultCapacity);

    PortsAssembly(const PortsAssembly&) = delete;
    PortsAssembly& operator=(const PortsAssembly&) = delete;

    // The references the drafter holds. Valid for as long as this object lives,
    // which the `shared_ptr` below is what guarantees.
    TargetPorts ports();

    // The committed rows, for the caller that just ran a capture and a keep().
    CommittedRows& rows() noexcept { return rows_; }
    const CommittedRows& rows() const noexcept { return rows_; }

    // The target's vocabulary, which bounds every guess the drafter may return.
    int32_t vocab() const noexcept { return vocab_; }

    // Whether `engine` is the target whose token table this assembly holds.
    bool borrowed_from(const strata::poly::Engine& engine) const noexcept { return engine_ == &engine; }

private:
    // Declared first so it is destroyed last: the rows hold no reference to the
    // IO, but a future member that did would then still be valid during its own
    // destruction.
    strata::poly::Engine* engine_ = nullptr;
    std::unique_ptr<TargetTokenIO> io_;
    CommittedRows rows_;
    int32_t vocab_;
};

// Builds the assembly once, from the engine, so the factory receives a provider
// that cannot fail at the first round: an engine the drafter cannot read is
// refused before the seam is installed.
//
// Throws exactly what PortsAssembly throws.
std::shared_ptr<PortsAssembly> make_ports_assembly(strata::poly::Engine& engine,
                                                   int capacity = CommittedRows::kDefaultCapacity);

// The draft source that owns the target it reads from.
//
// `GgufDraftSource` stores a `TargetTokenIO&` and a `PrefixProvider` whose target
// captures the assembly's `this`, so the assembly must outlive every source built
// from it. Nothing in the port types said that: `TargetPorts` is a pair of
// references and the factory's `shared_ptr` dies with the factory, which made the
// natural call
//
//     auto source = make_source_factory(plan, assembly_provider(assembly))(engine);
//
// a use-after-free of the whole target once that statement's factory temporary is
// destroyed. The source carries the ownership itself instead.
//
// Member order is the guarantee, not a comment about it: `assembly_` is declared
// first and therefore destroyed last, and `inner_` - the source that holds the raw
// references - is destroyed first.
class OwnedDraftSource final : public DraftSource {
public:
    OwnedDraftSource(std::shared_ptr<PortsAssembly> assembly, std::unique_ptr<DraftSource> inner)
        : assembly_(std::move(assembly)), inner_(std::move(inner)) {
        if (!assembly_)
            throw std::invalid_argument(
                "DFlash2 owned source: no assembly, so the target it reads would die before it");
        if (!inner_) throw std::invalid_argument("DFlash2 owned source: no inner source to forward to");
    }

    std::vector<int32_t> propose(int32_t anchor, int64_t position, int max_rows) override {
        return inner_->propose(anchor, position, max_rows);
    }

    // The target this source keeps alive. A caller uses it to adopt captured rows
    // into the same store the prefix reads from, rather than building a second
    // `PortsAssembly` that would hold another view of one engine.
    PortsAssembly& assembly() noexcept { return *assembly_; }

private:
    std::shared_ptr<PortsAssembly> assembly_;
    std::unique_ptr<DraftSource> inner_;
};

// The `AssemblyProvider` for `make_source_factory`. It hands out the assembly
// itself rather than a bare `TargetPorts`, because only an owner can keep the
// target alive for as long as the source reads it.
//
// It refuses an engine that is not the one the assembly was built from, rather
// than answering with the first engine's token table: a drafter reading another
// model's embeddings produces fluent nonsense, and no counter in this feature
// could tell that apart from a weak checkpoint.
AssemblyProvider assembly_provider(std::shared_ptr<PortsAssembly> assembly);

}  // namespace herd::dflash2
