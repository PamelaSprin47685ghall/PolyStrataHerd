#include <dflash2/ports_assembly.hpp>

#include <engine.hpp>

#include <stdexcept>
#include <utility>

namespace herd::dflash2 {
namespace {
int history_view_limit(int capacity) {
    if (capacity < CommittedRows::kDefaultVisibleRows + 8)
        throw std::invalid_argument("DFlash2 ports: history capacity must fit 2047 visible rows and an eight-row window");
    return CommittedRows::kDefaultVisibleRows;
}
}

PortsAssembly::PortsAssembly(strata::poly::Engine& engine, int capacity)
    : engine_(&engine),
      io_(std::make_unique<TargetTokenIO>(engine)),
      rows_(capacity, history_view_limit(capacity)),
      vocab_(engine.n_vocab_) {}

TargetPorts PortsAssembly::ports() {
    TargetPorts ports;
    ports.io = io_.get();
    // The lambda holds `this`, not the `shared_ptr`: the assembly is owned by the
    // `shared_ptr` the factory captures, so the pointer it closes over cannot
    // outlive its owner. Capturing the `shared_ptr` here as well would keep the
    // assembly alive past its own ports, which is the reverse of the guarantee
    // that matters.
    ports.prefix = [this](int64_t position) { return rows_.view(position); };
    return ports;
}

std::shared_ptr<PortsAssembly> make_ports_assembly(strata::poly::Engine& engine, int capacity) {
    return std::make_shared<PortsAssembly>(engine, capacity);
}

AssemblyProvider assembly_provider(std::shared_ptr<PortsAssembly> assembly) {
    if (!assembly)
        throw std::invalid_argument("DFlash2 ports: no assembly was built, so the engine lends nothing");
    return [assembly = std::move(assembly)](strata::poly::Engine& engine) -> std::shared_ptr<PortsAssembly> {
        // The engine is checked, not assumed. The assembly holds one engine's
        // token table and output matrix, and a round against a different engine
        // would draft from the wrong model's embeddings while every counter in
        // this feature looked healthy. Refusing here is the only point where the
        // mismatch is still visible.
        if (!assembly->borrowed_from(engine))
            throw std::invalid_argument(
                "DFlash2 ports: this drafter was built against another engine, so its token table and "
                "output matrix do not belong to the round that asked");
        // The owner goes back to the caller, not a borrow of it. Whoever builds a
        // source from this must be able to keep the target alive for as long as
        // that source reads it, and only the owner can do that.
        return assembly;
    };
}

}  // namespace herd::dflash2
