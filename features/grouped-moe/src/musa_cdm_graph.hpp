#pragma once
// CDM Conditional Graph Runtime Helper for MTT S80 (mp_21, Driver 5.2.0+).
// Provides RAII bindings for Driver-level conditional graph primitives verified by
// tools/musa_cdm_closed_loop_probe.cpp on 2x MTT S80:
//   - MU_GRAPH_COND_TYPE_IF (size=1 IF, size=2 IF/ELSE)
//   - MU_GRAPH_COND_TYPE_WHILE (native GPU-driven loop)
//   - MU_GRAPH_COND_TYPE_SWITCH (multi-way switch)
//   - O-02A indirect DeviceStepState* table (zero host SetParams inside loop)

#if defined(__MUSA_BUILD__) && __has_include(<musa.h>)
#include <musa.h>
#include <cstdint>
#include <dlfcn.h>

namespace herd::gm::cdm {

struct DriverCondApi {
    using HandleCreateFn = MUresult (*)(MUgraphConditionalHandle*, MUgraph, MUcontext, unsigned int, unsigned int);
    using GraphAddNodeFn = MUresult (*)(MUgraphNode*, MUgraph, const MUgraphNode*, size_t, MUgraphNodeParams*);

    HandleCreateFn create_handle = nullptr;
    GraphAddNodeFn add_node = nullptr;

    static const DriverCondApi& get() noexcept {
        static const DriverCondApi api = [] {
            DriverCondApi out{};
            void* lib = dlopen("libmusa.so.5.2.0", RTLD_NOW | RTLD_NOLOAD);
            if (!lib) lib = dlopen("libmusa.so", RTLD_NOW | RTLD_LOCAL);
            if (lib) {
                out.create_handle = reinterpret_cast<HandleCreateFn>(dlsym(lib, "muGraphConditionalHandleCreate"));
                out.add_node = reinterpret_cast<GraphAddNodeFn>(dlsym(lib, "muGraphAddNode"));
            }
            return out;
        }();
        return api;
    }

    bool available() const noexcept { return create_handle != nullptr && add_node != nullptr; }
};

struct ConditionalNodeResult {
    MUgraphConditionalHandle handle = 0;
    MUgraphNode node = nullptr;
    MUgraph* bodies = nullptr;
    unsigned int size = 0;
    MUresult rc = MUSA_ERROR_NOT_SUPPORTED;

    uint32_t* device_flag_ptr() const noexcept {
        return reinterpret_cast<uint32_t*>(uintptr_t(handle));
    }
};

inline ConditionalNodeResult add_conditional_node(
    MUgraph graph, MUcontext ctx,
    const MUgraphNode* deps, size_t ndep,
    MUgraphConditionalNodeType type,
    unsigned int size,
    unsigned int default_val,
    unsigned int handle_flags = MU_GRAPH_COND_ASSIGN_DEFAULT) noexcept {
    ConditionalNodeResult out{};
    const auto& api = DriverCondApi::get();
    if (!api.available()) return out;
    out.rc = api.create_handle(&out.handle, graph, ctx, default_val, handle_flags);
    if (out.rc != MUSA_SUCCESS) return out;
    MUgraphNodeParams np{};
    np.type = MU_GRAPH_NODE_TYPE_CONDITIONAL;
    np.conditional.handle = out.handle;
    np.conditional.type = type;
    np.conditional.size = size;
    np.conditional.phGraph_out = nullptr;
    np.conditional.ctx = ctx;
    out.rc = api.add_node(&out.node, graph, deps, ndep, &np);
    if (out.rc == MUSA_SUCCESS) {
        out.bodies = np.conditional.phGraph_out;
        out.size = size;
    }
    return out;
}

} // namespace herd::gm::cdm
#endif
