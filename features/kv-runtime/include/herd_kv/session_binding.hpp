#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <herd/patch.hpp>

namespace strata::poly { class Engine; }

namespace herd::kv::session {
using Bind = uint64_t (*)(const strata::poly::Engine&);
using Extend = uint64_t (*)(const strata::poly::Engine&, uint64_t);
inline constexpr char symbol[] = "_ZN12_GLOBAL__N_1L13session_bindsERKN6strata4poly6EngineE";
inline void* original = nullptr;
inline Extend rope = nullptr;
inline Extend inkling_visits = nullptr;

inline uint64_t bind(const strata::poly::Engine& engine) {
    uint64_t id = reinterpret_cast<Bind>(original)(engine);
    if (rope) id = rope(engine, id);
    if (inkling_visits) id = inkling_visits(engine, id);
    return id;
}

// One trampoline even when independently selected features extend the same
// session identity. The extension order does not depend on selection order.
inline int register_binding(const char* owner, Extend& slot, Extend extension) {
    slot = extension;
    if (herd::find(symbol)) return 0;
    void* target = herd::resolve(symbol);
    if (!target) {
        std::fprintf(stderr, "[herd] %s: unresolved session_binds\n", owner);
        std::abort();
    }
    (void)herd::add_for(owner, symbol, target, herd::raw(&bind), &original, nullptr);
    return 1;
}
} // namespace herd::kv::session
