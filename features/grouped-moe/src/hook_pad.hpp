#pragma once

#include <dobby.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace herd::grouped_moe {

inline constexpr unsigned char clang_pad[] = {
    0x66, 0x66, 0x66, 0x66, 0x66, 0x2e, 0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x02, 0x00, 0x00, 0x90,
};

// The pinned Dobby decoder can resume inside Clang's 15-byte NOP.
// Rewrite only that exact compiler-owned pad; GCC's pad needs no patch.
inline void prepare_hook_pad(void* target, const char* symbol, bool allow_single_nops = false) {
    unsigned char nops[sizeof(clang_pad)];
    std::memset(nops, 0x90, sizeof(nops));
    if (allow_single_nops && std::memcmp(target, nops, sizeof(nops)) == 0) return;
    if (std::memcmp(target, clang_pad, sizeof(clang_pad)) != 0 ||
        DobbyCodePatch(target, nops, sizeof(nops)) != 0) {
        std::fprintf(stderr, "[herd] grouped-moe: incompatible hook pad for %s\n", symbol);
        std::abort();
    }
}

} // namespace herd::grouped_moe
