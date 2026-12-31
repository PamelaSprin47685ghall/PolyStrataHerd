// The module descriptor.  The adapter itself is wired into spill.cpp's array
// allocations at build time by tools/herd-redirect-spill-alloc.sh, so there is no
// Dobby seam to install: register_seams() only flips the adapter from pass-through
// to pooled, and returns 0 so the seam count stays honest.
#include <herd/env.hpp>
#include <herd/module.hpp>

#include <cstdio>
#include <cstdlib>

#include <stable_checkpoint/pool.hpp>

namespace herd::stable_checkpoint {

int register_seams() {
    // Escape hatch: keep the adapter compiled but hand every allocation to the
    // ordinary allocator, exactly as when the module is not selected.
    if (const char* v = herd::env_str("HERD_STABLE_CHECKPOINT")) {
        if (std::atoi(v) == 0) {
            std::fprintf(stderr,
                         "[herd] stable-checkpoint: off by HERD_STABLE_CHECKPOINT=0 (ordinary allocator)\n");
            return 0;
        }
    }
    set_active(true);
    if (herd::seam_trace_enabled()) {
        std::atexit([] {
            std::fprintf(stderr, "[herd] stable-checkpoint: live_blocks=%zu parked_bytes=%zu\n",
                         live_blocks(), parked_bytes());
        });
    }
    std::fprintf(stderr,
                 "[herd] stable-checkpoint: checkpoint heap is pooled "
                 "(build-time array redirect; the seam count stays 0)\n");
    return 0;
}

}  // namespace herd::stable_checkpoint

HERD_MODULE(stable_checkpoint, "stable-checkpoint",
            "Reusable host memory for conversation-state checkpoints",
            nullptr, false, nullptr, herd::stable_checkpoint::register_seams, nullptr)
