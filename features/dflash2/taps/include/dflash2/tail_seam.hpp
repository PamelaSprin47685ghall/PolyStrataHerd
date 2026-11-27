#pragma once

namespace strata::poly { class Qwen35; }

namespace herd::dflash2 {
class PassiveCapture;

// Experimental, uninstalled capture seam. Capture is restricted to one engine,
// graph-free single-card eval/window calls with contiguous positions. The owner
// serializes binding and arming against all tail calls on all engines, and drains
// the engine stream before reusing or releasing ring storage. This adapter has
// not been device-validated.
void* tail_replacement() noexcept;
void** original_slot() noexcept;

// Bind a single engine and its ring, or pass two null pointers to unbind.
// Refuses unsupported engine state and leaves the previous binding unchanged.
// Binding and unbinding must occur outside engine execution.
bool set_tail_capture(strata::poly::Qwen35* engine, PassiveCapture* capture) noexcept;
}  // namespace herd::dflash2
