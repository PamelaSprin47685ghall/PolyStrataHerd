#pragma once

namespace herd::dflash2 {
// This decision precedes device allocations and capture/source construction.
inline const char* target_refusal(bool qwen35, bool draft_model, bool native_draft, bool block_guess) noexcept {
    if (draft_model || native_draft || block_guess)
        return "native draft-model/DSpark or native drafter is active";
    if (!qwen35) return "target is not Qwen35 (Inkling2/DSpark is incompatible)";
    return nullptr;
}
}
