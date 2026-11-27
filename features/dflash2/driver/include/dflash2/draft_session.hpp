#pragma once
#include <cstdint>
#include <vector>
#include <dflash2/window_driver.hpp>

namespace herd::dflash2 {
// The tokens a draft model proposes after an anchor. It sees the anchor that is
// about to be committed and the position the window will start at, and it may
// return at most max_rows tokens. A source that has no draft (an unloaded
// model, a sequence without context) returns nothing: an empty proposal is the
// ordinary one-token-at-a-time path, not an error, so a missing draft model
// costs no guess instead of stopping generation.
class DraftSource {
public:
    virtual ~DraftSource() = default;
    virtual std::vector<int32_t> propose(int32_t anchor, int64_t position, int max_rows) = 0;
};

// What one window cost and returned. drafted/proposed are counts, not tokens:
// the caller's next anchor is next_token, which is the target's own choice.
struct StepOutcome {
    int accepted = 0;       // guesses the target matched, after the anchor
    int32_t next_token = 0; // first token not already committed
    bool finished = false;  // next_token ends the sequence
    bool already_shown = false; // next_token was already emitted; do not emit again
    int proposed = 0;       // guesses offered, before the window's capacity cut them
};

// Joins one draft source to one target window for the length of a sequence.
// It owns the sequencing rules that a caller would otherwise repeat at every
// step and get subtly wrong: the window is never offered more rows than the
// context has left or than the target's own capacity holds, a proposal never
// exceeds the seven guesses one window accepts, and a poisoned binding stops
// instead of guessing again.
class DraftSession {
public:
    // max_rows is the draft block's capacity, at most 7 (the largest window
    // WindowDriver::verify accepts) and at least 1.
    DraftSession(WindowDriver& driver, DraftSource& source, int max_rows);
    // Evaluate the anchor and the source's guesses against the target. The
    // anchor must be the next uncommitted token; the session does not show it.
    StepOutcome step(int32_t anchor);
    int max_rows() const noexcept { return max_rows_; }
private:
    WindowDriver& driver_;
    DraftSource& source_;
    int max_rows_;
};
}
