#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace herd::dflash2 {

// The verify window generation already runs for lookup guesses. main.cpp calls
// SuffixDrafter::propose(most - 1, w + 1) and then verifies w[0..t-1], where
// w[0] is the anchor and t <= most <= min(max_window(), kMaxT).
//
// Seven is the *ceiling*, not the block size: one row of the window is the
// anchor, so a round can carry most - 1 guesses, and most = min(kMaxT, window)
// where `window` is not fixed. engine.cpp picks it as 8 when the model has no
// recurrent layers or its snaps spread, and as 4 otherwise, then narrows it to
// the prompt batch and the context (`std::min({window, prompt_batch,
// max_context})`). A caller must therefore install with `min(window, kMaxT) - 1`
// read from the engine, not with this constant; guessing high here is harmless
// because place_rows cuts the proposal to the slots it receives, and guessing
// low costs rows. A proposal is truncated rather than refused for the same
// reason: a shorter verified window is still a correct round.
inline constexpr int kLookupMaxRows = 7;

// DraftPolicy prices a window by `match`, the length of the earlier occurrence a
// suffix proposal matched (DraftPolicy::lookup_rate buckets by it). A DFlash2
// block is conditioned on the target's last eight hidden states - the taps the
// checkpoint names - so eight is the span such a proposal stands on. It is also
// kCopyMatch in main.cpp: at or above eight the round stops capping the window
// at kBlockWindow (4). `match` only steers the choice of window; it never
// reaches a token, so an understated value costs speed and cannot change what
// the target outputs.
inline constexpr int kConditioningSpan = 8;

// Cold-start suppression: the rounds after arming, and after a reset (which
// begins a new request), run against a cold expert set and cold pages. A draft
// forward there buys a guess the target rejects for a reason the drafter cannot
// fix, so the round runs as the one-row round instead - the round main.cpp
// already takes when `most` resolves to 1, with no guess to verify. The seam
// owns the gate, so verification and rollback stay exactly upstream's.
inline constexpr int kDefaultWarmupRounds = 4;
inline constexpr int kMaxWarmupRounds = 64;

// Copies the rows of a proposal that fit `max_k` slots and returns how many it
// placed. Zero means the drafter had nothing to say: the caller must then run
// the upstream suffix drafter rather than offer an empty window, because an
// empty window would be a round with no guesses at the price of a wider eval.
inline int place_rows(const std::vector<int32_t>& rows, int max_k, int32_t* out) noexcept {
    if (max_k <= 0 || out == nullptr || rows.empty()) return 0;
    const int n = static_cast<int>(std::min(rows.size(), static_cast<size_t>(max_k)));
    std::copy(rows.begin(), rows.begin() + n, out);
    return n;
}

// The match length that states how far back the proposal is anchored. A window
// of one row is the round with no guesses and reports no match, so the policy
// keeps pricing it as the one-row round it is.
inline int match_for_rows(int rows) noexcept {
    return rows <= 0 ? 0 : std::max(rows, kConditioningSpan);
}

} // namespace herd::dflash2
