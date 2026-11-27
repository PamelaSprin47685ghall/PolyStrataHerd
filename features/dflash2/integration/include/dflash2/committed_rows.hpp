#pragma once

#include <dflash2/prefix_context.hpp>
#include <dflash2/taps.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace herd::dflash2 {

// The committed target rows a drafter may attend to, kept on the host.
//
// The capture ring is on the device and holds a verification window, not
// history: `capture_window_rows` overwrites it with rejected candidates and
// wraps around. Only positions the engine kept are history, and only the caller
// that saw `keep(n)` knows which those are. So the durable copy has to be made
// explicitly, and this class is that copy plus the one translation the drafter
// needs from it: a contiguous view ending immediately before a position.
//
// Layout is the ring's, not a second one: one row is `kTapLayers * kTapWidth`
// floats, tap-major inside the row, which is the `[rows, taps*hidden]` order
// `PrefixContext` declares. Keeping the two layouts identical is what makes the
// view a copy and not a transpose; a transpose here would be invisible to every
// downstream test and would feed the drafter another layer's features.
//
// Host-only on purpose. The device-to-host copy belongs to whoever owns the
// stream, and mixing it in would make the contiguity rules untestable on a
// machine with no card.
class CommittedRows {
public:
    // `capacity` bounds how many rows the store holds; `view_limit` bounds how
    // many one view may return and defaults to the capacity. They are separate
    // because they answer different questions: the capacity is memory, while the
    // limit is what a block can still attend to (the drafter's sliding window).
    // Folding them into one number would make the limit unobservable - it could
    // never be smaller than the store - and a limit that cannot be tested is a
    // limit nobody will notice losing.
    //
    // Memory is `capacity * kTapLayers * kTapWidth * sizeof(float)`.
    //
    // Throws std::invalid_argument rather than coercing: a capacity below 1, a
    // negative limit, or a limit above the capacity is a caller's mistake, and a
    // store that quietly substituted its own number would report a bound nobody
    // asked for - the shape where a wrong size looks like a working service.
    explicit CommittedRows(int capacity = kDefaultCapacity, int view_limit = 0);

    // Takes committed rows copied out of the ring, after `keep()` has decided
    // which ones are history.
    //
    // `rows` is `count * kTapLayers * kTapWidth` floats in ring order and `tags`
    // is `count` tags. A tag that repeats an existing position is refused: the
    // same position twice with different features makes a "contiguous" prefix
    // depend on copy order, and the drafter cannot see the difference. A
    // non-positive count is a no-op, not an error, because a kept window of zero
    // rows is a legitimate outcome of a rejected block.
    //
    // Three more rules exist because the store answers `view` by walking its tags
    // oldest-first, and each of these would break that walk without breaking any
    // count:
    //
    // - the copy must follow the stored history: its first position must be
    //   greater than `newest()`. Appending an older row would leave the tags
    //   unsorted, so `newest()`, `truncate_from` and `forget_before` would all
    //   act on the wrong row while `rows()` still looked right;
    // - `rows() + count` must fit `capacity()`, not `count` alone. The bound is
    //   the store's memory, and a per-call check would let two half-full copies
    //   store twice the declared capacity;
    // - `epoch` must equal the epoch of the rows already stored. A different one
    //   is a reused ring: the stored features belong to a generation that no
    //   longer exists, and mixing the two makes one position's row come from
    //   another window - corruption that reads downstream as poor accuracy. The
    //   caller drops the stale rows first (`truncate_from(0)`).
    //
    // Throws std::invalid_argument on a null pointer with a positive count, a
    // negative or repeated position, an out-of-order copy, or a stale epoch;
    // throws std::length_error when the rows cannot fit at all. Every check runs
    // before any mutation, so a refused copy leaves the store byte-identical.
    // On rolling overflow, retain as much of the prior visible suffix as fits
    // alongside the incoming rows; all new rows are kept. A single copy must
    // fit the capacity. Input buffers must not alias this store. The default
    // keeps strict refusal.
    void adopt(const float* rows, const TapTag* tags, int count, uint64_t epoch,
               bool roll_visible_window = false);

    // The rows a block starting at `position` may attend to: the longest
    // contiguous run ending at `position - 1`, capped by the view limit.
    //
    // Returns an empty context - rows == 0, features == nullptr - when there is
    // no such row, which the drafter reads as "decode one token at a time".
    // It never returns a prefix with a gap: a gap hides history the target had,
    // and an overlap shows one position twice.
    //
    // The returned pointers are valid until the next mutation of this object
    // (adopt, truncate_from, forget_before) or its destruction, and the features
    // pointer addresses the store's own rows rather than a copy. A caller that
    // adopts between handing the view to the drafter and the drafter reading it
    // would be holding a prefix that has moved; the drafter reads it inside one
    // propose() call, so that window does not exist on the intended path.
    // `taps` and `hidden` always state the target's geometry, so a reader that
    // strides by the model's own numbers cannot read past the end.
    PrefixContext view(int64_t position) const;

    // Rows currently known, and the highest position among them. A caller uses
    // `newest() + 1` to check whether the store is already ahead of the block it
    // is about to draft, which is the one case where a stale view is wrong.
    int rows() const noexcept { return static_cast<int>(tags_.size()); }
    int capacity() const noexcept { return capacity_; }
    int view_limit() const noexcept { return view_limit_; }
    bool empty() const noexcept { return tags_.empty(); }
    int64_t newest() const noexcept;
    int64_t oldest() const noexcept;

    // The ring generation the stored rows came from, or 0 when the store is
    // empty. Read by a caller that has just been handed tags from a ring whose
    // generation it knows: a mismatch means every stored row is stale, and the
    // rule in adopt() would otherwise refuse the copy with no way to see which
    // number the store still holds. An emptied store reports 0 rather than the
    // generation it used to hold, because a new generation may start there.
    uint64_t epoch() const noexcept { return tags_.empty() ? 0 : epoch_; }

    // The history generation this store stands for, or 0 when it holds no rows.
    // A drafter that caches projected prefix rows across rounds compares this
    // number: it changes on every rollback and never repeats within a process,
    // so a cache entry made for one history can never be served to another.
    // Appending rows and forgetting rows no block can still see leave it
    // unchanged, because neither changes what a stored position holds.
    uint64_t revision() const noexcept { return tags_.empty() ? 0 : revision_; }

    // Drops every row at or after `position`, because the engine rolled that far
    // back. Kept separate from adopt() so a caller cannot roll back by forgetting
    // to copy: an explicit call is the only way history shrinks.
    void truncate_from(int64_t position);

    // Drops rows that no block ending at `position` could still see, keeping a
    // contiguous suffix. Without it the store grows until the capacity refuses a
    // legitimate copy, and the refusal would arrive long after the cause.
    void forget_before(int64_t position);

    // The checkpoint attends to at most 2047 prior rows. Extra space batches
    // history compaction; it must accommodate the largest captured window.
    static constexpr int kDefaultVisibleRows = 2047;
    static constexpr int kDefaultCapacity = 2303;

private:
    int capacity_;
    int view_limit_;
    std::vector<TapTag> tags_;
    std::vector<float> rows_;  // tags_.size() * kTapLayers * kTapWidth, oldest first

    // The view's positions only: the features are a slice of `rows_`, so there is
    // no second buffer to keep in step with the store. Mutable because view() is
    // const and must hand out a stable pointer; allocating per call would put a
    // multi-megabyte allocation on the drafter's step path.
    mutable std::vector<int64_t> view_positions_;
    mutable uint64_t epoch_ = 0;
    // Only truncate_from() moves it: a rolled-back position may be adopted again
    // with different features, and a cache keyed on the position alone would
    // serve the rolled-back ones.
    uint64_t revision_ = 0;
};

}  // namespace herd::dflash2
