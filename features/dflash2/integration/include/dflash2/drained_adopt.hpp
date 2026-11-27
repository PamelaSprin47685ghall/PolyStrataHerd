#pragma once

// The one hop between a drained ring window and the store the drafter reads.
//
// `drain_ring` copies a planned span out of the capture ring and proves every
// tag against the plan; `CommittedRows::adopt` takes rows that are already
// history. The two do not meet on their own: a drained window carries one tag
// per tap (`count * kTapLayers`), while `adopt` takes one tag per row
// (`count`). Dropping seven of eight tags is not a detail - it would accept a
// row whose taps disagree, which is exactly the corruption the ring's own epoch
// check exists to prevent.
//
// This function is the adapter. It reduces each row's tags to the one position
// all of them must agree on, refuses any row that disagrees, and only then
// hands the rows to the store. Nothing here copies rows or touches a device:
// the copy belongs to `drain_ring`, and the layout is already the store's own
// `[rows, kTapLayers, kTapWidth]`. The one allocation is a `count`-entry tag
// array, because `adopt` takes one tag per row while the drained tags are
// tap-major; it is freed before the call returns.

#include <dflash2/committed_rows.hpp>
#include <dflash2/taps.hpp>

#include <cstdint>
#include <string>

namespace herd::dflash2 {

// Adopts `count` drained rows into `store`.
//
// `rows` is `count * kTapLayers * kTapWidth` floats in ring order and `tags` is
// `count * kTapLayers` tags, tap-major inside the row - the shape `drain_ring`
// leaves behind.
//
// Two generations, not one, because they answer different questions:
//
//   * `tag_epoch` is what the capture was armed under. `PassiveCapture` requires
//     a fresh value on every arm, since a repeated value can revive a tag an
//     earlier arm left in the same slot. Every drained tag must carry it.
//   * `store_epoch` is the generation the store records for these rows. It must
//     stay constant while the store keeps rows, because `CommittedRows::adopt`
//     refuses a copy whose generation differs from the stored one. Handing the
//     arm's generation to the store would therefore refuse every round after the
//     first - a sequence that stops drafting without an error.
//
// Two refusals guard the tags, because a row whose taps disagree is a row that
// mixes two windows under one position, and no later reader can see that: a tap
// whose position differs from tap 0's, and a tap whose generation differs from
// tap 0's. A row whose agreed generation is not `tag_epoch` is refused too,
// because the slot was reused after the arm.
//
// `*why` is cleared on entry and filled on every refusal, so a caller may reuse
// one buffer across rounds; a success leaves it empty.
//
// Returns true when the rows are stored. Returns false when it refused: a
// negative count, a null pointer with a positive count, a zero generation, a row
// whose taps disagree on position or generation, a position that is not the
// previous row's plus one, a foreign ring generation, a failed allocation, or a
// store refusal (order, capacity, a repeated position). A refusal leaves `store`
// exactly as it was - every check and the store's own checks run before any row
// is written - because a half-adopted window would make the drafter attend to a
// prefix with a gap.
//
// Never throws: this runs inside a round that owns device work, and an exception
// here would unwind past the engine's own bookkeeping. A refused store call and a
// failed allocation are reported the same way as a refused tag.
// roll_visible_window drops only rows older than the visible suffix on overflow;
// capacity must hold that suffix and the incoming window. The default is strict.
bool adopt_drained(CommittedRows& store, const float* rows, const TapTag* tags,
                   int count, uint64_t tag_epoch, uint64_t store_epoch, std::string* why,
                   bool roll_visible_window = false);

}  // namespace herd::dflash2
