#pragma once
#include <cstdint>
#include <string>

namespace herd::dflash2 {

// The contiguous target-feature prefix that ends immediately before one draft
// block. `features` is [rows, taps*hidden] row-major; `positions` holds the
// absolute position of each row. A provider hands out this view for a single
// proposal call; it must not hand out storage the target is still writing.
//
// `taps` and `hidden` state the layout the provider actually laid out, because
// the reader strides by the model's own geometry: a prefix built with a
// different tap count reads the wrong columns or past the end, and nothing
// downstream can see the mistake. A provider with rows fills both with the
// target's values; the drafter refuses a prefix whose declared layout differs.
// Without captured rows, no draft is made.
struct PrefixContext {
    const float* features = nullptr;
    const int64_t* positions = nullptr;
    int rows = 0;
    int taps = 0;
    int hidden = 0;
    // The history generation these rows belong to. It is 0 when the provider
    // cannot name one, which a consumer reads as "no row here may be reused":
    // a drafter that keeps its own device copy of projected prefix rows must
    // recompute all of them. A provider that can name one increases it whenever
    // the same position could come to hold different features (a rollback),
    // and never reuses a value for a different request.
    uint64_t revision = 0;
};

// Whether `prefix` can be used for a block that starts at `position`.
//
// The block's queries attend to the anchor and to every context row, so the
// rows must end exactly at position-1 and be contiguous: a gap hides history
// the target had, and an overlap shows the same position twice with different
// features. Zero rows is refused so the caller decodes one token at a time
// until captured history is available.
//
// On refusal `why` names the violated condition if it is not null. Nothing is
// consumed or allocated; this is a pure predicate over the view.
bool usable_prefix(const PrefixContext& prefix, int64_t position, int taps,
                   int hidden, std::string* why);

// Block rows one proposal needs: the anchor plus one row per guess. DFlash2's
// selector needs at least two rows and accepts at most eight, i.e. one anchor
// plus seven guesses.
// Throws std::invalid_argument outside 1..7 guesses.
int block_rows_for_guesses(int max_rows);

}  // namespace herd::dflash2
