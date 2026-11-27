#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include <dflash2/prefix_context.hpp>
#include <dflash2/taps.hpp>

namespace herd::dflash2 {

// The newest run of complete rows that ends at `end_position` (exclusive).
//
// Split out of TapPrefixRing because a device ring cannot be read as one
// contiguous span: a provider that copies rows out of device memory judges the
// tags on the host first, and a second copy of this walk would let the two
// disagree about which rows are history. `rows == 0` is the ordinary answer for
// a ring that has no history yet, not an error.
//
// This is the decision only, and the decision does not depend on where a row is
// stored: the walk crosses slot zero, because "the target committed this row" and
// "the row is at the end of the buffer" are different facts. A consumer that can
// present only one contiguous pointer takes the suffix that does not cross the
// wrap (`rows <= slot_of(end_position - 1) + 1`); a consumer that copies rows out
// takes all of them, in up to two pieces. Folding that limit into the walk made
// every proposal near slot zero hand out a short prefix - one row out of seven -
// which reads as poor drafting rather than as a row the ring could not place.
struct PrefixSpan {
    int rows = 0;
    int64_t first = 0;  // absolute position of the oldest returned row
};

// `capacity` and `taps` describe the ring, `end_position` is exclusive, and
// `epoch` must be nonzero: zero is reserved for an unarmed capture.
PrefixSpan history_prefix(const TapTag* tags, int capacity, int taps,
                          int64_t end_position, int max_rows,
                          uint64_t epoch) noexcept;

// The newest contiguous captured rows, as a PrefixContext for the drafter.
//
// The tap ring stores the row at position p in slot p mod capacity, and records
// (position, epoch) in tags[slot]. A verification window writes rows for every
// candidate it evaluates. Acceptance then commits only a prefix of them, so a
// caller cannot assume the ring is full of history: it must ask for the rows
// that end exactly at its committed position.
//
// This view walks backwards from that end and stops at the first row that is
// absent, out of place, or from another epoch. A short view is a result, not an
// error: one row is still useful, while an empty view makes the drafter fall
// back to ordinary decoding. Epoch zero is reserved for an unarmed capture and
// cannot identify history.
//
// The ring is read only here. The caller owns storage and tags, drains the
// capture stream before the first use, and keeps the ring stable for the length
// of a view: the returned PrefixContext points into both.
class TapPrefixRing {
public:
    // Throws std::invalid_argument on a null ring, a capacity outside
    // 1..1048576 rows, taps outside 1..64, or hidden outside 1..65536.
    TapPrefixRing(const float* storage, const TapTag* tags, int capacity, int taps, int hidden);

    // Up to `max_rows` rows that end at `end_position` (exclusive), taken from
    // one epoch. Positions in the result are strictly increasing and contiguous.
    // Returns an empty prefix when no row qualifies.
    PrefixContext view(int64_t end_position, int max_rows, uint64_t epoch) noexcept;

    int capacity() const noexcept { return capacity_; }
    int taps() const noexcept { return taps_; }
    int hidden() const noexcept { return hidden_; }

private:
    std::size_t slot_of(int64_t position) const noexcept;

    const float* storage_;
    const TapTag* tags_;
    int capacity_;
    int taps_;
    int hidden_;
    // Positions of the requested rows, written from the end so that `view`
    // allocates nothing and can still return a suffix of the buffer.
    std::vector<int64_t> positions_;
};

}  // namespace herd::dflash2
