#pragma once

// Reading committed tap rows out of the capture ring, on the host.
//
// The ring is `storage[slot][tap][hidden]` with `slot = position % capacity`, so
// a span of positions that fits in the capacity is at most two contiguous runs of
// slots: a tail stub and then a head stub after the wrap. That is the whole of
// the address arithmetic, and it is pure: `plan_drain` decides it here, on the
// host, so the rule can be checked without a card.
//
// Nothing in this header copies. The copy needs the stream that owns the ring and
// lives in `src/ring_drain.hip`; this half is the part whose mistakes are silent
// - an off-by-one in the wrap, a span wider than the ring, a row read past the
// capacity - and those are exactly the mistakes a test can catch on a machine
// with no device.

#include <dflash2/taps.hpp>

#include <cstddef>
#include <cstdint>
#include <string>

namespace herd::dflash2 {

// Floats in one row of the ring: every tap layer of one position, tap-major.
// This is also `PrefixContext`'s declared `[taps*hidden]` order, which is why a
// drained window needs no transpose to become a prefix.
constexpr std::size_t kTapRowFloats = std::size_t(kTapLayers) * std::size_t(kTapWidth);

// Every tap layer armed. A drain that would return a subset is refused, because
// `CommittedRows` stores full rows: a partial row silently places another
// layer's features under this layer's index, and the drafter has no way to see
// the difference.
constexpr uint32_t kAllTapLayers = (1u << kTapLayers) - 1u;

// One contiguous run of ring slots, and the positions it holds.
struct DrainSegment {
    int64_t position;   // position of the segment's first row
    int rows;           // rows in this segment
    std::size_t slot;   // ring slot of the segment's first row
};

struct DrainPlan {
    DrainSegment seg[2];
    int count = 0;   // segments in use: 0 when refused, else 1 or 2
    int rows = 0;    // total rows the plan covers
    std::string why; // why the span cannot be drained; empty when it can
};

// The wrap-only address arithmetic for the half-open span `[first, end)`.
//
// Refuses, with a reason and `count == 0`:
//   * a capacity below one (no slot exists);
//   * a negative first position (a position is absolute and never negative);
//   * an empty or reversed span (`end <= first`: nothing was committed);
//   * a span wider than the capacity, which cannot be held at once - the oldest
//     rows would already have been overwritten by the newest, and truncating
//     would return a window whose first row is not the one asked for.
//
// A legal span of `n` rows yields one segment when the slots do not wrap and two
// when they do; both segments are non-empty by construction, so a caller never
// copies zero bytes and never sees a third segment.
inline DrainPlan plan_drain(int64_t first, int64_t end, int capacity) {
    DrainPlan plan;
    if (capacity < 1) {
        plan.why = "the capture ring states capacity " + std::to_string(capacity) +
                   ", so no position has a slot";
        return plan;
    }
    if (first < 0) {
        plan.why = "the drain starts at position " + std::to_string(first) +
                   ", and a position is absolute and never negative";
        return plan;
    }
    if (end <= first) {
        plan.why = "the drain span [" + std::to_string(first) + ", " + std::to_string(end) +
                   ") holds no position; a keep of zero rows commits nothing";
        return plan;
    }
    const int64_t count = end - first;
    if (count > int64_t(capacity)) {
        plan.why = "the drain span holds " + std::to_string(count) + " rows but the ring holds " +
                   std::to_string(capacity) + "; the oldest rows are already overwritten, so the " +
                   "window cannot be returned whole";
        return plan;
    }

    const std::size_t start_slot = std::size_t(first % capacity);
    const int64_t to_wrap = int64_t(capacity) - int64_t(start_slot);
    const int tail = int(count < to_wrap ? count : to_wrap);
    plan.seg[0] = DrainSegment{first, tail, start_slot};
    plan.count = 1;
    if (tail < int(count)) {
        plan.seg[1] = DrainSegment{first + tail, int(count) - tail, 0};
        plan.count = 2;
    }
    plan.rows = int(count);
    return plan;
}

// The ring a drain reads from.
//
// `epoch` is the generation the arm was given. A tag carrying another epoch marks
// a slot that a later arm has since reused, so its features belong to some other
// window under this position - the one corruption that reads as a model quality
// problem rather than as a bug. Every row is checked against it.
struct RingView {
    const float* storage = nullptr;  // device, [capacity][kTapLayers][kTapWidth]
    const TapTag* tags = nullptr;    // device, [capacity][kTapLayers]
    int capacity = 0;
    uint64_t epoch = 0;
};

// Copies the planned rows to `host_rows` (`plan.rows * kTapRowFloats` floats) and
// their tags to `host_tags` (`plan.rows * kTapLayers` tags), after which the
// caller validates them and hands the rows to `CommittedRows::adopt`.
//
// The plan is not trusted: it is rebuilt from `plan`'s span at `ring.capacity` and
// every segment must match, because a plan made for another ring can agree on the
// first slot and still run past this ring's last slot. Refusing there is the only
// place that difference is visible without reading the wrong device bytes.
//
// Enqueues the copies on `stream`, waits for that stream, then checks every tag:
// row `i` must carry position `plan.seg[0].position + i` under `ring.epoch`, for
// every tap. A mismatch is a refusal that writes nothing usable, because a row
// under the wrong tag is worse than a missing row - the drafter would attend to
// it.
//
// `armed_layers` is the arm in force. It must be `kAllTapLayers`: a window whose
// armed layers are a subset has stale or missing tags in the other taps, and
// there is no way to tell a missing layer from a layer of zeroes after the copy.
//
// Returns true on success and leaves `host_rows`/`host_tags` valid. Returns false
// with `*why` filled and the buffers holding no usable rows; the caller must not
// read them. It may free them at once: every return path that has enqueued a copy
// waits for the stream before returning, so no DMA is still writing into them -
// without that wait, releasing the buffer would be a use-after-free that surfaces
// later, as corruption in unrelated memory. Never throws: this runs inside a
// round, and a round that throws after enqueueing device work would leave the
// engine's reprimand nowhere.
//
// A failed copy or sync leaves `stream` carrying a sticky HIP error that every
// later call on it returns. This function does not clear it: the error is also the
// round's, and clearing it here would hide an engine fault behind a drained
// window. The caller decides whether to abort the round or reset the stream.
bool drain_ring(const RingView& ring, const DrainPlan& plan, uint32_t armed_layers,
                float* host_rows, TapTag* host_tags, void* stream, std::string* why);

}  // namespace herd::dflash2
