#include <dflash2/ring_drain.hpp>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstring>
#include <string>

namespace herd::dflash2 {
namespace {

// The copy is split per segment rather than per row: one segment is a contiguous
// run of ring slots, so its rows and its tags are each one buffer. A row-at-a-time
// loop would enqueue 2 * rows transfers for the same bytes, and on the drafter's
// step path that is 1024 launches for a 512-row window.
bool copy_segment(const RingView& ring, const DrainSegment& seg, int row_offset,
                  float* host_rows, TapTag* host_tags, hipStream_t stream, std::string* why) {
    const std::size_t row_bytes = kTapRowFloats * sizeof(float);
    const std::size_t tag_bytes = std::size_t(kTapLayers) * sizeof(TapTag);

    const float* const src_rows = ring.storage + seg.slot * kTapRowFloats;
    float* const dst_rows = host_rows + std::size_t(row_offset) * kTapRowFloats;
    hipError_t error = hipMemcpyAsync(dst_rows, src_rows, std::size_t(seg.rows) * row_bytes,
                                      hipMemcpyDeviceToHost, stream);
    if (error != hipSuccess) {
        *why = std::string("the committed rows could not be copied to the host: ") +
               hipGetErrorString(error);
        return false;
    }

    const TapTag* const src_tags = ring.tags + seg.slot * std::size_t(kTapLayers);
    TapTag* const dst_tags = host_tags + std::size_t(row_offset) * std::size_t(kTapLayers);
    error = hipMemcpyAsync(dst_tags, src_tags, std::size_t(seg.rows) * tag_bytes,
                           hipMemcpyDeviceToHost, stream);
    if (error != hipSuccess) {
        *why = std::string("the committed tags could not be copied to the host: ") +
               hipGetErrorString(error);
        return false;
    }
    return true;
}

}  // namespace

bool drain_ring(const RingView& ring, const DrainPlan& plan, uint32_t armed_layers,
                float* host_rows, TapTag* host_tags, void* stream, std::string* why) {
    std::string discard;
    std::string& reason = why ? *why : discard;
    reason.clear();

    // Each refusal below is a state in which the copy would produce rows the
    // drafter would trust and should not, so none of them may fall through to a
    // smaller copy.
    if (!ring.storage || !ring.tags) {
        reason = "the ring names no device storage or no tags";
        return false;
    }
    if (ring.capacity < 1) {
        reason = "the ring states capacity " + std::to_string(ring.capacity) + ", so no position has a slot";
        return false;
    }
    if (ring.epoch == 0) {
        reason = "the ring states epoch 0, which is the value that means disarmed";
        return false;
    }
    if (!plan.why.empty() || plan.count < 1 || plan.count > 2 || plan.rows < 1) {
        reason = plan.why.empty() ? std::string("the drain plan covers no rows") : plan.why;
        return false;
    }
    if (armed_layers != kAllTapLayers) {
        // A partial arm leaves the untouched taps holding whatever an earlier arm
        // wrote, and after the copy a missing layer and a layer of zeros are the
        // same bytes. Refusing here is the only place the difference is still
        // knowable.
        reason = "the arm holds " + std::to_string(armed_layers) + " tap layer(s) of " +
                 std::to_string(kAllTapLayers) +
                 "; a committed row needs every tap, and a partial row would place another "
                 "layer's features under this layer's index";
        return false;
    }
    if (!host_rows || !host_tags) {
        reason = "the drain was given no host buffer";
        return false;
    }
    // The plan must be the one this ring produces, so it is recomputed from the
    // ring's own capacity and every field is required to match.
    //
    // Comparing the first slot alone is not enough, and the gap is a buffer
    // overrun rather than a wrong number: a plan built for a wider ring can place
    // the same first position at the same slot here and still describe a span that
    // wraps in this one. Plan(3, 10) for capacity 16 is one segment of seven rows
    // at slot 3; in a ring of 8 that is `3 % 8 == 3` - the old check passes - yet
    // the span covers slots 3..9 and the last two do not exist, so the copy reads
    // past the end of the ring and returns another buffer's bytes as features.
    const DrainPlan here = plan_drain(plan.seg[0].position, plan.seg[0].position + plan.rows,
                                      ring.capacity);
    bool same = here.count == plan.count && here.rows == plan.rows;
    for (int i = 0; same && i < plan.count; ++i) {
        same = here.seg[i].position == plan.seg[i].position &&
               here.seg[i].rows == plan.seg[i].rows &&
               here.seg[i].slot == plan.seg[i].slot;
    }
    if (!same) {
        // A plan whose segments do not add up to its own row count lands here too,
        // because the recomputation uses that count as the span.
        reason = "the drain plan does not describe a ring of " + std::to_string(ring.capacity) +
                 " rows: it covers " + std::to_string(plan.rows) + " row(s) from position " +
                 std::to_string(plan.seg[0].position) + " in " + std::to_string(plan.count) +
                 " segment(s), and this ring lays the same span out in " +
                 (here.count == 0
                      ? std::string("no segment at all, because it cannot hold the span")
                      : std::to_string(here.count) + " segment(s) starting at slot " +
                            std::to_string(here.seg[0].slot));
        return false;
    }

    hipStream_t const hip_stream = reinterpret_cast<hipStream_t>(stream);
    int row_offset = 0;
    for (int i = 0; i < plan.count; ++i) {
        if (!copy_segment(ring, plan.seg[i], row_offset, host_rows, host_tags, hip_stream, &reason)) {
            // An earlier segment's copies are already enqueued, so returning now
            // would leave device DMA writing into host memory the caller has been
            // told it may discard - a use-after-free that only appears when the
            // caller reuses the buffer or lets it fall out of scope, and then it
            // appears as memory corruption somewhere else entirely. Draining the
            // stream is what makes "unspecified" mean "no longer written". The
            // sync's own error is not reported: the stream already carries the
            // failure that caused this return, and a second message would point at
            // the recovery step instead of the fault.
            (void)hipStreamSynchronize(hip_stream);
            return false;
        }
        row_offset += plan.seg[i].rows;
    }

    // The tags are the proof that the copy is ordered and current: the writer
    // stores a row, then its tag, on this same stream, so a tag read after the
    // stream drains describes the row just copied. A tag that does not describe
    // it means the slot was reused since the arm, and the row belongs elsewhere.
    const hipError_t sync = hipStreamSynchronize(hip_stream);
    if (sync != hipSuccess) {
        reason = std::string("the capture stream could not be drained: ") + hipGetErrorString(sync);
        return false;
    }

    const std::size_t tag_stride = std::size_t(kTapLayers);
    for (int row = 0; row < plan.rows; ++row) {
        // The plan covers a contiguous run of positions, so row i is the first
        // position plus i - not the segment's own position, which restarts after
        // the wrap.
        const int64_t expected = plan.seg[0].position + int64_t(row);
        for (int tap = 0; tap < kTapLayers; ++tap) {
            const TapTag& tag = host_tags[std::size_t(row) * tag_stride + std::size_t(tap)];
            if (tag.position != expected || tag.epoch != ring.epoch) {
                reason = "row " + std::to_string(row) + ", tap " + std::to_string(tap) +
                         " carries position " + std::to_string(tag.position) + " under epoch " +
                         std::to_string(tag.epoch) + ", but the drain planned position " +
                         std::to_string(expected) + " under epoch " + std::to_string(ring.epoch) +
                         "; the slot was reused after the arm, so these features are another window's";
                return false;
            }
        }
    }
    return true;
}

}  // namespace herd::dflash2
