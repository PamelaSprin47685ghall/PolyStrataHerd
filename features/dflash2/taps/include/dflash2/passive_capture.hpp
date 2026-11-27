#pragma once
#include <atomic>
#include <cstdint>

#include <dflash2/taps.hpp>

namespace herd::dflash2 {

// What the ring owner wants captured while an engine is serving. Positions are
// absolute and `end` is exclusive. Bit i of `layers` arms tap layer i (an entry
// of the loader's target-layer list, not an engine layer index).
struct CaptureArm {
    int64_t first;
    int64_t end;
    uint32_t layers;
    uint64_t epoch;
};

// Where one captured tap row goes. A null `dst` means: write nothing.
struct TapWrite {
    float* dst;
    TapTag* tag;
    bool writes() const noexcept { return dst != nullptr; }
};

// The live-engine half of the capture: the passive decision maker a layer tail
// calls once per tap. It owns no stream and no device work, allocates nothing,
// never throws, and never waits, so a tail that shares its stream with other
// sequences cannot be failed or stalled by it. The owner enqueues the copy that
// `reserve` authorises, and drains the stream before reading the ring.
//
// Three rules live here, not in the tail:
//   * an arm with a zero epoch, an empty window, no armed layer, or a layout the
//     writer cannot honour is refused, and a refusal leaves the previous arm in
//     force. A ring written under an arm the reader does not know hands the
//     drafter another sequence's features, so this is a refusal, not a default.
//   * a row is captured only for the layers the arm names, so a one-layer
//     diagnostic does not copy the other seven.
//   * a row is captured only inside the armed window, so a reused prompt or a
//     speculative row past the window cannot overwrite committed history.
//
// Threading: the owner must externally serialize arm/disarm with all calls to
// armed/current/reserve, and ensure every user of a returned address has
// finished enqueueing its write before changing the arm or releasing storage.
// Drain or otherwise order outstanding device writes before reusing ring slots.
// Concurrent reserve calls are allowed only during a stable arm; callers must
// prevent conflicting writes to the same slot. Epochs must be fresh on every
// arm: an epoch value that repeats can revive a tag from an earlier arm.
//
// Graph replay is out of scope, and that is a hard rule: the engine records a
// layer tail into a HIP graph and replays it without running the host logic that
// arms or decides (`engine.cpp` `replayed(L.tail, ...)` around
// `layer_tail(L, il, m)`), so a capture armed while replay is live writes the
// rows of whichever tokens the recording covered, under the epoch that was in
// force then. The owner must keep this disarmed unless replay is off for the
// operation; `reserve` cannot detect the difference, because the replayed copy
// never reaches the host.
class PassiveCapture {
public:
    struct Layout {
        float* storage;  // [capacity, taps, hidden]
        TapTag* tags;    // [capacity, taps]
        int capacity;
        int taps;
        int hidden;
    };

    // Throws std::invalid_argument for a layout the writer cannot honour: null
    // storage or tags, capacity outside 1..1048576, taps outside 1..8, hidden
    // other than the tap width.
    explicit PassiveCapture(Layout layout);

    // False when the arm is refused; the previous arm then stays in force.
    bool arm(CaptureArm arm) noexcept;
    void disarm() noexcept;

    bool armed() const noexcept {
        return epoch_.load(std::memory_order_acquire) != 0;
    }

    // Storage for `tap`'s row at `position` under `epoch`, or a no-write.
    TapWrite reserve(int tap, int64_t position, uint64_t epoch) const noexcept;

    // The arm in force, zeroed when disarmed.
    CaptureArm current() const noexcept;

    int capacity() const noexcept { return capacity_; }
    int taps() const noexcept { return taps_; }
    int hidden() const noexcept { return hidden_; }
    bool uses_storage(const float* storage, const TapTag* tags) const noexcept {
        return storage_ == storage && tags_ == tags;
    }

private:
    std::size_t slot_of(int64_t position) const noexcept {
        const int64_t slot = position % capacity_;
        return std::size_t(slot < 0 ? slot + capacity_ : slot);
    }

    float* const storage_;
    TapTag* const tags_;
    const int capacity_;
    const int taps_;
    const int hidden_;
    // Atomics do not make a multi-field arm update an atomic snapshot;
    // callers must serialize arm/disarm against readers as documented.
    std::atomic<uint64_t> epoch_;
    std::atomic<int64_t> first_;
    std::atomic<int64_t> end_;
    std::atomic<uint32_t> layers_;
};

}  // namespace herd::dflash2
