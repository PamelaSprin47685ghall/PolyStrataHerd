// Host-only. The live tail cannot report an error: a wrong decision here is a
// silently mislabelled row the drafter then trusts, so every refusal rule is
// pinned without a device.
#include <dflash2/passive_capture.hpp>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using herd::dflash2::CaptureArm;
using herd::dflash2::kTapWidth;
using herd::dflash2::PassiveCapture;
using herd::dflash2::TapTag;
using herd::dflash2::TapWrite;

namespace {

int failures = 0;

void check(const bool condition, const char* what) {
    if (condition) return;
    std::printf("FAIL %s\n", what);
    ++failures;
}

struct Ring {
    explicit Ring(const int capacity, const int taps)
        : storage(std::size_t(capacity) * std::size_t(taps) * kTapWidth, 0.0f),
          tags(std::size_t(capacity) * std::size_t(taps)) {}
    float* base() { return storage.data(); }
    TapTag* tag_base() { return tags.data(); }
    std::vector<float> storage;
    std::vector<TapTag> tags;
};

void expect_no_write(const TapWrite& w, const char* what) {
    check(w.dst == nullptr, what);
    check(w.tag == nullptr, what);
}

}  // namespace

int main() {
    constexpr int kCapacity = 16;
    constexpr int kTaps = 2;
    Ring ring(kCapacity, kTaps);
    PassiveCapture capture({ring.base(), ring.tag_base(), kCapacity, kTaps, kTapWidth});

    // A layout the writer cannot honour is a construction failure, because a
    // truncated ring would drop rows the reader believes it has.
    bool threw = false;
    try {
        PassiveCapture bad({nullptr, ring.tag_base(), kCapacity, kTaps, kTapWidth});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "null storage refused");

    threw = false;
    try {
        PassiveCapture bad({ring.base(), ring.tag_base(), 0, kTaps, kTapWidth});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "zero capacity refused");

    threw = false;
    try {
        PassiveCapture bad({ring.base(), ring.tag_base(), kCapacity, 9, kTapWidth});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "taps above 8 refused");

    threw = false;
    try {
        PassiveCapture bad({ring.base(), ring.tag_base(), kCapacity, kTaps, 1024});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "hidden other than the tap width refused");

    // Disarmed: the tail is a no-op, and no epoch is in force.
    check(!capture.armed(), "starts disarmed");
    expect_no_write(capture.reserve(0, 10, 1), "disarmed writes nothing");
    const CaptureArm empty = capture.current();
    check(empty.epoch == 0 && empty.layers == 0, "disarmed arm is zeroed");

    // Armed window [10,13) on taps 0 and 1.
    check(capture.arm({10, 13, 0x3u, 7}), "arm accepted");
    check(capture.armed(), "armed after arm");

    const TapWrite first = capture.reserve(0, 10, 7);
    check(first.dst != nullptr && first.tag != nullptr, "in-window tap 0 writes");
    check(first.dst == ring.base() + std::size_t(10 % kCapacity) * kTaps * kTapWidth,
          "tap 0 lands at its slot's first row");
    check(first.tag == ring.tag_base() + std::size_t(10 % kCapacity) * kTaps,
          "tap 0 owns the slot's first tag");

    const TapWrite second = capture.reserve(1, 12, 7);
    check(second.dst == ring.base() +
                            (std::size_t(12 % kCapacity) * kTaps + 1) * kTapWidth,
          "tap 1 lands one row into its slot");
    check(second.tag == ring.tag_base() + std::size_t(12 % kCapacity) * kTaps + 1,
          "tap 1 owns the slot's second tag");

    // Wrap: the slot is position modulo capacity, so position 18 shares slot 2.
    // The window belongs to the arm, so reaching 18 needs its own arm.
    check(capture.arm({18, 19, 0x1u, 12}), "wrap arm accepted");
    const TapWrite wrapped = capture.reserve(0, 18, 12);
    check(wrapped.dst != nullptr, "position past capacity writes");
    check(wrapped.dst == ring.base() + std::size_t(2) * kTaps * kTapWidth,
          "wrapped position shares slot 2");
    check(capture.arm({10, 13, 0x3u, 13}), "base arm restored");

    expect_no_write(capture.reserve(0, 9, 13), "position before the window");
    expect_no_write(capture.reserve(0, 13, 13), "window end is exclusive");
    expect_no_write(capture.reserve(2, 10, 13), "tap outside the layout");
    expect_no_write(capture.reserve(-1, 10, 13), "negative tap");
    expect_no_write(capture.reserve(0, 10, 8), "another epoch is not this arm");
    expect_no_write(capture.reserve(0, 10, 0), "epoch zero is never valid");

    // A refused arm must not disarm: a caller that mis-arms keeps the window it
    // already published instead of silently capture nothing.
    check(!capture.arm({10, 13, 0x0u, 9}), "empty layer mask refused");
    expect_no_write(capture.reserve(0, 10, 9), "refused arm did not take effect");
    check(capture.reserve(0, 10, 13).writes(), "refused arm left the old one in force");

    check(!capture.arm({10, 10, 0x3u, 9}), "empty window refused");
    check(!capture.arm({-1, 5, 0x3u, 9}), "negative first refused");
    check(!capture.arm({10, 13, 0x3u, 0}), "zero epoch refused");
    check(capture.reserve(0, 10, 13).writes(), "old arm still in force");

    // A layer mask may name taps the layout has, and nothing above it.
    check(capture.arm({10, 13, 0xffffffffu, 9}), "high bits are masked away");
    check(capture.current().layers == 0x3u, "arm reports only existing taps");
    expect_no_write(capture.reserve(2, 10, 9), "masking did not create a tap");

    // Disarm is the only call that stops every write; the next arm needs a new
    // epoch, and the old epoch must not match it.
    capture.disarm();
    check(!capture.armed(), "disarmed");
    expect_no_write(capture.reserve(0, 10, 9), "disarmed writes nothing");
    check(capture.arm({10, 13, 0x3u, 10}), "rearm with a fresh epoch");
    expect_no_write(capture.reserve(0, 10, 9), "old epoch after rearm");
    check(capture.reserve(0, 10, 10).writes(), "new epoch writes");

    // A one-layer arm copies one layer only: the other taps stay untouched.
    check(capture.arm({10, 13, 0x2u, 11}), "single-layer arm accepted");
    expect_no_write(capture.reserve(0, 10, 11), "unarmed tap 0");
    check(capture.reserve(1, 10, 11).writes(), "armed tap 1");

    if (failures != 0) std::printf("%d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
