// Proves the tap-ring view hands the drafter exactly the committed rows that end
// at its own position, and refuses the rows it cannot prove.
#include <dflash2/tap_prefix.hpp>

#include <cstdio>
#include <stdexcept>

namespace {

int failures = 0;

void check(bool ok, const char* what, int line) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s (line %d)\n", what, line);
    ++failures;
}

#define CHECK(cond) check((cond), #cond, __LINE__)

constexpr int kCapacity = 8;
constexpr int kTaps = 2;
constexpr int kHidden = 3;
constexpr uint64_t kEpoch = 7;

struct Ring {
    float storage[kCapacity * kTaps * kHidden];
    herd::dflash2::TapTag tags[kCapacity * kTaps];

    Ring() {
        for (int slot = 0; slot < kCapacity; ++slot)
            for (int tap = 0; tap < kTaps; ++tap)
                tags[slot * kTaps + tap] = herd::dflash2::TapTag{-1, 0};
    }

    // Writes a row the way capture_tap does: slot = position mod capacity, one
    // tag per tap at tags[slot * taps + tap], and every feature value names its
    // own (position, tap, hidden) coordinate.
    void write(int64_t position, uint64_t epoch) { write_taps(position, epoch, kTaps); }

    // The capture issues one launch per tap, so `taps` reproduces a row that has
    // only been through the first `taps` layers.
    void write_taps(int64_t position, uint64_t epoch, int taps) {
        const int slot = int(position % kCapacity);
        for (int tap = 0; tap < taps; ++tap) {
            tags[slot * kTaps + tap] = herd::dflash2::TapTag{position, epoch};
            for (int h = 0; h < kHidden; ++h)
                storage[(slot * kTaps + tap) * kHidden + h] =
                    float(position * 100 + tap * 10 + h);
        }
    }

    // The row's own slot offset is already inside the view pointer, so the test
    // must not add it again.
    float at(const herd::dflash2::PrefixContext& prefix, int row, int tap, int h) const {
        return prefix.features[(row * kTaps + tap) * kHidden + h];
    }
};

void contiguous_rows_are_returned_in_order() {
    Ring ring;
    for (int64_t p = 100; p < 103; ++p) ring.write(p, kEpoch);
    herd::dflash2::TapPrefixRing view(ring.storage, ring.tags, kCapacity, kTaps, kHidden);

    const herd::dflash2::PrefixContext prefix = view.view(103, 3, kEpoch);
    CHECK(prefix.rows == 3);
    CHECK(prefix.taps == kTaps);
    CHECK(prefix.hidden == kHidden);
    CHECK(prefix.positions[0] == 100);
    CHECK(prefix.positions[1] == 101);
    CHECK(prefix.positions[2] == 102);
    CHECK(ring.at(prefix, 0, 0, 0) == 10000.0f);
    CHECK(ring.at(prefix, 2, 1, 2) == 10212.0f);
}

void view_stops_at_the_ring_wrap() {
    Ring ring;
    for (int64_t p = 102; p < 105; ++p) ring.write(p, kEpoch);
    herd::dflash2::TapPrefixRing view(ring.storage, ring.tags, kCapacity, kTaps, kHidden);

    // 102, 103, 104 occupy slots 6, 7, 0. A single pointer cannot describe rows
    // that continue at slot 0 after slot 7, so the view keeps the newest span
    // only and the drafter loses two rows of context rather than reading the
    // wrong ones.
    const herd::dflash2::PrefixContext prefix = view.view(105, 3, kEpoch);
    CHECK(prefix.rows == 1);
    CHECK(prefix.positions[0] == 104);
    CHECK(ring.at(prefix, 0, 0, 0) == 10400.0f);
}

void unwritten_slot_ends_the_walk() {
    Ring ring;
    ring.write(100, kEpoch);
    ring.write(102, kEpoch);
    herd::dflash2::TapPrefixRing view(ring.storage, ring.tags, kCapacity, kTaps, kHidden);

    // Position 101 was never captured, so only 102 is contiguous with the end.
    const herd::dflash2::PrefixContext prefix = view.view(103, 4, kEpoch);
    CHECK(prefix.rows == 1);
    CHECK(prefix.positions[0] == 102);
}

void other_epoch_is_not_history() {
    Ring ring;
    ring.write(100, kEpoch);
    ring.write(101, kEpoch + 1);
    herd::dflash2::TapPrefixRing view(ring.storage, ring.tags, kCapacity, kTaps, kHidden);

    CHECK(view.view(101, 4, kEpoch).rows == 1);
    CHECK(view.view(102, 4, kEpoch + 1).rows == 1);
    CHECK(view.view(102, 4, kEpoch + 2).rows == 0);
}

void stale_tap_in_a_row_is_refused() {
    Ring ring;
    ring.write(100, kEpoch);
    ring.write(101, kEpoch);
    // The slot holding position 101 still carries the earlier sequence in one of
    // its tags, the way a buffer reused by another request looks.
    ring.tags[(101 % kCapacity) * kTaps + 0] = herd::dflash2::TapTag{1, kEpoch};
    herd::dflash2::TapPrefixRing view(ring.storage, ring.tags, kCapacity, kTaps, kHidden);

    // Row 101 is the newest one, so refusing it stops the walk: a prefix must
    // end exactly at the caller's committed position, and 100 alone does not.
    CHECK(view.view(102, 4, kEpoch).rows == 0);
}

void partially_captured_row_stops_the_walk() {
    Ring ring;
    ring.write(100, kEpoch);
    ring.write_taps(101, kEpoch, kTaps - 1);
    herd::dflash2::TapPrefixRing view(ring.storage, ring.tags, kCapacity, kTaps, kHidden);

    // Seven of eight layers captured row 101, so its features mix 101 with the
    // slot's previous occupant. Half a row is not history.
    CHECK(view.view(102, 4, kEpoch).rows == 0);

    // The last launch lands and the same ring now supports a two-row prefix.
    ring.write_taps(101, kEpoch, kTaps);
    const herd::dflash2::PrefixContext prefix = view.view(102, 4, kEpoch);
    CHECK(prefix.rows == 2);
    CHECK(prefix.positions[0] == 100);
    CHECK(prefix.positions[1] == 101);
    CHECK(ring.at(prefix, 1, kTaps - 1, kHidden - 1) == 10100.0f + float((kTaps - 1) * 10 + kHidden - 1));
}

void wrapped_ring_yields_the_newest_rows() {
    Ring ring;
    for (int64_t p = 96; p < 112; ++p) ring.write(p, kEpoch);
    herd::dflash2::TapPrefixRing view(ring.storage, ring.tags, kCapacity, kTaps, kHidden);

    // Sixteen rows went through eight slots; only the newest eight remain, and a
    // request wider than the ring must not walk past them.
    const herd::dflash2::PrefixContext prefix = view.view(112, 64, kEpoch);
    CHECK(prefix.rows == kCapacity);
    CHECK(prefix.positions[0] == 104);
    CHECK(prefix.positions[kCapacity - 1] == 111);
    CHECK(ring.at(prefix, 0, 0, 0) == 10400.0f);
    CHECK(ring.at(prefix, kCapacity - 1, 0, 0) == 11100.0f);
}

void degenerate_requests_are_empty() {
    Ring ring;
    ring.write(0, kEpoch);
    herd::dflash2::TapPrefixRing view(ring.storage, ring.tags, kCapacity, kTaps, kHidden);

    CHECK(view.view(0, 4, kEpoch).rows == 0);
    CHECK(view.view(-3, 4, kEpoch).rows == 0);
    CHECK(view.view(1, 0, kEpoch).rows == 0);
    // Zero is the unarmed epoch; zero-initialized tags must never be treated
    // as a captured first row, even when all tag positions happen to be zero.
    ring.write(0, 0);
    CHECK(view.view(1, 1, 0).rows == 0);
    const herd::dflash2::PrefixContext none = view.view(0, 4, kEpoch);
    CHECK(none.features == nullptr);
    CHECK(none.positions == nullptr);
}

void bad_geometry_is_refused() {
    Ring ring;
    bool threw = false;
    try {
        herd::dflash2::TapPrefixRing bad(nullptr, ring.tags, kCapacity, kTaps, kHidden);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        herd::dflash2::TapPrefixRing bad(ring.storage, ring.tags, 0, kTaps, kHidden);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        herd::dflash2::TapPrefixRing bad(ring.storage, ring.tags, kCapacity, 0, kHidden);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        herd::dflash2::TapPrefixRing bad(ring.storage, ring.tags, kCapacity, kTaps, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

}  // namespace

int main() {
    contiguous_rows_are_returned_in_order();
    view_stops_at_the_ring_wrap();
    unwritten_slot_ends_the_walk();
    other_epoch_is_not_history();
    stale_tap_in_a_row_is_refused();
    partially_captured_row_stops_the_walk();
    wrapped_ring_yields_the_newest_rows();
    degenerate_requests_are_empty();
    bad_geometry_is_refused();
    if (failures != 0) {
        std::fprintf(stderr, "%d tap prefix check(s) failed\n", failures);
        return 1;
    }
    std::printf("tap prefix: 9 cases pass\n");
    return 0;
}
