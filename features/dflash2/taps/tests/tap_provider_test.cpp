// Host-only. The provider is the last hop before the drafter: it decides which
// captured rows are history. These cases hold that decision, the copy order that
// makes a half-landed row unreadable, and the ring wrap rule - all without a
// card, because a wrong row here is a stale draft nobody can diagnose.
//
// The "device" ring is ordinary host memory and the injected copy is memcpy:
// this test is about the decision, not about HIP.
#include <dflash2/tap_provider.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using herd::dflash2::kTapLayers;
using herd::dflash2::kTapWidth;
using herd::dflash2::TapTag;

int failures = 0;

void check(const bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

struct FakeRing {
    int capacity = 0;
    int taps = kTapLayers;
    int hidden = kTapWidth;
    uint64_t epoch = 0;
    std::vector<float> storage;
    std::vector<TapTag> tags;

    FakeRing(const int rows) : capacity(rows) {
        storage.assign(std::size_t(rows) * std::size_t(taps) * std::size_t(hidden), 0.0f);
        tags.assign(std::size_t(rows) * std::size_t(taps), TapTag{-1, 0});
    }

    std::size_t slot(const int64_t position) const {
        const int64_t slot = position % capacity;
        return std::size_t(slot < 0 ? slot + capacity : slot);
    }

    // Writes the tags and a distinct value per row, as the capture would.
    void write_row(const int64_t position, const uint64_t epoch, const int taps_written,
                   const float value) {
        TapTag* row = tags.data() + slot(position) * std::size_t(taps);
        for (int tap = 0; tap < taps_written; ++tap) row[tap] = TapTag{position, epoch};
        float* features = storage.data() + slot(position) * std::size_t(taps) * std::size_t(hidden);
        for (int i = 0; i < taps * hidden; ++i) features[i] = value;
    }
};

struct Harness {
    FakeRing& ring;
    int copies = 0;

    explicit Harness(FakeRing& r) : ring(r) {}

    herd::dflash2::TapCopy copier() {
        return [this](const void* src, void* dst, const std::size_t bytes) {
            ++copies;
            std::memcpy(dst, src, bytes);
        };
    }

    herd::dflash2::TapPrefixProvider provider(const int max_rows,
                                              const bool device_epoch = false) {
        herd::dflash2::TapRingSource source;
        source.storage = ring.storage.data();
        source.tags = ring.tags.data();
        source.device_epoch = device_epoch ? &ring.epoch : nullptr;
        source.capacity = ring.capacity;
        source.taps = ring.taps;
        source.hidden = ring.hidden;
        return herd::dflash2::TapPrefixProvider(source, copier(), max_rows);
    }
};

void test_unarmed_is_empty() {
    FakeRing ring(8);
    ring.write_row(0, 7, kTapLayers, 1.0f);
    Harness h(ring);
    auto provider = h.provider(7);
    const auto prefix = provider(1);
    check(prefix.rows == 0, "an unarmed provider hands out no row");
    check(prefix.features == nullptr, "an empty prefix names no storage");
    check(provider.stats().empty == 1, "the empty answer is counted");
}

void test_contiguous_rows_in_order() {
    FakeRing ring(8);
    ring.write_row(0, 3, kTapLayers, 10.0f);
    ring.write_row(1, 3, kTapLayers, 20.0f);
    ring.write_row(2, 3, kTapLayers, 30.0f);
    Harness h(ring);
    auto provider = h.provider(3);
    provider.set_epoch(3);

    const auto prefix = provider(3);
    check(prefix.rows == 3, "three committed rows are three rows of prefix");
    check(prefix.taps == kTapLayers && prefix.hidden == kTapWidth,
          "the prefix states the layout it was built with");
    check(prefix.positions[0] == 0 && prefix.positions[1] == 1 && prefix.positions[2] == 2,
          "positions are absolute and increasing");
    const std::size_t row = std::size_t(kTapLayers) * std::size_t(kTapWidth);
    check(prefix.features[0] == 10.0f, "the first row is the oldest");
    check(prefix.features[row] == 20.0f, "rows keep capture order");
    check(prefix.features[2 * row] == 30.0f, "the last row ends at position-1");
    check(provider.stats().rows_copied == 3, "the copied rows are counted");
}

void test_mixed_row_is_not_history() {
    FakeRing ring(8);
    ring.write_row(0, 4, kTapLayers, 1.0f);
    // Seven of eight launches landed on the middle row: it holds two positions,
    // and no reader may treat it as history, so the walk stops there and the
    // complete row in front of it is still handed out.
    ring.write_row(1, 4, kTapLayers - 1, 2.0f);
    ring.write_row(2, 4, kTapLayers, 3.0f);
    Harness h(ring);
    auto provider = h.provider(7);
    provider.set_epoch(4);

    const auto prefix = provider(3);
    check(prefix.rows == 1, "a half-captured row stops the walk");
    check(prefix.positions[0] == 2, "rows older than the half-captured one are not reached");
}

void test_other_epoch_is_not_history() {
    FakeRing ring(8);
    ring.write_row(0, 9, kTapLayers, 1.0f);
    Harness h(ring);
    auto provider = h.provider(7);
    provider.set_epoch(10);
    check(provider(1).rows == 0, "a row from another generation is not history");
}

void test_wrap_keeps_every_row() {
    // capacity 4: slots 0..3. Rows 2..5 fill slots 2,3,0,1, so a proposal ending
    // at 6 reads its history across slot zero. The host mirror is contiguous even
    // though the ring is not, so the drafter keeps all three rows it asked for
    // instead of only the row that happened to sit before the wrap.
    FakeRing ring(4);
    for (int64_t position = 2; position <= 5; ++position)
        ring.write_row(position, 5, kTapLayers, float(position));
    Harness h(ring);
    auto provider = h.provider(3);
    provider.set_epoch(5);

    const auto prefix = provider(6);
    check(prefix.rows == 3, "history crosses slot zero without being cut");
    check(prefix.positions[0] == 3 && prefix.positions[1] == 4 && prefix.positions[2] == 5,
          "positions stay absolute and increasing across the wrap");
    const std::size_t row = std::size_t(kTapLayers) * std::size_t(kTapWidth);
    check(prefix.features[0] == 3.0f, "the row before the wrap is copied first");
    check(prefix.features[row] == 4.0f, "the wrapped row follows it");
    check(prefix.features[2 * row] == 5.0f, "the newest row is copied last");
    check(h.copies == 3, "the tags and the two row runs are three copies");
    check(provider.stats().rows_copied == 3, "every kept row is counted");
}

void test_overlapping_proposal_is_refused() {
    FakeRing ring(8);
    ring.write_row(0, 5, kTapLayers, 1.0f);
    ring.write_row(1, 5, kTapLayers, 2.0f);

    herd::dflash2::TapRingSource source;
    source.storage = ring.storage.data();
    source.tags = ring.tags.data();
    source.capacity = ring.capacity;
    source.taps = ring.taps;
    source.hidden = ring.hidden;

    herd::dflash2::TapPrefixProvider* self = nullptr;
    int inner_rows = -1;
    herd::dflash2::TapPrefixProvider provider(
        source,
        [&](const void* src, void* dst, const std::size_t bytes) {
            // A second sequence can ask for a prefix while this one is mid-copy.
            // It must be refused: the mirrors it would read are half rewritten.
            if (self != nullptr && inner_rows < 0) inner_rows = (*self)(2).rows;
            std::memcpy(dst, src, bytes);
        },
        7);
    self = &provider;
    provider.set_epoch(5);

    const auto prefix = provider(2);
    check(inner_rows == 0, "a proposal that overlaps another gets no prefix");
    check(prefix.rows == 2, "the proposal in flight keeps its own rows");
    check(prefix.positions[0] == 0 && prefix.positions[1] == 1, "and its own positions");
}

void test_every_slot_phase_gets_full_history() {
    // The defect this holds down was invisible at one anchor: cutting the walk
    // at the ring wrap cost the whole prefix only near slot zero, so a spot
    // check at any other phase passed while one proposal in `capacity` handed
    // the drafter a single row. Walk every phase instead.
    const int capacity = 8;
    const int max_rows = 7;
    FakeRing ring(capacity);
    for (int64_t position = 0; position < 64; ++position)
        ring.write_row(position, 9, kTapLayers, float(position));
    Harness h(ring);
    auto provider = h.provider(max_rows);
    provider.set_epoch(9);

    const std::size_t row = std::size_t(kTapLayers) * std::size_t(kTapWidth);
    // Sixty-four rows went through eight slots, so positions below 56 were
    // overwritten: asking for them returns nothing, which is the ordinary empty
    // answer, and only 56..63 are still history.
    const int64_t oldest = 64 - capacity;
    int short_prefixes = 0;
    for (int64_t end = oldest + 1; end <= 64; ++end) {
        const auto prefix = provider(end);
        const int expected = int(std::min<int64_t>(max_rows, end - oldest));
        if (prefix.rows != expected) {
            ++short_prefixes;
            continue;
        }
        if (prefix.positions[0] != end - expected ||
            prefix.positions[expected - 1] != end - 1)
            ++short_prefixes;
        if (prefix.features[0] != float(end - expected) ||
            prefix.features[std::size_t(expected - 1) * row] != float(end - 1))
            ++short_prefixes;
    }
    check(provider(oldest).rows == 0, "rows the ring has overwritten are not history");
    check(short_prefixes == 0, "every slot phase yields the full requested history");
}

void test_device_epoch_is_read_with_the_tags() {
    FakeRing ring(8);
    ring.write_row(0, 6, kTapLayers, 1.0f);
    Harness h(ring);
    // The host arm says nothing; the device word decides, as a replay needs.
    auto provider = h.provider(7, /*device_epoch=*/true);
    check(provider(1).rows == 0, "a zero device epoch is unarmed");
    ring.epoch = 6;
    check(provider(1).rows == 1, "the device epoch arms the ring");
    ring.epoch = 0;
    check(provider(1).rows == 0, "a bumped-to-zero device epoch disarms it again");
}

void test_long_prefix() {
    FakeRing ring(16);
    for (int64_t position = 0; position < 12; ++position)
        ring.write_row(position, 8, kTapLayers, float(position));
    Harness h(ring);
    auto provider = h.provider(12);
    provider.set_epoch(8);
    const auto prefix = provider(12);
    check(prefix.rows == 12, "a draft can consume more than eight history rows");
    check(prefix.positions[0] == 0 && prefix.positions[11] == 11,
          "a long history keeps its absolute positions");
}

void test_refusals() {
    FakeRing ring(8);
    auto source = [&ring] {
        herd::dflash2::TapRingSource s;
        s.storage = ring.storage.data();
        s.tags = ring.tags.data();
        s.capacity = ring.capacity;
        s.taps = ring.taps;
        s.hidden = ring.hidden;
        return s;
    };
    const auto copy = [](const void*, void*, std::size_t) {};

    bool threw = false;
    try {
        herd::dflash2::TapPrefixProvider bad(source(), {}, 7);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "an empty copy is refused, not a silent no-op");

    threw = false;
    try {
        auto s = source();
        s.hidden = kTapWidth - 1;
        herd::dflash2::TapPrefixProvider bad(s, copy, 7);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "a foreign hidden width is refused");

    threw = false;
    try {
        herd::dflash2::TapPrefixProvider bad(source(), copy, 9);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "more rows than a proposal can carry is refused");
}

// A copy that throws is the one failure the contract promises to absorb: the
// decode loop must keep running, and the count must show why it lost a draft.
void test_copy_failure_leaves_the_step_unguessed() {
    FakeRing ring(8);
    ring.write_row(0, 5, kTapLayers, 1.0f);
    ring.write_row(1, 5, kTapLayers, 2.0f);

    herd::dflash2::TapRingSource source;
    source.storage = ring.storage.data();
    source.tags = ring.tags.data();
    source.capacity = ring.capacity;
    source.taps = ring.taps;
    source.hidden = ring.hidden;

    int calls = 0;
    int fail_at = 0;
    herd::dflash2::TapPrefixProvider provider(
        source,
        [&](const void* src, void* dst, const std::size_t bytes) {
            ++calls;
            // The second copy is the row read: the tags already succeeded, so
            // the mirror is half written when the error arrives.
            if (calls == fail_at) throw std::runtime_error("injected device copy failure");
            std::memcpy(dst, src, bytes);
        },
        7);
    provider.set_epoch(5);

    fail_at = 2;
    const auto failed = provider(2);
    check(failed.rows == 0, "a copy that throws hands out no row");
    check(failed.features == nullptr, "and names no storage");
    check(provider.stats().copy_failures == 1, "the failure is counted, not silently absorbed");

    // The throw must release the flag; otherwise every later step loses its draft
    // for the life of the process.
    calls = 0;
    fail_at = 0;
    const auto again = provider(2);
    check(again.rows == 2, "a proposal after a failed one still gets its history");
}

// A replay that overtakes a proposal is the case no tag predicate can catch: the
// tags were read while the old generation was current, and the rows are read
// after the new one was armed. Without the second epoch read the drafter would
// receive the new generation's features under the old generation's positions.
void test_replay_during_a_proposal_discards_it() {
    FakeRing ring(8);
    ring.write_row(0, 5, kTapLayers, 1.0f);
    ring.write_row(1, 5, kTapLayers, 2.0f);

    herd::dflash2::TapRingSource source;
    source.storage = ring.storage.data();
    source.tags = ring.tags.data();
    source.device_epoch = &ring.epoch;
    source.capacity = ring.capacity;
    source.taps = ring.taps;
    source.hidden = ring.hidden;
    ring.epoch = 5;

    int calls = 0;
    int bump_at = 0;
    herd::dflash2::TapPrefixProvider provider(
        source,
        [&](const void* src, void* dst, const std::size_t bytes) {
            ++calls;
            std::memcpy(dst, src, bytes);
            // Copies in order: epoch, tags, rows. Bumping on the third lands the
            // replay between the tags and the rows, which is the window the
            // second read closes.
            if (calls == bump_at) ring.epoch = 6;
        },
        7);

    const auto kept = provider(2);
    check(kept.rows == 2, "an undisturbed proposal keeps its rows");

    calls = 0;
    bump_at = 3;
    const auto discarded = provider(2);
    check(discarded.rows == 0, "a proposal a replay overtook hands out no row");
}

}  // namespace

int main() {
    test_copy_failure_leaves_the_step_unguessed();
    test_replay_during_a_proposal_discards_it();
    test_unarmed_is_empty();
    test_contiguous_rows_in_order();
    test_mixed_row_is_not_history();
    test_other_epoch_is_not_history();
    test_wrap_keeps_every_row();
    test_overlapping_proposal_is_refused();
    test_every_slot_phase_gets_full_history();
    test_device_epoch_is_read_with_the_tags();
    test_long_prefix();
    test_refusals();
    if (failures != 0) {
        std::fprintf(stderr, "%d tap-prefix-provider check(s) failed\n", failures);
        return 1;
    }
    std::printf("tap prefix provider: all checks passed\n");
    return 0;
}
