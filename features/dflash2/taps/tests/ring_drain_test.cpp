// The ring drain: the wrap arithmetic on the host, and one real round trip when
// the machine has a card.
//
// The host half runs everywhere, because the mistakes it guards are the ones no
// device symptom points at: a slot computed one past the wrap, a span accepted
// that the ring has already overwritten, an arm treated as full when it is not.
//
// The device half fills a ring from the host (no capture kernel involved: this
// test is about reading, and `herd.dflash2_taps` already covers writing) and then
// drains it back through the real HIP path. It returns 77 when no device opens,
// which CTest records as skipped rather than passed.
#include <dflash2/ring_drain.hpp>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

using namespace herd::dflash2;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

constexpr uint64_t kEpoch = 7;

// One ring row's value, chosen so a misplaced row, a misplaced tap and a
// misplaced element are each distinguishable from a correct read.
float value_of(int64_t position, int tap, int h) {
    return float(position) * 10000.0f + float(tap) * 100.0f + float(h);
}

}  // namespace

int main() {
    // --- the wrap arithmetic, without a device ---
    {
        const DrainPlan one = plan_drain(3, 9, 16);
        check(one.why.empty() && one.count == 1, "a span that does not wrap is one segment");
        check(one.rows == 6 && one.seg[0].position == 3 && one.seg[0].rows == 6 &&
                  one.seg[0].slot == 3,
              "an unwrapped span starts at its own slot and covers every row");

        const DrainPlan two = plan_drain(14, 18, 16);
        check(two.why.empty() && two.count == 2, "a span across the wrap is two segments");
        check(two.seg[0].position == 14 && two.seg[0].rows == 2 && two.seg[0].slot == 14,
              "the tail stub covers the slots up to the wrap");
        check(two.seg[1].position == 16 && two.seg[1].rows == 2 && two.seg[1].slot == 0,
              "the head stub restarts at slot zero");
        check(two.rows == 4, "the two segments cover the whole span");

        const DrainPlan exact = plan_drain(12, 16, 16);
        check(exact.count == 1 && exact.seg[0].rows == 4 && exact.seg[0].slot == 12,
              "a span ending exactly at the wrap does not create an empty second segment");

        const DrainPlan full = plan_drain(5, 21, 16);
        check(full.count == 2 && full.rows == 16, "a span as wide as the ring wraps once");
    }
    {
        const DrainPlan wide = plan_drain(0, 17, 16);
        check(wide.count == 0 && !wide.why.empty(), "a span wider than the ring is refused");
        check(wide.why.find("17") != std::string::npos, "the refusal states the span it was given");

        const DrainPlan reversed = plan_drain(9, 9, 16);
        check(reversed.count == 0 && !reversed.why.empty(), "an empty span is refused");
        check(plan_drain(9, 4, 16).count == 0, "a reversed span is refused");

        const DrainPlan negative = plan_drain(-1, 4, 16);
        check(negative.count == 0 && !negative.why.empty(), "a negative position is refused");

        const DrainPlan zero_capacity = plan_drain(0, 1, 0);
        check(zero_capacity.count == 0 && !zero_capacity.why.empty(),
              "a ring with no capacity is refused");
    }

    // --- the round trip, when a device opens ---
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        std::printf("herd.dflash2_ring_drain: no device, host rules only (%d check(s) failed)\n",
                    failures);
        return failures == 0 ? 77 : EXIT_FAILURE;
    }

    // `positions[slot]` is the position that slot currently holds, so the test
    // states the ring's content directly instead of depending on the writer.
    constexpr int kCapacity = 8;
    const auto fill = [](const int64_t* positions) {
        std::vector<float> rows(std::size_t(kCapacity) * kTapRowFloats);
        std::vector<TapTag> tags(std::size_t(kCapacity) * std::size_t(kTapLayers));
        for (int slot = 0; slot < kCapacity; ++slot) {
            for (int tap = 0; tap < kTapLayers; ++tap) {
                float* const row = rows.data() + (std::size_t(slot) * std::size_t(kTapLayers) +
                                                 std::size_t(tap)) * std::size_t(kTapWidth);
                for (int h = 0; h < kTapWidth; ++h) row[h] = value_of(positions[slot], tap, h);
                tags[std::size_t(slot) * std::size_t(kTapLayers) + std::size_t(tap)] =
                    TapTag{positions[slot], kEpoch};
            }
        }
        return std::pair<std::vector<float>, std::vector<TapTag>>(std::move(rows), std::move(tags));
    };

    float* device_rows = nullptr;
    TapTag* device_tags = nullptr;
    if (hipMalloc(reinterpret_cast<void**>(&device_rows), std::size_t(kCapacity) * kTapRowFloats *
                                                              sizeof(float)) != hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&device_tags),
                  std::size_t(kCapacity) * std::size_t(kTapLayers) * sizeof(TapTag)) != hipSuccess) {
        std::fprintf(stderr, "FAIL the ring could not be allocated\n");
        return EXIT_FAILURE;
    }

    // Uploads a ring whose slots hold the stated positions.
    const auto upload = [&](const int64_t* positions) {
        auto [rows, tags] = fill(positions);
        check(hipMemcpy(device_rows, rows.data(), rows.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "the ring rows upload");
        check(hipMemcpy(device_tags, tags.data(), tags.size() * sizeof(TapTag),
                        hipMemcpyHostToDevice) == hipSuccess,
              "the ring tags upload");
    };

    RingView ring{device_rows, device_tags, kCapacity, kEpoch};

    // A drain that reads every row, every tap and a sample of every row's
    // elements: a segment copied from the wrong slot, or a row placed at the wrong
    // offset inside the window, changes at least one of these.
    const auto drain_and_check = [&](const char* label, int64_t first, int64_t end,
                                     const int64_t* positions) {
        upload(positions);
        const DrainPlan plan = plan_drain(first, end, kCapacity);
        check(plan.count >= 1, label);

        std::vector<float> host_rows(std::size_t(plan.rows) * kTapRowFloats);
        std::vector<TapTag> host_tags(std::size_t(plan.rows) * std::size_t(kTapLayers));
        std::string why;
        const bool ok = drain_ring(ring, plan, kAllTapLayers, host_rows.data(), host_tags.data(),
                                   nullptr, &why);
        if (!ok) {
            std::fprintf(stderr, "FAIL %s: %s\n", label, why.c_str());
            ++failures;
            return;
        }
        for (int row = 0; row < plan.rows; ++row) {
            const int64_t position = first + row;
            for (int tap = 0; tap < kTapLayers; ++tap) {
                const TapTag& tag =
                    host_tags[std::size_t(row) * std::size_t(kTapLayers) + std::size_t(tap)];
                if (tag.position != position || tag.epoch != kEpoch) {
                    std::fprintf(stderr, "FAIL %s: row %d tap %d carries position %lld\n", label,
                                 row, tap, static_cast<long long>(tag.position));
                    ++failures;
                }
                const float* const row_features =
                    host_rows.data() + std::size_t(row) * kTapRowFloats +
                    std::size_t(tap) * std::size_t(kTapWidth);
                for (int h : {0, 1, kTapWidth - 1}) {
                    if (row_features[h] != value_of(position, tap, h)) {
                        std::fprintf(stderr, "FAIL %s: row %d tap %d element %d is %f\n", label, row,
                                     tap, h, double(row_features[h]));
                        ++failures;
                        return;
                    }
                }
            }
        }
    };

    {
        const int64_t positions[kCapacity] = {0, 1, 2, 3, 4, 5, 6, 7};
        drain_and_check("an unwrapped window round-trips", 2, 6, positions);
    }
    {
        // Slots 0 and 1 hold the positions after the wrap, which is what a ring
        // that has wrapped actually contains.
        const int64_t positions[kCapacity] = {8, 9, 2, 3, 4, 5, 6, 7};
        drain_and_check("a window across the wrap round-trips", 6, 10, positions);
    }
    {
        const int64_t positions[kCapacity] = {8, 9, 2, 3, 4, 5, 6, 7};
        upload(positions);
        const DrainPlan plan = plan_drain(6, 10, kCapacity);
        std::vector<float> host_rows(std::size_t(plan.rows) * kTapRowFloats);
        std::vector<TapTag> host_tags(std::size_t(plan.rows) * std::size_t(kTapLayers));
        std::string why;

        // A stale epoch on the ring means every slot belongs to an earlier arm.
        RingView stale = ring;
        stale.epoch = kEpoch + 1;
        check(!drain_ring(stale, plan, kAllTapLayers, host_rows.data(), host_tags.data(), nullptr,
                          &why),
              "a ring whose tags carry another epoch is refused");
        check(why.find("epoch") != std::string::npos, "the refusal names the epoch");

        // A partial arm leaves the untouched taps holding an earlier arm's rows.
        why.clear();
        check(!drain_ring(ring, plan, kAllTapLayers & ~1u, host_rows.data(), host_tags.data(),
                          nullptr, &why),
              "a partially armed window is refused");
        check(why.find("tap") != std::string::npos, "the refusal names the tap count");

        // A plan built for another capacity addresses a slot this ring does not
        // have, so every row after the first would be read from the wrong place.
        why.clear();
        const DrainPlan other = plan_drain(5, 8, 4);
        check(other.count == 1 && other.seg[0].slot == 1, "the other ring places position 5 at slot 1");
        check(!drain_ring(ring, other, kAllTapLayers, host_rows.data(), host_tags.data(), nullptr,
                          &why),
              "a plan built for another capacity is refused");

        // The case a first-slot check cannot see, and the reason that check was
        // replaced: a plan for capacity 16 puts position 3 at slot 3, which is also
        // where an 8-row ring puts it - but the plan's seven rows run to slot 9,
        // past the last slot. Accepting it reads another buffer's bytes as features.
        why.clear();
        const DrainPlan wider = plan_drain(3, 10, 16);
        check(wider.count == 1 && wider.seg[0].slot == 3 && wider.rows == 7,
              "the wider ring describes position 3 as seven rows from slot 3");
        check(wider.seg[0].slot == std::size_t(3 % kCapacity),
              "the wider plan's first slot agrees with this ring, which is why a slot check alone passed");
        check(!drain_ring(ring, wider, kAllTapLayers, host_rows.data(), host_tags.data(), nullptr,
                          &why),
              "a plan whose span overruns this ring's slots is refused");
        check(why.find("segment") != std::string::npos,
              "the refusal states how this ring lays the span out");

        // A plan whose segments do not add up to its own row count is refused
        // before any copy, because the row count is what the span is rebuilt from.
        why.clear();
        DrainPlan inconsistent = plan_drain(2, 6, kCapacity);
        check(inconsistent.count == 1 && inconsistent.rows == 4, "the plan starts consistent");
        inconsistent.rows = 6;
        check(!drain_ring(ring, inconsistent, kAllTapLayers, host_rows.data(), host_tags.data(),
                          nullptr, &why),
              "a plan whose rows exceed its segments is refused");

        // No storage is the state a caller reaches by forgetting to allocate.
        why.clear();
        RingView none = ring;
        none.storage = nullptr;
        check(!drain_ring(none, plan, kAllTapLayers, host_rows.data(), host_tags.data(), nullptr,
                          &why),
              "a ring with no storage is refused");
    }

    // A failed free is a leak this test must not hide: these two buffers are the
    // only device memory it owns, and a silent leak would survive every later run.
    if (hipFree(device_tags) != hipSuccess || hipFree(device_rows) != hipSuccess) {
        std::fprintf(stderr, "FAIL the ring could not be freed\n");
        ++failures;
    }

    if (failures != 0) {
        std::fprintf(stderr, "herd.dflash2_ring_drain: %d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("herd.dflash2_ring_drain: all checks passed\n");
    return EXIT_SUCCESS;
}
