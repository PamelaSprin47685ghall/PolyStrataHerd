// The seam's mapping is a pure function of a proposal, so it is checked without
// a device, without Dobby and without a checkpoint. What is asserted here is the
// arithmetic the round depends on: a proposal of n rows is a window of n + 1
// rows, the round carries at most seven guesses, and a proposal that does not
// fit is truncated rather than rejected (a shorter window is still verified).
#include <dflash2/lookup_mapping.hpp>

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

void expect_eq(long long got, long long want, const char* what) {
    if (got == want) return;
    std::fprintf(stderr, "FAIL %s: got %lld, want %lld\n", what, got, want);
    ++failures;
}

} // namespace

int main() {
    using namespace herd::dflash2;

    // An empty proposal is not a window: the caller must run the upstream
    // suffix drafter instead of verifying an anchor alone at window prices.
    {
        int32_t out[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        expect_eq(place_rows({}, 7, out), 0, "empty proposal places nothing");
        expect_eq(out[0], -1, "empty proposal writes no slot");
        expect_eq(place_rows({1, 2}, 0, out), 0, "no slots accepts nothing");
        expect_eq(place_rows({1, 2}, 7, nullptr), 0, "null output is refused");
    }

    // A full block: the round's `most` is 8 on this checkpoint, so the proposal
    // holds most - 1 = 7 rows and every one of them must land in order.
    {
        const std::vector<int32_t> rows{11, 12, 13, 14, 15, 16, 17};
        int32_t out[kLookupMaxRows] = {};
        const int n = place_rows(rows, kLookupMaxRows, out);
        expect_eq(n, 7, "seven rows fill the window");
        for (int i = 0; i < n; ++i) expect_eq(out[i], rows[size_t(i)], "row order is kept");
    }

    // A source that returns more than the window can hold is truncated, not
    // refused: the target verifies a prefix and the extra rows cost nothing.
    {
        const std::vector<int32_t> rows{1, 2, 3, 4, 5, 6, 7, 8, 9};
        int32_t out[3] = {};
        expect_eq(place_rows(rows, 3, out), 3, "a long proposal is cut to the slots");
        expect_eq(out[2], 3, "the cut keeps the leading rows");
    }

    // The match the policy reads. Below kConditioningSpan the round would cap
    // its window at kBlockWindow (4) and price the proposal in the wrong
    // bucket; at or above it the window is the round's own width.
    expect_eq(match_for_rows(0), 0, "no rows states no match");
    expect_eq(match_for_rows(1), kConditioningSpan, "one row still stands on the taps");
    expect_eq(match_for_rows(7), kConditioningSpan, "seven rows stand on the taps");
    expect_eq(match_for_rows(9), 9, "a longer proposal keeps its own span");
    expect(kLookupMaxRows + 1 <= 8, "the largest window is eight rows: one anchor and seven guesses");

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("herd.dflash2_lookup_mapping: all checks passed\n");
    return 0;
}
