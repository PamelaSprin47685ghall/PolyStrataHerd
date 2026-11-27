// Host-only: the committed row store and the view it hands the drafter.
//
// A wrong view here is invisible downstream - the drafter strides by the target's
// own geometry, so a gap reads as a shorter history and a duplicate reads as a
// valid one. That is why every rule is asserted here rather than trusted.
#include <dflash2/committed_rows.hpp>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace herd::dflash2;

namespace {

int failures = 0;

void check(bool ok, char const* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

constexpr size_t kRow = size_t(kTapLayers) * size_t(kTapWidth);

// Rows whose value encodes both their position and their tap, so a copy that
// transposes or shifts is caught by the numbers instead of by a shape check.
std::vector<float> make_rows(const std::vector<int64_t>& positions) {
    std::vector<float> out(positions.size() * kRow);
    for (size_t r = 0; r < positions.size(); ++r)
        for (int tap = 0; tap < kTapLayers; ++tap)
            for (int h = 0; h < kTapWidth; ++h)
                out[r * kRow + size_t(tap) * kTapWidth + size_t(h)] =
                    float(positions[r]) + float(tap) * 0.001f + float(h) * 1e-7f;
    return out;
}

std::vector<TapTag> make_tags(const std::vector<int64_t>& positions, uint64_t epoch) {
    std::vector<TapTag> tags;
    for (int64_t p : positions) tags.push_back(TapTag{p, epoch});
    return tags;
}

void adopt(CommittedRows& store, const std::vector<int64_t>& positions, uint64_t epoch) {
    const std::vector<float> rows = make_rows(positions);
    const std::vector<TapTag> tags = make_tags(positions, epoch);
    store.adopt(rows.data(), tags.data(), int(positions.size()), epoch);
}

bool feature_is(const PrefixContext& c, int row, int tap, int h, float expected) {
    if (!c.features || row >= c.rows) return false;
    const size_t index = size_t(row) * size_t(c.taps) * size_t(c.hidden) +
                         size_t(tap) * size_t(c.hidden) + size_t(h);
    return c.features[index] == expected;
}

}  // namespace

int main() {
    // --- an empty store declares the geometry but offers no rows ---
    {
        CommittedRows store;
        const PrefixContext c = store.view(10);
        check(c.rows == 0, "an empty store offers no rows");
        check(c.features == nullptr, "an empty store hands out no pointer");
        check(c.taps == kTapLayers && c.hidden == kTapWidth,
              "an empty store still declares the target geometry");
    }

    // --- the view is the run ending at position-1, in ring order ---
    {
        CommittedRows store;
        adopt(store, {5, 6, 7}, 1);
        const PrefixContext c = store.view(8);
        check(c.rows == 3, "a contiguous run ending at position-1 is offered whole");
        check(c.positions[0] == 5 && c.positions[1] == 6 && c.positions[2] == 7,
              "the positions are the stored ones, oldest first");
        // Row 2 is position 7, tap 3, hidden 11.
        check(feature_is(c, 2, 3, 11, 7.0f + 3 * 0.001f + 11 * 1e-7f),
              "the row is copied tap-major, matching the ring layout");
    }

    // --- a block whose immediate history is absent gets nothing ---
    {
        CommittedRows store;
        adopt(store, {5, 6, 9}, 1);
        // A gap does not invalidate history: the view is the run ending at
        // position-1, so the gap merely shortens it to the row at 9. Discarding
        // the whole store on a gap would throw away the rows the block may
        // still attend to.
        const PrefixContext c = store.view(10);
        check(c.rows == 1, "a gap shortens the view to the run ending at position-1");
        check(c.positions[0] == 9, "the shortened view still ends at position-1");
        check(store.view(8).rows == 0, "an anchor with no row at position-1 refuses the view");
    }

    // --- a gap in the middle keeps only the contiguous suffix ---
    {
        CommittedRows store;
        adopt(store, {1, 2, 5, 6, 7}, 1);
        const PrefixContext c = store.view(8);
        check(c.rows == 3, "only the contiguous suffix ending at position-1 is offered");
        check(c.positions[0] == 5, "the suffix starts after the gap");
    }

    // --- a redundant or out-of-order copy is refused before anything changes ---
    {
        CommittedRows store;
        adopt(store, {5, 6}, 1);
        const int before = store.rows();
        const std::vector<float> rows = make_rows({6});
        const std::vector<TapTag> dup = make_tags({6}, 1);
        bool threw = false;
        try {
            store.adopt(rows.data(), dup.data(), 1, 1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "storing one position twice is refused");
        check(store.rows() == before, "a refused copy leaves the store unchanged");
    }
    {
        CommittedRows store;
        adopt(store, {5}, 1);
        check(store.newest() == 5, "the store tracks its newest position");
        const std::vector<float> later = make_rows({7, 6});
        const std::vector<TapTag> bad = make_tags({7, 6}, 1);
        bool threw = false;
        try {
            store.adopt(later.data(), bad.data(), 2, 1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "positions that do not strictly increase are refused");
        check(store.rows() == 1, "a refused out-of-order copy wrote nothing");
    }

    // --- a copy must follow the stored history, not merely be sorted ---
    {
        CommittedRows store;
        adopt(store, {5, 6}, 1);
        const std::vector<float> older = make_rows({4});
        const std::vector<TapTag> tags = make_tags({4}, 1);
        bool threw = false;
        try {
            store.adopt(older.data(), tags.data(), 1, 1);
        } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()).find("follow the stored history") != std::string::npos;
        }
        // Sorted-on-its-own is not enough: appending an older row leaves tags_
        // unsorted, and every question this store answers - newest(), view(),
        // truncate_from() - walks it oldest-first.
        check(threw, "a copy that starts before the newest stored position is refused");
        check(store.newest() == 6 && store.rows() == 2, "the refused copy left the history intact");
    }

    // --- the capacity bounds the store, not one copy ---
    {
        CommittedRows store(4);
        adopt(store, {1, 2}, 1);
        adopt(store, {3, 4}, 1);
        check(store.rows() == 4, "two half-full copies fit the capacity");
        const std::vector<float> more = make_rows({5});
        const std::vector<TapTag> tags = make_tags({5}, 1);
        bool threw = false;
        try {
            store.adopt(more.data(), tags.data(), 1, 1);
        } catch (const std::length_error&) {
            threw = true;
        }
        // A per-call check would accept this and hold twice the memory the
        // capacity declares, which is the shape that only shows up as swap.
        check(threw, "a copy past the total capacity is refused");
        check(store.rows() == 4, "the refused copy wrote nothing");
    }

    // --- a reused ring must be dropped, not mixed into the stored history ---
    {
        CommittedRows store;
        adopt(store, {5}, 5);
        check(store.epoch() == 5, "the store reports the generation it holds");
        const std::vector<float> rows = make_rows({6});
        const std::vector<TapTag> current = make_tags({6}, 6);
        bool threw = false;
        try {
            store.adopt(rows.data(), current.data(), 1, 6);
        } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()).find("ring generation") != std::string::npos;
        }
        check(threw, "a copy from another ring generation is refused");
        check(store.rows() == 1 && store.epoch() == 5, "the refused copy left the generation alone");

        // The documented way through: drop the stale rows, then the new
        // generation starts clean.
        store.truncate_from(0);
        check(store.rows() == 0 && store.epoch() == 0, "an emptied store reports no generation");
        adopt(store, {6}, 6);
        check(store.rows() == 1 && store.epoch() == 6, "a fresh generation stores normally");
    }

    // --- the constructor refuses a geometry nobody could read ---
    for (int capacity : {0, -1}) {
        bool threw = false;
        try {
            CommittedRows store(capacity);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "a capacity below one row is refused rather than replaced by a default");
    }
    {
        bool threw = false;
        try {
            CommittedRows store(4, -1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "a negative view limit is refused");
    }
    {
        bool threw = false;
        try {
            CommittedRows store(4, 5);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "a view limit above the capacity is refused rather than clamped");
    }

    // --- an epoch from a reused ring is refused, not trusted ---
    {
        CommittedRows store;
        adopt(store, {5}, 7);
        const std::vector<float> rows = make_rows({6});
        const std::vector<TapTag> stale = make_tags({6}, 3);
        bool threw = false;
        try {
            store.adopt(rows.data(), stale.data(), 1, 7);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "a stale epoch is refused");
        check(store.rows() == 1, "the stale copy wrote nothing");
    }

    // --- the view limit bounds one view, and the store still holds more ---
    {
        CommittedRows store(6, 4);
        adopt(store, {1, 2, 3, 4, 5, 6}, 1);
        const PrefixContext c = store.view(7);
        check(c.rows == 4, "a view is capped by its limit");
        check(c.positions[0] == 3 && c.positions[3] == 6,
              "the cap keeps the newest rows, which are the ones the block attends to");
        check(store.rows() == 6, "the rows past the limit stay stored for a later block");
        check(store.view_limit() == 4 && store.capacity() == 6,
              "the store reports both numbers it was given");
    }

    // --- a kept window of zero rows is a no-op, not an error ---
    {
        CommittedRows store;
        adopt(store, {}, 1);
        check(store.empty(), "adopting nothing stores nothing");
        adopt(store, {3}, 1);
        store.adopt(nullptr, nullptr, 0, 1);
        check(store.rows() == 1, "a zero-row copy leaves the store alone");
    }

    // --- rollback shrinks history explicitly ---
    {
        CommittedRows store;
        adopt(store, {1, 2, 3, 4}, 1);
        store.truncate_from(3);
        check(store.rows() == 2 && store.newest() == 2, "truncate_from drops the rolled-back tail");
        check(store.view(3).rows == 2, "the view after a rollback ends at the new newest");
        check(store.view(5).rows == 0, "a position the rollback removed is not offered");
    }

    // --- forgetting old rows keeps the contiguous suffix intact ---
    {
        CommittedRows store;
        adopt(store, {1, 2, 3, 4, 5}, 1);
        store.forget_before(3);
        check(store.rows() == 3 && store.oldest() == 3, "forget_before drops only older rows");
        const PrefixContext c = store.view(6);
        check(c.rows == 3, "the surviving rows are still contiguous");
        check(c.positions[0] == 3, "the surviving suffix starts at the cutoff");
    }

    // A full history rolls only after the new window has been validated.
    {
        CommittedRows store(4, 2);
        adopt(store, {1, 2, 3, 4}, 7);
        const auto rows = make_rows({5, 6});
        auto tags = make_tags({5, 6}, 7);
        tags[1].epoch = 8;
        bool threw = false;
        try { store.adopt(rows.data(), tags.data(), 2, 7, true); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw && store.oldest() == 1 && store.newest() == 4,
              "a rejected rolling append keeps all old history");
        tags[1].epoch = 7;
        store.adopt(rows.data(), tags.data(), 2, 7, true);
        const PrefixContext c = store.view(7);
        check(store.rows() == 4 && c.rows == 2 && c.positions[0] == 5 && c.positions[1] == 6,
              "rolling keeps the newest contiguous history");
        check(feature_is(c, 0, 0, 0, 5.0f) && feature_is(c, 1, 0, 0, 6.0f),
              "rolling preserves feature rows");
    }

    // A large incoming prefill may occupy more than the spare capacity. Its
    // newest suffix must still be available to the next proposal.
    {
        CommittedRows store(4, 3);
        adopt(store, {1, 2, 3, 4}, 7);
        const auto rows = make_rows({5, 6, 7});
        const auto tags = make_tags({5, 6, 7}, 7);
        store.adopt(rows.data(), tags.data(), 3, 7, true);
        const PrefixContext c = store.view(8);
        check(store.rows() == 4 && store.oldest() == 4 && c.rows == 3,
              "large rolling prefill retains the newest history");
        check(c.positions[0] == 5 && c.positions[2] == 7 &&
                  feature_is(c, 0, 0, 0, 5.0f) && feature_is(c, 2, 0, 0, 7.0f),
              "large rolling prefill exposes its correct feature rows");
    }

    if (failures != 0) {
        std::fprintf(stderr, "herd.dflash2_committed_rows: %d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("herd.dflash2_committed_rows: all checks passed\n");
    return EXIT_SUCCESS;
}
