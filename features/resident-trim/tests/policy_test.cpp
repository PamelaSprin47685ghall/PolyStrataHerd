// The decision the resident-trim seam makes, driven through the same header the seam
// includes: a drop is kept only inside trim(), only when this engine is fully resident
// and not pooled, only with memory to spare, and only for a whole expert tile.  Nothing
// here runs a GPU; the engine's residency, its pool and the machine's headroom are
// inputs.

#include <resident_trim/policy.hpp>

#include <cstddef>
#include <cstdio>

namespace {

using namespace herd::resident_trim;

int g_fail = 0;

void expect(bool got, bool want, const char* what) {
    if (got != want) {
        std::printf("FAIL %s: got %d want %d\n", what, (int) got, (int) want);
        ++g_fail;
    }
}

constexpr std::size_t kTile = 3u << 20;   // an expert's down tensor
constexpr std::size_t kSmall = kAdvisorySpan - 1;

}  // namespace

int main() {
    // Outside trim() nothing is kept, whatever the engine or the headroom.
    g_trim_depth = 0;
    g_keep = 0;
    expect(keep_drop(kTile), false, "no trim, big span");

    // The three inputs are independent: each one alone refuses the drop.
    expect(should_keep(true, true, true), true, "resident, unpooled, headroom");
    expect(should_keep(false, true, true), false, "partial residency is never kept");
    expect(should_keep(true, false, true), false, "a pooled engine is never kept");
    expect(should_keep(true, true, false), false, "no headroom is never kept");

    {
        Scope s(should_keep(true, true, true));
        expect(keep_drop(kTile), true, "resident tile inside trim");
        expect(keep_drop(kAdvisorySpan), true, "exactly a tile is kept");
        expect(keep_drop(kSmall), false, "a page run below a tile is not");
        {
            // A nested trim (next_->trim()) is another engine: it decides for itself
            // and must not inherit this one's answer.
            Scope inner(should_keep(false, true, true));
            expect(keep_drop(kTile), false, "nested partial engine keeps nothing");
        }
        expect(keep_drop(kTile), true, "the inner scope restored the outer decision");
        {
            Scope inner(should_keep(true, false, true));
            expect(keep_drop(kTile), false, "nested pooled engine keeps nothing");
        }
        expect(keep_drop(kTile), true, "restored again after the pooled nesting");
    }
    expect(keep_drop(kTile), false, "after the outermost trim nothing is kept");
    expect(g_trim_depth == 0, true, "the depth returns to zero");
    expect(g_keep == 0, true, "the keep flag returns to zero");

    {
        // Partial residency: the drops run, exactly as upstream.
        Scope s(should_keep(false, true, true));
        expect(keep_drop(kTile), false, "partial residency keeps nothing");
    }
    {
        // Memory pressure: the drops run, exactly as upstream.
        Scope s(should_keep(true, true, false));
        expect(keep_drop(kTile), false, "no headroom keeps nothing");
    }

    if (g_fail != 0) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("resident-trim policy: all cases pass\n");
    return 0;
}
