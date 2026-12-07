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

    expect(partial_trim(false, true, true), true, "partial unpooled with headroom");
    expect(partial_trim(true, true, true), false, "full keeps existing policy");
    expect(partial_trim(false, false, true), false, "partial pooled excluded");
    expect(partial_trim(false, true, false), false, "partial without headroom excluded");
    {
        const auto pages = resident_pages({{100, 4 * 4096 + 30}, {8 * 4096, 10 * 4096}},
                                          {{2 * 4096 - 1, 2 * 4096 + 1},
                                           {9 * 4096, 9 * 4096 + 1}}, 4096);
        expect(pages.size() == 2, true, "only two safe spans");
        if (pages.size() == 2) {
            expect(pages[0].begin == 3 * 4096 && pages[0].end == 4 * 4096, true,
                   "unaligned cold span protects both adjacent pages");
            expect(pages[1].begin == 8 * 4096 && pages[1].end == 9 * 4096, true,
                   "one cold byte protects its entire page");
        }
        expect(resident_pages({{1, 4095}}, {}, 4096).empty(), true, "incomplete hot page excluded");
        const auto overlap = resident_pages({{5 * 4096, 9 * 4096}, {4096, 6 * 4096}, {4096, 2 * 4096}},
                                            {{4 * 4096 + 1, 6 * 4096 + 1}, {2 * 4096, 5 * 4096}}, 4096);
        expect(overlap.size() == 2 && overlap[0].begin == 4096 && overlap[0].end == 2 * 4096 &&
               overlap[1].begin == 7 * 4096 && overlap[1].end == 9 * 4096, true,
               "aliased resident pages are advised once, excluding intersecting CPU pages");
        const auto across = resident_pages({{4096, 3 * 4096}, {4 * 4096, 6 * 4096}},
                                           {{2 * 4096, 5 * 4096}}, 4096);
        expect(across.size() == 2 && across[0].end == 2 * 4096 && across[1].begin == 5 * 4096, true,
               "a CPU span can block two disjoint resident ranges");
    }

    if (g_fail != 0) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("resident-trim policy: all cases pass\n");
    return 0;
}
