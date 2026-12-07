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

    // Constrained combinatorial matrix across (resident, has_pool, ram_experts_mib,
    // plentiful, span_bytes): physical constraint has_pool => ram_experts_mib >= 0,
    // ordered error-prone first (placeholder 64-slot pool at --ram-experts-mib 0).
    {
        struct Case {
            const char* name;
            bool resident;
            bool has_pool;
            std::int64_t ram_experts_mib;
            bool plentiful;
            std::size_t span_bytes;
            bool want_unpooled;
            bool want_keep_policy;
            bool want_partial;
            bool want_drop_kept;
        };
        const Case cases[] = {
            // 1. Regression target: placeholder pool_ allocated under --ram-experts-mib 0.
            {"resident_placeholder_pool_0mib_tile",     true,  true,  0,    true,  kTile,         true,  true,  false, true},
            {"resident_placeholder_pool_0mib_min_tile", true,  true,  0,    true,  kAdvisorySpan, true,  true,  false, true},
            {"resident_placeholder_pool_0mib_small",    true,  true,  0,    true,  kSmall,        true,  true,  false, false},
            // 2. Minimum positive RAM pool (1 MiB) is a real pool and must NOT skip trim drops.
            {"resident_real_pool_1mib_tile",            true,  true,  1,    true,  kTile,         false, false, false, false},
            {"resident_real_pool_1024mib_tile",         true,  true,  1024, true,  kTile,         false, false, false, false},
            // 3. Negative ram_experts_mib (-1 all-mapped, -2 auto) has no pool_.
            {"resident_no_pool_neg1_tile",              true,  false, -1,   true,  kTile,         true,  true,  false, true},
            {"resident_no_pool_neg2_tile",              true,  false, -2,   true,  kTile,         true,  true,  false, true},
            // 4. Low memory headroom overrides placeholder-pool keep & partial trim.
            {"resident_placeholder_0mib_no_headroom",   true,  true,  0,    false, kTile,         true,  false, false, false},
            // 5. Partial residency combinations: never keep drops; partial_trim only when unpooled & plentiful.
            {"partial_placeholder_0mib_headroom",       false, true,  0,    true,  kTile,         true,  false, true,  false},
            {"partial_real_pool_1mib_headroom",         false, true,  1,    true,  kTile,         false, false, false, false},
            {"partial_placeholder_0mib_no_headroom",    false, true,  0,    false, kTile,         true,  false, false, false},
            {"partial_no_pool_neg1_headroom",           false, false, -1,   true,  kTile,         true,  false, true,  false},
        };
        for (const auto& c : cases) {
            const bool unpooled = effective_unpooled(c.has_pool, c.ram_experts_mib);
            const bool keep = should_keep(c.resident, unpooled, c.plentiful);
            const bool partial = partial_trim(c.resident, unpooled, c.plentiful);
            expect(unpooled, c.want_unpooled, c.name);
            expect(keep, c.want_keep_policy, c.name);
            expect(partial, c.want_partial, c.name);
            Scope scope(keep);
            expect(keep_drop(c.span_bytes), c.want_drop_kept, c.name);
        }
        // Nested multi-engine trim: outer 0 MiB placeholder pool keeps, inner 1 MiB real pool
        // or partial engine drops without clobbering outer state.
        {
            Scope outer(should_keep(true, effective_unpooled(true, 0), true));
            expect(keep_drop(kTile), true, "nested_outer_0mib_keep");
            {
                Scope inner_real(should_keep(true, effective_unpooled(true, 1), true));
                expect(keep_drop(kTile), false, "nested_inner_1mib_drop");
            }
            expect(keep_drop(kTile), true, "nested_restored_0mib_keep");
            {
                Scope inner_partial(should_keep(false, effective_unpooled(true, 0), true));
                expect(keep_drop(kTile), false, "nested_inner_partial_0mib_drop");
            }
            expect(keep_drop(kTile), true, "nested_restored_after_partial");
        }
        expect(g_trim_depth == 0 && g_keep == 0, true, "nested_0mib_cleanup");
    }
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

    // Constrained Combinatorial Testing (N=7 ordered dimensions) for decide_trim():
    // (cached_experts, total_experts, pool_off, plentiful, has_swap, has_mirror, is_split)
    // Error-prone first: dynamic minor eviction (10462/10496), exact 75% (3/4) boundary,
    // INT_MAX overflow resistance, static vs active swap/mirror/split, and fail-closed guards.
    {
        struct DecideCase {
            const char* name;
            int cached;
            int total;
            bool has_pool;
            std::int64_t ram_mib;
            bool plentiful;
            bool has_swap;
            bool has_mirror;
            bool is_split;
            TrimMode want_mode;
            bool want_drop_kept;
        };
        const DecideCase matrix[] = {
            // 1. Dynamic minor eviction (10462/10496 = 99.68% >= 75%, static flags false) -> kKeep
            {"dyn_minor_evict_10462_10496_keep",   10462,     10496,     true,  0,    true,  false, false, false, TrimMode::kKeep,    true},
            // 2. Exact 75% boundary & 1-below boundary on 10496 experts (7872/10496 == 3/4)
            {"exact_75pct_7872_10496_keep",        7872,      10496,     true,  0,    true,  false, false, false, TrimMode::kKeep,    true},
            {"below_75pct_7871_10496_partial",     7871,      10496,     true,  0,    true,  false, false, false, TrimMode::kPartial, false},
            {"exact_75pct_3_of_4_keep",            3,         4,         false, -1,   true,  false, false, false, TrimMode::kKeep,    true},
            {"below_75pct_2_of_4_partial",         2,         4,         false, -1,   true,  false, false, false, TrimMode::kPartial, false},
            // 3. 32-bit int overflow trap: 600M * 4 > INT32_MAX, exact 75% must NOT wrap negative to kPartial
            {"int32_overflow_75pct_600M_800M",     600000000, 800000000, true,  0,    true,  false, false, false, TrimMode::kKeep,    true},
            {"int32_overflow_below_599999999",     599999999, 800000000, true,  0,    true,  false, false, false, TrimMode::kPartial, false},
            // 4. Low static residency (< 75%) vs dynamic swap/mirror/split flags
            {"static_low_100_1000_partial",        100,       1000,      true,  0,    true,  false, false, false, TrimMode::kPartial, false},
            {"dyn_swap_low_100_1000_keep",         100,       1000,      true,  0,    true,  true,  false, false, TrimMode::kKeep,    true},
            {"dyn_mirror_low_100_1000_keep",       100,       1000,      true,  0,    true,  false, true,  false, TrimMode::kKeep,    true},
            {"dyn_split_low_100_1000_keep",        100,       1000,      true,  0,    true,  false, false, true,  TrimMode::kKeep,    true},
            {"dyn_all_flags_1_10496_keep",         1,         10496,     false, -1,   true,  true,  true,  true,  TrimMode::kKeep,    true},
            // 5. Full and over-full residency
            {"full_10496_10496_keep",              10496,     10496,     true,  0,    true,  false, false, false, TrimMode::kKeep,    true},
            {"over_full_10497_10496_keep",         10497,     10496,     true,  0,    true,  false, false, false, TrimMode::kKeep,    true},
            // 6. Fail-closed overrides: real RAM pool, low headroom, zero/negative experts
            {"guard_real_pool_1mib_full_native",   10496,     10496,     true,  1,    true,  true,  true,  true,  TrimMode::kNative,  false},
            {"guard_low_headroom_full_native",     10496,     10496,     true,  0,    false, false, false, false, TrimMode::kNative,  false},
            {"guard_low_headroom_swap_native",     100,       1000,      true,  0,    false, true,  false, false, TrimMode::kNative,  false},
            {"guard_zero_cached_with_swap_native", 0,         10496,     true,  0,    true,  true,  false, false, TrimMode::kNative,  false},
            {"guard_neg_cached_native",            -1,        10496,     true,  0,    true,  false, false, false, TrimMode::kNative,  false},
            {"guard_zero_total_native",            100,       0,         true,  0,    true,  false, false, false, TrimMode::kNative,  false},
            {"guard_neg_total_native",             100,       -8,        true,  0,    true,  false, false, false, TrimMode::kNative,  false},
            // 7. Non-multiple-of-4 75% rounding trap (catches integer division total*3/4 bug)
            {"non_div4_3_of_5_partial",            3,         5,         true,  0,    true,  false, false, false, TrimMode::kPartial, false},
            {"non_div4_4_of_5_keep",               4,         5,         true,  0,    true,  false, false, false, TrimMode::kKeep,    true},
            {"non_div4_7500_of_10001_partial",     7500,      10001,     true,  0,    true,  false, false, false, TrimMode::kPartial, false},
            {"non_div4_7501_of_10001_keep",        7501,      10001,     true,  0,    true,  false, false, false, TrimMode::kKeep,    true},
            {"single_expert_1_of_1_keep",          1,         1,         false, -1,   true,  false, false, false, TrimMode::kKeep,    true},
            {"two_experts_1_of_2_partial",         1,         2,         false, -1,   true,  false, false, false, TrimMode::kPartial, false},
            // 8. Missing pairwise dynamic flag combinations & effective_unpooled polarity extremes
            {"dyn_swap_mirror_low_keep",           100,       1000,      true,  0,    true,  true,  true,  false, TrimMode::kKeep,    true},
            {"dyn_swap_split_low_keep",            100,       1000,      true,  0,    true,  true,  false, true,  TrimMode::kKeep,    true},
            {"dyn_mirror_split_low_keep",          100,       1000,      true,  0,    true,  false, true,  true,  TrimMode::kKeep,    true},
            {"boundary_75pct_with_split_keep",     7872,      10496,     true,  0,    true,  false, false, true,  TrimMode::kKeep,    true},
            {"unpooled_no_pool_pos_ram_mib_keep",  10496,     10496,     false, 1024, true,  false, false, false, TrimMode::kKeep,    true},
            {"pooled_has_pool_neg1_mib_native",    10496,     10496,     true,  -1,   true,  true,  true,  true,  TrimMode::kNative,  false},
        };
        for (const auto& c : matrix) {
            const bool pool_off = effective_unpooled(c.has_pool, c.ram_mib);
            const TrimMode got = decide_trim(c.cached, c.total, pool_off, c.plentiful,
                                             c.has_swap, c.has_mirror, c.is_split);
            expect(got == c.want_mode, true, c.name);
            Scope scope(got == TrimMode::kKeep);
            expect(keep_drop(kTile), c.want_drop_kept, c.name);
            expect(keep_drop(kSmall), false, c.name);
        }
        // Nested multi-engine arbitration: outer kKeep (10462/10496) -> inner kPartial -> restore kKeep -> inner kNative
        {
            const TrimMode outer_mode = decide_trim(10462, 10496, true, true, false, false, false);
            Scope outer(outer_mode == TrimMode::kKeep);
            expect(keep_drop(kTile), true, "decide_nested_outer_keep");
            {
                const TrimMode inner_p = decide_trim(100, 1000, true, true, false, false, false);
                Scope s_p(inner_p == TrimMode::kKeep);
                expect(keep_drop(kTile), false, "decide_nested_inner_partial_drops");
            }
            expect(keep_drop(kTile), true, "decide_nested_restored_after_partial");
            {
                const TrimMode inner_n = decide_trim(10496, 10496, false, true, false, false, false);
                Scope s_n(inner_n == TrimMode::kKeep);
                expect(keep_drop(kTile), false, "decide_nested_inner_native_drops");
            }
            expect(keep_drop(kTile), true, "decide_nested_restored_after_native");
        }
        expect(g_trim_depth == 0 && g_keep == 0, true, "decide_nested_cleanup");
    }

    // Constrained Combinatorial Testing for resident_pages():
    // [cold_overflow, hot_overflow, degenerate_span, multi_cold_merge_split, zero_page_boundary]
    {
        constexpr std::size_t P = 4096;
        constexpr std::uintptr_t kMax = UINTPTR_MAX;
        struct PageCase {
            const char* name;
            std::vector<Span> hot;
            std::vector<Span> cold;
            std::size_t page;
            std::vector<Span> want;
        };
        const PageCase page_cases[] = {
            // 1. Cold span overflow fails closed (returns empty even with valid hot spans)
            {"cold_overflow_fail_closed",
             {{P, 4 * P}}, {{P, kMax}}, P, {}},
            // 2. Hot span overflow skips overflowing entry while preserving safe hot spans
            {"hot_overflow_skips_unsafe_keeps_safe",
             {{kMax - 10, kMax}, {2 * P, 5 * P}}, {{3 * P, 4 * P}}, P, {{2 * P, 3 * P}, {4 * P, 5 * P}}},
            // 3. Zero-page boundary: page 0 preserved cleanly, or masked if byte 0 is cold
            {"zero_page_clean_preserved",
             {{0, 2 * P}}, {{P, 2 * P}}, P, {{0, P}}},
            {"zero_page_first_byte_cold_masked",
             {{0, 2 * P}}, {{0, 1}}, P, {{P, 2 * P}}},
            // 4. Degenerate spans (empty & inverted) in both hot and cold ignored safely
            {"degenerate_empty_and_inverted_spans",
             {{P, P}, {3 * P, 2 * P}, {4 * P, 7 * P}}, {{5 * P, 5 * P}, {6 * P, 4 * P}, {5 * P + 1, 5 * P + 2}}, P,
             {{4 * P, 5 * P}, {6 * P, 7 * P}}},
            // 5. Unaligned adjacent/overlapping cold spans merge and carve a 1-page interior island
            {"multi_cold_merge_carves_single_page_island",
             {{P - 10, 7 * P + 10}}, {{P, 2 * P - 1}, {2 * P - 5, 3 * P}, {4 * P + 1, 6 * P}}, P,
             {{3 * P, 4 * P}, {6 * P, 7 * P}}},
        };
        for (const auto& pc : page_cases) {
            const auto got = resident_pages(pc.hot, pc.cold, pc.page);
            bool eq = (got.size() == pc.want.size());
            for (std::size_t i = 0; eq && i < got.size(); ++i)
                eq = (got[i].begin == pc.want[i].begin && got[i].end == pc.want[i].end);
            expect(eq, true, pc.name);
        }
    }

    if (g_fail != 0) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("resident-trim policy: all cases pass\n");
    return 0;
}
