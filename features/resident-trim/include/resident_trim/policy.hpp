// Whether one advisory drop belongs to the resident-expert case this module keeps.
//
// Kept out of the module source so that the test builds the same decision the seam
// makes, instead of a second copy of it.  A drop is kept only when three separate
// things hold: it happens inside Engine::trim() on this thread, the engine is fully
// resident and not pooled (a pool's trim hands back the pages of experts that are not
// resident, and the RAM budget needs them), and the host or the cgroup has memory to
// spare.

#ifndef HERD_RESIDENT_TRIM_POLICY_HPP
#define HERD_RESIDENT_TRIM_POLICY_HPP

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <vector>

namespace herd::resident_trim {

// A tile of one expert: gate, up and down are each megabytes; anything smaller is a
// bookkeeping page the module has no business holding.
inline constexpr std::size_t kAdvisorySpan = 64u << 10;

// The host may keep ~11.7 GiB of expert pages.  Below this the upstream drop is what
// keeps the machine alive, so the module steps aside rather than trade a stall for an
// out-of-memory kill.
inline constexpr std::size_t kPlentifulKb = 8ull << 20;   // 8 GiB

// Depth of Engine::trim() on this thread, and whether the trim entered now keeps.
inline thread_local int g_trim_depth = 0;
inline thread_local int g_keep = 0;

// Whether a trim() entered now may keep the advisory drops of its resident experts.
inline bool should_keep(bool resident, bool pool_off, bool plentiful) {
    return resident && pool_off && plentiful;
}

// Upstream Engine allocates a 64-slot placeholder pool_ even when --ram-experts-mib 0
// leaves a 0 MiB RAM pool budget. Treat either null pool_ or an explicit 0 MiB budget
// as unpooled so resident experts keep their host pages instead of hitting MADV_DONTNEED.
inline bool effective_unpooled(bool has_pool, std::int64_t ram_experts_mib) {
    return !has_pool || ram_experts_mib == 0;
}

// One trim() on this thread.  Each nesting level decides for the engine it runs on and
// restores the level outside it: the engines of a split run are separate engines, and
// one of them being fully resident says nothing about the next.
struct Scope {
    int prev;
    explicit Scope(bool keep) : prev(g_keep) {
        ++g_trim_depth;
        g_keep = keep ? 1 : 0;
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() {
        --g_trim_depth;
        g_keep = prev;
    }
};

// Only full pages within an individually known GPU-resident span qualify.
// Explicitly subtract pages touched by any CPU span, including shared boundaries.
struct Span { std::uintptr_t begin, end; };
inline bool partial_trim(bool all_cached, bool pool_off, bool plentiful) {
    return !all_cached && pool_off && plentiful;
}

enum class TrimMode { kNative, kKeep, kPartial };

// Arbitration for Engine::trim():
// - Native when pooled, below the 8 GiB headroom floor, or without cached experts.
// - Keep when all experts are cached, when swap/mirror/split is active (e.g. dynamic
//   KV eviction from full residency such as 10462/10496), or when >= 75% of experts are
//   GPU-resident, avoiding ~20k MADV_DONTNEED calls and the resulting KFD stall.
// - Partial only for static low-residency configurations (< 75%, no swap/mirror/split).
inline TrimMode decide_trim(int cached_experts, int total_experts, bool pool_off, bool plentiful,
                            bool has_swap, bool has_mirror, bool is_split) {
    if (!pool_off || !plentiful || cached_experts <= 0 || total_experts <= 0)
        return TrimMode::kNative;
    if (cached_experts >= total_experts)
        return TrimMode::kKeep;
    const bool static_partial = !has_swap && !has_mirror && !is_split;
    if (!static_partial ||
        static_cast<std::int64_t>(cached_experts) * 4 >= static_cast<std::int64_t>(total_experts) * 3)
        return TrimMode::kKeep;
    return TrimMode::kPartial;
}
inline std::vector<Span> resident_pages(const std::vector<Span>& hot,
                                        const std::vector<Span>& cold, std::size_t page) {
    std::vector<Span> blocked, eligible, out;
    blocked.reserve(cold.size());
    eligible.reserve(hot.size());
    for (const auto& s : cold) {
        if (s.end <= s.begin) continue;
        const auto begin = s.begin - s.begin % page;
        const auto rem = s.end % page;
        if (rem && s.end > UINTPTR_MAX - (page - rem)) return {};
        blocked.push_back({begin, s.end + (rem ? page - rem : 0)});
    }
    for (const auto& s : hot) {
        if (s.end <= s.begin) continue;
        const auto rem = s.begin % page;
        if (rem && s.begin > UINTPTR_MAX - (page - rem)) continue;
        const auto begin = s.begin + (rem ? page - rem : 0);
        const auto end = s.end - s.end % page;
        if (begin < end) eligible.push_back({begin, end});
    }
    const auto merge = [](std::vector<Span>& spans) {
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.begin < b.begin; });
        std::size_t kept = 0;
        for (const auto s : spans) {
            if (kept && s.begin <= spans[kept - 1].end)
                spans[kept - 1].end = std::max(spans[kept - 1].end, s.end);
            else spans[kept++] = s;
        }
        spans.resize(kept);
    };
    merge(blocked);
    merge(eligible);
    std::size_t i = 0;
    for (const auto s : eligible) {
        auto at = s.begin;
        while (i < blocked.size() && blocked[i].begin < s.end) {
            const auto b = blocked[i];
            if (b.begin > at) out.push_back({at, b.begin});
            at = std::max(at, b.end);
            if (at >= s.end) break;
            ++i;
        }
        if (at < s.end) out.push_back({at, s.end});
    }
    return out;
}

// The decision for one drop_pages() call made while inside trim().
inline bool keep_drop(std::size_t span) {
    return g_trim_depth > 0 && g_keep > 0 && span >= kAdvisorySpan;
}

}  // namespace herd::resident_trim

#endif
