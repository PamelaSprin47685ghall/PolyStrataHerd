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
inline std::vector<Span> resident_pages(const std::vector<Span>& hot,
                                        const std::vector<Span>& cold, std::size_t page) {
    std::vector<Span> blocked, out;
    for (const auto& s : cold) {
        if (s.end <= s.begin) continue;
        const auto begin = s.begin - s.begin % page;
        const auto rem = s.end % page;
        if (rem && s.end > UINTPTR_MAX - (page - rem)) return {};
        blocked.push_back({begin, s.end + (rem ? page - rem : 0)});
    }
    std::sort(blocked.begin(), blocked.end(), [](const Span& a, const Span& b) { return a.begin < b.begin; });
    for (const auto& s : hot) {
        if (s.end <= s.begin) continue;
        const auto rem = s.begin % page;
        if (rem && s.begin > UINTPTR_MAX - (page - rem)) continue;
        auto at = s.begin + (rem ? page - rem : 0);
        const auto end = s.end - s.end % page;
        for (const auto& b : blocked) {
            if (b.end <= at) continue;
            if (b.begin >= end) break;
            if (b.begin > at) out.push_back({at, b.begin});
            at = std::max(at, b.end);
            if (at >= end) break;
        }
        if (at < end) out.push_back({at, end});
    }
    return out;
}

// The decision for one drop_pages() call made while inside trim().
inline bool keep_drop(std::size_t span) {
    return g_trim_depth > 0 && g_keep > 0 && span >= kAdvisorySpan;
}

}  // namespace herd::resident_trim

#endif
