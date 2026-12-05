#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace herd::batch_copy {

constexpr int max_drafts = 7;  // Engine's eight-token window includes the known anchor.
constexpr int max_slots = 16;

// Suffix proposals retain conditional tokens beyond the rows verified in a round.
struct Proposal {
    std::array<int32_t, max_drafts> ids{};
    int begin = 0, end = 0;

    bool pending() const { return begin < end; }
    int32_t front() const { return ids[begin]; }
    void clear() { begin = end = 0; }
    bool check(int32_t picked) {
        if (front() != picked) {
            clear();
            return false;
        }
        ++begin;
        return true;
    }
};

// Apply verified row picks in order. emit returns false on EOS, cancellation,
// or the output limit; such a token is emitted but never retained as a draft.
// The return value is the number of draft rows to keep after the anchor.
template <class Pick, class Emit, class Commit>
int accept_chain(Proposal& proposal, int offered, Pick pick, Emit emit, Commit commit) {
    int accepted = 0;
    for (int j = 0; j <= offered; ++j) {
        const int32_t token = pick(j);
        const bool live = emit(token);
        if (j == offered) {
            if (live && proposal.pending()) proposal.check(token);
            if (!live) proposal.clear();
            break;
        }
        if (!proposal.check(token) || !live) {
            proposal.clear();
            break;
        }
        commit(token);
        ++accepted;
    }
    return accepted;
}

constexpr int draft_output_room(long long remaining, int wanted) {
    // The last pick is emitted, but is not a committed draft row.
    return remaining > 1 ? int(std::min<long long>(remaining - 1, wanted)) : 0;
}

// The anchor and guess must fit the slot's own context and attention room.
// A pair starting at the last row in a room otherwise changes the anchor's
// reduction geometry relative to an ordinary (unpaired) round.
constexpr bool pair_fits(std::size_t next, std::size_t context) {
    if (next >= context || context - next < 2) return false;
    const auto after_anchor = next + 1;
    return after_anchor < 1024 || (after_anchor & (after_anchor - 1)) != 0;
}

constexpr int draft_room(std::size_t next, std::size_t context, int available) {
    for (int j = 0; j < available; ++j)
        if (!pair_fits(next + j, context)) return j;
    return available;
}

constexpr bool multi_draft_enabled(int batch, bool hachi_v2, bool hachi_active,
                                   bool leap_v2, bool leap_active) {
    return batch >= 2 && hachi_v2 && hachi_active && leap_v2 && leap_active;
}
constexpr int draft_row_capacity(int batch, int rows, int step_rows, int gpu_rows, bool multi) {
    return std::min({multi ? std::min(16, batch + 8) : 2 * batch, rows, step_rows, gpu_rows});
}

// Native speculative models and SVE1's negative image row IDs cannot enter
// the copy verifier, which only owns text tokens and its own scratch state.
constexpr bool compatible_model(bool native_draft_model) { return !native_draft_model; }
inline bool text_only(const int32_t* ids, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) if (ids[i] < 0) return false;
    return true;
}

inline int width(int lookup, int window) { return std::clamp(std::min(lookup, window - 1), 0, max_drafts); }

// Distribute rows to the smallest progress score. Adding a tentative draft
// advances that slot's score by one; ties follow cohort order.
inline void allocate_drafts(const int* available, const long long* progress, int slots,
                            int budget, int per_slot, int* assigned) {
    std::fill_n(assigned, slots, 0);
    while (budget-- > 0) {
        int best = -1;
        for (int i = 0; i < slots; ++i) {
            if (assigned[i] >= std::min(available[i], per_slot)) continue;
            if (best < 0 || progress[i] + assigned[i] < progress[best] + assigned[best]) best = i;
        }
        if (best < 0) break;
        ++assigned[best];
    }
}

// Bucket only real proposal rows. Leave single-slot drain and the legacy k=1
// verifier unbucketed so that sparse offers still make progress there.
constexpr int draft_bucket(int count) {
    return count >= 8 ? 8 : count >= 6 ? 6 : count >= 3 ? 3 : 0;
}

inline void schedule_cohort_drafts(int* available, const long long* produced,
                                   const long long* remaining, int slots, int room,
                                   bool multi, bool graphs, int* assigned, bool draining = false) {
    int budget = std::min(room, 8);
    if (!multi || slots <= 1 || budget <= 0) {
        allocate_drafts(available, produced, slots, budget, multi ? 3 : 1, assigned);
        return;
    }

    const auto furthest = *std::max_element(remaining, remaining + slots);
    // Compare distance to each request's own limit, not absolute output length.
    if (!graphs) {
        for (int i = 0; i < slots; ++i)
            if (furthest <= 512 && furthest - remaining[i] >= 48)
                available[i] = std::min(available[i], 1);
        allocate_drafts(available, produced, slots, budget, 3, assigned);
        return;
    }

    constexpr int finish_window = 192;
    constexpr int short_request_limit = 256;
    constexpr int compression_window = 128;
    // Without explicit occupancy information, preserve the full-cohort policy.
    bool compress = draining && furthest <= compression_window;
    // Keep the existing pacing of short requests, including mixed cohorts.
    for (int i = 0; compress && i < slots; ++i)
        compress = produced[i] + remaining[i] > short_request_limit;

    const long long lead_limit = compress ? std::max(24LL, furthest / 3) : 56;
    long long finish_progress[max_slots];
    int paced[max_slots];
    int raw_count = 0, paced_count = 0;
    for (int i = 0; i < slots; ++i) {
        const int offered = std::min(available[i], 3);
        if (compress) finish_progress[i] = -remaining[i];
        paced[i] = furthest <= finish_window && furthest - remaining[i] >= lead_limit ? 0 : offered;
        raw_count += offered;
        paced_count += paced[i];
    }
    const auto* progress = compress ? finish_progress : produced;
    const int bucket = draft_bucket(std::min(budget, paced_count));
    // A long-tail bucket containing only leader rows cannot help the laggard.
    // Otherwise rescue the smallest viable bucket rather than stranding the
    // laggard's one or two proposals below the graph's minimum width.
    if (!bucket && (!compress || paced_count) && draft_bucket(std::min(budget, raw_count)))
        allocate_drafts(available, progress, slots, 3, 3, assigned);
    else
        allocate_drafts(paced, progress, slots, bucket, 3, assigned);
}

}  // namespace herd::batch_copy
