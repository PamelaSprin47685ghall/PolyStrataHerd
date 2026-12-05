#include "../src/policy.hpp"

#include <cstdlib>
#include <vector>

using namespace herd::batch_copy;

namespace {
void require(bool ok) { if (!ok) std::abort(); }

void preserve_full_cohort_bonus() {
    // All four requests are still active. The only proposal belongs to the
    // leading slot, but it matches the verifier and yields three bonus tokens.
    int available[] = {3, 0, 0, 0}, assigned[4];
    const long long produced[] = {442, 392, 392, 392};
    const long long remaining[] = {70, 120, 120, 120};
    schedule_cohort_drafts(available, produced, remaining, 4, 8, true, true, assigned);

    Proposal proposal{{11, 12, 13}, 0, 3};
    std::vector<int32_t> emitted, committed;
    const int kept = accept_chain(proposal, assigned[0], [](int j) { return 11 + j; },
        [&](int32_t token) { emitted.push_back(token); return true; },
        [&](int32_t token) { committed.push_back(token); });
    require(kept == 3 && emitted == std::vector<int32_t>{11, 12, 13, 14} &&
            committed == std::vector<int32_t>{11, 12, 13});
}

void replay_k092_drain() {
    // K-092 trace excerpts: first changed round in each drain. The leading
    // proposal was rejected; the other slots had no real proposals. Medians
    // are same-run stderr round intervals, in microseconds (simulation only).
    struct Sample {
        std::array<long long, 3> left;
        int slots, capacity, anchors_us, leader_only_us;
    };
    for (const Sample s : {Sample{{67, 120, 0}, 2, 10, 12045, 15247},
                           Sample{{67, 126, 0}, 2, 14, 12063, 15363},
                           Sample{{67, 128, 27}, 3, 16, 13444, 16567}}) {
        long long emitted[3];
        int available[] = {3, 0, 0}, assigned[3];
        for (int i = 0; i < s.slots; ++i) emitted[i] = 512 - s.left[i];
        schedule_cohort_drafts(available, emitted, s.left.data(), s.slots,
                               s.capacity - s.slots, true, true, assigned, true);
        int proposed_us = s.anchors_us;
        for (int i = 0; i < s.slots; ++i) {
            // Replaying the rejected prefix advances each slot by exactly one
            // token with either schedule. Charge the trace shape actually used.
            require(assigned[i] >= 0 && assigned[i] <= available[i]);
            Proposal proposal{{42, 43, 44}, 0, available[i]};
            int tokens = 0;
            const int kept = accept_chain(proposal, assigned[i], [](int) { return 11; },
                [&](int32_t) { ++tokens; return true; }, [](int32_t) { std::abort(); });
            require(tokens == 1 && kept == 0);
            if (assigned[i]) proposed_us = s.leader_only_us;
        }
        require(proposed_us < s.leader_only_us);
    }
}
}

int main() {
    preserve_full_cohort_bonus();
    replay_k092_drain();
    require(compatible_model(false) && !compatible_model(true));
    const int32_t text[] = {1, 0, 7}, image[] = {1, -1, 7};
    require(text_only(text, 3) && !text_only(image, 3) && text_only(nullptr, 0));
    require(width(3, 8) == 3 && width(3, 2) == 1 && width(0, 8) == 0 && width(3, 1) == 0);
    require(draft_row_capacity(2, 8, 16, 16, true) == 8 &&
            draft_row_capacity(2, 16, 6, 16, true) == 6 &&
            draft_row_capacity(2, 16, 16, 6, false) == 4);
    require(multi_draft_enabled(2, true, true, true, true));
    require(!multi_draft_enabled(1, true, true, true, true));
    require(!multi_draft_enabled(2, false, true, true, true));
    require(!multi_draft_enabled(2, true, false, true, true));
    require(!multi_draft_enabled(2, true, true, false, true));
    require(!multi_draft_enabled(2, true, true, true, false));
    Proposal a{{11, 12, 13}, 0, 3}, b{{21, 22, 23}, 0, 3}, c{{31}, 0, 1};
    require(a.check(11) && a.check(12) && a.pending() && a.front() == 13);
    require(b.check(21) && !b.check(99) && !b.pending());
    require(!c.check(99) && !c.pending());
    require(a.check(13) && !a.pending());

    // Different slots in one round can straddle the trained YaRN range.
    // The slot just short of the room edge can pair; another slot's boundary
    // must not suppress or widen it. The serving limit is independently hard.
    constexpr std::size_t trained = 262144, served = 524288;
    require(pair_fits(trained - 2, served));
    require(!pair_fits(trained - 1, served));
    require(pair_fits(trained, served) && !pair_fits(trained, trained));
    require(pair_fits(served - 2, served));
    require(!pair_fits(served - 1, served) && !pair_fits(served, served));
    require(draft_room(1021, served, 3) == 2 && draft_room(1022, served, 3) == 1 &&
            draft_room(1023, served, 3) == 0 && draft_room(1024, served, 3) == 3 &&
            draft_room(served - 2, served, 3) == 1);

    const int available[] = {3, 3, 3, 0};
    const long long produced[] = {10, 4, 4, 0};
    int assigned[4];
    allocate_drafts(available, produced, 4, 5, 3, assigned);
    require(assigned[0] == 0 && assigned[1] == 3 && assigned[2] == 2 && assigned[3] == 0);
    allocate_drafts(available, produced, 4, 2, 1, assigned);
    require(assigned[0] == 0 && assigned[1] == 1 && assigned[2] == 1 && assigned[3] == 0);
    allocate_drafts(available, produced, 4, 20, 1, assigned);
    require(assigned[0] == 1 && assigned[1] == 1 && assigned[2] == 1 && assigned[3] == 0);

    // A long C4 request can offer from all four slots in the same round.
    // Keep k=3 possible without exceeding the native GPU route scratch.
    constexpr int offers[] = {3, 3, 3, 3};
    constexpr long long lag[] = {0, 3, 6, 9};
    const int c4 = draft_row_capacity(4, 1024, 31, 10, true);
    allocate_drafts(offers, lag, 4, c4 - 4, 3, assigned);
    require(assigned[0] == 3 && assigned[1] == 3 && assigned[2] == 0 && assigned[3] == 0);
    require(draft_row_capacity(6, 1024, 31, 14, true) == 14 &&
            draft_row_capacity(8, 1024, 31, 18, true) == 16);

    // Saturated eight-slot cohorts keep the same eight-record / 16-row cap.
    const int full[] = {3, 3, 3, 3, 3, 3, 3, 3};
    const long long skew[] = {20, 20, 20, 20, 20, 20, 0, 0};
    int allocated[8];
    allocate_drafts(full, skew, 8, 8, 3, allocated);
    require(allocated[0] == 1 && allocated[1] == 1 && allocated[2] == 0 && allocated[3] == 0 &&
            allocated[4] == 0 && allocated[5] == 0 && allocated[6] == 3 && allocated[7] == 3);

    // Exercise the production scheduler with real per-slot proposal limits.
    // Never round up, including when a short slot or route scratch lowers D.
    constexpr int nominal_caps[] = {12, 14, 16};
    for (int n : {4, 6, 8}) {
        const int cap = nominal_caps[(n - 4) / 2];
        const int capacity = draft_row_capacity(n, 1024, 31, 32, true);
        for (int d = 0; d <= 9; ++d) {
            int available[8]{};
            long long produced[8]{}, remaining[8];
            for (int i = 0; i < n; ++i) {
                available[i] = std::clamp(d - 3 * i, 0, 3);
                remaining[i] = 100;
            }
            schedule_cohort_drafts(available, produced, remaining, n, capacity - n, true, true, allocated);
            int rows = n;
            for (int i = 0; i < n; ++i) {
                require(allocated[i] <= available[i]);
                rows += allocated[i];
            }
            constexpr int buckets[] = {0, 0, 0, 3, 3, 3, 6, 6, 8, 8};
            require(rows == n + buckets[std::min(d, cap - n)] && rows <= cap);
            if (n == 4) {
                // The retained A4 run had only ten GPU verifier rows.
                const int scratch = draft_row_capacity(n, 1024, 31, 10, true);
                schedule_cohort_drafts(available, produced, remaining, n, scratch - n, true, true, allocated);
                int scratch_rows = n;
                for (int i = 0; i < n; ++i) scratch_rows += allocated[i];
                require(scratch_rows == n + buckets[std::min(d, 6)]);
            }
        }
    }
    // A lower absolute output count can still be closest to finishing.
    const long long progress[] = {10, 100, 100, 100};
    long long remaining[] = {70, 128, 128, 128};
    int candidates[] = {3, 3, 2, 0};
    schedule_cohort_drafts(candidates, progress, remaining, 4, 6, true, true, assigned);
    require(assigned[0] == 0 && assigned[1] == 2 && assigned[2] == 1 && assigned[3] == 0);
    remaining[3] = 193;
    schedule_cohort_drafts(candidates, progress, remaining, 4, 6, true, true, assigned);
    require(assigned[0] == 3 && assigned[1] == 2 && assigned[2] == 1 && assigned[3] == 0);

    // Pacing can leave two real rows, but must not erase the viable bucket.
    // The fallback still respects both the actual proposal and route room.
    remaining[3] = 128;
    int sparse[] = {2, 2, 0, 0};
    schedule_cohort_drafts(sparse, progress, remaining, 4, 6, true, true, assigned);
    require(assigned[0] == 2 && assigned[1] == 1 && assigned[2] == 0 && assigned[3] == 0);
    schedule_cohort_drafts(sparse, progress, remaining, 4, 2, true, true, assigned);
    require(assigned[0] == 0 && assigned[1] == 0 && assigned[2] == 0 && assigned[3] == 0);
    schedule_cohort_drafts(sparse, progress, remaining, 4, 6, true, false, assigned);
    require(assigned[0] == 1 && assigned[1] == 2 && assigned[2] == 0 && assigned[3] == 0);

    require(draft_output_room(0, 3) == 0 && draft_output_room(1, 3) == 0 &&
            draft_output_room(2, 3) == 1 && draft_output_room(3, 3) == 2);
    int near_end[] = {draft_output_room(2, 3), draft_output_room(1, 3)};
    schedule_cohort_drafts(near_end, progress, remaining, 2, 8, true, true, assigned);
    require(assigned[0] == 0 && assigned[1] == 0);
    schedule_cohort_drafts(near_end, progress, remaining, 2, 8, true, false, assigned);
    require(assigned[0] == 1 && assigned[1] == 0);
    schedule_cohort_drafts(near_end, progress, remaining, 2, 8, false, true, assigned);
    require(assigned[0] == 1 && assigned[1] == 0);
    schedule_cohort_drafts(near_end, progress, remaining, 1, 8, true, true, assigned);
    require(assigned[0] == 1);

    // A longer request with more emitted tokens can still be the laggard.
    // Two equal laggards split a constrained bucket in cohort order.
    {
        int offered[] = {3, 3, 3, 0};
        const long long emitted[] = {300, 410, 410, 410};
        const long long left[] = {72, 120, 120, 120};
        schedule_cohort_drafts(offered, emitted, left, 4, 3, true, true, assigned, true);
        require(std::equal(assigned, assigned + 4, std::array{0, 2, 1, 0}.begin()));

        // A sparse laggard still gets its row; a leader fills the bucket.
        offered[1] = 1;
        offered[2] = 0;
        schedule_cohort_drafts(offered, emitted, left, 4, 6, true, true, assigned, true);
        require(std::equal(assigned, assigned + 4, std::array{2, 1, 0, 0}.begin()));

        // The same spread does not throttle leaders in a short/mixed cohort.
        const long long mixed[] = {184, 410, 410, 410};
        offered[1] = offered[2] = 3;
        schedule_cohort_drafts(offered, mixed, left, 4, 8, true, true, assigned, true);
        require(std::equal(assigned, assigned + 4, std::array{3, 3, 2, 0}.begin()));
    }

    // A clipped chain emits the same greedy picks. A subsequent EOS is not
    // committed even when it matches the next real proposal row.
    Proposal clipped{{11, 12, 13}, 0, 3};
    std::vector<int32_t> picked, committed;
    const auto emit = [&](int32_t t) { picked.push_back(t); return t != 13; };
    const auto commit = [&](int32_t t) { committed.push_back(t); };
    require(accept_chain(clipped, 1, [](int j) { return 11 + j; }, emit, commit) == 1);
    require(clipped.pending() && clipped.front() == 13);
    require(accept_chain(clipped, 1, [](int j) { return 13 + j; }, emit, commit) == 0);
    require(!clipped.pending() && picked == std::vector<int32_t>{11, 12, 13} &&
            committed == std::vector<int32_t>{11});

    for (int offered = 0; offered <= 3; ++offered) {
        for (int matched = 0; matched <= offered; ++matched) {
            Proposal p{{11, 12, 13}, 0, offered};
            int32_t picks[] = {11, 12, 13, 14};
            if (matched < offered) picks[matched] = 90;
            std::vector<int32_t> emitted, committed;
            const int kept = accept_chain(p, offered, [&](int j) { return picks[j]; },
                [&](int32_t t) { emitted.push_back(t); return true; },
                [&](int32_t t) { committed.push_back(t); });
            require(kept == matched && int(committed.size()) == matched &&
                    int(emitted.size()) == matched + 1);
            for (int j = 0; j < matched; ++j) require(committed[j] == 11 + j);
            require(emitted.back() == (matched < offered ? 90 : 11 + offered));
        }
        for (int stop = 0; stop <= offered; ++stop) {
            Proposal p{{11, 12, 13}, 0, offered};
            int emitted = 0, committed = 0;
            const int kept = accept_chain(p, offered, [](int j) { return 11 + j; },
                [&](int32_t) { return emitted++ != stop; },
                [&](int32_t) { ++committed; });
            require(emitted == stop + 1 && kept == stop && committed == stop && !p.pending());
        }
    }
}
