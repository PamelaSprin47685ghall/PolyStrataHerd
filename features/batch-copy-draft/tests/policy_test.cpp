#include "../src/policy.hpp"

#include <cstdlib>
#include <vector>

using namespace herd::batch_copy;

namespace {
void require(bool ok) { if (!ok) std::abort(); }
}

int main() {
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
