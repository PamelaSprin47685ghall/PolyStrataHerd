#pragma once

#include <cstdint>

#ifdef __HIPCC__
#define TP3_BOTH __host__ __device__
#else
#define TP3_BOTH
#endif

namespace tp3_toss {

// One lane owns the same physical row in each slot across all replays.
// A sequence counts complete R4 exchanges, not slots or graph launches.
struct Epoch {
    uint32_t done;
    uint32_t pushed;
    uint32_t consumed;
    uint32_t error;
};

enum class Step { push0, push1, wait0, wait1 };
enum class Poll { pending, match, ahead, timeout };

TP3_BOTH constexpr bool valid_rows(int rows, int first_slot_rows) {
    return rows == 4 && first_slot_rows == 2;
}

TP3_BOTH constexpr int bank(uint32_t seq) { return (seq - 1u) & 1u; }
TP3_BOTH constexpr uint32_t prior(uint32_t seq) { return seq > 2 ? seq - 2 : 0; }

TP3_BOTH constexpr Poll poll(uint32_t seen, uint32_t expected, uint64_t elapsed, uint64_t limit) {
    if (seen == expected) return Poll::match;
    if (seen > expected) return Poll::ahead;
    return elapsed >= limit ? Poll::timeout : Poll::pending;
}

TP3_BOTH constexpr Step step(bool overlap, int index) {
    // Only the two middle commands change places.
    if (!overlap && (index == 1 || index == 2)) index = 3 - index;
    return static_cast<Step>(index);
}

TP3_BOTH constexpr bool allowed(const Epoch& e, Step op, uint32_t seq) {
    if (e.error || !seq || seq != e.done + 1u) return false;
    switch (op) {
        case Step::push0: return !e.pushed && !e.consumed;
        case Step::push1: return e.pushed == 1 && e.consumed <= 1;
        case Step::wait0: return (e.pushed == 1 || e.pushed == 3) && !e.consumed;
        case Step::wait1: return e.pushed == 3 && e.consumed == 1;
    }
    return false;
}

TP3_BOTH constexpr bool finish(Epoch& e, Step op, uint32_t seq, uint32_t error) {
    if (e.error) return false;
    if (error || !allowed(e, op, seq)) {
        e.error = error ? error : UINT32_MAX;
        return false;
    }
    switch (op) {
        case Step::push0: e.pushed = 1; break;
        case Step::push1: e.pushed = 3; break;
        case Step::wait0: e.consumed = 1; break;
        case Step::wait1: e = {seq, 0, 0, 0}; break;
    }
    return true;
}

struct Receipt {
    uint32_t seq;
    uint32_t error;
};

// The stream orders the four stages. Each CTA writes only its own lane.
// Read the previous stage's receipts, never a sibling's live Epoch.
template<int Lanes> struct Ring {
    static_assert(Lanes > 0);
    Epoch lane[Lanes];
    Receipt retired[4][Lanes];

    TP3_BOTH constexpr void retire(int index, int row, Step op, uint32_t seq, uint32_t error) {
        auto& e = lane[row];
        finish(e, op, seq, error);
        retired[index][row] = {seq, e.error};
    }

    TP3_BOTH constexpr uint32_t begin(int index, int row, Step op) {
        const auto& e = lane[row];
        const uint32_t seq = e.done + 1u;
        if (!allowed(e, op, seq)) {
            retire(index, row, op, seq, 16); // Bad epoch or phase.
            return 0;
        }
        const uint32_t expected = index ? seq : e.done;
        for (const auto& peer : retired[(index + 3) & 3]) {
            if (peer.error || peer.seq != expected) {
                retire(index, row, op, seq, 32); // Incomplete or failed predecessor.
                return 0;
            }
        }
        return seq;
    }
};

using State = Ring<2>;

} // namespace tp3_toss

#undef TP3_BOTH
