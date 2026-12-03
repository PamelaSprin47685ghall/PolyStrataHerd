#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace herd::batch_copy {

constexpr int max_drafts = 7;  // Engine's eight-token window includes the known anchor.
constexpr int max_slots = 16;

// A lookup can propose more than one token, but the upstream batch kernels
// take at most two rows per sequence. Each pair checks the first guess against
// the anchor, and the second (if present) against the next-token pick from the
// first guess. Tokens beyond those two remain conditional on the whole prefix.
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

// The anchor and guess must fit the slot's own context and attention room.
// A pair starting at the last row in a room otherwise changes the anchor's
// reduction geometry relative to an ordinary (unpaired) round.
constexpr bool pair_fits(std::size_t next, std::size_t context) {
    if (next >= context || context - next < 2) return false;
    const auto after_anchor = next + 1;
    return after_anchor < 1024 || (after_anchor & (after_anchor - 1)) != 0;
}

inline int width(int lookup, int window) { return std::clamp(std::min(lookup, window - 1), 0, max_drafts); }

}  // namespace herd::batch_copy
