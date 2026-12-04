#pragma once

#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace herd::batch_copy {

// Grow before indexing new history, so every trigram still fits at the
// upstream index's <= 0.5 nominal load factor. Rebuilding in history order
// preserves the four most recent positions and the upstream tie-breaking.
class History {
public:
    History(int lookup, int max_match, std::size_t limit)
        : lookup_(lookup), max_match_(max_match), limit_(limit) {}

    std::size_t size() const { return index_ ? index_->size() : 0; }
    void reset() { if (index_) index_->reset(); }

    void append(const int32_t* tokens, std::size_t n) {
        const std::size_t needed = size() + n;
        if (!index_ || needed > capacity_) {
            std::size_t next = capacity_ ? capacity_ : std::min<std::size_t>(64, limit_);
            // Leave room for near-term generated tokens so a power-of-two
            // prompt length does not immediately trigger a full reindex.
            const std::size_t target = std::min(limit_, needed + 64);
            while (next < target || next < needed) next *= 2;
            auto grown = std::make_unique<strata::spec::SuffixDrafter>(lookup_, max_match_, next);
            if (index_) {
                const auto& history = index_->history();
                grown->append(history.data(), history.size());
            }
            index_ = std::move(grown);
            capacity_ = next;
        }
        index_->append(tokens, n);
    }

    int propose_after(const int32_t* extra, int count, int max_k, int32_t* out) {
        return index_ ? index_->propose_after(extra, count, max_k, out) : 0;
    }

private:
    int lookup_, max_match_;
    std::size_t limit_, capacity_ = 0;
    std::unique_ptr<strata::spec::SuffixDrafter> index_;
};

} // namespace herd::batch_copy
