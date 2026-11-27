#include <dflash2/committed_rows.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace herd::dflash2 {
namespace {

constexpr size_t kRowFloats = size_t(kTapLayers) * size_t(kTapWidth);

std::string at(int64_t position) { return std::to_string(position); }

// One counter for the whole process. A store built for a new request, or rebuilt
// after a rollback, must never hand out a number an earlier history used: a
// drafter caches projected prefix rows under that number and would serve rows
// from the previous history to the new one, at positions that look correct.
std::atomic<uint64_t> g_revision{0};

uint64_t fresh_revision() noexcept {
    const uint64_t next = g_revision.fetch_add(1, std::memory_order_relaxed) + 1;
    // Zero means "no generation" to a consumer, so it is never handed out even
    // if the counter wraps.
    return next == 0 ? g_revision.fetch_add(1, std::memory_order_relaxed) + 1 : next;
}

}  // namespace

CommittedRows::CommittedRows(int capacity, int view_limit)
    : capacity_(capacity), view_limit_(view_limit > 0 ? view_limit : capacity),
      revision_(fresh_revision()) {
    if (capacity < 1)
        throw std::invalid_argument("DFlash2 committed rows: capacity must be at least one row, got " +
                                    std::to_string(capacity));
    if (view_limit < 0)
        throw std::invalid_argument("DFlash2 committed rows: view limit must not be negative, got " +
                                    std::to_string(view_limit));
    if (view_limit_ > capacity_)
        throw std::invalid_argument("DFlash2 committed rows: view limit " + std::to_string(view_limit_) +
                                    " exceeds the capacity " + std::to_string(capacity_) +
                                    ", so no block could ever see the whole store");
}

int64_t CommittedRows::newest() const noexcept {
    // tags_ is kept sorted by position, so the last entry is the highest.
    return tags_.empty() ? -1 : tags_.back().position;
}

int64_t CommittedRows::oldest() const noexcept {
    return tags_.empty() ? -1 : tags_.front().position;
}

void CommittedRows::adopt(const float* rows, const TapTag* tags, int count, uint64_t epoch,
                          bool roll_visible_window) {
    if (count == 0) return;
    if (count < 0) throw std::invalid_argument("DFlash2 committed rows: negative row count");
    if (!rows || !tags) throw std::invalid_argument("DFlash2 committed rows: null rows with a positive count");
    // The bound is the store's memory, so it applies to the rows that would exist
    // after this copy. Checking `count` alone lets two copies of half the capacity
    // store twice the capacity, and the store would then use twice the memory it
    // declares while `capacity()` still reported the old number.
    const size_t total = tags_.size() + static_cast<size_t>(count);
    if (static_cast<size_t>(count) > static_cast<size_t>(capacity_) ||
        (!roll_visible_window && total > static_cast<size_t>(capacity_)))
        throw std::length_error("DFlash2 committed rows: " + std::to_string(count) + " rows do not fit, " +
                                std::to_string(tags_.size()) + " are stored and the capacity is " +
                                std::to_string(capacity_));

    // Validate before any mutation: a rejected copy must leave the store exactly
    // as it was, or the next block would attend to a half-adopted history that no
    // counter describes.
    //
    // A copy that does not follow the stored history is refused rather than
    // inserted in order: the store answers every question by walking its tags
    // oldest-first, so an out-of-order append would leave that walk reading a
    // position that is not the newest while `rows()` still looked right.
    if (!tags_.empty() && epoch != epoch_)
        throw std::invalid_argument("DFlash2 committed rows: the copy is from ring generation " +
                                    std::to_string(epoch) + " but the stored rows are from " +
                                    std::to_string(epoch_) +
                                    "; drop the stale rows first, because one position cannot hold two "
                                    "generations of features");
    if (!tags_.empty() && tags[0].position <= newest())
        throw std::invalid_argument("DFlash2 committed rows: the copy starts at position " +
                                    at(tags[0].position) + " but " + at(newest()) +
                                    " is already stored; a copy must follow the stored history");

    for (int i = 0; i < count; ++i) {
        if (tags[i].position < 0)
            throw std::invalid_argument("DFlash2 committed rows: negative position " + at(tags[i].position));
        // The epoch is the ring's generation. A tag from another epoch belongs to
        // a buffer that has since been reused, so its features are some later
        // window's rows under the right position - the one corruption that looks
        // like a model quality problem.
        if (tags[i].epoch != epoch)
            throw std::invalid_argument("DFlash2 committed rows: position " + at(tags[i].position) +
                                        " carries a stale epoch");
        if (i > 0 && tags[i].position <= tags[i - 1].position)
            throw std::invalid_argument("DFlash2 committed rows: positions must strictly increase, got " +
                                        at(tags[i - 1].position) + " then " + at(tags[i].position));
        // Strict ordering and the newest-position check already rule out duplicates.
    }

    // Allocate before evicting anything so allocation failure preserves history.
    // Retain as much prior visible history as the incoming window permits.
    size_t drop = 0;
    if (total > static_cast<size_t>(capacity_)) {
        const size_t room = static_cast<size_t>(capacity_) - static_cast<size_t>(count);
        const size_t visible = static_cast<size_t>(view_limit_);
        const size_t keep_old = visible < room ? visible : room;
        drop = tags_.size() > keep_old ? tags_.size() - keep_old : 0;
    }
    // Reserve the store's whole capacity, not just this copy's size. A reserve that
    // only covers the rows after this insert reallocates on the very next round, and
    // with 8 taps of 2048 floats that reallocation copies tens of megabytes on the
    // decode path: measured `commit` 1.5 ms/round at 128 tokens against 13.2 ms/round
    // at 512, where the store holds ~500 rows.
    tags_.reserve(static_cast<size_t>(capacity_));
    rows_.reserve(static_cast<size_t>(capacity_) * kRowFloats);
    if (drop != 0) {
        tags_.erase(tags_.begin(), tags_.begin() + static_cast<std::ptrdiff_t>(drop));
        rows_.erase(rows_.begin(), rows_.begin() + static_cast<std::ptrdiff_t>(drop * kRowFloats));
    }
    epoch_ = epoch;
    for (int i = 0; i < count; ++i) {
        tags_.push_back(tags[i]);
        rows_.insert(rows_.end(), rows + size_t(i) * kRowFloats, rows + size_t(i + 1) * kRowFloats);
    }
}

PrefixContext CommittedRows::view(int64_t position) const {
    PrefixContext context;
    // The geometry is declared even for an empty view: a reader that checks the
    // layout before the row count should learn the target's numbers, not zeroes.
    context.taps = kTapLayers;
    context.hidden = kTapWidth;

    if (position <= 0 || tags_.empty()) return context;

    // The last row must be exactly position - 1. Anything else means the store is
    // missing this block's immediate history, and a prefix that does not end at
    // the anchor is refused by usable_prefix() anyway; deciding it here keeps the
    // reason in the store rather than in the drafter's generic refusal.
    //
    // The scan runs from the newest end and stops at the first match: tags_ is
    // sorted, so the first match from that side is the only one - a duplicate is
    // refused by adopt() - and the common case (the anchor follows the newest
    // row) costs one comparison instead of a walk of the whole store.
    int last = -1;
    for (int i = static_cast<int>(tags_.size()) - 1; i >= 0; --i) {
        if (tags_[size_t(i)].position == position - 1) {
            last = i;
            break;
        }
        if (tags_[size_t(i)].position < position - 1) break;  // sorted: no later row can match
    }
    if (last < 0) return context;

    // Longest contiguous run ending at `last`, capped by the view limit.
    int first = last;
    while (first > 0 && tags_[size_t(first - 1)].position == tags_[size_t(first)].position - 1) --first;
    const int contiguous = last - first + 1;
    const int rows = contiguous < view_limit_ ? contiguous : view_limit_;
    if (rows <= 0) return context;

    const int begin = last - rows + 1;
    // No copy of the features: `rows_` already holds the rows oldest-first in the
    // ring's own `[tap][hidden]` order, so the contiguous run ending at position-1
    // is one slice of it. Copying would move 512 * 16384 floats - 32 MiB - on the
    // drafter's step path to produce a byte-identical buffer. The position array
    // is materialized because `tags_` stores a tag per row, not a bare position.
    view_positions_.resize(size_t(rows));
    for (int i = 0; i < rows; ++i)
        view_positions_[size_t(i)] = tags_[size_t(begin + i)].position;

    context.features = rows_.data() + size_t(begin) * kRowFloats;
    context.positions = view_positions_.data();
    context.rows = rows;
    // The generation travels with the rows: a consumer that keeps its own copy
    // of projected prefix rows can only reuse them while this number matches.
    context.revision = revision_;
    return context;
}

void CommittedRows::truncate_from(int64_t position) {
    if (tags_.empty()) return;
    size_t keep = tags_.size();
    for (size_t i = 0; i < tags_.size(); ++i) {
        if (tags_[i].position >= position) {
            keep = i;
            break;
        }
    }
    if (keep == tags_.size()) return;   // nothing rolled back, so nothing changed
    tags_.resize(keep);
    rows_.resize(keep * kRowFloats);
    // A rolled-back position may be adopted again with different features once
    // the engine decodes the same span from a different state. The generation is
    // what keeps a cache from serving the old rows for the new ones.
    revision_ = fresh_revision();
}

void CommittedRows::forget_before(int64_t position) {
    if (tags_.empty()) return;
    size_t drop = 0;
    while (drop < tags_.size() && tags_[drop].position < position) ++drop;
    if (drop == 0) return;
    tags_.erase(tags_.begin(), tags_.begin() + static_cast<std::ptrdiff_t>(drop));
    rows_.erase(rows_.begin(), rows_.begin() + static_cast<std::ptrdiff_t>(drop * kRowFloats));
}

}  // namespace herd::dflash2
