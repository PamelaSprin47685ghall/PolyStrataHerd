#include <dflash2/tap_prefix.hpp>

#include <algorithm>
#include <stdexcept>

namespace herd::dflash2 {

namespace {

std::size_t slot_of_position(const int64_t position, const int capacity) noexcept {
    const int64_t slot = position % capacity;
    return std::size_t(slot < 0 ? slot + capacity : slot);
}

}  // namespace

PrefixSpan history_prefix(const TapTag* tags, const int capacity, const int taps,
                          const int64_t end_position, const int max_rows,
                          const uint64_t epoch) noexcept {
    PrefixSpan span;
    if (tags == nullptr || capacity < 1 || taps < 1 || end_position <= 0 || max_rows < 1 ||
        epoch == 0)
        return span;

    // The walk is bounded by the ring and by the request, never by the wrap: a
    // row's position is what makes it history, and slot zero is just another
    // slot. Bounding it here as well cost the drafter its whole prefix whenever
    // the anchor sat near slot zero, which is one proposal in `capacity`.
    const int limit = int(std::min<int64_t>(
        std::min<int64_t>(max_rows, capacity), end_position));
    int rows = 0;
    for (int k = 1; k <= limit; ++k) {
        const int64_t position = end_position - k;
        if (position < 0) break;
        // capture_tap writes one tag per tap, at tags[slot * taps + tap], and
        // the capture runs one launch per layer. A row is therefore history
        // only when every one of its tags names this position and epoch: after
        // seven of eight launches the newest row holds a mix of two positions,
        // and reading it would hand the drafter features from a token that
        // never occupied that row. The ring may also hold a newer row in the
        // slot, or a row of an earlier sequence that reused the buffer; all
        // three stop the walk instead of presenting history the target does not
        // have.
        const TapTag* row = tags + slot_of_position(position, capacity) * std::size_t(taps);
        bool complete = true;
        for (int tap = 0; tap < taps; ++tap) {
            if (row[tap].position != position || row[tap].epoch != epoch) {
                complete = false;
                break;
            }
        }
        if (!complete) break;
        ++rows;
    }
    span.rows = rows;
    span.first = end_position - rows;
    return span;
}

TapPrefixRing::TapPrefixRing(const float* storage, const TapTag* tags, const int capacity,
                             const int taps, const int hidden)
    : storage_(storage), tags_(tags), capacity_(capacity), taps_(taps), hidden_(hidden) {
    if (storage == nullptr || tags == nullptr)
        throw std::invalid_argument("tap prefix ring: null storage or tags");
    if (capacity < 1 || capacity > (1 << 20))
        throw std::invalid_argument("tap prefix ring: capacity must be 1..1048576 rows");
    if (taps < 1 || taps > 64)
        throw std::invalid_argument("tap prefix ring: taps must be 1..64");
    if (hidden < 1 || hidden > 65536)
        throw std::invalid_argument("tap prefix ring: hidden must be 1..65536");
    positions_.resize(std::size_t(capacity_));
}

std::size_t TapPrefixRing::slot_of(const int64_t position) const noexcept {
    const int64_t slot = position % capacity_;
    return std::size_t(slot < 0 ? slot + capacity_ : slot);
}

PrefixContext TapPrefixRing::view(const int64_t end_position, const int max_rows,
                                  const uint64_t epoch) noexcept {
    const PrefixContext none{};
    if (end_position <= 0 || max_rows < 1 || epoch == 0) return none;

    // The walk lives in history_prefix so that a provider reading the same ring
    // out of device memory judges rows by one rule, not two.
    const PrefixSpan span =
        history_prefix(tags_, capacity_, taps_, end_position, max_rows, epoch);
    if (span.rows == 0) return none;

    // A PrefixContext is one base pointer, so the presentation stops at the wrap:
    // the rows handed out are the newest suffix of the decided history that sits
    // in slots [slot(first), slot(end_position-1)], and the older rows stay
    // undelivered rather than delivered under a base pointer that would read
    // other slots' features. A provider that copies rows out has no such limit.
    const int rows = std::min(span.rows, int(slot_of(end_position - 1)) + 1);
    const int64_t first = end_position - rows;
    for (int i = 0; i < rows; ++i) positions_[std::size_t(i)] = first + i;
    PrefixContext prefix;
    prefix.positions = positions_.data();
    prefix.features = storage_ + slot_of(first) * std::size_t(taps_) * std::size_t(hidden_);
    prefix.rows = rows;
    prefix.taps = taps_;
    prefix.hidden = hidden_;
    return prefix;
}

}  // namespace herd::dflash2
