#include <dflash2/tap_provider.hpp>

#include <dflash2/tap_prefix.hpp>

#include <algorithm>
#include <stdexcept>

namespace herd::dflash2 {

namespace {

std::size_t slot_of(const int64_t position, const int capacity) noexcept {
    const int64_t slot = position % capacity;
    return std::size_t(slot < 0 ? slot + capacity : slot);
}

// Clears the proposal flag on every exit, including the throw a copy may take
// out of the middle of a proposal: a flag left set would refuse every later
// proposal for the life of the process.
struct BusyGuard {
    std::atomic_flag& flag;
    ~BusyGuard() { flag.clear(std::memory_order_release); }
};

}  // namespace

TapPrefixProvider::TapPrefixProvider(TapRingSource ring, TapCopy copy, const int max_rows)
    : ring_(ring), copy_(std::move(copy)), max_rows_(max_rows) {
    if (ring_.storage == nullptr || ring_.tags == nullptr)
        throw std::invalid_argument("tap prefix provider: null ring storage or tags");
    if (!copy_) throw std::invalid_argument("tap prefix provider: empty device copy");
    if (ring_.capacity < 1 || ring_.capacity > (1 << 20))
        throw std::invalid_argument("tap prefix provider: capacity must be 1..1048576 rows");
    if (ring_.taps < 1 || ring_.taps > 8)
        throw std::invalid_argument("tap prefix provider: taps must be 1..8");
    if (ring_.hidden != kTapWidth)
        throw std::invalid_argument("tap prefix provider: hidden must be the tap width");
    if (max_rows < 1 || max_rows > ring_.capacity)
        throw std::invalid_argument("tap prefix provider: max_rows must be 1..capacity");
    tags_.resize(std::size_t(ring_.capacity) * std::size_t(ring_.taps));
    rows_.resize(std::size_t(max_rows_) * std::size_t(ring_.taps) * std::size_t(ring_.hidden));
    positions_.resize(std::size_t(max_rows_));
}

void TapPrefixProvider::set_epoch(const uint64_t epoch) noexcept {
    epoch_.store(epoch, std::memory_order_release);
}

uint64_t TapPrefixProvider::epoch() const noexcept {
    return epoch_.load(std::memory_order_acquire);
}

uint64_t TapPrefixProvider::live_epoch() {
    if (ring_.device_epoch == nullptr) return epoch();
    // A copy of its own, not part of the tag copy: the two straddle a replay
    // freely, and any straddle shows up as a tag whose epoch differs from this
    // one, which stops the walk. operator() reads it again after the rows,
    // because the tags and the rows are also two copies.
    uint64_t epoch = 0;
    copy_(ring_.device_epoch, &epoch, sizeof(epoch));
    return epoch;
}

PrefixContext TapPrefixProvider::empty() noexcept {
    stats_.empty.fetch_add(1, std::memory_order_relaxed);
    return PrefixContext{};
}

PrefixContext TapPrefixProvider::operator()(const int64_t position) {
    // Refuse an overlapping proposal instead of interleaving two of them: the
    // tags, the rows and the positions are one set of mirrors, and a second
    // writer mid-copy would hand the drafter a prefix assembled from two
    // sequences. An empty prefix costs one unguessed step; a corrupted one
    // silently drafts from rows the target never committed.
    if (busy_.test_and_set(std::memory_order_acquire)) return empty();
    const BusyGuard guard{busy_};

    stats_.calls.fetch_add(1, std::memory_order_relaxed);
    // Every way this body can fail is a copy that throws: a HIP error, or a
    // stream the caller did not synchronize. The contract is that generation
    // continues with one unguessed step, so the throw is caught, counted, and
    // answered with an empty prefix instead of reaching the decode loop. The
    // guard above is cleared by the unwinding either way.
    try {
        const uint64_t epoch = live_epoch();
        // Epoch zero is the unarmed value: the ring holds rows from a capture
        // the reader does not know, so there is no history to hand out.
        if (epoch == 0 || position <= 0) return empty();

        // The tags decide which rows are history; the rows are copied
        // afterwards, so a row whose eight launches have not all landed is
        // never read.
        copy_(ring_.tags, tags_.data(), tags_.size() * sizeof(TapTag));
        const PrefixSpan span = history_prefix(tags_.data(), ring_.capacity, ring_.taps,
                                               position, max_rows_, epoch);
        if (span.rows == 0) return empty();

        // A decided span may cross slot zero, and the host mirror may not: copy
        // the run up to the end of the ring, then the run that continues at slot
        // zero. Cutting the span at the wrap instead would cost the drafter its
        // whole prefix whenever the anchor sat near slot zero.
        const std::size_t row_floats = std::size_t(ring_.taps) * std::size_t(ring_.hidden);
        const std::size_t tail_slots =
            std::size_t(ring_.capacity) - slot_of(span.first, ring_.capacity);
        const int before_wrap = int(std::min<std::size_t>(std::size_t(span.rows), tail_slots));
        copy_(ring_.storage + slot_of(span.first, ring_.capacity) * row_floats, rows_.data(),
              std::size_t(before_wrap) * row_floats * sizeof(float));
        if (before_wrap < span.rows)
            copy_(ring_.storage, rows_.data() + std::size_t(before_wrap) * row_floats,
                  std::size_t(span.rows - before_wrap) * row_floats * sizeof(float));

        // Stamp and re-validate. The tag copy and the row copies are separate,
        // so a replay can rewrite the storage after the tags already decided
        // these rows are history, and the drafter would then receive another
        // generation's features under this generation's positions. An unchanged
        // epoch proves no later generation was armed in between; a generation is
        // never reused, so the bytes copied are the ones the tags described. A
        // changed one discards the proposal, which costs one step.
        if (live_epoch() != epoch) return empty();

        for (int i = 0; i < span.rows; ++i) positions_[std::size_t(i)] = span.first + i;
        stats_.rows_copied.fetch_add(static_cast<unsigned long>(span.rows),
                                     std::memory_order_relaxed);

        PrefixContext prefix;
        prefix.features = rows_.data();
        prefix.positions = positions_.data();
        prefix.rows = span.rows;
        prefix.taps = ring_.taps;
        prefix.hidden = ring_.hidden;
        return prefix;
    } catch (...) {
        stats_.copy_failures.fetch_add(1, std::memory_order_relaxed);
        return empty();
    }
}

}  // namespace herd::dflash2
