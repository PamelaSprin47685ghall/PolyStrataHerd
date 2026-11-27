#include <dflash2/drained_adopt.hpp>

#include <exception>
#include <vector>

namespace herd::dflash2 {

bool adopt_drained(CommittedRows& store, const float* rows, const TapTag* tags,
                   int count, uint64_t tag_epoch, uint64_t store_epoch, std::string* why,
                   bool roll_visible_window) {
    std::string discard;
    std::string& reason = why != nullptr ? *why : discard;
    // Cleared on entry, as `drain_ring` does: a caller that reuses one buffer
    // across rounds and prints it after a success must not read the previous
    // round's refusal.
    reason.clear();

    // The whole body sits inside the guard, including the tag array: a failed
    // allocation on the step path is still a refusal, and this function's
    // contract is that it never unwinds past the caller's round.
    try {
        if (count < 0) {
            reason = "a drained window cannot hold a negative row count";
            return false;
        }
        if (count == 0) {
            // A keep of zero rows commits nothing. Refusing would fail a round
            // the engine already completed.
            return true;
        }
        if (rows == nullptr || tags == nullptr) {
            reason = "a drained window of " + std::to_string(count) +
                     " rows needs its rows and its tags";
            return false;
        }
        // Zero is the "disarmed" epoch of `PassiveCapture`, so a tag carrying it
        // belonged to no arm. It is also not a store generation: `adopt` would
        // record 0 and then refuse the next, real generation for the rest of the
        // sequence. Both are refused here, where the caller still sees which
        // argument was wrong.
        if (tag_epoch == 0) {
            reason = "a drained window needs the generation it was armed under; 0 means disarmed";
            return false;
        }
        if (store_epoch == 0) {
            reason = "a drained window needs a store generation; 0 is not one";
            return false;
        }

        // One tag per row for the store, taken from the row's taps only after
        // they agree. The store cannot see the taps, so the reduction belongs
        // here.
        std::vector<TapTag> per_row(static_cast<std::size_t>(count), TapTag{});
        for (int row = 0; row < count; ++row) {
            const TapTag* const row_tags = tags + std::size_t(row) * std::size_t(kTapLayers);
            const int64_t position = row_tags[0].position;
            const uint64_t generation = row_tags[0].epoch;
            // Every tap, not only the first. The position check already walks
            // them, and a generation that differs on one tap is the same fault
            // as a position that differs on one tap: the row would mix two arms,
            // and the store only ever sees the single tag this loop hands it.
            for (int tap = 1; tap < kTapLayers; ++tap) {
                if (row_tags[tap].position != position) {
                    reason = "drained row " + std::to_string(row) + " carries position " +
                             std::to_string(position) + " on tap 0 but " +
                             std::to_string(row_tags[tap].position) + " on tap " +
                             std::to_string(tap) + "; a row is one position on every tap";
                    return false;
                }
                if (row_tags[tap].epoch != generation) {
                    reason = "drained row " + std::to_string(row) + " carries ring generation " +
                             std::to_string(generation) + " on tap 0 but " +
                             std::to_string(row_tags[tap].epoch) + " on tap " +
                             std::to_string(tap) + "; a row is one window on every tap";
                    return false;
                }
            }
            if (generation != tag_epoch) {
                reason = "drained row " + std::to_string(row) + " belongs to ring generation " +
                         std::to_string(generation) + ", not " + std::to_string(tag_epoch) +
                         "; the slot was reused";
                return false;
            }
            if (row > 0 && per_row[std::size_t(row) - 1].position + 1 != position) {
                reason = "drained row " + std::to_string(row) + " is position " +
                         std::to_string(position) + " after " +
                         std::to_string(per_row[std::size_t(row) - 1].position) +
                         "; the window has a gap";
                return false;
            }
            // The store's tag carries the store's generation, not the arm's.
            // The two answer different questions and must not be the same number:
            // the arm's generation has to be fresh on every arm, or a tag left by
            // an earlier arm at the same position reads as this round's row, while
            // the store's has to be constant for as long as its rows live, or
            // `CommittedRows::adopt` refuses every round after the first with
            // "drop the stale rows first" - a sequence that silently stops
            // drafting instead of failing.
            per_row[std::size_t(row)] = TapTag{position, store_epoch};
        }

        store.adopt(rows, per_row.data(), count, store_epoch, roll_visible_window);
    } catch (const std::exception& error) {
        reason = error.what();
        return false;
    } catch (...) {
        reason = "the committed-rows store refused the window for an unstated reason";
        return false;
    }
    return true;
}

}  // namespace herd::dflash2
