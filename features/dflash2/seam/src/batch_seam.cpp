#include <dflash2/batch_seam.hpp>

#include <utility>

namespace herd {
namespace dflash2 {
namespace {

// One row per step per slot. The batch path accepts exactly one guess after the
// anchor; a longer proposal would be written into a step that has room for one,
// so the extra rows are cut and counted rather than copied.
constexpr int kRowsPerSlot = 1;

}  // namespace

bool BatchSeam::install(std::unique_ptr<DraftSource> source, int slots, int32_t vocab,
                        std::string* why) {
    auto refuse = [&](std::string message) {
        if (why) *why = std::move(message);
        source_.reset();
        sources_.clear();
        round_sequences_ = nullptr;
        slots_ = 0;
        vocab_ = 0;
        pending_.clear();
        round_.clear();
        planned_ = false;
        planned_rows_ = 0;
        armed_ = false;
        return false;
    };

    if (!source) return refuse("the batch seam was handed no draft source");
    if (slots < 1 || slots > kBatchMaxSlots) {
        return refuse("the batch seam needs a slot count in 1.." + std::to_string(kBatchMaxSlots) +
                      ", got " + std::to_string(slots));
    }
    if (vocab <= 0) {
        return refuse("the batch seam needs a positive vocabulary to bound a guess, got " +
                      std::to_string(vocab));
    }

    sources_.clear();
    round_sequences_ = nullptr;
    source_ = std::move(source);
    armed_ = false;
    slots_ = slots;
    vocab_ = vocab;
    stats_ = BatchSeamStats{};
    pending_.assign(static_cast<size_t>(slots), -1);
    planned_ = false;
    planned_rows_ = 0;
    return true;
}

bool BatchSeam::install_sequences(std::vector<std::unique_ptr<DraftSource>> sources,
                                  int32_t vocab, std::string* why) {
    // A failed replacement must not leave an older, possibly armed source live.
    source_.reset();
    sources_.clear();
    round_sequences_ = nullptr;
    slots_ = 0;
    vocab_ = 0;
    pending_.clear();
    round_.clear();
    planned_ = false;
    planned_rows_ = 0;
    armed_ = false;
    // One entry per engine slot space. Index 0 is upstream's reserved sequence
    // number and is never selected, so it may be empty; every real sequence must
    // own a source, because a missing one would silently draft nothing for a live
    // slot while the counters still reported a working drafter.
    if (sources.size() < 2 || sources.size() > static_cast<size_t>(kBatchMaxSlots)) {
        if (why) *why = "sequence source count must be 2.." + std::to_string(kBatchMaxSlots);
        return false;
    }
    if (vocab <= 0) {
        if (why) *why = "the batch seam needs a positive vocabulary";
        return false;
    }
    for (size_t i = 1; i < sources.size(); ++i) {
        if (!sources[i]) {
            if (why) *why = "sequence " + std::to_string(i) + " needs its own draft source";
            return false;
        }
    }
    slots_ = static_cast<int>(sources.size());
    vocab_ = vocab;
    sources_ = std::move(sources);
    stats_ = BatchSeamStats{};
    pending_.assign(static_cast<size_t>(slots_), -1);
    return true;
}

bool BatchSeam::replace_sequence(int id, std::unique_ptr<DraftSource> source, std::string* why) {
    auto refuse = [why](std::string message) {
        if (why) *why = std::move(message);
        return false;
    };
    // Only a sequence-local installation has per-ID slots to replace. A single
    // shared source is replaced by install(), which also fixes the geometry.
    if (sources_.empty())
        return refuse("the batch seam holds no sequence-local sources: install_sequences() was not used");
    if (id < 1 || id >= slots_)
        return refuse("a sequence ID must be in 1.." + std::to_string(slots_ - 1) + ", got " +
                      std::to_string(id));
    if (!source)
        return refuse("sequence " + std::to_string(id) + " was handed no source");

    sources_[static_cast<size_t>(id)] = std::move(source);
    // The current plan belongs to the source that just left. Keeping it would let
    // draft_many() replay one conversation's rows into another's slot, so it is
    // dropped here rather than left for the caller to remember.
    planned_ = false;
    planned_rows_ = 0;
    pending_.clear();
    round_.clear();
    return true;
}

void BatchSeam::plan_round(const SlotInput* in, int n, int max_rows) {
    // The previous round's rows are dropped before anything else, so a refusal
    // below cannot leave them readable through draft_many().
    //
    // The clear is a `clear()`, not a resize to `n`: `n` is the caller's number and
    // it is checked below, so allocating for it first would let a stated slot count
    // of a billion reserve four gigabytes on the way to being refused.
    planned_ = false;
    planned_rows_ = 0;
    pending_.clear();

    if (!installed()) {
        stats_.failure = "the batch seam is not installed";
        return;
    }
    if (n <= 0 || n > slots_ || !in) {
        stats_.failure = "the round stated " + std::to_string(n) + " slot(s), the seam holds " +
                         std::to_string(slots_);
        return;
    }
    if (!sources_.empty() && round_sequences_ == nullptr) {
        stats_.failure = "sequence-local sources require a validated engine round";
        return;
    }
    if (max_rows < kRowsPerSlot) {
        // No row was offered, so no proposal is used: the round runs as the
        // official one does rather than keeping a row it did not spend.
        stats_.failure = "the round offered no row for a guess";
        return;
    }

    pending_.assign(static_cast<size_t>(n), -1);
    ++stats_.rounds;
    for (int i = 0; i < n; ++i) {
        // A negative anchor is a slot with nothing to continue this round. It is
        // not a failure, so it is counted with the ordinary no-draft path.
        if (in[i].anchor < 0) {
            ++stats_.slots_no_draft;
            continue;
        }
        if (in[i].anchor >= vocab_) {
            // An anchor outside the vocabulary means the caller's token buffer is
            // not what it claims. Asking the source would embed a token the model
            // has no row for, so the slot is refused before the call.
            stats_.failure = "slot " + std::to_string(i) + " states an anchor outside the vocabulary";
            ++stats_.slots_refused;
            continue;
        }

        ++stats_.slots_asked;
        DraftSource* source = sources_.empty() ? source_.get()
                                              : sources_[static_cast<size_t>(round_sequences_[i])].get();
        const std::vector<int32_t> rows = source->propose(in[i].anchor, in[i].position, kRowsPerSlot);
        if (rows.empty()) {
            ++stats_.slots_no_draft;
            continue;
        }
        if (static_cast<int>(rows.size()) > kRowsPerSlot) stats_.rows_cut += rows.size() - kRowsPerSlot;

        const int32_t token = rows.front();
        if (token < 0 || token >= vocab_) {
            stats_.failure = "slot " + std::to_string(i) + " proposed a token outside the vocabulary";
            ++stats_.slots_bad_token;
            continue;
        }

        pending_[static_cast<size_t>(i)] = token;
        ++stats_.slots_drafted;
        ++planned_rows_;
    }

    // planned_ is set even when every slot declined: the engine then asks
    // steps_guesses(), reads false, and runs the one-row path - which is what the
    // official engine does, and what a missing plan must not be confused with,
    // because a missing plan means the caller never decided anything at all.
    planned_ = true;
}

void BatchSeam::draft_many(const SlotInput* in, int n, int32_t* guess, int max_rows) {
    // The round is planned here, in the call the engine actually makes. That is the
    // whole reason this function takes the anchors: `steps_guesses()` was already
    // asked (without arguments) and cannot see them, so nothing else in the engine's
    // order could have planned this round.
    plan_round(in, n, max_rows);

    if (!guess) return;
    for (int i = 0; i < n; ++i) {
        // A stale or absent plan writes the ordinary path. Returning a token from
        // an earlier round here would feed a guess the caller never asked for, and
        // steps_guesses() has already said this round has none.
        guess[i] = (planned_ && i < static_cast<int>(pending_.size())) ? pending_[static_cast<size_t>(i)]
                                                                     : -1;
    }
}

void BatchSeam::plan_engine_round(const int32_t* tokens, int n, const EngineRound& round) {
    // The round's rows are dropped first so a refusal below cannot leave them
    // readable through either draft_many(). The `clear()` is deliberate for the
    // same reason plan_round() states: `n` is the caller's number, so reserving
    // for it before checking it would let a stated count of a billion allocate
    // four gigabytes on the way to being refused.
    planned_ = false;
    planned_rows_ = 0;
    pending_.clear();
    round_.clear();

    if (!installed()) {
        stats_.failure = "the batch seam is not installed";
        return;
    }
    if (round.slots != slots_) {
        // `slots` is the engine's own slot space (`opt_.batch + 1`). A different
        // number means this seam describes a different engine than the one asking.
        stats_.failure = "the round states " + std::to_string(round.slots) +
                         " slot(s), the seam was installed for " + std::to_string(slots_);
        return;
    }
    if (n <= 0 || n > slots_ || !tokens || !round.positions) {
        stats_.failure = "invalid batch round tokens, positions or slot count";
        return;
    }
    if (sources_.empty() && n > 1) {
        stats_.failure = "multiple sequences require independent draft sources and histories";
        return;
    }
    if (!sources_.empty()) {
        if (!round.sequences) {
            stats_.failure = "sequence-local sources require sequence IDs";
            return;
        }
        for (int i = 0; i < n; ++i) {
            const int id = round.sequences[i];
            // Upstream builds its sequence list as `slot + 1` (`main.cpp:1062`), so
            // the IDs a round can carry are 1..slots-1 and 0 is not a sequence. A 0
            // here means the caller's ID space is not the engine's, and refusing the
            // round whole is the only answer that does not draft for a phantom slot.
            if (id < 1 || id >= slots_) {
                stats_.failure = "an engine sequence ID must be in 1.." + std::to_string(slots_ - 1) +
                                 ", got " + std::to_string(id);
                return;
            }
            for (int j = 0; j < i; ++j) {
                if (round.sequences[j] == id) {
                    stats_.failure = "a sequence ID occurs twice in the round";
                    return;
                }
            }
        }
    }

    round_.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int32_t token = tokens[i];
        SlotInput slot;
        slot.position = round.positions[i];
        // A token outside the vocabulary is the caller's buffer not being what it
        // claims; a slot with no room for its second row is a full context. Both
        // keep the one-row path, and they are counted apart because the first is a
        // bug and the second is a service that has reached its limit.
        if (token < 0 || token >= vocab_) {
            ++stats_.slots_bad_token;
        } else if (slot.position < 0 || round.context_limit < 2 ||
                   slot.position > round.context_limit - 2) {
            ++stats_.slots_context_full;
        } else {
            slot.anchor = token;
        }
        round_.push_back(slot);
    }

    round_sequences_ = round.sequences;
    struct ResetSequences {
        const int*& value;
        ~ResetSequences() { value = nullptr; }
    } reset{round_sequences_};
    plan_round(round_.data(), n, kRowsPerSlot);
}

void BatchSeam::draft_many_engine(const int32_t* tokens, int n, const EngineRound& round,
                                  int32_t* guess) {
    plan_engine_round(tokens, n, round);

    if (!guess || n <= 0) return;
    // Exactly `n` words. The engine resizes its array to the round's slot count
    // before the call, so writing past `n` would be the write its own loop never
    // makes; a refused round writes -1 into every slot it was handed.
    for (int i = 0; i < n; ++i) {
        guess[i] = (planned_ && i < static_cast<int>(pending_.size()))
                       ? pending_[static_cast<size_t>(i)]
                       : -1;
    }
}

}  // namespace dflash2
}  // namespace herd
