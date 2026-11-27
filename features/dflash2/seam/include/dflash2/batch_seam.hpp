#pragma once

// The decision layer for the batch (slot) generation path.
//
// Upstream serves `--batch N` through a slot loop that asks, once per round:
//
//   engine.steps_guesses()                  may this round allocate a second row?
//   engine.draft_many(seqs, feed, n, guess) fill one guess per slot, -1 for none
//   engine.step(seqs, feed, n, guess)       m = guess[i] >= 0 ? 2 : 1, per slot
//   engine.keep_step(kept)                  kept[i] in {1,2}: roll back slot i's 2nd row
//
// `draft_many` in the pinned engine projects a guess through the *target's own*
// MTP block, which is the layer Sage's conversion stripped. So the batch path can
// never draft on Sage as shipped, and the only thing that changes is what fills
// `guess`. That filling is this class: no device, no upstream header, no Dobby.
// It decides per slot, refuses by name, and holds the counters an operator needs
// to tell a drafter that declines from one that never ran.
//
// What it does not do: it does not touch `step` or `keep_step`. The acceptance
// arithmetic and the recurrent rollback stay upstream, so this layer cannot
// disagree with the engine about what an accepted row is.
//
// The order the engine asks in, read from `main.cpp:1067-1084` and not assumed:
//
//     const bool guessing = engine.steps_guesses();     // no arguments
//     if (guessing) { guess.resize(n); engine.draft_many(seqs, feed, n, guess.data()); ... }
//
// `steps_guesses()` takes no arguments and is read before any guess exists, so it
// cannot decide anything about the current round. An earlier revision had it
// report a separate `plan_round()` step, which made it permanently false: the only
// caller of `plan_round()` is this feature's own test, `main.cpp` is not patchable,
// and a Dobby entry replaces one symbol without adding a call before it. An
// abstraction no installed entry can reach is not a seam.
//
// So the gate is stated instead of inferred: `arm(true)` says the service accepts
// what running this path costs, and `draft_many()` plans its own round from the
// anchors it is handed. `armed()` is false by default, which makes the replacement
// behave exactly as the shipped engine does - a property an A/B image can check
// bit for bit before anything else is believed.
//
// What arming costs is not a detail: with `draft_` false on Sage,
// `Engine::keep_step` still runs its second loop (`engine.cpp:7989-8002`), which is
// not guarded by `draft_` - it rewinds `state_` from `step_snap_` when a guess was
// wrong, advances `pos_`, counts `stats_.tokens`, and clears `ahead_pos_`. That
// code has never executed on this target model because no Sage configuration ever
// set `steps_guesses()` true. Arming is the act of making it execute.

#include <dflash2/draft_session.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace herd {
namespace dflash2 {

// One slot's view at the moment the round is being planned.
//
// `anchor` is the token the slot just committed, i.e. the token a guess follows.
// A negative anchor means the slot has nothing to draft after this round: it is
// prefilling, or its sequence has ended. `position` is the slot's own absolute
// position, which differs between slots in the same round - a fact the
// single-sequence path never had to carry.
struct SlotInput {
    int32_t anchor = -1;
    int64_t position = 0;
};

// One upstream round, stated the way `Engine::draft_many()` states it.
//
// The three numbers are the engine's, not a slot's, and they are copied here
// instead of read through an upstream header so this translation stays testable on
// a machine with no card:
//
//   `slots`          `opt_.batch + 1` - the space `step()` and `draft_many()` size.
//                    It is stated instead of inferred from `n`, because `n` is how
//                    many slots this round uses and is smaller on a request's last
//                    round.
//   `positions`      One position per input, in the order of seqs. Upstream
//                    calls hold(seqs[i]) before reading pos_; sequences may
//                    have different positions.
//   `context_limit`  `opt_.max_context`. It is here because upstream declines a
//                    slot whose guess would land past it, and `step()` throws on
//                    such a guess. A seam that did not know the limit would hand
//                    the slot a guess and end the round for every other slot too.
struct EngineRound {
    int slots = 0;
    const int64_t* positions = nullptr;
    const int* sequences = nullptr;  // upstream sequence IDs, in token order
    int64_t context_limit = 0;
};

struct BatchSeamStats {
    uint64_t rounds = 0;          // rounds that asked this seam for guesses
    uint64_t slots_asked = 0;      // slots that were offered to the source
    uint64_t slots_drafted = 0;    // slots that received a usable guess
    uint64_t slots_no_draft = 0;   // slots the source declined: the ordinary path
    uint64_t slots_refused = 0;    // slots refused before the source was asked
    uint64_t slots_bad_token = 0;  // slots or proposals outside the vocabulary
    uint64_t slots_context_full = 0;  // slots with no room for a second row
    uint64_t rows_cut = 0;         // proposals cut to the one row a step accepts
    std::string failure;           // why the last refusal happened, if any
};

// The largest slot count a round may state. It is not a device limit: it is the
// point past which a count is a bug in the caller rather than a service size, and
// truncating it silently would draft for the wrong slots.
constexpr int kBatchMaxSlots = 64;

class BatchSeam {
public:
    BatchSeam() = default;
    BatchSeam(const BatchSeam&) = delete;
    BatchSeam& operator=(const BatchSeam&) = delete;

    // Takes ownership of the source and pins the geometry a round must match.
    //
    // Refuses, with a named reason in `*why`, a null source, a slot count outside
    // 1..kBatchMaxSlots, and a vocabulary that cannot bound a token. A seam that
    // installed anyway would answer every round with guesses the step cannot use,
    // and the service would report that as a low acceptance rate.
    bool install(std::unique_ptr<DraftSource> source, int slots, int32_t vocab, std::string* why);

    // Index is the upstream sequence ID, and upstream numbers those `slot + 1`
    // (`main.cpp:1062`), so the IDs a round can carry are 1..slots-1. Install one
    // entry per engine slot space (`opt_.batch + 1`); index 0 is never selected and
    // may hold a source that is never asked, or nothing.
    // Every sequence owns a distinct source and its own prefix/history. Reinstall
    // when a sequence is recycled.
    bool install_sequences(std::vector<std::unique_ptr<DraftSource>> sources,
                           int32_t vocab, std::string* why);

    // Gives one live sequence a fresh source, for a slot the server has handed to
    // a different conversation.
    //
    // The ID is the upstream sequence number (1..slots-1). The reserved number 0 is
    // never a sequence, and a null source leaves that slot unable to draft while its
    // neighbours still do. Both are refused with a reason and change nothing: a
    // failed recycle must not cost the other slots their sources.
    //
    // The plan of the round under way is dropped: its rows were planned from the
    // source that just left, and replaying them through draft_many() would draft
    // one conversation's history into another's slot. `armed()` is deliberately
    // left alone - recycling a slot says nothing about whether the service accepts
    // this path, and clearing it would silently stop drafting everywhere.
    bool replace_sequence(int id, std::unique_ptr<DraftSource> source, std::string* why);

    bool installed() const noexcept { return source_ != nullptr || !sources_.empty(); }
    int slots() const noexcept { return slots_; }

    // States that the service accepts the cost described above. Off by default and
    // off after a refused install: an image that arms a seam it could not install
    // would answer `steps_guesses()` true and then produce no guess at all, which
    // is every round paying a `keep_step` for nothing.
    void arm(bool on) noexcept { armed_ = on && installed(); }
    bool armed() const noexcept { return armed_; }

    // Decides this round's rows, one per slot, and stores them for the two
    // questions the engine asks next. Every slot is visited in order; a slot with
    // no anchor, a source that returns nothing, and a proposal outside the
    // vocabulary all end as -1 in that slot and a counter, never as a token the
    // step would feed as a second row: an out-of-range id is read by the engine as
    // a token, so it corrupts both the row and the KV entry it writes.
    //
    // A round that states no slots, or more than the seam was installed for, is
    // refused whole. Drafting a prefix of it would leave the other slots on the
    // one-token path while reporting a working drafter.
    void plan_round(const SlotInput* in, int n, int max_rows);

    // The replacement for Engine::steps_guesses(): whether this round may allocate
    // a second row per slot. It cannot look at the round - it is called with no
    // arguments, before `draft_many()` - so it answers the only question it can
    // answer truthfully: has a service stated that it accepts the cost of this
    // path? False at every default, and false after a refused install.
    //
    // A round in which every slot then declines still spends one `keep_step()` with
    // `kept` all ones: `main.cpp:1172` calls it whenever `guessing` was true, and
    // that is upstream's decision, not this layer's. `keep_step` advances `pos_` by
    // one per slot and counts one token, which is what the one-row step already
    // did, so an all-declined round is not a lost round - but it is not free either.
    bool steps_guesses() const noexcept { return installed() && armed_; }

    // The replacement for Engine::draft_many(): plans this round from the anchors
    // it is handed, then writes one guess per slot, or -1 where there is none.
    //
    // It writes exactly `n` words and never more, so `guess` must hold at least
    // `n` - the engine resizes its array to the slot count before this call
    // (`main.cpp:1077`), which is what makes that true there. A caller that states
    // more slots than it has words hands this function a buffer it cannot check;
    // the -1 it writes last is then the write past the end. Nothing here can detect
    // that, so the contract is stated instead of defended.
    //
    // Planning here rather than in a separate step is what makes the seam reachable:
    // this is the call the engine makes, so the round's rows exist by the time they
    // are asked for. A caller that only wants the rules can still call
    // `plan_round()` directly; `draft_many` calls it itself either way.
    void draft_many(const SlotInput* in, int n, int32_t* guess, int max_rows);

    // The same round, stated the way the engine states it: one token per slot,
    // per-sequence positions, and the context limit a second row must fit under.
    // Sequence-local installations require a sequence ID per input. IDs are
    // validated for range and uniqueness before any source is called. Each
    // source's prefix storage must also be independent, and must be replaced
    // when its sequence is recycled. Single-source installations refuse n > 1.
    //
    // A round whose stated slot space differs from the one the seam was installed
    // for is refused whole. That is not a size check for its own sake: `slots` is
    // `opt_.batch + 1`, so a mismatch means the seam was installed for a different
    // engine than the one asking, and drafting a prefix of it would report a
    // working drafter for a service whose rows this seam does not describe.
    //
    // A slot whose guess would start past `context_limit` keeps the ordinary
    // one-row path and is counted separately from a slot the source declined.
    // Upstream declines it the same way; the difference is that a seam which
    // missed the rule would hand `step()` a guess it throws on.
    void plan_engine_round(const int32_t* tokens, int n, const EngineRound& round);

    // `draft_many()` for a round stated as the engine states it. Writes exactly
    // `n` words, all -1 when the round was refused, so a refused round leaves the
    // engine on its official path instead of on a stale row.
    void draft_many_engine(const int32_t* tokens, int n, const EngineRound& round, int32_t* guess);

    const BatchSeamStats& stats() const noexcept { return stats_; }

private:
    std::unique_ptr<DraftSource> source_;
    std::vector<std::unique_ptr<DraftSource>> sources_;
    const int* round_sequences_ = nullptr;  // valid only during plan_round()
    int slots_ = 0;
    int32_t vocab_ = 0;
    BatchSeamStats stats_;
    std::vector<int32_t> pending_;  // one row per slot of the current round
    std::vector<SlotInput> round_;  // plan_engine_round()'s translation of a round
    int planned_rows_ = 0;          // slots that received a guess
    bool planned_ = false;          // plan_round() ran for the current round
    bool armed_ = false;            // the service accepted the cost of this path
};

}  // namespace dflash2
}  // namespace herd
