// dflash2/state.hpp — per-sequence proposal state, independent of the engine.
//
// The drafter proposes up to seven tokens after one anchor token. The target
// model then verifies them. Only the longest accepted prefix may be committed,
// and every mutation names the sequence, engine instance and generation epoch
// it belongs to. A proposal from a stale epoch, another sequence or another
// engine is refused with no mutation at all: a cancelled request, a rebound
// slot or a copied conversation must never let an old proposal be committed.
//
// This file has no dependency on the engine, a GPU or the GGUF loader, so the
// commit/rollback rules can be tested without running a model.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace herd::dflash2 {

/// The identity a mutation must present. `epoch` advances whenever the
/// sequence's committed history stops being the one a proposal was made for.
struct SequenceKey {
    uint64_t engine = 0;
    int      sequence = 0;
    uint64_t epoch = 0;

    bool operator==(const SequenceKey& other) const noexcept {
        return engine == other.engine && sequence == other.sequence && epoch == other.epoch;
    }
    bool operator!=(const SequenceKey& other) const noexcept { return !(*this == other); }
};

/// Up to seven drafted tokens after one anchor, and how many the target model
/// accepted. `accepted == 0` means the first candidate was rejected: only the
/// anchor token is committed.
struct CandidatePrefix {
    int32_t              anchor = 0;
    std::vector<int32_t> candidates;
};

enum class RejectReason {
    None,
    StaleKey,        ///< engine, sequence or epoch does not match
    Busy,            ///< a proposal of this epoch is still pending
    Empty,           ///< no candidates were supplied
    TooMany,         ///< more than max_guesses() candidates
    InvalidCount,    ///< accepted outside [0, candidates.size()]
    NoProposal,      ///< accept/abort without a pending proposal
};

const char* to_string(RejectReason reason);

/// One sequence's proposal state. Not thread-safe: the engine owns each
/// sequence on one thread at a time and must serialize calls per sequence.
class SequenceState {
public:
    /// `max_guesses` bounds the candidates of one proposal; `history_limit`
    /// bounds the committed history kept for inspection. Either bound must be
    /// positive: a non-positive value is refused with std::invalid_argument
    /// rather than silently clamped, so a caller's mistake surfaces at the
    /// boundary instead of as a proposal refused much later. The history is
    /// diagnostic; it never feeds inference, and copy_committed_from() trims it
    /// to the destination's own limit.
    explicit SequenceState(SequenceKey key, int max_guesses = 7, int history_limit = 32);

    const SequenceKey& key() const noexcept { return key_; }
    int  max_guesses() const noexcept { return max_guesses_; }
    bool pending() const noexcept { return pending_; }
    /// Tokens committed so far, anchor and accepted candidates included.
    int64_t committed_rows() const noexcept { return committed_; }
    /// The most recently committed token, or the initial position's token.
    int32_t last_committed() const noexcept { return last_; }
    /// The current anchor and candidates while a proposal is pending.
    const CandidatePrefix& proposal() const noexcept { return pending_proposal_; }
    /// The committed history, oldest first, at most history_limit() entries.
    const std::vector<int32_t>& history() const noexcept { return history_; }
    int history_limit() const noexcept { return history_limit_; }

    /// Start a proposal. Fails with StaleKey, Busy, Empty or TooMany.
    /// `key()` is the identity a later commit or abort must present.
    RejectReason begin(const SequenceKey& caller, CandidatePrefix proposal);

    /// Commit the longest accepted prefix: `accepted` candidates after the
    /// anchor. `0` commits the anchor alone. Fails with StaleKey, NoProposal
    /// or InvalidCount; on any failure nothing changes and a pending proposal
    /// stays pending, so a caller can retry with a corrected count. Success
    /// retires the key: a later call must use the new key().
    RejectReason commit(const SequenceKey& caller, int accepted);

    /// Drop a pending proposal without touching committed state. A proposal
    /// that is already absent is reported as NoProposal. Success retires the
    /// key, so a request cancelled here cannot be resumed under an old handle.
    RejectReason abort(const SequenceKey& caller);

    /// Bind the sequence to a new identity, as a parked or reused slot does.
    /// Committed history and position are kept; any pending proposal is
    /// dropped and the epoch advances, so it can never be committed. Throws
    /// std::overflow_error when the epoch is exhausted, before any change.
    void rebind(uint64_t engine, int sequence);

    /// Start a fresh conversation: history and position clear, the epoch
    /// advances, any pending proposal dies. Throws std::overflow_error when
    /// the epoch is exhausted, before any change.
    void reset(uint64_t engine, int sequence);

    /// Continue from another sequence's committed state (a forked session).
    /// The source's pending proposal is deliberately not copied: a proposal
    /// belongs to the sequence that made it. `epoch` must be greater than this
    /// sequence's current epoch; otherwise std::invalid_argument is thrown and
    /// nothing changes. The caller mints it from the engine's generation, not
    /// from the source's epoch, so a reused sequence cannot replay old names.
    void copy_committed_from(const SequenceState& source, uint64_t epoch);

private:
    void record(int32_t token);
    void drop_proposal();

    SequenceKey    key_;
    int            max_guesses_ = 7;
    int            history_limit_ = 32;
    bool           pending_ = false;
    CandidatePrefix pending_proposal_;
    int64_t        committed_ = 0;
    int32_t        last_ = 0;
    std::vector<int32_t> history_;
};

} // namespace herd::dflash2
