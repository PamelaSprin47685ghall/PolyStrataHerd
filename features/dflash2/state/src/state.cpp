#include <dflash2/state.hpp>

#include <limits>
#include <stdexcept>
#include <utility>

namespace herd::dflash2 {
namespace {

// Every committed-history change retires the current epoch. Reusing a value
// would let a handle from an earlier proposal name the same state (ABA), so
// the last value is refused rather than wrapped to zero.
uint64_t retired_epoch(uint64_t current) {
    if (current == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("DFlash2 sequence state: epoch exhausted");
    return current + 1;
}

}  // namespace

const char* to_string(RejectReason reason) {
    switch (reason) {
    case RejectReason::None:         return "none";
    case RejectReason::StaleKey:     return "stale key";
    case RejectReason::Busy:         return "proposal pending";
    case RejectReason::Empty:        return "no candidates";
    case RejectReason::TooMany:      return "too many candidates";
    case RejectReason::InvalidCount: return "accepted count out of range";
    case RejectReason::NoProposal:   return "no pending proposal";
    }
    return "unknown";
}

SequenceState::SequenceState(SequenceKey key, int max_guesses, int history_limit)
    : key_(key), max_guesses_(max_guesses), history_limit_(history_limit) {
    // A zero or negative bound is a caller bug, not a request for one: clamping
    // it silently would hide the mistake until a proposal was wrongly refused.
    if (max_guesses_ <= 0 || history_limit_ <= 0)
        throw std::invalid_argument("DFlash2 sequence state: bounds must be positive");
}

RejectReason SequenceState::begin(const SequenceKey& caller, CandidatePrefix proposal) {
    if (caller != key_) return RejectReason::StaleKey;
    if (pending_) return RejectReason::Busy;
    if (proposal.candidates.empty()) return RejectReason::Empty;
    if (static_cast<int>(proposal.candidates.size()) > max_guesses_) return RejectReason::TooMany;
    pending_proposal_ = std::move(proposal);
    pending_ = true;
    return RejectReason::None;
}

RejectReason SequenceState::commit(const SequenceKey& caller, int accepted) {
    if (caller != key_) return RejectReason::StaleKey;
    if (!pending_) return RejectReason::NoProposal;
    if (accepted < 0 || accepted > static_cast<int>(pending_proposal_.candidates.size()))
        return RejectReason::InvalidCount;
    // Compute the next epoch before mutating, so an exhausted epoch leaves the
    // pending proposal and committed history untouched.
    const uint64_t next_epoch = retired_epoch(key_.epoch);
    record(pending_proposal_.anchor);
    for (int i = 0; i < accepted; ++i) record(pending_proposal_.candidates[static_cast<size_t>(i)]);
    committed_ += 1 + accepted;
    drop_proposal();
    key_.epoch = next_epoch;
    return RejectReason::None;
}

RejectReason SequenceState::abort(const SequenceKey& caller) {
    if (caller != key_) return RejectReason::StaleKey;
    if (!pending_) return RejectReason::NoProposal;
    const uint64_t next_epoch = retired_epoch(key_.epoch);
    drop_proposal();
    // A discarded proposal's epoch must not be reused for the next one.
    key_.epoch = next_epoch;
    return RejectReason::None;
}

void SequenceState::rebind(uint64_t engine, int sequence) {
    const uint64_t next_epoch = retired_epoch(key_.epoch);
    key_.engine = engine;
    key_.sequence = sequence;
    key_.epoch = next_epoch;
    drop_proposal();
}

void SequenceState::reset(uint64_t engine, int sequence) {
    const uint64_t next_epoch = retired_epoch(key_.epoch);
    key_.engine = engine;
    key_.sequence = sequence;
    key_.epoch = next_epoch;
    drop_proposal();
    committed_ = 0;
    last_ = 0;
    history_.clear();
}

void SequenceState::copy_committed_from(const SequenceState& source, uint64_t epoch) {
    // A copy creates another committed-history version. An epoch already used
    // by this sequence would be an ABA name for old proposal handles, so refuse
    // it before touching any state.
    if (epoch <= key_.epoch)
        throw std::invalid_argument("DFlash2 sequence state: copy epoch must advance");
    // The identity stays this object's; the epoch is the caller's, so a
    // proposal made for the source can never be committed here either.
    drop_proposal();
    committed_ = source.committed_;
    last_ = source.last_;
    history_ = source.history_;
    // The source may keep a longer diagnostic history than this sequence does.
    if (static_cast<int>(history_.size()) > history_limit_)
        history_.erase(history_.begin(), history_.begin() + (history_.size() - static_cast<size_t>(history_limit_)));
    key_.epoch = epoch;
}

void SequenceState::record(int32_t token) {
    last_ = token;
    history_.push_back(token);
    if (static_cast<int>(history_.size()) > history_limit_)
        history_.erase(history_.begin(), history_.begin() + (history_.size() - static_cast<size_t>(history_limit_)));
}

void SequenceState::drop_proposal() {
    pending_ = false;
    pending_proposal_ = CandidatePrefix{};
}

} // namespace herd::dflash2
