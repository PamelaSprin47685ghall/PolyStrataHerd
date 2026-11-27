// Tests of the per-sequence proposal state, without an engine or a GPU.
#include <dflash2/state.hpp>

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(condition)                                                                  \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(condition)) {                                                               \
            ++g_failures;                                                                 \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition); \
        }                                                                                 \
    } while (0)

using herd::dflash2::CandidatePrefix;
using herd::dflash2::RejectReason;
using herd::dflash2::SequenceKey;
using herd::dflash2::SequenceState;

constexpr uint64_t kEngine = 0xabc;
constexpr int      kSeq    = 3;

SequenceKey key_of(const SequenceState& state) { return state.key(); }

CandidatePrefix proposal(int32_t anchor, int count) {
    CandidatePrefix p;
    p.anchor = anchor;
    // Candidates are the tokens immediately after the anchor.
    for (int i = 0; i < count; ++i) p.candidates.push_back(anchor + 1 + i);
    return p;
}

void commit_full_prefix() {
    SequenceState s({kEngine, kSeq, 7});
    CHECK(s.begin(key_of(s), proposal(1000, 7)) == RejectReason::None);
    CHECK(s.pending());
    CHECK(s.commit(key_of(s), 7) == RejectReason::None);
    CHECK(!s.pending());
    CHECK(s.committed_rows() == 8);
    CHECK(s.last_committed() == 1007);
    CHECK(s.history().size() == 8);
    CHECK(s.history().front() == 1000);
    CHECK(s.history().back() == 1007);
    // The committed bytes are the anchor and the accepted candidates in order.
    bool ordered = true;
    for (size_t i = 0; i < s.history().size(); ++i)
        ordered = ordered && s.history()[i] == static_cast<int32_t>(1000 + i);
    CHECK(ordered);
}

void commit_partial_prefix() {
    SequenceState s({kEngine, kSeq, 1});
    CHECK(s.begin(key_of(s), proposal(10, 7)) == RejectReason::None);
    CHECK(s.commit(key_of(s), 3) == RejectReason::None);
    CHECK(s.committed_rows() == 4);
    CHECK(s.last_committed() == 13);
    CHECK(s.history().size() == 4);
    CHECK(s.history()[3] == 13);
}

void commit_anchor_only() {
    SequenceState s({kEngine, kSeq, 1});
    CHECK(s.begin(key_of(s), proposal(42, 7)) == RejectReason::None);
    CHECK(s.commit(key_of(s), 0) == RejectReason::None);
    CHECK(s.committed_rows() == 1);
    CHECK(s.last_committed() == 42);
    CHECK(s.history().size() == 1);
}

void empty_proposal_is_refused() {
    SequenceState s({kEngine, kSeq, 1});
    CandidatePrefix p;
    p.anchor = 5;
    CHECK(s.begin(key_of(s), p) == RejectReason::Empty);
    CHECK(!s.pending());
    CHECK(s.committed_rows() == 0);
}

void too_many_candidates_are_refused() {
    SequenceState s({kEngine, kSeq, 1});
    CHECK(s.begin(key_of(s), proposal(1, 8)) == RejectReason::TooMany);
    CHECK(!s.pending());
    // The same object accepts seven.
    CHECK(s.begin(key_of(s), proposal(1, 7)) == RejectReason::None);
}

void double_begin_is_refused() {
    SequenceState s({kEngine, kSeq, 1});
    CHECK(s.begin(key_of(s), proposal(1, 3)) == RejectReason::None);
    CHECK(s.begin(key_of(s), proposal(2, 3)) == RejectReason::Busy);
    // The first proposal survives.
    CHECK(s.proposal().anchor == 1);
}

void stale_epoch_is_refused_without_mutation() {
    SequenceState s({kEngine, kSeq, 5});
    CHECK(s.begin(key_of(s), proposal(1, 7)) == RejectReason::None);
    SequenceKey stale{kEngine, kSeq, 4};
    CHECK(s.begin(stale, proposal(9, 1)) == RejectReason::StaleKey);
    CHECK(s.commit(stale, 1) == RejectReason::StaleKey);
    CHECK(s.abort(stale) == RejectReason::StaleKey);
    CHECK(s.pending());
    CHECK(s.proposal().anchor == 1);
    CHECK(s.committed_rows() == 0);
}

void other_sequence_or_engine_is_refused() {
    SequenceState s({kEngine, kSeq, 1});
    CHECK(s.begin(key_of(s), proposal(1, 2)) == RejectReason::None);
    CHECK(s.commit({kEngine, kSeq + 1, 1}, 1) == RejectReason::StaleKey);
    CHECK(s.commit({kEngine + 1, kSeq, 1}, 1) == RejectReason::StaleKey);
    CHECK(s.commit(key_of(s), 1) == RejectReason::None);
    CHECK(s.committed_rows() == 2);
}

void invalid_count_changes_nothing() {
    SequenceState s({kEngine, kSeq, 1});
    CHECK(s.begin(key_of(s), proposal(1, 3)) == RejectReason::None);
    CHECK(s.commit(key_of(s), -1) == RejectReason::InvalidCount);
    CHECK(s.commit(key_of(s), 4) == RejectReason::InvalidCount);
    CHECK(s.pending());
    CHECK(s.committed_rows() == 0);
    CHECK(s.commit(key_of(s), 3) == RejectReason::None);
}

void commit_and_abort_without_proposal() {
    SequenceState s({kEngine, kSeq, 1});
    CHECK(s.commit(key_of(s), 0) == RejectReason::NoProposal);
    CHECK(s.abort(key_of(s)) == RejectReason::NoProposal);
    CHECK(s.committed_rows() == 0);
}

void abort_keeps_committed_state() {
    SequenceState s({kEngine, kSeq, 1});
    CHECK(s.begin(key_of(s), proposal(7, 7)) == RejectReason::None);
    CHECK(s.commit(key_of(s), 2) == RejectReason::None);
    CHECK(s.begin(key_of(s), proposal(9, 7)) == RejectReason::None);
    CHECK(s.abort(key_of(s)) == RejectReason::None);
    CHECK(!s.pending());
    CHECK(s.committed_rows() == 3);
    CHECK(s.last_committed() == 9);
    // A fresh proposal is possible after abort, and it is the one that counts.
    CHECK(s.begin(key_of(s), proposal(20, 1)) == RejectReason::None);
    CHECK(s.commit(key_of(s), 1) == RejectReason::None);
    CHECK(s.last_committed() == 21);
}

void rebind_kills_pending_and_advances_epoch() {
    SequenceState s({kEngine, kSeq, 2});
    CHECK(s.begin(key_of(s), proposal(1, 7)) == RejectReason::None);
    const SequenceKey before = key_of(s);
    s.rebind(kEngine, 9);
    CHECK(s.key() != before);
    CHECK(s.key().epoch == before.epoch + 1);
    CHECK(s.key().sequence == 9);
    CHECK(!s.pending());
    CHECK(s.committed_rows() == 0);
    // The old proposal can no longer be committed.
    CHECK(s.commit(before, 1) == RejectReason::StaleKey);
    // The new identity works.
    CHECK(s.begin(key_of(s), proposal(1, 7)) == RejectReason::None);
    CHECK(s.commit(key_of(s), 1) == RejectReason::None);
}

void reset_clears_and_advances_epoch() {
    SequenceState s({kEngine, kSeq, 0});
    CHECK(s.begin(key_of(s), proposal(1, 3)) == RejectReason::None);
    CHECK(s.commit(key_of(s), 3) == RejectReason::None);
    const SequenceKey before = key_of(s);
    CHECK(s.committed_rows() == 4);
    s.reset(kEngine, kSeq);
    CHECK(s.key() != before);
    CHECK(s.key().epoch == before.epoch + 1);
    CHECK(s.committed_rows() == 0);
    CHECK(s.history().empty());
    CHECK(!s.pending());
    CHECK(s.commit(before, 0) == RejectReason::StaleKey);
}

void copy_carries_only_committed_state() {
    SequenceState src({kEngine, kSeq, 4});
    CHECK(src.begin(key_of(src), proposal(50, 7)) == RejectReason::None);
    CHECK(src.commit(key_of(src), 2) == RejectReason::None);
    CHECK(src.begin(key_of(src), proposal(99, 7)) == RejectReason::None);   // left pending

    SequenceState dst({kEngine, kSeq + 1, 0});
    dst.copy_committed_from(src, 11);
    CHECK(dst.key().engine == kEngine);
    CHECK(dst.key().sequence == kSeq + 1);   // identity is the destination's
    CHECK(dst.key().epoch == 11);
    CHECK(!dst.pending());                    // a proposal is not copied
    CHECK(dst.committed_rows() == src.committed_rows());
    CHECK(dst.last_committed() == src.last_committed());
    CHECK(dst.history() == src.history());
    // The source keeps its own pending proposal.
    CHECK(src.pending());
    // And the source's proposal cannot be committed into the copy.
    CHECK(dst.commit(key_of(src), 1) == RejectReason::StaleKey);
}

void sequences_are_independent() {
    SequenceState a({kEngine, 0, 1});
    SequenceState b({kEngine, 1, 1});
    CHECK(a.begin(key_of(a), proposal(1, 7)) == RejectReason::None);
    CHECK(b.begin(key_of(b), proposal(2, 7)) == RejectReason::None);
    CHECK(b.commit(key_of(b), 5) == RejectReason::None);
    CHECK(a.pending());
    CHECK(a.committed_rows() == 0);
    CHECK(a.commit(key_of(a), 2) == RejectReason::None);
    CHECK(a.last_committed() == 3);
    CHECK(b.last_committed() == 7);
}

void history_is_bounded() {
    SequenceState s({kEngine, kSeq, 1}, 7, 3);
    CHECK(s.begin(key_of(s), proposal(1, 7)) == RejectReason::None);
    CHECK(s.commit(key_of(s), 7) == RejectReason::None);   // 8 rows, limit 3
    CHECK(s.history().size() == 3);
    CHECK(s.committed_rows() == 8);
    CHECK(s.last_committed() == 8);
    CHECK(s.history().back() == 8);
}

void invalid_bounds_are_refused() {
    bool threw = false;
    try {
        SequenceState rejected({kEngine, kSeq, 1}, 0, 32);
        (void) rejected;
    } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try {
        SequenceState rejected({kEngine, kSeq, 1}, 7, 0);
        (void) rejected;
    } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

void copy_respects_destination_history_limit() {
    SequenceState src({kEngine, kSeq, 4}, 7, 32);
    CHECK(src.begin(key_of(src), proposal(1, 7)) == RejectReason::None);
    CHECK(src.commit(key_of(src), 7) == RejectReason::None);
    CHECK(src.history().size() == 8);
    SequenceState dst({kEngine, kSeq + 1, 2}, 7, 3);
    dst.copy_committed_from(src, 9);
    // The copy may not keep more history than its own limit allows.
    CHECK(dst.history().size() == 3);
    CHECK(dst.committed_rows() == 8);
    CHECK(dst.last_committed() == 8);
    CHECK(dst.history().back() == 8);
    CHECK(dst.history().front() == 6);
}

void commit_retires_the_key() {
    SequenceState s({kEngine, kSeq, 0});
    CHECK(s.begin(key_of(s), proposal(1, 3)) == RejectReason::None);
    const SequenceKey old = key_of(s);
    CHECK(s.commit(old, 2) == RejectReason::None);
    // The committed history is a new version. A handle for the previous one
    // must not start another proposal (ABA).
    CHECK(s.key() != old);
    CHECK(s.key().epoch == old.epoch + 1);
    CHECK(s.begin(old, proposal(9, 1)) == RejectReason::StaleKey);
    CHECK(s.begin(key_of(s), proposal(9, 1)) == RejectReason::None);
    CHECK(!s.pending() || s.proposal().anchor == 9);
}

void abort_retires_the_key() {
    SequenceState s({kEngine, kSeq, 0});
    CHECK(s.begin(key_of(s), proposal(7, 3)) == RejectReason::None);
    const SequenceKey old = key_of(s);
    CHECK(s.abort(old) == RejectReason::None);
    CHECK(s.key() != old);
    CHECK(s.begin(old, proposal(8, 1)) == RejectReason::StaleKey);
    CHECK(s.commit(old, 0) == RejectReason::StaleKey);
    // Only the retired key is refused; the current one works and has not
    // inherited the discarded proposal.
    CHECK(s.begin(key_of(s), proposal(8, 1)) == RejectReason::None);
    CHECK(s.commit(key_of(s), 0) == RejectReason::None);
    CHECK(s.last_committed() == 8);
}

void copy_cannot_reuse_an_epoch() {
    SequenceState src({kEngine, kSeq, 3});
    CHECK(src.begin(key_of(src), proposal(1, 2)) == RejectReason::None);
    CHECK(src.commit(key_of(src), 2) == RejectReason::None);
    SequenceState dst({kEngine, kSeq + 1, 5});
    CHECK(dst.begin(key_of(dst), proposal(4, 1)) == RejectReason::None);
    const SequenceKey before = dst.key();
    const auto before_rows = dst.committed_rows();
    bool refused = false;
    try { dst.copy_committed_from(src, 5); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
    refused = false;
    try { dst.copy_committed_from(src, 4); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
    // A refused copy changes nothing: even its pending proposal survives.
    CHECK(dst.key() == before);
    CHECK(dst.committed_rows() == before_rows);
    CHECK(dst.pending());
    // Advancing the epoch creates the only name a copy may take.
    dst.copy_committed_from(src, 6);
    CHECK(dst.key().epoch == 6);
    CHECK(!dst.pending());
    CHECK(dst.committed_rows() == src.committed_rows());
    CHECK(dst.commit(before, 0) == RejectReason::StaleKey);
}

void exhausted_epoch_fails_closed() {
    constexpr uint64_t last = std::numeric_limits<uint64_t>::max();
    SequenceState s({kEngine, kSeq, last});
    CHECK(s.begin(key_of(s), proposal(1, 1)) == RejectReason::None);
    const SequenceKey before = s.key();
    bool threw = false;
    try { s.rebind(kEngine, kSeq + 1); } catch (const std::overflow_error&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { s.reset(kEngine, kSeq); } catch (const std::overflow_error&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { s.commit(key_of(s), 1); } catch (const std::overflow_error&) { threw = true; }
    CHECK(threw);
    // No failed operation may wrap the epoch or consume the pending proposal.
    CHECK(s.key() == before);
    CHECK(s.pending());
    CHECK(s.committed_rows() == 0);
}

void reject_reasons_have_names() {
    for (RejectReason r : {RejectReason::None, RejectReason::StaleKey, RejectReason::Busy,
                           RejectReason::Empty, RejectReason::TooMany,
                           RejectReason::InvalidCount, RejectReason::NoProposal}) {
        const std::string text = herd::dflash2::to_string(r);
        CHECK(!text.empty());
        CHECK(text != "unknown");
    }
}

} // namespace

int main() {
    commit_full_prefix();
    commit_partial_prefix();
    commit_anchor_only();
    empty_proposal_is_refused();
    too_many_candidates_are_refused();
    double_begin_is_refused();
    stale_epoch_is_refused_without_mutation();
    other_sequence_or_engine_is_refused();
    invalid_count_changes_nothing();
    commit_and_abort_without_proposal();
    abort_keeps_committed_state();
    rebind_kills_pending_and_advances_epoch();
    reset_clears_and_advances_epoch();
    copy_carries_only_committed_state();
    sequences_are_independent();
    history_is_bounded();
    invalid_bounds_are_refused();
    copy_respects_destination_history_limit();
    commit_retires_the_key();
    abort_retires_the_key();
    copy_cannot_reuse_an_epoch();
    exhausted_epoch_fails_closed();
    reject_reasons_have_names();

    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures) {
        std::fprintf(stderr, "dflash2 state tests FAILED\n");
        return 1;
    }
    std::printf("dflash2 state tests passed\n");
    return 0;
}
