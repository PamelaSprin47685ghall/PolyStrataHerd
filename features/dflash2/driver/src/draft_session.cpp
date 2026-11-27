#include <dflash2/draft_session.hpp>
#include <stdexcept>

namespace herd::dflash2 {
namespace {
// One window carries the anchor plus at most seven guesses.
constexpr int kMaxWindowGuesses = 7;
}

DraftSession::DraftSession(WindowDriver& driver, DraftSource& source, int max_rows)
    : driver_(driver), source_(source), max_rows_(max_rows) {
    if (max_rows < 1 || max_rows > kMaxWindowGuesses)
        throw std::invalid_argument("dflash2 draft session: max_rows must be 1..7");
}

StepOutcome DraftSession::step(int32_t anchor) {
    if (driver_.poisoned()) throw std::logic_error("dflash2 draft session: binding is poisoned");
    const int64_t position = driver_.target().position();
    const int64_t limit = driver_.target().max_context();
    if (position < 0 || limit < position)
        throw std::invalid_argument("dflash2 draft session: invalid position");
    // A full context cannot hold even the anchor's row, so no window can be
    // opened. The anchor is the token the caller already has; returning it as
    // an unshown next_token would make the caller emit it twice.
    const int64_t room = limit - position - 1;
    if (room < 0) return StepOutcome{0, anchor, true, true, 0};

    // verify() sizes its window as anchor + guesses, so a guess is cut by the
    // target's own capacity as well as by this session's block. A target that
    // cannot hold one row has no usable window at all: stop rather than let
    // verify() throw after the caller has committed an anchor.
    const int max_window = driver_.target().max_window();
    if (max_window < 1) throw std::logic_error("dflash2 draft session: target window holds no row");
    int rows = max_rows_;
    if (rows > max_window - 1) rows = max_window - 1;
    if (int64_t(rows) > room) rows = int(room);
    std::vector<int32_t> candidates;
    // A source is queried even at zero rows so it can decide for itself; but
    // nothing it returns can be used, and asking would only cost a forward.
    if (rows >= 1) candidates = source_.propose(anchor, position, rows);
    const int proposed = int(candidates.size());
    if (proposed > rows) candidates.resize(rows);
    // A guess equal to the anchor can still match, but the window's row order
    // is what decides; the session passes it through unchanged.
    const Verification v = driver_.verify(anchor, candidates);
    return StepOutcome{v.accepted, v.next_token, v.finished, v.already_shown, proposed};
}
}
