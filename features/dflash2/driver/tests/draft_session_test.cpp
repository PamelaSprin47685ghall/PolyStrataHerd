#include <dflash2/draft_session.hpp>
#include <cstdio>
#include <stdexcept>
#include <vector>
using namespace herd::dflash2;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

struct Target : TargetWindow {
    int64_t pos = 0, limit = 4096;
    int max_window_ = 8;
    std::vector<int32_t> ends, picks, window_tokens;
    std::vector<int32_t> history;
    int64_t position() const override { return pos; }
    int64_t max_context() const override { return limit; }
    int max_window() const override { return max_window_; }
    void window(const int32_t* p, int n) override { window_tokens.assign(p, p + n); }
    int32_t pick(int row) override { return picks.at(size_t(row)); }
    void keep(int n) override { pos += n; }
    bool accepted(int32_t token) override { history.push_back(token); return true; }
    bool is_end(int32_t token) const override {
        for (const int32_t e : ends) if (e == token) return true;
        return false;
    }
};

// Records the rows it was offered, so a test can prove the session cut a guess
// before it reached the window rather than after the target refused it.
struct Source : DraftSource {
    std::vector<int32_t> answer;
    int seen_rows = -1, calls = 0;
    int64_t seen_position = -1;
    std::vector<int32_t> propose(int32_t, int64_t position, int max_rows) override {
        ++calls;
        seen_position = position;
        seen_rows = max_rows;
        std::vector<int32_t> out(answer);
        if (int(out.size()) > max_rows) out.resize(size_t(max_rows));
        return out;
    }
};
}

int main() {
    // A source cannot claim more rows than the context has left: the guess is
    // cut before verify() sizes its window, so the window holds anchor + 2.
    {
        Target t;
        t.pos = 9; t.limit = 12;             // room = 2
        t.picks = {7};
        WindowDriver d(t);
        Source s; s.answer = {1, 2, 3, 4, 5, 6, 7};
        DraftSession session(d, s, 7);
        const StepOutcome o = session.step(0);
        check(s.seen_rows == 2, "source is told the room, not the block capacity");
        check(s.seen_position == 9, "source sees the anchor's position");
        check(o.proposed == 2, "proposed counts what the source returned");
        check(t.window_tokens.size() == 3, "window holds anchor plus the two rows that fit");
        check(t.pos == 10, "only the anchor is committed when no guess matched");
        check(o.accepted == 0 && o.next_token == 7, "no match commits the anchor only");
    }
    // No draft model: the session still makes progress one token at a time.
    {
        Target t;
        t.picks = {42};
        WindowDriver d(t);
        Source s;                            // empty answer
        DraftSession session(d, s, 7);
        const StepOutcome o = session.step(5);
        check(o.proposed == 0 && o.accepted == 0, "empty proposal is a plain step");
        check(t.window_tokens == std::vector<int32_t>{5}, "window is the anchor alone");
        check(o.next_token == 42 && !o.finished, "the anchor's own successor is returned");
    }
    // The last slot of the context: an anchor-only window still commits.
    {
        Target t;
        t.pos = 10; t.limit = 11;
        t.picks = {3};
        WindowDriver d(t);
        Source s; s.answer = {1, 2};
        DraftSession session(d, s, 7);
        const StepOutcome o = session.step(0);
        check(s.calls == 0, "no source call when the context has no room for a guess");
        check(t.window_tokens == std::vector<int32_t>{0}, "only the anchor is evaluated");
    }
    // Beyond the context: nothing can be evaluated, and no window is opened.
    {
        Target t;
        t.pos = 11; t.limit = 11;
        t.picks = {3};
        WindowDriver d(t);
        Source s;
        DraftSession session(d, s, 7);
        const StepOutcome o = session.step(0);
        check(o.finished, "a full context ends the step without a window");
        check(t.window_tokens.empty(), "no window was opened");
        check(o.already_shown, "the anchor was already shown; it must not be emitted again");
    }
    // The target's own capacity binds harder than the block's: verify() refuses
    // a guess count that does not leave room for the anchor, so the session cuts
    // to capacity - 1 instead of letting the window throw.
    {
        Target t;
        t.max_window_ = 4;
        t.picks = {9};
        WindowDriver d(t);
        Source s; s.answer = {1, 2, 3, 4, 5, 6, 7};
        DraftSession session(d, s, 7);
        const StepOutcome o = session.step(0);
        check(s.seen_rows == 3, "the source is told the target's room, not the block capacity");
        check(o.proposed == 3, "the proposal is cut to the target's capacity");
        check(t.window_tokens.size() == 4, "window holds the anchor plus capacity - 1 guesses");
    }
    // A target with no row to give is refused before an anchor is committed.
    {
        Target t;
        t.max_window_ = 0;
        WindowDriver d(t);
        Source s;
        DraftSession session(d, s, 7);
        bool threw = false;
        try { session.step(0); } catch (const std::logic_error&) { threw = true; }
        check(threw, "a target that holds no row is refused");
        check(t.window_tokens.empty(), "no window was opened on a refused target");
    }
    // A matched guess is committed with the anchor, and the target's own next
    // token is returned rather than the guess.
    {
        Target t;
        t.picks = {11, 12, 99};
        WindowDriver d(t);
        Source s; s.answer = {11, 12, 13};
        DraftSession session(d, s, 7);
        const StepOutcome o = session.step(10);
        check(o.accepted == 2, "both guesses matched");
        check(o.next_token == 99, "the first unmatched token comes from the target");
        check(t.pos == 3, "anchor and both guesses are committed");
    }
    // Capacity is refused, not clamped: a caller that asks for a window the
    // driver cannot accept learns at construction, not at the first step.
    {
        Target t;
        WindowDriver d(t);
        Source s;
        bool threw = false;
        try { DraftSession session(d, s, 8); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "max_rows above the window limit is refused");
        threw = false;
        try { DraftSession session(d, s, 0); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "max_rows below one is refused");
    }
    if (failures) return 1;
    std::puts("dflash2 draft session: all checks passed");
    return 0;
}
