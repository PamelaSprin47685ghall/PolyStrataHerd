#include <dflash2/window_driver.hpp>
#include <stdexcept>
#include <vector>
#include <cstdio>
using namespace herd::dflash2;
void check(bool b) { if (!b) throw std::runtime_error("window driver test failed"); }
struct Target : TargetWindow {
    int64_t pos = 10, limit = 100;
    int kept = 0, windows = 0, fail_pick = -1, stop_after = -1;
    std::vector<int32_t> ends;
    std::vector<int32_t> inputs, picks;
    // What the sampler's history held at each pick, and what the driver pushed
    // into it: pick(n) must see every guess accepted before it.
    std::vector<size_t> seen;
    std::vector<int32_t> history;
    bool is_end(int32_t t) const override {
        for (const int32_t e : ends) if (e == t) return true;
        return false;
    }
    int64_t position() const override { return pos; }
    int64_t max_context() const override { return limit; }
    int max_window() const override { return 8; }
    void window(const int32_t* p, int n) override { inputs.assign(p, p+n); ++windows; }
    int32_t pick(int row) override { seen.push_back(history.size()); if (row == fail_pick) throw std::runtime_error("pick failed"); return picks.at(row); }
    bool accepted(int32_t token) override { history.push_back(token); return int(history.size()) != stop_after; }
    void keep(int n) override { kept = n; pos += n; }
};
int main() {
    Target t; WindowDriver d(t);
    t.picks = {2,3,9}; auto a = d.verify(1, {2,3,4});
    check(a.accepted == 2 && a.next_token == 9 && t.kept == 3 && t.pos == 13);
    check((t.inputs == std::vector<int32_t>{1,2,3,4}));
    // The driver must show each accepted guess to the sampler before it picks
    // the row that follows; otherwise a penalty sampler scores row i+1 against
    // a history missing the guess accepted at row i.
    check((t.history == std::vector<int32_t>{2,3}));
    check((t.seen == std::vector<size_t>{0,1,2}));
    t.picks = {6,7}; auto b = d.verify(5, {6});
    check(b.accepted == 1 && b.next_token == 7 && t.kept == 2);
    t.picks = {99}; auto c = d.verify(8, {9});
    check(c.accepted == 0 && c.next_token == 99 && t.kept == 1);
    int windows = t.windows; t.limit = t.pos;
    try { d.verify(1, {}); check(false); } catch (const std::invalid_argument&) {}
    check(t.windows == windows && !d.poisoned());
    t.limit = 100; t.fail_pick = 0;
    try { d.verify(1, {2}); check(false); } catch (const std::runtime_error&) {}
    check(d.poisoned());
    try { d.verify(1, {}); check(false); } catch (const std::logic_error&) {}

    // A matched EOS candidate ends the sequence and is not committed.
    Target e; WindowDriver de(e); e.ends = {3};
    e.picks = {2, 3};
    auto f = de.verify(1, {2, 3, 4});
    check(f.accepted == 1 && f.next_token == 3 && f.finished && e.kept == 2 && e.pos == 12);
    // A rejection whose correction is EOS also finishes, with nothing accepted.
    Target g; WindowDriver dg(g); g.ends = {9};
    g.picks = {5};
    auto h = dg.verify(1, {2});
    check(h.accepted == 0 && h.next_token == 5 && !h.finished);
    g.picks = {9};
    auto i = dg.verify(6, {7});
    check(i.accepted == 0 && i.next_token == 9 && i.finished && g.kept == 1);
    // Every end token stops the sequence, not only one of them: Qwen3.6 lists
    // several, and a driver that kept a single id committed the others.
    Target m; WindowDriver dm(m); m.ends = {3, 7};
    m.picks = {2, 7};
    auto n = dm.verify(1, {2, 7, 4});
    check(n.accepted == 1 && n.next_token == 7 && n.finished && m.kept == 2);
    check((m.history == std::vector<int32_t>{2}));
    // A model with no end token treats nothing as terminal.
    check(!a.finished && !b.finished && !c.finished);
    // Stop on the second matched guess: it was shown but not committed, and
    // no sampling happens for rows after it.
    Target s; WindowDriver ds(s); s.picks = {2, 3, 4}; s.stop_after = 2;
    auto stopped = ds.verify(1, {2, 3, 4});
    check(stopped.accepted == 1 && stopped.next_token == 3 && stopped.finished && stopped.already_shown);
    check(s.kept == 2 && s.pos == 12 && s.seen.size() == 2);
    check((s.history == std::vector<int32_t>{2, 3}));
    check(!a.already_shown && !f.already_shown);
    // Resume with the already shown, uncommitted token as the next anchor;
    // preserve sampler history and do not show the anchor again.
    check(ds.poisoned());
    try { ds.verify(9, {1}); check(false); } catch (const std::logic_error&) {}
    check(s.windows == 1);
    WindowDriver ds2(s);
    s.stop_after = -1; s.picks = {4, 5};
    auto resumed = ds2.verify(stopped.next_token, {4});
    check((s.inputs == std::vector<int32_t>{3, 4}));
    check(resumed.accepted == 1 && resumed.next_token == 5 && !resumed.finished && !resumed.already_shown);
    // An end-token stop and an ordinary rejection leave the binding clean: the
    // engine and the sampler history both end on the committed prefix.
    check(!de.poisoned() && !dg.poisoned());
    std::puts("dflash2 window driver passed");
}
