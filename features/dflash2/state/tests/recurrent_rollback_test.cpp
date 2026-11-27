// The arithmetic of upstream `Engine::keep()` on this target's model class,
// transcribed from the pinned engine so the bounds DFlash2 depends on can be
// checked without a device.
//
// Why this exists rather than an integration test: whether a speculative round
// pays for its rollback is decided entirely by the integer lines below. A round
// that replayed its whole window every time would make speculation a loss, and a
// round that restored the wrong snapshot would keep decoding from a state no
// token ever produced. Both are properties of that arithmetic, so both are
// asserted here, exactly.
//
// What this does NOT establish, and must not be read as establishing:
//   * that `Engine::run()` reproduces a row bit-for-bit when it is replayed
//     after a restore. `keep()` restores a snapshot and re-runs the rows after
//     it, which is exact only if the same row through the same kernels gives the
//     same sums. That is upstream's determinism assumption - the one `--lookup`
//     already runs on in production - and no host test can prove it. It is also
//     the only thing this file leaves on the table: the rows it counts are
//     replayed rows, and on this model there are at most two.
//   * that the snapshot is taken at the position this file assumes. The engine
//     takes it while the layer runs; the arithmetic below only says what
//     `keep()` does with the bits it is given.
//
// The upstream source these mirror, pinned at d62dfacb:
//   engine.cpp:8756  unsigned Engine::snap_tokens(int t) const {
//                        const int most = t - 1;
//                        if (most <= snap_places_) return (1u << most) - 1u;
//                        unsigned bits = 0;
//                        for (int i = 0; i < snap_places_; ++i)
//                            bits |= 1u << (i * most / snap_places_);
//                        return bits;
//                    }
//   engine.cpp:8856  void Engine::keep(int n) {
//                        ...
//                        if (n < win_) {                            // <-- the guard
//                            const unsigned left = snap_tokens(win_) & ((1u << n) - 1u);
//                            const int from = (int) std::bit_width(left);
//                            cudaMemcpy(state_, snap_ + size_t(std::popcount(left) - 1) * rec_n_, ...);
//                            if (from < n) run(win_tok_ + from, n - from);
//                        }
//                        pos_ += n;
//                    }
//   engine.cpp:3846  rec_n_ = recurrent_floats();       // one contiguous buffer
//   engine.cpp:3497  opt_.window = recurrent_floats() == 0 || snaps_spread() ? 8 : 4;
//   engine.cpp:3856  snap_places_ = snaps_spread() ? std::min(opt_.window - 1, kSnapPlaces)
//                                                  : opt_.window - 1;
//   qwen35.hpp:29    bool snaps_spread() const override { return true; }   // <-- this model
//   runtime.hpp:66   constexpr int kSnapPlaces = 3;
//   runtime.hpp:61   "62 MiB each for Qwen3.6. A window of four has one after each token but
//                     the last, so a longer one takes no more VRAM than that, and keep() puts
//                     up to two right tokens through the layers again."
#include <cstdint>
#include <cstdio>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

void expect_eq(long long got, long long want, const char* what) {
    if (got == want) return;
    std::fprintf(stderr, "FAIL %s: got %lld, want %lld\n", what, got, want);
    ++failures;
}

int popcount(unsigned bits) {
    int n = 0;
    for (; bits != 0; bits >>= 1) n += int(bits & 1u);
    return n;
}

int bit_width(unsigned bits) {
    int w = 0;
    for (; bits != 0; bits >>= 1) ++w;
    return w;
}

// The tokens of a window of `t` that leave the recurrent state as it is after
// them. The last token never does: its state is the live one.
unsigned snap_tokens(int t, int places) {
    const int most = t - 1;
    if (most <= places) return (1u << most) - 1u;
    unsigned bits = 0;
    for (int i = 0; i < places; ++i) bits |= 1u << (i * most / places);
    return bits;
}

// What `keep(n)` does: whether it copies a snapshot in at all, which one, and
// how many rows it then replays so the state lands after token n - 1.
struct KeepPlan {
    bool copies;   // false when the live state is already the committed one
    int  restore;  // index into snap_; -1 would be the out-of-bounds case
    int  replay;   // rows re-run
};

KeepPlan plan_keep(int win, int n, int places) {
    KeepPlan plan{false, -1, 0};
    // The guard is the whole reason a fully accepted window is free: the last
    // window token leaves `state_` as the state to commit, so `keep(win)` has
    // nothing to put back and nothing to re-run.
    if (n >= win) return plan;
    const unsigned left = snap_tokens(win, places) & ((1u << n) - 1u);
    plan.copies = true;
    plan.restore = popcount(left) - 1;
    plan.replay = n - bit_width(left);
    return plan;
}

}  // namespace

int main() {
    // This model's configuration, read from the pinned source rather than
    // assumed. `qwen35.hpp:29` makes snaps_spread() true, so `opt_.window`
    // resolves to 8 (`engine.cpp:3497`) and `snap_places_` to
    // min(8 - 1, kSnapPlaces = 3) = 3 (`engine.cpp:3856`, `runtime.hpp:66`):
    // three snapshots for a window of eight, spread over it.
    constexpr int kWindow = 8;
    constexpr int kPlaces = 3;

    // The snapshot table of that configuration, token by token. Three places
    // over eight rows means tokens 0, 2 and 4 leave state - and token 0 always
    // does, which is why no restore can index before the buffer.
    {
        const unsigned bits = snap_tokens(kWindow, kPlaces);
        expect_eq(bits, 0b0010101u, "the table is tokens 0, 2 and 4");
        expect((bits & 1u) != 0, "the first token always leaves its state");
        expect_eq(popcount(bits), kPlaces, "every place is spent on this window");
    }

    // A fully accepted window costs nothing: no copy, no replay.
    {
        const KeepPlan plan = plan_keep(kWindow, kWindow, kPlaces);
        expect(!plan.copies, "a fully accepted window restores nothing");
        expect_eq(plan.replay, 0, "a fully accepted window replays nothing");
    }

    // No out-of-bounds restore, for every window and every table. `snap_` holds
    // `snap_places_` snapshots and keep() indexes it with popcount(left) - 1, so
    // a popcount of zero would read one slot before the buffer. That cannot
    // happen while there is at least one place: the dense branch sets bits
    // 0..most-1, and the spread branch sets bit 0 with i = 0.
    for (int t = 2; t <= 8; ++t) {
        for (int places = 1; places <= t - 1; ++places) {
            const unsigned bits = snap_tokens(t, places);
            expect(bits != 0, "a window with a place always snapshots something");
            expect((bits & 1u) != 0, "the first token always leaves its state");
            for (int n = 1; n < t; ++n) {
                const KeepPlan plan = plan_keep(t, n, places);
                expect(plan.copies, "a partly accepted window restores a snapshot");
                expect(plan.restore >= 0 && plan.restore < places, "the restored snapshot is one that exists");
            }
        }
    }

    // The cost on this model, which is what makes a round worth making. A
    // partly accepted window restores the last snapshot inside it and replays
    // the rows after that one, so the replay never exceeds the gap between two
    // snapshots - two rows here, which is exactly what `runtime.hpp:61` states
    // ("keep() puts up to two right tokens through the layers again").
    {
        const int want[kWindow] = {0, 0, 1, 0, 1, 0, 1, 2};   // index n, n = 1..7
        int worst = 0;
        for (int n = 1; n < kWindow; ++n) {
            const int replay = plan_keep(kWindow, n, kPlaces).replay;
            expect_eq(replay, want[n], "the replay is the gap to the previous snapshot");
            if (replay > worst) worst = replay;
        }
        expect_eq(worst, 2, "the worst rollback on this model is two rows");
        expect(worst < kWindow - 1, "the rollback is cheaper than replaying the window");
    }

    // Exactness whenever a snapshot is restored. `restore` is a *slot* into
    // `snap_`, not a token index: slot i holds the state after the i-th token
    // that left one. What must hold is that the slot's own token is the highest
    // token within the kept prefix that has a snapshot, and that replaying from
    // it reaches token n - 1 - so the state after the commit is the one after
    // token n - 1, with nothing missing and nothing counted twice.
    for (int t = 2; t <= 8; ++t) {
        for (int places = 1; places <= t - 1; ++places) {
            const unsigned bits = snap_tokens(t, places);
            int slot_token[8] = {};
            int slots = 0;
            for (int tok = 0; tok < t; ++tok)
                if ((bits >> tok) & 1u) slot_token[slots++] = tok;
            for (int n = 1; n < t; ++n) {
                const KeepPlan plan = plan_keep(t, n, places);
                expect(plan.restore < slots, "the restored slot is one the table fills");
                const int token = slot_token[plan.restore];
                expect(token < n, "the restored state is one within the kept prefix");
                expect_eq(token + 1 + plan.replay, n, "restore plus replay covers exactly the kept rows");
                expect(plan.replay >= 0 && plan.replay < n, "the replay starts after the restored state");
                expect_eq(plan.restore, popcount(bits & ((1u << n) - 1u)) - 1,
                          "the slot is the last snapshot the kept prefix leaves");
            }
        }
    }

    // The dense table, the case this model is not in but a narrower window would
    // reach (`most <= places`): every token but the last leaves state, so a
    // partial commit restores it exactly and replays nothing.
    for (int t = 2; t <= 8; ++t) {
        for (int n = 1; n < t; ++n) {
            const KeepPlan plan = plan_keep(t, n, t - 1);
            expect_eq(plan.restore, n - 1, "a dense window restores the state after its last kept token");
            expect_eq(plan.replay, 0, "a dense window replays nothing");
        }
    }

    // A single-token window has nothing to roll back, which is why an empty
    // proposal is a legal round rather than a wasted window.
    expect_eq(plan_keep(1, 1, 0).replay, 0, "a one-token window replays nothing");
    expect(!plan_keep(1, 1, 0).copies, "a one-token window restores nothing");

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("herd.dflash2_recurrent_rollback: all checks passed\n");
    return 0;
}
