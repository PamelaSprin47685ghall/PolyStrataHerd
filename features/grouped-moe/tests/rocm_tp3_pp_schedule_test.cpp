// C++20, host only. Checks the scheduler and the same per-CTA receipts used
// on device, not PCIe visibility, graph dispatch or time saved by overlap.
#include "rocm_tp3_pp_schedule.hpp"
#include "rocm_tp3_r8_signal.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace tp3_toss;
using enum Step;
using Batch = Ring<16>;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (false)

Step action(int arm, int stage) {
    const auto c = tp3_pp::command(arm, stage);
    CHECK(c.request == 0 || c.request == 1);
    return c.push ? (c.request ? push1 : push0) : (c.request ? wait1 : wait0);
}

void order() {
    constexpr Step immediate[] = {push0, wait0, push1, wait1};
    constexpr Step deferred[] = {push0, push1, wait0, wait1};
    for (int arm = 0; arm < 5; ++arm) {
        const auto *want = (arm == 2 || arm == 4) ? deferred : immediate;
        for (int stage = 0; stage < 4; ++stage) CHECK(action(arm, stage) == want[stage]);
    }
    for (auto [arm, stage] : {std::pair{-1, 0}, {5, 0}, {0, -1}, {4, 4}}) {
        try {
            (void)tp3_pp::command(arm, stage);
            CHECK(false);
        } catch (const std::invalid_argument &) {}
    }
}

void diagnostics() {
    using namespace tp3_pp;
    for (int arm = 1; arm < 5; ++arm) {
        // A single late CTA on the prior stage and an early one on the
        // next delimit the valid R8 window, not the averages of the CTAs.
        const int push = (arm == 2 || arm == 4) ? 1 : 2;
        CHECK(projection_stage(arm, 1) == push);
        const uint64_t end = 100 * push + 15;
        Projection good{{end + 1, 2, 79, 9, arm, 1}, {end + 77, 2, 79, 9, arm, 1}};
        auto valid = [&](Projection p) { return in_window(p, 2, 79, 9, arm, 1, end, end + 80); };
        CHECK(valid(good));
        CHECK(!valid({}));
        auto wrong = good;
        wrong.start.tick = end - 1;
        CHECK(!valid(wrong));
        wrong.stop.tick = end - 10;
        wrong.start.tick = 1;
        CHECK(!valid(wrong)); // both projections front-loaded
        wrong = good;
        wrong.stop.tick += 4;
        CHECK(!valid(wrong));
        for (auto field : {&Stamp::rank, &Stamp::j, &Stamp::round, &Stamp::arm, &Stamp::request}) {
            wrong = good;
            --(wrong.stop.*field);
            CHECK(!valid(wrong));
            --(wrong.start.*field);
            CHECK(!valid(wrong));
        }
    }
    CHECK(valid_poll(100, 23, 23, 0, 0));
    CHECK(valid_poll(100, 95, 23, 2, 7));
    CHECK(!valid_poll(100, 95, 23, 0, 0));
    CHECK(!valid_poll(100, 95, 23, 2, 0));
    CHECK(!valid_poll(100, 95, 23, 0, 7));
    CHECK(!valid_poll(90, 95, 23, 2, 7));
    CHECK(!valid_poll(100, 22, 23, 2, 7));
}

void config() {
    const char *env[] = {"HERD_ROCM_SYM_TP3_PF_MAXROWS=1024", "HERD_ROCM_MOE_PF_LOCAL_Q=1",
                         "HERD_ROCM_SYM_TP3_PF_MOE_AR_GR_NORM=1", "HERD_ROCM_MOE_PF_VEC_SX=1",
                         "HERD_ROCM_SYM_TP3_GR_NORM_QUANT_XN=1", "HERD_ROCM_MOE_PF_R8=1",
                         "HERD_ROCM_MOE_PF_COMPACT_GRID=1", "HERD_ROCM_MOE_PF_GU_FAST128=1",
                         "LANG=C", nullptr};
    CHECK(tp3_pp::options(env));
    CHECK(!tp3_pp::options(env + 1));
    for (auto extra : {env[5], "HERD_ROCM_SYM_TP3_PREFILL_CTAS=16", "HERD_ROCM_MOE_SORT_FAST=0",
                       "HERD_ROCM_TP3_PF_TIKTOK=1", "HERD_ROCM_SYM_TP3_AR_FMT=garbage"}) {
        env[8] = extra;
        CHECK(!tp3_pp::options(env));
    }
}

void signals() {
    using namespace tp3_signal;
    for (int j = 0; j < 80; ++j) {
        const int layer = j % 40;
        for (int t = 0; t <= 9; ++t) {
            const int a = seed(0, t, j), b = seed(1, t, j);
            for (int other : {b, seed(0, t, (j + 1) % 80)}) {
                CHECK(inject(0, a) != inject(0, other));
                CHECK(norm(8191, a) != norm(8191, other));
                CHECK(weight(0, a) != weight(0, other));
                CHECK(initial_fo(0, 2047, a) != initial_fo(0, 2047, other));
            }
            for (int s : {a, b}) {
                double sum = 0;
                for (int k = 0; k < 8; ++k) {
                    CHECK(weight(k, s) > 0.f);
                    sum += weight(k, s);
                }
                CHECK(std::abs(sum - 1.) < 1.e-7);
            }
        }
        // Simulate FP16 payloads with and without routed experts. The old
        // tid&3 receiver silently passed when every 32-column tile repeated.
        for (int rank = 0; rank < 3; ++rank) for (bool routed : {false, true}) {
            int s = seed(rank & 1, 9, j);
            int row = j < 40 ? 1023 : 990;
            std::array<_Float16, 2048> sent{};
            bool differs = false;
            for (int i = 0; i < 2048; ++i) {
                float v = initial_fo(rank, row * 2048 + i, s);
                if (routed) for (int k = 0; k < 8; ++k) {
                    float dx = (64.f * 64 * 512) * down_scale(255 - k, layer, i);
                    v = std::fma(weight(k, s), dx, v);
                }
                sent[i] = _Float16(v);
                CHECK(std::isfinite(float(sent[i])));
                differs |= sent[i] != sent[i & 31];
            }
            CHECK(differs == (rank != 2 || routed));
            if (rank == 2 && !routed) for (auto v : sent) CHECK(v == 0);
        }
    }
}

// A fast CTA may reuse its physical rows as soon as the corresponding
// readers ACK. A row must therefore never migrate to a different CTA.
using Owners = std::array<int, 1024>;
Owners owners(int rows) {
    Owners result;
    result.fill(-1);
    for (int lane = 0; lane < 16; ++lane) {
        const int lo = tp3_pp::begin_row(lane), hi = tp3_pp::end_row(lane, rows);
        CHECK(0 <= lo && lo < hi && hi <= rows);
        for (int row = lo; row < hi; ++row) {
            CHECK(result[row] == -1);
            result[row] = lane;
        }
    }
    for (int row = 0; row < 1024; ++row) CHECK(result[row] == (row < rows ? row / 64 : -1));
    return result;
}

void bank_reuse() {
    const auto shorter = owners(991), longer = owners(1024);
    CHECK(tp3_pp::end_row(15, 991) - tp3_pp::begin_row(15) == 31);
    for (bool grow : {false, true}) {
        const auto &old = grow ? shorter : longer, &now = grow ? longer : shorter;
        const int old_span = grow ? 62 : 64, new_span = grow ? 64 : 62;
        int changed = 0;
        for (int row = 0; row < 991; ++row) {
            CHECK(old[row] == now[row]);
            changed += row / old_span != row / new_span;
        }
        CHECK(changed == 240);
        // Reusing seq 1's bank at seq 3, CTA 1 has not consumed row 62
        // under the old 991-row scheme. ACK[0] would wrongly permit a write.
        const int old_lane = 62 / old_span, new_lane = 62 / new_span;
        std::array<uint32_t, 16> ack{};
        ack[new_lane] = 1;
        CHECK(bank(3) == bank(1) && bank(2) != bank(3));
        CHECK(poll(ack[new_lane], prior(3), 0, 9) == Poll::match);
        CHECK(poll(ack[old_lane], prior(3), 8, 9) == Poll::pending);
        CHECK(poll(ack[old_lane], prior(3), 9, 9) == Poll::timeout);
    }
}

Batch after(uint32_t done) {
    Batch state{};
    for (int lane = 0; lane < 16; ++lane) {
        state.lane[lane].done = done;
        state.retired[3][lane].seq = done;
    }
    return state;
}

void retire_stage(Batch &state, int arm, int stage, uint32_t seq) {
    const auto op = action(arm, stage);
    for (int j = 0; j < 16; ++j) {
        const int lane = (j * 7 + stage) % 16;
        CHECK(state.begin(stage, lane, op) == seq);
        state.retire(stage, lane, op, seq, 0);
        const auto &e = state.lane[lane];
        CHECK(!e.error && e.done == seq - (stage != 3));
    }
}

void receipts(int arm) {
    for (int stage = 0; stage < 4; ++stage) {
        Batch before = after(2);
        for (int i = 0; i < stage; ++i) retire_stage(before, arm, i, 3);
        const auto op = action(arm, stage);
        for (int late = 0; late < 16; ++late) {
            // Corrupt a predecessor independently of this lane's own state.
            for (uint32_t wrong : {0u, (stage ? 3u : 2u) + 1u}) {
                auto stale = before;
                stale.retired[(stage + 3) % 4][late].seq = wrong;
                const int other = (late + 1) % 16;
                CHECK(!stale.begin(stage, other, op) && stale.lane[other].error == 32);
            }
            // When one CTA times out, the rest can retire this same stage,
            // but no CTA can consume the next stage or reuse the next bank.
            auto failed = before;
            const bool push = op == push0 || op == push1;
            const int request = op == push1 || op == wait1;
            const uint32_t expected = push ? prior(3) : 3;
            uint32_t ready[2] = {expected, expected};
            ready[request] = expected - 1;
            CHECK(poll(ready[1 - request], expected, 10, 10) == Poll::match);
            CHECK(poll(ready[request], expected, 10, 10) == Poll::timeout);
            CHECK(poll(expected + 1, expected, 10, 10) == Poll::ahead);
            for (int j = 1; j <= 16; ++j) {
                const int lane = (late + j) % 16;
                CHECK(failed.begin(stage, lane, op) == 3);
                failed.retire(stage, lane, op, 3, lane == late ? 4 : 0);
            }
            const int next = (stage + 1) % 4;
            for (int lane = 0; lane < 16; ++lane) {
                CHECK(!failed.begin(next, lane, action(arm, next)));
                CHECK(failed.lane[lane].error == (lane == late ? 4u : 32u));
                CHECK(failed.lane[lane].done == (lane != late && stage == 3 ? 3u : 2u));
            }
        }
    }
    // Two requests cannot retire a pair by consuming the first one twice.
    Batch duplicate{};
    for (int i = 0; i < 3; ++i) retire_stage(duplicate, arm, i, 1);
    CHECK(!duplicate.begin(3, 15, wait0) && duplicate.lane[15].done == 0);
    Batch last = after(UINT32_MAX - 1);
    for (int stage = 0; stage < 4; ++stage) retire_stage(last, arm, stage, UINT32_MAX);
    for (int lane = 0; lane < 16; ++lane) {
        CHECK(!last.begin(0, lane, push0));
        CHECK(last.lane[lane].error && last.lane[lane].done == UINT32_MAX);
    }
}
} // namespace

int main() {
    order();
    diagnostics();
    config();
    signals();
    bank_reuse();
    for (int arm = 1; arm < 5; ++arm) receipts(arm);
    std::puts("PASS: five PP schedules, R8 position, polls, FP16 columns, config, 1024/991, 16 receipts, banks and wrap");
}
