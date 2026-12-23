// Host-only protocol checks. These do not exercise peer memory or fences.
#include "rocm_tp3_toss_protocol.hpp"

#include <initializer_list>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace tp3_toss;
using enum Step;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); std::exit(1); } } while (false)

constexpr Step immediate[] = {push0, wait0, push1, wait1};
constexpr Step deferred[] = {push0, push1, wait0, wait1};

void admission_and_deadlines() {
    for (int rows = -1; rows <= 8; ++rows)
        for (int first = -1; first <= 8; ++first)
            CHECK(valid_rows(rows, first) == (rows == 4 && first == 2));
    struct Case { uint32_t seen, expected; uint64_t ticks; Poll result; };
    constexpr uint64_t limit = (1ULL << 32) + 1;
    constexpr Case cases[] = {
        {0, 0, 0, Poll::match}, {1, 0, 0, Poll::ahead},
        {0, 1, limit - 1, Poll::pending}, {0, 1, limit, Poll::timeout},
        {4, 6, limit + 1, Poll::timeout}, {6, 6, limit, Poll::match},
        {8, 6, limit, Poll::ahead}, {UINT32_MAX, 1, 0, Poll::ahead},
        {1, UINT32_MAX, 0, Poll::pending}, {UINT32_MAX, UINT32_MAX, limit + 1, Poll::match},
    };
    for (auto c : cases) CHECK(poll(c.seen, c.expected, c.ticks, limit) == c.result);
}

void reject(Epoch e, Step op, uint32_t seq, uint32_t fault = 0) {
    const Epoch before = e;
    if (!fault) CHECK(!allowed(e, op, seq));
    CHECK(!finish(e, op, seq, fault));
    const auto first = e.error;
    CHECK(first && (!fault || first == fault));
    for (auto retry : deferred) {
        CHECK(!allowed(e, retry, before.done + 1));
        CHECK(!finish(e, retry, before.done + 1, 0));
        CHECK(!finish(e, retry, before.done + 1, 99));
        CHECK(e.error == first && e.done == before.done && e.pushed == before.pushed && e.consumed == before.consumed);
    }
}

void transitions() {
    // Every legal prefix of either order; all absent edges must fail, including duplicates.
    struct Edge { unsigned pushed, consumed; Step op; unsigned next_push, next_read; };
    constexpr Edge edges[] = {{0, 0, push0, 1, 0}, {1, 0, push1, 3, 0}, {1, 0, wait0, 1, 1},
                              {1, 1, push1, 3, 1}, {3, 0, wait0, 3, 1}, {3, 1, wait1, 0, 0}};
    for (uint32_t done : {0u, 1u, 2u, UINT32_MAX - 1, UINT32_MAX}) {
        for (unsigned pushed = 0; pushed < 4; ++pushed) {
            for (unsigned consumed = 0; consumed < 4; ++consumed) {
                for (auto op : deferred) {
                    Epoch e{done, pushed, consumed, 0};
                    const Edge* edge = nullptr;
                    for (const auto& candidate : edges)
                        if (candidate.pushed == pushed && candidate.consumed == consumed && candidate.op == op)
                            edge = &candidate;
                    reject(e, op, done);
                    reject(e, op, done + 2);
                    reject(e, op, 0);
                    const uint32_t seq = done + 1;
                    if (!edge || !seq) {
                        reject(e, op, seq);
                        continue;
                    }
                    CHECK(allowed(e, op, seq));
                    reject(e, op, seq, 7);
                    CHECK(finish(e, op, seq, 0));
                    CHECK(!e.error && e.pushed == edge->next_push && e.consumed == edge->next_read);
                    CHECK(e.done == (op == wait1 ? seq : done));
                }
            }
        }
    }
}

// Alternate which CTA retires first at every stage, including the final
// wait. A row can finish before its sibling fails, but never start again.
void sibling_failures(bool overlap) {
    for (int order = 0; order < 16; ++order)
        for (auto done : {0u, 1u, 2u, UINT32_MAX - 1})
            for (int bad = 0; bad < 8; ++bad) {
                State state{};
                for (int l = 0; l < 2; ++l) {
                    state.lane[l].done = done;
                    state.retired[3][l].seq = done;
                }
                for (int i = 0; i < 4; ++i) {
                    auto op = step(overlap, i);
                    for (int j = 0; j < 2; ++j) {
                        int l = j ^ ((order >> i) & 1);
                        auto seq = state.begin(i, l, op);
                        CHECK(seq == (i <= bad / 2 ? done + 1 : 0));
                        if (seq) state.retire(i, l, op, seq, 2 * i + l == bad ? 2 : 0);
                    }
                }
                auto failed = state.lane[bad % 2], sibling = state.lane[1 - bad % 2];
                CHECK(failed.error == 2 && failed.done == done);
                CHECK(sibling.error == (bad >= 6 ? 0u : 32u));
                CHECK(sibling.done == done + (bad >= 6));
                for (int l = 0; l < 2; ++l) CHECK(!state.begin(0, l, push0));
                CHECK(state.lane[0].error && state.lane[1].error);
            }
    State stale{};
    stale.retired[3][1].seq = 1;
    CHECK(!stale.begin(0, 0, push0) && stale.lane[0].error == 32);
}

void replay(bool overlap) {
    // Deterministic host stimuli on six directed edges. Rotate the last publisher
    // and withhold one row's ACK from each bank until the next reuse attempt.
    State ranks[3]{};
    struct Edge { uint32_t ready, ack; };
    Edge links[3][3][2][4]{}; // source, destination, physical bank, global row
    uint32_t last[2]{};
    for (uint32_t seq = 1; seq <= 38; ++seq) {
        int b = bank(seq);
        CHECK(b == (seq % 2 ? 0 : 1));
        CHECK(prior(seq) == last[b]);
        for (int i = 0; i < 4; ++i) {
            auto op = step(overlap, i);
            CHECK(op == (overlap ? deferred[i] : immediate[i]));
            const bool push = op == push0 || op == push1;
            const int base = op == push0 || op == wait0 ? 0 : 2;
            for (int turn = 0; turn < 3; ++turn) {
                const int rank = (turn + int(seq)) % 3;
                for (int lane = 0; lane < 2; ++lane) {
                    auto& e = ranks[rank].lane[lane];
                    CHECK(ranks[rank].begin(i, lane, op) == seq);
                    const int row = base + lane;
                    for (int peer = 0; peer < 3; ++peer) {
                        if (peer == rank) continue;
                        if (push) {
                            auto& link = links[rank][peer][b][row];
                            if (turn == 2) CHECK(poll(link.ready, seq, 9, 10) == Poll::pending);
                            CHECK(poll(last[b] + 2, prior(seq), 0, 10) == Poll::ahead);
                            if (link.ack != last[b]) {
                                CHECK(poll(link.ack, prior(seq), 9, 10) == Poll::pending);
                                CHECK(poll(link.ack, prior(seq), 10, 10) == Poll::timeout);
                                reject(e, op, seq, 1);
                                link.ack = last[b]; // separate on-time delivery witness
                            }
                            CHECK(poll(link.ack, prior(seq), 0, 10) == Poll::match);
                            link.ready = seq;
                        } else {
                            auto& link = links[peer][rank][b][row];
                            CHECK(poll(link.ready, seq, 0, 10) == Poll::match);
                            if (turn != 2 || lane != 1) link.ack = seq;
                        }
                    }
                    ranks[rank].retire(i, lane, op, seq, 0);
                    CHECK(!e.error && e.done == (i == 3 ? seq : seq - 1));
                }
            }
        }
        last[b] = seq;
    }
    CHECK(prior(UINT32_MAX) == UINT32_MAX - 2 && bank(UINT32_MAX) == 0);
}
} // namespace

int main() {
    admission_and_deadlines();
    transitions();
    sibling_failures(false);
    sibling_failures(true);
    replay(false);
    replay(true);
    std::puts("TP3 host protocol passed: two orders, three ranks, 38 exchanges each");
}
