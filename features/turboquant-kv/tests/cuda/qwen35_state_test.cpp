#include "runtime.hpp"
#include "conversations.hpp"
#include "qwen35.hpp"
#include <leapquant/gdn_leap_gpu.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using namespace strata::poly;
using herd::leapquant::kPackedHeadFloats;
using herd::leapquant::kPackMagic;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

std::vector<uint8_t> save(Qwen35& e) {
    std::vector<uint8_t> state(e.state_bytes() + 16, 0xA7);
    e.save_state(state.data());
    require(std::all_of(state.end() - 16, state.end(), [](auto b) { return b == 0xA7; }), "save crossed allocation");
    state.resize(e.state_bytes());
    std::vector<uint8_t> device(state.size());
    ck(cudaMemcpy(device.data(), e.state_, state.size(), cudaMemcpyDeviceToHost), "direct recurrent copy");
    require(device == state, "save copied the wrong layer or slot bytes");
    return state;
}

void layout(Qwen35& e, bool leap) {
    const auto conv = size_t(3) * e.conv_dim_;
    const auto matrix = e.v_heads_ * (leap ? kPackedHeadFloats : size_t(e.s_dim_) * e.s_dim_);
    size_t off = 0;
    for (int il = 0; il < int(e.blocks_.size()); ++il) {
        const auto& b = e.blocks_[il];
        if (!e.runs(il) || !b.gdn) {
            require(!b.past && !b.s, "non-running or attention layer received recurrent pointers");
            continue;
        }
        require(off + conv + matrix <= e.rec_n_, "recurrent layer exceeds slot");
        require(b.past == e.state_ + off && b.s == b.past + conv, "wrong layer or stale slot before GDN");
        for (int slot = 0; slot < e.sequences(); ++slot) {
            const float* base = slot == e.bound() ? e.state_ : e.seqs_[slot].state;
            require(base && e.seq_state(slot, b.past) == base + off &&
                    e.seq_state(slot, b.s) == base + off + conv, "incorrect parked-slot offset");
            if (slot != e.bound()) require(base != e.state_, "slots share recurrent state");
        }
        off += conv + matrix;
    }
    require(off == e.rec_n_ && e.rec_n_ != 0, "wrong recurrent allocation length");
    if (e.draft_) require(e.hn_ == e.state_ + off, "recurrent state overlaps draft hidden state");
}

using Logits = std::array<float, 8>;
Logits scores(const float* ptr) {
    Logits a;
    std::copy_n(ptr, a.size(), a.begin());
    require(std::all_of(a.begin(), a.end(), [](float v) { return std::isfinite(v); }), "non-finite logits");
    return a;
}

void near(const Logits& a, const Logits& b) {
    for (size_t i = 0; i < a.size(); ++i)
        require(std::abs(a[i] - b[i]) <= 0.0002f, "same tokens produced different logits");
}

void same_recurrent(const Qwen35& e, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    require(std::equal(a.begin(), a.begin() + e.rec_n_ * sizeof(float), b.begin()), "rejected rows changed recurrent state");
}

void print(const Logits& a) {
    std::printf("logits");
    for (float v : a) std::printf(" %.9g", v);
    std::puts("");
}

void check_packed(Qwen35& e, const std::vector<uint8_t>& state) {
    const auto layer_bytes = (size_t(3) * e.conv_dim_ + e.v_heads_ * kPackedHeadFloats) * sizeof(float);
    for (int i = 0; i < e.n_gdn_; ++i) {
        const auto at = state.data() + i * layer_bytes + size_t(3) * e.conv_dim_ * sizeof(float);
        for (int h = 0; h < e.v_heads_; ++h) {
            uint64_t magic;
            std::memcpy(&magic, at + h * kPackedHeadFloats * sizeof(float), sizeof(magic));
            require(magic == kPackMagic, "one recurrent layer or head did not write its own state");
        }
        if (i) require(std::memcmp(at, at - layer_bytes, kPackedHeadFloats * sizeof(float)) != 0,
                       "distinct layers aliased the same state");
    }
}

void test_archive(Qwen35& e, bool leap) {
    const int32_t prompt[]{0, 3, 5, 1, 7, 3, 0, 2};
    const int32_t next = 7;
    using Archive = Conversations<Qwen35>;
    Archive conversation(e, {});
    e.reset();
    e.eval(prompt, int(std::size(prompt)), false);
    conversation.read(prompt, int(std::size(prompt)));
    const auto state = save(e);
    std::vector<uint8_t> bytes;
    const auto put = [&](const void* first, size_t count) {
        const auto* p = static_cast<const uint8_t*>(first);
        bytes.insert(bytes.end(), p, p + count);
        return true;
    };
    constexpr size_t piece = 1u << 20;
    require(conversation.save(piece, put), "could not write session payload");
    e.eval(&next, 1, true);
    const auto wanted = scores(e.logits());

    size_t off = 0;
    const auto get = [&](void* to, size_t count) {
        if (count > bytes.size() - off) return false;
        std::memcpy(to, bytes.data() + off, count);
        off += count;
        return true;
    };
    require(conversation.restore(bytes.size(), e.max_context(), piece, get) == Archive::Restored::ok &&
            off == bytes.size() && save(e) == state, "session restore did not recover exact state");
    e.eval(&next, 1, true);
    near(scores(e.logits()), wanted);
    Archive::Saved header;
    std::memcpy(&header, bytes.data(), sizeof(header));
    const auto incompatible_head = leap ? size_t(e.s_dim_) * e.s_dim_ : kPackedHeadFloats;
    header.state_bytes = (size_t(e.n_gdn_) * (size_t(3) * e.conv_dim_ + e.v_heads_ * incompatible_head) +
                          e.state_n_ - e.rec_n_) * sizeof(float);
    std::memcpy(bytes.data(), &header, sizeof(header));
    off = 0;
    require(conversation.restore(bytes.size(), e.max_context(), piece, get) == Archive::Restored::other,
            "restore allowed an incompatible recurrent stride");
}

void test_mtp(Qwen35& e, bool leap, bool graph) {
    require(e.steps_guesses() && e.n_vocab() == 8 && e.n_gdn_ == 4, "bad MTP fixture geometry");
    const std::array<int, 2> slots{1, 2};
    const int32_t prompt[2][8]{{0, 3, 5, 1, 7, 3, 0, 2}, {7, 4, 6, 2, 1, 0, 1, 5}};
    std::array<std::vector<uint8_t>, 2> start, rows;
    const int32_t feed[]{3, 6}, follow[]{7, 4}, rejected[]{0, 1};
    for (int i = 0; i < 2; ++i) {
        e.bind(slots[i]);
        layout(e, leap);  // check immediately after take_bound, before any GDN/save can repair pointers
        e.eval(prompt[i], int(std::size(prompt[i])), true);
        start[i] = save(e);
        rows[i].resize(e.pos() * e.row_bytes());
        e.save_rows(0, e.pos(), rows[i].data());
        if (leap) check_packed(e, start[i]);
        print(scores(e.logits()));
    }
    require(start[0] != start[1], "fixture's slots did not diverge");
    e.bind(0);
    layout(e, leap);
    const auto idle = save(e);

    std::array<std::array<std::vector<uint8_t>, 2>, 3> wanted_state;
    std::array<std::array<Logits, 2>, 3> wanted;
    const int32_t each[][2]{{feed[0], feed[1]}, {follow[0], follow[1]}, {2, 3}};
    for (int i = 0; i < 2; ++i) {
        e.bind(slots[i]);
        for (int round = 0; round < 3; ++round) {
            e.eval(&each[round][i], 1, true);
            wanted[round][i] = scores(e.logits());
            wanted_state[round][i] = save(e);
        }
        e.copy_seq(0, slots[i]);
        e.eval(prompt[1 - i], int(std::size(prompt[i])), false);
        e.load_rows(rows[i].data(), 0, 8, 0, 8);
        e.load_state(start[i].data(), 8);
        require(save(e) == start[i], "RESTORE did not restore the slot byte-for-byte");
        e.window(&feed[i], 1);
        near(scores(e.logits_of(0)), wanted[0][i]);
        e.keep(1);
        const int32_t window[]{follow[i], rejected[i], rejected[1 - i]};
        e.window(window, 3);
        near(scores(e.logits_of(0)), wanted[1][i]);
        e.keep(1);
        same_recurrent(e, save(e), wanted_state[1][i]);
        e.load_state(start[i].data(), 8);
    }
    e.bind(0);
    layout(e, leap);

    // Reuse the slot-pair graph key with different positions, and keep only
    // the anchor in both slots. Verify every state and subsequent logit.
    const int kept[]{1, 1};
    uint64_t recordings = 0;
    for (int round = 0; round < 3; ++round) {
        e.step(slots.data(), each[round], 2, rejected);
        near(scores(e.logits_of(0)), wanted[round][0]);
        near(scores(e.logits_of(2)), wanted[round][1]);
        e.keep_step(kept);
        layout(e, leap);
        require(save(e) == idle, "step corrupted inactive slot");
        for (int i = 0; i < 2; ++i) {
            e.bind(slots[i]);
            layout(e, leap);
            require(e.pos() == 9 + round, "keep_step committed rejected row");
            same_recurrent(e, save(e), wanted_state[round][i]);
            print(scores(e.logits_of(2 * i)));
        }
        e.bind(0);
        if (round == 1) recordings = e.rec_tries_;
    }
    if (graph) require(recordings > 0 && !e.step_passes_.empty() && recordings == e.rec_tries_,
                       "batched rollback did not replay the captured graph");
    else require(e.rec_tries_ == 0, "eager control unexpectedly captured a graph");

    // No-guess steps use independent slot anchors instead of the snapshot
    // path above. Continue far enough for both journals to cross a commit.
    std::array<std::vector<uint8_t>, 2> plain_start;
    for (int i = 0; i < 2; ++i) {
        e.bind(slots[i]);
        plain_start[i] = save(e);
        rows[i].resize(e.pos() * e.row_bytes());
        e.save_rows(0, e.pos(), rows[i].data());
    }
    using Pair = std::array<Logits, 2>;
    std::array<Pair, 18> plain_logits;
    std::array<std::vector<uint8_t>, 2> plain_final;
    for (int pass = 0; pass < 2; ++pass) {
        const std::array<int, 2> order{slots[pass], slots[1 - pass]};
        for (int i = 0; i < 2; ++i) {
            e.bind(slots[i]);
            e.load_rows(rows[i].data(), 0, 11, 0, 11);
            e.load_state(plain_start[i].data(), 11);
        }
        e.bind(0);
        for (int round = 0; round < int(plain_logits.size()); ++round) {
            const int32_t tokens[]{(round + 3 * pass) % 8, (round + 3 * (1 - pass)) % 8};
            e.step(order.data(), tokens, 2);
            for (int i = 0; i < 2; ++i) {
                const auto actual = scores(e.logits_of(i));
                if (!pass) plain_logits[round][i] = actual;
                else near(actual, plain_logits[round][1 - i]);
            }
        }
        for (int i = 0; i < 2; ++i) {
            e.bind(slots[i]);
            require(e.pos() == 11 + int(plain_logits.size()), "anchor step lost a live slot");
            const auto actual = save(e);
            if (leap) check_packed(e, actual);
            if (!pass) plain_final[i] = actual;
            else same_recurrent(e, actual, plain_final[i]);
        }
    }
    e.bind(0);

    std::array<int32_t, 32> prefill;
    for (size_t i = 0; i < prefill.size(); ++i) prefill[i] = prompt[0][i % 8];
    e.eval(prefill.data(), int(prefill.size()), true);
    if (leap) check_packed(e, save(e));
    print(scores(e.logits()));
    test_archive(e, leap);
}

void test_clover(Qwen35& e, bool leap, bool graph) {
    require(e.block_guess_ && e.n_gdn_ == 4, "Clover did not enable the block pass");
    layout(e, leap);
    const int32_t p[]{2, 4, 1};
    auto recordings = e.rec_tries_;
    for (const int32_t token : p) {
        e.eval(&token, 1, true);
        const auto before = save(e);
        const auto before_draft = e.rec_tries_;
        float prob;
        const int32_t draft = e.draft(token, 0, &prob);
        require(e.block_drafts() > 0 && draft >= 0 && std::isfinite(prob), "block pass did not produce valid logits");
        require(save(e) == before, "read-only block guess modified slot state");
        if (token == p[0]) recordings = e.rec_tries_;
        else if (graph) require(e.rec_tries_ == before_draft, "Clover did not replay the block graph");
        layout(e, leap);
    }
    if (graph) require(recordings > 0 && std::any_of(e.passes_.begin(), e.passes_.end(), [](const auto& pair) {
        return pair.first.front() < 0 && pair.second;
    }), "Clover block pass was not captured");
}
void test_cold_vmm(Qwen35& e) {
    require(e.n_vocab() == 8 && e.n_kv_ == 2, "bad cold-vmm fixture geometry");
    struct Save {
        int64_t pos;
        std::vector<uint8_t> rows, state;
        explicit Save(Qwen35& eng) : pos(eng.pos()), rows(pos * eng.row_bytes()), state(eng.state_bytes()) {
            eng.save_rows(0, pos, rows.data());
            eng.save_state(state.data());
        }
        void restore(Qwen35& eng, int64_t split = 0) const {
            if (split) eng.load_rows(rows.data(), 0, pos, 0, split);
            eng.load_rows(rows.data(), 0, pos, split, pos - split);
            eng.load_state(state.data(), pos);
        }
    };
    std::vector<int32_t> prefix(8192);
    for (size_t t = 0; t < prefix.size(); ++t) prefix[t] = int32_t((t * 13 + t / 7) % 8);
    for (size_t i = 0; i < prefix.size(); i += 256) e.eval(prefix.data() + i, 256, false);
    const int32_t token = 3;
    e.eval(&token, 1, true);
    const Save parked(e);
    print(scores(e.logits()));
    const int32_t tentative[]{2, 5, 7};
    e.window(tentative, 3);
    const auto accepted = scores(e.logits_of(0));
    e.keep(1);
    require(e.pos() == parked.pos + 1, "parked window accepted the wrong number of rows");
    parked.restore(e, 1784);
    for (const int32_t t : {2, 5, 4}) {
        e.eval(&t, 1, true);
        print(scores(e.logits()));
    }
    print(accepted);
    e.reset();
    parked.restore(e, 1784);
    const Save restored(e);
    require(parked.rows == restored.rows && parked.state == restored.state,
            "parked prefix did not survive exact archive round trip");
    for (const int32_t t : {2, 5, 4}) {
        e.eval(&t, 1, true);
        print(scores(e.logits()));
    }
    e.reset();
    e.eval(prefix.data(), 256, false);
    e.eval(&token, 1, true);
    print(scores(e.logits()));
}
}  // namespace

extern "C" int __wrap_main(int argc, char** argv) {
    try {
        require(argc == 5, "usage: state-test MODEL mtp|clover|partial|cold-vmm leap|native eager|graph");
        const std::string mode = argv[2];
        const bool leap = std::strcmp(argv[3], "leap") == 0;
        const bool graph = std::strcmp(argv[4], "graph") == 0;
        const bool vmm = mode == "cold-vmm";
        Options opt;
        opt.model = argv[1];
        opt.graphs = graph;
        opt.kv_format = KvFmt::kQ8_0;
        opt.max_context = vmm ? 8448 : 64;
        opt.prompt_batch = vmm ? 256 : 32;
        opt.window = 3;
        opt.threads = 2;
        opt.freeze_experts = true;
        opt.batch = mode == "mtp" ? 2 : 0;
        opt.batch_mtp = opt.batch != 0;
        if (vmm) opt.draft = false;
        if (mode == "partial") {
            // Same model, one interior layer partition: non-running GDNs on
            // both sides must not consume any state or keep stale pointers.
            Qwen35 e;
            opt.draft = false;
            e.lo_ = 1;
            e.end_ = 5;
            e.load(opt);
            layout(e, leap);
            require(e.n_gdn_ == 2, "bad partial fixture geometry");
        } else {
            // Reopen after retiring the first engine's graphs and stream.
            // The next instance must not inherit its materialization scratch.
            const int opens = mode == "clover" ? 2 : 1;
            for (int i = 0; i < opens; ++i) {
                auto engine = Engine::open(opt);
                auto& e = dynamic_cast<Qwen35&>(*engine);
                if (vmm) {
                    test_cold_vmm(e);
                } else {
                    layout(e, leap);
                    if (mode == "mtp") test_mtp(e, leap, graph);
                    else test_clover(e, leap, graph);
                }
            }
        }
        std::puts("state ownership PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
