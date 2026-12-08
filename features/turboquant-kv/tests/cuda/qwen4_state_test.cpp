#include "runtime.hpp"
#include "qwen4.hpp"
#include <leapquant/gdn_leap_gpu.hpp>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace herd::hachi {
void prepare_batch_step(strata::poly::Engine&, const int*, int, const int32_t*) __attribute__((weak));
}

namespace {
using namespace strata::poly;
using Scores = std::array<float, 8>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
Scores read(const float* ptr) {
    Scores scores;
    std::copy_n(ptr, scores.size(), scores.begin());
    require(std::all_of(scores.begin(), scores.end(), [](float v) { return std::isfinite(v); }), "non-finite logits");
    return scores;
}
void near(const Scores& a, const Scores& b, const char* where) {
    for (size_t i = 0; i < a.size(); ++i) if (std::abs(a[i] - b[i]) > 0.0004f) {
        std::fprintf(stderr, "%s: logit %zu: %.9g vs %.9g\n", where, i, a[i], b[i]);
        throw std::runtime_error(where);
    }
}
void print(const Scores& a) {
    std::printf("logits");
    for (float v : a) std::printf(" %.9g", v);
    std::puts("");
}

struct Save {
    int64_t pos;
    std::vector<uint8_t> rows, state;
    explicit Save(Qwen4& e) : pos(e.pos()), rows(pos * e.row_bytes()), state(e.state_bytes()) {
        e.save_rows(0, pos, rows.data());
        e.save_state(state.data());
    }
    void restore(Qwen4& e, int64_t split = 0) const {
        if (split) e.load_rows(rows.data(), 0, pos, 0, split);
        e.load_rows(rows.data(), 0, pos, split, pos - split);
        e.load_state(state.data(), pos);
    }
};

void exercise(Qwen4& e, bool graph, bool compressed) {
    const int slots[]{1, 2};
    const int lengths[]{11, 39}; // both incomplete 4-token blocks; one past sparse cutoff
    constexpr int steps = 4;
    const int32_t feed[steps][2]{{3, 5}, {2, 1}, {6, 4}, {1, 7}};
    std::array<std::array<Scores, 2>, steps> wanted{};
    std::vector<Save> checkpoints;
    std::array<float, 6 * 256> pixels;
    for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = std::sin(i*.1f) - .17f * std::cos(i*.47f);
    const Image image{3, 6, 3, pixels.data()}; // exercises phase crossing inside a pooled block
    for (int i = 0; i < 2; ++i) {
        e.bind(slots[i]);
        if (!i) e.images(&image, 1);
        std::vector<int32_t> prompt(lengths[i]);
        for (int t = 0; t < lengths[i]; ++t) prompt[t] = (t*t + i + t/4) % 8;
        e.eval(prompt.data(), i ? 32 : 7, false);
        e.eval(prompt.data() + (i ? 32 : 7), lengths[i] - (i ? 32 : 7), true);
        print(read(e.logits()));
        checkpoints.emplace_back(e);
        for (int j = 0; j < steps; ++j) {
            e.eval(&feed[j][i], 1, true);
            wanted[j][i] = read(e.logits());
            print(wanted[j][i]);
        }

        // Replace raw and pooled index rows, then restore non-block-aligned slices.
        e.copy_seq(0, slots[i]);
        e.bind(slots[i]);
        if (!i) e.images(&image, 1);
        std::vector<int32_t> overwrite(lengths[i], 7);
        for (int off = 0; off < lengths[i]; off += e.max_rows())
            e.eval(overwrite.data() + off, std::min(e.max_rows(), lengths[i] - off), false);
        checkpoints.back().restore(e, 5);
        const Save restored(e);
        require(restored.rows == checkpoints.back().rows && restored.state == checkpoints.back().state,
                "partial row restore or QSA tail state was not exact");
        for (int j = 0; j < steps; ++j) {
            const int32_t window[]{feed[j][i], 0, 7};
            e.window(window, 3); // rejected suffix may complete or overwrite an index block
            near(read(e.logits_of(0)), wanted[j][i], "window leaked tentative rows");
            e.keep(1);
            require(e.pos() == lengths[i] + j + 1, "window committed rejected rows");
        }
        checkpoints.back().restore(e);
    }
    e.bind(0);
    const Save idle(e);
    const auto before_record = e.rec_tries_;
    uint64_t recordings = 0;
    for (int j = 0; j < steps; ++j) {
        e.step(slots, feed[j], 2);
        for (int i = 0; i < 2; ++i) {
            near(read(e.logits_of(i)), wanted[j][i], "staggered step changed another slot's logits");
            e.bind(slots[i]);
            require(e.pos() == lengths[i] + j + 1, "step used the wrong position");
        }
        e.bind(0);
        require(Save(e).state == idle.state && e.pos() == idle.pos, "step altered inactive sequence state");
        if (j == steps - 2) recordings = e.rec_tries_;
    }
    if (graph) require(recordings > before_record && e.rec_tries_ == recordings,
                       "staggered batch did not replay its CUDA graph");
    // Restore only the later slot after real batched writes. A second batch
    // must use the restored cursor/state without rolling back its peer.
    e.bind(2);
    checkpoints[1].restore(e, 37);
    e.bind(0);
    const int32_t one[]{feed[0][1]};
    e.step(slots + 1, one, 1);
    near(read(e.logits_of(0)), wanted[0][1], "slot rollback kept later cache/state");
    e.bind(1);
    require(e.pos() == lengths[0] + steps, "slot rollback disturbed its peer");
    if (compressed) {
        e.bind(2);
        const auto before = Save(e);
        auto corrupted = checkpoints[1].rows;
        corrupted[0] ^= 0x7f;
        bool reject = false;
        try { e.load_rows(corrupted.data(), 0, checkpoints[1].pos, 0, checkpoints[1].pos); }
        catch (const std::runtime_error& x) { reject = std::string_view(x.what()).find("layout/version mismatch") != std::string_view::npos; }
        const Save after(e);
        require(reject && before.rows == after.rows && before.state == after.state, "wrong archive marker mutated the live slot");
    }
}
void exercise_leap_batch_snapshot(Qwen4& e) {
    if (!std::getenv("HERD_LEAP") || std::strcmp(std::getenv("HERD_LEAP"), "1")) return;
    e.bind(1);
    auto it = std::find_if(e.blocks_.begin(), e.blocks_.end(), [](const auto& b) { return b.gdn; });
    require(it != e.blocks_.end(), "missing GDN layer");
    auto& b = *it;
    float* snapshot = nullptr;
    require(cudaMalloc(&snapshot, e.rec_n_ * sizeof(float)) == cudaSuccess, "snapshot allocation failed");
    require(cudaMemset(snapshot, 0, e.rec_n_ * sizeof(float)) == cudaSuccess, "snapshot initialization failed");
    const Engine::Row rows[]{{1, e.pos(), snapshot}};
    e.rows_of_ = rows;
    e.n_rows_of_ = 1;
    e.gdn(b, 1);
    e.rows_of_ = nullptr;
    e.n_rows_of_ = 0;
    herd::leapquant::PackedHeadHeader header{};
    std::array<float, 128> out{};
    std::vector<float> conv(std::size_t(3) * e.conv_dim_), saved_conv(conv.size());
    std::vector<std::uint8_t> gdn(std::size_t(e.v_heads_) * herd::leapquant::kPackedHeadBytes), saved_gdn(gdn.size());
    require(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(e.st_)) == cudaSuccess, "GDN snapshot sync failed");
    require(cudaMemcpy(&header, snapshot + (b.s - e.state_), sizeof(header), cudaMemcpyDeviceToHost) == cudaSuccess,
            "GDN snapshot read failed");
    require(cudaMemcpy(out.data(), e.gated_, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess,
            "GDN output read failed");
    require(cudaMemcpy(conv.data(), b.past, conv.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(saved_conv.data(), snapshot + (b.past - e.state_), saved_conv.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess, "convolution snapshot read failed");
    require(cudaMemcpy(gdn.data(), b.s, gdn.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(saved_gdn.data(), snapshot + (b.s - e.state_), saved_gdn.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
            "compact GDN snapshot read failed");
    require(cudaFree(snapshot) == cudaSuccess, "snapshot free failed");
    require(conv == saved_conv, "batched convolution snapshot differs from its live state");
    require(gdn == saved_gdn, "batched GDN snapshot differs from its live state");
    require(header.magic == herd::leapquant::kPackMagic, "batched GDN snapshot did not capture compact state");
    require(std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }),
            "batched GDN snapshot produced non-finite output");
}
void exercise_vmm(Qwen4& e) {
    std::vector<int32_t> prefix(8192);
    for (size_t t=0;t<prefix.size();++t) prefix[t]=(t*13+t/7)%8;
    for (size_t i=0;i<prefix.size();i+=256) e.eval(prefix.data()+i,256,false);
    const int32_t token=3;
    e.eval(&token,1,true);
    const Save parked(e);
    print(read(e.logits()));
    const int32_t tentative[]{2,5,7};
    e.window(tentative,3);
    const auto accepted=read(e.logits_of(0));
    e.keep(1);
    require(e.pos()==parked.pos+1,"parked window accepted the wrong number of rows");
    parked.restore(e,1784);
    for (const int32_t t : {2,5,4}) {
        e.eval(&t,1,true);
        print(read(e.logits()));
    }
    // Record the speculative raw path separately from retained decode.
    print(accepted);
    e.reset();
    parked.restore(e,1784);
    const Save restored(e);
    require(parked.rows==restored.rows && parked.state==restored.state, "parked prefix did not survive exact archive round trip");
    for (const int32_t t : {2,5,4}) {
        e.eval(&t,1,true);
        print(read(e.logits()));
    }
    e.reset();
    e.eval(prefix.data(),256,false);
    e.eval(&token,1,true);
    print(read(e.logits()));
}

void exercise_hachi_batch(Qwen4& e, bool graph) {
    const int slots[]{1, 2};
    const int lengths[]{136, 144};
    constexpr int steps = 4;
    const int32_t feed[steps][2]{{3, 5}, {2, 1}, {6, 4}, {1, 7}};
    std::vector<int32_t> p0(lengths[0]), p1(lengths[1]);
    for (int t = 0; t < lengths[0]; ++t) p0[t] = (t * 7 + t / 5 + 1) % 8;
    for (int t = 0; t < lengths[1]; ++t) p1[t] = (t * 11 + t / 3 + 2) % 8;

    e.bind(0);
    const Save idle(e);
    e.bind(slots[0]);
    e.eval(p0.data(), lengths[0], false);
    for (int j = 0; j < steps; ++j) {
        e.eval(&feed[j][0], 1, true);
        const Scores single = read(e.logits());
        std::printf("eval_logits");
        for (float v : single) std::printf(" %.9g", v);
        std::puts("");
    }
    const int32_t probe = 4;
    e.eval(&probe, 1, true);
    const Scores after_probe = read(e.logits());

    e.bind(slots[0]);
    e.reset();
    e.bind(slots[0]);
    e.eval(p0.data(), lengths[0], false);
    e.bind(slots[1]);
    e.eval(p1.data(), lengths[1], false);
    e.bind(0);
    const auto before_record = e.rec_tries_;
    uint64_t recordings = 0;
    for (int j = 0; j < steps; ++j) {
        e.step(slots, feed[j], 2);
        print(read(e.logits_of(0)));
        print(read(e.logits_of(1)));
        for (int i = 0; i < 2; ++i) {
            e.bind(slots[i]);
            require(e.pos() == lengths[i] + j + 1, "hachi batch step used wrong position");
        }
        e.bind(0);
        require(Save(e).state == idle.state && e.pos() == idle.pos, "hachi batch step altered inactive slot");
        if (j == steps - 2) recordings = e.rec_tries_;
    }
    if (graph)
        require(recordings > before_record && e.rec_tries_ == recordings,
                "hachi batch step did not replay its CUDA graph");

    // Verify speculative window + keep after Hachi batch decode leaves no stale rows.
    e.bind(slots[0]);
    const int32_t win3[]{probe, 0, 7};
    e.window(win3, 3);
    near(read(e.logits_of(0)), after_probe, "hachi window diverged from single-token eval");
    e.keep(1);
    require(e.pos() == lengths[0] + steps + 1, "hachi window committed rejected rows");
}

void exercise_rewind_ext(Qwen4& e) {
    constexpr int prefix_n = 256, branch_n = 128;
    std::vector<int32_t> prefix(prefix_n), branch_a(branch_n, 7), branch_b(branch_n);
    for (int t = 0; t < prefix_n; ++t) prefix[t] = (t * 13 + t / 7) % 8;
    for (int t = 0; t < branch_n; ++t) branch_b[t] = (t * 3 + 1) % 8;
    const int32_t probe = 3;

    e.bind(0);
    for (int off = 0; off < prefix_n; off += e.max_rows()) {
        const int m = std::min(e.max_rows(), prefix_n - off);
        e.eval(prefix.data() + off, m, off + m == prefix_n);
    }
    const Save cp256(e);

    e.eval(branch_a.data(), branch_n, false);
    e.eval(&probe, 1, true);

    e.load_state(cp256.state.data(), cp256.pos);
    require(e.pos() == cp256.pos, "load_state did not restore pos");
    for (int off = 0; off < 64; off += 16) e.eval(branch_b.data() + off, 16, false);
    e.eval(branch_b.data() + 64, 64, false);
    e.eval(&probe, 1, true);
    const Scores got = read(e.logits());
    print(got);

    e.reset();
    for (int off = 0; off < prefix_n; off += e.max_rows()) {
        const int m = std::min(e.max_rows(), prefix_n - off);
        e.eval(prefix.data() + off, m, off + m == prefix_n);
    }
    for (int off = 0; off < 64; off += 16) e.eval(branch_b.data() + off, 16, false);
    e.eval(branch_b.data() + 64, 64, false);
    e.eval(&probe, 1, true);
    const Scores want = read(e.logits());
    print(want);

    near(got, want, "load_state rewind leaked stale BFLA/Hachi state");
}

void exercise_hachi_cohort_eb(Qwen4& e) {
    require(herd::hachi::prepare_batch_step != nullptr, "missing herd::hachi::prepare_batch_step");
    constexpr int len = 136;
    std::vector<int32_t> p(len);
    for (int t = 0; t < len; ++t) p[t] = (t * 7 + t / 5 + 1) % 8;
    const int32_t tok = 3;

    // Slot 1 seals via single-slot qwen_attention (defaults eb_keep_ratio <= 0 to 0.75f).
    // Feed in < kStageRows chunks so obs_q is absent and exact eb_keep_ratio (0.75 vs 0.50) governs kept count.
    e.bind(1);
    for (int off = 0; off < len; off += 16) e.eval(p.data() + off, std::min(16, len - off), false);
    e.eval(&tok, 1, true);
    const Scores single = read(e.logits());
    print(single);

    // Slot 2 prefill + batch seal via prepare_batch_step (must use identical default eb_keep_ratio).
    e.bind(2);
    for (int off = 0; off < len; off += 16) e.eval(p.data() + off, std::min(16, len - off), false);
    const int slot2 = 2;
    herd::hachi::prepare_batch_step(e, &slot2, 1, nullptr);
    e.eval(&tok, 1, true);
    const Scores batched = read(e.logits());
    print(batched);

    near(batched, single, "prepare_batch_step default eb_keep_ratio diverged from qwen_attention");
}

void exercise_yarn_hachi(Qwen4& e) {
    constexpr int prefix_n = 160;
    std::vector<int32_t> prefix(prefix_n);
    for (int t = 0; t < prefix_n; ++t) prefix[t] = (t * 5 + t / 11) % 8;
    e.bind(0);
    e.eval(prefix.data(), prefix_n, false);
    for (const int32_t tok : {2, 5, 1, 6}) {
        e.eval(&tok, 1, true);
        print(read(e.logits()));
    }
}

std::vector<int32_t> make_seq_tokens(int count, int salt) {
    std::vector<int32_t> out(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) out[size_t(i)] = (i * 13 + i / 7 + salt) % 8;
    return out;
}

void eval_chunked(Qwen4& e, const std::vector<int32_t>& toks, int chunk, bool logits_last) {
    for (size_t off = 0; off < toks.size(); off += size_t(chunk)) {
        const int m = int(std::min<size_t>(size_t(chunk), toks.size() - off));
        const bool last = off + size_t(m) == toks.size();
        e.eval(toks.data() + off, m, logits_last && last);
    }
}

void exercise_hachi_saw4(Qwen4& e, std::string_view spec, bool graph) {
    if (spec == "split_obs") {
        // 120 prefill (obs_end=120) + 12 small eval (no prefill obs refresh) + decode at 132 >= 128.
        eval_chunked(e, make_seq_tokens(120, 1), 120, false);
        eval_chunked(e, make_seq_tokens(12, 5), 12, false);
        for (int32_t t : {3, 5, 2, 6}) {
            e.eval(&t, 1, true);
            print(read(e.logits()));
        }
        return;
    }
    if (spec == "qsa_cross") {
        // Seal at 128 while QSA layer (top_k=160 -> dense_limit=163) is dense, then cross 163.
        eval_chunked(e, make_seq_tokens(128, 2), 128, false);
        const int32_t t0 = 4;
        e.eval(&t0, 1, true);
        print(read(e.logits()));
        eval_chunked(e, make_seq_tokens(32, 3), 32, false);
        for (int32_t t : {1, 6, 3, 5, 2, 4}) {
            e.eval(&t, 1, true);
            print(read(e.logits()));
        }
        return;
    }
    if (spec == "batch_cross") {
        const int slots[]{1, 2};
        e.bind(1);
        eval_chunked(e, make_seq_tokens(124, 1), 124, false);
        e.bind(2);
        eval_chunked(e, make_seq_tokens(124, 4), 124, false);
        e.bind(0);
        for (int step = 0; step < 8; ++step) {
            const int32_t feed[2]{(step + 1) % 8, (step * 3 + 2) % 8};
            e.step(slots, feed, 2);
            if (step == 0 || step == 4 || step == 7) {
                print(read(e.logits_of(0)));
                print(read(e.logits_of(1)));
            }
        }
        return;
    }
    if (spec == "batch_stagger") {
        const int slots[]{1, 2};
        const auto p1 = make_seq_tokens(136, 1);
        const auto p2 = make_seq_tokens(100, 3);
        e.bind(1);
        eval_chunked(e, p1, 136, false);
        for (int step = 0; step < 4; ++step) {
            const int32_t tok = (step * 2 + 1) % 8;
            e.eval(&tok, 1, true);
            std::printf("eval_logits");
            for (float v : read(e.logits())) std::printf(" %.9g", v);
            std::puts("");
        }
        e.bind(1);
        e.reset();
        e.bind(1);
        eval_chunked(e, p1, 136, false);
        e.bind(2);
        eval_chunked(e, p2, 100, false);
        e.bind(0);
        const auto before_rec = e.rec_tries_;
        uint64_t mid_rec = 0;
        for (int step = 0; step < 4; ++step) {
            const int32_t feed[2]{(step * 2 + 1) % 8, (step + 5) % 8};
            e.step(slots, feed, 2);
            print(read(e.logits_of(0)));
            print(read(e.logits_of(1)));
            if (step == 2) mid_rec = e.rec_tries_;
        }
        if (graph) require(mid_rec > before_rec && e.rec_tries_ == mid_rec,
                           "staggered Hachi batch did not replay its CUDA graph");
        return;
    }
    if (spec == "window_loadstate") {
        const auto p120 = make_seq_tokens(120, 1);
        const auto tail_a = make_seq_tokens(16, 2);
        const auto tail_b = make_seq_tokens(16, 6);
        const int32_t t_seal = 3, t_next = 5;
        const int32_t win[]{4, 0, 7};

        e.bind(0);
        eval_chunked(e, p120, 120, false);
        eval_chunked(e, tail_a, 16, false);
        e.eval(&t_seal, 1, true);
        e.eval(&win[0], 1, true);
        const auto clean_w0 = read(e.logits());

        e.reset();
        eval_chunked(e, p120, 120, false);
        eval_chunked(e, tail_b, 16, false);
        e.eval(&t_seal, 1, true);
        const auto want0 = read(e.logits());
        e.eval(&t_next, 1, true);
        const auto want1 = read(e.logits());

        e.reset();
        eval_chunked(e, p120, 120, false);
        const Save cp120(e);
        eval_chunked(e, tail_a, 16, false);
        e.eval(&t_seal, 1, true);
        e.window(win, 3);
        const auto w0 = read(e.logits_of(0));
        float max_wdiff = 0.0f;
        for (size_t i = 0; i < w0.size(); ++i) max_wdiff = std::max(max_wdiff, std::abs(w0[i] - clean_w0[i]));
        require(max_wdiff <= 0.05f, "sealed window diverged wildly from clean prefix");
        e.keep(1);
        require(e.pos() == 138, "sealed window committed wrong row count");
        for (int32_t t : {2, 6}) {
            e.eval(&t, 1, true);
            print(read(e.logits()));
        }

        // Rewind ONLY via load_state to 120 (< seal_end), overwrite with distinct tail_b, compare with fresh run.
        e.load_state(cp120.state.data(), cp120.pos);
        eval_chunked(e, tail_b, 16, false);
        e.eval(&t_seal, 1, true);
        const auto got0 = read(e.logits());
        e.eval(&t_next, 1, true);
        const auto got1 = read(e.logits());
        near(got0, want0, "load_state rewind < seal_end left stale Hachi/graph (step 0)");
        near(got1, want1, "load_state rewind < seal_end left stale Hachi/graph (step 1)");
        print(got0);
        print(got1);
        return;
    }
    if (spec == "partial_copy") {
        e.bind(1);
        eval_chunked(e, make_seq_tokens(136, 2), 136, false);
        const Save cp(e);
        std::array<Scores, 3> wanted{};
        const int32_t probe[]{3, 5, 1};
        for (int j = 0; j < 3; ++j) {
            e.eval(&probe[j], 1, true);
            wanted[size_t(j)] = read(e.logits());
            print(wanted[size_t(j)]);
        }
        const auto dirty = make_seq_tokens(8, 7);
        e.eval(dirty.data(), 8, false);
        cp.restore(e, 125);
        for (int j = 0; j < 3; ++j) {
            e.eval(&probe[j], 1, true);
            near(read(e.logits()), wanted[size_t(j)], "partial restore across sealed prefix diverged");
        }
        cp.restore(e);
        e.copy_seq(1, 2);
        e.bind(2);
        for (int j = 0; j < 3; ++j) {
            e.eval(&probe[j], 1, true);
            near(read(e.logits()), wanted[size_t(j)], "copy_seq from sealed slot diverged");
        }
        const int32_t win[]{2, 4, 6};
        e.window(win, 3);
        e.keep(1);
        e.copy_seq(0, 2);
        e.bind(1);
        require(e.pos() == 136, "slot 2 mutation altered slot 1 pos");
        for (int j = 0; j < 3; ++j) {
            e.eval(&probe[j], 1, true);
            near(read(e.logits()), wanted[size_t(j)], "slot 2 mutation corrupted sealed slot 1");
        }
        return;
    }
    if (spec == "vmm_window") {
        // Seal+punch at 8192, run 4 single-token evals while backing is parked, then window/keep + eval.
        eval_chunked(e, make_seq_tokens(8192, 0), 256, false);
        for (int32_t t : {3, 2, 5, 4}) {
            e.eval(&t, 1, true);
            print(read(e.logits()));
        }
        const int32_t win[]{6, 1, 7};
        e.window(win, 3);
        const auto w0 = read(e.logits_of(0));
        e.keep(1);
        print(w0);
        const int32_t t_after = 1;
        e.eval(&t_after, 1, true);
        print(read(e.logits()));
        return;
    }
    if (spec == "vmm_qsa_cross") {
        // Seal+punch at 8192 with top_k=10240 (dense_limit=10243), then cross 10243 into QSA sparse.
        eval_chunked(e, make_seq_tokens(8192, 1), 512, false);
        const int32_t t_seal = 4;
        e.eval(&t_seal, 1, true);
        print(read(e.logits()));
        eval_chunked(e, make_seq_tokens(2048, 3), 512, false);
        for (int32_t t : {2, 5, 1, 6, 3}) {
            e.eval(&t, 1, true);
            print(read(e.logits()));
        }
        return;
    }
    if (spec == "batch_inplace_restore") {
        const int slots[]{1, 2};
        // Save an alternate branch of exact length 139 first so restore happens at identical pos == 139.
        e.bind(1);
        eval_chunked(e, make_seq_tokens(136, 7), 136, false);
        for (int s = 0; s < 3; ++s) {
            const int32_t f[1]{(s + 5) % 8};
            e.step(slots, f, 1);
        }
        const Save cp1_alt(e);
        e.reset();

        e.bind(1);
        eval_chunked(e, make_seq_tokens(136, 1), 136, false);
        e.bind(2);
        eval_chunked(e, make_seq_tokens(136, 4), 136, false);
        e.bind(0);
        // Step 3 rounds: seals both slots on branch B and records batched CUDA/HIP graphs.
        for (int s = 0; s < 3; ++s) {
            const int32_t f[2]{(s + 1) % 8, (s + 3) % 8};
            e.step(slots, f, 2);
        }
        e.bind(2);
        const Save cp2(e);
        // Replace slot 1 IN-PLACE with branch A at the exact same pos == 139:
        // q4load invalidates Hachi slot state, while load_state sees pos == base->pos_.
        e.bind(1);
        cp1_alt.restore(e, 125);
        e.bind(2);
        cp2.restore(e);
        e.bind(0);
        const int32_t tail_feed[3][2]{{2, 6}, {5, 1}, {7, 3}};
        for (int s = 0; s < 3; ++s) {
            e.step(slots, tail_feed[s], 2);
            print(read(e.logits_of(0)));
            print(read(e.logits_of(1)));
        }
        return;
    }
    if (spec == "batch_asym_seal") {
        // Slot 1 >= min_seal_keys (136, sealed); slot 2 < min_seal_keys (40, dense unsealed).
        const int slots[]{1, 2};
        const auto p1 = make_seq_tokens(136, 1);
        const auto p2 = make_seq_tokens(40, 6);
        e.bind(1);
        eval_chunked(e, p1, 136, false);
        for (int s = 0; s < 4; ++s) {
            const int32_t tok = (s * 3 + 1) % 8;
            e.eval(&tok, 1, true);
            std::printf("eval_logits");
            for (float v : read(e.logits())) std::printf(" %.9g", v);
            std::puts("");
        }
        e.bind(1);
        e.reset();
        e.bind(1);
        eval_chunked(e, p1, 136, false);
        e.bind(2);
        eval_chunked(e, p2, 40, false);
        e.bind(0);
        for (int s = 0; s < 4; ++s) {
            const int32_t f[2]{(s * 3 + 1) % 8, (s + 2) % 8};
            e.step(slots, f, 2);
            print(read(e.logits_of(0)));
            print(read(e.logits_of(1)));
        }
        return;
    }
    if (spec == "batch_asym_qsa") {
        // Mixed QSA sparse slot 1 (166 > dense_limit=163) + dense Hachi sealed slot 2 (136).
        const int slots[]{1, 2};
        e.bind(1);
        eval_chunked(e, make_seq_tokens(166, 2), 166, false);
        e.bind(2);
        eval_chunked(e, make_seq_tokens(136, 5), 136, false);
        e.bind(0);
        for (int s = 0; s < 4; ++s) {
            const int32_t f[2]{(s + 4) % 8, (s * 2 + 1) % 8};
            e.step(slots, f, 2);
            print(read(e.logits_of(0)));
            print(read(e.logits_of(1)));
        }
        return;
    }
    if (spec == "batch_asym_img_hachi") {
        // Slot 1 has image spans (must bypass Hachi seal); slot 2 is text-only (Hachi sealed).
        const int slots[]{1, 2};
        std::array<float, 6 * 256> pixels;
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = std::sin(i * .13f) + .21f * std::cos(i * .37f);
        const Image img{3, 6, 3, pixels.data()};
        e.bind(2);
        eval_chunked(e, make_seq_tokens(136, 3), 136, false);
        for (int s = 0; s < 4; ++s) {
            const int32_t tok = (s * 5 + 2) % 8;
            e.eval(&tok, 1, true);
            std::printf("eval_logits");
            for (float v : read(e.logits())) std::printf(" %.9g", v);
            std::puts("");
        }
        e.bind(2);
        e.reset();
        e.bind(1);
        e.images(&img, 1);
        eval_chunked(e, make_seq_tokens(136, 1), 136, false);
        e.bind(2);
        eval_chunked(e, make_seq_tokens(136, 3), 136, false);
        e.bind(0);
        for (int s = 0; s < 4; ++s) {
            const int32_t f[2]{(s + 1) % 8, (s * 5 + 2) % 8};
            e.step(slots, f, 2);
            print(read(e.logits_of(0)));
            print(read(e.logits_of(1)));
        }
        return;
    }
    if (spec == "window_keep1_cross") {
        // Minimal valid speculative accept keep(1) / keep(2) crossing min_seal_keys=128 (win_=3).
        const int32_t win_pre[]{4, 1, 7};
        const int32_t win_post[]{3, 6, 2};
        const auto p127 = make_seq_tokens(127, 2);
        const auto p9 = make_seq_tokens(9, 5);
        std::vector<int32_t> clean_p128 = p127;
        clean_p128.push_back(win_pre[0]);
        std::vector<int32_t> clean_tail = p9;
        clean_tail.push_back(win_post[0]);
        clean_tail.push_back(win_post[1]);
        const int32_t probes[]{3, 6, 2};
        e.bind(0);
        // Split clean baseline at pos=128 so both paths trigger Hachi seal at identical prefix=128.
        eval_chunked(e, clean_p128, int(clean_p128.size()), false);
        eval_chunked(e, clean_tail, int(clean_tail.size()), false);
        std::array<Scores, 3> clean{};
        for (int j = 0; j < 3; ++j) {
            e.eval(&probes[j], 1, true);
            clean[size_t(j)] = read(e.logits());
        }
        e.reset();
        eval_chunked(e, p127, int(p127.size()), false);
        e.window(win_pre, 3);  // tentatively crosses min_seal_keys=128 (127 -> 130)
        bool rejected_zero = false;
        try { e.keep(0); } catch (const std::logic_error&) { rejected_zero = true; }
        require(rejected_zero, "keep(0) did not fail closed");
        e.keep(1);             // commits only token 128, rewinds rejected [129..130)
        require(e.pos() == 128, "keep(1) before seal wrong pos");
        eval_chunked(e, p9, int(p9.size()), false);
        require(e.pos() == 137, "eval after keep(1) wrong pos");
        e.window(win_post, 3); // multi-token draft after seal (137 -> 140)
        e.keep(2);
        require(e.pos() == 139, "keep(2) after seal wrong pos");
        for (int j = 0; j < 3; ++j) {
            e.eval(&probes[j], 1, true);
            const auto got = read(e.logits());
            near(got, clean[size_t(j)], "window+keep(1/2) crossing seal diverged from clean run");
            print(got);
        }
        return;
    }
    require(false, "unknown hachi-saw4 spec");
}
} // namespace

extern "C" int __wrap_main(int argc, char** argv) {
    try {
        require(argc == 4 || argc == 8,
                "usage: state-test MODEL eager|graph|cold-vmm|hachi-batch-eager|hachi-batch-graph|hachi-cohort-eb|rewind-ext|yarn-hachi-eager|yarn-hachi-graph|hachi-saw4 native|compressed [spec batch graphs max_ctx]");
        const std::string_view mode = argv[2];
        const bool hachi_saw4 = mode == "hachi-saw4";
        const bool graph = mode == "graph" || mode == "hachi-batch-graph" || mode == "yarn-hachi-graph" ||
            (hachi_saw4 && std::atoi(argv[6]) != 0);
        const bool vmm = mode == "cold-vmm";
        const bool hachi_batch = mode == "hachi-batch-eager" || mode == "hachi-batch-graph";
        const bool hachi_cohort_eb = mode == "hachi-cohort-eb";
        const bool rewind_ext = mode == "rewind-ext";
        const bool yarn_hachi = mode == "yarn-hachi-eager" || mode == "yarn-hachi-graph";
        const bool compressed = std::strcmp(argv[3], "compressed") == 0;
        Options opt;
        opt.model = argv[1];
        opt.graphs = graph;
        opt.kv_format = KvFmt::kQ8_0;
        opt.max_context = hachi_saw4 ? std::atoi(argv[7]) :
            vmm ? 8448 : (hachi_batch || hachi_cohort_eb || rewind_ext || yarn_hachi) ? 512 : 96;
        opt.prompt_batch = hachi_saw4 ? 512 :
            vmm ? 256 : (hachi_batch || hachi_cohort_eb || rewind_ext || yarn_hachi) ? 160 : 32;
        opt.window = 3;
        opt.threads = 2;
        opt.freeze_experts = true;
        opt.batch = hachi_saw4 ? std::atoi(argv[5]) : (vmm || rewind_ext || yarn_hachi) ? 0 : 2;
        opt.draft = false;
        auto engine = Engine::open(opt);
        auto& e = dynamic_cast<Qwen4&>(*engine);
        require(e.n_vocab() == 8 && e.n_gdn_ == 1 && e.has_ple_, "wrong model geometry");
        if (hachi_saw4) exercise_hachi_saw4(e, argv[4], graph);
        else if (vmm) exercise_vmm(e);
        else if (hachi_batch) exercise_hachi_batch(e, graph);
        else if (hachi_cohort_eb) exercise_hachi_cohort_eb(e);
        else if (rewind_ext) exercise_rewind_ext(e);
        else if (yarn_hachi) exercise_yarn_hachi(e);
        else {
            exercise(e, graph, compressed);
            exercise_leap_batch_snapshot(e);
        }
        std::puts("Qwen4 slot state PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
