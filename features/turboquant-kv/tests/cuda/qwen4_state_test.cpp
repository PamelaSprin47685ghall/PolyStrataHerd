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
} // namespace

extern "C" int __wrap_main(int argc, char** argv) {
    try {
        require(argc == 4, "usage: state-test MODEL eager|graph|cold-vmm native|compressed");
        const bool graph = std::strcmp(argv[2], "graph") == 0;
        const bool vmm = std::strcmp(argv[2], "cold-vmm") == 0;
        const bool compressed = std::strcmp(argv[3], "compressed") == 0;
        Options opt;
        opt.model = argv[1];
        opt.graphs = graph;
        opt.kv_format = KvFmt::kQ8_0;
        opt.max_context = vmm ? 8448 : 96;
        opt.prompt_batch = vmm ? 256 : 32;
        opt.window = 3;
        opt.threads = 2;
        opt.freeze_experts = true;
        opt.batch = vmm ? 0 : 2;
        opt.draft = false;
        auto engine = Engine::open(opt);
        auto& e = dynamic_cast<Qwen4&>(*engine);
        require(e.n_vocab() == 8 && e.n_gdn_ == 1 && e.has_ple_, "wrong model geometry");
        if (vmm) exercise_vmm(e);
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
