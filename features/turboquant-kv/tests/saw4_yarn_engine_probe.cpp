// Standalone integration probe. Run via run_saw4_yarn_engine_probe.py; no model file.
#include "qwen35.hpp"
#include <herd/patch.hpp>
#include <hip/hip_runtime.h>
#include "saw4_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

extern const bool herd_yarn_no_session = true;

namespace herd::hachi {
// Same optional cohort API the batch-copy driver consumes.
bool plan_batch_graph(strata::poly::Engine&, const strata::poly::Engine::Row*, int, int,
                      std::vector<int>&);
void clear_batch_graph();
}

namespace {
using namespace strata::poly;
using herd::saw4::kHeadDim;
constexpr int rows = 2, context = 256, heads = 16, kv_heads = 2;
constexpr int q_width = heads * kHeadDim, kv_width = kv_heads * kHeadDim;
constexpr int code_row = herd::saw4::row_code_bytes(kv_width);
constexpr int scale_row = herd::saw4::row_scale_bytes(kv_width);
constexpr int cache_bytes = 2 * context * (code_row + scale_row);

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void ck(hipError_t err) { require(err == hipSuccess, hipGetErrorString(err)); }

struct Launches {
    int q = 0, kv = 0, h128 = 0, store = 0;
    bool matches(bool fused) const {
        return fused ? q == 1 && kv == 1 && h128 == 0 && store == 0
                     : q == 0 && kv == 0 && h128 == 1 && store == 2;
    }
};
thread_local Launches* traced = nullptr;

struct Output {
    std::array<float, rows * q_width> q{}, att{};
    std::array<float, rows> projection{};
    std::vector<uint8_t> cache = std::vector<uint8_t>(cache_bytes);

    void read(Qwen35& e) {
        ck(hipStreamSynchronize(static_cast<hipStream_t>(e.st_)));
        ck(hipMemcpy(q.data(), e.q_, sizeof(q), hipMemcpyDeviceToHost));
        ck(hipMemcpy(att.data(), e.att_, sizeof(att), hipMemcpyDeviceToHost));
        ck(hipMemcpy(projection.data(), e.ao_, sizeof(projection), hipMemcpyDeviceToHost));
        e.save_card_rows(0, context, cache.data());
    }

    float compare(const Output& ref, bool exact) const {
        require(cache == ref.cache, "packed K/V cache differs from eager reference");
        float max_error = 0.f;
        auto check = [&](const auto& a, const auto& b) {
            for (size_t i = 0; i < a.size(); ++i) {
                const float err = std::abs(a[i] - b[i]);
                require(std::isfinite(err) && err <= (exact ? 0.f : 1e-4f), "Q/attention/projection parity");
                if (err > max_error) max_error = err;
            }
        };
        check(q, ref.q);
        check(att, ref.att);
        check(projection, ref.projection);
        return max_error;
    }
};

void fixture(Qwen35& e) {
    hipStream_t stream;
    ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    e.st_ = stream;
    e.opt_.batch = 1;
    e.opt_.max_context = context;
    e.opt_.kv_format = KvFmt::kQ8_0;
    e.opt_.graphs = true;
    // Reserve the engine's normal 16-row arena even though this cohort uses two.
    e.rows_ = 16;
    e.lo_ = 0;
    e.hi_ = e.n_layer_ = e.n_attn_ = 1;
    e.blocks_.resize(1);
    e.layers_.resize(1);
    e.n_embd_ = 1;
    e.head_dim_ = kHeadDim;
    e.n_head_ = heads;
    e.n_kv_ = kv_heads;
    e.n_rot_ = 64;
    e.theta_scale_ = std::pow(1e7f, -2.f / 64.f);
    e.rms_eps_ = 1e-6f;
    e.alloc_caches();  // installed TurboQuant cache allocation, including the cohort's Hachi slot
    auto alloc = [&](int n) { return static_cast<float*>(e.dmalloc(n * sizeof(float), "probe scratch")); };
    auto weights = [&](int inputs, int outputs, unsigned seed) {
        std::vector<float> f(inputs * outputs);
        for (auto& x : f) {
            seed = 1664525u * seed + 1013904223u;
            x = float(int(seed >> 16) - 32768) / (32768.f * std::sqrt(float(inputs)));
        }
        auto* p = alloc(int(f.size()));
        ck(hipMemcpy(p, f.data(), f.size() * sizeof(float), hipMemcpyHostToDevice));
        return Dev{p, 0, inputs, outputs, 1.f};  // F32 weights; real Engine::lin and lin_pair
    };
    auto& b = e.blocks_[0];
    b.wq = weights(1, 2 * q_width, 241);
    b.wk = weights(1, kv_width, 423);
    b.wv = weights(1, kv_width, 611);
    b.wo = weights(q_width, 1, 42);
    b.q_norm = weights(1, kHeadDim, 333);
    b.k_norm = weights(1, kHeadDim, 777);
    e.xn_ = alloc(rows);
    e.qg_ = alloc(rows * 2 * q_width);
    e.q_ = alloc(rows * q_width);
    e.kraw_ = alloc(rows * kv_width);
    e.k_ = alloc(rows * kv_width);
    e.v_ = alloc(rows * kv_width);
    e.att_ = alloc(rows * q_width);
    e.ao_ = alloc(rows);
    e.score_ = alloc(e.chunk_ * heads * context);
    e.at_ = static_cast<long long*>(e.dmalloc(2 * rows * sizeof(long long), "probe coordinates"));
}

std::vector<uint8_t> inputs(Qwen35& e, int phase) {
    std::vector<uint8_t> cache(cache_bytes);
    // Valid packed nibbles and positive, finite, nonzero FP16 scale in both planes.
    for (int plane = 0; plane < 2; ++plane) {
        auto* codes = cache.data() + plane * context * (code_row + scale_row);
        auto* scales = codes + context * code_row;
        for (int i = 0; i < context * code_row; ++i) codes[i] = uint8_t(0x11 * (1 + (i + plane) % 7));
        for (int i = 0; i < context * scale_row; i += 2) scales[i + 1] = 0x28;
    }
    e.load_card_rows(cache.data(), 0, context, 0, context);
    const float x[rows] = {1.f + phase * .125f, -1.5f - phase * .125f};
    const long long at[2 * rows] = {128 + phase * 2, phase ? 524286 : 0,
                                   129 + phase * 2, phase ? 524287 : 1};
    ck(hipMemcpy(e.xn_, x, sizeof(x), hipMemcpyHostToDevice));
    ck(hipMemcpy(e.at_, at, sizeof(at), hipMemcpyHostToDevice));
    const auto stream = static_cast<hipStream_t>(e.st_);
    ck(hipMemsetAsync(e.q_, 0xff, rows * q_width * sizeof(float), stream));
    ck(hipMemsetAsync(e.att_, 0xff, rows * q_width * sizeof(float), stream));
    ck(hipMemsetAsync(e.ao_, 0xff, rows * sizeof(float), stream));
    return cache;
}

class Work {
public:
    explicit Work(Qwen35& e) : engine(e) {}
    void run() {
        const bool rec = engine.recording_, direct = engine.direct_;
        Launches observed;
        traced = &observed;
        engine.attn_rows(engine.blocks_[0], 0, rows);  // real Dobby-patched entry
        traced = nullptr;
        calls.push_back({rec, direct, observed});
    }
    struct Call { bool recording, direct; Launches launches; };
    std::vector<Call> calls;
private:
    Qwen35& engine;
};
} // namespace

// Observe the actual kernel submissions, including those captured then dropped.
// This wrapper forwards every launch to HIP without changing status or arguments.
extern "C" hipError_t __real_hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t);
extern "C" hipError_t __wrap_hipLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args,
                                            size_t shared, hipStream_t stream) {
    if (traced) {
        const auto* name = hipKernelNameRefByPtr(fn, stream);
        const std::string_view k = name ? name : "";
        traced->q += k.find("yarn_q_h128") != k.npos;
        traced->kv += k.find("encode_kv_rows") != k.npos;
        traced->h128 += k.find("rotate_h128_kernel") != k.npos;
        traced->store += k.find("encode_rows_kernel") != k.npos;
    }
    return __real_hipLaunchKernel(fn, grid, block, args, shared, stream);
}

int main(int argc, char** argv) try {
    require(argc == 2, "usage: saw4-yarn-engine-probe replay|forced|no-yarn");
    const std::string_view mode = argv[1];
    const bool forced = mode == "forced", yarn = mode != "no-yarn";
    require(forced || !yarn || mode == "replay", "unknown mode");
    setenv("HERD_TQ_KV", "saw4k4v", 1);
    setenv("HERD_HACHI", "1", 1);
    if (yarn) setenv("HERD_YARN_FACTOR", "2", 1);
    if (forced) {
        setenv("STRATA_POLY_STEP_RECORD_FAIL", "1", 1);
        setenv("STRATA_POLY_RECORD_FAIL", "1", 1);
    }
    require(herd::load_modules("turboquant-kv,yarn-rope") > 0, "seams not installed");
    Qwen35 e;
    fixture(e);
    Work work(e);
    std::function<void()> launch = [&] { work.run(); };
    std::vector<int> previous_key;
    float max_error = 0.f;
    for (int phase = 0; phase < (forced ? 2 : 3); ++phase) {
        // Replay the text shape with fresh inputs/turns, then switch the same
        // geometry to a cohort whose bound sequence contains an image.
        const bool image = phase == 2 && yarn;
        if (image) e.images_.push_back({4, 1, 1, nullptr});
        const Engine::Row cohort[rows] = {{0, 128 + phase * 2}, {0, 129 + phase * 2}};
        e.rows_of_ = cohort;
        e.n_rows_of_ = rows;
        const auto initial_cache = inputs(e, phase);
        std::vector<int> key{-rows, 0};  // same prefix as the batch-copy cohort caller
        require(herd::hachi::plan_batch_graph(e, cohort, rows, 1, key), "no production cohort plan");
        if (phase != 0) require((key != previous_key) == image, "unexpected production graph-key change");
        previous_key = key;
        launch();
        require(work.calls.size() == 1 && !work.calls[0].recording && !work.calls[0].direct &&
                work.calls[0].launches.matches(false), "eager seam did not submit the old Q/K/V path");
        Output want, got;
        want.read(e);
        for (int plane = 0; plane < 2; ++plane) {
            for (const auto& row : cohort) {
                const size_t scale = plane * context * (code_row + scale_row) +
                                     context * code_row + row.pos * scale_row;
                require(!std::equal(want.cache.begin() + scale, want.cache.begin() + scale + scale_row,
                                    initial_cache.begin() + scale), "eager seam did not write a target cache row");
            }
        }
        inputs(e, phase);
        work.calls.clear();
        ++e.step_no_;
        const bool replayed = e.step_replay(e.step_passes_, key, launch);
        if (forced) {
            require(!replayed && e.step_tries_ == size_t(phase + 1) &&
                    e.step_unrecorded_ == size_t(phase + 1) && e.step_passes_.empty() &&
                    work.calls.size() == 2 && work.calls[0].recording && !work.calls[0].direct &&
                    work.calls[0].launches.matches(true) && !work.calls[1].recording &&
                    !work.calls[1].direct && work.calls[1].launches.matches(false),
                    "forced step capture did not re-execute the unfused seam eagerly");
        } else if (phase == 0 || image) {
            require(replayed && work.calls.size() == 1 && work.calls[0].recording && !work.calls[0].direct &&
                    work.calls[0].launches.matches(yarn && !image), "recorded the wrong Q/K/V path");
        } else {
            require(replayed && work.calls.empty(), "expected replay of the cached engine graph");
        }
        got.read(e);
        const bool exact = forced || !yarn || image;
        max_error = std::fmax(max_error, got.compare(want, exact));
        if (forced) {
            inputs(e, phase);
            work.calls.clear();
            // Call an existing instantiation of Engine::record with the same
            // production callback. Its forced fallback runs with both flags set.
            require(!e.record(launch) && e.rec_tries_ == uint64_t(phase + 1) &&
                    e.rec_unrecorded_ == size_t(phase + 1) && work.calls.size() == 2 &&
                    work.calls[0].recording && !work.calls[0].direct && work.calls[0].launches.matches(true) &&
                    work.calls[1].recording && work.calls[1].direct && work.calls[1].launches.matches(false) &&
                    !e.recording_ && !e.direct_, "forced record did not run the original direct path");
            got.read(e);
            got.compare(want, true);
        }
        work.calls.clear();
        herd::hachi::clear_batch_graph();
    }
    e.rows_of_ = nullptr;
    std::printf("PASS: %s Qwen35 cohort seam; max Q/attention/projection abs error %.9g, packed K/V exact\n",
                argv[1], max_error);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
