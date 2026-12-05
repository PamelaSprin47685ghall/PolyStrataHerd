#include "decode.hpp"
#include "grouped.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GGML_COMMON_DECL_HIP
#include <strata/quant/strata-quant-common.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

namespace {
namespace gm = herd::grouped_moe;
namespace ref = strata::poly;
namespace q8 = strata::kernels;
constexpr int k = gm::fp32_k, nr = gm::max_rows, width = 512, experts = 256, top = 8, layers = 40;

void require(bool ok, const char* message, int rows = 0) {
    if (!ok) { std::fprintf(stderr, "%s (R=%d)\n", message, rows); std::exit(1); }
}
void ck(hipError_t error) { require(error == hipSuccess, hipGetErrorString(error)); }

template<class T> struct Device {
    T* p;
    explicit Device(size_t n) { ck(hipMalloc(&p, n * sizeof(T))); }
    ~Device() { ck(hipFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const T* from, size_t n) const { ck(hipMemcpy(p, from, n * sizeof(T), hipMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) const {
        std::vector<T> v(n);
        ck(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

template<class T> void exact(const std::vector<T>& a, const std::vector<T>& b, const char* what, int rows) {
    require(a.size() <= b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0, what, rows);
}

struct Graph {
    hipStream_t stream;
    hipGraph_t graph;
    hipGraphExec_t executable;
    size_t nodes = 0;
    template<class Launch> Graph(hipStream_t s, Launch launch) : stream(s) {
        ck(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
        launch();
        ck(hipStreamEndCapture(s, &graph));
        ck(hipGraphGetNodes(graph, nullptr, &nodes));
        ck(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    }
    ~Graph() { ck(hipGraphExecDestroy(executable)); ck(hipGraphDestroy(graph)); }
    void run() { ck(hipGraphLaunch(executable, stream)); }
    float ms() {
        for (int i = 0; i < 3; ++i) run();
        hipEvent_t start, finish;
        ck(hipEventCreate(&start)); ck(hipEventCreate(&finish));
        std::array<float, 5> times{};
        constexpr int rounds = 12;
        for (auto& time : times) {
            ck(hipEventRecord(start, stream));
            for (int i = 0; i < rounds; ++i) run();
            ck(hipEventRecord(finish, stream));
            ck(hipEventSynchronize(finish));
            ck(hipEventElapsedTime(&time, start, finish));
            time /= rounds;
        }
        ck(hipEventDestroy(start)); ck(hipEventDestroy(finish));
        std::sort(times.begin(), times.end());
        return times[2];
    }
    double wall_ms(int rounds = 12) {
        for (int i = 0; i < 3; ++i) run();
        ck(hipStreamSynchronize(stream));
        std::array<double, 5> times{};
        for (auto& sample : times) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < rounds; ++i) run();
            ck(hipStreamSynchronize(stream));
            sample = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / rounds;
        }
        std::sort(times.begin(), times.end());
        return times[2];
    }
};

void abba(const char* label, int rows, Graph& a, Graph& b, int removed, int replays = 12) {
    require(a.nodes == b.nodes + removed * layers, "unexpected epilogue dispatch count", rows);
    std::printf("%s R=%d nodes=%zu->%zu A/B/B/A wall_ms=", label, rows, a.nodes, b.nodes);
    for (auto* graph : {&a, &b, &b, &a}) std::printf(" %.6f", graph->wall_ms(replays));
    std::puts("");
    std::fflush(stdout);
}

template<class T>
void clear(const Device<T>& d, size_t count, hipStream_t stream) {
    ck(hipMemsetAsync(d.p, 0xff, count * sizeof(T), stream));
}

template<class T>
void canary(const std::vector<T>& data, size_t active, const char* message, int rows) {
    const auto* start = reinterpret_cast<const unsigned char*>(data.data() + active);
    const auto* end = reinterpret_cast<const unsigned char*>(data.data() + data.size());
    require(std::all_of(start, end, [](unsigned char b) { return b == 0xff; }), message, rows);
}

void finite_q8(const std::vector<block_q8_1>& data, size_t active, int rows) {
    for (size_t i = 0; i < active; ++i) {
        const auto ds = __half22float2(data[i].ds);
        require(std::isfinite(ds.x) && std::isfinite(ds.y), "nonfinite epilogue Q8_1 scale/sum", rows);
    }
}

void random_floats(const Device<float>& d, size_t n, std::mt19937& rng, float magnitude) {
    std::vector<float> v(n);
    for (auto& a : v) a = float(int(rng() % 100001) - 50000) * (magnitude / 50000.0f);
    d.put(v.data(), n);
}

struct Work {
    hipStream_t s;
    Device<float> x{nr * k}, router, gate_w, logits{nr * experts}, scalar{nr + 1};
    Device<float> gu{nr * top * 2 * width}, activation{nr * top * width}, up{nr * width}, fo{(nr + 1) * k};
    Device<float> scales{experts}, wts{nr * top};
    Device<int32_t> ids{nr * top};
    Device<block_q8_1> qs{nr * top * width / 32};
    Device<block_q8_0> down;
    Device<gm::Groups> group{1};

    Work(hipStream_t stream, int n) : s(stream), router(size_t(n) * k * experts),
                                     gate_w(n * k), down(size_t(n) * k * width / 32) {
        std::mt19937 rng(451);
        random_floats(x, nr * k, rng, 0.125f);
        random_floats(router, size_t(n) * k * experts, rng, 0.15f);
        random_floats(gate_w, n * k, rng, 0.15f);
        random_floats(gu, nr * top * 2 * width, rng, 2.0f);
        random_floats(up, nr * width, rng, 8.0f);
        random_floats(scales, experts, rng, 2.0f);
        std::vector<block_q8_0> host(size_t(n) * k * width / 32);
        for (auto& w : host) {
            w.d = __float2half(float(int(rng() % 75) - 37) * 0x1p-16f);
            for (auto& code : w.qs) code = int8_t(int(rng() % 255) - 127);
        }
        down.put(host.data(), host.size());
        std::vector<float> scores(nr * experts);
        for (int row = 0; row < nr; ++row)
            for (int e = 0; e < experts; ++e) {
                // Ties, high dynamic range and overlapping winners.
                scores[row * experts + e] = e % 23 == row % 3 ? 35.f : float(int(rng() % 120) - 110);
            }
        logits.put(scores.data(), scores.size());
    }

    void router_product(bool fast, int layer, int rows) {
        const auto* w = router.p + size_t(layer) * experts * k;
        if (fast) gm::fp32(w, x.p, logits.p, experts, rows, s);
        else ref::gemv_f32(w, x.p, logits.p, k, experts, experts, rows, s);
    }

    void gemv(bool fast, int layer, int rows) {
        router_product(fast, layer, rows);
        const auto* w = gate_w.p + size_t(layer) * k;
        if (fast) gm::fp32(w, x.p, scalar.p, 1, rows, s);
        else ref::gemv_f32(w, x.p, scalar.p, k, 1, 1, rows, s);
    }

    void route(bool fast, int rows, int ne = experts) {
        if (fast) gm::route_groups(logits.p, ne, rows, ids.p, wts.p, group.p, s);
        else {
            ref::route_rows(logits.p, ne, top, rows, 0, 1.0f, nullptr, nullptr, true, 0.0f, ids.p, wts.p, s);
            gm::group(ids.p, rows * top, group.p, s);
        }
    }

    void shared(bool fast, int layer, int rows) {
        const auto* gw = gate_w.p + size_t(layer) * k;
        const auto* dw = down.p + size_t(layer) * k * width / 32;
        constexpr float limit = 1.5f;
        if (fast) {
            gm::shared_swiglu_q8(gu.p, up.p, qs.p, width, rows, limit, s, gw, x.p, scalar.p);
            gm::gated_down(dw, qs.p, fo.p, k, rows, scalar.p, s);
        } else {
            ref::swiglu_clamp(gu.p, up.p, activation.p, rows * width, limit, s);
            q8::native_quantize_q8_1(activation.p, qs.p, rows * width, 1, s);
            if (rows == 1) q8::native_q8_0_mmvq(dw, qs.p, fo.p, width, k, rows, s);
            else gm::dense(dw, qs.p, fo.p, width, k, rows, s);
            ref::gemv_f32(gw, x.p, scalar.p, k, 1, 1, rows, s);
            ref::mul_sigmoid(fo.p, scalar.p, k, rows, 1, true, s);
        }
    }

    void routed(bool fast, int rows) {
        const ref::ExpertScales es{scales.p, scales.p, ids.p};
        constexpr float limit = 1.25f;
        if (fast) gm::routed_swiglu_q8(gu.p, activation.p, qs.p, width, rows * top, limit, es, s);
        else {
            ref::swiglu_clamp_rows(gu.p, activation.p, width, rows * top, limit, s, &es);
            q8::native_quantize_q8_1(activation.p, qs.p, rows * top * width, 1, s);
        }
    }

    void verify_groups(int rows, const std::vector<int32_t>& picks) {
        const auto result = group.get(1)[0];
        bool used[nr * top] = {};
        int slots = 0;
        for (int g = 0; g < result.count; ++g) {
            require(result.start[g] == slots && result.size[g] > 0, "noncompact route groups", rows);
            for (int j = 0; j < result.size[g]; ++j) {
                const int slot = result.slots[slots++];
                require(slot < rows * top && !used[slot] && picks[slot] == result.expert[g], "route group slot", rows);
                used[slot] = true;
            }
        }
        require(slots == rows * top, "lost route slot", rows);
    }

    void parity() {
        std::vector<int32_t> old_ids;
        std::vector<float> old_wts, old_gemv, old_gate, old_shared;
        std::vector<block_q8_1> old_quant;
        for (int rows = nr; rows >= 1; --rows) {
            route(false, rows);
            ck(hipStreamSynchronize(s));
            const auto picks = ids.get(rows * top);
            const auto weights = wts.get(rows * top);
            Graph gr(s, [&] { route(true, rows); });
            for (int replay = 0; replay < 3; ++replay) {
                ck(hipMemsetAsync(wts.p, 0xff, weights.size() * sizeof(float), s));
                ck(hipMemsetAsync(ids.p, 0xff, picks.size() * sizeof(int32_t), s));
                ck(hipMemsetAsync(group.p, 0, sizeof(gm::Groups), s));
                if (replay == 0) route(true, rows); else gr.run();
                ck(hipStreamSynchronize(s));
                exact(picks, ids.get(rows * top), "route IDs", rows);
                exact(weights, wts.get(rows * top), "route weights", rows);
                verify_groups(rows, picks);
            }
            routed(false, rows);
            ck(hipStreamSynchronize(s));
            const auto want_q = qs.get(rows * top * width / 32);
            const auto want_a = activation.get(rows * top * width);
            Graph rg(s, [&] { routed(true, rows); });
            for (int replay = 0; replay < 3; ++replay) {
                ck(hipMemsetAsync(qs.p, 0xff, want_q.size() * sizeof(block_q8_1), s));
                ck(hipMemsetAsync(activation.p, 0xff, want_a.size() * sizeof(float), s));
                if (replay == 0) routed(true, rows); else rg.run();
                ck(hipStreamSynchronize(s));
                exact(want_q, qs.get(want_q.size()), "routed Q8_1 bytes", rows);
                exact(want_a, activation.get(want_a.size()), "routed activations", rows);
            }
            shared(false, 0, rows);
            ck(hipStreamSynchronize(s));
            const auto want_shared = fo.get(rows * k);
            const auto want_shared_q = qs.get(rows * width / 32);
            Graph sg(s, [&] { shared(true, 0, rows); });
            for (int replay = 0; replay < 3; ++replay) {
                ck(hipMemsetAsync(qs.p, 0xff, want_shared_q.size() * sizeof(block_q8_1), s));
                ck(hipMemsetAsync(fo.p, 0xff, want_shared.size() * sizeof(float), s));
                ck(hipMemsetAsync(scalar.p, 0xff, rows * sizeof(float), s));
                if (replay == 0) shared(true, 0, rows); else sg.run();
                ck(hipStreamSynchronize(s));
                exact(want_shared, fo.get(rows * k), "gated shared output", rows);
                exact(want_shared_q, qs.get(want_shared_q.size()), "shared Q8_1 bytes", rows);
            }
            if (rows == nr) {
                old_ids = picks; old_wts = weights; old_shared = want_shared; old_quant = want_q;
            } else {
                exact(picks, old_ids, "route prefix IDs", rows); exact(weights, old_wts, "route prefix weights", rows);
                exact(want_shared, old_shared, "shared prefix output", rows);
                exact(want_q, old_quant, "routed prefix Q8_1", rows);
            }
        }
        for (int rows = nr; rows >= 1; --rows) {
            gemv(false, 0, rows);
            ck(hipStreamSynchronize(s));
            const auto want = logits.get(rows * experts), gate = scalar.get(rows);
            Graph gg(s, [&] {
                gm::fp32(router.p, x.p, logits.p, experts, rows, s, gate_w.p, scalar.p, 1);
            });
            for (int replay = 0; replay < 3; ++replay) {
                ck(hipMemsetAsync(logits.p, 0xff, want.size() * sizeof(float), s));
                ck(hipMemsetAsync(scalar.p, 0xff, gate.size() * sizeof(float), s));
                if (replay == 0) gemv(true, 0, rows); else gg.run();
                ck(hipStreamSynchronize(s));
                exact(want, logits.get(rows * experts), "FP32 GEMV output", rows);
                exact(gate, scalar.get(rows), "FP32 GEMV gate", rows);
            }
            if (rows == nr) { old_gemv = want; old_gate = gate; }
            else { exact(want, old_gemv, "GEMV prefix", rows); exact(gate, old_gate, "gate prefix", rows); }
        }
        std::puts("R=1..16 bitwise stock, prefix, eager and repeated-graph parity: single/paired FP32, route & groups, SwiGLU Q8_1, gated down");
    }

    void changed_routes() {
        constexpr int rows = 13, ne = 193;
        Graph graph(s, [&] { route(true, rows, ne); });
        std::vector<float> scores(rows * ne, -INFINITY);
        for (int i = 0; i < rows * ne; ++i) scores[i] = float((i / ne + i % ne) % 31);
        for (int iter = 0; iter < 2; ++iter) {
            if (iter) {
                // The fused record must not retain old groups from its first replay.
                std::rotate(scores.begin(), scores.begin() + 73, scores.end());
            }
            logits.put(scores.data(), scores.size());
            route(false, rows, ne);
            ck(hipStreamSynchronize(s));
            const auto picks = ids.get(rows * top);
            const auto weights = wts.get(rows * top);
            ck(hipMemsetAsync(ids.p, 0xff, picks.size() * sizeof(int32_t), s));
            ck(hipMemsetAsync(group.p, 0, sizeof(gm::Groups), s));
            graph.run();
            ck(hipStreamSynchronize(s));
            exact(picks, ids.get(rows * top), "updated partial-width route IDs", rows);
            exact(weights, wts.get(rows * top), "updated partial-width route weights", rows);
            verify_groups(rows, picks);
        }
    }

    void bench(int rows) {
        enum Part { gemvs, routes, shared_ffn, routed_ffn, combined };
        constexpr const char* names[] = {"fp32-80", "route-group", "shared", "routed", "combined"};
        for (Part part : {gemvs, routes, shared_ffn, routed_ffn, combined}) {
            // Seed valid picks in the routed-only case; combined always routes first.
            route(false, rows);
            auto launch = [&](bool fast) {
                for (int il = 0; il < layers; ++il) {
                    if (part == gemvs) gemv(fast, il, rows);
                    if (part == combined) router_product(fast, il, rows);
                    if (part == routes || part == combined) route(fast, rows);
                    if (part == shared_ffn || part == combined) shared(fast, il, rows);
                    if (part == routed_ffn || part == combined) routed(fast, rows);
                }
            };
            Graph b(s, [&] { launch(true); }), a(s, [&] { launch(false); });
            std::printf("R=%d %s nodes stock=%zu fused=%zu B/A/A/B=", rows, names[part], a.nodes, b.nodes);
            for (Graph* graph : {&b, &a, &a, &b}) std::printf(" %.6f", graph->ms());
            std::puts(" ms");
        }
    }

};

// Exercise the shared seam against stock singleton products and the K-067
// grouped float pair, through quantization, scalar sigmoid and gated down.
void shared_pair(hipStream_t stream, int bench_rows) {
    const int images = bench_rows ? layers : 1;
    Work work(stream, images);
    constexpr size_t blocks = size_t(k) * width / 32;
    Device<block_q8_0> pair(2 * images * blocks);
    Device<block_q8_1> xq(nr * k / 32);
    std::mt19937 rng(704);
    std::vector<block_q8_0> host(2 * blocks);
    for (int layer = 0; layer < images; ++layer) {
        for (auto& w : host) {
            w.d = __float2half(float(int(rng() % 75) - 37) * 0x1p-16f);
            for (auto& code : w.qs) code = int8_t(int(rng() % 255) - 127);
        }
        ck(hipMemcpy(pair.p + layer * 2 * blocks, host.data(), host.size() * sizeof(host[0]), hipMemcpyHostToDevice));
    }
    q8::native_quantize_q8_1(work.x.p, xq.p, nr * k, 1, stream);
    enum Arm { stock, baseline, fused };
    auto launch = [&](Arm arm, int layer, int rows) {
        const auto* gw = pair.p + layer * 2 * blocks;
        const auto* uw = gw + blocks;
        if (arm == fused) {
            gm::shared_gate_up_q8(gw, uw, xq.p, work.qs.p, rows, 1.5f, stream,
                                  work.gate_w.p + layer * k, work.x.p, work.scalar.p);
        } else if (arm == baseline) gm::dense(gw, xq.p, work.gu.p, k, width, rows, stream, uw, work.up.p, width);
        else for (int r = 0; r < rows; ++r) {
            const auto* one = xq.p + r * k / 32;
            q8::native_q8_0_mmvq(gw, one, work.gu.p + r * width, k, width, 1, stream);
            q8::native_q8_0_mmvq(uw, one, work.up.p + r * width, k, width, 1, stream);
        }
        if (arm != fused) gm::shared_swiglu_q8(work.gu.p, work.up.p, work.qs.p, width, rows, 1.5f, stream,
                              work.gate_w.p + layer * k, work.x.p, work.scalar.p);
        gm::gated_down(work.down.p + layer * blocks, work.qs.p, work.fo.p, k, rows, work.scalar.p, stream);
    };
    if (bench_rows) {
        auto chain = [&](Arm arm) { for (int layer = 0; layer < layers; ++layer) launch(arm, layer, bench_rows); };
        Graph a(stream, [&] { chain(baseline); }), b(stream, [&] { chain(fused); });
        abba("shared", bench_rows, a, b, true);
        return;
    }
    for (int rows = 1; rows <= nr; ++rows) {
        launch(stock, 0, rows);
        ck(hipStreamSynchronize(stream));
        const auto want = work.fo.get(rows * k), gate = work.gu.get(rows * width), up = work.up.get(rows * width);
        const auto quant = work.qs.get(rows * width / 32);
        launch(baseline, 0, rows);
        ck(hipStreamSynchronize(stream));
        exact(gate, work.gu.get(gate.size()), "paired shared gate", rows);
        exact(up, work.up.get(up.size()), "paired shared up", rows);
        exact(quant, work.qs.get(quant.size()), "paired shared Q8_1 bytes", rows);
        exact(want, work.fo.get(want.size()), "paired shared output", rows);
        const auto sigmoid = work.scalar.get(rows);
        Graph replay(stream, [&] { launch(fused, 0, rows); });
        for (int rep = 0; rep < 3; ++rep) {
            clear(work.fo, (nr + 1) * k, stream);
            clear(work.qs, (nr + 1) * width / 32, stream);
            clear(work.scalar, nr + 1, stream);
            if (rep == 0) launch(fused, 0, rows); else replay.run();
            ck(hipStreamSynchronize(stream));
            const auto got = work.fo.get((nr + 1) * k), sg = work.scalar.get(nr + 1);
            const auto qs = work.qs.get((nr + 1) * width / 32);
            exact(want, got, "fused shared down output", rows);
            exact(sigmoid, sg, "fused shared scalar gate", rows);
            exact(quant, qs, "fused shared Q8_1 bytes", rows);
            finite_q8(qs, quant.size(), rows);
            require(std::all_of(got.begin(), got.begin() + rows * k, [](float v) { return std::isfinite(v); }),
                    "nonfinite fused shared result", rows);
            canary(got, want.size(), "fused shared down modified inactive rows", rows);
            canary(sg, sigmoid.size(), "fused shared scalar gate modified inactive rows", rows);
            canary(qs, quant.size(), "fused shared Q8_1 modified inactive rows", rows);
        }
    }
}
template<class W, class U = W>
void routed_pair(hipStream_t stream, int type, int bench_rows, int last_rows = 0, bool compact = false, int up_type = 0) {
    constexpr bool mixed = !std::is_same_v<W, U>;
    constexpr int pool = 48, nb = k / 256, blocks = width / 32, slots = nr * top;
    const int images = bench_rows ? 8 : 1;
    constexpr size_t gate_bytes = width * nb * sizeof(W), stride = gate_bytes + width * nb * sizeof(U);
    Device<unsigned char> weights(size_t(images) * pool * stride);
    Device<const void*> table(images * pool);
    Device<block_q8_1> x(nr * k / 32), qs((slots + 1) * blocks);
    Device<float> xn(nr * k), gu(slots * 2 * width), act(slots * width), gs(pool), us(pool);
    Device<int32_t> ids(slots);
    Device<gm::Groups> groups(1);
    std::mt19937 rng(481);
    random_floats(xn, nr * k, rng, 0.125f);
    random_floats(gs, pool, rng, 1.5f);
    random_floats(us, pool, rng, 2.0f);
    q8::native_quantize_q8_1(xn.p, x.p, nr * k, 1, stream);
    ck(hipStreamSynchronize(stream));
    std::vector<const void*> ptrs(images * pool);
    std::vector<unsigned char> host(pool * stride);
    auto fill = [&](auto type_tag, unsigned char* dest) {
        using Block = decltype(type_tag);
        for (size_t i = 0; i < width * nb; ++i) {
            Block w;
            auto* p = reinterpret_cast<unsigned char*>(&w);
            for (size_t j = 0; j < sizeof(Block); j += sizeof(uint32_t)) {
                const uint32_t word = rng();
                std::memcpy(p + j, &word, std::min(sizeof(Block) - j, sizeof(word)));
            }
            const auto scale = __float2half(float(int(rng() % 101) - 50) * 0x1p-12f);
            if constexpr (requires { w.dm; }) w.dm = __halves2half2(scale, __float2half(0x1p-10f));
            else w.d = scale;
            std::memcpy(dest + i * sizeof(Block), p, sizeof(Block));
        }
    };
    for (int layer = 0; layer < images; ++layer) {
        for (int e = 0; e < pool; ++e) {
            fill(W{}, host.data() + e * stride);
            fill(U{}, host.data() + e * stride + gate_bytes);
        }
        auto* device = weights.p + layer * pool * stride;
        ck(hipMemcpy(device, host.data(), host.size(), hipMemcpyHostToDevice));
        for (int e = 0; e < pool; ++e) ptrs[layer * pool + e] = device + e * stride;
    }
    table.put(ptrs.data(), ptrs.size());
    auto route = [&](int rows, int replay) {
        int32_t picks[slots];
        // The spread fixture visits min(R * top, 48) distinct experts;
        // compact repeats picks after the first twelve have been visited.
        const int row_step = replay == 2 ? 11 : replay == 3 ? 0 : compact ? 2 : top;
        for (int r = 0; r < rows; ++r)
            for (int e = 0; e < top; ++e)
                picks[r * top + e] = ((r * row_step + e) * 5 + replay) % (compact ? 12 : pool);
        ids.put(picks, rows * top);
        gm::group(ids.p, rows * top, groups.p, stream);
    };
    auto launch = [&](bool fused, int layer, int rows) {
        const q8::MmvqIds a{table.p + (layer % images) * pool, ids.p, 0, x.p, q8::native_q8_1_bytes(k),
                            top, gu.p, 2 * width, false, rows > 1 ? groups.p : nullptr, rows > 1};
        const ref::ExpertScales scales{gs.p, us.p, ids.p};
        constexpr float limit = 0.5f;
        if (fused) {
            if constexpr (mixed) gm::mixed_gate_up_q8(type, up_type, a, rows * top, width, gate_bytes,
                                                    qs.p, limit, scales.gate, scales.up, stream);
            else gm::routed_gate_up_q8(type, a, rows * top, width, qs.p, limit, scales.gate, scales.up, stream);
        } else {
            auto product = [&](int t, const q8::MmvqIds& p, int n) {
                require(rows == 1 ? q8::native_mmvq_ids(t, p, top, k, n, stream) :
                        gm::routed(t, p, rows * top, k, n, stream), "routed pair product", rows);
            };
            product(type, a, mixed ? width : 2 * width);
            if constexpr (mixed) {
                auto u = a;
                u.offset = gate_bytes;
                u.y += width;
                product(up_type, u, width);
            }
            gm::routed_swiglu_q8(gu.p, act.p, qs.p, width, rows * top, limit, scales, stream);
        }
    };
    const auto supported = [&](int rows) {
        if constexpr (mixed) return gm::mixed_gate_up_supported(type, up_type, k, width, rows * top);
        return gm::routed_gate_up_supported(type, k, width, rows * top);
    };
    if (bench_rows) {
        char label[32];
        const char* population = compact ? "compact" : "spread";
        if constexpr (mixed) std::snprintf(label, sizeof(label), "routed-%d-%d-%s", type, up_type, population);
        else std::snprintf(label, sizeof(label), "routed-%d-%s", type, population);
        for (int rows = bench_rows; rows <= last_rows; ++rows) {
            route(rows, 0);
            auto chain = [&](bool fused) {
                for (int layer = 0; layer < layers; ++layer) launch(fused, layer, rows);
            };
            const bool fused = supported(rows);
            Graph a(stream, [&] { chain(false); }), b(stream, [&] { chain(fused); });
            abba(label, rows, a, b, fused ? (mixed ? 2 : 1) : 0, (mixed || type == 10) ? 5 : 12);
        }
        return;
    }
    for (int rows = 1; rows <= nr; ++rows) {
        const bool fused = supported(rows);
        if (!fused) continue;
        Graph replay(stream, [&] { launch(true, 0, rows); });
        // The last compact replay gives each selected expert all R inputs.
        for (int rep = 0; rep < (compact && rows == nr ? 4 : 3); ++rep) {
            route(rows, rep);
            launch(false, 0, rows);
            ck(hipStreamSynchronize(stream));
            const auto expected = qs.get(rows * top * blocks);
            clear(qs, (slots + 1) * blocks, stream);
            if (rep == 0) launch(true, 0, rows); else replay.run();
            ck(hipStreamSynchronize(stream));
            const auto got = qs.get((slots + 1) * blocks);
            if (std::memcmp(expected.data(), got.data(), expected.size() * sizeof(block_q8_1))) {
                size_t block = 0;
                while (!std::memcmp(&expected[block], &got[block], sizeof(block_q8_1))) ++block;
                const auto a = __half22float2(expected[block].ds), b = __half22float2(got[block].ds);
                std::fprintf(stderr, "routed type=%d %s replay=%d slot=%zu block=%zu: ds=(%a,%a) vs (%a,%a)\n",
                             type, compact ? "compact" : "spread", rep, block / blocks, block % blocks,
                             a.x, a.y, b.x, b.y);
            }
            exact(expected, got, "fused routed Q8_1 bytes", rows);
            finite_q8(got, expected.size(), rows);
            canary(got, expected.size(), "fused routed Q8_1 modified inactive rows", rows);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    const auto status = hipGetDeviceCount(&devices);
    if (status == hipErrorNoDevice || (status == hipSuccess && devices == 0)) return 77;
    ck(status);
    hipDeviceProp_t prop;
    ck(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1030", 7) != 0) return 77;
    hipStream_t stream;
    ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    const auto bench_pair = argc == 2 && std::strcmp(argv[1], "--pair-bench") == 0;
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    const bool bench_shared = argc == 3 && std::strcmp(argv[1], "--shared-bench") == 0;
    const bool routed_args = argc == 4 || argc == 5;
    const bool compact = routed_args && std::strcmp(argv[1], "--routed-epilogue-bench-compact") == 0;
    const bool bench_routed = compact || (routed_args && std::strcmp(argv[1], "--routed-epilogue-bench") == 0);
    require(argc == 1 || bench || bench_pair || bench_shared || bench_routed,
            "usage: herd-grouped-moe-decode-test [--bench|--pair-bench|--shared-bench R|"
            "--routed-epilogue-bench[-compact] TYPE R [LAST_R]]");
    auto routed = [&](int type, int rows, int last_rows, bool compact_routes) {
        switch (type) {
        case 10: routed_pair<block_q2_K>(stream, type, rows, last_rows, compact_routes); break;
        case 17: routed_pair<block_iq2_xs>(stream, type, rows, last_rows, compact_routes); break;
        case 18: routed_pair<block_iq3_xxs>(stream, type, rows, last_rows, compact_routes); break;
        case 21: routed_pair<block_iq3_s>(stream, type, rows, last_rows, compact_routes); break;
        case 22: routed_pair<block_iq2_s>(stream, type, rows, last_rows, compact_routes); break;
        case 1810: routed_pair<block_iq3_xxs, block_q2_K>(stream, 18, rows, last_rows, compact_routes, 10); break;
        case 2210: routed_pair<block_iq2_s, block_q2_K>(stream, 22, rows, last_rows, compact_routes, 10); break;
        case 2118: routed_pair<block_iq3_s, block_iq3_xxs>(stream, 21, rows, last_rows, compact_routes, 18); break;
        default: require(false, "unknown routed format");
        }
    };
    if (bench_shared || bench_routed) {
        const int rows = std::atoi(argv[bench_shared ? 2 : 3]);
        const int last_rows = argc == 5 ? std::atoi(argv[4]) : rows;
        require(rows >= 1 && last_rows >= rows && last_rows <= nr, "invalid bench rows", rows);
        std::printf("%s %s\n", prop.name, prop.gcnArchName);
        if (bench_shared) shared_pair(stream, rows);
        else routed(std::atoi(argv[2]), rows, last_rows, compact);
    } else if (bench_pair) {
        constexpr int projections = 40, n1 = 8192, n2 = 4096, nb = k / 32;
        const size_t stride = size_t(n1 + n2) * nb;
        Device<block_q8_0> w(stride * projections);
        Device<block_q8_1> x(nr * nb);
        Device<float> a(nr * n1), b(nr * n2);
        // Clear all input bytes: the graph measures full matrix traffic
        // without allocating a second copy of the large weights on the host.
        ck(hipMemsetAsync(w.p, 0, stride * projections * sizeof(block_q8_0), stream));
        ck(hipMemsetAsync(x.p, 0, nr * nb * sizeof(block_q8_1), stream));
        ck(hipStreamSynchronize(stream));
        std::printf("%s %s\n", prop.name, prop.gcnArchName);
        for (int rows = 9; rows <= 16; ++rows) {
            auto launch = [&](bool fused) {
                for (int layer = 0; layer < projections; ++layer) {
                    const auto* first = w.p + layer * stride;
                    const auto* second = first + n1 * nb;
                    if (fused) gm::dense(first, x.p, a.p, k, n1, rows, stream, second, b.p, n2);
                    else {
                        gm::dense(first, x.p, a.p, k, n1, rows, stream);
                        gm::dense(second, x.p, b.p, k, n2, rows, stream);
                    }
                }
            };
            Graph fused(stream, [&] { launch(true); }), split(stream, [&] { launch(false); });
            std::printf("R=%d wide Q8 pair nodes %zu->%zu B/A/A/B=", rows, split.nodes, fused.nodes);
            for (Graph* graph : {&fused, &split, &split, &fused}) std::printf(" %.6f", graph->ms());
            std::puts(" ms");
        }
    } else {
        Work w(stream, bench ? layers : 1);
        if (bench) {
            std::printf("%s %s\n", prop.name, prop.gcnArchName);
            for (int rows = 1; rows <= nr; ++rows) w.bench(rows);
        } else {
            w.parity();
            w.changed_routes();
            shared_pair(stream, 0);
            for (int type : {10, 17, 18, 21, 22, 1810, 2210, 2118}) {
                routed(type, 0, 0, false);
                routed(type, 0, 0, true);
            }
        }
    }
    ck(hipStreamDestroy(stream));
}
