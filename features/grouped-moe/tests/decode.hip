#include "decode.hpp"
#include "grouped.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GGML_COMMON_DECL_HIP
#include <strata/quant/strata-quant-common.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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
        constexpr int rounds = 6;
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
};

void random_floats(const Device<float>& d, size_t n, std::mt19937& rng, float magnitude) {
    std::vector<float> v(n);
    for (auto& a : v) a = float(int(rng() % 100001) - 50000) * (magnitude / 50000.0f);
    d.put(v.data(), n);
}

struct Work {
    hipStream_t s;
    Device<float> x{nr * k}, router, gate_w, logits{nr * experts}, scalar{nr};
    Device<float> gu{nr * top * 2 * width}, activation{nr * top * width}, up{nr * width}, fo{nr * k};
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
    require(argc == 1 || bench || bench_pair, "usage: herd-grouped-moe-decode-test [--bench|--pair-bench]");
    if (bench_pair) {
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
        } else { w.parity(); w.changed_routes(); }
    }
    ck(hipStreamDestroy(stream));
}
