#if defined(HERD_SAW_BFLA_BENCH)
// Standalone RX 6800 attention benchmark; never links or launches strata-poly.
// First build herd-bfla-prefill-test and herd-turbo3-overhaul-test in the
// canonical directory. From repo root (inside the standard GPU flock):
//   p=build/wip-sage/features/turboquant-kv/CMakeFiles
//   c++ -O3 -std=c++20 -D__HIP_PLATFORM_AMD__ -Ifeatures/turboquant-kv/include \
//     -I/opt/rocm/core-10.2/include -DHERD_SAW_BFLA_BENCH=1 features/turboquant-kv/tests/turbo3_overhaul_test.cpp \
//     "$p/herd-bfla-prefill-test.dir/src/bfla_prefill.hip.o" \
//     "$p/herd-turbo3-overhaul-test.dir/src/attention_overhaul.hip.o" \
//     "$p/herd-turbo3-overhaul-test.dir/src/saw4.hip.o" \
//     "$p/herd-turbo3-overhaul-test.dir/src/turbo4.hip.o" \
//     -L/opt/rocm/core-10.2/lib -lhipblas -lamdhip64 -o /tmp/saw-bfla-bench
//   /tmp/saw-bfla-bench quality
//   /tmp/saw-bfla-bench 16384 full
//   /tmp/saw-bfla-bench 65536 full
// Use tail to sample the last slice; decode runs at n=1/4/8 in both modes.
#include "attention_gpu.hpp"
#include "bfla_prefill.hpp"
#include "saw4_gpu.hpp"

#include <herd_gpu/runtime.hpp>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace herd;
constexpr int Heads = 16, Kv = 2, Dim = 256, Layers = 10, Slice = 1024;
constexpr int QWidth = Heads * Dim, KVWidth = Kv * Dim;
constexpr size_t ScratchWords = size_t(16) << 20;
constexpr auto Codec = turbo3::KvCodec::kSaw4K4V;

void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}
void check(hipError_t error) {
    if (error == hipSuccess) return;
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(error));
    std::exit(2);
}
void check(hipblasStatus_t error) {
    if (error == HIPBLAS_STATUS_SUCCESS) return;
    std::fprintf(stderr, "HIPBLAS: %d\n", int(error));
    std::exit(2);
}
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Device() { check(hipFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
struct Blas {
    hipblasHandle_t handle;
    Blas() { check(hipblasCreate(&handle)); }
    ~Blas() { check(hipblasDestroy(handle)); }
};
struct Timer {
    hipEvent_t first, last;
    Timer() { check(hipEventCreate(&first)); check(hipEventCreate(&last)); }
    ~Timer() { check(hipEventDestroy(first)); check(hipEventDestroy(last)); }
    template<class F> double run(F&& f) {
        check(hipEventRecord(first));
        f();
        check(hipEventRecord(last));
        check(hipEventSynchronize(last));
        float ms;
        check(hipEventElapsedTime(&ms, first, last));
        return ms;
    }
};
void half_gemm(void* b, bool trans, int m, int n, int k, float alpha, const void* a,
               int lda, int64_t sa, const void* q, int ldq, int64_t sq, float beta,
               float* c, int ldc, int64_t sc, int batches) {
    check(hipblasGemmStridedBatchedEx(static_cast<hipblasHandle_t>(b),
        trans ? HIPBLAS_OP_T : HIPBLAS_OP_N, HIPBLAS_OP_N, m, n, k, &alpha,
        a, HIP_R_16F, lda, sa, q, HIP_R_16F, ldq, sq, &beta, c, HIP_R_32F,
        ldc, sc, batches, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

struct Suite {
    const int context, end;
    const size_t codes_len, scales_len;
    Device<float> raw, q, out, score;
    Device<uint8_t> kc, vc;
    Device<uint16_t> ks, vs;
    Blas blas;
    Timer total, phase;
    bfla::LayerIndex index;
    bfla::Config config;
    std::vector<float> query;

    explicit Suite(int n, bool drift)
        : context(n), end(n - 9), codes_len(size_t(n) * KVWidth / 2),
          scales_len(size_t(n) * KVWidth / 128), raw(size_t(n) * KVWidth),
          q(size_t(Slice) * QWidth), out(size_t(Slice) * QWidth), score(ScratchWords),
          kc(Layers * codes_len), vc(Layers * codes_len), ks(Layers * scales_len),
          vs(Layers * scales_len), query(size_t(Slice) * QWidth) {
        std::mt19937 rng(17017);
        std::normal_distribution<float> normal;
        std::vector<float> keys(size_t(n) * KVWidth), center(QWidth);
        for (auto& x : keys) x = normal(rng);
        for (size_t i = 0; i < query.size(); ++i) {
            if (i < center.size()) center[i] = normal(rng);
            if (i % (64 * QWidth) == 0) for (auto& x : center) x = normal(rng);
            query[i] = center[i % QWidth] + 0.12f * normal(rng);
        }
        if (drift) {
            // Correlated 32-row topics survive prototype quantization and
            // produce both coherent sparse groups and real dense fallback runs.
            for (int r = 0; r < n; ++r) {
                const int block = r / bfla::kBlockSize;
                if (block != 13 && block != 19) continue;
                for (int h = 0; h < Kv; ++h)
                    keys[(size_t(r) * Kv + h) * Dim + (block == 13 ? 0 : 1)] += 12.f;
            }
            for (int r = 0; r < Slice; ++r) {
                const int group = r / bfla::kQueryGroup;
                const int topic = r % bfla::kQueryGroup >= 124 && group % 3 == 0 ? 1 : 0;
                for (int h = 0; h < Heads; ++h)
                    query[(size_t(r) * Heads + h) * Dim + topic] += 32.f;
            }
        }
        check(hipMemcpy(raw.p, keys.data(), keys.size() * sizeof(float), hipMemcpyHostToDevice));
        upload_queries();
        saw4::store_key(raw.p, kc.p, ks.p, KVWidth, 0, n, nullptr, nullptr);
        saw4::store_value(raw.p, vc.p, vs.p, KVWidth, 0, n, nullptr, nullptr);
        // Independent buffers make the ten-layer working set exceed L2.
        for (int l = 1; l < Layers; ++l) {
            check(hipMemcpyAsync(kc.p + l * codes_len, kc.p, codes_len, hipMemcpyDeviceToDevice));
            check(hipMemcpyAsync(vc.p + l * codes_len, vc.p, codes_len, hipMemcpyDeviceToDevice));
            check(hipMemcpyAsync(ks.p + l * scales_len, ks.p, scales_len * sizeof(uint16_t), hipMemcpyDeviceToDevice));
            check(hipMemcpyAsync(vs.p + l * scales_len, vs.p, scales_len * sizeof(uint16_t), hipMemcpyDeviceToDevice));
        }
        config.enabled = true;
        index.ensure_capacity(524288, Kv);
        for (int pos = 0; pos < end; pos += Slice)
            bfla::update_index_f32(index, raw.p + size_t(pos) * KVWidth, pos,
                std::min(Slice, end - pos), Kv, Dim, nullptr);
        index.remember_queries(q.p, end, std::min(Slice, end), Heads, nullptr);
        check(hipDeviceSynchronize());
        const size_t eager = index.allocated_bytes() +
            size_t(524288 / bfla::kBlockSize - index.cap_blocks) * bfla::kSubBlocksPerBlock * Kv * bfla::kPrototypeBytes;
        std::printf("index context=%d bytes/layer=%zu eager524288=%zu saved_10_layers=%zu\n",
                    context, index.allocated_bytes(), eager, (eager - index.allocated_bytes()) * Layers);
    }
    void upload_queries() {
        check(hipMemcpy(q.p, query.data(), query.size() * sizeof(float), hipMemcpyHostToDevice));
    }
    void decode() {
        saw4::rotate_query_h128(q.p, QWidth, 8, nullptr);
        for (int tokens : {1, 4, 8}) {
            auto step = [&] {
                for (int l = 0; l < Layers; ++l)
                    turbo3::attend_split_k_decode(q.p, reinterpret_cast<const int8_t*>(kc.p + l * codes_len),
                        ks.p + l * scales_len, vc.p + l * codes_len, out.p, Dim, Heads, Kv, end - tokens,
                        tokens, false, 1.f / 16, nullptr, false, score.p, 0, context, nullptr, 0, false,
                        vs.p + l * scales_len, Codec);
            };
            step();
            std::array<double, 3> samples;
            for (double& ms : samples) ms = total.run([&] { for (int i = 0; i < 32; ++i) step(); }) / 32;
            std::sort(samples.begin(), samples.end());
            std::printf("decode context=%d tokens=%d layers=%d ms=%.5f [%.5f,%.5f]\n",
                        context, tokens, Layers, samples[1], samples[0], samples[2]);
        }
        upload_queries();
    }
    void prefill(bool grouped, bool full) {
        const int from = full ? 0 : context - Slice;
        const size_t pw = bfla::group_plan_words(end);
        const size_t ww = std::max(bfla::group_workspace_words(end, Heads), bfla::plan_workspace_words(end, Heads));
        Device<int> plans(pw * Slice / bfla::kQueryGroup), work(ww);
        Device<bfla::GroupRoute> routes(Slice / bfla::kQueryGroup);
        std::vector<bfla::GroupRoute> host_routes(Slice / bfla::kQueryGroup);
        int calls = 0, drift_rows = 0;
        uint64_t support_digest = 14695981039346656037ull;
        std::vector<int> host_plan(pw);
        double planner = 0, hss = 0, dense = 0, pairs = 0, available = 0;
        const auto attend = [&](int layer, int pos, int at, int n, const bfla::DevicePlan* map,
                                const bfla::GroupPlan* group) {
            const size_t off = size_t(at - pos) * QWidth;
            turbo3::attend_prefill_turbo3(q.p + off, reinterpret_cast<const int8_t*>(kc.p + layer * codes_len),
                ks.p + layer * scales_len, vc.p + layer * codes_len, out.p + off, Dim, Heads, Kv, at, n,
                false, 1.f / 16, 0, 0, false, blas.handle, score.p, ScratchWords, nullptr, 0, nullptr,
                false, vs.p + layer * scales_len, Codec, nullptr, 0, map, half_gemm, group);
        };
        // Preload the BLAS solutions before measuring. Results include index
        // queries, metadata readback and FP16 attention, not KV encoding.
        attend(0, end - Slice, end - Slice, 128, nullptr, nullptr);
        check(hipDeviceSynchronize());
        for (int pos = from; pos < end; pos += Slice) {
            const int last = std::min(pos + Slice, end);
            const int sparse_end = bfla::sparse_prompt_end(pos, last, end, config.protected_tail);
            const int begin = std::min(sparse_end, std::max(pos, config.min_keys));
            for (int l = 0; l < Layers; ++l) {
                if (begin > pos) dense += phase.run([&] { attend(l, pos, pos, begin - pos, nullptr, nullptr); });
                if (grouped && begin < sparse_end) {
                    const int groups = (sparse_end - begin + bfla::kQueryGroup - 1) / bfla::kQueryGroup;
                    planner += phase.run([&] {
                        check(hipMemsetAsync(routes.p, 0, groups * sizeof(bfla::GroupRoute), nullptr));
                        for (int i = 0; i < groups; ++i) {
                            const int at = begin + i * bfla::kQueryGroup;
                            calls += bfla::plan_prefill_group(index, config, q.p, pos, at,
                                std::min(sparse_end, at + bfla::kQueryGroup), Heads, Kv, end,
                                plans.p + i * pw, routes.p + i, work.p, ww, nullptr);
                        }
                        check(hipMemcpy(host_routes.data(), routes.p, groups * sizeof(bfla::GroupRoute), hipMemcpyDeviceToHost));
                    });
                    if (l == 0) {
                        const auto mix = [&](uint64_t word) { support_digest = (support_digest ^ word) * 1099511628211ull; };
                        for (int i = 0; i < groups; ++i) {
                            const auto& route = host_routes[i];
                            mix(route.keys);
                            for (auto mask : route.dense_rows) mix(mask);
                            const int stop = std::min(sparse_end, begin + (i + 1) * bfla::kQueryGroup);
                            if (!route.keys || route.keys == stop) continue;
                            const size_t count = bfla::group_plan_words(route.keys);
                            check(hipMemcpy(host_plan.data(), plans.p + i * pw, count * sizeof(int), hipMemcpyDeviceToHost));
                            for (size_t j = 0; j < count; ++j) mix(host_plan[j]);
                        }
                    }
                    hss += phase.run([&] {
                        for (int i = 0; i < groups; ++i) {
                            const int at = begin + i * bfla::kQueryGroup;
                            const int n = std::min(sparse_end - at, bfla::kQueryGroup);
                            const auto route = host_routes[i];
                            bfla::attend_group_runs(route, plans.p + i * pw, at, at + n,
                                [&](int first, int m, const bfla::GroupPlan* group) {
                                    attend(l, pos, first, m, nullptr, group);
                                    pairs += double(m) * (group ? group->keys : first + m);
                                });
                            for (auto mask : route.dense_rows) drift_rows += std::popcount(mask);
                            available += double(n) * (at + n);
                        }
                    });
                } else for (int at = begin; at < sparse_end; at += bfla::kQueryAlign) {
                    const int n = std::min(sparse_end - at, bfla::kQueryAlign);
                    const int start = std::max(pos, at - 3);
                    bfla::DevicePlan map{};
                    planner += phase.run([&] {
                        calls += bfla::plan_prefill_rows_f32(index, config, q.p + size_t(start - pos) * QWidth,
                            start, at, at + n, Heads, Kv, Dim, end, work.p, ww, map, nullptr);
                    });
                    hss += phase.run([&] { attend(l, pos, at, n, map.rows ? &map : nullptr, nullptr); });
                    pairs += double(n) * (map.rows ? map.sparse_rows : at + n);
                    available += double(n) * (at + n);
                }
                if (last > sparse_end)
                    dense += phase.run([&] { attend(l, pos, sparse_end, last - sparse_end, nullptr, nullptr); });
            }
        }
        std::printf("prefill context=%d rows=%d layers=%d mode=%s planner_ms=%.3f HSS_attention_ms=%.3f "
                    "dense_attention_ms=%.3f sum_ms=%.3f plans=%d physical_pair_ratio=%.5f drift_rows=%d\n",
                    context, end - from, Layers, grouped ? "grouped" : "logical16", planner, hss,
                    dense, planner + hss + dense, calls, pairs / available, drift_rows);
        if (grouped) std::printf("support digest=%016llx\n", static_cast<unsigned long long>(support_digest));
    }
};

// Exercise the real GPU planner, the production run router, SAW4 storage,
// and Tensile attention on an in-group retrieval change and reversion.
void check_topic_shift() {
    constexpr int pos = 12288, n = bfla::kQueryGroup, end = pos + n, a = 41, b = 50;
    constexpr float scale = 1.f / 16;
    std::vector<float> q(size_t(n) * QWidth), k(size_t(end) * KVWidth), v(k.size());
    for (int r = 0; r < n; ++r)
        for (int h = 0; h < Heads; ++h) {
            float* row = q.data() + (size_t(r) * Heads + h) * Dim;
            const bool shifted = (r >= 17 && r < 31) || (r >= 64 && r < 80);
            row[shifted] = shifted ? 40.f : 64.f;
            // Large position-dependent query motion orthogonal to the stored
            // prototypes and keys must not change the routing or dense oracle.
            if (r) row[4 + (r % 2)] = (r % 2) ? 96.f : -96.f;
        }
    for (int r = 0; r < end; ++r)
        for (int h = 0; h < Kv; ++h) {
            float* key = k.data() + (size_t(r) * Kv + h) * Dim;
            float* val = v.data() + (size_t(r) * Kv + h) * Dim;
            if (r / 64 == a) { key[0] = 4.f; val[0] = 1.f; }
            if (r / 64 == b) { key[1] = 4.f; val[0] = -1.f; }
            // Deliberately stronger but invisible when the topic first shifts.
            if (r == pos + 30 || r == pos + 79) { key[1] = 12.f; val[0] = 2.f; }
        }
    Device<float> dk(k.size()), dv(v.size()), dq(q.size()), out(q.size()), score(ScratchWords);
    Device<uint8_t> kc(k.size() / 2), vc(v.size() / 2);
    Device<uint16_t> ks(k.size() / 128), vs(v.size() / 128);
    check(hipMemcpy(dq.p, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(dk.p, k.data(), k.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(dv.p, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice));
    saw4::store_key(dk.p, kc.p, ks.p, KVWidth, 0, end, nullptr, nullptr);
    saw4::store_value(dv.p, vc.p, vs.p, KVWidth, 0, end, nullptr, nullptr);
    bfla::Config cfg; cfg.enabled = true;
    bfla::LayerIndex index;
    index.ensure_capacity(end, Kv);
    bfla::update_index_f32(index, dk.p, 0, end, Kv, Dim, nullptr);
    const auto ww = bfla::group_workspace_words(end, Heads);
    Device<int> blocks(bfla::group_plan_words(end)), work(ww);
    Device<bfla::GroupRoute> device_route(1);
    require(bfla::plan_prefill_group(index, cfg, dq.p, pos, pos, end, Heads, Kv, end + cfg.protected_tail,
        blocks.p, device_route.p, work.p, ww, nullptr), "construct adversarial shared support");
    bfla::GroupRoute route;
    check(hipMemcpy(&route, device_route.p, sizeof(route), hipMemcpyDeviceToHost));
    const int nominal = route.keys;
    require(nominal > 0 && nominal < end, "coherent anchor must actually use sparse support");
    require(bfla::plan_prefill_group(index, cfg, dq.p, pos, pos, end, Heads, Kv, 65536,
        blocks.p, device_route.p, work.p, ww, nullptr), "construct long-prompt shared support");
    check(hipMemcpy(&route, device_route.p, sizeof(route), hipMemcpyDeviceToHost));
    require(route.keys == (nominal / bfla::kBlockSize * 3 / 4) * bfla::kBlockSize,
            "concentrated prototype mass permits a tighter long-prompt plan");
    std::vector<int> ids(route.keys / bfla::kBlockSize);
    check(hipMemcpy(ids.data(), blocks.p, ids.size() * sizeof(int), hipMemcpyDeviceToHost));
    require(std::binary_search(ids.begin(), ids.end(), a) && !std::binary_search(ids.begin(), ids.end(), b),
        "past-only shared support does not see the late needle");
    Blas blas;
    const auto attend = [&](int at, int rows, const bfla::GroupPlan* group) {
        const size_t offset = size_t(at - pos) * QWidth;
        turbo3::attend_prefill_turbo3(dq.p + offset, reinterpret_cast<const int8_t*>(kc.p), ks.p, vc.p,
            out.p + offset, Dim, Heads, Kv, at, rows, false, scale, 0, 0, false, blas.handle, score.p,
            ScratchWords, nullptr, 0, nullptr, false, vs.p, Codec, nullptr, 0, nullptr, half_gemm, group);
    };
    auto fetch = [&] {
        std::vector<float> got(q.size());
        check(hipMemcpy(got.data(), out.p, got.size() * sizeof(float), hipMemcpyDeviceToHost));
        return got;
    };
    const bfla::GroupPlan shared{blocks.p, route.keys};
    attend(pos, n, &shared);
    const auto unguarded = fetch();
    bfla::attend_group_runs(route, blocks.p, pos, end, attend);
    const auto guarded = fetch();
    saw4::gather_key(kc.p, ks.p, dk.p, KVWidth, 0, end, nullptr);
    saw4::gather_value(vc.p, vs.p, dv.p, KVWidth, 0, end, nullptr);
    check(hipMemcpy(k.data(), dk.p, k.size() * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(v.data(), dv.p, v.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int r : {0, 16, 17, 29, 30, 31, 63, 64, 79, 80, 127}) {
        const bool changed = (r >= 17 && r < 31) || (r >= 64 && r < 80);
        double z = 0, kept = 0, y = 0;
        for (int j = 0; j <= pos + r; ++j) {
            const size_t off = size_t(j) * KVWidth;
            const float* query = q.data() + size_t(r) * QWidth;
            const double dot = double(k[off + changed]) * query[changed] +
                double(k[off + 4 + (r % 2)]) * query[4 + (r % 2)];
            const double w = std::exp(dot * scale - 24);
            z += w;
            y += w * v[off];
            if (std::binary_search(ids.begin(), ids.end(), j / bfla::kBlockSize)) kept += w;
        }
        const double omitted = 1 - kept / z;
        const double want = y / z;
        for (int h = 0; h < Heads; ++h) {
            const size_t off = (size_t(r) * Heads + h) * Dim;
            require(std::abs(guarded[off] - want) < 1e-3, "guarded attention must match the dense causal oracle");
            if (changed && r < 30) require(omitted > .98 && std::abs(unguarded[off] - want) > .9,
                "the unguarded shared path must exhibit the topic-shift regression before the new key is visible");
            if (!changed) require(std::abs(guarded[off] - unguarded[off]) < 1e-5,
                "later queries must not change earlier or recovered coherent rows");
        }
        std::printf("quality row=%d omitted=%.6f unguarded=%.6f guarded=%.6f dense_oracle=%.6f\n",
                    r, omitted, unguarded[size_t(r) * QWidth], guarded[size_t(r) * QWidth], want);
    }
    std::printf("quality adaptive prototype support %d -> %d keys\n", nominal, route.keys);
    require(route.dense_rows[0] == ((1ull << 31) - (1ull << 17)) &&
            route.dense_rows[1] == ((1ull << 16) - 1), "only the changed run needs dense attention");
}
}
int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "quality") {
        check_topic_shift();
        return 0;
    }
    if (argc != 3 || (std::string_view(argv[1]) != "16384" && std::string_view(argv[1]) != "65536") ||
        (std::string_view(argv[2]) != "tail" && std::string_view(argv[2]) != "full" &&
         std::string_view(argv[2]) != "drift")) {
        std::fprintf(stderr, "usage: %s {quality | {16384|65536} {tail|full|drift}}\n", argv[0]);
        return 2;
    }
    const bool drift = std::string_view(argv[2]) == "drift";
    const bool full = drift || std::string_view(argv[2]) == "full";
    Suite suite(std::atoi(argv[1]), drift);
    if (!drift) suite.decode();
    if (!full) suite.prefill(false, false);
    suite.prefill(true, full);
}

#else
// Red contract for the TurboQuant 3-bit overhaul.
//
// Covers the four consumer-visible promises of the redesign:
//   (a) attend_prefill_turbo3 matches a float64 CPU oracle for causal, windowed
//       and multi-key-tile prefill, and its deferred inverse rotation is exactly
//       the per-key decode (rotated-domain accumulation commutes with R^-1);
//   (b) attend_seqs_turbo3 serves several sequences in one launch family and
//       agrees with the same oracle sequence by sequence;
//   (c) store_rows writes the same bytes as the per-row encoder for every
//       sequence of a batched step;
//   (d) attend_split_k_decode agrees with the oracle at short, medium and long
//       key counts with the split Q8_0 K layout (codes and scales apart).
//
// Every expectation comes from turbo3_reference.hpp. No model file, no engine
// state, no wall-clock assertion: a failure is a wrong number, not a slow run.

#include "../include/attention_gpu.hpp"
#include "../include/turbo3_gpu.hpp"
#include "../include/turbo4_gpu.hpp"
#include "../include/saw4_gpu.hpp"
#include "../include/bfla_prefill.hpp"
#include "turbo3_reference.hpp"

#include <herd_gpu/runtime.hpp>
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cublas_v2.h>
using hipblasHandle_t = cublasHandle_t;
#define hipblasCreate cublasCreate_v2
#define hipblasDestroy cublasDestroy_v2
#define hipblasGemmStridedBatchedEx cublasGemmStridedBatchedEx
#define HIPBLAS_STATUS_SUCCESS CUBLAS_STATUS_SUCCESS
#define HIPBLAS_OP_T CUBLAS_OP_T
#define HIPBLAS_OP_N CUBLAS_OP_N
#define HIP_R_16F CUDA_R_16F
#define HIP_R_32F CUDA_R_32F
#define HIPBLAS_COMPUTE_32F CUBLAS_COMPUTE_32F
#define HIPBLAS_GEMM_DEFAULT CUBLAS_GEMM_DEFAULT
#else
#include <hipblas/hipblas.h>
#endif
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace {

constexpr int kDim = 256;
constexpr int kGroups = kDim / 128;
constexpr int kGuard = 32;
constexpr float kGuardValue = -12345.0f;
constexpr double kTolerance = 2e-4;
constexpr size_t kScoreFloats = size_t(12) << 20;
constexpr size_t kWorkRows = 2048;

void hip_check(hipError_t status, const char *what) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
        std::exit(1);
    }
}

void require(bool condition, const char *what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

template <class T> struct Device {
    T *p = nullptr;
    explicit Device(size_t count) {
        hip_check(hipMalloc(reinterpret_cast<void **>(&p), count * sizeof(T)), "hipMalloc");
    }
    ~Device() { if (p) hip_check(hipFree(p), "hipFree"); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
};

void upload(void *dst, const void *src, size_t bytes) {
    hip_check(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), "upload");
}
void download(void *dst, const void *src, size_t bytes) {
    hip_check(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost), "download");
}
void fill(Device<float> &d, size_t count, float value) {
    std::vector<float> host(count, value);
    upload(d.p, host.data(), count * sizeof(float));
}

bool close_enough(double got, double want, double tolerance) {
    return std::isfinite(got) && std::fabs(got - want) <= tolerance * (1.0 + std::fabs(want));
}

// Pre-inverse-rotation values of one 50-byte block: centroid[q] * norm. This is
// the basis the weighted sum is accumulated in before the deferred rotation.
void decode_rotated(const uint8_t *src, double *dst) {
    const float norm =
        turbo3_reference::from_half(static_cast<uint16_t>(src[0] | (src[1] << 8)));
    for (int i = 0; i < 128; ++i) {
        const int q = ((src[2 + i / 4] >> ((i % 4) * 2)) & 3) |
                      (((src[34 + i / 8] >> (i % 8)) & 1) << 2);
        dst[i] = double(turbo3_reference::centroids[q]) * double(norm);
    }
}

// Inverse rotation in double precision, so the commutativity reference is the
// arithmetic claim and not a float rounding claim.
void wht_inverse_double(double *x) {
    for (int i = 0; i < 128; ++i) x[i] *= double(turbo3_reference::s2[i]);
    for (int h = 1; h < 128; h *= 2)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const double u = x[j], v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
    for (int i = 0; i < 128; ++i)
        x[i] *= 0.08838834764831845 * double(turbo3_reference::s1[i]);
}

// One layer's caches, encoded exactly as the engine keeps them: K as two
// separate arrays, V as 50-byte blocks per kv head and 128-value group.
struct Layer {
    int capacity = 0;
    int heads = 0;
    int kv_heads = 0;
    std::vector<int8_t> k_codes;    // capacity * width
    std::vector<uint16_t> k_scales; // capacity * width/32
    std::vector<uint8_t> v_blocks;  // capacity * kv_heads * kGroups * 50
    std::vector<uint8_t> v_q8;      // capacity * (width + width/2), diagnostic layout
    std::vector<double> k_dec;      // capacity * width, Q8 decoded keys
    std::vector<double> v_dec;      // capacity * width, Turbo3 fully decoded
    std::vector<double> v_rot;      // capacity * width, rotated basis
    std::vector<double> v_q8_dec;   // capacity * width, Q8 decoded values
    int width() const { return kv_heads * kDim; }
};

void build_layer(Layer &L, int capacity, int heads, int kv_heads, unsigned seed) {
    L.capacity = capacity;
    L.heads = heads;
    L.kv_heads = kv_heads;
    const int width = L.width();
    std::mt19937 rng(0x5eedu + seed * 7919u);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    L.k_codes.assign(size_t(capacity) * width, 0);
    L.k_scales.assign(size_t(capacity) * (width / 32), 0);
    L.v_blocks.assign(size_t(capacity) * kv_heads * kGroups * turbo3_reference::bytes, 0);
    L.v_q8.assign(size_t(capacity) * (width + width / 16), 0);
    L.k_dec.assign(size_t(capacity) * width, 0.0);
    L.v_dec.assign(size_t(capacity) * width, 0.0);
    L.v_rot.assign(size_t(capacity) * width, 0.0);
    L.v_q8_dec.assign(size_t(capacity) * width, 0.0);

    std::vector<float> key(width), value(width), scratch(width);
    // encode_key writes codes and scales into one contiguous row of
    // width + width/2 bytes; the cache keeps them apart, so the row is packed
    // once and then split. That split is the layout the new API promises.
    std::vector<uint8_t> packed(size_t(width) + width / 2, 0);
    for (int r = 0; r < capacity; ++r) {
        for (float &x : key) x = normal(rng);
        for (float &x : value) x = normal(rng);

        std::memset(packed.data(), 0, packed.size());
        turbo3_reference::encode_key(key.data(), packed.data(), width);
        std::memcpy(L.k_codes.data() + size_t(r) * width, packed.data(), width);
        // One row of scales is width/32 FP16 values, so its bytes are width/16, not
        // width/2: the wider copy ran past the buffer and corrupted the heap.
        std::memcpy(L.k_scales.data() + size_t(r) * (width / 32), packed.data() + width,
                    size_t(width) / 32 * sizeof(uint16_t));
        turbo3_reference::decode_key(packed.data(), scratch.data(), width);
        for (int i = 0; i < width; ++i)
            L.k_dec[size_t(r) * width + i] = double(scratch[i]);

        uint8_t *q8row = L.v_q8.data() + size_t(r) * (width + width / 16);
        // A diagnostic Q8 row is width codes then width/32 scales, i.e. 544 bytes.
        // Clearing 768 ran 224 bytes past the row and corrupted the heap.
        std::memset(q8row, 0, size_t(width) + width / 16);
        turbo3_reference::encode_key(value.data(), q8row, width);
        turbo3_reference::decode_key(q8row, scratch.data(), width);
        for (int i = 0; i < width; ++i)
            L.v_q8_dec[size_t(r) * width + i] = double(scratch[i]);

        for (int h = 0; h < kv_heads; ++h) {
            for (int g = 0; g < kGroups; ++g) {
                const size_t src = size_t(h) * kDim + g * 128;
                const size_t dst =
                    ((size_t(r) * kv_heads + h) * kGroups + g) * turbo3_reference::bytes;
                turbo3_reference::encode(value.data() + src, L.v_blocks.data() + dst);
                // Both bases come from one double-precision decode: the deferred
                // rotation is the arithmetic claim, and comparing it against a decode
                // that rounds through float would only measure float rounding.
                double rotated[128], full[128];
                decode_rotated(L.v_blocks.data() + dst, rotated);
                std::memcpy(full, rotated, sizeof(full));
                wht_inverse_double(full);
                for (int i = 0; i < 128; ++i) {
                    L.v_dec[size_t(r) * width + src + i] = full[i];
                    L.v_rot[size_t(r) * width + src + i] = rotated[i];
                }
            }
        }
    }
}

// Softmax-weighted sum for one token over keys [first, visible_end). basis names
// the V coordinates the sum is taken in, so the same function produces both the
// per-key-decoded expectation and the rotated-domain one.
void oracle_token(const Layer &L, const float *q, int heads, int kv_heads,
                  int visible_end, int window, float scale,
                  const std::vector<double> &basis, std::vector<double> &out) {
    const int width = L.width();
    const int end = std::min(L.capacity, visible_end);
    const int first = window > 0 ? std::max(0, end - window) : 0;
    out.assign(size_t(heads) * kDim, 0.0);
    for (int h = 0; h < heads; ++h) {
        const int kh = h / (heads / kv_heads);
        const size_t qb = size_t(h) * kDim;
        std::vector<double> weights;
        double maximum = -INFINITY;
        for (int k = first; k < end; ++k) {
            const size_t kb = size_t(k) * width + size_t(kh) * kDim;
            double dot = 0.0;
            for (int d = 0; d < kDim; ++d) dot += double(q[qb + d]) * L.k_dec[kb + d];
            const double score = dot * double(scale);
            weights.push_back(score);
            maximum = std::max(maximum, score);
        }
        double denom = 0.0;
        for (double &x : weights) { x = std::exp(x - maximum); denom += x; }
        for (int k = first; k < end; ++k) {
            const size_t vb = size_t(k) * width + size_t(kh) * kDim;
            const double w = weights[size_t(k - first)] / denom;
            for (int d = 0; d < kDim; ++d) out[qb + d] += w * basis[vb + d];
        }
    }
}

// Applies the inverse rotation to every 128-value group of one token's output,
// which is what the deferred-rotation claim amounts to.
void inverse_rotate_in_place(std::vector<double> &values) {
    for (size_t base = 0; base + 128 <= values.size(); base += 128)
        wht_inverse_double(values.data() + base);
}

void compare_output(const char *label, const std::vector<double> &want,
                    const std::vector<float> &got, double tolerance) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (!close_enough(double(got[i]), want[i], tolerance)) {
            std::fprintf(stderr, "%s: index %zu got %.9g want %.9g\n", label, i,
                         double(got[i]), want[i]);
            std::exit(1);
        }
    }
}

void check_guards(const char *label, const std::vector<float> &guarded, size_t payload) {
    for (int i = 0; i < kGuard; ++i) {
        if (guarded[size_t(i)] != kGuardValue) {
            std::fprintf(stderr, "%s: head guard %d = %.9g (want %.9g); payload head =", label, i,
                         double(guarded[size_t(i)]), double(kGuardValue));
            for (int j = 0; j < 4; ++j) std::fprintf(stderr, " %.6g", double(guarded[size_t(kGuard + j)]));
            std::fprintf(stderr, "\n");
            std::exit(1);
        }
        if (guarded[payload + size_t(kGuard) + size_t(i)] != kGuardValue) {
            std::fprintf(stderr, "%s: tail guard %d = %.9g; payload tail =", label, i,
                         double(guarded[payload + size_t(kGuard) + size_t(i)]));
            for (int j = 0; j < 4; ++j) std::fprintf(stderr, " %.6g", double(guarded[payload - 4 + j]));
            std::fprintf(stderr, "\n");
            std::exit(1);
        }
    }
}

// ---------------------------------------------------------------- (a) prefill
void check_prefill(int rows, int64_t pos, bool whole, int window, bool use_blas) {
    constexpr int heads = 16, kv_heads = 2;
    const int capacity = int(pos) + rows + 8;
    Layer L;
    build_layer(L, capacity, heads, kv_heads,
                unsigned(rows * 31 + pos * 7 + window * 13 + (whole ? 1u : 0u) +
                         (use_blas ? 101u : 0u)));
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t nq = size_t(rows) * heads * kDim;

    std::mt19937 rng(0x9a3u + unsigned(rows));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);

    Device<float> dq(nq);
    Device<int8_t> dk(L.k_codes.size());
    Device<uint16_t> dks(L.k_scales.size());
    Device<uint8_t> dv(L.v_blocks.size());
    const size_t guarded = nq + 2 * size_t(kGuard);
    Device<float> dout(guarded);
    Device<float> dscore(kScoreFloats);
    Device<uint16_t> dwork(use_blas ? 2 * kWorkRows * size_t(L.width()) : 1);
    fill(dout, guarded, kGuardValue);
    upload(dq.p, q.data(), nq * sizeof(float));
    upload(dk.p, L.k_codes.data(), L.k_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dv.p, L.v_blocks.data(), L.v_blocks.size());

    herd::turbo3::attend_prefill_turbo3(
        dq.p, dk.p, dks.p, dv.p, dout.p + kGuard, kDim, heads, kv_heads, pos, rows, whole,
        scale, window, 0, use_blas, nullptr, dscore.p, kScoreFloats,
        use_blas ? static_cast<void *>(dwork.p) : nullptr,
        use_blas ? kWorkRows * size_t(L.width()) : 0, nullptr);
    hip_check(hipDeviceSynchronize(), "prefill sync");

    std::vector<float> got(guarded);
    download(got.data(), dout.p, guarded * sizeof(float));
    check_guards("prefill must not write outside its output", got, nq);

    std::vector<double> want, rotated, all;
    all.reserve(nq);
    for (int t = 0; t < rows; ++t) {
        const int visible = int(pos) + (whole ? rows : t + 1);
        const float *qt = q.data() + size_t(t) * heads * kDim;
        oracle_token(L, qt, heads, kv_heads, visible, window, scale, L.v_dec, want);
        // Rotated-domain accumulation, inverse-rotated once per output row: the
        // claim is that this equals the per-key decode exactly.
        oracle_token(L, qt, heads, kv_heads, visible, window, scale, L.v_rot, rotated);
        inverse_rotate_in_place(rotated);
        for (size_t i = 0; i < want.size(); ++i)
            require(close_enough(rotated[i], want[i], 1e-9),
                    "deferred inverse rotation must equal per-key decoding");
        all.insert(all.end(), want.begin(), want.end());
    }
    compare_output("attend_prefill_turbo3", all,
                   std::vector<float>(got.begin() + kGuard, got.begin() + kGuard + nq),
                   kTolerance);
}

// ------------------------------------------------- (a') SAW-K4V4 v2 prefill/decode
// SAW-K4V4 v2 keeps both K and V in the 128-pt Rademacher WHT rotated domain (matching
// Turbo3/Turbo4) with 4-bit signed codes and two FP16 scales per physical head (G128: one
// per 128-dim half-head). The oracle below takes the original-frame rows the GPU codec
// produces through saw4::gather(..., inverse=true), whose correctness is pinned by
// herd-saw4-codec-test against a CPU FP64 oracle, so this compares the attention kernels
// (and their deferred single inverse WHT on V output) in isolation from the codec.
struct SawLayer {
    int capacity = 0;
    int heads = 0;
    int kv_heads = 0;
    std::vector<uint8_t> k_codes;   // [capacity][kv_heads][128]
    std::vector<uint8_t> v_codes;   // [capacity][kv_heads][128]
    std::vector<uint16_t> k_scales; // [capacity][kv_heads * 2] (G128 half-heads)
    std::vector<uint16_t> v_scales; // [capacity][kv_heads * 2] (G128 half-heads)
    std::vector<double> k_dec;      // [capacity][width], original (un-rotated) keys
    std::vector<double> v_dec;      // [capacity][width], original (un-rotated) values
    int width() const { return kv_heads * kDim; }
};

void build_saw_layer(SawLayer &L, int capacity, int heads, int kv_heads, unsigned seed) {
    L.capacity = capacity;
    L.heads = heads;
    L.kv_heads = kv_heads;
    const int width = L.width();
    const size_t code_row = size_t(kv_heads) * 128;  // 128 packed bytes a physical head
    const size_t scale_row = size_t(kv_heads) * 2;   // two FP16 scales a physical head (G128)
    L.k_codes.assign(size_t(capacity) * code_row, 0);
    L.v_codes.assign(size_t(capacity) * code_row, 0);
    L.k_scales.assign(size_t(capacity) * scale_row, 0);
    L.v_scales.assign(size_t(capacity) * scale_row, 0);
    L.k_dec.assign(size_t(capacity) * width, 0.0);
    L.v_dec.assign(size_t(capacity) * width, 0.0);

    std::mt19937 rng(0x5a4u + seed * 7919u);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const size_t elements = size_t(capacity) * width;
    std::vector<float> key(elements), value(elements), decoded(elements);
    for (int r = 0; r < capacity; ++r) {
        for (int i = 0; i < width; ++i) key[size_t(r) * width + i] = normal(rng);
        for (int i = 0; i < width; ++i) value[size_t(r) * width + i] = normal(rng);
    }
    Device<float> input(elements), recon(elements);
    Device<uint8_t> codes(size_t(capacity) * code_row);
    Device<uint16_t> scales(size_t(capacity) * scale_row);
    auto round_trip = [&](const auto& data, auto& c, auto& s, auto& dec, auto store, auto gather) {
        upload(input.p, data.data(), data.size() * sizeof(float));
        // Match the engine's store chunk size and nonzero append positions.
        for (int p = 0; p < capacity; p += 1024)
            store(input.p + size_t(p) * width, codes.p, scales.p, width, p,
                  std::min(1024, capacity - p), nullptr, nullptr);
        gather(codes.p, scales.p, recon.p, width, 0, capacity, nullptr, true);
        download(decoded.data(), recon.p, decoded.size() * sizeof(float));
        std::copy(decoded.begin(), decoded.end(), dec.begin());
        download(c.data(), codes.p, c.size());
        download(s.data(), scales.p, s.size() * sizeof(uint16_t));
    };
    round_trip(key, L.k_codes, L.k_scales, L.k_dec, herd::saw4::store_key, herd::saw4::gather_key);
    round_trip(value, L.v_codes, L.v_scales, L.v_dec, herd::saw4::store_value, herd::saw4::gather_value);
}

void oracle_saw(const SawLayer &L, const float *q, int heads, int kv_heads, int visible_end,
                int window, float scale, std::vector<double> &out) {
    const int width = L.width();
    const int end = std::min(L.capacity, visible_end);
    const int first = window > 0 ? std::max(0, end - window) : 0;
    out.assign(size_t(heads) * kDim, 0.0);
    for (int h = 0; h < heads; ++h) {
        const int kh = h / (heads / kv_heads);
        const size_t qb = size_t(h) * kDim;
        std::vector<double> weights;
        double maximum = -INFINITY;
        for (int k = first; k < end; ++k) {
            const size_t kb = size_t(k) * width + size_t(kh) * kDim;
            double dot = 0.0;
            for (int d = 0; d < kDim; ++d) dot += double(q[qb + d]) * L.k_dec[kb + d];
            const double score = dot * double(scale);
            weights.push_back(score);
            maximum = std::max(maximum, score);
        }
        double denom = 0.0;
        for (double &x : weights) { x = std::exp(x - maximum); denom += x; }
        for (int k = first; k < end; ++k) {
            const size_t vb = size_t(k) * width + size_t(kh) * kDim;
            const double w = weights[size_t(k - first)] / denom;
            for (int d = 0; d < kDim; ++d) out[qb + d] += w * L.v_dec[vb + d];
        }
    }
}

void check_prefill_saw(int rows, int64_t pos, bool whole, int window) {
    constexpr int heads = 16, kv_heads = 2;
    const int capacity = int(pos) + rows + 8;
    SawLayer L;
    build_saw_layer(L, capacity, heads, kv_heads,
                    unsigned(rows * 37 + pos * 11 + window * 3 + (whole ? 1u : 0u)));
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t nq = size_t(rows) * heads * kDim;
    std::mt19937 rng(0x5a1u + unsigned(rows));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);

    const size_t guarded = nq + 2 * size_t(kGuard);
    Device<float> dq(nq), dout(guarded), dscore(kScoreFloats);
    Device<uint8_t> dkc(L.k_codes.size()), dvc(L.v_codes.size());
    Device<uint16_t> dks(L.k_scales.size()), dvs(L.v_scales.size());
    fill(dout, guarded, kGuardValue);
    upload(dq.p, q.data(), nq * sizeof(float));
    upload(dkc.p, L.k_codes.data(), L.k_codes.size());
    upload(dvc.p, L.v_codes.data(), L.v_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dvs.p, L.v_scales.data(), L.v_scales.size() * sizeof(uint16_t));

    herd::turbo3::attend_prefill_turbo3(
        dq.p, reinterpret_cast<const int8_t *>(dkc.p), dks.p, dvc.p, dout.p + kGuard, kDim,
        heads, kv_heads, pos, rows, whole, scale, window, 0, false, nullptr, dscore.p,
        kScoreFloats, nullptr, 0, nullptr, /*k_turbo4=*/false, dvs.p,
        herd::turbo3::KvCodec::kSaw4K4V, /*spans=*/nullptr, /*num_spans=*/0);
    hip_check(hipDeviceSynchronize(), "saw prefill sync");

    std::vector<float> got(guarded);
    download(got.data(), dout.p, guarded * sizeof(float));
    check_guards("saw attend_prefill_turbo3 must not write outside its output", got, nq);
    std::vector<double> want, all;
    all.reserve(nq);
    for (int t = 0; t < rows; ++t) {
        const int visible = int(pos) + (whole ? rows : t + 1);
        oracle_saw(L, q.data() + size_t(t) * heads * kDim, heads, kv_heads, visible, window,
                   scale, want);
        all.insert(all.end(), want.begin(), want.end());
    }
    compare_output("saw attend_prefill_turbo3", all,
                   std::vector<float>(got.begin() + kGuard, got.begin() + kGuard + nq),
                   kTolerance);
}

void check_split_k_saw(int keys, int tokens = 1, bool tight = false) {
    constexpr int heads = 16, kv_heads = 2;
    const float scale = 1.0f / std::sqrt(float(kDim));
    SawLayer L;
    build_saw_layer(L, keys, heads, kv_heads, unsigned(keys) + 900u);

    Device<uint8_t> dkc(L.k_codes.size()), dvc(L.v_codes.size());
    Device<uint16_t> dks(L.k_scales.size()), dvs(L.v_scales.size());
    upload(dkc.p, L.k_codes.data(), L.k_codes.size());
    upload(dvc.p, L.v_codes.data(), L.v_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dvs.p, L.v_scales.data(), L.v_scales.size() * sizeof(uint16_t));

    const size_t nq = size_t(tokens) * heads * kDim;
    std::mt19937 rng(0x5a9u + unsigned(keys));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);
    Device<float> dq(nq), dout(nq + 2 * size_t(kGuard));
    const int stride = tight ? 258 : tokens * herd::turbo3::split_record_floats(keys);
    Device<float> dscore(size_t(heads) * size_t(stride));
    Device<long long> dat(1);
    const long long host_pos = keys - tokens;
    upload(dat.p, &host_pos, sizeof(host_pos));
    upload(dq.p, q.data(), nq * sizeof(float));
    // SAW v2 decode scores against the 128-pt Rademacher WHT keys store_key wrote, so the
    // query must be rotated with the same analysis operator the real caller (seams.cpp) uses.
    // The oracle stays in the original frame with the decoded-back keys; (T^T q).(T^T k) == q.k.
    hipStream_t stream;
    hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create saw graph stream");
    herd::saw4::rotate_query_h128(dq.p, heads * kDim, tokens, stream);
    fill(dout, nq + 2 * size_t(kGuard), kGuardValue);
    hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture saw decode");

    herd::turbo3::attend_split_k_decode(
        dq.p, reinterpret_cast<const int8_t *>(dkc.p), dks.p, dvc.p, dout.p + kGuard, kDim,
        heads, kv_heads, keys - tokens, tokens, false, scale, stream, false, dscore.p, 0, stride,
        dat.p, keys, /*k_turbo4=*/false, dvs.p, herd::turbo3::KvCodec::kSaw4K4V);
    hipGraph_t graph;
    hipGraphExec_t exec;
    hip_check(hipStreamEndCapture(stream, &graph), "end saw decode capture");
    hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate saw decode");
    auto verify = [&](long long pos) {
        hip_check(hipStreamSynchronize(stream), "saw split-k sync");
        std::vector<float> got(nq + 2 * size_t(kGuard));
        download(got.data(), dout.p, got.size() * sizeof(float));
        check_guards("saw attend_split_k_decode must not write outside its output", got, nq);
        std::vector<double> want, row;
        for (int t = 0; t < tokens; ++t) {
            oracle_saw(L, q.data() + size_t(t) * heads * kDim, heads, kv_heads,
                       int(std::min<long long>(keys, pos + t + 1)), 0, scale, row);
            want.insert(want.end(), row.begin(), row.end());
        }
        compare_output("saw attend_split_k_decode", want,
                       std::vector<float>(got.begin() + kGuard, got.begin() + kGuard + nq),
                       kTolerance);
    };
    herd::turbo3::attend_split_k_decode(
        dq.p, reinterpret_cast<const int8_t*>(dkc.p), dks.p, dvc.p, dout.p + kGuard, kDim,
        heads, kv_heads, host_pos, tokens, false, scale, stream, false, dscore.p, 0, stride,
        nullptr, keys, false, dvs.p, herd::turbo3::KvCodec::kSaw4K4V);
    verify(host_pos);
    hip_check(hipGraphLaunch(exec, stream), "launch saw decode");
    verify(host_pos);
    // Replay the same graph with a different device position. Crossing the
    // room limit must clamp the visible prefix, not shift the cache pointer.
    const long long replay_pos = tokens == 1 && keys > 1 ? keys - 2 : keys - 1;
    hip_check(hipMemcpyAsync(dat.p, &replay_pos, sizeof(replay_pos), hipMemcpyHostToDevice, stream),
              "update saw graph position");
    hip_check(hipGraphLaunch(exec, stream), "replay saw decode");
    verify(replay_pos);
    // A replay may expose fewer tiles than the launch has splits. Those
    // now-empty records must replace the nonempty states from the first run.
    if (keys == 513 && tokens == 1) {
        const long long short_pos = 97;
        hip_check(hipMemcpyAsync(dat.p, &short_pos, sizeof(short_pos), hipMemcpyHostToDevice, stream),
                  "shorten saw graph position");
        hip_check(hipGraphLaunch(exec, stream), "replay saw decode with empty splits");
        verify(short_pos);
        const size_t elements = size_t(keys) * L.width();
        Device<float> rows(elements);
        std::vector<float> input(elements, 0.f);
        SawLayer isolated;
        isolated.capacity = keys;
        isolated.kv_heads = kv_heads;
        for (bool key_only : {true, false}) {
            if (key_only) {
                // Basis values have constant-magnitude rotated coefficients,
                // so they isolate the key/score path with no clipping loss.
                for (int r = 0; r < keys; ++r)
                    for (int h = 0; h < kv_heads; ++h)
                        input[(size_t(r) * kv_heads + h) * kDim + (17 * r + 73 * h) % kDim] = 1.f;
                isolated.k_dec = L.k_dec;
                isolated.v_dec.assign(input.begin(), input.end());
                upload(rows.p, input.data(), elements * sizeof(float));
                herd::saw4::store_value(rows.p, dvc.p, dvs.p, L.width(), 0, keys, nullptr, stream);
            } else {
                isolated.k_dec.assign(elements, 0.0);
                isolated.v_dec = L.v_dec;
                upload(dvc.p, L.v_codes.data(), L.v_codes.size());
                upload(dvs.p, L.v_scales.data(), L.v_scales.size() * sizeof(uint16_t));
                // Flat scores isolate value reconstruction and inverse H128.
                hip_check(hipMemsetAsync(rows.p, 0, elements * sizeof(float), stream), "zero SAW oracle keys");
                herd::saw4::store_key(rows.p, dkc.p, dks.p, L.width(), 0, keys, nullptr, stream);
            }
            herd::turbo3::attend_split_k_decode(dq.p, reinterpret_cast<const int8_t*>(dkc.p),
                dks.p, dvc.p, dout.p + kGuard, kDim, heads, kv_heads, host_pos, 1, false,
                scale, stream, false, dscore.p, 0, stride, nullptr, keys, false, dvs.p,
                herd::turbo3::KvCodec::kSaw4K4V);
            hip_check(hipStreamSynchronize(stream), "SAW isolated plane sync");
            std::vector<double> target;
            oracle_saw(isolated, q.data(), heads, kv_heads, keys, 0, scale, target);
            std::vector<float> actual(nq);
            download(actual.data(), dout.p + kGuard, nq * sizeof(float));
            double error = 0.0, norm = 0.0;
            for (size_t i = 0; i < nq; ++i) {
                const double delta = actual[i] - target[i];
                error += delta * delta;
                norm += target[i] * target[i];
            }
            require(std::sqrt(error / norm) < 1e-3,
                key_only ? "SAW K-only layer fidelity" : "SAW V-only layer fidelity");
        }
    }
    hip_check(hipGraphExecDestroy(exec), "destroy saw graph exec");
    hip_check(hipGraphDestroy(graph), "destroy saw graph");
    hip_check(hipStreamDestroy(stream), "destroy saw graph stream");
}

// KeySpan parity: covering every key with explicit contiguous spans must equal the dense
// loop, and the spans are what BFLA feeds run_attn's prefill. Gated with the SAW cases
// because the span sub-chunking in attention_overhaul.hip lands with the same work.
void check_prefill_spans(int rows, int64_t pos) {
    constexpr int heads = 16, kv_heads = 2;
    const int capacity = int(pos) + rows + 8;
    Layer L;
    build_layer(L, capacity, heads, kv_heads, unsigned(rows * 53 + pos * 17));
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t nq = size_t(rows) * heads * kDim;
    std::mt19937 rng(0x5b1u + unsigned(rows));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);

    Device<float> dq(nq), dout(nq + 2 * size_t(kGuard)), dscore(kScoreFloats);
    Device<int8_t> dk(L.k_codes.size());
    Device<uint16_t> dks(L.k_scales.size());
    Device<uint8_t> dv(L.v_blocks.size());
    upload(dq.p, q.data(), nq * sizeof(float));
    upload(dk.p, L.k_codes.data(), L.k_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dv.p, L.v_blocks.data(), L.v_blocks.size());

    fill(dout, nq + 2 * size_t(kGuard), kGuardValue);
    herd::turbo3::attend_prefill_turbo3(dq.p, dk.p, dks.p, dv.p, dout.p + kGuard, kDim, heads,
                                        kv_heads, pos, rows, /*whole=*/false, scale, 0, 0, false,
                                        nullptr, dscore.p, kScoreFloats, nullptr, 0, nullptr);
    hip_check(hipDeviceSynchronize(), "span dense sync");
    std::vector<float> dense(nq);
    download(dense.data(), dout.p + kGuard, nq * sizeof(float));

    const int n_keys = int(pos) + rows;
    std::vector<herd::turbo3::KeySpan> spans;
    const int half = n_keys / 2;
    if (half > 0) spans.push_back({0, half});
    if (n_keys - half > 0) spans.push_back({half, n_keys - half});

    fill(dout, nq + 2 * size_t(kGuard), kGuardValue);
    herd::turbo3::attend_prefill_turbo3(dq.p, dk.p, dks.p, dv.p, dout.p + kGuard, kDim, heads,
                                        kv_heads, pos, rows, /*whole=*/false, scale, 0, 0, false,
                                        nullptr, dscore.p, kScoreFloats, nullptr, 0, nullptr,
                                        /*k_turbo4=*/false, /*v_scales=*/nullptr,
                                        herd::turbo3::KvCodec::kTurbo3V, spans.data(),
                                        int(spans.size()));
    hip_check(hipDeviceSynchronize(), "span covered sync");
    std::vector<float> got(nq);
    download(got.data(), dout.p + kGuard, nq * sizeof(float));
    for (size_t i = 0; i < nq; ++i)
        if (!close_enough(double(got[i]), double(dense[i]), 1e-6)) {
            std::fprintf(stderr, "span parity: index %zu got %.9g dense %.9g\n", i,
                         double(got[i]), double(dense[i]));
            std::exit(1);
        }
}

void check_prefill_disjoint(int rows, int64_t pos, bool turbo4 = false, bool device_map = false) {
    constexpr int heads = 16, kv_heads = 2;
    const int capacity = int(pos) + rows + 8;
    SawLayer L;
    if (!turbo4) build_saw_layer(L, capacity, heads, kv_heads, unsigned(rows * 59 + pos * 19));
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t nq = size_t(rows) * heads * kDim;
    std::mt19937 rng(0x5b3u + unsigned(rows));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);

    Device<float> dq(nq), dout(nq + 2 * size_t(kGuard)), dscore(kScoreFloats);
    const int width = kv_heads * kDim;
    const size_t k_bytes = turbo4 ? size_t(capacity) * (width / 128) * 66 : L.k_codes.size();
    const size_t v_bytes = turbo4 ? size_t(capacity) * (width / 128) * 50 : L.v_codes.size();
    Device<uint8_t> dkc(k_bytes), dvc(v_bytes);
    Device<uint16_t> dks(std::max<size_t>(1, L.k_scales.size())), dvs(std::max<size_t>(1, L.v_scales.size()));
    upload(dq.p, q.data(), nq * sizeof(float));
    if (turbo4) {
        const size_t values = size_t(capacity) * width;
        std::vector<float> input(values), decoded(values);
        Device<float> src(values), recon(values);
        for (auto& x : input) x = normal(rng);
        upload(src.p, input.data(), values * sizeof(float));
        herd::turbo4::store_key(src.p, dkc.p, width, 0, capacity, nullptr, nullptr);
        herd::turbo4::gather(dkc.p, recon.p, width, 0, capacity, nullptr);
        download(decoded.data(), recon.p, values * sizeof(float));
        L.k_dec.assign(decoded.begin(), decoded.end());
        for (auto& x : input) x = normal(rng);
        upload(src.p, input.data(), values * sizeof(float));
        herd::turbo3::store(src.p, dvc.p, width, 0, capacity, nullptr, 0, nullptr);
        herd::turbo3::gather(dvc.p, recon.p, width, 0, capacity, nullptr);
        download(decoded.data(), recon.p, values * sizeof(float));
        L.v_dec.assign(decoded.begin(), decoded.end());
    } else {
        upload(dkc.p, L.k_codes.data(), k_bytes);
        upload(dvc.p, L.v_codes.data(), v_bytes);
        upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
        upload(dvs.p, L.v_scales.data(), L.v_scales.size() * sizeof(uint16_t));
    }

    fill(dout, nq + 2 * size_t(kGuard), kGuardValue);
    // Include a missing middle range and a second hole that crosses the
    // causal boundary of early query rows. Retained positions are not their
    // packed offsets, even for the short, unaligned last GEMM tile.
    const int n_keys = int(pos) + rows;
    const int third = n_keys / 3;
    const int later = n_keys - 13;
    std::vector<herd::turbo3::KeySpan> spans;
    if (turbo4) {
        // More than one launch descriptor, with an odd-length final tile.
        for (int k = 0; k < later; k += 2) spans.push_back({k, 1});
        spans.push_back({later, 13});
    } else {
        spans = {{0, third}, {third + 7, later - third - 11}, {later, 13}};
    }

    Device<int> map(device_map ? 1 + n_keys : 1);
    herd::bfla::DevicePlan plan{map.p, map.p + 1, n_keys, 0};
    if (device_map) {
        std::vector<int> packed{0};
        for (const auto& span : spans)
            for (int j = 0; j < span.m; ++j) packed.push_back(span.k0 + j);
        packed[0] = int(packed.size()) - 1;
        plan.sparse_rows = packed[0];
        upload(map.p, packed.data(), packed.size() * sizeof(int));
    }
    herd::turbo3::attend_prefill_turbo3(
        dq.p, reinterpret_cast<const int8_t *>(dkc.p), turbo4 ? nullptr : dks.p,
        dvc.p, dout.p + kGuard, kDim, heads, kv_heads, pos, rows, /*whole=*/false,
        scale, 0, 0, false, nullptr, dscore.p,
        device_map ? (size_t(8) << 20) + size_t(rows * heads * 64) : kScoreFloats,
        nullptr, 0, nullptr,
        /*k_turbo4=*/false, turbo4 ? nullptr : dvs.p,
        turbo4 ? herd::turbo3::KvCodec::kTurbo4K3V : herd::turbo3::KvCodec::kSaw4K4V,
        device_map ? nullptr : spans.data(), device_map ? 0 : int(spans.size()), device_map ? &plan : nullptr);
    hip_check(hipDeviceSynchronize(), "disjoint span sync");
    std::vector<float> got(nq + 2 * size_t(kGuard));
    download(got.data(), dout.p, got.size() * sizeof(float));
    check_guards("disjoint prefill spans", got, nq);

    // Pack the *decoded* rows for the independent CPU oracle, preserving
    // each query's original absolute causal cutoff.
    SawLayer packed;
    packed.kv_heads = kv_heads;
    for (const auto& span : spans) {
        const size_t a = size_t(span.k0) * width;
        const size_t b = size_t(span.k0 + span.m) * width;
        packed.k_dec.insert(packed.k_dec.end(), L.k_dec.begin() + a, L.k_dec.begin() + b);
        packed.v_dec.insert(packed.v_dec.end(), L.v_dec.begin() + a, L.v_dec.begin() + b);
        packed.capacity += span.m;
    }
    const size_t q_stride = size_t(heads) * kDim;
    std::vector<double> want;
    for (int t = 0; t < rows; ++t) {
        int visible = 0;
        for (const auto& span : spans)
            visible += std::clamp(int(pos) + t + 1 - span.k0, 0, span.m);
        oracle_saw(packed, q.data() + t * q_stride, heads, kv_heads, visible, 0, scale, want);
        for (size_t d = 0; d < q_stride; ++d)
            require(close_enough(got[kGuard + t * q_stride + d], want[d], kTolerance),
                    "disjoint prefill must use physical rows and honor causality");
    }
}

// The standalone test target links only HIP runtime. Resolve the real BLAS
// entry points at runtime so the test exercises the same HSS GEMMs as the seam.
void check_compact_saw_prefill() {
    constexpr int heads = 16, kv = 2, rows = 16, end = 16384, pos = end - rows;
    constexpr size_t elements = size_t(rows) * heads * kDim;
    constexpr float scale = 1.f / 16.f;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    void* library = dlopen("libcublas.so", RTLD_NOW | RTLD_LOCAL);
    require(library != nullptr, "load CUDA BLAS for compact prefill");
    const auto create = reinterpret_cast<decltype(&hipblasCreate)>(dlsym(library, "cublasCreate_v2"));
    const auto destroy = reinterpret_cast<decltype(&hipblasDestroy)>(dlsym(library, "cublasDestroy_v2"));
    using CudaGemm = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
        int, int, int, const void*, const void*, cudaDataType, int, long long,
        const void*, cudaDataType, int, long long, const void*, void*, cudaDataType,
        int, long long, int, cublasComputeType_t, cublasGemmAlgo_t);
    const auto gemm = reinterpret_cast<CudaGemm>(dlsym(library, "cublasGemmStridedBatchedEx"));
#else
    void* library = dlopen("libhipblas.so", RTLD_NOW | RTLD_LOCAL);
    require(library != nullptr, "load HIP BLAS for compact prefill");
    const auto create = reinterpret_cast<decltype(&hipblasCreate)>(dlsym(library, "hipblasCreate"));
    const auto destroy = reinterpret_cast<decltype(&hipblasDestroy)>(dlsym(library, "hipblasDestroy"));
    const auto gemm = reinterpret_cast<decltype(&hipblasGemmStridedBatchedEx)>(
        dlsym(library, "hipblasGemmStridedBatchedEx"));
#endif
    require(create && destroy && gemm, "resolve compact prefill BLAS entry points");
    struct Blas { hipblasHandle_t handle; decltype(gemm) run; } blas{nullptr, gemm};
    require(create(&blas.handle) == HIPBLAS_STATUS_SUCCESS, "create compact prefill BLAS handle");
    SawLayer layer;
    build_saw_layer(layer, end, heads, kv, 47);
    Device<uint8_t> kc(layer.k_codes.size()), vc(layer.v_codes.size());
    Device<uint16_t> ks(layer.k_scales.size()), vs(layer.v_scales.size());
    upload(kc.p, layer.k_codes.data(), layer.k_codes.size());
    upload(vc.p, layer.v_codes.data(), layer.v_codes.size());
    upload(ks.p, layer.k_scales.data(), layer.k_scales.size() * sizeof(uint16_t));
    upload(vs.p, layer.v_scales.data(), layer.v_scales.size() * sizeof(uint16_t));
    Device<int> map(end + 1);
    constexpr int group_rows = herd::bfla::kQueryGroup;
    constexpr size_t grouped_elements = size_t(group_rows) * heads * kDim;
    Device<float> q(grouped_elements), half_out(grouped_elements), exact_out(elements), score(kScoreFloats);
    std::vector<float> query(grouped_elements), half(elements), exact(elements);
    std::mt19937 rng(0xbf1a);
    std::normal_distribution<float> normal(0.f, 1.f);
    for (float& x : query) x = normal(rng);
    upload(q.p, query.data(), elements * sizeof(float));
    const auto half_gemm = +[](void* context, bool trans, int m, int n, int k, float alpha,
        const void* a, int lda, int64_t sa, const void* b, int ldb, int64_t sb,
        float beta, float* c, int ldc, int64_t sc, int batches) {
        auto& handle = *static_cast<Blas*>(context);
        require(handle.run(handle.handle, trans ? HIPBLAS_OP_T : HIPBLAS_OP_N, HIPBLAS_OP_N,
            m, n, k, &alpha, a, HIP_R_16F, lda, sa, b, HIP_R_16F, ldb, sb, &beta, c,
            HIP_R_32F, ldc, sc, batches, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS,
            "compact prefill BLAS GEMM");
    };
    std::vector<int> packed(1);
    // Sparse path and the identity-map fallback use the same host-known
    // budget; both must respect the last tile's per-query causal boundary.
    for (int k = 0; k < end; ++k)
        if (k >= end - 1024 || k % 5 == 0) packed.push_back(k);
    const int sparse_rows = int(packed.size()) - 1;
    const herd::bfla::DevicePlan plan{map.p, map.p + 1, end, sparse_rows};
    for (bool dense : {false, true}) {
        if (dense) {
            packed.resize(end + 1);
            for (int k = 0; k < end; ++k) packed[k + 1] = k;
        }
        packed[0] = int(packed.size()) - 1;
        upload(map.p, packed.data(), packed.size() * sizeof(int));
        auto attend = [&](float* out, herd::turbo3::PrefillHalfGemm fn) {
            herd::turbo3::attend_prefill_turbo3(q.p, reinterpret_cast<const int8_t*>(kc.p), ks.p,
                vc.p, out, kDim, heads, kv, pos, rows, false, scale, 0, 0, false, &blas,
                score.p, kScoreFloats, nullptr, 0, nullptr, false, vs.p,
                herd::turbo3::KvCodec::kSaw4K4V, nullptr, 0, &plan, fn);
        };
        attend(half_out.p, half_gemm);
        attend(exact_out.p, nullptr);
        download(half.data(), half_out.p, elements * sizeof(float));
        download(exact.data(), exact_out.p, elements * sizeof(float));
        for (int token = 0; token < rows; ++token) {
            double norm = 0, error = 0;
            const size_t start = size_t(token) * heads * kDim;
            for (size_t j = start; j < start + heads * kDim; ++j) {
                const double delta = double(half[j]) - exact[j];
                error += delta * delta;
                norm += double(exact[j]) * exact[j];
            }
            require(std::sqrt(error / norm) < 1e-3, "compact HSS must match same-support FP32");
        }
    }
    // A shared sparse key support ends inside its self block. Every query
    // sees only the retained rows through its own absolute position.
    constexpr int group_pos = 4048, group_end = 4109, n = group_end - group_pos;
    std::vector<int> blocks;
    for (int b = 0; b < (group_end + 63) / 64; ++b) {
        if (b > 60 || b % 3 == 0) blocks.push_back(b);
    }
    upload(map.p, blocks.data(), blocks.size() * sizeof(int));
    upload(q.p, query.data(), query.size() * sizeof(float));
    const herd::bfla::GroupPlan group{map.p, int(blocks.size()) * 64 - ((group_end + 63) / 64 * 64 - group_end)};
    std::vector<float> grouped(size_t(n) * heads * kDim);
    for (bool sparse : {true, false}) {
        // Force multiple HSS chunks so both sparse and dense recurrences
        // must carry max, denominator and rotated value sum correctly.
        herd::turbo3::attend_prefill_turbo3(q.p, reinterpret_cast<const int8_t*>(kc.p), ks.p,
            vc.p, half_out.p, kDim, heads, kv, group_pos, n, false, scale, 0, 0, false, &blas,
            score.p, size_t(960000), nullptr, 0, nullptr, false, vs.p,
            herd::turbo3::KvCodec::kSaw4K4V, nullptr, 0, nullptr, half_gemm, sparse ? &group : nullptr);
        download(grouped.data(), half_out.p, grouped.size() * sizeof(float));
        for (int tile = 0; tile * 16 < n; ++tile) {
            SawLayer packed_layer;
            const SawLayer* reference = &layer;
            if (sparse) {
                for (int b : blocks) {
                    const int first = b * 64, last = std::min(first + 64, group_end);
                    packed_layer.k_dec.insert(packed_layer.k_dec.end(),
                        layer.k_dec.begin() + size_t(first) * layer.width(),
                        layer.k_dec.begin() + size_t(last) * layer.width());
                    packed_layer.v_dec.insert(packed_layer.v_dec.end(),
                        layer.v_dec.begin() + size_t(first) * layer.width(),
                        layer.v_dec.begin() + size_t(last) * layer.width());
                    packed_layer.capacity += last - first;
                }
                packed_layer.kv_heads = kv;
                reference = &packed_layer;
            }
            for (int t = tile * 16; t < std::min(n, (tile + 1) * 16); t += 7) {
                const int cutoff = group_pos + t + 1;
                int visible = cutoff;
                if (sparse) {
                    visible = 0;
                    for (int b : blocks) visible += std::clamp(cutoff - b * 64, 0, 64);
                }
                const size_t start = size_t(t) * heads * kDim;
                std::vector<double> want;
                oracle_saw(*reference, query.data() + start, heads, kv, visible, 0, scale, want);
                double norm = 0, error = 0;
                for (size_t d = 0; d < want.size(); ++d) {
                    const double delta = grouped[start + d] - want[d];
                    norm += want[d] * want[d];
                    error += delta * delta;
                }
                require(std::sqrt(error / norm) < 1e-3,
                    "grouped/dense HSS must match its causal FP64 support without omitted-block dilution");
            }
        }
    }
    require(destroy(blas.handle) == HIPBLAS_STATUS_SUCCESS, "destroy compact prefill BLAS handle");
    dlclose(library);
}

void check_compact_turbo3_group_prefill(bool turbo4) {
    constexpr int heads = 16, kv = 2, group_end_full = 4224;
    constexpr int width = kv * kDim;
    constexpr float scale = 1.f / 16.f;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    void* library = dlopen("libcublas.so", RTLD_NOW | RTLD_LOCAL);
    require(library != nullptr, "load CUDA BLAS for turbo3 group prefill");
    const auto create = reinterpret_cast<decltype(&hipblasCreate)>(dlsym(library, "cublasCreate_v2"));
    const auto destroy = reinterpret_cast<decltype(&hipblasDestroy)>(dlsym(library, "cublasDestroy_v2"));
    using CudaGemm = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
        int, int, int, const void*, const void*, cudaDataType, int, long long,
        const void*, cudaDataType, int, long long, const void*, void*, cudaDataType,
        int, long long, int, cublasComputeType_t, cublasGemmAlgo_t);
    const auto gemm = reinterpret_cast<CudaGemm>(dlsym(library, "cublasGemmStridedBatchedEx"));
#else
    void* library = dlopen("libhipblas.so", RTLD_NOW | RTLD_LOCAL);
    require(library != nullptr, "load HIP BLAS for turbo3 group prefill");
    const auto create = reinterpret_cast<decltype(&hipblasCreate)>(dlsym(library, "hipblasCreate"));
    const auto destroy = reinterpret_cast<decltype(&hipblasDestroy)>(dlsym(library, "hipblasDestroy"));
    const auto gemm = reinterpret_cast<decltype(&hipblasGemmStridedBatchedEx)>(
        dlsym(library, "hipblasGemmStridedBatchedEx"));
#endif
    require(create && destroy && gemm, "resolve turbo3 group prefill BLAS entry points");
    struct Blas { hipblasHandle_t handle; decltype(gemm) run; } blas{nullptr, gemm};
    require(create(&blas.handle) == HIPBLAS_STATUS_SUCCESS, "create turbo3 group prefill BLAS handle");
    const auto half_gemm = +[](void* context, bool trans, int m, int n, int k, float alpha,
        const void* a, int lda, int64_t sa, const void* b, int ldb, int64_t sb,
        float beta, float* c, int ldc, int64_t sc, int batches) {
        auto& handle = *static_cast<Blas*>(context);
        require(handle.run(handle.handle, trans ? HIPBLAS_OP_T : HIPBLAS_OP_N, HIPBLAS_OP_N,
            m, n, k, &alpha, a, HIP_R_16F, lda, sa, b, HIP_R_16F, ldb, sb, &beta, c,
            HIP_R_32F, ldc, sc, batches, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS,
            "turbo3 group prefill BLAS GEMM");
    };

    SawLayer dec;
    dec.capacity = group_end_full;
    dec.heads = heads;
    dec.kv_heads = kv;
    Device<int8_t> dkc(turbo4 ? size_t(group_end_full) * (width / 128) * 66
                              : size_t(group_end_full) * width);
    Device<uint16_t> dks(turbo4 ? 1 : size_t(group_end_full) * (width / 32));
    Device<uint8_t> dvc(size_t(group_end_full) * (width / 128) * 50);
    std::mt19937 rng(turbo4 ? 0x43b1a0u : 0x3b1a0u);
    std::normal_distribution<float> normal(0.f, 1.f);
    if (turbo4) {
        const size_t values = size_t(group_end_full) * width;
        std::vector<float> input(values), decoded(values);
        Device<float> src(values), recon(values);
        for (float& x : input) x = normal(rng);
        upload(src.p, input.data(), values * sizeof(float));
        herd::turbo4::store_key(src.p, dkc.p, width, 0, group_end_full, nullptr, nullptr);
        herd::turbo4::gather(dkc.p, recon.p, width, 0, group_end_full, nullptr);
        download(decoded.data(), recon.p, values * sizeof(float));
        dec.k_dec.assign(decoded.begin(), decoded.end());
        for (float& x : input) x = normal(rng);
        upload(src.p, input.data(), values * sizeof(float));
        herd::turbo3::store(src.p, dvc.p, width, 0, group_end_full, nullptr, 0, nullptr);
        herd::turbo3::gather(dvc.p, recon.p, width, 0, group_end_full, nullptr);
        download(decoded.data(), recon.p, values * sizeof(float));
        dec.v_dec.assign(decoded.begin(), decoded.end());
    } else {
        Layer L;
        build_layer(L, group_end_full, heads, kv, 53);
        upload(dkc.p, L.k_codes.data(), L.k_codes.size());
        upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
        upload(dvc.p, L.v_blocks.data(), L.v_blocks.size());
        dec.k_dec = std::move(L.k_dec);
        dec.v_dec = std::move(L.v_dec);
    }

    constexpr int group_rows = herd::bfla::kQueryGroup;
    constexpr size_t grouped_elements = size_t(group_rows) * heads * kDim;
    Device<float> q(grouped_elements), half_out(grouped_elements), score(kScoreFloats);
    Device<int> map(group_end_full / 64 + 1);
    std::vector<float> query(grouped_elements);
    for (float& x : query) x = normal(rng);
    upload(q.p, query.data(), query.size() * sizeof(float));

    struct Case { int pos, end, stride; size_t scratch; const char* label; };
    const Case cases[] = {
        // Multi-chunk sparse group ending inside its self block.
        {4048, 4109, 3, size_t(960000), "multi-chunk sparse"},
        // Full kQueryGroup=128 with >=1024 retained keys (exercises HIP 7.17 tiled GEMM).
        {4096, 4224, 2, kScoreFloats, "full group128 tiled"},
    };
    for (const auto& tc : cases) {
        const int n = tc.end - tc.pos;
        const int nblocks = (tc.end + 63) / 64;
        std::vector<int> blocks;
        for (int b = 0; b < nblocks; ++b) {
            if (b > nblocks - 5 || b % tc.stride == 0) blocks.push_back(b);
        }
        upload(map.p, blocks.data(), blocks.size() * sizeof(int));
        const int keys = int(blocks.size()) * 64 - (nblocks * 64 - tc.end);
        const herd::bfla::GroupPlan group{map.p, keys};
        herd::turbo3::attend_prefill_turbo3(q.p, dkc.p, turbo4 ? nullptr : dks.p,
            dvc.p, half_out.p, kDim, heads, kv, tc.pos, n, false, scale, 0, 0, false, &blas,
            score.p, tc.scratch, nullptr, 0, nullptr, turbo4, nullptr,
            herd::turbo3::KvCodec::kTurbo3V, nullptr, 0, nullptr, half_gemm, &group);
        std::vector<float> grouped(size_t(n) * heads * kDim);
        download(grouped.data(), half_out.p, grouped.size() * sizeof(float));

        SawLayer packed;
        packed.kv_heads = kv;
        for (int b : blocks) {
            const int first = b * 64, last = std::min(first + 64, tc.end);
            packed.k_dec.insert(packed.k_dec.end(),
                dec.k_dec.begin() + size_t(first) * width,
                dec.k_dec.begin() + size_t(last) * width);
            packed.v_dec.insert(packed.v_dec.end(),
                dec.v_dec.begin() + size_t(first) * width,
                dec.v_dec.begin() + size_t(last) * width);
            packed.capacity += last - first;
        }
        for (int t = 0; t < n; t += (n > 64 ? 19 : 7)) {
            const int cutoff = tc.pos + t + 1;
            int visible = 0;
            for (int b : blocks) visible += std::clamp(cutoff - b * 64, 0, 64);
            const size_t start = size_t(t) * heads * kDim;
            std::vector<double> want;
            oracle_saw(packed, query.data() + start, heads, kv, visible, 0, scale, want);
            double norm = 0, error = 0;
            for (size_t d = 0; d < want.size(); ++d) {
                const double delta = grouped[start + d] - want[d];
                norm += want[d] * want[d];
                error += delta * delta;
            }
            const double rel = std::sqrt(error / norm);
            if (!(rel < 2e-3)) {
                std::fprintf(stderr, "FAIL: %s %s t=%d rel=%.6g\n",
                    turbo4 ? "kTurbo4K3V" : "kTurbo3V", tc.label, t, rel);
                std::exit(1);
            }
        }
    }
    require(destroy(blas.handle) == HIPBLAS_STATUS_SUCCESS, "destroy turbo3 group prefill BLAS handle");
    dlclose(library);
}

// ------------------------------------------------------------- (b) sequences
void check_seqs(int count, const std::vector<int> &keys, const std::vector<int> &tokens,
                bool saw_stride = false) {
    constexpr int heads = 16, kv_heads = 2;
    const float scale = 1.0f / std::sqrt(float(kDim));
    require(int(keys.size()) == count && int(tokens.size()) == count, "seqs case shape");
    const int capacity = *std::max_element(keys.begin(), keys.end());

    Layer L;
    build_layer(L, capacity, heads, kv_heads, unsigned(700 + count));
    Device<int8_t> dk(L.k_codes.size());
    Device<uint16_t> dks(L.k_scales.size());
    Device<uint8_t> dv(L.v_blocks.size());
    upload(dk.p, L.k_codes.data(), L.k_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dv.p, L.v_blocks.data(), L.v_blocks.size());

    std::mt19937 rng(0xbeefu + unsigned(count));
    std::normal_distribution<float> normal(0.0f, 1.0f);

    herd::turbo3::Turbo3Seqs seqs;
    seqs.n = count;
    std::vector<Device<float> *> douts, dqs, dscores;
    std::vector<Device<long long> *> dats;
    std::vector<size_t> sizes(size_t(count), 0);
    for (int r = 0; r < count; ++r) {
        const size_t nq = size_t(tokens[size_t(r)]) * heads * kDim;
        sizes[size_t(r)] = nq;
        std::vector<float> hostq(nq);
        for (float &x : hostq) x = normal(rng);
        auto *dq = new Device<float>(nq);
        upload(dq->p, hostq.data(), nq * sizeof(float));
        dqs.push_back(dq);
        auto *dout = new Device<float>(nq + 2 * size_t(kGuard));
        fill(*dout, nq + 2 * size_t(kGuard), kGuardValue);
        douts.push_back(dout);
        auto *dat = new Device<long long>(1);
        const long long first = static_cast<long long>(keys[size_t(r)] - tokens[size_t(r)]);
        upload(dat->p, &first, sizeof first);
        dats.push_back(dat);
        seqs.row[r].q = dq->p;
        seqs.row[r].out = dout->p + kGuard;
        seqs.row[r].k_codes = dk.p;
        seqs.row[r].k_scales = dks.p;
        seqs.row[r].v_blocks = dv.p;
        seqs.row[r].at = dat->p;
        seqs.row[r].keys = keys[size_t(r)];
        seqs.row[r].tokens = tokens[size_t(r)];
        // A row's scratch, sized for the fast path: two score planes plus a split
        // record block, which is what the seam's row budget gives a kernel row.
        // Handing the stride over makes attend_seqs_turbo3 take its per-sequence fast
        // path, so this case pins that branch against the oracle too; the split path
        // keeps its coverage from the long-context runs (keys > 4096).
        const int keys_r = keys[size_t(r)];
        int fast_splits = (keys_r + 127) / 128;
        if (fast_splits < 1) fast_splits = 1;
        if (fast_splits > 8) fast_splits = 8;
        const size_t fast = size_t(2) * size_t(tokens[size_t(r)]) * size_t(heads) * size_t(keys_r) +
                            size_t(tokens[size_t(r)]) * size_t(heads) * size_t(fast_splits * 258);
        const size_t records = size_t(tokens[size_t(r)]) * size_t(heads) *
                               size_t(saw_stride ? herd::turbo3::saw_record_floats(keys_r)
                                                 : herd::turbo3::split_record_floats(keys_r));
        const size_t scratch = fast > records ? fast : records;
        auto *dscore = new Device<float>(scratch);
        dscores.push_back(dscore);
        seqs.row[r].score = dscore->p;
        seqs.row[r].wt = nullptr;
        seqs.row[r].score_stride = int(scratch / size_t(heads));
    }
    herd::turbo3::attend_seqs_turbo3(seqs, kDim, heads, kv_heads, scale, nullptr);
    hip_check(hipDeviceSynchronize(), "seqs sync");

    for (int r = 0; r < count; ++r) {
        const size_t nq = sizes[size_t(r)];
        std::vector<float> got(nq + 2 * size_t(kGuard));
        download(got.data(), douts[size_t(r)]->p, got.size() * sizeof(float));
        check_guards("attend_seqs_turbo3 must not write outside its output", got, nq);
        std::vector<float> hostq(nq);
        download(hostq.data(), dqs[size_t(r)]->p, nq * sizeof(float));
        std::vector<double> want;
        for (int t = 0; t < tokens[size_t(r)]; ++t) {
            const int visible = keys[size_t(r)] - tokens[size_t(r)] + t + 1;
            oracle_token(L, hostq.data() + size_t(t) * heads * kDim, heads, kv_heads, visible,
                         0, scale, L.v_dec, want);
            for (size_t i = 0; i < want.size(); ++i)
                if (!close_enough(double(got[kGuard + size_t(t) * heads * kDim + i]), want[i],
                                  kTolerance)) {
                    std::fprintf(stderr,
                                 "attend_seqs_turbo3: seq %d token %d index %zu got %.9g want %.9g\n",
                                 r, t, i, double(got[kGuard + size_t(t) * heads * kDim + i]),
                                 want[i]);
                    std::exit(1);
                }
        }
    }
    for (auto *p : dqs) delete p;
    for (auto *p : douts) delete p;
    for (auto *p : dats) delete p;
}

// ------------------------------------------------------------------ (c) store
void check_store_rows(int count) {
    constexpr int kv_heads = 2;
    const int width = kv_heads * kDim;
    const int capacity = 64;
    const size_t row_bytes = size_t(kv_heads) * kGroups * turbo3_reference::bytes;
    const size_t cache_bytes = size_t(capacity) * row_bytes;

    std::mt19937 rng(0x1234u + unsigned(count));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> input(size_t(count) * width);
    for (float &x : input) x = normal(rng);

    herd::turbo3::Turbo3RowCaches caches;
    std::vector<long long> at(size_t(2) * count, 0);
    std::vector<Device<uint8_t> *> dcaches;
    std::vector<uint8_t> zeros(cache_bytes, 0);
    for (int r = 0; r < count; ++r) {
        auto *d = new Device<uint8_t>(cache_bytes);
        upload(d->p, zeros.data(), cache_bytes);
        caches.blocks[r] = d->p;
        dcaches.push_back(d);
        at[size_t(2) * r] = 3 + r;  // distinct destinations per sequence
    }
    Device<float> din(input.size());
    Device<long long> dat(at.size());
    upload(din.p, input.data(), input.size() * sizeof(float));
    upload(dat.p, at.data(), at.size() * sizeof(long long));

    herd::turbo3::store_rows(din.p, caches, width, count, dat.p, nullptr);
    hip_check(hipDeviceSynchronize(), "store_rows sync");

    std::vector<uint8_t> got(cache_bytes, 0);
    for (int r = 0; r < count; ++r) {
        download(got.data(), dcaches[size_t(r)]->p, cache_bytes);
        const long long written = at[size_t(2) * r];
        for (long long k = 0; k < capacity; ++k) {
            for (int h = 0; h < kv_heads; ++h) {
                for (int g = 0; g < kGroups; ++g) {
                    const size_t off = size_t(k) * row_bytes +
                                       (size_t(h) * kGroups + g) * turbo3_reference::bytes;
                    uint8_t block[turbo3_reference::bytes];
                    if (k == written) {
                        turbo3_reference::encode(input.data() + size_t(r) * width +
                                                     size_t(h) * kDim + g * 128,
                                                 block);
                        require(std::memcmp(got.data() + off, block, turbo3_reference::bytes) == 0,
                                "store_rows must write the encoder's bytes at at[2*row]");
                    } else {
                        require(got[off] == 0, "store_rows must leave other rows untouched");
                    }
                }
            }
        }
    }
    for (auto *p : dcaches) delete p;
}

// ------------------------------------------------------------- (d) split K
void check_split_k(int keys, bool q8_values, bool recorded = false) {
    constexpr int heads = 16, kv_heads = 2;
    const float scale = 1.0f / std::sqrt(float(kDim));
    Layer L;
    build_layer(L, keys, heads, kv_heads, unsigned(keys) + (q8_values ? 5000u : 0u));

    Device<int8_t> dk(L.k_codes.size());
    Device<uint16_t> dks(L.k_scales.size());
    Device<uint8_t> dv(L.v_blocks.size());
    Device<uint8_t> dvq8(L.v_q8.size());
    upload(dk.p, L.k_codes.data(), L.k_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dv.p, L.v_blocks.data(), L.v_blocks.size());
    upload(dvq8.p, L.v_q8.data(), L.v_q8.size());

    const size_t nq = size_t(heads) * kDim;
    std::mt19937 rng(0x77u + unsigned(keys));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);
    Device<float> dq(nq);
    Device<float> dout(nq + 2 * size_t(kGuard));
    // The scratch is heads records of split_record_floats(keys) floats: one kRecord
    // block a split, and chunk 0 lets the plan pick the split count from the budget
    // instead of freezing it at a constant the caller guessed.
    const int stride = herd::turbo3::split_record_floats(keys);
    Device<float> dscore(size_t(heads) * size_t(stride));
    // A recorded step carries the first position on the device instead of the host, and
    // the fused path reads it through the same ov_visible() expression the split core
    // uses; handing both over keeps that branch under the oracle too.
    Device<long long> dat(1);
    const long long host_pos = keys - 1;
    upload(dat.p, &host_pos, sizeof(host_pos));
    upload(dq.p, q.data(), nq * sizeof(float));
    fill(dout, nq + 2 * size_t(kGuard), kGuardValue);

    herd::turbo3::attend_split_k_decode(
        dq.p, dk.p, dks.p, q8_values ? static_cast<const uint8_t *>(dvq8.p) : dv.p,
        dout.p + kGuard, kDim, heads, kv_heads, keys - 1, 1, false, scale, nullptr,
        q8_values, dscore.p, 0, stride, recorded ? dat.p : nullptr, keys);
    hip_check(hipDeviceSynchronize(), "split-k sync");

    std::vector<float> got(nq + 2 * size_t(kGuard));
    download(got.data(), dout.p, got.size() * sizeof(float));
    check_guards("attend_split_k_decode must not write outside its output", got, nq);

    std::vector<double> want;
    oracle_token(L, q.data(), heads, kv_heads, keys, 0, scale,
                 q8_values ? L.v_q8_dec : L.v_dec, want);
    compare_output("attend_split_k_decode", want,
                   std::vector<float>(got.begin() + kGuard, got.begin() + kGuard + nq),
                   kTolerance);
}

// Turbo4K3V split-K and fused long-context decode (ov_fused_turbo3<true> starts at
// bound > 4096) checked against the CPU float64 oracle on decoded GPU cache rows.
void check_split_k_turbo4(int keys, bool recorded = false) {
    constexpr int heads = 16, kv_heads = 2;
    const int width = kv_heads * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    SawLayer L;
    L.kv_heads = kv_heads;
    L.capacity = keys;
    const size_t k_bytes = size_t(keys) * (width / 128) * 66;
    const size_t v_bytes = size_t(keys) * (width / 128) * 50;
    Device<uint8_t> dkc(k_bytes), dvc(v_bytes);
    {
        std::mt19937 gen(0x4043u + unsigned(keys) + (recorded ? 7000u : 0u));
        std::normal_distribution<float> dist(0.0f, 1.0f);
        const size_t values = size_t(keys) * width;
        std::vector<float> input(values), decoded(values);
        Device<float> src(values), recon(values);
        for (auto &x : input) x = dist(gen);
        upload(src.p, input.data(), values * sizeof(float));
        herd::turbo4::store_key(src.p, dkc.p, width, 0, keys, nullptr, nullptr);
        herd::turbo4::gather(dkc.p, recon.p, width, 0, keys, nullptr);
        download(decoded.data(), recon.p, values * sizeof(float));
        L.k_dec.assign(decoded.begin(), decoded.end());
        for (auto &x : input) x = dist(gen);
        upload(src.p, input.data(), values * sizeof(float));
        herd::turbo3::store(src.p, dvc.p, width, 0, keys, nullptr, 0, nullptr);
        herd::turbo3::gather(dvc.p, recon.p, width, 0, keys, nullptr);
        download(decoded.data(), recon.p, values * sizeof(float));
        L.v_dec.assign(decoded.begin(), decoded.end());
    }

    const size_t nq = size_t(heads) * kDim;
    std::mt19937 rng(0x74u + unsigned(keys));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);
    Device<float> dq(nq), dout(nq + 2 * size_t(kGuard));
    const int stride = herd::turbo3::split_record_floats(keys);
    Device<float> dscore(size_t(heads) * size_t(stride));
    Device<long long> dat(1);
    const long long host_pos = keys - 1;
    upload(dat.p, &host_pos, sizeof(host_pos));
    upload(dq.p, q.data(), nq * sizeof(float));
    herd::turbo4::rotate_query(dq.p, heads * kDim, 1, nullptr);
    fill(dout, nq + 2 * size_t(kGuard), kGuardValue);

    herd::turbo3::attend_split_k_decode(
        dq.p, reinterpret_cast<const int8_t *>(dkc.p), nullptr, dvc.p,
        dout.p + kGuard, kDim, heads, kv_heads, keys - 1, 1, false, scale, nullptr,
        false, dscore.p, 0, stride, recorded ? dat.p : nullptr, keys,
        /*k_turbo4=*/true, nullptr, herd::turbo3::KvCodec::kTurbo4K3V);
    hip_check(hipDeviceSynchronize(), "turbo4k3v split-k sync");

    std::vector<float> got(nq + 2 * size_t(kGuard));
    download(got.data(), dout.p, got.size() * sizeof(float));
    check_guards("turbo4k3v attend_split_k_decode must not write outside its output", got, nq);

    std::vector<double> want;
    oracle_saw(L, q.data(), heads, kv_heads, keys, 0, scale, want);
    compare_output("turbo4k3v attend_split_k_decode", want,
                   std::vector<float>(got.begin() + kGuard, got.begin() + kGuard + nq),
                   kTolerance);
}

// SAW-K4V4 batched decode: several sequences in one attend_seqs_turbo3 launch, each row
// carrying its own FP16 V scale plane and the kSaw4K4V codec. The oracle is oracle_saw,
// which reads the rows the GPU codec produced, so this pins the batched attention path
// apart from the codec.
void check_seqs_saw(int count, const std::vector<int> &keys, const std::vector<int> &tokens) {
    constexpr int heads = 16, kv_heads = 2;
    const float scale = 1.0f / std::sqrt(float(kDim));
    require(int(keys.size()) == count && int(tokens.size()) == count, "saw seqs case shape");
    const int capacity = *std::max_element(keys.begin(), keys.end());

    SawLayer L;
    build_saw_layer(L, capacity, heads, kv_heads, unsigned(1700 + count));
    Device<uint8_t> dkc(L.k_codes.size()), dvc(L.v_codes.size());
    Device<uint16_t> dks(L.k_scales.size()), dvs(L.v_scales.size());
    upload(dkc.p, L.k_codes.data(), L.k_codes.size());
    upload(dvc.p, L.v_codes.data(), L.v_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dvs.p, L.v_scales.data(), L.v_scales.size() * sizeof(uint16_t));

    std::mt19937 rng(0x5eedu + unsigned(count));
    std::normal_distribution<float> normal(0.0f, 1.0f);

    herd::turbo3::Turbo3Seqs seqs;
    seqs.n = count;
    std::vector<Device<float> *> douts, dqs, dscores;
    std::vector<Device<long long> *> dats;
    std::vector<size_t> sizes(size_t(count), 0);
    std::vector<std::vector<float>> origq(static_cast<size_t>(count));  // original-frame q, kept for the oracle
    for (int r = 0; r < count; ++r) {
        const size_t nq = size_t(tokens[size_t(r)]) * heads * kDim;
        sizes[size_t(r)] = nq;
        std::vector<float> &hostq = origq[size_t(r)];
        hostq.resize(nq);
        for (float &x : hostq) x = normal(rng);
        auto *dq = new Device<float>(nq);
        upload(dq->p, hostq.data(), nq * sizeof(float));
        // SAW v2 decode needs the 128-pt Rademacher WHT rotated query (same as seams.cpp);
        // the oracle keeps the original-frame query and decoded keys, so (T^T q).(T^T k) == q.k.
        herd::saw4::rotate_query_h128(dq->p, heads * kDim, tokens[size_t(r)], nullptr);
        dqs.push_back(dq);
        auto *dout = new Device<float>(nq + 2 * size_t(kGuard));
        fill(*dout, nq + 2 * size_t(kGuard), kGuardValue);
        douts.push_back(dout);
        auto *dat = new Device<long long>(1);
        const long long first = static_cast<long long>(keys[size_t(r)] - tokens[size_t(r)]);
        upload(dat->p, &first, sizeof first);
        dats.push_back(dat);
        seqs.row[r].q = dq->p;
        seqs.row[r].out = dout->p + kGuard;
        seqs.row[r].k_codes = reinterpret_cast<const int8_t *>(dkc.p);
        seqs.row[r].k_scales = dks.p;
        seqs.row[r].v_blocks = dvc.p;
        seqs.row[r].v_scales = dvs.p;
        seqs.row[r].codec = herd::turbo3::KvCodec::kSaw4K4V;
        seqs.row[r].at = dat->p;
        seqs.row[r].keys = keys[size_t(r)];
        seqs.row[r].tokens = tokens[size_t(r)];
        const int keys_r = keys[size_t(r)];
        int fast_splits = (keys_r + 127) / 128;
        if (fast_splits < 1) fast_splits = 1;
        if (fast_splits > 8) fast_splits = 8;
        const size_t fast = size_t(2) * size_t(tokens[size_t(r)]) * size_t(heads) * size_t(keys_r) +
                            size_t(tokens[size_t(r)]) * size_t(heads) * size_t(fast_splits * 258);
        const size_t records = size_t(tokens[size_t(r)]) * size_t(heads) *
                               size_t(herd::turbo3::split_record_floats(keys_r));
        const size_t scratch = fast > records ? fast : records;
        auto *dscore = new Device<float>(scratch);
        dscores.push_back(dscore);
        seqs.row[r].score = dscore->p;
        seqs.row[r].wt = nullptr;
        seqs.row[r].score_stride = int(scratch / size_t(heads));
    }
    herd::turbo3::attend_seqs_turbo3(seqs, kDim, heads, kv_heads, scale, nullptr);
    hip_check(hipDeviceSynchronize(), "saw seqs sync");

    for (int r = 0; r < count; ++r) {
        const size_t nq = sizes[size_t(r)];
        std::vector<float> got(nq + 2 * size_t(kGuard));
        download(got.data(), douts[size_t(r)]->p, got.size() * sizeof(float));
        check_guards("saw attend_seqs_turbo3 must not write outside its output", got, nq);
        const std::vector<float> &hostq = origq[size_t(r)];
        std::vector<double> want;
        for (int t = 0; t < tokens[size_t(r)]; ++t) {
            const int visible = keys[size_t(r)] - tokens[size_t(r)] + t + 1;
            oracle_saw(L, hostq.data() + size_t(t) * heads * kDim, heads, kv_heads, visible, 0,
                       scale, want);
            for (size_t i = 0; i < want.size(); ++i)
                if (!close_enough(double(got[kGuard + size_t(t) * heads * kDim + i]), want[i],
                                  kTolerance)) {
                    std::fprintf(stderr,
                                 "saw attend_seqs_turbo3: seq %d token %d index %zu got %.9g want %.9g\n",
                                 r, t, i, double(got[kGuard + size_t(t) * heads * kDim + i]), want[i]);
                    std::exit(1);
                }
        }
    }
    for (auto *p : dqs) delete p;
    for (auto *p : douts) delete p;
    for (auto *p : dats) delete p;
    for (auto *p : dscores) delete p;
}

// Turbo4K3V batched decode above 4096 keys via attend_seqs_turbo3 (exercises
// ov_turbo_skinny<true> for tokens==1 and ov_fused_turbo3<true> for tokens>1).
void check_seqs_turbo4(int count, const std::vector<int> &keys, const std::vector<int> &tokens,
                       bool saw_stride = false) {
    constexpr int heads = 16, kv_heads = 2;
    const int width = kv_heads * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    require(int(keys.size()) == count && int(tokens.size()) == count, "turbo4 seqs case shape");
    const int capacity = *std::max_element(keys.begin(), keys.end());

    SawLayer L;
    L.kv_heads = kv_heads;
    L.capacity = capacity;
    const size_t k_bytes = size_t(capacity) * (width / 128) * 66;
    const size_t v_bytes = size_t(capacity) * (width / 128) * 50;
    Device<uint8_t> dkc(k_bytes), dvc(v_bytes);
    {
        std::mt19937 gen(0x4050u + unsigned(count) + unsigned(capacity));
        std::normal_distribution<float> dist(0.0f, 1.0f);
        const size_t values = size_t(capacity) * width;
        std::vector<float> input(values), decoded(values);
        Device<float> src(values), recon(values);
        for (auto &x : input) x = dist(gen);
        upload(src.p, input.data(), values * sizeof(float));
        herd::turbo4::store_key(src.p, dkc.p, width, 0, capacity, nullptr, nullptr);
        herd::turbo4::gather(dkc.p, recon.p, width, 0, capacity, nullptr);
        download(decoded.data(), recon.p, values * sizeof(float));
        L.k_dec.assign(decoded.begin(), decoded.end());
        for (auto &x : input) x = dist(gen);
        upload(src.p, input.data(), values * sizeof(float));
        herd::turbo3::store(src.p, dvc.p, width, 0, capacity, nullptr, 0, nullptr);
        herd::turbo3::gather(dvc.p, recon.p, width, 0, capacity, nullptr);
        download(decoded.data(), recon.p, values * sizeof(float));
        L.v_dec.assign(decoded.begin(), decoded.end());
    }

    std::mt19937 rng(0x74b0u + unsigned(count));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    herd::turbo3::Turbo3Seqs seqs{};
    seqs.n = count;
    std::vector<Device<float> *> douts, dqs, dscores;
    std::vector<Device<long long> *> dats;
    std::vector<size_t> sizes(size_t(count), 0);
    std::vector<std::vector<float>> origq(static_cast<size_t>(count));
    for (int r = 0; r < count; ++r) {
        const int tok_r = tokens[size_t(r)];
        const int keys_r = keys[size_t(r)];
        const size_t nq = size_t(tok_r) * heads * kDim;
        sizes[size_t(r)] = nq;
        auto &hostq = origq[size_t(r)];
        hostq.resize(nq);
        for (float &x : hostq) x = normal(rng);
        auto *dq = new Device<float>(nq);
        upload(dq->p, hostq.data(), nq * sizeof(float));
        herd::turbo4::rotate_query(dq->p, heads * kDim, tok_r, nullptr);
        dqs.push_back(dq);
        auto *dout = new Device<float>(nq + 2 * size_t(kGuard));
        fill(*dout, nq + 2 * size_t(kGuard), kGuardValue);
        douts.push_back(dout);
        auto *dat = new Device<long long>(1);
        const long long first = static_cast<long long>(keys_r - tok_r);
        upload(dat->p, &first, sizeof first);
        dats.push_back(dat);
        seqs.row[r].q = dq->p;
        seqs.row[r].out = dout->p + kGuard;
        seqs.row[r].k_codes = reinterpret_cast<const int8_t *>(dkc.p);
        seqs.row[r].k_scales = nullptr;
        seqs.row[r].k_turbo4 = true;
        seqs.row[r].codec = herd::turbo3::KvCodec::kTurbo4K3V;
        seqs.row[r].v_blocks = dvc.p;
        seqs.row[r].at = dat->p;
        seqs.row[r].keys = keys_r;
        seqs.row[r].tokens = tok_r;
        int fast_splits = (keys_r + 127) / 128;
        if (fast_splits < 1) fast_splits = 1;
        if (fast_splits > 8) fast_splits = 8;
        const size_t fast = size_t(2) * size_t(tok_r) * size_t(heads) * size_t(keys_r) +
                            size_t(tok_r) * size_t(heads) * size_t(fast_splits * 258);
        const size_t records = size_t(tok_r) * size_t(heads) *
                               size_t(saw_stride ? herd::turbo3::saw_record_floats(keys_r)
                                                 : herd::turbo3::split_record_floats(keys_r));
        const size_t scratch = fast > records ? fast : records;
        auto *dscore = new Device<float>(scratch);
        dscores.push_back(dscore);
        seqs.row[r].score = dscore->p;
        seqs.row[r].wt = nullptr;
        seqs.row[r].score_stride = int(scratch / size_t(heads));
    }
    herd::turbo3::attend_seqs_turbo3(seqs, kDim, heads, kv_heads, scale, nullptr);
    hip_check(hipDeviceSynchronize(), "turbo4 seqs sync");

    for (int r = 0; r < count; ++r) {
        const size_t nq = sizes[size_t(r)];
        std::vector<float> got(nq + 2 * size_t(kGuard));
        download(got.data(), douts[size_t(r)]->p, got.size() * sizeof(float));
        check_guards("turbo4 attend_seqs_turbo3 must not write outside its output", got, nq);
        const auto &hostq = origq[size_t(r)];
        std::vector<double> want;
        for (int t = 0; t < tokens[size_t(r)]; ++t) {
            const int visible = keys[size_t(r)] - tokens[size_t(r)] + t + 1;
            oracle_saw(L, hostq.data() + size_t(t) * heads * kDim, heads, kv_heads, visible, 0,
                       scale, want);
            for (size_t i = 0; i < want.size(); ++i)
                if (!close_enough(double(got[kGuard + size_t(t) * heads * kDim + i]), want[i],
                                  kTolerance)) {
                    std::fprintf(stderr,
                                 "turbo4 attend_seqs_turbo3: seq %d token %d index %zu got %.9g want %.9g\n",
                                 r, t, i, double(got[kGuard + size_t(t) * heads * kDim + i]), want[i]);
                    std::exit(1);
                }
        }
    }
    for (auto *p : dqs) delete p;
    for (auto *p : douts) delete p;
    for (auto *p : dats) delete p;
    for (auto *p : dscores) delete p;
}

// Qwen4 8:1 GQA (heads=16, kv=2) Constrained Combinatorial Testing:
// exercises attend_seqs_turbo3 & attend_saw4_device across empty slots (tokens=0),
// multi-draft widths (3/4 -> ov_saw_pack_seqs), long keys (>128 and >4096),
// score_tail overflow (tail_heads=4), and ring wrap (second_room / room_change).
void check_qwen4_saw_seqs_cct() {
    constexpr int heads = 16, kv_heads = 2;
    const float scale = 1.0f / std::sqrt(float(kDim));
    struct SlotSpec {
        int keys;
        int tokens;
        int second_room;
        int room_change;
        int tail_heads;
    };
    struct MatrixCase {
        const char* name;
        bool use_device_ptr;
        int slots;
        SlotSpec s[4];
    };
    const MatrixCase cases[] = {
        // 1. Mixed Hachi-evicted empty slot (tokens=0) + width=3 multi-draft (>128 keys -> ov_saw_pack_seqs) + tail_heads=4.
        {"dev_empty0_w3_tail4_long", true, 3, {
            {193, 0, 0, 0, 0},
            {257, 3, 0, 0, 4},
            {129, 2, 0, 0, 0},
            {0, 0, 0, 0, 0},
        }},
        // 2. Width=4 multi-draft + >4096 context + second_room wrap + tail_heads=4 via attend_saw4_device.
        {"dev_w4_4100_wrap_tail4", true, 2, {
            {4100, 4, 4102, 2, 4},
            {193, 2, 0, 0, 0},
            {0, 0, 0, 0, 0},
            {0, 0, 0, 0, 0},
        }},
        // 3. attend_seqs_turbo3 >128 boundary with width=3 + tail_heads=4 + empty slot at end.
        {"seqs_w3_193_tail4_empty_tail", false, 4, {
            {193, 3, 0, 0, 4},
            {135, 1, 0, 0, 0},
            {300, 2, 305, 1, 0},
            {193, 0, 0, 0, 0},
        }},
    };

    for (const auto& tc : cases) {
        int max_cap = 1;
        for (int r = 0; r < tc.slots; ++r)
            max_cap = std::max(max_cap, std::max(tc.s[r].keys, tc.s[r].second_room) + 4);
        SawLayer L;
        build_saw_layer(L, max_cap, heads, kv_heads, unsigned(0x4100 + tc.slots * 17 + tc.s[0].keys));
        Device<uint8_t> dkc(L.k_codes.size()), dvc(L.v_codes.size());
        Device<uint16_t> dks(L.k_scales.size()), dvs(L.v_scales.size());
        upload(dkc.p, L.k_codes.data(), L.k_codes.size());
        upload(dvc.p, L.v_codes.data(), L.v_codes.size());
        upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
        upload(dvs.p, L.v_scales.data(), L.v_scales.size() * sizeof(uint16_t));

        std::mt19937 rng(0x94c7u + unsigned(tc.s[1].keys));
        std::normal_distribution<float> normal(0.0f, 1.0f);
        herd::turbo3::Turbo3Seqs seqs{};
        seqs.n = tc.slots;
        std::vector<std::unique_ptr<Device<float>>> dqs, douts, dscores, dtails;
        std::vector<std::unique_ptr<Device<long long>>> dats;
        std::vector<std::vector<float>> origq(size_t(tc.slots));
        int max_tokens = 1, max_splits = 1;

        for (int r = 0; r < tc.slots; ++r) {
            const auto& sp = tc.s[r];
            auto& row = seqs.row[r];
            row = {};
            if (sp.tokens <= 0) continue;
            max_tokens = std::max(max_tokens, sp.tokens);
            const int max_r = std::max(sp.keys, sp.second_room);
            max_splits = std::max(max_splits, herd::turbo3::saw_split_count(max_r));
            const size_t nq = size_t(sp.tokens) * heads * kDim;
            origq[size_t(r)].resize(nq);
            for (float& x : origq[size_t(r)]) x = normal(rng);
            auto dq = std::make_unique<Device<float>>(nq);
            upload(dq->p, origq[size_t(r)].data(), nq * sizeof(float));
            herd::saw4::rotate_query_h128(dq->p, heads * kDim, sp.tokens, nullptr);
            auto dout = std::make_unique<Device<float>>(nq + 2 * size_t(kGuard));
            fill(*dout, nq + 2 * size_t(kGuard), kGuardValue);
            auto dat = std::make_unique<Device<long long>>(1);
            const long long base_pos = static_cast<long long>(sp.keys - sp.tokens);
            upload(dat->p, &base_pos, sizeof(base_pos));

            const size_t floats = size_t(sp.tokens) * heads * size_t(herd::turbo3::saw_record_floats(max_r));
            const size_t stride = floats / size_t(heads);
            const size_t main_floats = size_t(heads - sp.tail_heads) * stride;
            auto dscore = std::make_unique<Device<float>>(main_floats);
            row.q = dq->p;
            row.out = dout->p + kGuard;
            row.k_codes = reinterpret_cast<const int8_t*>(dkc.p);
            row.k_scales = dks.p;
            row.v_blocks = dvc.p;
            row.v_scales = dvs.p;
            row.codec = herd::turbo3::KvCodec::kSaw4K4V;
            row.at = dat->p;
            row.keys = sp.keys;
            row.second_room = sp.second_room;
            row.room_change = sp.room_change;
            row.tokens = sp.tokens;
            row.score = dscore->p;
            row.score_stride = int(stride);
            row.tail_heads = sp.tail_heads;
            if (sp.tail_heads > 0) {
                auto dtail = std::make_unique<Device<float>>(size_t(sp.tail_heads) * stride);
                row.score_tail = dtail->p;
                dtails.push_back(std::move(dtail));
            }
            dqs.push_back(std::move(dq));
            douts.push_back(std::move(dout));
            dats.push_back(std::move(dat));
            dscores.push_back(std::move(dscore));
        }
        if (tc.use_device_ptr) {
            Device<herd::turbo3::Turbo3SeqsRow> drows(size_t(tc.slots));
            upload(drows.p, seqs.row, size_t(tc.slots) * sizeof(herd::turbo3::Turbo3SeqsRow));
            herd::turbo3::attend_saw4_device(drows.p, tc.slots, max_tokens, max_splits, kv_heads, scale, nullptr);
        } else {
            herd::turbo3::attend_seqs_turbo3(seqs, kDim, heads, kv_heads, scale, nullptr);
        }
        hip_check(hipDeviceSynchronize(), tc.name);

        int out_idx = 0;
        for (int r = 0; r < tc.slots; ++r) {
            const auto& sp = tc.s[r];
            if (sp.tokens <= 0) continue;
            const size_t nq = size_t(sp.tokens) * heads * kDim;
            std::vector<float> got(nq + 2 * size_t(kGuard));
            download(got.data(), douts[size_t(out_idx++)]->p, got.size() * sizeof(float));
            check_guards(tc.name, got, nq);
            std::vector<double> want;
            for (int t = 0; t < sp.tokens; ++t) {
                const int room_t = seqs.row[r].room(t);
                const int base_pos = sp.keys - sp.tokens;
                const int visible = std::min(room_t, base_pos + t + 1);
                oracle_saw(L, origq[size_t(r)].data() + size_t(t) * heads * kDim,
                           heads, kv_heads, visible, 0, scale, want);
                for (size_t i = 0; i < want.size(); ++i)
                    require(close_enough(double(got[kGuard + size_t(t) * heads * kDim + i]), want[i], kTolerance),
                            tc.name);
            }
        }
    }
}

}  // namespace

int main() {
    // Cover dense and packed-span prefill, split decode, and batched decode.
    check_prefill_saw(32, 0, false, 0);
    check_prefill_saw(130, 257, false, 0);
    check_prefill_saw(513, 0, false, 0);
    check_prefill_saw(130, 0, false, 64);  // window
    check_prefill_saw(65, 0, true, 0);     // block: every row sees all
    for (int keys : {1, 23, 32, 64, 128}) check_split_k_saw(keys);
    check_split_k_saw(513);
    check_split_k_saw(4200, 4);
    check_split_k_saw(137, 8);
    check_split_k_saw(69, 7, true);
    check_split_k_saw(16384);
    check_split_k_saw(65536);
    check_prefill_spans(513, 0);
    check_prefill_spans(130, 257);
    check_prefill_disjoint(513, 0);
    check_prefill_disjoint(130, 257);
    check_prefill_disjoint(19, 301, true);
    check_prefill_disjoint(13, 301, false, true);
    check_compact_saw_prefill();
    check_compact_turbo3_group_prefill(false);
    check_compact_turbo3_group_prefill(true);
    check_seqs_saw(2, {17, 613}, {1, 1});
    check_seqs_saw(4, {17, 33, 129, 613}, {2, 1, 1, 2});
    check_qwen4_saw_seqs_cct();

    // (a) causal prefill over several key tiles, at two positions, with and
    // without a window, on both GEMM backends.
    check_prefill(32, 0, false, 0, false);
    check_prefill(65, 0, false, 0, false);
    check_prefill(130, 257, false, 0, false);
    check_prefill(513, 0, false, 0, false);
    check_prefill(513, 0, false, 0, true);   // half backend must agree
    check_prefill(1025, 0, false, 0, false);
    check_prefill(130, 0, false, 64, false); // window
    check_prefill(65, 0, true, 0, false);    // block: every row sees all

    // (c) and (d) run first: a split/merge defect and a sequence-plumbing defect are
    // different bugs, and the single-sequence cases say which one a failure is.
    check_store_rows(1);
    check_store_rows(4);
    check_split_k(21, false);
    check_split_k(86, false);
    check_split_k(23, false);
    check_split_k(513, false);
    check_split_k(4200, false);
    // The fused long-context path starts at 4097 keys; 4097, 6000 and 8193 cross its
    // first window boundary, several windows, and the split split at kMaxSplits.
    check_split_k(4097, false);
    check_split_k(4097, false, true);
    check_split_k(6000, false);
    check_split_k(8193, false, true);
    check_split_k(513, true);

    // (b) two and four concurrent sequences of different lengths.
    check_seqs(2, {17, 613}, {1, 1});
    check_seqs(2, {613, 17}, {1, 1});
    check_seqs(4, {17, 33, 129, 613}, {2, 1, 1, 2});

    // Exercise fused ov_fused_turbo3<true> for kTurbo4K3V above 4096 keys (host and recorded).
    check_split_k_turbo4(513);
    check_split_k_turbo4(4097);
    check_split_k_turbo4(4097, true);
    check_split_k_turbo4(6000);
    check_split_k_turbo4(8193, true);

    // Batched attend_seqs_turbo3 fast path above 4096 keys for kTurbo3V and kTurbo4K3V.
    check_seqs(2, {4097, 8193}, {1, 1}, false);
    check_seqs(2, {4097, 8193}, {1, 1}, true);
    check_seqs(2, {6000, 4097}, {2, 1}, true);
    check_seqs_turbo4(2, {4097, 8193}, {1, 1}, false);
    check_seqs_turbo4(2, {4097, 8193}, {1, 1}, true);
    check_seqs_turbo4(2, {6000, 4097}, {2, 1}, true);

    std::printf("turbo3 overhaul contract: PASS\n");
    return 0;
}
#endif
