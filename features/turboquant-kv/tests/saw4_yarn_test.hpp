#pragma once

#include "../../yarn-rope/include/yarn_rows.hpp"
#include "../include/saw4_gpu.hpp"

#include <herd_gpu/runtime.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace herd::saw4 {
void test_rotate_rows(const float* input, int stride, const float* norm, float* output,
                      int heads, int n_rot, float theta_scale, float eps, int rows,
                      const long long* at, const strata::poly::RopeYarn& yarn, void* stream);
}

namespace saw4_yarn_test {
using namespace herd::saw4;

inline void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "SAW YaRN: %s\n", message);
        std::exit(1);
    }
}

inline void ck(hipError_t result) {
    require(result == hipSuccess, hipGetErrorString(result));
}

template <class T>
struct Device {
    T* p;
    explicit Device(size_t n) { ck(hipMalloc(&p, n * sizeof(T))); }
    ~Device() { ck(hipFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    void upload(const T* src, size_t n) {
        ck(hipMemcpy(p, src, n * sizeof(T), hipMemcpyHostToDevice));
    }
    void download(T* dst, size_t n) const {
        ck(hipMemcpy(dst, p, n * sizeof(T), hipMemcpyDeviceToHost));
    }
};

inline constexpr int max_rows = 16, q_heads = 16, kv_heads = 2;
inline constexpr int q_width = q_heads * kHeadDim, kv_width = kv_heads * kHeadDim;
inline constexpr int code_row = row_code_bytes(kv_width), scale_row = row_scale_count(kv_width);
inline constexpr int cache_rows = 3 * max_rows + 2;
inline constexpr size_t code_size = cache_rows * code_row + 2, scale_size = cache_rows * scale_row;
inline constexpr float eps = 1e-6f;

struct Fixture {
    Device<float> qg{2 * max_rows * q_width}, k{max_rows * kv_width}, v{max_rows * kv_width};
    Device<float> w{kHeadDim}, q{max_rows * q_width}, k_tmp{max_rows * kv_width};
    Device<uint8_t> kc{code_size}, vc{code_size};
    Device<uint16_t> ks{scale_size}, vs{scale_size};
    Device<RowCaches> plans{2};
    Device<long long> at{2 * max_rows};
    hipStream_t stream;
    int n_rot = 64;
    float theta = std::pow(1e7f, -2.f / 64.f);
    strata::poly::RopeYarn yarn{0.5f, 1.f, 14.f, 22.f, 1.f + 0.1f * std::log(2.f)};
    std::vector<float> qg_input = std::vector<float>(2 * max_rows * q_width);

    Fixture() {
        ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        std::vector<float> kv_input(max_rows * kv_width);
        auto fill = [](auto& floats, unsigned state) {
            for (float& x : floats) {
                state = 1664525u * state + 1013904223u;
                x = float(int(state >> 16) - 32768) / 8192.f;
            }
        };
        fill(qg_input, 42);
        qg.upload(qg_input.data(), qg_input.size());
        fill(kv_input, 111);
        k.upload(kv_input.data(), kv_input.size());
        fill(kv_input, 222);
        v.upload(kv_input.data(), kv_input.size());
        float norm[kHeadDim];
        for (int i = 0; i < kHeadDim; ++i) norm[i] = 0.6f + float(i % 23) / 11.f;
        w.upload(norm, kHeadDim);
    }
    ~Fixture() { ck(hipStreamDestroy(stream)); }

    void set_rows(int rows, int phase, bool aligned = false) {
        long long pair[2 * max_rows];
        RowCaches cache[2];
        const long long turns[4] = {0, 262143, 524287, 524286};
        for (int r = 0; r < max_rows; ++r) {
            // Every pair aliases a cache base but writes a different row. Changing
            // phases also changes both device plan pointers and destination indices.
            const int base = (r / 2) * 6;
            const int delta = phase % 2;
            const int target = 1 + (r % 2) * 2 + delta;
            pair[2 * r] = r < rows ? target : -1;
            pair[2 * r + 1] = turns[(r + phase) % 4];
            cache[0].codes[r] = kc.p + (base + delta) * code_row + !aligned;
            cache[0].scales[r] = ks.p + (base + delta) * scale_row;
            cache[1].codes[r] = vc.p + (base + delta) * code_row;
            cache[1].scales[r] = vs.p + (base + delta) * scale_row;
        }
        at.upload(pair, 2 * max_rows);
        plans.upload(cache, 2);
    }

    void reset() {
        ck(hipMemsetAsync(q.p, 0x42, max_rows * q_width * sizeof(float), stream));
        ck(hipMemsetAsync(kc.p, 0x88, code_size, stream));
        ck(hipMemsetAsync(vc.p, 0x88, code_size, stream));
        ck(hipMemsetAsync(ks.p, 0x55, scale_size * sizeof(uint16_t), stream));
        ck(hipMemsetAsync(vs.p, 0x55, scale_size * sizeof(uint16_t), stream));
    }

    void launch(int rows, bool fuse_q, bool joint_kv) {
        if (fuse_q)
            rotate_query_yarn_h128(qg.p, w.p, q.p, q_heads, n_rot, theta, eps, rows, at.p, yarn, stream);
        else
            test_rotate_rows(qg.p, 2 * kHeadDim, w.p, q.p, q_heads, n_rot, theta, eps, rows, at.p, yarn, stream);
        test_rotate_rows(k.p, kHeadDim, w.p, k_tmp.p, kv_heads, n_rot, theta, eps, rows, at.p, yarn, stream);
        if (joint_kv) {
            store_kv_rows_device(k_tmp.p, v.p, plans.p, plans.p + 1, kv_width, rows, at.p, stream);
        } else {
            store_rows_device(k_tmp.p, plans.p, kv_width, rows, at.p, stream);
            store_rows_device(v.p, plans.p + 1, kv_width, rows, at.p, stream);
        }
        if (!fuse_q) rotate_query_h128(q.p, q_width, rows, stream);
    }
};

struct Output {
    std::vector<float> q = std::vector<float>(max_rows * q_width);
    std::array<uint8_t, code_size> kc, vc;
    std::array<uint16_t, scale_size> ks, vs;

    void read(const Fixture& f) {
        ck(hipStreamSynchronize(f.stream));
        f.q.download(q.data(), q.size());
        f.kc.download(kc.data(), kc.size()); f.vc.download(vc.data(), vc.size());
        f.ks.download(ks.data(), ks.size()); f.vs.download(vs.data(), vs.size());
    }

    void compare(const Output& ref, int rows, int phase, bool poison) const {
        for (int i = 0; i < rows * q_width; ++i) {
            if (poison && std::isnan(q[i]) && std::isnan(ref.q[i])) continue;
            if (!std::isfinite(q[i]) || std::memcmp(&q[i], &ref.q[i], sizeof(float)) != 0) {
                std::fprintf(stderr, "Q mismatch rows=%d phase=%d elem=%d ref=%a got=%a\n",
                             rows, phase, i, ref.q[i], q[i]);
                std::exit(1);
            }
        }
        require(kc == ref.kc && ks == ref.ks, "packed K/scales differs from unfused YaRN and SAW4");
        require(vc == ref.vc && vs == ref.vs, "V plane changed");
        for (size_t i = rows * q_width; i < q.size(); ++i) {
            uint32_t bits;
            std::memcpy(&bits, &q[i], sizeof(bits));
            require(bits == 0x42424242u, "inactive Q row written");
        }
        if (poison) require(std::isnan(q[0]), "non-finite Q head must remain poisoned");
        std::array<bool, cache_rows> active{};
        for (int r = 0; r < rows; ++r) active[(r / 2) * 6 + 1 + (r % 2) * 2 + 2 * (phase % 2)] = true;
        require(kc.front() == 0x88u && kc.back() == 0x88u, "unaligned K plane guards");
        for (int r = 0; r < cache_rows; ++r) {
            const int c = r * code_row, s = r * scale_row;
            if (active[r]) {
                if (poison && r == 1) {
                    for (int i = 0; i < scale_row; ++i)
                        require(ks[s + i] == 0x7c00u, "poisoned K head must store +Inf sentinel");
                    for (int i = 0; i < code_row; ++i)
                        require(kc[c + 1 + i] == 0u, "poisoned K head must store zero codes");
                } else {
                    require(validate_host_plane(kc.data() + c + 1, ks.data() + s, kv_heads, 1), "written K row is invalid");
                }
                require(validate_host_plane(vc.data() + c, vs.data() + s, kv_heads, 1), "written V row is invalid");
            } else {
                for (int i = 0; i < code_row; ++i)
                    require(kc[c + 1 + i] == 0x88u && vc[c + i] == 0x88u, "untargeted cache codes changed");
                for (int i = 0; i < scale_row; ++i)
                    require(ks[s + i] == 0x5555u && vs[s + i] == 0x5555u, "untargeted cache scales changed");
            }
        }
    }
};

inline hipGraph_t capture(Fixture& f, int rows, bool fuse_q, bool joint_kv, int layers) {
    hipGraph_t graph;
    ck(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
    for (int l = 0; l < layers; ++l) f.launch(rows, fuse_q, joint_kv);
    ck(hipStreamEndCapture(f.stream, &graph));
    return graph;
}

inline void parity() {
    Fixture f;
    Output want, got;
    for (int n_rot : {64, 256}) {
        f.n_rot = n_rot;
        f.theta = std::pow(1e7f, -2.f / float(n_rot));
        for (int rows = 1; rows <= max_rows; ++rows) {
            hipGraph_t graph = capture(f, rows, true, true, 1);
            hipGraphExec_t exec;
            ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int phase = 0; phase < 4; ++phase) {
                f.set_rows(rows, phase);
                f.reset();
                f.launch(rows, false, false);
                want.read(f);
                f.reset();
                ck(hipGraphLaunch(exec, f.stream));
                got.read(f);
                got.compare(want, rows, phase, false);
            }
            ck(hipGraphExecDestroy(exec));
            ck(hipGraphDestroy(graph));
        }
    }

    std::vector<float> qg_after(f.qg_input.size());
    f.qg.download(qg_after.data(), qg_after.size());
    require(qg_after == f.qg_input, "Q input and its sigmoid gate not preserved");

    // Nonfinite K poisons both halves of each affected head through its RMS norm.
    std::vector<float> bad(kv_width, 1.f);
    bad[3] = __builtin_nanf("");
    bad[kHeadDim + 3] = __builtin_inff();
    f.k.upload(bad.data(), bad.size());
    f.qg.upload(bad.data(), bad.size());
    f.set_rows(1, 0);
    f.reset();
    f.launch(1, false, false);
    want.read(f);
    f.reset();
    f.launch(1, true, true);
    got.read(f);
    got.compare(want, 1, 0, true);
    std::printf("PASS: fused Q YaRN+SAW and joint K/V parity: R=1..16, partial/full rotation, 0..524287 turns, "
                "replay and canaries; Q/K/V bytes exact\n");
}

inline void benchmark() {
    Fixture f;
    constexpr int layers = 10, replays = 128;
    for (int rows : {4, 6, 8, 10, 12, 14, 16}) {
        f.set_rows(rows, 2, true);
        for (int fused = 1; fused <= 3; ++fused) {
            hipGraph_t graph[] = {capture(f, rows, false, false, layers),
                                  capture(f, rows, fused & 1, fused & 2, layers)};
            hipGraphExec_t exec[2];
            size_t nodes[2]{};
            for (int m = 0; m < 2; ++m) {
                ck(hipGraphGetNodes(graph[m], nullptr, &nodes[m]));
                ck(hipGraphInstantiate(&exec[m], graph[m], nullptr, nullptr, 0));
            }
            require(nodes[0] == 5 * layers && nodes[1] == (fused == 3 ? 3 : 4) * layers,
                    "unexpected 10-layer graph node count");
            for (int run = 0; run < 2; ++run) {
                std::array<double, 4> ms{};
                const int order[4] = {0, 1, 1, 0};
                for (int a = 0; a < 4; ++a) {
                    const auto e = exec[order[a]];
                    for (int i = 0; i < 16; ++i) ck(hipGraphLaunch(e, f.stream));
                    ck(hipStreamSynchronize(f.stream));
                    const auto begin = std::chrono::steady_clock::now();
                    for (int i = 0; i < replays; ++i) ck(hipGraphLaunch(e, f.stream));
                    ck(hipStreamSynchronize(f.stream));
                    ms[a] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count() / replays;
                }
                std::printf("R=%d fusion=%s run=%d nodes=%zu->%zu ABBA(ms)=%.6f %.6f %.6f %.6f saved=%.6f\n",
                            rows, fused == 3 ? "Q+jointKV" : fused == 1 ? "Q" : "jointKV", run + 1, nodes[0], nodes[1],
                            ms[0], ms[1], ms[2], ms[3], 0.5 * (ms[0] + ms[3] - ms[1] - ms[2]));
            }
            for (int m = 0; m < 2; ++m) {
                ck(hipGraphExecDestroy(exec[m]));
                ck(hipGraphDestroy(graph[m]));
            }
        }
    }
}
} // namespace saw4_yarn_test
