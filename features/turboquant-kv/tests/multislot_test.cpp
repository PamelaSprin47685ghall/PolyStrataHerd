#include "attention_gpu.hpp"
#include "hachi_gpu.hpp"
#include "vmm_kv_plane.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#ifdef K050_SEAL_BASELINE
namespace herd::hachi {
void seal_cohort(const SealSlot*, size_t, int, int, turbo3::KvCodec, const Config&, void*, int,
                 float, SealRetire, void*);
}
#endif

namespace {
using namespace herd;
constexpr auto codec = turbo3::KvCodec::kSaw4K4V;
constexpr int heads = 16, kv_heads = 2, dim = 256, qcells = heads * dim;
constexpr int cap = 524288, layers = 10, max_slots = 8, seal_end = 16384;
constexpr float scale = 0.0625f;
constexpr size_t mib = 1u << 20;

void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}
void check(hipError_t err, const char* message) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "FAIL: %s: %s\n", message, hipGetErrorString(err));
        std::exit(1);
    }
}
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(hipMalloc(&p, n * sizeof(T)), "allocate device buffer"); }
    ~Device() { (void)hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

struct Cache {
    vmm::VmmKvPlane k, v;
    Device<uint16_t> ks, vs;
    hachi::LayerState bank;
    int rows;
    Cache(int n, int salt, hipStream_t stream) : ks(size_t(n + 4) * 4), vs(size_t(n + 4) * 4), rows(n) {
        require(k.reserve(cap, 256) && v.reserve(cap, 256), "reserve independent K/V");
        vmm::VmmKvPlane* planes[]{&k, &v};
        require(vmm::VmmKvPlane::ensure_mapped(planes, 2, 0, size_t(n) + 2, stream), "map prefix and matched tail");
        // Repeated low-rank histories, distinct across slots and layers. EB's
        // sharp key-norm distribution makes it possible to measure a lossy seal.
        std::vector<uint8_t> codes(size_t(n + 4) * 256);
        std::vector<uint16_t> scales(size_t(n + 4) * 4);
        for (int plane = 0; plane < 2; ++plane) {
            for (int d = 0; d < 256; ++d) {
                const unsigned x = unsigned((d % 31) + salt * 17 + plane * 67) * 0x9e3779b9u;
                const int a = int((x ^ (x >> 19)) % 15) - 7;
                const int b = int((x ^ (x >> 13)) % 15) - 7;
                codes[d] = uint8_t((a & 15) | ((b & 15) << 4));
            }
            for (int r = 0; r < n + 4; ++r) {
                if (r) std::memcpy(codes.data() + size_t(r) * 256, codes.data(), 256);
                const uint16_t amp = plane == 0 ? (r % 31 ? 0x2400 : 0x2800) : uint16_t(0x3000 + (r % 7) * 8);
                for (int d = 0; d < 4; ++d) scales[size_t(r) * 4 + d] = amp;
            }
            check(hipMemcpyAsync(plane ? v.data() : k.data(), codes.data(), codes.size(),
                                 hipMemcpyHostToDevice, stream), "write code planes");
            check(hipMemcpyAsync(plane ? vs.p : ks.p, scales.data(), scales.size() * sizeof(uint16_t),
                                 hipMemcpyHostToDevice, stream), "write scales");
            check(hipStreamSynchronize(stream), "write complete");
        }
    }
    turbo3::Turbo3SeqsRow describe(const float* q, float* out, const long long* at,
                                   int tokens, int room, float* scratch, int stride) const {
        turbo3::Turbo3SeqsRow row{};
        row.q = q; row.out = out;
        row.k_codes = static_cast<const int8_t*>(k.data()); row.k_scales = ks.p;
        row.v_blocks = static_cast<const uint8_t*>(v.data()); row.v_scales = vs.p;
        row.at = at; row.keys = room; row.tokens = tokens;
        row.score = scratch; row.score_stride = stride; row.codec = codec;
        return row;
    }
    hachi::SealInput seal_input(const float* obs_q) {
        return {&bank, static_cast<const int8_t*>(k.data()), ks.p, static_cast<const uint8_t*>(v.data()),
                vs.p, hachi::RoPEParams::from_freq_base(64, 10000.f), obs_q, 2, rows - 2};
    }
};

void skinny(turbo3::Turbo3SeqsRow row, int t, hipStream_t stream, float* out) {
    const int room = row.room(t);
    turbo3::attend_split_k_decode(row.q + t * qcells, row.k_codes, row.k_scales, row.v_blocks,
        out, dim, heads, kv_heads, 0, 1, false, scale, stream, false, row.score, 0,
        row.score_stride, row.at + t, room, false, row.v_scales, codec);
}

std::vector<float> fetch(const float* p, size_t n, hipStream_t stream) {
    std::vector<float> x(n);
    check(hipStreamSynchronize(stream), "fetch synchronize");
    check(hipMemcpy(x.data(), p, n * sizeof(float), hipMemcpyDeviceToHost), "read attention");
    return x;
}
void exact(const std::vector<float>& want, const std::vector<float>& got, const char* message) {
    require(want.size() == got.size(), "output size");
    for (size_t j = 0; j < want.size(); ++j) {
        if (!std::isfinite(got[j]) || std::memcmp(&want[j], &got[j], sizeof(float))) {
            std::fprintf(stderr, "%s at float %zu: %.9g != %.9g\n", message, j, want[j], got[j]);
            std::exit(1);
        }
    }
}

float close(const std::vector<float>& want, const std::vector<float>& got, const char* message) {
    require(want.size() == got.size(), "output size");
    float worst = 0.f;
    for (size_t j = 0; j < want.size(); ++j) {
        const float err = std::abs(want[j] - got[j]);
        if (!std::isfinite(err) || err > 1e-4f) {
            std::fprintf(stderr, "%s at float %zu: %.9g != %.9g\n", message, j, want[j], got[j]);
            std::exit(1);
        }
        worst = std::max(worst, err);
    }
    return worst;
}

template<class F> hipGraphExec_t capture(hipStream_t s, const F& run) {
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    check(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal), "begin capture");
    run();
    check(hipStreamEndCapture(s, &graph), "end capture");
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate capture");
    check(hipGraphDestroy(graph), "destroy graph");
    return exec;
}

template<class F> double time_graph(hipStream_t s, const F& run) {
    const auto exec = capture(s, [&] { for (int il = 0; il < layers; ++il) run(il); });
    for (int i = 0; i < 3; ++i) check(hipGraphLaunch(exec, s), "warm graph");
    hipEvent_t begin{}, end{};
    check(hipEventCreate(&begin), "create timing begin");
    check(hipEventCreate(&end), "create timing end");
    std::array<float, 5> times{};
    for (auto& ms : times) {
        constexpr int rounds = 10;
        check(hipEventRecord(begin, s), "record timing begin");
        for (int i = 0; i < rounds; ++i) check(hipGraphLaunch(exec, s), "timed graph");
        check(hipEventRecord(end, s), "record timing end");
        check(hipEventSynchronize(end), "timed graph complete");
        check(hipEventElapsedTime(&ms, begin, end), "elapsed graph time");
        ms /= rounds;
    }
    check(hipEventDestroy(begin), "destroy begin event"); check(hipEventDestroy(end), "destroy end event");
    check(hipGraphExecDestroy(exec), "destroy timed graph exec");
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

struct Fixture {
    hipStream_t stream;
    Device<float> q{2 * max_slots * qcells}, out{2 * max_slots * qcells}, ref{2 * max_slots * qcells};
    Device<float> scratch{16 * mib}, extra{2 * 256 * 258};
    Device<long long> at{4 * max_slots};
    std::array<std::array<std::unique_ptr<Cache>, max_slots>, layers> caches;
    Fixture(int n, int slots, int layer_count, hipStream_t s) : stream(s) {
        std::vector<float> hq(2 * max_slots * qcells);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.01f * float(int((i * 193u ^ i / 77u) % 491) - 245);
        check(hipMemcpy(q.p, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice), "upload queries");
        for (int il = 0; il < layer_count; ++il)
            for (int j = 0; j < slots; ++j) caches[il][j] = std::make_unique<Cache>(n, j + il * 9, s);
    }
    turbo3::Turbo3Seqs plan(int n, int slots, int paired, int layer, bool boundary = false) {
        turbo3::Turbo3Seqs seqs{};
        seqs.n = slots;
        long long pos[2 * max_slots]{};
        auto* records = scratch.p;
        int offset = 0;
        for (int j = 0; j < slots; ++j) {
            const int m = j < paired ? 2 : 1;
            const int end = n - (boundary ? j % 3 : 1);
            pos[2 * j] = end - 1;
            pos[2 * j + 1] = end;
            const int room = n, second = boundary && end == n ? n * 2 : n;
#ifdef K034_STAGE1
            const int stride = m * std::max(turbo3::split_record_floats(room), room <= 4096 ? 2 * room + 8 * 258 : 0);
#else
            const int stride = m * turbo3::saw_record_floats(second);
#endif
            auto row = caches[layer][j]->describe(q.p + offset, out.p + offset, at.p + 2 * j,
                                                   m, room, records, stride);
            row.second_room = m == 2 ? second : 0;
#ifndef K034_STAGE1
            const size_t remaining = scratch.p + 16 * mib - records;
            if (size_t(heads) * stride > remaining) {
                row.tail_heads = heads - int(remaining / stride);
                row.score_tail = extra.p;
                require(size_t(row.tail_heads) * stride <= 2 * 256 * 258, "extra split records fit");
            }
#endif
            seqs.row[j] = row;
            offset += m * qcells;
            records += size_t(heads - row.tail_heads) * stride;
        }
        check(hipMemcpy(at.p, pos, sizeof(pos), hipMemcpyHostToDevice), "upload slot frontiers");
        return seqs;
    }
};

#ifndef K034_STAGE1
template<class Replay>
void check_future_isolation(Fixture& f, const Cache& cache, int key, size_t count,
                            int first_affected, int end_affected, const std::vector<float>& before,
                            Replay replay) {
    uint16_t original[4], changed[]{0x5c00, 0x5c00, 0x5c00, 0x5c00};
    auto* scales = cache.vs.p + 4 * key;
    check(hipMemcpy(original, scales, sizeof(original), hipMemcpyDeviceToHost), "read future V scales");
    check(hipMemcpyAsync(scales, changed, sizeof(changed), hipMemcpyHostToDevice, f.stream), "replace future V scales");
    replay();
    const auto after = fetch(f.out.p, count, f.stream);
    float affected = 0.f;
    for (size_t i = 0; i < count; ++i) {
        require(std::isfinite(after[i]), "finite output with modified future V");
        if (i / qcells < size_t(first_affected) || i / qcells >= size_t(end_affected))
            require(before[i] == after[i], "future V must not affect earlier queries or other slots");
        else affected = std::max(affected, std::abs(before[i] - after[i]));
    }
    require(affected > 1e-4f, "visible queries must respond to modified V");
    check(hipMemcpy(scales, original, sizeof(original), hipMemcpyHostToDevice), "restore original V scales");
}

void dense_causal_chains(Fixture& f, int n) {
    Device<turbo3::Turbo3SeqsRow> device(16);
    Device<float> stripes(size_t(16) * heads * turbo3::saw_record_floats(2 * n));
    std::array<hipGraphExec_t, max_slots> graphs{};
    float worst = 0.f;
    for (int c : {1, 4, 6, 8}) for (int rows = c; rows <= std::min(16, 4 * c); ++rows) {
        turbo3::Turbo3Seqs seqs{};
        int offset = 0;
        auto* score = stripes.p;
        std::array<long long, 4 * max_slots> positions{};
        std::array<int, max_slots> widths{};
        std::fill_n(widths.begin(), c, 1);
        for (int draft = 0; draft < rows - c; ++draft) ++widths[(draft / 3 + rows) % c];
        constexpr int delta[]{0, 1, 2, 4};
        for (int j = 0; j < c; ++j) {
            const int m = widths[j];
            for (int t = 0; t < m; ++t) {
                const int room = t >= j % 3 + 1 ? 2 * n : n;
                const int stride = turbo3::saw_record_floats(room);
                seqs.row[seqs.n++] = f.caches[0][j]->describe(f.q.p + offset * qcells, f.out.p + offset * qcells,
                    f.at.p + 4 * j + t, 1, room, score, stride);
                positions[4 * j + t] = n - 3 - j % 2 + delta[t];
                ++offset;
                score += size_t(heads) * stride;
            }
        }
        check(hipMemcpy(f.at.p, positions.data(), sizeof(positions), hipMemcpyHostToDevice), "upload per-row SAW positions");
        const auto count = size_t(rows) * qcells;
        if (!graphs[c - 1]) graphs[c - 1] = capture(f.stream, [&] {
            turbo3::attend_saw4_device(device.p, std::min(16, 4 * c), 1, turbo3::saw_split_count(2 * n), kv_heads, scale, f.stream);
        });
        std::reverse(seqs.row, seqs.row + rows);
        check(hipMemcpyAsync(device.p, seqs.row, std::min(16, 4 * c) * sizeof(seqs.row[0]), hipMemcpyHostToDevice, f.stream),
              "upload new SAW widths and slot order");
        check(hipMemsetAsync(f.out.p, 0, count * sizeof(float), f.stream), "clear dense causal output");
        check(hipGraphLaunch(graphs[c - 1], f.stream), "replay new SAW widths and slot order");
        const auto got = fetch(f.out.p, count, f.stream);
        if (c == 4 && rows == 7) {
            const int j = rows % c;
            check_future_isolation(f, *f.caches[0][j], int(positions[4 * j + 1]), count, j + 1, j + 4, got, [&] {
                check(hipGraphLaunch(graphs[c - 1], f.stream), "replay modified SAW future");
            });
        }
        for (int j = 0; j < rows; ++j) {
            const auto& row = seqs.row[j];
            for (int t = 0; t < row.tokens; ++t) {
                const int room = row.room(t);
                turbo3::attend_split_k_decode(row.q + t * qcells, row.k_codes, row.k_scales, row.v_blocks,
                    f.ref.p + (row.out - f.out.p) + t * qcells, dim, heads, kv_heads,
                    positions[row.at - f.at.p + t], 1, false, scale, f.stream, false, f.scratch.p,
                    0, turbo3::saw_record_floats(room), nullptr, room, false, row.v_scales, codec);
            }
        }
        worst = std::max(worst, close(fetch(f.ref.p, count, f.stream), got, "SAW cohort vs independent causal rows"));
    }
    for (auto g : graphs) if (g) check(hipGraphExecDestroy(g), "destroy SAW causal graph");
    std::printf("PASS: SAW C=1,4,6,8, all feasible R<=16, changed-width replay max_abs=%.9g\n", worst);
}

void dense_descriptor_replay(Fixture& f, int n) {
    Device<turbo3::Turbo3SeqsRow> device(max_slots);
    const int splits = turbo3::saw_split_count(n);
    const auto graph = capture(f.stream, [&] {
        turbo3::attend_saw4_device(device.p, max_slots, 2, splits, kv_heads, scale, f.stream);
    });
    const size_t count = (max_slots + 2) * qcells;
    for (int rotate : {0, 3, 5}) {
        auto plan = f.plan(n, max_slots, 2, 0);
        std::rotate(plan.row, plan.row + rotate, plan.row + max_slots);
        turbo3::attend_seqs_turbo3(plan, dim, heads, kv_heads, scale, f.stream);
        const auto expected = fetch(f.out.p, count, f.stream);
        check(hipMemsetAsync(f.out.p, 0, count * sizeof(float), f.stream), "clear dense descriptor output");
        check(hipMemcpyAsync(device.p, plan.row, max_slots * sizeof(plan.row[0]), hipMemcpyHostToDevice, f.stream),
              "change dense descriptor rows");
        check(hipGraphLaunch(graph, f.stream), "replay new dense rows");
        exact(expected, fetch(f.out.p, count, f.stream), "dense descriptor replay vs by-value rows");
    }
    check(hipGraphExecDestroy(graph), "destroy dense descriptor graph");
}
#endif

void dense_check_and_bench(Fixture& f, int n, int slots, int paired, bool bench) {
    std::array<turbo3::Turbo3Seqs, layers> plans{};
    const int nl = bench ? layers : 1;
    for (int l = 0; l < nl; ++l) plans[l] = f.plan(n, slots, paired, l, !bench);
    const auto run = [&](int l) { turbo3::attend_seqs_turbo3(plans[l], dim, heads, kv_heads, scale, f.stream); };
    const size_t count = size_t(slots + paired) * qcells;
#ifndef K034_STAGE1
    run(0);
    const auto actual = fetch(f.out.p, count, f.stream);
    for (int j = 0; j < slots; ++j) {
        auto row = plans[0].row[j];
        const auto offset = row.out - f.out.p;
        row.score = f.scratch.p; // serial reference does not use supplemental head records
        for (int t = 0; t < row.tokens; ++t) skinny(row, t, f.stream, f.ref.p + offset + t * qcells);
    }
    exact(fetch(f.ref.p, count, f.stream), actual, "SAW cohort vs independent skinny rows");
    const auto graph = capture(f.stream, [&] { run(0); });
    check(hipGraphLaunch(graph, f.stream), "replay SAW cohort");
    exact(actual, fetch(f.out.p, count, f.stream), "SAW eager vs captured");
    check(hipGraphExecDestroy(graph), "destroy SAW graph");
#endif
    if (bench) std::printf("SAW n=%d C=%d p=%d ms/C=%.4f\n", n, slots, paired, time_graph(f.stream, run));
}

#ifndef K034_STAGE1
void compact_check_and_bench(Fixture& f, int slots, int paired, bool bench) {
    std::array<std::array<hachi::DecodeSlot, max_slots>, layers> plans{};
    const int nl = bench ? layers : 1;
    for (int il = 0; il < nl; ++il) {
        auto plan = f.plan(seal_end, slots, paired, il);
        for (int j = 0; j < slots; ++j) {
            auto& row = plan.row[j];
            row.keys = row.second_room = 2 * seal_end;
            plans[il][j] = {&f.caches[il][j]->bank, row};
        }
    }
    long long pos[2 * max_slots];
    for (int j = 0; j < max_slots; ++j) { pos[2 * j] = seal_end; pos[2 * j + 1] = seal_end + 1; }
    check(hipMemcpy(f.at.p, pos, sizeof(pos), hipMemcpyHostToDevice), "commit post-seal frontiers");
    const auto run = [&](int il) {
        require(hachi::decode_slots(plans[il].data(), slots, f.scratch.p, 16 * mib, scale, f.stream), "batch compact decode");
    };
    const size_t count = size_t(slots + paired) * qcells;
    run(0);
    const auto got = fetch(f.out.p, count, f.stream);
    for (int j = 0; j < slots; ++j) {
        const auto& p = plans[0][j];
        const auto& r = p.rows;
        for (int t = 0; t < r.tokens; ++t)
            require(hachi::decode_layer(*p.seal, r.q + t * qcells, r.k_codes, r.k_scales, r.v_blocks, r.v_scales,
                        f.ref.p + (r.out - f.out.p) + t * qcells, dim, heads, kv_heads, 0, 1, false,
                        scale, r.at + t, r.keys, codec, f.stream), "independent compact query");
    }
    close(fetch(f.ref.p, count, f.stream), got, "Hachi cohort vs independent skinny rows");
    const auto graph = capture(f.stream, [&] { run(0); });
    check(hipGraphLaunch(graph, f.stream), "replay Hachi cohort");
    exact(got, fetch(f.out.p, count, f.stream), "Hachi eager vs captured");
    check(hipGraphExecDestroy(graph), "destroy Hachi graph");
    if (slots == max_slots && paired == max_slots) {
        Device<hachi::SkinnyCohort> device(1);
        hachi::SkinnyCohort plan{};
        hachi::SkinnyLaunch shape;
        int queries;
        require(hachi::plan_decode_slots(plans[0].data(), slots, f.scratch.p, 16 * mib, f.stream,
                                        plan, shape, queries), "build descriptor for compact banks");
        const auto reusable = capture(f.stream, [&] {
            hachi::decode_slots_device(device.p, queries, shape, scale, f.stream);
        });
        for (int rotate : {0, 1, 7}) {
            std::rotate(plan.row, plan.row + rotate, plan.row + queries);
            check(hipMemsetAsync(f.out.p, 0, count * sizeof(float), f.stream), "clear compact descriptor output");
            check(hipMemcpyAsync(device.p, &plan, sizeof(plan), hipMemcpyHostToDevice, f.stream), "change compact descriptor rows");
            check(hipGraphLaunch(reusable, f.stream), "replay changed compact banks");
            exact(got, fetch(f.out.p, count, f.stream), "compact descriptor replay vs by-value banks");
        }
        check(hipGraphExecDestroy(reusable), "destroy compact descriptor graph");
    }
    if (bench) {
        std::printf("Hachi n=%d C=%d p=%d ms/C=%.4f\n", seal_end, slots, paired, time_graph(f.stream, run));
        run(0); // Keep the output on the same layer as the dense quality reference.
    }
}

// Fixed output projection over attention results. This is a standalone
// teacher-forced fixture, not a substitute for model vocabulary logits.
void check_teacher_forced(const std::vector<float>& dense, const std::vector<float>& compact) {
    constexpr int vocab = 53;
    int same = 0, rows = int(dense.size() / qcells);
    double mean = 0., worst = 0.;
    const auto logits = [](const float* row) {
        std::array<double, vocab> l{};
        for (int v = 0; v < vocab; ++v)
            for (int d = 0; d < qcells; ++d) {
                const unsigned x = unsigned(v * 1213 + d * 5279) * 0x9e3779b9u;
                l[v] += double(row[d]) * (int((x ^ (x >> 17)) % 127) - 63) / 512.;
            }
        return l;
    };
    for (int r = 0; r < rows; ++r) {
        const auto a = logits(dense.data() + r * qcells), b = logits(compact.data() + r * qcells);
        const auto ai = std::max_element(a.begin(), a.end()), bi = std::max_element(b.begin(), b.end());
        same += ai - a.begin() == bi - b.begin();
        double sa = 0., sb = 0.;
        for (int v = 0; v < vocab; ++v) {
            require(std::isfinite(a[v]) && std::isfinite(b[v]), "finite teacher-forced logits");
            sa += std::exp(a[v] - *ai);
            sb += std::exp(b[v] - *bi);
        }
        double kl = 0.;
        const double norm_delta = *bi - *ai + std::log(sb / sa);
        for (int v = 0; v < vocab; ++v)
            kl += (a[v] - b[v] + norm_delta) * std::exp(a[v] - *ai) / sa;
        mean += kl / rows;
        worst = std::max(worst, kl);
    }
    std::printf("teacher-forced projected C=8 p=8: top1=%d/%d meanKL=%.6g maxKL=%.6g\n",
                same, rows, mean, worst);
    require(same * 100 >= 95 * rows && mean <= 0.01 && worst <= 0.10, "teacher-forced stability");
}

void check_compact_lifecycle(Fixture& f) {
    auto& src = *f.caches[0][0];
    auto& dst = *f.caches[0][1];
    constexpr int accepted = seal_end + 1;
    auto a = src.describe(f.q.p, f.ref.p, f.at.p, 1, seal_end * 2, nullptr, 0);
    auto b = dst.describe(f.q.p, f.out.p, f.at.p, 1, seal_end * 2, nullptr, 0);
    require(dst.k.copy_mapped_from(src.k, accepted, f.stream) &&
            dst.v.copy_mapped_from(src.v, accepted, f.stream), "copy compact slot topology");
    for (auto [to, from] : {std::pair{dst.ks.p, src.ks.p}, std::pair{dst.vs.p, src.vs.p}})
        check(hipMemcpyAsync(to, from, size_t(accepted) * 4 * sizeof(uint16_t),
                            hipMemcpyDeviceToDevice, f.stream), "copy compact live scales");
    require(!dst.k.is_range_mapped(0, seal_end) && !dst.v.is_range_mapped(0, seal_end),
            "copied slot must not remap punched history");
    const long long live_pos = accepted - 1;
    check(hipMemcpyAsync(f.at.p, &live_pos, sizeof(live_pos), hipMemcpyHostToDevice, f.stream), "copy frontier");
    const hachi::DecodeSlot source{&src.bank, a};
    const hachi::DecodeSlot inherited{&src.bank, b};
    require(hachi::decode_slots(&source, 1, f.scratch.p, 16 * mib, scale, f.stream), "source compact decode");
    require(hachi::decode_slots(&inherited, 1, f.scratch.p, 16 * mib, scale, f.stream), "copied compact decode");
    const auto want = fetch(f.ref.p, qcells, f.stream);
    exact(want, fetch(f.out.p, qcells, f.stream), "copied compact history and accepted tail");

    // Cancel/replace the destination, remap only the new request's head,
    // and prove that the copied tail and its backing pages are not reused.
    require(dst.k.copy_mapped_from(src.k, 0, f.stream) && dst.v.copy_mapped_from(src.v, 0, f.stream), "cancel slot");
    vmm::VmmKvPlane* planes[]{&dst.k, &dst.v};
    require(vmm::VmmKvPlane::ensure_mapped(planes, 2, 0, 4096, f.stream), "premap replacement head");
    require(dst.k.is_range_mapped(0, 4096) && dst.v.is_range_mapped(0, 4096) &&
            !dst.k.is_range_mapped(seal_end, accepted) && !dst.v.is_range_mapped(seal_end, accepted),
            "fresh slot has only the replacement head mapped");
    require(hachi::decode_slots(&source, 1, f.scratch.p, 16 * mib, scale, f.stream), "source survives reuse");
    exact(want, fetch(f.ref.p, qcells, f.stream), "reused slot cannot invalidate source");
    std::puts("PASS: copied compact prefix, accepted tail, cancel/remap and source isolation");
}

#ifndef K050_SEAL_BASELINE
constexpr int bench_context = 65536;

template<class F> void bench_widths(F run) {
    for (int c : {4, 6, 8}) for (int r = c; r <= 16; ++r) {
        std::array<int, max_slots> widths{};
        std::fill_n(widths.begin(), c, 1);
        for (int draft = 0; draft < r - c; ++draft) ++widths[draft / 3];
        run(widths, c, r);
    }
}

void bench_dense(Fixture& f, int context) {
    const int room = 2 * context;
    const int stride = turbo3::saw_record_floats(room);
    const int splits = turbo3::saw_split_count(room);
    Device<turbo3::Turbo3SeqsRow> dev(layers * max_slots);
    Device<float> records(size_t(16) * heads * stride);
    long long pos[2 * max_slots]{};
    for (int j = 0; j < max_slots; ++j) pos[2 * j] = context - 4 + j % 3;
    check(hipMemcpy(f.at.p, pos, sizeof(pos), hipMemcpyHostToDevice), "benchmark frontiers");
    bench_widths([&](const auto& widths, int c, int r) {
        std::array<std::array<turbo3::Turbo3SeqsRow, max_slots>, layers> plan{};
        for (int il = 0; il < layers; ++il) {
            auto* scratch = records.p;
            int offset = 0;
            for (int j = 0; j < c; ++j) {
                const int m = widths[j], cells = m * stride;
                auto& row = plan[il][j];
                row = f.caches[il][j]->describe(f.q.p + offset, f.out.p + offset, f.at.p + 2 * j,
                                                 m, room, scratch, cells);
                scratch += heads * cells;
                offset += m * qcells;
            }
        }
        check(hipMemcpy(dev.p, plan.data(), sizeof(plan), hipMemcpyHostToDevice), "upload SAW benchmark descriptors");
        const auto run = [&](int il) {
            turbo3::attend_saw4_device(dev.p + il * max_slots, c, std::min(4, r - c + 1), splits, kv_heads, scale, f.stream);
        };
        std::printf("%dK SAW C=%d R=%d 10-layer ms=%.6f\n", context / 1024, c, r, time_graph(f.stream, run));
    });
}

void paired_scan(Fixture& f, const char* mode) {
    const bool parity = std::strcmp(mode, "pair-check") == 0;
    const bool bench64 = std::strcmp(mode, "pair-64k") == 0;
    if (bench64 || std::strcmp(mode, "pair-bench") == 0) bench_dense(f, bench64 ? bench_context : seal_end);
    std::array<std::array<hachi::SealInput, layers>, max_slots> inputs;
    std::array<hachi::SealSlot, max_slots> slots;
    const int nl = parity ? 1 : layers;
    for (int j = 0; j < max_slots; ++j) {
        for (int il = 0; il < nl; ++il) {
            auto& in = inputs[j][il] = f.caches[il][j]->seal_input(f.q.p + j * 2 * qcells);
            in.obs_count = 0;
        }
        slots[j] = {inputs[j].data(), size_t(nl), seal_end};
    }
    hachi::Config cfg;
    cfg.eb_keep_ratio = 0.5f;
    const auto retire = [](void* data, size_t j, size_t) {
        auto& f = *static_cast<Fixture*>(data);
        for (auto& layer : f.caches) if (auto& c = layer[j]) {
            require(hachi::can_safely_punch(c->bank, kv_heads), "pair fixture sealed");
            require(c->k.punch_hole(0, seal_end, f.stream, true, true) +
                    c->v.punch_hole(0, seal_end, f.stream, true, true) == 8 * mib, "pair fixture punched");
        }
    };
    hachi::seal_cohort(slots.data(), slots.size(), dim, kv_heads, codec, cfg, f.stream, heads, scale, retire, &f);
    vmm::settle_mappings(0);
    std::array<hachi::SkinnyCohort, layers> plans{};
    std::array<hachi::SkinnyLaunch, layers> shapes{};
    Device<hachi::SkinnyCohort> dev(nl);
    int active_slots = 0, active_queries = 0;
    const auto setup = [&](const std::array<int, 8>& widths) {
        const int count = int(std::count_if(widths.begin(), widths.end(), [](int m) { return m != 0; }));
        active_slots = count;
        for (int il = 0; il < nl; ++il) {
            std::array<hachi::DecodeSlot, max_slots> source;
            int offset = 0;
            for (int j = 0; j < count; ++j) {
                auto& cache = *f.caches[il][j];
                auto row = cache.describe(f.q.p + offset, f.out.p + offset, f.at.p + (parity ? 4 : 2) * j,
                                          widths[j], bench64 ? 2 * bench_context : seal_end + 1, nullptr, 0);
                row.at_stride = parity ? 1 : 0;
                row.second_room = bench64 ? 0 : 2 * seal_end;
                row.room_change = j % widths[j] + 1;
                source[j] = {&cache.bank, row};
                offset += widths[j] * qcells;
            }
            // Production at[] is [position, rope position] per row. The
            // anchor and bonus share an anchor position plus distinct deltas.
            long long positions[2 * max_slots]{};
            for (int j = 0; j < max_slots; ++j)
                positions[2 * j] = bench64 ? bench_context - 4 + j % 3 : seal_end;
            check(hipMemcpy(f.at.p, positions, sizeof(positions), hipMemcpyHostToDevice), "pair frontiers");
            plans[il] = {};
            require(hachi::plan_decode_slots(source.data(), count, f.scratch.p, 16 * mib, f.stream,
                                            plans[il], shapes[il], active_queries), "pair plans");
        }
    };
    const auto upload = [&] {
        check(hipMemcpyAsync(dev.p, plans.data(), nl * sizeof(plans[0]), hipMemcpyHostToDevice, f.stream), "upload pair plans");
    };
    const auto run = [&](int il) {
        const int rows = parity ? std::min(16, 4 * active_slots) : active_queries;
        hachi::decode_slots_device(dev.p + il, rows, shapes[il], scale, f.stream);
    };
    if (parity) {
        float max_diff = 0.f;
        constexpr int delta[]{0, 2, 3, 5};
        for (int c : {1, 4, 6, 8}) {
            active_slots = c;
            const auto graph = [&] {
                std::array<int, max_slots> ones{};
                std::fill_n(ones.begin(), c, 1);
                setup(ones);
                return capture(f.stream, [&] { run(0); });
            }();
            for (int rows = c; rows <= std::min(16, 4 * c); ++rows) {
                std::array<int, max_slots> widths{};
                std::fill_n(widths.begin(), c, 1);
                for (int draft = 0; draft < rows - c; ++draft) ++widths[(draft / 3 + rows) % c];
                setup(widths);
                const size_t count = size_t(rows) * qcells;
                for (int frontier : {seal_end - 2, seal_end / 2 - 1, 63}) {
                    long long positions[4 * max_slots]{};
                    for (int j = 0; j < c; ++j)
                        for (int t = 0; t < widths[j]; ++t) positions[4 * j + t] = frontier - j % 3 + delta[t];
                    check(hipMemcpyAsync(f.at.p, positions, sizeof(positions), hipMemcpyHostToDevice, f.stream),
                          "set independent live or clipped frontiers");
                    for (int i = 0; i < rows; ++i) {
                        const auto& p = plans[0].row[i];
                        const auto j = (p.at - f.at.p) / 4;
                        require(hachi::decode_layer(f.caches[0][j]->bank, p.query,
                                p.live.k, p.live.ks, p.live.v, p.live.vs, p.output,
                                dim, heads, kv_heads, positions[p.at - f.at.p], 1, false,
                                scale, nullptr, p.room, codec, f.stream), "independent causal query");
                    }
                    const auto baseline = fetch(f.out.p, count, f.stream);
                    std::rotate(plans[0].row, plans[0].row + 1, plans[0].row + rows);
                    upload();
                    check(hipMemsetAsync(f.out.p, 0, count * sizeof(float), f.stream), "clear paired output");
                    check(hipGraphLaunch(graph, f.stream), "replay new Hachi widths and slot order");
                    const auto got = fetch(f.out.p, count, f.stream);
                    max_diff = std::max(max_diff, close(baseline, got, "grouped Hachi vs independent causal rows"));
                    if (c == 4 && rows == 7 && frontier == seal_end - 2) {
                        const int j = rows % c;
                        const int key = seal_end;
                        check_future_isolation(f, *f.caches[0][j], key, count, j + 1, j + 4, got, [&] {
                            check(hipGraphLaunch(graph, f.stream), "replay modified Hachi future");
                        });
                    }
                }
            }
            check(hipGraphExecDestroy(graph), "destroy paired graph");
        }
        std::printf("PASS: Hachi C=1,4,6,8, all feasible R<=16, changed-width replay max_abs=%.9g\n", max_diff);
    } else if (bench64) {
        bench_widths([&](const auto& widths, int c, int r) {
            setup(widths);
            upload();
            std::printf("64K Hachi C=%d R=%d 10-layer ms=%.6f\n", c, r, time_graph(f.stream, run));
        });
    } else {
        setup({2, 2, 2, 2, 2, 2, 2, 2});
        upload();
        if (std::strcmp(mode, "pair-bench") == 0) {
            std::printf("mixed 16K C=8 R=16 ten layers ms=%.6f\n", time_graph(f.stream, run));
        } else {
            for (int il = 0; il < nl; ++il) run(il);
            check(hipStreamSynchronize(f.stream), "profiled scan complete");
        }
    }
}

#endif

void seal_bench(Fixture& f, bool auto_route) {
    std::array<std::array<hachi::SealInput, layers>, max_slots> inputs;
    std::array<hachi::SealSlot, max_slots> slots;
    Device<float> obs(16 * max_slots * qcells);
    for (int j = 0; j < max_slots; ++j) {
        float* queries = obs.p + j * 16 * qcells;
        for (int i = 0; i < 8; ++i)
            check(hipMemcpyAsync(queries + i * 2 * qcells, f.q.p + j * 2 * qcells, 2 * qcells * sizeof(float),
                                 hipMemcpyDeviceToDevice, f.stream), "observation fixture");
        for (int il = 0; il < layers; ++il) {
            auto& in = inputs[j][il] = f.caches[il][j]->seal_input(queries);
            in.obs_count = 16;
            in.obs_start = seal_end - 16;
        }
        slots[j] = {inputs[j].data(), layers, seal_end};
    }
    struct Report { Fixture& f; size_t gross = 0, banks = 0, free_before = 0, min_free = SIZE_MAX; } report{f};
    const auto retire = [](void* data, size_t j, size_t bytes) {
        auto& r = *static_cast<Report*>(data);
        size_t free_now, total;
        check(hipMemGetInfo(&free_now, &total), "sample before retiring dense code banks");
        r.min_free = std::min(r.min_free, free_now);
        r.banks += bytes;
        for (auto& layer : r.f.caches) {
            auto& c = *layer[j];
            require(hachi::can_safely_punch(c.bank, kv_heads), "bench fixture sealed");
            const size_t freed = c.k.punch_hole(0, seal_end, r.f.stream, true, true) +
                                 c.v.punch_hole(0, seal_end, r.f.stream, true, true);
            require(freed == 8 * mib, "bench fixture punched");
            r.gross += freed;
        }
        if (j == 3 || j == 5 || j == 7) {
            size_t free_now, total;
            check(hipMemGetInfo(&free_now, &total), "sample physical reclaim");
            std::printf("seal C=%zu driver-free delta=%+.3f MiB (includes live seal scratch)\n",
                        j + 1, (double(free_now) - r.free_before) / mib);
            const size_t ws = r.f.caches[0][j]->bank.decode_workspace_bytes();
            const double net = (double(r.gross) - r.banks - ws - (j == 7 ? 2 * 256 * 258 * sizeof(float) : 0)) / mib;
            std::printf("seal C=%zu released=%zu slab_total=%zu net=%.3f MiB\n", j + 1, r.gross, r.banks, net);
            require(net >= (j == 3 ? 65 : j == 5 ? 95 : 125), "seal bench net reclaim");
        }
    };
    hachi::Config cfg;
    cfg.auto_route = auto_route;
    cfg.eb_keep_ratio = auto_route ? 0.f : 0.5f;
    check(hipStreamSynchronize(f.stream), "seal benchmark source ready");
    size_t total;
    check(hipMemGetInfo(&report.free_before, &total), "sample pre-seal physical memory");
    const auto start = std::chrono::steady_clock::now();
#ifdef K050_SEAL_BASELINE
    using Baseline = void (*)(const hachi::SealSlot*, size_t, int, int, turbo3::KvCodec,
                              const hachi::Config&, void*, int, float, hachi::SealRetire, void*);
    static_cast<Baseline>(hachi::seal_cohort)(slots.data(), slots.size(), dim, kv_heads, codec, cfg,
                                            f.stream, heads, scale, retire, &report);
#else
    hachi::seal_cohort(slots.data(), slots.size(), dim, kv_heads, codec, cfg, f.stream, heads, scale,
                      retire, &report, f.scratch.p, 16 * mib);
#endif
    vmm::settle_mappings(0);
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("seal 16K C=8 layers=10 obs=16 auto_route=%d wall=%.3f ms\n", auto_route, ms);
    size_t free_after;
    check(hipMemGetInfo(&free_after, &total), "sample post-seal physical memory");
    std::printf("seal C=8 final driver-free delta=%+.3f MiB; sampled pre-retire peak delta=%+.3f MiB\n",
                (double(free_after) - report.free_before) / mib, (double(report.free_before) - report.min_free) / mib);
    // Digest meaningful bank ranges (not slab alignment padding); compare the
    // same fixture against the serial-layer baseline independently of timing.
    uint64_t digest = 14695981039346656037ull;
    std::vector<uint8_t> host;
    const auto hash = [&](const void* src, size_t bytes) {
        if (!bytes) return;
        host.resize(bytes);
        check(hipMemcpy(host.data(), src, bytes, hipMemcpyDeviceToHost), "read seal digest");
        for (uint8_t b : host) digest = (digest ^ b) * 1099511628211ull;
    };
    for (const auto& layer : f.caches) for (const auto& c : layer) {
        const auto& b = c->bank;
        hash(b.d_vk, size_t(dim - b.rope_n_rot) * b.scb_rank_k * sizeof(float));
        hash(b.d_vv, size_t(dim) * b.scb_rank_v * sizeof(float));
        hash(b.d_mu_k, dim * sizeof(float)); hash(b.d_mu_v, dim * sizeof(float));
        const auto hash_factors = [&](const auto* p, int rank) {
            const int full = b.mid_len / 32 * 32;
            hash(p, size_t(full) * rank);
            for (int c = 0; c < rank; c += 4)
                hash(p + hachi::factor_code_offset(full, rank, c), size_t(b.mid_len - full) * 4);
        };
        hash_factors(b.d_ak_q, b.scb_rank_k); hash_factors(b.d_av_q, b.scb_rank_v);
        hash_factors(b.d_rope_codes, b.rope_n_rot);
        hash(b.d_ak_scale, size_t(b.mid_len) * sizeof(uint16_t));
        hash(b.d_av_scale, size_t(b.mid_len) * sizeof(uint16_t));
        hash(b.d_rope_scales, size_t(b.mid_len) * sizeof(uint16_t));
        hash(b.d_eb_rows, size_t(b.eb_kept) * sizeof(int32_t));
        hash(b.d_eb_k_codes, size_t(b.eb_kept) * b.eb_k_code_stride);
        hash(b.d_eb_v_blocks, size_t(b.eb_kept) * b.eb_v_block_stride);
        hash(b.d_eb_k_scales, size_t(b.eb_kept) * b.eb_k_scale_stride * sizeof(uint16_t));
        hash(b.d_eb_v_scales, size_t(b.eb_kept) * b.eb_v_scale_stride * sizeof(uint16_t));
    }
    std::printf("seal bank digest=%016llx\n", static_cast<unsigned long long>(digest));
}

void reclaim(Fixture& f) {
    auto dense = f.plan(seal_end, max_slots, max_slots, 0);
    long long pos[2 * max_slots];
    for (int j = 0; j < max_slots; ++j) {
        pos[2 * j] = seal_end;
        pos[2 * j + 1] = seal_end + 1;
        dense.row[j].keys = dense.row[j].second_room = 2 * seal_end;
    }
    check(hipMemcpy(f.at.p, pos, sizeof(pos), hipMemcpyHostToDevice), "dense reference tail frontiers");
    turbo3::attend_seqs_turbo3(dense, dim, heads, kv_heads, scale, f.stream);
    const auto dense_out = fetch(f.out.p, size_t(2 * max_slots) * qcells, f.stream);
    size_t gross = 0, banks = 0;
    for (int j = 0; j < max_slots; ++j) {
        size_t slot_gross = 0, handles = 0;
        std::array<hachi::SealInput, layers> inputs;
        for (int il = 0; il < layers; ++il)
            inputs[il] = f.caches[il][j]->seal_input(f.q.p + 2 * j * qcells);
        hachi::Config config;
        config.eb_keep_ratio = 0.5f;
        const size_t slot_banks = hachi::seal_slot(inputs.data(), inputs.size(), dim, kv_heads,
            seal_end, codec, config, f.stream, heads, scale);
        if (j == 0) {
            // Production batches the scratch and allocation, not the math.
            // Compare against a separately allocated solo layer before punching.
            const auto& in = inputs[0];
            hachi::LayerState single;
            require(hachi::seal_layer(single, in.k, in.ks, in.v, in.vs, dim, kv_heads,
                seal_end, codec, config, f.stream, in.obs, in.obs_count, heads, scale, in.rope,
                in.obs_start), "independent solo seal");
            auto row = f.caches[0][j]->describe(in.obs, f.out.p, f.at.p, 2, 2 * seal_end, nullptr, 0);
            auto test_decode = [&](const hachi::LayerState& bank) {
                const hachi::DecodeSlot slot{&bank, row};
                require(hachi::decode_slots(&slot, 1, f.scratch.p, 16 * mib, scale, f.stream),
                        "decode materialized seal");
                return fetch(f.out.p, 2 * qcells, f.stream);
            };
            exact(test_decode(single), test_decode(*in.state), "solo and slot-slab seal math");
        }
        for (int il = 0; il < layers; ++il) {
            auto& cache = *f.caches[il][j];
            require(hachi::can_safely_punch(cache.bank, kv_heads), "compact prefix owns both heads");
            const size_t before = cache.k.mapped_bytes() + cache.v.mapped_bytes();
            const size_t live = cache.k.mapped_chunks() + cache.v.mapped_chunks();
            const size_t freed = cache.k.punch_hole(0, seal_end, f.stream) +
                                 cache.v.punch_hole(0, seal_end, f.stream);
            const size_t after = cache.k.mapped_bytes() + cache.v.mapped_bytes();
            require(freed == before - after && freed == 8 * mib && after == 4 * mib,
                    "release four actual BOs while retaining equal tail commitment");
            require(!cache.k.is_range_mapped(0, seal_end) && !cache.v.is_range_mapped(0, seal_end) &&
                    cache.k.is_range_mapped(seal_end, seal_end + 2) &&
                    cache.v.is_range_mapped(seal_end, seal_end + 2), "holes stay outside the live tail");
            slot_gross += freed;
            handles += live - cache.k.mapped_chunks() - cache.v.mapped_chunks();
        }
        std::printf("VMM slot=%d layers=%d handles=%zu freed=%zu banks=%zu\n", j, layers, handles, slot_gross, slot_banks);
        gross += slot_gross; banks += slot_banks;
        if (j == 3 || j == 5 || j == 7) {
            const size_t ws = f.caches[0][0]->bank.decode_workspace_bytes() + (j == 7 ? 2 * 256 * 258 * sizeof(float) : 0);
            const double net = double(gross - banks - ws) / mib;
            std::printf("VMM C=%d released=%zuB banks=%zuB workspace=%zuB net=%.3f MiB\n", j + 1, gross, banks, ws, net);
            require(net >= (j == 3 ? 65 : j == 5 ? 95 : 125), "simultaneous net physical VMM budget");
            if (j == 3) compact_check_and_bench(f, 1, 0, true);
            compact_check_and_bench(f, j + 1, j + 1, true);
            if (j + 1 == max_slots)
                check_teacher_forced(dense_out, fetch(f.out.p, dense_out.size(), f.stream));
            compact_check_and_bench(f, j + 1, 0, true);
        }
    }
    check_compact_lifecycle(f);
}
#endif
} // namespace

int run_multislot(const char* mode) {
    hipStream_t stream{};
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream");
    const bool bench = std::strcmp(mode, "bench") == 0;
#ifndef K034_STAGE1
#ifndef K050_SEAL_BASELINE
    if (std::strcmp(mode, "pair-check") == 0 || std::strcmp(mode, "pair-bench") == 0 ||
        std::strcmp(mode, "pair-pmc") == 0 || std::strcmp(mode, "pair-64k") == 0) {
        Fixture f(std::strcmp(mode, "pair-64k") == 0 ? bench_context : seal_end, max_slots,
                  std::strcmp(mode, "pair-check") == 0 ? 1 : layers, stream);
        paired_scan(f, mode);
    } else
#endif
    if (std::strcmp(mode, "seal-bench") == 0 || std::strcmp(mode, "seal-bench-auto") == 0) {
        Fixture f(seal_end, max_slots, layers, stream);
        seal_bench(f, std::strcmp(mode, "seal-bench-auto") == 0);
    } else if (std::strcmp(mode, "vmm") == 0) {
        Fixture f(seal_end, max_slots, layers, stream);
        reclaim(f);
    } else
#endif
    for (int n : {4096, 16384}) {
        Fixture f(n, max_slots, bench ? layers : 1, stream);
#ifndef K034_STAGE1
        if (!bench) { dense_descriptor_replay(f, n); dense_causal_chains(f, n); }
#endif
        if (bench) dense_check_and_bench(f, n, 1, 0, true);
        for (int slots : {4, 6, 8}) {
            dense_check_and_bench(f, n, slots, 0, bench);
            dense_check_and_bench(f, n, slots, slots, bench);
            if (!bench) dense_check_and_bench(f, n, slots, slots / 2, false);
        }
    }
    check(hipStreamDestroy(stream), "destroy stream");
    std::puts("PASS: W3 multislot checks");
    return 0;
}

#ifdef K034_STAGE1
int main() { return run_multislot("bench"); }
#endif
