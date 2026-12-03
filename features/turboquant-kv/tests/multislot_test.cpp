#include "attention_gpu.hpp"
#include "hachi_gpu.hpp"
#include "vmm_kv_plane.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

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
    Cache(int n, int salt, hipStream_t stream) : ks(size_t(n + 2) * 4), vs(size_t(n + 2) * 4), rows(n) {
        require(k.reserve(cap, 256) && v.reserve(cap, 256), "reserve independent K/V");
        vmm::VmmKvPlane* planes[]{&k, &v};
        require(vmm::VmmKvPlane::ensure_mapped(planes, 2, 0, size_t(n) + 2, stream), "map prefix and matched tail");
        // Repeated low-rank histories, distinct across slots and layers. EB's
        // sharp key-norm distribution makes it possible to measure a lossy seal.
        std::vector<uint8_t> codes(size_t(n + 2) * 256);
        std::vector<uint16_t> scales(size_t(n + 2) * 4);
        for (int plane = 0; plane < 2; ++plane) {
            for (int r = 0; r < n + 2; ++r) {
                for (int d = 0; d < 256; ++d) {
                    const unsigned x = unsigned((d % 31) + salt * 17 + plane * 67) * 0x9e3779b9u;
                    const int a = int((x ^ (x >> 19)) % 15) - 7;
                    const int b = int((x ^ (x >> 13)) % 15) - 7;
                    codes[size_t(r) * 256 + d] = uint8_t((a & 15) | ((b & 15) << 4));
                }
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
    void seal(hipStream_t stream, const float* obs_q) {
        const auto row = describe(nullptr, nullptr, nullptr, 1, rows, nullptr, 0);
        hachi::Config config;
        config.eb_keep_ratio = 0.5f;
        const auto rope = hachi::RoPEParams::from_freq_base(64, 10000.f);
        require(hachi::seal_layer(bank, row.k_codes, row.k_scales, row.v_blocks, row.v_scales,
                    dim, kv_heads, rows, codec, config, stream, obs_q, 2, heads, scale, rope), "seal");
    }
};

void skinny(turbo3::Turbo3SeqsRow row, int t, hipStream_t stream, float* out) {
    const int room = t && row.second_room ? row.second_room : row.keys;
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
        constexpr int rounds = 8;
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
    Device<long long> at{2 * max_slots};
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
void dense_descriptor_replay(Fixture& f, int n) {
    Device<turbo3::Turbo3SeqsRow> device(max_slots);
    const int splits = turbo3::saw_split_count(n);
    const auto graph = capture(f.stream, [&] {
        turbo3::attend_saw4_device(device.p, max_slots, 2, splits, n <= 4096, kv_heads, scale, f.stream);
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
    exact(fetch(f.ref.p, count, f.stream), got, "Hachi cohort vs independent skinny rows");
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
        size_t slot_gross = 0, slot_banks = 0, handles = 0;
        for (int il = 0; il < layers; ++il) {
            auto& cache = *f.caches[il][j];
            cache.seal(f.stream, f.q.p + 2 * j * qcells);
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
            slot_banks += cache.bank.allocated_bytes();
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
    if (std::strcmp(mode, "vmm") == 0) {
        Fixture f(seal_end, max_slots, layers, stream);
        reclaim(f);
    } else
#endif
    for (int n : {4096, 16384}) {
        Fixture f(n, max_slots, bench ? layers : 1, stream);
#ifndef K034_STAGE1
        if (!bench) dense_descriptor_replay(f, n);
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
