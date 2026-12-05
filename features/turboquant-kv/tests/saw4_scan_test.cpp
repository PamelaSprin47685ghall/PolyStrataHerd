// Standalone SAW4 scan + merge contract and graph microbenchmark.
// Link against attention_overhaul.hip, saw4.hip and turbo4.hip only.
#include "attention_gpu.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef SAW4_SCAN_ABBA
namespace herd::turbo3 {
void baseline_attend_saw4_device(const Turbo3SeqsRow*, int, int, int, int, float, void*);
}
#endif

namespace {
using namespace herd::turbo3;
constexpr int Slots = 8, Width = 4, Layers = 10, Kv = 2, Heads = Kv * 8;
constexpr int Dims = 256, QCells = Heads * Dims, Record = Dims + 2;
constexpr float Scale = 0.0625f;

void check(hipError_t err) {
    if (err == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorString(err));
    std::exit(1);
}

template<class T> struct Device {
    T* p;
    explicit Device(size_t n) { check(hipMalloc(&p, sizeof(T) * n)); }
    ~Device() { check(hipFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const T* src, size_t n) { check(hipMemcpy(p, src, n * sizeof(T), hipMemcpyHostToDevice)); }
    std::vector<T> read(size_t n) const {
        std::vector<T> result(n);
        check(hipMemcpy(result.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return result;
    }
};

struct Stream {
    hipStream_t s;
    Stream() { check(hipStreamCreateWithFlags(&s, hipStreamNonBlocking)); }
    ~Stream() { check(hipStreamDestroy(s)); }
    void sync() { check(hipStreamSynchronize(s)); }
};

struct Graph {
    hipGraphExec_t exec;
    template<class Launch> Graph(hipStream_t s, Launch launch) {
        hipGraph_t graph;
        check(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
        launch();
        check(hipStreamEndCapture(s, &graph));
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check(hipGraphDestroy(graph));
    }
    ~Graph() { check(hipGraphExecDestroy(exec)); }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    void launch(hipStream_t s) const { check(hipGraphLaunch(exec, s)); }
};

struct Event {
    hipEvent_t e;
    Event() { check(hipEventCreate(&e)); }
    ~Event() { check(hipEventDestroy(e)); }
};

unsigned random_word(unsigned& x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

struct Fixture {
    const int keys, layers;
    const size_t codes, norms, qcount = Slots * Width * QCells;
    Stream stream;
    Device<uint8_t> k, v;
    Device<uint16_t> ks, vs;
    Device<float> q, out, ref, records, tail;
    Device<long long> positions;
    Device<Turbo3SeqsRow> descriptors;
    std::vector<Turbo3SeqsRow> plan;
    std::array<long long, Slots> pos{};
    int output_offset = 0;
    Fixture(int n, int l, int slots, int queries)
        : keys(n), layers(l), codes(size_t(n) * Kv * 128), norms(size_t(n) * Kv * 2),
          k(l * slots * codes), v(l * slots * codes), ks(l * slots * norms), vs(l * slots * norms),
          q(qcount), out(qcount + 1), ref(qcount), records(size_t(queries) * Heads * saw_record_floats(n)),
          tail(size_t(Width) * 5 * saw_record_floats(n)), positions(Slots), descriptors(l * Slots), plan(l * Slots) {
        unsigned seed = 0x6da7093fu;
        std::vector<uint8_t> code(l * slots * codes);
        std::vector<uint16_t> norm(l * slots * norms);
        for (auto plane : {&k, &v}) {
            for (auto& x : code) {
                const unsigned nibbles = random_word(seed);
                const int lo = int((nibbles & 65535) % 15) - 7;
                const int hi = int((nibbles >> 16) % 15) - 7;
                x = uint8_t((lo & 15) | ((hi & 15) << 4));
            }
            plane->upload(code.data(), code.size());
        }
        for (auto plane : {&ks, &vs}) {
            for (auto& x : norm) x = 0x2000u + random_word(seed) % 0x700u;
            plane->upload(norm.data(), norm.size());
        }
        std::vector<float> query(qcount);
        for (auto& x : query) x = (int(random_word(seed) % 8191) - 4095) * 0x1p-12f;
        q.upload(query.data(), query.size());
    }

    void setup(const std::array<int, Slots>& widths, int c, int mode, int near) {
        output_offset = mode == 3; // float-aligned but not uint4-aligned
        for (int l = 0; l < layers; ++l) {
            float* scratch = records.p;
            int qrow = 0;
            for (int j = 0; j < Slots; ++j) {
                auto& row = plan[l * Slots + j];
                row = {};
                if (j >= c || !widths[j]) continue;
                const size_t seq = l * c + j;
                const int m = widths[j];
                row.q = q.p + qrow * QCells;
                row.out = out.p + output_offset + qrow * QCells;
                row.k_codes = reinterpret_cast<const int8_t*>(k.p + seq * codes);
                row.v_blocks = v.p + seq * codes;
                row.k_scales = ks.p + seq * norms;
                row.v_scales = vs.p + seq * norms;
                row.at = positions.p + j;
                row.tokens = m;
                row.codec = KvCodec::kSaw4K4V;
                row.keys = keys - (mode == 0 ? 0 : (j % 4) * 64);
                pos[j] = near - (mode == 0 ? j * 7 : j * 3);
                if (mode == 4) {
                    const int bucket = keys / 2;
                    row.keys = pos[j] < bucket ? bucket : keys;
                    if (row.keys == bucket && pos[j] + m > bucket) {
                        row.second_room = keys;
                        row.room_change = int(bucket - pos[j]);
                    }
                } else if (m > 1 && mode == 2 && j % 3 == 0) {
                    row.keys = near;
                    row.second_room = keys;
                    row.room_change = 1;
                    pos[j] = near - 1;
                }
                const int splits = mode == 3 && j % 2 == 0 ? 1 + j * 3 : saw_split_count(row.max_room());
                row.score_stride = m * splits * Record;
                row.score = scratch;
                if (j == c - 1 && mode != 0) {
                    row.score_tail = tail.p;
                    row.tail_heads = 5; // crosses the second KV head's GQA group
                }
                scratch += size_t(Heads - row.tail_heads) * row.score_stride;
                qrow += m;
            }
        }
        positions.upload(pos.data(), pos.size());
        descriptors.upload(plan.data(), plan.size());
    }
    using Submit = decltype(&attend_saw4_device);
    void device(int slot_bound, int width_bound, int l = 0, Submit submit = attend_saw4_device) const {
        submit(descriptors.p + l * Slots, slot_bound, width_bound,
               saw_split_count(keys), Kv, Scale, stream.s);
    }
    void eager() const {
        Turbo3Seqs seqs{};
        seqs.n = Slots;
        std::copy_n(plan.data(), Slots, seqs.row);
        attend_seqs_turbo3(seqs, Dims, Heads, Kv, Scale, stream.s);
    }
    void clear_output(size_t n) {
        check(hipMemsetAsync(out.p + output_offset, 0xff, n * sizeof(float), stream.s));
    }
    std::vector<float> output(size_t n) const {
        std::vector<float> result(n);
        check(hipMemcpy(result.data(), out.p + output_offset, n * sizeof(float), hipMemcpyDeviceToHost));
        return result;
    }
    void independent() const {
        for (int j = 0; j < Slots; ++j) {
            const auto& row = plan[j];
            for (int t = 0; t < row.tokens; ++t) {
                attend_split_k_decode(row.q + t * QCells, row.k_codes, row.k_scales, row.v_blocks,
                    ref.p + (row.out - (out.p + output_offset)) + t * QCells, Dims, Heads, Kv, pos[j] + t, 1,
                    false, Scale, stream.s, false, records.p, 0,
                    row.score_stride / row.tokens, nullptr, row.room(t), false, row.v_scales, row.codec);
            }
        }
    }
};

void equal(const std::vector<float>& want, const std::vector<float>& got, const char* path,
           int c, int m, int mode, int keys, float allowance) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (std::isfinite(got[i]) && (allowance ? std::abs(want[i] - got[i]) <= allowance
                                             : !std::memcmp(&want[i], &got[i], sizeof(float)))) continue;
        std::fprintf(stderr, "%s keys=%d C=%d width=%d mode=%d element=%zu: %a != %a\n",
                     path, keys, c, m, mode, i, want[i], got[i]);
        std::exit(1);
    }
}

void parity(int keys, int near) {
    Fixture f(keys, 1, Slots, Slots * Width);
    const Graph graph(f.stream.s, [&] { f.device(Slots, Width); });
    const Graph single(f.stream.s, [&] { f.device(Slots, 1); });
#ifdef SAW4_SCAN_ABBA
    const Graph baseline(f.stream.s, [&] { f.device(Slots, Width, 0, baseline_attend_saw4_device); });
#endif
    for (int mode = 0; mode <= 4; ++mode) for (int c = 1; c <= Slots; ++c) for (int m = 1; m <= Width; ++m) {
        std::array<int, Slots> widths{};
        int queries = 0;
        for (int j = 0; j < c; ++j) {
            if (mode == 4 && j % 3 == 1) continue; // sealed slot: no dense K/V pointers
            queries += (widths[j] = mode ? 1 + (m - 1 + j) % Width : m);
        }
        f.setup(widths, c, mode, near);
        const size_t cells = queries * QCells;
        f.clear_output(cells);
        f.device(Slots, Width);
        f.stream.sync();
        const auto want = f.output(cells);
        f.clear_output(cells);
        graph.launch(f.stream.s);
        f.stream.sync();
        equal(want, f.output(cells), "graph replay", c, m, mode, keys, 0);
        if (queries == std::count_if(widths.begin(), widths.end(), [](int w) { return w != 0; })) {
            f.clear_output(cells);
            single.launch(f.stream.s);
            f.stream.sync();
            equal(want, f.output(cells), "single-row graph", c, m, mode, keys, 0);
        }
#ifdef SAW4_SCAN_ABBA
        f.clear_output(cells);
        baseline.launch(f.stream.s);
        f.stream.sync();
        equal(want, f.output(cells), "baseline graph", c, m, mode, keys, 0);
#endif
        f.clear_output(cells);
        f.eager();
        f.stream.sync();
        equal(want, f.output(cells), "by-value eager", c, m, mode, keys, 0);
        check(hipMemsetAsync(f.ref.p, 0xff, cells * sizeof(float), f.stream.s));
        f.independent();
        f.stream.sync();
        equal(f.ref.read(cells), want, "independent skinny", c, m, mode, keys, 1e-6f);
    }
    std::printf("PASS: keys=%d near=%d C=1..8 width=1..4 (160 plans), ragged, split-cap, unaligned output, sealed holes, tail, independent <=1e-6 and graph==eager bitwise\n", keys, near);
#ifdef SAW4_SCAN_ABBA
    std::puts("PASS: all 160 plans are bitwise equal to the original graph");
#endif
}

void bench(int c, const std::array<int, Slots>& widths, int keys, int near, int samples, int reps) {
    int queries = 0, width = 0;
    for (int j = 0; j < c; ++j) { queries += widths[j]; width = std::max(width, widths[j]); }
    Fixture f(keys, Layers, c, queries);
    // B dense descriptors can coexist with sealed slots (zero width). A slots
    // have a 4096/8192 room choice as their frontiers straddle the bucket.
    f.setup(widths, c, 4, near);
    const auto replay = [&](Fixture::Submit submit) {
        for (int l = 0; l < Layers; ++l) f.device(c, width, l, submit);
    };
    const Graph graph(f.stream.s, [&] { replay(attend_saw4_device); });
    Event start, stop;
    const auto measure = [&](const Graph& arm, const char* name) {
        for (int j = 0; j < reps; ++j) arm.launch(f.stream.s);
        f.stream.sync();
        std::vector<float> times(samples);
        for (float& t : times) {
            check(hipEventRecord(start.e, f.stream.s));
            for (int r = 0; r < reps; ++r) arm.launch(f.stream.s);
            check(hipEventRecord(stop.e, f.stream.s));
            check(hipEventSynchronize(stop.e));
            check(hipEventElapsedTime(&t, start.e, stop.e));
            t /= reps;
        }
        std::printf("arm=%s keys=%d near=%d C=%d R=%d width=", name, keys, near, c, queries);
        for (int j = 0; j < c; ++j) std::printf("%d", widths[j]);
        std::printf(" layers=%d reps=%d", Layers, reps);
        for (float t : times) std::printf(" %.6f", t);
        std::nth_element(times.begin(), times.begin() + samples / 2, times.end());
        std::printf(" median=%.6f ms\n", times[samples / 2]);
        return times[samples / 2];
    };
#ifdef SAW4_SCAN_ABBA
    const Graph baseline(f.stream.s, [&] { replay(baseline_attend_saw4_device); });
    // Stabilize clocks before A1; short single-row graphs otherwise finish
    // several samples before the RX 6800 changes its clock state.
    Event warm;
    check(hipEventRecord(warm.e, f.stream.s));
    float elapsed = 0.f;
    do {
        for (int i = 0; i < reps; ++i) {
            baseline.launch(f.stream.s);
            graph.launch(f.stream.s);
        }
        check(hipEventRecord(stop.e, f.stream.s));
        check(hipEventSynchronize(stop.e));
        check(hipEventElapsedTime(&elapsed, warm.e, stop.e));
    } while (elapsed < 650.f);
    const float a1 = measure(baseline, "A1"), b1 = measure(graph, "B1");
    const float b2 = measure(graph, "B2"), a2 = measure(baseline, "A2");
    const float slow_b = std::max(b1, b2), fast_a = std::min(a1, a2);
    std::printf("ABBA: max(B)/min(A) = %.5f %s\n", slow_b / fast_a,
                slow_b < fast_a ? "WIN" : "NO STRICT WIN");
#else
    measure(graph, "single");
#endif
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "parity")) {
        parity(2048, 1024);
        parity(8192, 4096);
        parity(32768, 16384);
        return 0;
    }
    if (argc == 7 && !std::strcmp(argv[1], "bench")) {
        const int c = int(std::strlen(argv[2]));
        const int keys = std::atoi(argv[3]), near = std::atoi(argv[4]);
        const int samples = std::atoi(argv[5]), reps = std::atoi(argv[6]);
        if (c >= 1 && c <= Slots && near >= 1024 && keys >= near + Width && samples > 0 && reps > 0) {
            std::array<int, Slots> widths{};
            for (int j = 0; j < c; ++j) {
                widths[j] = argv[2][j] - '0';
                if (widths[j] < 0 || widths[j] > Width) return 2;
            }
            if (std::none_of(widths.begin(), widths.end(), [](int w) { return w > 0; })) return 2;
            bench(c, widths, keys, near, samples, reps);
            return 0;
        }
    }
    std::fprintf(stderr, "usage: %s parity | bench WIDTHS KEYS NEAR SAMPLES REPLAYS\n", argv[0]);
    return 2;
}
