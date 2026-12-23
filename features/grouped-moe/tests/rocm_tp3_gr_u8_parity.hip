/* Link the production translation units from one gfx1030 build. Run only on an
   admitted, idle three-card host with no other HERD options set.
   f=features/grouped-moe; o=build/rocm-gfx1030/$f/CMakeFiles/herd_feature_grouped-moe.dir/src
   hipcc --offload-arch=gfx1030 -std=c++20 -DSTRATA_USE_HIP -O3 -I$f/src \
     -c $f/tests/rocm_tp3_gr_u8_parity.hip -o /tmp/gr_u8.o
   hipcc --offload-arch=gfx1030 /tmp/gr_u8.o $o/{musa_sym_tp3,imma_repack}.hip.o -o /tmp/gr_u8
   LD_LIBRARY_PATH=/opt/rocm/lib /tmp/gr_u8 --time
*/
#include "rocm_tp3_gr_u8.hpp"
#include "imma_repack.hpp"
#include "musa_sym_tp3.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace gm = herd::grouped_moe;
using Plan = gm::RocmTp3GrU8;
using U = uint32_t;
using Clock = std::chrono::steady_clock;
constexpr int cards = 3, rows = 4, hc = 4, dim = 2048, used = 8, low = 256, padded = 320;
constexpr int repetitions = 80;
constexpr int parts = rows * hc * padded, segments = hc * 8, words = dim / 4;
constexpr int workspace = parts + segments * (words + 2);
constexpr U poison = 0xffc12345u;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void check(hipError_t err, int line) {
    if (err != hipSuccess) throw std::runtime_error(std::to_string(line) + ": " + hipGetErrorString(err));
}
#define HIP(x) check((x), __LINE__)

// Stale, untouched output must fail even if both arms leave it unchanged.
template<class T> struct Buffer {
    static_assert(sizeof(T) == sizeof(U));
    static constexpr int guard = 64;
    int n;
    T* base = nullptr;
    explicit Buffer(int size) : n(size) {
        HIP(hipMalloc(&base, (n + 2 * guard) * sizeof(T)));
        HIP(hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(base), poison, n + 2 * guard));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { (void)hipFree(base); }
    T* ptr() const { return base + guard; }
    template<class F> void fill(F fn) const {
        std::vector<T> host(n);
        for (int i = 0; i < n; ++i) host[i] = fn(i);
        HIP(hipMemcpy(ptr(), host.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> host(n + 2 * guard);
        HIP(hipMemcpy(host.data(), base, host.size() * sizeof(T), hipMemcpyDeviceToHost));
        for (int i = 0; i < guard; ++i)
            require(std::bit_cast<U>(host[i]) == poison && std::bit_cast<U>(host[n + guard + i]) == poison,
                    "buffer guard overwritten");
        return {host.begin() + guard, host.end() - guard};
    }
    void clear() const { HIP(hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(ptr()), poison, n)); }
};

struct Output {
    Buffer<float> ao, residual{rows * hc * dim}, xn{rows * hc * dim};
    Buffer<U> scratch{workspace};
    explicit Output(int copies) : ao(copies * rows * dim) {}
};

// The first row is a zero row. The second isolates exact reduction order,
// clamping, ties-to-even and all-negative expert slots (including rank 2).
float signal(int rank, int epoch, int i) {
    if (i < dim) return 0.f;
    if (i == dim) return rank == 0 ? 2048.f : rank == 1 ? -2048.f : 0x1p-14f;
    if (i == dim + 1) return rank == 0 ? 70000.f : rank == 1 ? -70000.f : 1.f;
    if (i == dim + 2) return rank == 0 ? 1.00048828125f : rank == 1 ? -1.00146484375f : 0.f;
    return ((i * 1597 + epoch * 47 + rank * 907) % 4093 - 2046) / 799.f;
}

float expected_sum(int epoch, int i) {
    auto half = [&](int rank) { return float(_Float16(std::clamp(signal(rank, epoch, i), -65504.f, 65504.f))); };
    return (half(0) + half(1)) + half(2);
}

struct Inputs {
    Buffer<float> fo{rows * dim}, sg{rows}, d{rows * used * dim}, w{rows * used};
    Buffer<int32_t> ids{rows * used};
    Buffer<float> inj{rows * hc}, norm{hc * dim};
    void reset(int rank, int epoch) const {
        auto valid = [=](int slot) {
            const int row = slot / used, k = slot % used;
            if (row == 0) return false;
            if (row == 1) return k == (rank + epoch) % used;
            if (row == 2 && rank == epoch % cards) return false;
            return (k * 2 + epoch + row) % cards == rank;
        };
        // Negative positions retain nonzero weights and poison values. No
        // compaction may change the association between slot, weight and d.
        ids.fill([&](int i) { return valid(i) ? i + 1 : -1; });
        w.fill([&](int i) { return i / used == 1 ? 1.f : float(2 * i + 1) / 79.f; });
        d.fill([&](int i) {
            if (!valid(i / dim)) return NAN;
            if (i / (dim * used) == 1) return signal(rank, epoch, dim + i % dim);
            return ((17 * i + 101 * rank + 29 * epoch) % 1031 - 515) / 243.f;
        });
        fo.fill([&](int i) { return rank == 2 ? NAN : i < 2 * dim ? 0.f : signal(rank, epoch + 8, i); });
        sg.fill([&](int r) { return rank == 2 ? NAN : float(r * 2 - rank - epoch) / 5.f; });
        inj.fill([&](int i) { return i < 2 * hc ? 0.f : float(i * 3 - 29 - epoch) * .32f; });
        norm.fill([&](int i) { return ((i * 13 + epoch) % 1009 - 504) / 261.f; });
    }
};

// Capture through the real U8 launcher. Down and finish are removed before
// instantiation, not reimplemented. The first two nodes and their edge remain.
struct Reference {
    Buffer<U> down{int(gm::imma_u8_bytes(dim * hc, padded) / 4)}, up{int(gm::imma_u8_bytes(low, dim * hc) / 4)};
    Buffer<float> lo{low * rows}, injection{hc * rows}, mixed{dim * rows};
    static gm::ImmaGrMatDesc mat(const Buffer<U>& data, int k, int n) {
        const int pad = gm::imma_pad64(n);
        return {data.ptr(), gm::imma_u8_scales_off(k, pad), gm::imma_u8_wsums_off(k, pad), k, n, pad};
    }
    void enqueue(const Plan& p, Output& out, hipStream_t stream) const {
        bool ok = p.moe ? gm::sym_tp3_moe_combine_allreduce_gr_write(
            p.rank, p.run_shared, p.r_io, p.fo, p.sg, p.d, p.w, p.ids, p.inject, nullptr, 0, dim, used, hc, rows, stream)
            : gm::sym_tp3_allreduce_inplace(p.rank, p.ao, rows, dim, stream);
        require(ok, "original FP16 reduction declined");
        require(gm::imma_gr_fused_norm_down_and_up_gate_mean(mat(down, dim * hc, low + hc), mat(up, low, dim * hc),
            p.r_io, p.ao, p.moe ? nullptr : p.inject, p.w_norm, p.gr_xn, lo.ptr(), injection.ptr(), mixed.ptr(),
            low, dim, hc, rows, p.eps, !p.moe, true, nullptr, out.scratch.ptr(), workspace * sizeof(U), stream),
            "original GR declined");
    }
};

struct Counters {
    U *seq = nullptr, *done = nullptr, *flags[2]{};
    void bind(const hipKernelNodeParams& p, bool moe, int rank) {
        // FP16 A and M have different argument lists, but the same two-slot
        // mailbox tail. Read only the original runtime's captured pointers.
        const int index = moe ? 23 : 14;
        // ROCm can return either a parameter array or a packed launch buffer.
        // A starts with int + padding, M with two ints. All remaining arguments
        // through done are 8-byte pointers or the 8-byte tap stride.
        static_assert(sizeof(void*) == 8);
        const auto arg = [&](int i) -> const void* {
            if (p.kernelParams) return p.kernelParams[i];
            require(p.extra && p.extra[0] == HIP_LAUNCH_PARAM_BUFFER_POINTER && p.extra[1] &&
                    p.extra[2] == HIP_LAUNCH_PARAM_BUFFER_SIZE && p.extra[3], "unknown launch argument layout");
            const size_t offset = i == 0 ? 0 : (i - int(moe)) * 8;
            require(offset + 8 <= *static_cast<const size_t*>(p.extra[3]), "short argument buffer");
            return static_cast<const char*>(p.extra[1]) + offset;
        };
        require(*static_cast<const int*>(arg(0)) == rank, "wrong reference rank");
        auto ptr = [&](int i) {
            U* value = nullptr;
            std::memcpy(&value, arg(i), sizeof(value));
            require(value, "missing runtime counter");
            return value;
        };
        require(!seq || (seq == ptr(index) && done == ptr(index + 1)), "A and M do not share the sync sequence");
        seq = ptr(index);
        done = ptr(index + 1);
        for (int i = 0; i < 2; ++i) flags[i] = ptr(index - 6 + i);
    }
    void verify(U expected) const {
        U actual, unfinished;
        HIP(hipMemcpy(&actual, seq, sizeof(U), hipMemcpyDeviceToHost));
        HIP(hipMemcpy(&unfinished, done, sizeof(U), hipMemcpyDeviceToHost));
        require(actual == expected && !unfinished, "skipped or duplicated AR / stale last-CTA count");
        for (int s = 0; s < 2; ++s) {
            U values[rows * gm::kSymTp3FlagStride];
            HIP(hipMemcpy(values, flags[s], sizeof(values), hipMemcpyDefault));
            U last = expected && ((expected - 1) & 1u) != U(s) ? expected - 1 : expected;
            for (int row = 0; row < rows; ++row)
                require(values[row * gm::kSymTp3FlagStride] == last, "stale or future row publication");
        }
    }
};

struct Graph {
    hipGraphExec_t exec{};
    hipGraph_t graph{};
    void instantiate() {
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    }
    void capture(hipStream_t stream, const Plan& p, Output& out, const Reference* old, Counters& counters,
                 bool executable = true) {
        HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        if (old) old->enqueue(p, out, stream);
        else require(gm::try_rocm_tp3_gr_u8(p, stream), "eligible fused path declined");
        HIP(hipStreamEndCapture(stream, &graph));
        size_t count = 0;
        HIP(hipGraphGetNodes(graph, nullptr, &count));
        require(count == (old ? 4u : 1u), "wrong dispatch count");
        hipGraphNode_t node{};
        size_t n = 1;
        HIP(hipGraphGetRootNodes(graph, &node, &n));
        for (size_t i = 0; i < count; ++i) {
            require(n == 1 && node, "not a linear capture");
            hipKernelNodeParams params{};
            HIP(hipGraphKernelNodeGetParams(node, &params));
            if (i == 0) {
                require(params.gridDim.x == rows && params.gridDim.y == 1 && params.blockDim.x == (old ? 256u : 1024u),
                        "wrong AR grid");
                if (old) counters.bind(params, p.moe, p.rank);
            } else if (i == 1) {
                require(params.gridDim.x == hc && params.gridDim.y == rows && params.blockDim.x == 256,
                        "wrong U8 prep");
            }
            hipGraphNode_t next{};
            n = 1;
            HIP(hipGraphNodeGetDependentNodes(node, &next, &n));
            if (i >= 2) HIP(hipGraphDestroyNode(node));
            node = next;
        }
        require(!n, "unexpected successor");
        if (executable) instantiate();
    }
    hipGraphNode_t tail{};
    void append_nodes(const Graph &src) {
        if (!graph)
            HIP(hipGraphCreate(&graph, 0));
        hipGraphNode_t node{};
        size_t n = 1;
        HIP(hipGraphGetRootNodes(src.graph, &node, &n));
        require(n == 1, "missing replay root");
        while (n) {
            hipKernelNodeParams params{};
            HIP(hipGraphKernelNodeGetParams(node, &params));
            hipGraphNode_t next{};
            HIP(hipGraphAddKernelNode(&next, graph, tail ? &tail : nullptr, tail ? 1 : 0, &params));
            tail = next;
            hipGraphNode_t successor{};
            HIP(hipGraphNodeGetDependentNodes(node, &successor, &n));
            node = successor;
        }
    }
    ~Graph() {
        if (exec) (void)hipGraphExecDestroy(exec);
        if (graph) (void)hipGraphDestroy(graph);
    }
};

struct Rank {
    int id;
    hipStream_t stream{};
    hipEvent_t start{}, end{};
    Inputs in;
    Output path[2];
    Counters counters;
    Graph graph[3][2], timed[3][2];

    Plan plan(bool moe, int candidate) const {
        Plan p{};
        p.rank = id;
        p.moe = moe;
        const auto& out = path[candidate];
        if (moe) {
            p.run_shared = id != 2;
            p.fo = in.fo.ptr();
            p.sg = in.sg.ptr();
            p.ids = in.ids.ptr();
            p.w = in.w.ptr();
            p.d = in.d.ptr();
            p.n_used = used;
        } else p.ao = out.ao.ptr();
        p.r_io = out.residual.ptr();
        p.inject = in.inj.ptr();
        p.w_norm = in.norm.ptr();
        p.gr_xn = out.xn.ptr();
        p.seg_u32 = out.scratch.ptr() + parts;
        p.seg_sc = reinterpret_cast<float*>(p.seg_u32 + segments * words);
        p.seg_su = p.seg_u32 + segments * (words + 1);
        p.eps = 1.e-6f;
        return p;
    }
    void rejected(Plan p) const {
        HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        const bool ok = gm::try_rocm_tp3_gr_u8(p, stream);
        hipGraph_t empty;
        HIP(hipStreamEndCapture(stream, &empty));
        size_t count = 0;
        HIP(hipGraphGetNodes(empty, nullptr, &count));
        HIP(hipGraphDestroy(empty));
        require(!ok && !count, "invalid inputs accepted or published before fallback");
    }
    explicit Rank(int rank, bool timing) : id(rank),
        path{Output(timing ? repetitions : 1), Output(timing ? repetitions : 1)} {
        HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        HIP(hipEventCreate(&start));
        HIP(hipEventCreate(&end));
        Reference old;
        HIP(hipDeviceSynchronize());
        for (int m : {0, 1}) for (int c : {0, 1})
            graph[m][c].capture(stream, plan(m, c), path[c], c ? nullptr : &old, counters);
        for (int c : {0, 1}) {
            graph[2][c].append_nodes(graph[0][c]);
            graph[2][c].append_nodes(graph[1][c]);
            graph[2][c].instantiate();
            if (timing) {
                for (int j = 0; j < repetitions; ++j) {
                    // AO is reduced in place. Reusing an address would triple
                    // the preceding sum on every step until FP16 saturates.
                    auto p = plan(false, c);
                    p.ao += j * rows * dim;
                    Graph attention;
                    attention.capture(stream, p, path[c], c ? nullptr : &old, counters, false);
                    timed[0][c].append_nodes(attention);
                    timed[1][c].append_nodes(graph[1][c]);
                    timed[2][c].append_nodes(j % 2 ? graph[1][c] : attention);
                }
                for (auto& pair : timed) pair[c].instantiate();
            }
        }
        auto p = plan(false, 1);
        p.ao = nullptr;
        rejected(p);
        p = plan(false, 1);
        p.seg_su = p.seg_u32 + words * segments - 1;
        rejected(p);
        p = plan(false, 1);
        p.gr_xn = p.r_io + 4;
        rejected(p);
        p = plan(true, 1);
        p.ids = nullptr;
        rejected(p);
        p = plan(true, 1);
        p.n_used = 9;
        rejected(p);
        p = plan(true, 1);
        p.run_shared = true;
        p.sg = nullptr;
        rejected(p);
        p = plan(true, 1);
        p.d += 1;
        rejected(p);
        if (!p.run_shared) {
            // A rank without a shared expert may have no shared scratch at all.
            p = plan(true, 1);
            p.sg = p.fo = nullptr;
            Graph no_shared;
            no_shared.capture(stream, p, path[1], nullptr, counters, false);
        }
        counters.verify(0);
    }
    ~Rank() {
        (void)hipSetDevice(id);
        (void)hipStreamSynchronize(stream);
        (void)hipEventDestroy(start);
        (void)hipEventDestroy(end);
        (void)hipStreamDestroy(stream);
    }
    void reset(int epoch) const {
        HIP(hipSetDevice(id));
        in.reset(id, epoch);
        for (auto& o : path) {
            o.ao.fill([&](int i) { return signal(id, epoch + i / (rows * dim), i % (rows * dim)); });
            o.residual.fill([&](int i) { return i < 2 * hc * dim ? 0.f : ((i * 37 + epoch * 11) % 263 - 131) / 91.f; });
            o.xn.clear();
            o.scratch.clear();
        }
        HIP(hipDeviceSynchronize());
    }
    void compare(int epoch, int mode, int calls) const {
        HIP(hipSetDevice(id));
        const auto r = path[0].residual.read(), x = path[0].xn.read(), ao = path[0].ao.read();
        auto match = [](const char* label, const auto& gold, const auto& actual) {
            for (size_t i = 0; i < gold.size(); ++i) {
                const U a = std::bit_cast<U>(gold[i]), b = std::bit_cast<U>(actual[i]);
                if (a != b) {
                    std::fprintf(stderr, "%s index=%zu ref=%08x actual=%08x\n", label, i, a, b);
                    throw std::runtime_error("bitwise mismatch");
                }
            }
        };
        match("r", r, path[1].residual.read());
        match("gr_xn", x, path[1].xn.read());
        match("ao", ao, path[1].ao.read());
        for (int at = 0; at < int(ao.size()); ++at) {
            const int j = at / (rows * dim), i = at % (rows * dim);
            const bool reduced = j < calls && (mode == 0 || (mode == 2 && j % 2 == 0));
            const float expected = reduced ? expected_sum(epoch + j, i) : signal(id, epoch + j, i);
            require(ao[at] == expected, "wrong AO sum or unintended in-place reuse");
        }
        const auto scratch = path[0].scratch.read();
        match("segments", scratch, path[1].scratch.read());
        require(std::all_of(scratch.begin(), scratch.begin() + parts, [](U v) { return v == poison; }), "partial overwrite");
        for (int i = 0; i < rows * dim; ++i) {
            for (int h = 0; h < hc; ++h) {
                const int idx = (i / dim * hc + h) * dim + i % dim;
                require(std::isfinite(r[idx]) && std::isfinite(x[idx]), "non-finite or unwritten state");
                if (calls == 1 && i < 2 * dim) require(r[idx] == expected_sum(epoch, i), "wrong masked MoE or AR order");
            }
        }
        for (int j = 0; j < segments; ++j) {
            const int row = j % 8;
            const auto* code = scratch.data() + parts + j * words;
            const U scale = scratch[parts + segments * words + j];
            const U sum = scratch[parts + segments * (words + 1) + j];
            if (row >= rows) {
                require(scale == poison && sum == poison && std::all_of(code, code + words, [](U v) { return v == poison; }),
                        "padding overwritten");
                continue;
            }
            const auto* bytes = reinterpret_cast<const unsigned char*>(code);
            U total = 0;
            for (int i = 0; i < dim; ++i) {
                require(bytes[i] && (row || bytes[i] == 128), "invalid quantized byte");
                total += bytes[i];
            }
            const float sc = std::bit_cast<float>(scale);
            require(total == sum && std::isfinite(sc) && (row ? sc > 0.f : sc == 0.f), "invalid scale or biased sum");
        }
    }
};

using Team = std::array<std::unique_ptr<Rank>, cards>;

// Every card must enqueue before any card waits. A wall interval well below
// the device spin deadline rejects a silent timeout in the legacy reference.
double run(const Team& team, int candidate, int mode, int first, int calls, U& seq) {
    const auto t0 = Clock::now();
    for (int i = 0; i < cards; ++i) {
        const auto& d = *team[(i + first) % cards];
        HIP(hipSetDevice(d.id));
        HIP(hipEventRecord(d.start, d.stream));
        const auto& graph = calls == repetitions ? d.timed[mode][candidate] : d.graph[mode][candidate];
        HIP(hipGraphLaunch(graph.exec, d.stream));
        HIP(hipEventRecord(d.end, d.stream));
    }
    double slow = 0.;
    for (const auto& dev : team) {
        HIP(hipSetDevice(dev->id));
        HIP(hipEventSynchronize(dev->end));
        float ms;
        HIP(hipEventElapsedTime(&ms, dev->start, dev->end));
        slow = std::max(slow, double(ms));
    }
    require(Clock::now() - t0 < std::chrono::seconds(1), "slow replay or AR timeout");
    gm::check_rocm_tp3_gr_u8();
    seq += calls;
    for (const auto& dev : team) {
        HIP(hipSetDevice(dev->id));
        dev->counters.verify(seq);
    }
    return slow;
}

void exercise(Team& team, bool timing) {
    U seq = 0;
    for (int mode : {0, 1, 2}) {
        std::array<std::array<double, 7>, 2> samples{};
        const int rounds = timing ? 9 : 4;
        for (int i = 0; i < rounds; ++i) {
            for (auto& dev : team) dev->reset(i);
            const int calls = i < 2 || !timing ? (mode == 2 ? 2 : 1) : repetitions;
            for (int j = 0; j < 2; ++j) {
                const int path = (i + j) & 1;
                const double ms = run(team, path, mode, i, calls, seq);
                if (i >= 2 && timing) samples[path][i - 2] = ms;
            }
            for (const auto& dev : team) dev->compare(i, mode, calls);
        }
        std::printf("%s replays=%d seq=%u parity PASS", mode == 0 ? "A" : mode == 1 ? "M" : "A/M", rounds, seq);
        if (timing) {
            for (auto& values : samples) std::sort(values.begin(), values.end());
            std::printf(" slow_event_ms_per_80_AR reference=%.5f candidate=%.5f", samples[0][3], samples[1][3]);
        }
        std::puts("");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool timing = argc == 2 && std::string(argv[1]) == "--time";
        require(argc == 1 || timing, "usage: gr_u8 [--time]");
        require(!gm::sym_tp3_ar_fmt_mode() && !std::getenv("HERD_ROCM_SYM_TP3_AR_FMT_ATTN") &&
                !std::getenv("HERD_ROCM_SYM_TP3_AR_FMT_MOE"), "requires FP16 AR");
        int count;
        HIP(hipGetDeviceCount(&count));
        require(count == cards, "requires exactly three visible GPUs");
        for (int i = 0; i < cards; ++i) {
            hipDeviceProp_t prop{};
            HIP(hipGetDeviceProperties(&prop, i));
            int rate;
            HIP(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, i));
            require(!std::strncmp(prop.gcnArchName, "gfx1030", 7) && rate > 0 && rate < 500000,
                    "unsupported device or clock");
        }
        require(gm::sym_tp3_init_runtime(), "TP3 runtime unavailable");
        Team team;
        for (int i = 0; i < cards; ++i) {
            HIP(hipSetDevice(i));
            team[i] = std::make_unique<Rank>(i, timing);
        }
        exercise(team, timing);
        std::puts("PASS");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
