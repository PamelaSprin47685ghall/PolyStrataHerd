// Build: see musa_x102_gdn_graph.py. Compare the two nodes preceding the same WO GEMV.
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <leapquant/gdn_leap_gpu.hpp>
#include <herd_musa_fast_math.cuh>
#include <strata/kernels/q8_1_finite.hpp>
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <utility>
#include "x102_gdn_kernels.h"

namespace {
using namespace herd::leapquant;

enum class Failure { runtime = 2, parity = 3, stopped = 4 };

void checkpoint(const char* stage) {
    char reply[8];
    if (std::printf("CHECK %s\n", stage) < 0 || std::fflush(stdout) != 0 ||
        !std::fgets(reply, sizeof(reply), stdin) || std::strcmp(reply, "GO\n")) {
        std::fprintf(stderr, "X102 stopped before %s\n", stage);
        throw Failure::stopped;
    }
}

void check(musaError_t status, int line) {
    if (status != musaSuccess) {
        std::fprintf(stderr, "MUSA error at line %d: %s\n", line, musaGetErrorString(status));
        throw Failure::runtime;
    }
}
#define CHECK(call) check((call), __LINE__)

constexpr int heads = 32, keys = 16, dim = 128, width = heads * dim;
constexpr int conv = (2 * keys + heads) * dim, pitch = conv + width;
constexpr int state_words = heads * kRawFp16HeadFloats, pad = 16, stride = state_words + 2 * pad;
constexpr float eps = 1e-5f;

struct Inputs {
    float qkv[2 * conv], gate[2 * pitch], norm[dim], decay[2 * heads], share[2 * heads];
};

// Guards and padding are checked independently of parity. Different poison in
// the two arms also catches unwritten output bytes shared by both kernels.
template <class T, int N>
struct Field {
    T before[pad], data[N], after[pad];
};
struct Result {
    Field<float, state_words> state, snapshots[2];
    Field<float, 2 * width> intermediate;
    Field<float, 2 * heads * 4> squares;
    Field<uint32_t, 2 * width / 4> codes;
    Field<float, 4> scales;
    Field<uint32_t, 4> sums;
};
static_assert(sizeof(Result::state) == stride * sizeof(float));

void require(bool ok, const char* field) {
    if (!ok) {
        std::fprintf(stderr, "X102 parity failure: %s\n", field);
        throw Failure::parity;
    }
}

struct HostBuffers {
    Inputs input;
    uint16_t initial[2 * state_words];
    Result host[2];
};

struct Pair {
    HostBuffers* buffers = nullptr;
    Inputs* x = nullptr;
    Result* y = nullptr;
    musaStream_t stream = nullptr;
    musaEvent_t begin = nullptr, end = nullptr;
    musaGraph_t graph = nullptr;
    musaGraphExec_t graphs[2]{};
    bool pending = false;

    bool close() {
        bool ok = true;
        auto release = [&](musaError_t rc, const char* name) {
            if (rc != musaSuccess) {
                std::fprintf(stderr, "X102 cleanup %s: %s\n", name, musaGetErrorString(rc));
                ok = false;
            }
        };
        if (pending) {
            release(musaDeviceSynchronize(), "drain");
            if (!ok) {
                // In-flight DMA may still reference both host and device storage.
                std::fprintf(stderr, "X102 retaining pending resources until process exit\n");
                return false;
            }
            pending = false;
        }
        for (auto& g : graphs) if (g) release(musaGraphExecDestroy(std::exchange(g, nullptr)), "graph exec");
        if (graph) release(musaGraphDestroy(std::exchange(graph, nullptr)), "graph");
        if (y) release(musaFree(std::exchange(y, nullptr)), "result");
        if (x) release(musaFree(std::exchange(x, nullptr)), "inputs");
        if (buffers) release(musaFreeHost(std::exchange(buffers, nullptr)), "host buffers");
        if (end) release(musaEventDestroy(std::exchange(end, nullptr)), "end event");
        if (begin) release(musaEventDestroy(std::exchange(begin, nullptr)), "begin event");
        if (stream) release(musaStreamDestroy(std::exchange(stream, nullptr)), "stream");
        return ok;
    }

    void capture(unsigned mask, bool sigmoid, int arm);
    void run(int gpu);
};

void Pair::capture(unsigned mask, bool sigmoid, int arm) {
    float* snap = mask ? y->snapshots[0].data : nullptr;
    float* gate = x->gate + conv;
    CHECK(musaStreamBeginCapture(stream, musaStreamCaptureModeGlobal));
    if (arm == 0) {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, false, 2><<<heads, 512, 0, stream>>>(
            x->qkv, x->decay, x->share, y->state.data, SeqBatch{}, y->intermediate.data,
            gate, pitch, x->norm, nullptr, keys, heads, 2, eps, sigmoid, snap, stride, mask);
        fast_quant_r2_u32_kernel<width><<<2, 512, 0, stream>>>(
            y->intermediate.data, y->codes.data, y->scales.data, y->sums.data);
    } else {
        leap_q4_gdn_raw_fp16_head32_staged_r2_kernel<<<heads * 2, 256, 0, stream>>>(
            x->qkv, x->decay, x->share, y->state.data, y->intermediate.data,
            y->squares.data, keys, eps, snap, stride, mask);
        staged_gdn_quant_r2_kernel<<<2, 512, 0, stream>>>(
            y->intermediate.data, y->squares.data, x->norm, gate, pitch, sigmoid, eps,
            y->codes.data, y->scales.data, y->sums.data);
    }
    CHECK(musaStreamEndCapture(stream, &graph));
    size_t count = 0;
    CHECK(musaGraphGetNodes(graph, nullptr, &count));
    require(count == 2, "expected exactly two graph nodes");
    CHECK(musaGraphInstantiate(&graphs[arm], graph, 0));
    CHECK(musaGraphDestroy(std::exchange(graph, nullptr)));
}

void compare(const Result& a, const Result& b, unsigned mask) {
    const int used = int(mask & 1u) + int(mask >> 1);
    // Both arms can agree on corrupt data. Check each packed half's exponent
    // separately; interpreting the packed pair as one float would be incorrect.
    auto finite_state = [](const auto& field) {
        for (const float& value : field.data) {
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            require((bits & 0x7c00u) != 0x7c00u && (bits & 0x7c000000u) != 0x7c000000u,
                    "nonfinite FP16 state");
        }
    };
    for (auto* p : {&a, &b}) {
        const unsigned char poison = p == &a ? 0x5a : 0xa5;
        auto guards = [&](const auto& f, size_t valid) {
            auto untouched = [&](const void* src, size_t n) {
                auto bytes = static_cast<const unsigned char*>(src);
                require(std::all_of(bytes, bytes + n, [=](unsigned char c) { return c == poison; }), "guard");
            };
            untouched(f.before, sizeof(f.before));
            untouched(f.after, sizeof(f.after));
            untouched(f.data + valid, sizeof(f.data) - valid * sizeof(f.data[0]));
        };
        guards(p->state, state_words);
        guards(p->intermediate, 2 * width);
        guards(p->squares, p == &a ? 0 : 2 * heads * 4);
        guards(p->codes, 2 * width / 4);
        guards(p->scales, 2);
        guards(p->sums, 2);
        finite_state(p->state);
        for (float v : p->intermediate.data) require(std::isfinite(v), "nonfinite intermediate");
        for (int i = 0; i < 2; ++i) {
            guards(p->snapshots[i], i < used ? state_words : 0);
            if (i < used) finite_state(p->snapshots[i]);
            auto row = reinterpret_cast<const unsigned char*>(p->codes.data) + i * width;
            require(std::accumulate(row, row + width, 0u) == p->sums.data[i], "code sum");
            require(std::isfinite(p->scales.data[i]) && p->scales.data[i] > 0, "scale");
        }
        if (mask & 2) require(!std::memcmp(p->state.data, p->snapshots[used - 1].data, sizeof(a.state.data)), "last snapshot");
    }
    for (float ss : b.squares.data) require(std::isfinite(ss) && ss >= 0, "invalid square sum");
    require(!std::memcmp(a.state.data, b.state.data, sizeof(a.state.data)), "state");
    for (int i = 0; i < used; ++i)
        require(!std::memcmp(a.snapshots[i].data, b.snapshots[i].data, sizeof(a.state.data)), "snapshot");
    require(!std::memcmp(a.codes.data, b.codes.data, sizeof(a.codes.data)), "codes");
    require(!std::memcmp(a.scales.data, b.scales.data, 2 * sizeof(float)), "scales");
    require(!std::memcmp(a.sums.data, b.sums.data, 2 * sizeof(uint32_t)), "sums");
}

void Pair::run(int gpu) {
    void* raw = nullptr;
    CHECK(musaMallocHost(&raw, sizeof(HostBuffers)));
    if (!raw) {
        std::fprintf(stderr, "X102 pinned host allocation returned null\n");
        throw Failure::runtime;
    }
    buffers = static_cast<HostBuffers*>(raw);
    auto& input = buffers->input;
    auto& initial = buffers->initial;
    auto& host = buffers->host;
    unsigned seed = 7;
    auto sample = [&]() { seed = seed * 1664525u + 1013904223u; return (int(seed >> 16) - 32768) * 0x1p-15f; };
    for (float& x : input.qkv) x = sample();
    for (float& x : input.gate) x = 4 * sample();
    for (float& x : input.norm) x = 1 + .25f * sample();
    for (float& x : input.decay) x = .75f + .2f * sample();
    for (float& x : input.share) x = .5f + .25f * sample();
    // Generate finite half bit patterns on the host without an SDK conversion.
    for (auto& x : initial) {
        seed = seed * 1664525u + 1013904223u;
        x = (seed & 0x8000u) | ((seed >> 16) % 0x3c00u);
    }
    CHECK(musaStreamCreate(&stream));
    CHECK(musaEventCreate(&begin));
    CHECK(musaEventCreate(&end));
    CHECK(musaMalloc(&x, sizeof(Inputs)));
    CHECK(musaMalloc(&y, sizeof(Result)));
    checkpoint("inputs");
    pending = true;
    CHECK(musaMemcpy(x, &input, sizeof(input), musaMemcpyHostToDevice));
    CHECK(musaDeviceSynchronize());
    pending = false;
    for (bool sigmoid : {false, true}) for (unsigned mask : {0u, 1u, 2u, 3u}) {
        checkpoint("capture");
        for (int arm : {0, 1}) capture(mask, sigmoid, arm);
        auto measure = [&](int arm, int repeats) {
            checkpoint("measure");
            pending = true;
            CHECK(musaMemsetAsync(y, arm ? 0xa5 : 0x5a, sizeof(Result), stream));
            CHECK(musaMemcpyAsync(y->state.data, initial, sizeof(y->state.data), musaMemcpyHostToDevice, stream));
            CHECK(musaStreamSynchronize(stream));
            pending = false;
            checkpoint("launch");
            pending = true;
            CHECK(musaEventRecord(begin, stream));
            for (int i = 0; i < repeats; ++i) CHECK(musaGraphLaunch(graphs[arm], stream));
            CHECK(musaEventRecord(end, stream));
            CHECK(musaEventSynchronize(end));
            pending = false;
            float ms;
            CHECK(musaEventElapsedTime(&ms, begin, end));
            require(std::isfinite(ms) && ms > 0, "invalid event timing");
            checkpoint("download");
            pending = true;
            CHECK(musaMemcpy(&host[arm], y, sizeof(Result), musaMemcpyDeviceToHost));
            pending = false;
            checkpoint("compare");
            return 1000. * ms / repeats;
        };
        for (int arm : {0, 1}) measure(arm, 1);
        compare(host[0], host[1], mask);
        double us[2]{};
        for (int first : {0, 1}) {
            for (int arm : {first, 1 - first}) us[arm] += measure(arm, 50) * .5;
            compare(host[0], host[1], mask);
        }
        for (auto& g : graphs) CHECK(musaGraphExecDestroy(std::exchange(g, nullptr)));
        std::printf("gpu=%d sigmoid=%d mask=%u parity=ok x101_us=%.3f x102_us=%.3f saved_us=%.3f\n",
                    gpu, int(sigmoid), mask, us[0], us[1], us[0] - us[1]);
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3 || std::strcmp(argv[2], "--guarded") ||
        (std::strcmp(argv[1], "0") && std::strcmp(argv[1], "1"))) return 2;
    std::signal(SIGPIPE, SIG_IGN);
    const int gpu = argv[1][0] - '0';
    Pair pair;
    int rc = 0;
    try {
        checkpoint("start");
        CHECK(musaSetDevice(gpu));
        pair.run(gpu);
    } catch (Failure error) {
        rc = int(error);
    }
    if (!pair.close() && !rc) rc = int(Failure::runtime);
    return rc;
}
