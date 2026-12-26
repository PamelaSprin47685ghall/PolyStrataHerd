/* Link the three production objects from the same gfx1030 build. Run one arm
   per process: the production dispatcher caches its environment on first use.
   f=features/grouped-moe; o=build/rocm-gfx1030/$f/CMakeFiles/herd_feature_grouped-moe.dir/src
   hipcc --offload-arch=gfx1030 -std=c++20 -DSTRATA_USE_HIP -O3 -I$f/src \
     -c $f/tests/rocm_u4_pf_tile64_parity.hip -o /tmp/u4_pf_test.o
   hipcc --offload-arch=gfx1030 /tmp/u4_pf_test.o \
     $o/imma_{u4_experts,gr_u4_asym,repack}.hip.o -o /tmp/u4_pf_test
   export LD_LIBRARY_PATH=/opt/rocm/lib
   HERD_ROCM_U4_PF_TILE64=0 /tmp/u4_pf_test reference /tmp/u4_pf.gold
   HERD_ROCM_U4_PF_TILE64=1 /tmp/u4_pf_test compare /tmp/u4_pf.gold
*/
#include "imma_u4_experts.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace gm = herd::grouped_moe;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void check(hipError_t err, int line) {
    if (err != hipSuccess) throw std::runtime_error(std::to_string(line) + ": " + hipGetErrorString(err));
}
#define HIP(expr) check((expr), __LINE__)

struct Buffer {
    static constexpr int guard = 256;
    static constexpr unsigned char sentinel = 0xff;
    unsigned char* base{};
    size_t bytes;
    explicit Buffer(size_t size) : bytes(size) {
        HIP(hipMalloc(&base, size + 2 * guard));
        HIP(hipMemset(base, sentinel, size + 2 * guard));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { (void)hipFree(base); }
    unsigned char* ptr() const { return base + guard; }
    float* floats() const { return reinterpret_cast<float*>(ptr()); }
    void upload(const void* data) const { HIP(hipMemcpy(ptr(), data, bytes, hipMemcpyHostToDevice)); }
    void guards() const {
        std::array<unsigned char, guard> data;
        for (auto p : {base, ptr() + bytes}) {
            HIP(hipMemcpy(data.data(), p, guard, hipMemcpyDeviceToHost));
            for (auto v : data) require(v == sentinel, "device buffer guard overwritten");
        }
    }
};

// Keep the first three weight rows at the two U4 extrema and the zero code.
// In all other rows vary both nibbles, K groups, lane and output tile.
void weights(gm::ImmaU4DenseMeta& w, Buffer& dst) {
    std::vector<unsigned char> data(dst.bytes);
    uint32_t rng = 0x84b30a9du;
    for (int n = 0; n < w.n_out_padded; ++n) {
        uint32_t sum = 0;
        for (int t = 0; t < w.n_in/128; ++t) {
            const size_t base = ((n/64) * (w.n_in/128) + t) * 4096 + (n%64)*64;
            for (int i = 0; i < 64; ++i) {
                rng = 1664525u * rng + 1013904223u;
                const unsigned char code = n == 0 ? 0 : n == 1 ? 255 : n == 2 ? 0x88 : rng >> 24;
                data[base+i] = code;
                sum += (code & 15) + (code >> 4);
            }
        }
        const float scale = (n%317 + 1) / 1021.f;
        std::memcpy(data.data() + w.scales_off + n*4, &scale, 4);
        std::memcpy(data.data() + w.wsums_off + n*4, &sum, 4);
    }
    if (w.smooth_off) {
        for (int k = 0; k < w.n_in; ++k) {
            const uint16_t s = k%3 == 0 ? 0x3800 : k%3 == 1 ? 0x3c00 : 0x4000;
            std::memcpy(data.data() + w.smooth_off + k*2, &s, 2);
        }
    }
    dst.upload(data.data());
}

// The first node quantizes the actual FP32 activation. Reject a silent R4
// fallback on the candidate as well as an unintended fast path on the tail.
void verify_grid(hipGraph_t graph, int rows, int padded, bool tiled) {
    size_t n = 0;
    HIP(hipGraphGetNodes(graph, nullptr, &n));
    require(n == 2, "expected quantization and projection only");
    hipGraphNode_t nodes[2];
    HIP(hipGraphGetNodes(graph, nodes, &n));
    int quant = 0, projection = 0;
    for (auto node : nodes) {
        hipKernelNodeParams p{};
        HIP(hipGraphKernelNodeGetParams(node, &p));
        require(p.blockDim.x == 256 && p.blockDim.y == 1 && p.blockDim.z == 1 && p.gridDim.z == 1,
                "unexpected launch geometry");
        quant += p.gridDim.x == unsigned(rows) && p.gridDim.y == 1;
        projection += p.gridDim.x == unsigned(padded/64) &&
                      p.gridDim.y == unsigned(tiled ? rows/64 : (rows+3)/4);
    }
    require(quant == 1 && projection == 1, "wrong quantization or projection grid");
}

// The event interval includes both nodes, but no host copies or allocation.
float time_us(hipGraphExec_t exec, hipStream_t stream) {
    hipEvent_t a, b;
    HIP(hipEventCreate(&a)); HIP(hipEventCreate(&b));
    constexpr int repetitions = 12;
    std::array<float, 5> times{};
    for (float& us : times) {
        HIP(hipEventRecord(a, stream));
        for (int i = 0; i < repetitions; ++i) HIP(hipGraphLaunch(exec, stream));
        HIP(hipEventRecord(b, stream)); HIP(hipEventSynchronize(b));
        HIP(hipEventElapsedTime(&us, a, b));
        us *= 1000.f / repetitions;
    }
    HIP(hipEventDestroy(a)); HIP(hipEventDestroy(b));
    std::sort(times.begin(), times.end());
    return times[times.size()/2];
}

void exercise(hipStream_t stream, std::fstream& file, bool candidate, int k, int n, int rows,
              bool eligible, bool smooth = false, int trim = 0) {
    const bool tiled = candidate && eligible;
    std::printf("K=%d N=%d pad=%d rows=%d smooth=%d tile=%d ", k, n-trim, n, rows, smooth, tiled);
    std::fflush(stdout);
    gm::ImmaU4DenseMeta w{};
    w.n_in = k; w.n_out = n-trim; w.n_out_padded = n;
    w.scales_off = gm::imma_u4_scales_off(k,n);
    w.wsums_off = gm::imma_u4_wsums_off(k,n);
    w.smooth_off = smooth ? gm::imma_u4_smooth_off(k,n) : 0;
    w.total_bytes = smooth ? gm::imma_u4_smooth_bytes(k,n) : gm::imma_u4_bytes(k,n);
    Buffer packed(w.total_bytes), scratch(gm::imma_compact_x_bytes(k, rows));
    w.base = packed.ptr();
    weights(w, packed);
    Buffer x(size_t(rows)*k*4), y(size_t(rows)*w.n_out*4);
    std::vector<float> input(size_t(rows)*k);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < k; ++c) {
            const int v = (c*53 + r*79 + (c^r)*29) % 1031 - 515;
            input[r*k+c] = r == 0 ? 0.f : r == 1 ? 127.f : r == 2 ? -127.f : v / 137.f;
        }
    }
    x.upload(input.data());
    // Complete default-stream buffer initialization before nonblocking capture.
    HIP(hipDeviceSynchronize());
    hipGraph_t graph;
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    const bool dispatched = gm::imma_u4_dense_prefill(w, x.floats(), y.floats(), rows, scratch.ptr(),
                                                      scratch.bytes, stream, -0.731f);
    HIP(hipStreamEndCapture(stream, &graph));
    require(dispatched, "product declined supported prefill");
    verify_grid(graph, rows, n, tiled);
    hipGraphExec_t exec;
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    HIP(hipGraphLaunch(exec, stream)); HIP(hipStreamSynchronize(stream));
    std::vector<float> actual(y.bytes/4);
    HIP(hipMemcpy(actual.data(), y.ptr(), y.bytes, hipMemcpyDeviceToHost));
    for (float v : actual) require(std::isfinite(v), "non-finite or unwritten output");
    for (int i = 0; i < w.n_out; ++i) require(actual[i] == 0.f, "nonzero result for zero input");
    for (int r = 0; r < rows; ++r) require(actual[r*w.n_out+2] == 0.f, "incorrect U4 bias cancellation");
    require(actual[w.n_out] > 0 && actual[w.n_out+1] < 0 && actual[2*w.n_out] < 0 && actual[2*w.n_out+1] > 0,
            "wrong sign for extreme U4 weights or activation");
    if (candidate) {
        std::vector<uint32_t> gold(actual.size());
        file.read(reinterpret_cast<char*>(gold.data()), y.bytes);
        for (size_t i = 0; i < actual.size(); ++i) {
            const auto bits = std::bit_cast<uint32_t>(actual[i]);
            if (bits != gold[i]) {
                std::fprintf(stderr, "row=%zu col=%zu reference=%08x actual=%08x\n", i/w.n_out, i%w.n_out, gold[i], bits);
                throw std::runtime_error("output bit mismatch");
            }
        }
    } else {
        file.write(reinterpret_cast<const char*>(actual.data()), y.bytes);
    }
    const float us = time_us(exec, stream);
    HIP(hipGraphExecDestroy(exec));
    for (auto p : {&packed, &x, &scratch, &y}) p->guards();
    std::printf("outputs=%zu pair_us=%.3f effective_TOPs=%.3f\n", actual.size(), us,
                2.0 * rows * k * w.n_out / (us * 1e6));
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3, "usage: test reference|compare GOLD");
        const bool candidate = std::string(argv[1]) == "compare";
        require(candidate || std::string(argv[1]) == "reference", "bad mode");
        const char* enabled = std::getenv("HERD_ROCM_U4_PF_TILE64");
        require(candidate ? (!enabled || !std::strcmp(enabled, "1")) : (enabled && !std::strcmp(enabled, "0")),
                "wrong HERD_ROCM_U4_PF_TILE64 for run");
        require(!std::getenv("HERD_ROCM_U4_C64_FW_VEC_LOAD"), "use the production R4 baseline");
        std::fstream file;
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(argv[2], std::ios::binary | (candidate ? std::ios::in : std::ios::out | std::ios::trunc));
        hipStream_t stream;
        HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        constexpr int shapes[][2] = {{2048,2048}, {2048,3072}, {2048,3840}, {2048,4608},
                                     {1024,2048}, {1280,2048}, {1536,2048}};
        for (const auto& [k,n] : shapes) {
            exercise(stream, file, candidate, k,n,1024,true);
            exercise(stream, file, candidate, k,n,960,true);
            exercise(stream, file, candidate, k,n,512,true,true);
            exercise(stream, file, candidate, k,n,31,false);
        }
        exercise(stream, file, candidate, 2048,2048,448,false);
        exercise(stream, file, candidate, 2048,2048,513,false);
        exercise(stream, file, candidate, 2048,2048,512,false,false,1);
        exercise(stream, file, candidate, 256,2048,512,false);
        HIP(hipStreamDestroy(stream));
        if (candidate) require(file.peek() == std::char_traits<char>::eof(), "extra reference output");
        file.close();
        std::puts(candidate ? "PASS bitwise parity and grid checks" : "PASS reference and grid checks");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
