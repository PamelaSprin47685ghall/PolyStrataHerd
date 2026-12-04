#include "grouped.hpp"
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include "prefill.hpp"
#endif

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define GGML_COMMON_DECL_CUDA
using hipError_t = cudaError_t;
using hipStream_t = cudaStream_t;
#define hipSuccess cudaSuccess
#define hipGetErrorString cudaGetErrorString
#define hipMalloc cudaMalloc
#define hipFree cudaFree
#define hipMemcpy cudaMemcpy
#define hipMemcpyHostToDevice cudaMemcpyHostToDevice
#define hipMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define hipStreamSynchronize cudaStreamSynchronize
#define hipStreamCreate cudaStreamCreate
#define hipStreamDestroy cudaStreamDestroy
#define hipGetDeviceCount cudaGetDeviceCount
#define hipDeviceSynchronize cudaDeviceSynchronize
#define hipGraph_t cudaGraph_t
#define hipGraphExec_t cudaGraphExec_t
#define hipStreamCaptureModeThreadLocal cudaStreamCaptureModeThreadLocal
#define hipStreamBeginCapture cudaStreamBeginCapture
#define hipStreamEndCapture cudaStreamEndCapture
#define hipGraphInstantiate cudaGraphInstantiate
#define hipMemsetAsync cudaMemsetAsync
#define hipGraphLaunch cudaGraphLaunch
#define hipGraphExecDestroy cudaGraphExecDestroy
#define hipGraphDestroy cudaGraphDestroy
#define hipErrorNoDevice cudaErrorNoDevice
#define hipDeviceProp_t cudaDeviceProp
#define hipGetDeviceProperties cudaGetDeviceProperties
#define hipStreamNonBlocking cudaStreamNonBlocking
#define hipStreamCreateWithFlags cudaStreamCreateWithFlags
#else
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define GGML_COMMON_DECL_HIP
#endif
#include <strata/quant/strata-quant-common.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace gm = herd::grouped_moe;
namespace ref = strata::kernels;
constexpr int experts = 256, top = 8, max_r = gm::max_rows;
constexpr int width = 4096, max_slots = max_r * top;

void ck(hipError_t error) {
    if (error == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorString(error));
    std::exit(1);
}
void require(bool ok, const char* message, int type = 0, int rows = 0) {
    if (ok) return;
    std::fprintf(stderr, "%s type=%d rows=%d\n", message, type, rows);
    std::exit(1);
}

template<typename T> struct Device {
    T* p;
    explicit Device(size_t n) { ck(hipMalloc(&p, n * sizeof(T))); }
    ~Device() { ck(hipFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const T* data, size_t n) const {
        ck(hipMemcpy(p, data, n * sizeof(T), hipMemcpyHostToDevice));
        // Pageable host copies can return after staging, before the device copy.
        ck(hipDeviceSynchronize());
    }
    void get(T* data, size_t n) const { ck(hipMemcpy(data, p, n * sizeof(T), hipMemcpyDeviceToHost)); }
};

// Exercise the entire GGUF integer code domain, but choose finite half
// scales (including negative and zero scales) independently of the codes.
template<typename T>
std::vector<T> weights(size_t n, std::mt19937& rng) {
    std::vector<T> w(n);
    for (auto& b : w) {
        auto* raw = reinterpret_cast<unsigned char*>(&b);
        for (size_t i = 0; i < sizeof(T); i += sizeof(uint32_t)) {
            const uint32_t bits = rng();
            std::memcpy(raw + i, &bits, std::min(sizeof(T) - i, sizeof(bits)));
        }
        const half d = __float2half(float(int(rng() % 101) - 50) * 0x1p-12f);
        if constexpr (requires { b.dm; }) b.dm = __halves2half2(d, __float2half(float(rng() % 31) * 0x1p-13f));
        else if constexpr (requires { b.d; }) b.d = d;
        else {
            uint16_t bits;
            std::memcpy(&bits, &d, sizeof(bits));
            for (int i = 0; i < 4; ++i)
                b.scales[2 * i + 1] = (b.scales[2 * i + 1] & 15) | (((bits >> (4 * i)) & 15) << 4);
        }
    }
    return w;
}

std::vector<float> read(const Device<float>& y, size_t n, hipStream_t stream) {
    ck(hipStreamSynchronize(stream));
    std::vector<float> host(n);
    y.get(host.data(), n);
    return host;
}

void compare(const std::vector<float>& ref, const std::vector<float>& got, int type, int rows) {
    double error = 0, norm = 0, peak = 0, max_abs = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            std::fprintf(stderr, "nonfinite index=%zu upstream=%g candidate=%g\n", i, ref[i], got[i]);
            require(false, "nonfinite output", type, rows);
        }
        const double delta = double(got[i]) - ref[i];
        error += delta * delta;
        norm += double(ref[i]) * ref[i];
        peak = std::max(peak, std::abs(double(ref[i])));
        max_abs = std::max(max_abs, std::abs(delta));
    }
    if (!(error <= norm * 1e-10 && max_abs <= peak * 5e-6)) {
        std::fprintf(stderr, "rel-L2=%g max-abs=%g peak=%g\n", std::sqrt(error / norm), max_abs, peak);
        require(false, "upstream numerical parity", type, rows);
    }
}

void exact(const std::vector<float>& a, const std::vector<float>& b, int type, int rows) {
    require(a.size() <= b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
            "row/replay not bit invariant", type, rows);
}

template<typename Launch>
void capture(hipStream_t stream, const Device<float>& y, const std::vector<float>& eager,
             int type, int rows, Launch launch) {
    hipGraph_t graph;
    hipGraphExec_t exec;
    ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    launch();
    ck(hipStreamEndCapture(stream, &graph));
    ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int repeat = 0; repeat < 2; ++repeat) {
        ck(hipMemsetAsync(y.p, 0, eager.size() * sizeof(float), stream));
        ck(hipGraphLaunch(exec, stream));
        exact(eager, read(y, eager.size(), stream), type, rows);
    }
    ck(hipGraphExecDestroy(exec));
    ck(hipGraphDestroy(graph));
}



template<typename W>
void routed(int type, int k, int n, int x_every, const Device<block_q8_1>& x,
            std::mt19937& rng, hipStream_t stream) {
    const int value_block = type == 8 || type == 20 ? 32 : type == 42 ? 64 : 256, sy = n + 3;
    const size_t matrix = size_t(n) * (k / value_block), offset = 2;
    // Prefixes contain exactly 50/64 and 75/104 unique assignments. Include
    // a persistent hot expert to exercise singleton, pair and >2 tiles.
    std::vector<int32_t> id(max_slots);
    int order[experts];
    for (int e = 0; e < experts; ++e) order[e] = e;
    std::shuffle(order, order + experts, rng);
    int used = 0;
    for (int r = 0; r < max_r; ++r) {
        const int repeats = r == 0 ? 0 : r < 8 ? 2 : 3;
        for (int j = 0; j < top; ++j)
            id[r * top + j] = order[j < repeats ? (j == 0 ? 0 : 1 + (r * 5 + j) % (used - 1)) : used++];
    }
    Device<W> w((matrix + offset) * used);
    const auto host = weights<W>((matrix + offset) * used, rng);
    w.put(host.data(), host.size());
    const void* ptrs[experts] = {};
    for (int e = 0; e < used; ++e) ptrs[order[e]] = w.p + e * (matrix + offset);
    Device<const void*> table(experts);
    table.put(ptrs, experts);
    Device<int32_t> ids(max_slots);
    ids.put(id.data(), id.size());
    Device<gm::Groups> groups(1);
    Device<float> a(max_slots * sy), b(max_slots * sy);
    ref::MmvqIds aa{table.p, ids.p, offset * sizeof(W), x.p, size_t(k / 32) * sizeof(block_q8_1),
                    x_every, a.p, size_t(sy)};
    auto bb = aa;
    bb.y = b.p;
    bb.group_buf = groups.p;
    bb.group_ready = true;
    auto upstream = [&](int count) { require(ref::native_mmvq_ids(type, aa, count, k, n, stream), "upstream refused", type); };
    auto grouped = [&](int count) {
        if (gm::routed_supported(type, k)) gm::group(ids.p, count, groups.p, stream);
        if (!gm::routed(type, bb, count, k, n, stream)) {
            auto fallback = aa;
            fallback.y = b.p;
            require(ref::native_mmvq_ids(type, fallback, count, k, n, stream), "upstream fallback refused", type);
        }
    };
    std::vector<float> full;
    for (int rows = max_r; rows > 0; --rows) {
        const int slots = rows * top, len = slots * sy;
        ck(hipMemsetAsync(a.p, 0, len * sizeof(float), stream));
        ck(hipMemsetAsync(b.p, 0, len * sizeof(float), stream));
        upstream(slots);
        grouped(slots);
        const auto want = read(a, len, stream), got = read(b, len, stream);
        compare(want, got, type, rows);
        if (rows == max_r) full = got;
        exact(got, full, type, rows);
        capture(stream, b, got, type, rows, [&] { grouped(slots); });
    }
    if (gm::routed_supported(type, k)) {
        const int len = max_slots * sy;
        hipGraph_t graph;
        hipGraphExec_t exec;
        ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        grouped(max_slots);
        ck(hipStreamEndCapture(stream, &graph));
        ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        // Change both IDs and number of groups without recapturing.
        for (int j = 0; j < max_slots; ++j) id[j] = order[j % top];
        ids.put(id.data(), id.size());
        ck(hipMemsetAsync(a.p, 0, len * sizeof(float), stream));
        ck(hipMemsetAsync(b.p, 0, len * sizeof(float), stream));
        upstream(max_slots);
        grouped(max_slots);
        const auto eager = read(b, len, stream);
        compare(read(a, len, stream), eager, type, max_r);
        ck(hipMemsetAsync(b.p, 0, len * sizeof(float), stream));
        ck(hipMemsetAsync(groups.p, 0, sizeof(gm::Groups), stream));
        ck(hipGraphLaunch(exec, stream));
        exact(eager, read(b, len, stream), type, max_r);
        ck(hipGraphExecDestroy(exec));
        ck(hipGraphDestroy(graph));
    }
    std::printf("routed type=%d K=%d N=%d x_every=%d: R=1..16 upstream, batch and graph parity\n", type, k, n, x_every);
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
template<typename W>
void prompt(int type, int k, int quant, std::mt19937& rng, hipStream_t stream) {
    constexpr int n = 128, rows = 49, matrices = 4;
    const int32_t boundaries[] = {0, 0, 1, 16, rows};
    const size_t per = size_t(n) * (k / quant);
    const auto host = weights<W>(matrices * per, rng);
    Device<W> w(host.size());
    w.put(host.data(), host.size());
    std::vector<half> h(size_t(k) * rows);
    for (auto& v : h) v = __float2half(float(int(rng() % 129) - 64) / 128);
    Device<half> x(h.size());
    x.put(h.data(), h.size());
    Device<int32_t> b(matrices + 1);
    b.put(boundaries, matrices + 1);
    Device<float> a(rows * n), y(rows * n);
    require(ref::gemm_iq_f16_grouped(type, w.p, per * sizeof(W), n, k, x.p, k, b.p, matrices, 33, a.p, n,
                                      stream), "upstream prefill refused", type);
    auto launch = [&] {
        require(gm::cuda_prefill(type, w.p, per * sizeof(W), n, k, x.p, k, b.p, matrices, 33, y.p, n,
                                 stream), "grouped prefill refused", type);
    };
    launch();
    const auto got = read(y, rows * n, stream);
    compare(read(a, rows * n, stream), got, type, rows);
    capture(stream, y, got, type, rows, launch);
    std::printf("prefill type=%d K=%d ragged bounds: upstream and graph parity\n", type, k);
    if (type == 19 || type == 42) return; // the default pack uses FP16 for these

    const int nb = k / 32;
    Device<float> raw(h.size());
    std::vector<float> fp(h.size());
    std::transform(h.begin(), h.end(), fp.begin(), [](half v) { return __half2float(v); });
    raw.put(fp.data(), fp.size());
    Device<uint8_t> q(size_t(rows) * (k + 2 * nb * sizeof(float)));
    ref::gemm_iq_i8_quantize(raw.p, nullptr, k, rows, k, q.p, stream);
    require(ref::gemm_iq_i8_grouped(type, w.p, per * sizeof(W), n, k, q.p, rows, b.p, matrices, 33,
                                     nullptr, a.p, n, stream), "upstream INT8 prefill refused", type);
    auto launch_i8 = [&] {
        require(gm::cuda_prefill_i8(type, w.p, per * sizeof(W), n, k, q.p, rows, b.p, matrices, 33,
                                     nullptr, y.p, n, stream, nullptr, nullptr), "grouped INT8 prefill refused", type);
    };
    launch_i8();
    const auto got_i8 = read(y, rows * n, stream);
    compare(read(a, rows * n, stream), got_i8, type, rows);
    capture(stream, y, got_i8, type, rows, launch_i8);
    std::printf("INT8 prefill type=%d K=%d: upstream and graph parity\n", type, k);
}
#endif

void dense(int k, int n, int n2, const Device<block_q8_1>& x, std::mt19937& rng, hipStream_t stream) {
    const size_t second_offset = (size_t(n) * (k / 32) + 1) & ~size_t(1);
    const auto host = weights<block_q8_0>(second_offset + size_t(n2) * (k / 32), rng);
    Device<block_q8_0> w(host.size());
    w.put(host.data(), host.size());
    const auto* w2 = n2 ? w.p + second_offset : nullptr;
    Device<float> a(max_r * (n + n2)), b(max_r * (n + n2));
    auto kernel = [&](int rows) { gm::dense(w.p, x.p, b.p, k, n, rows, stream, w2, b.p + max_r * n, n2); };
    std::vector<float> full, full2;
    for (int rows = max_r; rows > 0; --rows) {
        const size_t len = size_t(max_r) * n + size_t(rows) * n2;
        ck(hipMemsetAsync(a.p, 0, len * sizeof(float), stream));
        ck(hipMemsetAsync(b.p, 0, len * sizeof(float), stream));
        for (int j = 0; j < rows; ++j) {
            const auto* one = x.p + j * (k / 32);
            ref::native_q8_0_mmvq(w.p, one, a.p + j * n, k, n, 1, stream);
            if (n2) ref::native_q8_0_mmvq(w2, one, a.p + max_r * n + j * n2, k, n2, 1, stream);
        }
        kernel(rows);
        const auto want = read(a, len, stream), got = read(b, len, stream);
        exact(want, got, 8, rows);
        const std::vector<float> first(got.begin(), got.begin() + rows * n), second(got.begin() + max_r * n, got.end());
        if (rows == max_r) { full = first; full2 = second; }
        exact(first, full, 8, rows);
        if (n2) exact(second, full2, 8, rows);
        capture(stream, b, got, 8, rows, [&] { kernel(rows); });
    }
    std::printf("dense Q8_0 K=%d N=%d N2=%d: R=1..16 upstream, batch and graph parity\n", k, n, n2);
}
} // namespace

int main(int argc, char** argv) {
    const bool head = argc == 2 && std::strcmp(argv[1], "--head") == 0;
    int devices = 0;
    const auto status = hipGetDeviceCount(&devices);
    if (status == hipErrorNoDevice) return 77;
    ck(status);
    if (devices == 0) return 77;
    hipDeviceProp_t prop;
    ck(hipGetDeviceProperties(&prop, 0));
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (prop.major != 8 || prop.minor != 6) return 77;
#else
    if (std::strncmp(prop.gcnArchName, "gfx1030", 7) != 0) return 77;
#endif
    hipStream_t stream;
    ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    std::mt19937 rng(37);
    std::vector<float> host(max_slots * width);
    for (auto& f : host) f = float(int(rng() % 1001) - 500) * 0x1p-8f;
    Device<float> raw(host.size());
    raw.put(host.data(), host.size());
    Device<block_q8_1> x(host.size() / 32);
    ref::native_quantize_q8_1(raw.p, x.p, int(host.size()), 1, stream);
#if defined(__CUDACC__) && !defined(__HIPCC__)
    for (int type : {16, 17, 19, 20, 22, 29, 42})
        require(gm::routed_supported(type, 1024), "Inkling expert type cannot fall back", type);
    if (head) return 77;
    prompt<block_q8_0>(8, 2304, 32, rng, stream);
    prompt<block_iq2_xxs>(16, 2304, 256, rng, stream);
    prompt<block_iq2_xs>(17, 2304, 256, rng, stream);
    prompt<block_iq1_s>(19, 2304, 256, rng, stream);
    prompt<block_iq4_nl>(20, 1152, 32, rng, stream);
    prompt<block_iq2_s>(22, 2304, 256, rng, stream);
    prompt<block_iq1_m>(29, 2304, 256, rng, stream);
    prompt<block_q2_0>(42, 1152, 64, rng, stream);
    dense(512, 64, 67, x, rng, stream);
    routed<block_q2_0>(42, 1152, 67, 1, x, rng, stream);
    routed<block_iq4_nl>(20, 1152, 67, 1, x, rng, stream);
    for (const int k : {512, 1024}) {
        routed<block_iq3_xxs>(18, k, 64, top, x, rng, stream);
        routed<block_iq3_s>(21, k, 64, top, x, rng, stream);
        routed<block_q2_K>(10, k, 64, top, x, rng, stream);
        routed<block_iq2_s>(22, k, 64, top, x, rng, stream);
        routed<block_iq2_xs>(17, k, 64, top, x, rng, stream);
        routed<block_iq2_xxs>(16, k, 64, top, x, rng, stream);
        routed<block_iq1_s>(19, k, 64, top, x, rng, stream);
        routed<block_iq1_m>(29, k, 65, top, x, rng, stream);
    }
#else
    if (head) {
        dense(2048, 248320, 0, x, rng, stream);
    } else {
        dense(2048, 8192, 4096, x, rng, stream);
        dense(512, 2048, 0, x, rng, stream);
        dense(2048, 512, 515, x, rng, stream);
        dense(2048, 32, 32, x, rng, stream);
        dense(4096, 2048, 0, x, rng, stream);
        dense(1056, 67, 71, x, rng, stream);
        for (const int k : {512, 2048}) {
            const int n = k == 512 ? 2048 : 512, every = k == 512 ? 1 : top;
            routed<block_iq3_xxs>(18, k, n, every, x, rng, stream);
            routed<block_iq3_s>(21, k, n, every, x, rng, stream);
            routed<block_q2_K>(10, k, n, every, x, rng, stream);
            routed<block_iq2_s>(22, k, n, every, x, rng, stream);
            routed<block_iq2_xs>(17, k, n, every, x, rng, stream);
            routed<block_q5_K>(13, k, n, every, x, rng, stream);
            routed<block_q8_0>(8, k, n, every, x, rng, stream);
        }
        routed<block_iq3_xxs>(18, 2048, 1024, top, x, rng, stream);
    }
#endif
    ck(hipStreamDestroy(stream));
}
