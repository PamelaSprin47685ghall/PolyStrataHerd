#include "prefill.hpp"
#include "hook_pad.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GGML_COMMON_DECL_HIP
#include <strata/quant/strata-quant-common.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
namespace gm = herd::grouped_moe;
namespace ref = strata::kernels;

void ck(hipError_t error) {
    if (error == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorString(error));
    std::exit(1);
}

void need(bool ok) {
    if (!ok) std::abort();
}

decltype(&ref::gemm_iq_i8_grouped) stock_product = &ref::gemm_iq_i8_grouped;
int hooked_calls;

bool hooked_product(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                    const int32_t* bounds, int matrices, int max_rows, const int32_t* ids, float* y, int64_t ld,
                    void* stream, const int32_t* from, const int64_t* offsets) {
    ++hooked_calls;
    return stock_product(type, w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets);
}

void install_fixture() {
    void* target = reinterpret_cast<void*>(&ref::gemm_iq_i8_grouped);
    gm::prepare_hook_pad(target, "gemm_iq_i8_grouped", true);
    void* trampoline = nullptr;
    need(DobbyHook(target, reinterpret_cast<void*>(&hooked_product), &trampoline) == 0 && trampoline);
    stock_product = reinterpret_cast<decltype(stock_product)>(trampoline);
}

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { ck(hipMalloc(&p, n * sizeof(T))); }
    ~Buffer() { ck(hipFree(p)); }
    Buffer(const Buffer&) = delete;
    void upload(const std::vector<T>& data) { ck(hipMemcpy(p, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice)); }
};

__device__ uint32_t hash(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}

template<class T> __global__ void init(T* base, size_t count) {
    for (size_t t = blockIdx.x * blockDim.x + threadIdx.x; t < count; t += blockDim.x * gridDim.x) {
        if constexpr (std::is_same_v<T, float>) base[t] = float(int(hash(t) % 512) - 256) * 0x1p-7f;
        else {
            T w;
            auto* p = reinterpret_cast<unsigned char*>(&w);
            for (size_t i = 0; i < sizeof(w); i += 4) {
                const unsigned u = hash(t * 37 + i / 4);
                for (size_t j = 0; j < 4 && i + j < sizeof(w); ++j) p[i + j] = u >> (8 * j);
            }
            const half d = __float2half(float(int(t % 63) - 31) * 0x1p-11f);
            if constexpr (requires { w.dm; }) w.dm = __halves2half2(d, __float2half(float(t % 31) * 0x1p-12f));
            else w.d = d;
            base[t] = w;
        }
    }
}

struct Graph {
    hipGraph_t graph;
    hipGraphExec_t exec;
    template<class Launch> Graph(hipStream_t stream, int count, Launch launch) {
        ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        for (int i = 0; i < count; ++i) launch();
        ck(hipStreamEndCapture(stream, &graph));
        ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    }
    ~Graph() { ck(hipGraphExecDestroy(exec)); ck(hipGraphDestroy(graph)); }
    Graph(const Graph&) = delete;
};

template<class W> void run(int type, int n, int k, int seats, int matrices, bool indirect, bool bench, hipStream_t stream) {
    constexpr int qk = std::is_same_v<W, block_q8_0> ? 32 : 256;
    const size_t padded = (size_t(n) * (k / qk) * sizeof(W) + 15) / 16 * 16;
    const int ld = n + (bench ? 0 : 7);
    const bool indexed = matrices > 1 && k != 512;
    std::vector<int32_t> b{0};
    int largest = 0;
    for (int i = 0; i < matrices; ++i) {
        const bool empty = matrices >= 128 ? i % 5 != 0 : i % 11 == 0;
        const int count = matrices == 1 ? seats : empty ? 0 : seats - (i * 13) % (seats - 1);
        b.push_back(b.back() + count);
        largest = std::max(largest, count);
    }
    const int placed = b.back(), rows = indexed ? 1024 : placed;
    const size_t elems = size_t(placed) * ld;
    std::vector<int32_t> ids(placed), from(placed);
    std::vector<int64_t> offsets(matrices);
    for (int i = 0; i < placed; ++i) {
        ids[i] = indirect && !bench && i % 23 == 0 ? -1 : placed - i - 1;
        from[i] = (i * 19 + 3) % rows;
    }
    for (int e = 0; e < matrices; ++e) offsets[e] = int64_t(matrices - 1 - e) * padded;

    Buffer<unsigned char> weights(padded * matrices);
    for (int e = 0; e < matrices; ++e)
        init<<<128, 128, 0, stream>>>(reinterpret_cast<W*>(weights.p + padded * e), size_t(n) * (k / qk));
    Buffer<float> raw(size_t(rows) * k), out(elems);
    Buffer<unsigned char> x(size_t(rows) * k * 5 / 4);
    Buffer<int32_t> db(b.size()), did(ids.size()), dfrom(from.size());
    Buffer<int64_t> at(offsets.size());
    db.upload(b); did.upload(ids); dfrom.upload(from); at.upload(offsets);
    init<<<128, 128, 0, stream>>>(raw.p, size_t(rows) * k);
    ref::gemm_iq_i8_quantize(raw.p, nullptr, k, rows, k, x.p, stream);

    const auto product = [&](bool fast) {
        const auto* id = matrices > 1 ? did.p : nullptr;
        const auto* src = indexed ? dfrom.p : nullptr;
        const auto* off = indirect ? at.p : nullptr;
        const auto* bounds = fast && matrices == 1 ? nullptr : db.p;
        need((fast ? gm::prefill_i8 : stock_product)(type, weights.p, padded, n, k, x.p, rows, bounds,
                                                             matrices, largest, id, out.p, ld, stream, src, off));
    };
    const auto get = [&] {
        std::vector<float> result(elems);
        ck(hipMemcpyAsync(result.data(), out.p, elems * sizeof(float), hipMemcpyDeviceToHost, stream));
        ck(hipStreamSynchronize(stream));
        return result;
    };
    const auto clear = [&] { ck(hipMemsetAsync(out.p, 0, elems * sizeof(float), stream)); };
    clear(); product(false); const auto stock = get();
    if (!bench && indirect && hooked_calls == 0) {
        install_fixture();
        clear();
        need(ref::gemm_iq_i8_grouped(type, weights.p, padded, n, k, x.p, rows, db.p, matrices, largest,
                                    did.p, out.p, ld, stream, indexed ? dfrom.p : nullptr, at.p));
        need(hooked_calls == 1);
        const auto via_hook = get();
        need(std::memcmp(via_hook.data(), stock.data(), elems * sizeof(float)) == 0);
        need(DobbyDestroy(reinterpret_cast<void*>(&ref::gemm_iq_i8_grouped)) == 0);
        stock_product = &ref::gemm_iq_i8_grouped;
        std::puts("padded GEMM Dobby entry and trampoline match the unhooked product");
    }
    clear(); product(true); const auto eager = get();
    double error = 0, norm = 0;
    for (size_t i = 0; i < elems; ++i) {
        const double delta = double(eager[i]) - stock[i];
        error += delta * delta;
        norm += double(stock[i]) * stock[i];
    }
    const double rel = std::sqrt(error / norm);
    std::printf("prefill type=%d K=%d N=%d mats=%d tile-max=%d rel-L2=%.9g bitwise=%s\n", type, k, n, matrices,
                largest, rel, std::memcmp(eager.data(), stock.data(), elems * sizeof(float)) == 0 ? "yes" : "no");
    if (type == 17 || type == 22) need(std::memcmp(eager.data(), stock.data(), elems * sizeof(float)) == 0);
    else need(rel <= 1e-4);
    Graph check(stream, 1, [&] { product(true); });
    clear(); ck(hipGraphLaunch(check.exec, stream));
    need(get() == eager);
    if (!bench) return;

    hipEvent_t start, finish;
    ck(hipEventCreate(&start)); ck(hipEventCreate(&finish));
    for (int chunks : {4, 16}) {
        Graph fast(stream, chunks, [&] { product(true); }), base(stream, chunks, [&] { product(false); });
        std::printf("prefill type=%d K=%d N=%d mats=%d %dK B/A/A/B us/chunk:", type, k, n, matrices, chunks);
        for (const Graph* g : {&fast, &base, &base, &fast}) {
            ck(hipGraphLaunch(g->exec, stream));
            ck(hipEventRecord(start, stream));
            for (int i = 0; i < 3; ++i) ck(hipGraphLaunch(g->exec, stream));
            ck(hipEventRecord(finish, stream)); ck(hipEventSynchronize(finish));
            float ms;
            ck(hipEventElapsedTime(&ms, start, finish));
            std::printf(" %.2f", 1000 * ms / (3 * chunks));
        }
        std::puts("");
    }
    ck(hipEventDestroy(start)); ck(hipEventDestroy(finish));
}

void reject_table_cct(hipStream_t stream) {
    int32_t dummy_b[2] = {0, 1};
    const uint8_t* dummy_p = reinterpret_cast<const uint8_t*>(0x1000);
    float* dummy_y = reinterpret_cast<float*>(0x2000);
    const struct {
        const char* name;
        int type, n, k, mats, max_rows;
        int64_t rows;
        const int32_t* bounds;
    } rejects[] = {
        {"null-bounds-multi-mats", 18, 512, 2048, 2, 16, 16, nullptr},
        {"null-bounds-rows-mismatch", 8, 2048, 2048, 1, 16, 32, nullptr},
        {"unaligned-k-iq", 18, 512, 1056, 2, 16, 16, dummy_b},
        {"unaligned-k-q8", 8, 512, 1040, 1, 16, 16, dummy_b},
        {"zero-n", 18, 0, 2048, 2, 16, 16, dummy_b},
        {"zero-max-rows", 18, 512, 2048, 2, 0, 16, dummy_b},
        {"zero-mats", 18, 512, 2048, 0, 16, 16, dummy_b},
        {"unsupported-q5k", 13, 512, 2048, 2, 16, 16, dummy_b},
        {"unsupported-type99", 99, 512, 2048, 2, 16, 16, dummy_b},
    };
    for (const auto& c : rejects) {
        need(!gm::prefill_i8(c.type, dummy_p, 0, c.n, c.k, dummy_p, c.rows, c.bounds, c.mats, c.max_rows,
                             nullptr, dummy_y, std::max(1, c.n), stream));
    }
    std::puts("HIP prefill_i8 CCT reject table (9/9 boundary signatures): PASS");
}
} // namespace

int main(int argc, char** argv) {
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    int devices;
    const auto status = hipGetDeviceCount(&devices);
    if (status == hipErrorNoDevice) return 77;
    ck(status);
    if (!devices) return 77;
    hipDeviceProp_t prop;
    ck(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1030", 7) != 0) return 77;
    hipStream_t s;
    ck(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    const bool iq3s = argc == 2 && std::strcmp(argv[1], "--bench-iq3s") == 0;
    const bool narrow = argc == 2 && std::strcmp(argv[1], "--bench-iq3-narrow") == 0;
    if (argc == 2 && std::strcmp(argv[1], "--bench-iq-mid") == 0) {
        for (const int rows : {31, 57, 121}) {
            run<block_iq2_xs>(17, 1024, 2048, rows, 256, false, true, s);
            run<block_iq2_s>(22, 1024, 2048, rows, 256, false, true, s);
        }
        run<block_iq3_xxs>(18, 1024, 2048, 57, 256, false, true, s);
        run<block_iq3_xxs>(18, 2048, 512, 57, 256, false, true, s);
        run<block_iq3_s>(21, 1024, 2048, 57, 256, false, true, s);
        run<block_iq3_s>(21, 2048, 512, 57, 256, false, true, s);
    } else if (narrow) {
        run<block_iq3_xxs>(18, 1024, 2048, 24, 256, false, true, s);
        run<block_iq3_xxs>(18, 2048, 512, 24, 256, false, true, s);
        run<block_iq3_s>(21, 1024, 2048, 24, 256, false, true, s);
        run<block_iq3_s>(21, 2048, 512, 24, 256, false, true, s);
    } else if (iq3s) {
        run<block_iq3_s>(21, 1024, 2048, 121, 24, true, true, s);
        run<block_iq3_s>(21, 2048, 512, 121, 24, true, true, s);
        run<block_iq3_s>(21, 1024, 2048, 121, 256, false, true, s);
        run<block_iq3_s>(21, 2048, 512, 121, 256, false, true, s);
    } else if (bench) {
        for (const auto [n, k] : {std::pair{512, 2048}, {2048, 4096}, {4096, 2048}, {8192, 2048}})
            run<block_q8_0>(8, n, k, 1024, 1, false, true, s);
        run<block_iq3_xxs>(18, 1024, 2048, 121, 24, false, true, s);
        run<block_iq3_xxs>(18, 2048, 512, 121, 24, false, true, s);
        run<block_iq3_xxs>(18, 1024, 2048, 121, 256, false, true, s);
        run<block_iq3_xxs>(18, 2048, 512, 121, 256, false, true, s);
    } else {
        reject_table_cct(s);
        run<block_q8_0>(8, 91, 1056, 137, 1, false, false, s);
        run<block_q8_0>(8, 260, 2048, 137, 1, false, false, s);
        run<block_q8_0>(8, 260, 8192, 65, 1, false, false, s);
        run<block_iq2_xs>(17, 97, 2048, 57, 9, true, false, s);
        run<block_iq2_s>(22, 97, 512, 31, 5, true, false, s);
        run<block_iq2_s>(22, 1024, 2048, 29, 9, true, false, s);
        run<block_iq2_s>(22, 1024, 2048, 57, 9, true, false, s);
        run<block_iq2_s>(22, 2048, 512, 57, 9, true, false, s);
        run<block_iq3_xxs>(18, 97, 2048, 107, 9, true, false, s);
        run<block_iq3_xxs>(18, 97, 512, 31, 5, true, false, s);
        run<block_iq3_xxs>(18, 1024, 2048, 29, 9, true, false, s);
        run<block_iq3_xxs>(18, 1024, 2048, 121, 24, false, false, s);
        run<block_iq3_s>(21, 1024, 2048, 29, 9, true, false, s);
        run<block_iq3_s>(21, 1024, 2048, 121, 24, true, false, s);
        run<block_iq3_s>(21, 2048, 512, 27, 24, true, false, s);
        // Q2_K prefill parity (if upstream gemm_iq_i8_takes supports type 10 on this HIP device,
        // grouped-moe prefill_i8 must match it across gate/up and down shapes).
        if (ref::gemm_iq_i8_takes(10, 2048)) {
            run<block_q2_K>(10, 1024, 2048, 57, 9, true, false, s);
            run<block_q2_K>(10, 2048, 512, 57, 9, true, false, s);
        }
    }
    ck(hipStreamDestroy(s));
}
