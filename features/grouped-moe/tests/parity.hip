#include "grouped.hpp"
#include "decode.hpp"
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
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
namespace gm = herd::grouped_moe;
namespace ref = strata::kernels;
constexpr int experts = 256, top = 8, max_r = gm::max_rows;
constexpr int width = 4096, max_slots = max_r * top;
constexpr int guard_floats = 32;
constexpr float guard = std::bit_cast<float>(0x01010101u);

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
    if (!(error <= norm * 1e-10 && max_abs <= std::min(1e-4, peak * 5e-6))) {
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
             int type, int rows, Launch launch, size_t inactive = guard_floats) {
    hipGraph_t graph;
    hipGraphExec_t exec;
    ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    launch();
    ck(hipStreamEndCapture(stream, &graph));
    ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int repeat = 0; repeat < 2; ++repeat) {
        ck(hipMemsetAsync(y.p, 1, (eager.size() + inactive) * sizeof(float), stream));
        ck(hipGraphLaunch(exec, stream));
        const auto got = read(y, eager.size() + inactive, stream);
        exact(eager, got, type, rows);
        require(std::all_of(got.begin() + eager.size(), got.end(), [](float v) { return v == guard; }),
                "graph wrote beyond output", type, rows);
    }
    ck(hipGraphExecDestroy(exec));
    ck(hipGraphDestroy(graph));
}



#if defined(__HIP_PLATFORM_AMD__)
int population_pick(int row, int slot, int population) {
    // Distinct IDs per input. The first expert is shared across all
    // compact inputs; the spread schedule visits all 48 experts.
    if (population == 12) return slot == 0 ? 0 : 1 + (row * 4 + slot - 1) % 11;
    return (row * 7 + slot) % 48;
}
#endif

template<typename W>
void routed(int type, int k, int n, int x_every, const Device<block_q8_1>& x,
            std::mt19937& rng, hipStream_t stream, [[maybe_unused]] int population = 0) {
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
#if defined(__HIP_PLATFORM_AMD__)
    if (population) {
        used = population;
        for (int r = 0; r < max_r; ++r)
            for (int j = 0; j < top; ++j)
                id[r * top + j] = order[population_pick(r, j, population)];
    }
#endif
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
    Device<float> a(max_slots * sy), b(max_slots * sy + guard_floats);
    ref::MmvqIds aa{table.p, ids.p, offset * sizeof(W), x.p, size_t(k / 32) * sizeof(block_q8_1),
                    x_every, a.p, size_t(sy)};
    auto bb = aa;
    bb.y = b.p;
    bb.group_buf = groups.p;
    bb.group_ready = true;
    auto upstream = [&](int count) { require(ref::native_mmvq_ids(type, aa, count, k, n, stream), "upstream refused", type); };
    auto grouped = [&](int count) {
        if (gm::routed_supported(type, k, n, x_every, count)) gm::group(ids.p, count, groups.p, stream);
        if (!gm::routed(type, bb, count, k, n, stream)) {
            auto fallback = aa;
            fallback.y = b.p;
            require(ref::native_mmvq_ids(type, fallback, count, k, n, stream), "upstream fallback refused", type);
        }
    };
    std::vector<float> full;
    for (int rows = max_r; rows > 0; --rows) {
        const int slots = rows * top, len = slots * sy;
        ck(hipMemsetAsync(a.p, 1, len * sizeof(float), stream));
        const size_t capacity = max_slots * sy + guard_floats;
        ck(hipMemsetAsync(b.p, 1, capacity * sizeof(float), stream));
        upstream(slots);
        grouped(slots);
        const auto want = read(a, len, stream);
        auto got = read(b, capacity, stream);
        require(std::all_of(got.begin() + len, got.end(), [](float v) { return v == guard; }),
                "expert wrote into an inactive slot", type, rows);
        got.resize(len);
        compare(want, got, type, rows);
        for (int slot = 0; slot < slots; ++slot)
            require(std::all_of(got.begin() + slot * sy + n, got.begin() + (slot + 1) * sy,
                                [](float v) { return v == guard; }), "expert wrote into output stride gap", type, rows);
        if (rows == max_r) full = got;
        exact(got, full, type, rows);
        capture(stream, b, got, type, rows, [&] { grouped(slots); }, capacity - len);
    }
    if (gm::routed_supported(type, k, n, x_every, max_slots)) {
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
        ck(hipMemsetAsync(a.p, 1, len * sizeof(float), stream));
        ck(hipMemsetAsync(b.p, 1, (len + guard_floats) * sizeof(float), stream));
        upstream(max_slots);
        grouped(max_slots);
        const auto eager = read(b, len, stream);
        compare(read(a, len, stream), eager, type, max_r);
        ck(hipMemsetAsync(b.p, 1, len * sizeof(float), stream));
        ck(hipMemsetAsync(groups.p, 0, sizeof(gm::Groups), stream));
        ck(hipGraphLaunch(exec, stream));
        exact(eager, read(b, len, stream), type, max_r);
        ck(hipGraphExecDestroy(exec));
        ck(hipGraphDestroy(graph));
    }
    std::printf("routed type=%d K=%d N=%d x_every=%d: R=1..16 upstream, batch and graph parity\n", type, k, n, x_every);
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
template<class W>
void direct_contract(int type, int k, int block, const Device<block_q8_1>& x, std::mt19937& rng, hipStream_t stream,
                     int n = 2304, bool lanes = true, int count = 2) {
    auto host = weights<W>(size_t(n) * (k / block), rng);
    Device<W> w(host.size());
    w.put(host.data(), host.size());
    Device<float> want(size_t(count) * n), got(size_t(count) * n + guard_floats);
    ref::MmvqSlots a{};
    for (int j = 0; j < count; ++j) {
        a.w[j] = w.p; a.x[j] = x.p + j * (k / 32); a.y[j] = want.p + j * n;
    }
    a.lanes = lanes;
    require(ref::native_mmvq_slots(type, a, count, k, n, stream), "native direct slots refused", type, count);
    const auto expected = read(want, size_t(count) * n, stream);
    ck(hipMemsetAsync(got.p, 1, (size_t(count) * n + guard_floats) * sizeof(float), stream));
    for (int j = 0; j < count; ++j) a.y[j] = got.p + j * n;
    auto launch = [&] {
        require(gm::cuda_direct(type, a, count, k, n, stream), "grouped direct slots refused", type, count);
    };
    launch();
    const auto actual = read(got, size_t(count) * n + guard_floats, stream);
    require(std::all_of(actual.begin() + size_t(count) * n, actual.end(), [](float v) { return v == guard; }),
            "direct wrote beyond output", type, count);
    std::vector<float> trimmed(actual.begin(), actual.begin() + size_t(count) * n);
    compare(expected, trimmed, type, count);
    capture(stream, got, trimmed, type, count, launch);
}

template<class W>
void prefill_i8_cct_case(int type, int k, int n, int block, const char* label,
                         std::mt19937& rng, hipStream_t stream) {
    // Ragged bounds: empty expert, single-row expert, cross-32-tile (33 rows), and tail expert,
    // paired with non-null ids (including -1 mask), permuted `from`, non-uniform `offsets`, and ld = n + 7.
    constexpr int matrices = 4;
    const int32_t boundaries[] = {0, 0, 1, 34, 41};
    const int placed = boundaries[matrices];
    const int max_rows = 33, src_rows = 48, ld = n + 7;
    const size_t per = size_t(n) * (k / block);
    const size_t gap = 3; // non-contiguous weight spacing in blocks
    const auto host = weights<W>(matrices * (per + gap), rng);
    Device<W> w(host.size());
    w.put(host.data(), host.size());
    std::vector<int64_t> h_off(matrices);
    for (int e = 0; e < matrices; ++e) h_off[e] = int64_t((matrices - 1 - e) * (per + gap) * sizeof(W));
    std::vector<int32_t> h_ids(placed), h_from(placed);
    for (int i = 0; i < placed; ++i) {
        h_ids[i] = (i % 13 == 0) ? -1 : (placed - 1 - i);
        h_from[i] = (i * 17 + 5) % src_rows;
    }
    std::vector<float> fp(size_t(src_rows) * k);
    for (auto& v : fp) v = float(int(rng() % 129) - 64) / 128.0f;
    Device<float> raw(fp.size());
    raw.put(fp.data(), fp.size());
    const int nb = k / 32;
    Device<uint8_t> q(size_t(src_rows) * (k + 2 * nb * sizeof(float)));
    ref::gemm_iq_i8_quantize(raw.p, nullptr, k, src_rows, k, q.p, stream);
    Device<int32_t> db(matrices + 1), did(placed), dfrom(placed);
    Device<int64_t> doff(matrices);
    db.put(boundaries, matrices + 1);
    did.put(h_ids.data(), placed);
    dfrom.put(h_from.data(), placed);
    doff.put(h_off.data(), matrices);
    const size_t out_elems = size_t(placed) * ld;
    Device<float> a(out_elems), y(out_elems + guard_floats);
    ck(hipMemsetAsync(a.p, 1, out_elems * sizeof(float), stream));
    ck(hipMemsetAsync(y.p, 1, (out_elems + guard_floats) * sizeof(float), stream));
    require(ref::gemm_iq_i8_grouped(type, w.p, (per + gap) * sizeof(W), n, k, q.p, src_rows,
                                     db.p, matrices, max_rows, did.p, a.p, ld, stream, dfrom.p, doff.p),
            "upstream indirect INT8 prefill refused", type, max_rows);
    auto launch = [&] {
        require(gm::cuda_prefill_i8(type, w.p, (per + gap) * sizeof(W), n, k, q.p, src_rows,
                                    db.p, matrices, max_rows, did.p, y.p, ld, stream, dfrom.p, doff.p),
                "grouped indirect INT8 prefill refused", type, max_rows);
    };
    launch();
    const auto want = read(a, out_elems, stream);
    const auto got_full = read(y, out_elems + guard_floats, stream);
    require(std::all_of(got_full.begin() + out_elems, got_full.end(), [](float v) { return v == guard; }),
            "indirect INT8 prefill wrote beyond output", type, max_rows);
    std::vector<float> got(got_full.begin(), got_full.begin() + out_elems);
    compare(want, got, type, max_rows);
    capture(stream, y, got, type, max_rows, launch);
    std::printf("INT8 prefill CCT[%s] type=%d K=%d N=%d indirect+masked+ragged: PASS\n", label, type, k, n);
}

void prefill_i8_cct_reject_table(hipStream_t stream) {
    int32_t dummy_b[2] = {0, 1};
    const uint8_t* dummy_p = reinterpret_cast<const uint8_t*>(0x1000);
    float* dummy_y = reinterpret_cast<float*>(0x2000);
    const struct {
        const char* name;
        int type, n, k, experts, max_rows;
        int64_t rows;
        const int32_t* bounds;
    } rejects[] = {
        {"null-bounds", 18, 512, 2048, 2, 16, 16, nullptr},
        {"unaligned-n66", 18, 66, 2048, 2, 16, 16, dummy_b},
        {"bad-k1024", 18, 512, 1024, 2, 16, 16, dummy_b},
        {"zero-max-rows", 18, 512, 2048, 2, 0, 16, dummy_b},
        {"zero-experts", 18, 512, 2048, 0, 16, 16, dummy_b},
        {"unsupported-type99", 99, 512, 2048, 2, 16, 16, dummy_b},
        {"q8-k4096-unsupported", 8, 2048, 4096, 1, 16, 16, dummy_b},
    };
    for (const auto& c : rejects) {
        const bool ok = gm::cuda_prefill_i8(c.type, dummy_p, 0, c.n, c.k, dummy_p, c.rows,
                                            c.bounds, c.experts, c.max_rows, nullptr, dummy_y, c.n,
                                            stream, nullptr, nullptr);
        require(!ok, c.name, c.type, c.max_rows);
    }
    std::puts("INT8 prefill CCT reject table (7/7 boundary signatures): PASS");
}

void direct_bounds_cct(const Device<block_q8_1>& x, hipStream_t stream) {
    // Error-prone invalid direct slot contracts must safely return false instead of launching invalid grid or OOB reads.
    Device<block_q2_K> w(size_t(514) * (2048 / 256));
    Device<float> y(9 * 514);
    ref::MmvqSlots s{};
    for (int j = 0; j < 8; ++j) {
        s.w[j] = w.p;
        s.x[j] = x.p;
        s.y[j] = y.p + j * 514;
    }
    const struct {
        const char* name;
        int type, count, k, n;
    } cases[] = {
        {"direct-unaligned-n514", 10, 2, 2048, 514},
        {"direct-zero-count", 10, 0, 2048, 512},
        {"direct-oob-count9", 10, 9, 2048, 512},
    };
    for (const auto& c : cases) {
        const bool accepted = gm::cuda_direct(c.type, s, c.count, c.k, c.n, stream);
        require(!accepted, c.name, c.type, c.count);
    }
    std::puts("cuda_direct bounds CCT (3/3 invalid slot contracts safely rejected): PASS");
}

template<class W>
void bench_direct_one(int type, int k, int n, int block, const Device<block_q8_1>& x,
                      std::mt19937& rng, hipStream_t stream) {
    constexpr int max_c = 8;
    constexpr int images = 8;
    const size_t per = size_t(n) * (k / block);
    auto host = weights<W>(images * max_c * per, rng);
    Device<W> w(host.size());
    w.put(host.data(), host.size());
    Device<float> want(max_c * n), got(max_c * n);
    cudaEvent_t s0, s1;
    ck(cudaEventCreate(&s0));
    ck(cudaEventCreate(&s1));
    for (const bool lanes : {false, true}) {
        for (const int count : {2, 8}) {
            ref::MmvqSlots stock[images]{}, cand[images]{};
            for (int im = 0; im < images; ++im) {
                stock[im].lanes = lanes;
                cand[im].lanes = lanes;
                for (int j = 0; j < count; ++j) {
                    const W* wp = w.p + (size_t(im) * max_c + j) * per;
                    stock[im].w[j] = wp;
                    stock[im].x[j] = x.p + j * (k / 32);
                    stock[im].y[j] = want.p + j * n;
                    cand[im].w[j] = wp;
                    cand[im].x[j] = x.p + j * (k / 32);
                    cand[im].y[j] = got.p + j * n;
                }
            }
            require(ref::native_mmvq_slots(type, stock[0], count, k, n, stream), "bench stock refused", type);
            const auto expected = read(want, size_t(count) * n, stream);
            if (!gm::cuda_direct(type, cand[0], count, k, n, stream)) continue;
            const auto actual = read(got, size_t(count) * n, stream);
            compare(expected, actual, type, count);

            auto measure = [&](auto fn) {
                for (int i = 0; i < 8; ++i) fn(i % images);
                ck(cudaStreamSynchronize(stream));
                float samples[5];
                constexpr int reps = 32;
                for (float& ms : samples) {
                    ck(cudaEventRecord(s0, stream));
                    for (int i = 0; i < reps; ++i) fn(i % images);
                    ck(cudaEventRecord(s1, stream));
                    ck(cudaEventSynchronize(s1));
                    ck(cudaEventElapsedTime(&ms, s0, s1));
                    ms = ms * 1000.0f / reps;
                }
                std::sort(samples, samples + 5);
                return samples[2];
            };
            const float stock_us = measure([&](int im) {
                require(ref::native_mmvq_slots(type, stock[im], count, k, n, stream), "bench stock launch", type);
            });
            const float direct_us = measure([&](int im) {
                require(gm::cuda_direct(type, cand[im], count, k, n, stream), "bench direct launch", type);
            });
            std::printf("DIRECT_BENCH type=%d k=%d n=%d count=%d lanes=%d stock_us=%.3f direct_us=%.3f speedup=%.4f parity=PASS\n",
                        type, k, n, count, lanes ? 1 : 0, stock_us, direct_us, stock_us / direct_us);
        }
    }
    ck(cudaEventDestroy(s0));
    ck(cudaEventDestroy(s1));
}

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
    Device<float> a(rows * n), y(rows * n + guard_floats);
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

void route_contract(hipStream_t stream) {
    Device<float> logits(max_r * experts), bias(experts), result(max_slots);
    Device<int32_t> ids(max_slots);
    Device<gm::Groups> group(1);
    for (const int ne : {128, 193, 256}) for (const int rows : {1, 8, 9, 13, max_r}) {
        std::vector<float> scores(rows * ne), biases(ne);
        for (int i = 0; i < ne; ++i) biases[i] = float(i % 11 - 5) * 0.125f;
        bias.put(biases.data(), biases.size());
        constexpr float scale = 1.75f;
        const auto launch = [&] {
            if (ne == 128) gm::route_sigmoid_groups(logits.p, bias.p, scale, rows, ids.p, result.p, group.p, stream);
            else gm::route_groups(logits.p, ne, rows, ids.p, result.p, group.p, stream);
        };
        hipGraph_t graph;
        hipGraphExec_t graph_exec;
        ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        launch();
        ck(hipStreamEndCapture(stream, &graph));
        ck(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        for (int pass = 0; pass < 3; ++pass) {
            for (int r = 0; r < rows; ++r) for (int i = 0; i < ne; ++i)
                scores[r * ne + i] = 0.125f * ((i * 13 + r * 71 + pass * 53) % 59 - 29);
            logits.put(scores.data(), scores.size());
            if (pass) ck(hipGraphLaunch(graph_exec, stream)); else launch();
            std::vector<int32_t> picked(rows * top);
            const auto weights = read(result, picked.size(), stream);
            ids.get(picked.data(), picked.size());
            for (int r = 0; r < rows; ++r) {
                std::vector<int> order(ne);
                std::vector<double> probability(ne), rank(ne);
                std::iota(order.begin(), order.end(), 0);
                double sum = 0.0;
                for (int i = 0; i < ne; ++i) {
                    const double score = scores[r * ne + i];
                    probability[i] = ne == 128 ? 1.0 / (1.0 + std::exp(-score)) : std::exp(score);
                    rank[i] = probability[i] + (ne == 128 ? biases[i] : 0.0);
                    sum += probability[i];
                }
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rank[a] > rank[b]; });
                if (ne != 128) for (auto& v : probability) v /= sum;
                sum = 0.0;
                for (int j = 0; j < top; ++j) sum += probability[order[j]];
                sum = std::max(sum, 0x1p-14);
                for (int j = 0; j < top; ++j) {
                    const int at = r * top + j, expert = picked[at];
                    require(expert == order[j], "router top ID or tie order", ne, rows);
                    const auto expect = probability[expert] / sum * (ne == 128 ? scale : 1.0);
                    require(std::abs(weights[at] - expect) < 2e-6, "router weight", ne, rows);
                }
            }
            gm::Groups g;
            group.get(&g, 1);
            require(g.count > 0 && g.count <= int(picked.size()), "group count", ne, rows);
            std::vector<bool> seen(picked.size());
            for (int b = 0; b < g.count; ++b) {
                require(g.start[b] + g.size[b] <= picked.size(), "group extent", ne, rows);
                for (int j = 0; j < g.size[b]; ++j) {
                    const size_t slot = g.slots[g.start[b] + j];
                    require(slot < picked.size() && !seen[slot] && picked[slot] == g.expert[b],
                            "each assignment belongs to exactly one correct expert", ne, rows);
                    seen[slot] = true;
                }
            }
            require(std::all_of(seen.begin(), seen.end(), [](bool found) { return found; }), "lost assignment", ne, rows);
        }
        ck(hipGraphExecDestroy(graph_exec));
        ck(hipGraphDestroy(graph));
    }
    std::puts("sigmoid+bias and softmax routes: CPU oracle and graph replay parity");
}

void dense(int k, int n, int n2, const Device<block_q8_1>& x, std::mt19937& rng, hipStream_t stream) {
    const size_t second_offset = (size_t(n) * (k / 32) + 1) & ~size_t(1);
    const auto host = weights<block_q8_0>(second_offset + size_t(n2) * (k / 32), rng);
    Device<block_q8_0> w(host.size());
    w.put(host.data(), host.size());
    const auto* w2 = n2 ? w.p + second_offset : nullptr;
    Device<float> a(max_r * (n + n2)), b(max_r * (n + n2) + guard_floats);
    auto kernel = [&](int rows) { gm::dense(w.p, x.p, b.p, k, n, rows, stream, w2, b.p + max_r * n, n2); };
    std::vector<float> full, full2;
    for (int rows = max_r; rows > 0; --rows) {
        const size_t len = size_t(max_r) * n + size_t(rows) * n2;
        ck(hipMemsetAsync(a.p, 1, len * sizeof(float), stream));
        ck(hipMemsetAsync(b.p, 1, (len + guard_floats) * sizeof(float), stream));
        for (int j = 0; j < rows; ++j) {
            const auto* one = x.p + j * (k / 32);
            ref::native_q8_0_mmvq(w.p, one, a.p + j * n, k, n, 1, stream);
            if (n2) ref::native_q8_0_mmvq(w2, one, a.p + max_r * n + j * n2, k, n2, 1, stream);
        }
        kernel(rows);
        const auto want = read(a, len, stream), got = read(b, len, stream);
        exact(want, got, 8, rows);
        require(std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); }),
                "nonfinite dense output", 8, rows);
        require(std::all_of(got.begin() + size_t(rows) * n, got.begin() + size_t(max_r) * n,
                            [](float v) { return v == guard; }), "dense wrote an inactive output row", 8, rows);
        const std::vector<float> first(got.begin(), got.begin() + rows * n), second(got.begin() + max_r * n, got.end());
        if (rows == max_r) { full = first; full2 = second; }
        exact(first, full, 8, rows);
        if (n2) exact(second, full2, 8, rows);
        capture(stream, b, got, 8, rows, [&] { kernel(rows); });
    }
    std::printf("dense Q8_0 K=%d N=%d N2=%d: R=1..16 upstream, batch and graph parity\n", k, n, n2);
}

template<typename W>
void dense_kquant(int type, int k, int n, int n2, const Device<block_q8_1>& x, std::mt19937& rng, hipStream_t stream) {
    const size_t nb = size_t(k / 256);
    const size_t second_offset = (size_t(n) * nb + 1) & ~size_t(1);
    const auto host = weights<W>(second_offset + size_t(n2) * nb, rng);
    Device<W> w(host.size());
    w.put(host.data(), host.size());
    const auto* w2 = n2 ? w.p + second_offset : nullptr;
    Device<float> a(max_r * (n + n2)), b(max_r * (n + n2) + guard_floats);
    auto kernel = [&](int rows) { gm::dense_typed(type, w.p, x.p, b.p, k, n, rows, stream, w2, b.p + max_r * n, n2); };
    std::vector<float> full, full2;
    for (int rows = max_r; rows > 0; --rows) {
        const size_t len = size_t(max_r) * n + size_t(rows) * n2;
        ck(hipMemsetAsync(a.p, 1, len * sizeof(float), stream));
        ck(hipMemsetAsync(b.p, 1, (len + guard_floats) * sizeof(float), stream));
        for (int j = 0; j < rows; ++j) {
            const auto* one = x.p + j * (k / 32);
            ref::native_mmvq(type, w.p, one, a.p + j * n, k, n, 1, stream);
            if (n2) ref::native_mmvq(type, w2, one, a.p + max_r * n + j * n2, k, n2, 1, stream);
        }
        kernel(rows);
        const auto want = read(a, len, stream), got = read(b, len, stream);
        exact(want, got, type, rows);
        require(std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); }),
                "nonfinite K-quant dense output", type, rows);
        require(std::all_of(got.begin() + size_t(rows) * n, got.begin() + size_t(max_r) * n,
                            [](float v) { return v == guard; }), "K-quant dense wrote an inactive output row", type, rows);
        const std::vector<float> first(got.begin(), got.begin() + rows * n), second(got.begin() + max_r * n, got.end());
        if (rows == max_r) { full = first; full2 = second; }
        exact(first, full, type, rows);
        if (n2) exact(second, full2, type, rows);
        capture(stream, b, got, type, rows, [&] { kernel(rows); });
    }
    std::printf("dense K-quant type=%d K=%d N=%d N2=%d: R=1..16 upstream, batch and graph parity\n", type, k, n, n2);
}
#if defined(__HIP_PLATFORM_AMD__)
// Use realistic codes for timing, especially for the divergent IQ table
// lookups. A zero-filled model hides their LDS conflicts.
template<class W>
__global__ void bench_weights(W* weights, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto& w = weights[i];
    auto* bytes = reinterpret_cast<unsigned char*>(&w);
    uint32_t word = uint32_t(i) + 1;
#pragma unroll
    for (unsigned j = 0; j < sizeof(W); ++j) {
        if (j % 4 == 0) {
            word ^= word << 13;
            word ^= word >> 17;
            word ^= word << 5;
        }
        bytes[j] = word >> (8 * (j % 4));
    }
    const auto d = __float2half(0x1p-10f);
    if constexpr (requires { w.dm; }) w.dm = __halves2half2(d, d);
    else w.d = d;
}

template<class W>
void init_bench_weights(const Device<W>& weights, size_t count, hipStream_t stream) {
    bench_weights<<<(count + 255) / 256, 256, 0, stream>>>(weights.p, count);
    ck(hipGetLastError());
}

// Rotate distinct weight images so the 40-layer result is not an L2-hot
// single-matrix loop. The head has one owner and runs once per round.
template<class Launch>
void time_round(const char* label, int rows, int dispatches, hipStream_t stream, Launch launch) {
    hipGraph_t graph;
    hipGraphExec_t exec;
    ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    launch();
    ck(hipStreamEndCapture(stream, &graph));
    size_t nodes = 0;
    ck(hipGraphGetNodes(graph, nullptr, &nodes));
    require(nodes == size_t(dispatches), "unexpected round dispatch count", 0, rows);
    ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int i = 0; i < 3; ++i) ck(hipGraphLaunch(exec, stream));
    hipEvent_t start, finish;
    ck(hipEventCreate(&start)); ck(hipEventCreate(&finish));
    float samples[5];
    constexpr int repeats = 12;
    for (float& sample : samples) {
        ck(hipEventRecord(start, stream));
        for (int i = 0; i < repeats; ++i) ck(hipGraphLaunch(exec, stream));
        ck(hipEventRecord(finish, stream));
        ck(hipEventSynchronize(finish));
        ck(hipEventElapsedTime(&sample, start, finish));
        sample /= repeats;
    }
    std::sort(samples, samples + 5);
    std::printf("%s R=%d nodes=%zu ms=%.6f [%.6f,%.6f]\n", label, rows, nodes, samples[2], samples[0], samples[4]);
    ck(hipEventDestroy(start)); ck(hipEventDestroy(finish));
    ck(hipGraphExecDestroy(exec)); ck(hipGraphDestroy(graph));
}

template<class W>
void bench_experts(const char* label, int type, int k, int n, int every,
                   const Device<block_q8_1>& x, hipStream_t stream, int population = 0) {
    constexpr int images = 8;
    const int max_experts = population ? population : 100;
    const size_t matrix = size_t(n) * (k / 256);
    Device<W> w(images * max_experts * matrix);
    init_bench_weights(w, images * max_experts * matrix, stream);
    Device<float> y(max_slots * n);
    Device<int32_t> ids(max_slots);
    Device<const void*> table(images * experts);
    Device<gm::Groups> groups(1);
    std::vector<const void*> ptrs(images * experts);
    for (int i = 0; i < images; ++i)
        for (int j = 0; j < max_experts; ++j)
            ptrs[i * experts + j] = w.p + (i * max_experts + j) * matrix;
    table.put(ptrs.data(), ptrs.size());
    for (int rows = 1; rows <= max_r; ++rows) {
        int32_t picks[max_slots];
        int used = 0;
        for (int r = 0; r < rows; ++r) {
            // Low locality: 50 unique at R=8 and 90 at R=16, plus a hot expert.
            const int repeats = r == 0 ? 0 : r < 8 ? 2 : 3;
            for (int j = 0; j < top; ++j)
                picks[r * top + j] = population ? population_pick(r, j, population) :
                    j < repeats ? (j == 0 ? 0 : 1 + (r * 5 + j) % (used - 1)) : used++;
        }
        ids.put(picks, rows * top);
        gm::group(ids.p, rows * top, groups.p, stream);
        time_round(label, rows, 40, stream, [&] {
            for (int layer = 0; layer < 40; ++layer) {
                ref::MmvqIds p{table.p + (layer % images) * experts, ids.p, 0, x.p,
                               size_t(k / 32) * sizeof(block_q8_1), every, y.p, size_t(n)};
                p.group_buf = groups.p;
                p.group_ready = true;
                if (!gm::routed(type, p, rows * top, k, n, stream)) {
                    p.group_buf = nullptr;
                    p.group_ready = false;
                    require(ref::native_mmvq_ids(type, p, rows * top, k, n, stream), "fallback benchmark refused");
                }
            }
        });
    }
}

void bench_dense(const char* label, int k, int n, int n2, bool head,
                 const Device<block_q8_1>& x, hipStream_t stream,
                 const int32_t* picks = nullptr, gm::Groups* groups = nullptr) {
    const int images = head ? 1 : 8, layers = head ? 1 : 40, nb = k / 32;
    const size_t matrix = size_t(n + n2) * nb;
    Device<block_q8_0> w(matrix * images);
    init_bench_weights(w, matrix * images, stream);
    Device<float> y(max_r * (n + n2));
    for (int rows = 1; rows <= max_r; ++rows) {
        time_round(label, rows, picks ? 2 * layers : layers, stream, [&] {
            for (int layer = 0; layer < layers; ++layer) {
                if (picks) gm::group(picks + (layer % images) * max_slots, rows * top, groups, stream);
                const auto* w1 = w.p + (layer % images) * matrix;
                gm::dense(w1, x.p, y.p, k, n, rows, stream,
                          n2 ? w1 + size_t(n) * nb : nullptr, y.p + max_r * n, n2);
            }
        });
    }
}

bool bench(const char* mode, const Device<block_q8_1>& x, hipStream_t stream) {
    const int population = std::strcmp(mode, "--bench-down-compact") == 0 ? 12 :
                           std::strcmp(mode, "--bench-down-spread") == 0 ? 48 : 0;
    if (population) {
        bench_experts<block_iq3_xxs>("IQ3_XXS down", 18, 512, 2048, 1, x, stream, population);
        bench_experts<block_iq3_s>("IQ3_S down", 21, 512, 2048, 1, x, stream, population);
        bench_experts<block_iq2_xs>("IQ2_XS down", 17, 512, 2048, 1, x, stream, population);
        bench_experts<block_iq2_s>("IQ2_S down", 22, 512, 2048, 1, x, stream, population);
        bench_experts<block_q2_K>("Q2_K down", 10, 512, 2048, 1, x, stream, population);
    } else if (std::strcmp(mode, "--bench-routed") == 0) {
        bench_experts<block_iq3_xxs>("IQ3_XXS K2048 N1024", 18, 2048, 1024, top, x, stream);
        bench_experts<block_iq3_xxs>("IQ3_XXS K512 N2048", 18, 512, 2048, 1, x, stream);
        bench_experts<block_iq3_s>("IQ3_S K2048 N512", 21, 2048, 512, top, x, stream);
        bench_experts<block_iq3_s>("IQ3_S K512 N2048", 21, 512, 2048, 1, x, stream);
        bench_experts<block_q2_K>("Q2_K K2048 N512", 10, 2048, 512, top, x, stream);
        bench_experts<block_q2_K>("Q2_K K512 N2048", 10, 512, 2048, 1, x, stream);
    } else if (std::strcmp(mode, "--bench-dense-compact") == 0 || std::strcmp(mode, "--bench-dense-spread") == 0) {
        constexpr int images = 8;
        const int pop = std::strcmp(mode, "--bench-dense-compact") == 0 ? 12 : 48;
        int32_t ids[images][max_slots];
        for (int i = 0; i < images; ++i)
            for (int r = 0; r < max_r; ++r)
                for (int j = 0; j < top; ++j)
                    ids[i][r * top + j] = (population_pick(r, j, pop) + i) % pop;
        Device<int32_t> route(images * max_slots);
        Device<gm::Groups> groups(1);
        route.put(&ids[0][0], images * max_slots);
        bench_dense("Q8 K2048 N8192+4096", 2048, 8192, 4096, false, x, stream, route.p, groups.p);
        bench_dense("Q8 K4096 N2048", 4096, 2048, 0, false, x, stream, route.p, groups.p);
    } else if (std::strcmp(mode, "--bench-dense") == 0) {
        bench_dense("Q8 K2048 N8192+4096", 2048, 8192, 4096, false, x, stream);
        bench_dense("Q8 K2048 N512+512", 2048, 512, 512, false, x, stream);
        bench_dense("Q8 K4096 N2048", 4096, 2048, 0, false, x, stream);
        bench_dense("Q8 K512 N2048", 512, 2048, 0, false, x, stream);
    } else if (std::strcmp(mode, "--bench-head") == 0) {
        bench_dense("Q8 head K2048 N248320", 2048, 248320, 0, true, x, stream);
    } else return false;
    return true;
}
#endif
} // namespace

int main(int argc, char** argv) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    const bool bench_direct = argc == 2 && std::strcmp(argv[1], "--bench-direct") == 0;
#else
    const bool head = argc == 2 && std::strcmp(argv[1], "--head") == 0;
#endif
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
    route_contract(stream);
#if defined(__CUDACC__) && !defined(__HIPCC__)
    constexpr struct { int k, n; } qs_shapes[] = {{2048, 512}, {2048, 1024}, {512, 2048}};
    if (bench_direct) {
        for (const auto& s : qs_shapes) {
            bench_direct_one<block_q2_K>(10, s.k, s.n, 256, x, rng, stream);
            bench_direct_one<block_iq2_xs>(17, s.k, s.n, 256, x, rng, stream);
            bench_direct_one<block_iq3_xxs>(18, s.k, s.n, 256, x, rng, stream);
            bench_direct_one<block_iq3_s>(21, s.k, s.n, 256, x, rng, stream);
            bench_direct_one<block_iq2_s>(22, s.k, s.n, 256, x, rng, stream);
        }
        ck(hipStreamDestroy(stream));
        return 0;
    }
    for (int type : {16, 17, 19, 20, 22, 29, 42})
        require(gm::routed_supported(type, 1024, 67, 1, max_slots), "Inkling expert type cannot fall back", type);
    direct_contract<block_q2_0>(42, 1152, 64, x, rng, stream);
    direct_contract<block_iq4_nl>(20, 1152, 32, x, rng, stream);
    direct_contract<block_iq2_xxs>(16, 2304, 256, x, rng, stream);
    direct_contract<block_iq2_xs>(17, 2304, 256, x, rng, stream);
    direct_contract<block_iq2_s>(22, 2304, 256, x, rng, stream);
    direct_contract<block_iq1_s>(19, 2304, 256, x, rng, stream);
    direct_contract<block_iq1_m>(29, 2304, 256, x, rng, stream);
    for (const bool lanes : {false, true}) {
        // Qualified Qwen4 / Sage WIN shapes across multi-slot counts {1, 2, 3, 7, 8}
        for (const int count : {1, 2, 3, 7, 8}) {
            direct_contract<block_q2_K>(10, 2048, 256, x, rng, stream, 512, lanes, count);
            direct_contract<block_q2_K>(10, 2048, 256, x, rng, stream, 1024, lanes, count);
            direct_contract<block_q2_K>(10, 512, 256, x, rng, stream, 2048, lanes, count);
            direct_contract<block_iq2_xs>(17, 512, 256, x, rng, stream, 2048, lanes, count);
            direct_contract<block_iq3_xxs>(18, 2048, 256, x, rng, stream, 512, lanes, count);
            direct_contract<block_iq3_xxs>(18, 2048, 256, x, rng, stream, 1024, lanes, count);
            direct_contract<block_iq3_s>(21, 2048, 256, x, rng, stream, 1024, lanes, count);
            direct_contract<block_iq2_s>(22, 512, 256, x, rng, stream, 2048, lanes, count);
            direct_contract<block_iq2_s>(22, 2048, 256, x, rng, stream, 512, lanes, count);
        }
        // Pruned LOSE/NEUTRAL shapes must fall back to stock across counts {2, 8}
        ref::MmvqSlots pruned{};
        pruned.lanes = lanes;
        for (const int count : {2, 8}) {
            require(!gm::cuda_direct(21, pruned, count, 512, 2048, stream), "pruned IQ3_S 512x2048 must fall back", 21, count);
            require(!gm::cuda_direct(18, pruned, count, 512, 2048, stream), "pruned IQ3_XXS 512x2048 must fall back", 18, count);
            require(!gm::cuda_direct(22, pruned, count, 2048, 1024, stream), "pruned IQ2_S 2048x1024 must fall back", 22, count);
            require(!gm::cuda_direct(17, pruned, count, 2048, 512, stream), "pruned IQ2_XS 2048x512 must fall back", 17, count);
        }
    }
    prefill_i8_cct_reject_table(stream);
    prefill_i8_cct_case<block_iq3_xxs>(18, 2048, 512, 256, "q4-gate-up", rng, stream);
    prefill_i8_cct_case<block_iq3_s>(21, 512, 2048, 256, "q4-down", rng, stream);
    prefill_i8_cct_case<block_q2_K>(10, 2048, 1024, 256, "q4-gate-up-fused", rng, stream);
    prefill_i8_cct_case<block_iq2_s>(22, 2048, 512, 256, "q4-iq2s-gate", rng, stream);
    prefill_i8_cct_case<block_iq2_xs>(17, 512, 2048, 256, "q4-iq2xs-down", rng, stream);
    prefill_i8_cct_case<block_q8_0>(8, 2048, 512, 32, "q8-prefill", rng, stream);
    prompt<block_q8_0>(8, 2304, 32, rng, stream);
    prompt<block_iq2_xxs>(16, 2304, 256, rng, stream);
    prompt<block_iq2_xs>(17, 2304, 256, rng, stream);
    prompt<block_iq1_s>(19, 2304, 256, rng, stream);
    prompt<block_iq4_nl>(20, 1152, 32, rng, stream);
    prompt<block_iq2_s>(22, 2304, 256, rng, stream);
    prompt<block_iq1_m>(29, 2304, 256, rng, stream);
    prompt<block_q2_0>(42, 1152, 64, rng, stream);
    // Qwen4 and Sage expert inputs use different K than Inkling, including
    // two 256-value blocks on down rather than the 1152-wide Inkling layout.
    prompt<block_iq3_xxs>(18, 2048, 256, rng, stream);
    prompt<block_iq3_s>(21, 512, 256, rng, stream);
    prompt<block_q2_K>(10, 512, 256, rng, stream);
    prompt<block_iq2_s>(22, 2048, 256, rng, stream);
    dense(512, 64, 67, x, rng, stream);
    dense(2048, 512, 512, x, rng, stream);
    dense(2048, 8192, 4096, x, rng, stream);
    dense(4096, 2048, 0, x, rng, stream);
    dense_kquant<block_q4_K>(12, 2048, 512, 512, x, rng, stream);
    dense_kquant<block_q4_K>(12, 4096, 520, 0, x, rng, stream);
    dense_kquant<block_q5_K>(13, 512, 520, 0, x, rng, stream);
    dense_kquant<block_q5_K>(13, 2048, 512, 512, x, rng, stream);
    dense_kquant<block_q6_K>(14, 256, 520, 0, x, rng, stream);
    dense_kquant<block_q6_K>(14, 4096, 520, 0, x, rng, stream);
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
    // Qwen4 / Sage production routed expert shapes on CUDA
    for (const int k : {512, 2048}) {
        const int n = k == 512 ? 2048 : 512, every = k == 512 ? 1 : top;
        routed<block_iq3_xxs>(18, k, n, every, x, rng, stream);
        routed<block_iq3_s>(21, k, n, every, x, rng, stream);
        routed<block_q2_K>(10, k, n, every, x, rng, stream);
        routed<block_iq2_s>(22, k, n, every, x, rng, stream);
        routed<block_iq2_xs>(17, k, n, every, x, rng, stream);
    }
    routed<block_iq3_xxs>(18, 2048, 1024, top, x, rng, stream);
    direct_bounds_cct(x, stream);
#else
    if (argc == 2 && bench(argv[1], x, stream)) {
        ck(hipStreamDestroy(stream));
        return 0;
    }
    require(argc == 1 || head, "usage: herd-grouped-moe-test [--head|--bench-routed|--bench-dense[-compact|-spread]|--bench-head|--bench-down-compact|--bench-down-spread]");
    if (head) {
        dense(2048, 248320, 0, x, rng, stream);
    } else {
        dense(2048, 8192, 4096, x, rng, stream);
        dense(512, 2048, 0, x, rng, stream);
        dense(2048, 512, 515, x, rng, stream);
        dense(2048, 512, 512, x, rng, stream);
        dense(2048, 32, 32, x, rng, stream);
        dense(4096, 2048, 0, x, rng, stream);
        dense(1056, 67, 71, x, rng, stream);
        // Qwen4 HC down_inject (n=260, non-64-aligned) and paired QKV+gate shapes on HIP.
        dense(8192, 260, 0, x, rng, stream);
        dense(2048, 260, 260, x, rng, stream);
        dense(2048, 5120, 512, x, rng, stream);
        dense_kquant<block_q4_K>(12, 2048, 512, 512, x, rng, stream);
        dense_kquant<block_q4_K>(12, 4096, 520, 0, x, rng, stream);
        dense_kquant<block_q5_K>(13, 512, 520, 0, x, rng, stream);
        dense_kquant<block_q5_K>(13, 2048, 512, 512, x, rng, stream);
        dense_kquant<block_q6_K>(14, 256, 520, 0, x, rng, stream);
        dense_kquant<block_q6_K>(14, 4096, 520, 0, x, rng, stream);
        for (const int k : {512, 2048}) {
            const int n = k == 512 ? 2048 : 512, every = k == 512 ? 1 : top;
            const int populations[] = {k == 512 ? 12 : 0, 48};
            for (int i = 0; i < (k == 512 ? 2 : 1); ++i) {
                const int population = populations[i];
                routed<block_iq3_xxs>(18, k, n, every, x, rng, stream, population);
                routed<block_iq3_s>(21, k, n, every, x, rng, stream, population);
                routed<block_q2_K>(10, k, n, every, x, rng, stream, population);
                routed<block_iq2_s>(22, k, n, every, x, rng, stream, population);
                routed<block_iq2_xs>(17, k, n, every, x, rng, stream, population);
            }
            routed<block_q5_K>(13, k, n, every, x, rng, stream);
            routed<block_q8_0>(8, k, n, every, x, rng, stream);
        }
        // Qwen4 fused gate+up (n=2*512=1024) across all quantized expert types and x_every=top on down.
        routed<block_iq2_s>(22, 2048, 1024, top, x, rng, stream, 48);
        routed<block_iq3_xxs>(18, 2048, 1024, top, x, rng, stream, 48);
        routed<block_iq3_s>(21, 2048, 1024, top, x, rng, stream, 48);
        routed<block_iq2_xs>(17, 2048, 1024, top, x, rng, stream, 48);
        routed<block_q2_K>(10, 2048, 1024, top, x, rng, stream, 48);
        routed<block_iq3_xxs>(18, 512, 2048, top, x, rng, stream, 12);
        routed<block_iq2_s>(22, 512, 2048, top, x, rng, stream, 12);
    }
#endif
    ck(hipStreamDestroy(stream));
}
