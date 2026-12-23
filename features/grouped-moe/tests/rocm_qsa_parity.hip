// Link the actual product objects, not a second compilation of qwen4.cu.
// From the repository root, after building strata-poly for gfx1030:
/*
b=build/rocm-gfx1030; e=third_party/upstream/engine; f=features/grouped-moe
hipcc -std=c++20 -O3 --offload-arch=gfx1030 -I$f/src -I$e/include -I$e/src/poly \
  -c $f/tests/rocm_qsa_parity.hip -o /tmp/qsa_parity.o
hipcc --offload-arch=gfx1030 /tmp/qsa_parity.o $b/upstream/CMakeFiles/strata-poly.dir/src/poly/qwen4.cu.o \
  $b/$f/CMakeFiles/herd_feature_grouped-moe.dir/src/rocm_qsa_{topk,attend}.hip.o -o /tmp/qsa_parity
*/
// Run /tmp/qsa_parity [--time] on an idle device. No seam registration here.
#include "rocm_qsa.hpp"

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace gm = herd::grouped_moe;
namespace poly = strata::poly;
constexpr int stride = 1024, cap = 2051, dim = 256, chunks = 33, guard = 16;
constexpr int32_t poison = -7777;
constexpr float untouched = std::bit_cast<float>(0x7fc12345u);

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
void check(hipError_t err, int line) {
    if (err != hipSuccess) throw std::runtime_error("line " + std::to_string(line) + ": " + hipGetErrorString(err));
}
#define HIP(expr) check((expr), __LINE__)

template<class T>
struct Buffer {
    T* base = nullptr;
    std::vector<T> host;
    explicit Buffer(size_t size) : host(size + 2 * guard) { HIP(hipMalloc(&base, bytes())); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { (void)hipFree(base); }
    size_t bytes() const { return host.size() * sizeof(T); }
    T* ptr() const { return base + guard; }
    T& operator[](size_t i) { return host.at(i + guard); }
    void upload() const { HIP(hipMemcpy(base, host.data(), bytes(), hipMemcpyHostToDevice)); }
    void fill(T v) { std::fill(host.begin(), host.end(), v); upload(); }
    void download() { HIP(hipMemcpy(host.data(), base, bytes(), hipMemcpyDeviceToHost)); }
    void check_guards(T value, const std::string& label) const {
        const auto bits = std::bit_cast<uint32_t>(value);
        for (int i = 0; i < guard; ++i) {
            require(std::bit_cast<uint32_t>(host[i]) == bits &&
                    std::bit_cast<uint32_t>(host[host.size() - 1 - i]) == bits, label);
        }
    }
};

template<class T>
void compare(Buffer<T>& actual, const std::vector<T>& expected, const std::string& label) {
    actual.download();
    require(actual.host.size() == expected.size(), "size mismatch");
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto a = std::bit_cast<uint32_t>(actual.host[i]);
        const auto b = std::bit_cast<uint32_t>(expected[i]);
        if (a != b) {
            std::fprintf(stderr, "%s index=%td expected=0x%08x actual=0x%08x\n", label.c_str(),
                         static_cast<std::ptrdiff_t>(i) - guard, b, a);
            throw std::runtime_error("bitwise mismatch");
        }
    }
}

struct Replay {
    hipGraphExec_t exec{};
    hipStream_t stream;
    template<class F>
    Replay(hipStream_t s, F dispatch) : stream(s) {
        hipGraph_t graph;
        HIP(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
        dispatch();
        HIP(hipStreamEndCapture(s, &graph));
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        HIP(hipGraphDestroy(graph));
    }
    Replay(const Replay&) = delete;
    ~Replay() { (void)hipGraphExecDestroy(exec); }
    void run() const {
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
    }
    double time_us() const {
        hipEvent_t start, end;
        HIP(hipEventCreate(&start)); HIP(hipEventCreate(&end));
        run();
        HIP(hipEventRecord(start, stream));
        for (int i = 0; i < 128; ++i) HIP(hipGraphLaunch(exec, stream));
        HIP(hipEventRecord(end, stream)); HIP(hipEventSynchronize(end));
        float ms;
        HIP(hipEventElapsedTime(&ms, start, end));
        HIP(hipEventDestroy(start)); HIP(hipEventDestroy(end));
        return ms * 1000.0 / 128;
    }
};

// Include every tie at the cutoff in the input, but retain lower block IDs first.
// This host oracle is independent of the GPU radix and prefix implementations.
void select_cpu(float* scores, int p, int32_t* ids, int32_t& count) {
    const int complete = (p + 1) / 4;
    std::vector<int> blocks(complete);
    std::iota(blocks.begin(), blocks.end(), 0);
    std::stable_sort(blocks.begin(), blocks.end(), [&](int a, int b) {
        if (std::isnan(scores[a])) return false;
        return std::isnan(scores[b]) || scores[a] > scores[b];
    });
    if (blocks.size() > 512) blocks.resize(512);
    std::sort(blocks.begin(), blocks.end());
    count = 0;
    for (int block : blocks) for (int d = 0; d < 4; ++d) ids[count++] = block * 4 + d;
    for (int i = complete * 4; i <= p; ++i) ids[count++] = i;
}

float score(int pattern, int block, int row) {
    const int i = block + row * 137;
    constexpr float specials[] = {NAN, INFINITY, -INFINITY, 0.f, -0.f, 1.f, -1.f};
    switch (pattern) {
    case 0: return 1.f;
    case 1: return specials[i % 7];
    case 2: return float(i % 5);
    case 3: return i & 1 ? -0.f : 0.f;
    case 4: return NAN;
    case 5: return i & 1 ? NAN : -INFINITY;
    case 6: return std::bit_cast<float>(0x3f800000u + (uint32_t(i) * 317u % 1024));
    default: return float((i * 193) % 1031 - 515) / 31.f;
    }
}

void selection(hipStream_t stream, int rows, bool timing) {
    Buffer<float> scores(rows * stride);
    Buffer<long long> at(2);
    Buffer<int32_t> ids(rows * cap), count(rows);
    const auto dispatch = [&](bool fast, int pos, const long long* pos_ptr) {
        if (fast) {
            require(gm::try_rocm_qsa_topk(scores.ptr(), stride, ids.ptr(), cap, count.ptr(), 512, 4,
                                          pos, rows, stream, pos_ptr), "eligible TopK declined");
        } else {
            poly::q4_qsa_topk(scores.ptr(), stride, ids.ptr(), cap, count.ptr(), 512, 4,
                              pos, rows, stream, pos_ptr);
        }
    };
    Replay ref(stream, [&] { dispatch(false, 0, at.ptr()); });
    Replay opt(stream, [&] { dispatch(true, 0, at.ptr()); });
    int cases = 0;
    for (int p : {2046, 2047, 2048, 2050, 2051, 2052, 2053, 2054, 2527, 4096 - rows, 2047, 2361}) {
        at[0] = p;
        at[1] = 15;  // position is at[0] + qi, not at[qi]
        at.upload();
        for (int pattern = 0; pattern < 8; ++pattern) {
            std::vector<int32_t> gold_ids(ids.host.size(), poison), gold_count(count.host.size(), poison);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < stride; ++b) {
                    scores[r * stride + b] = b < (p + r + 1) / 4 ? score(pattern, b, r) : INFINITY;
                }
                select_cpu(&scores[r * stride], p + r, gold_ids.data() + guard + r * cap, gold_count[guard + r]);
            }
            scores.upload();
            for (bool fast : {false, true}) {
                for (bool dynamic : {true, false}) {
                    if (!dynamic && pattern != 7) continue;
                    ids.fill(poison); count.fill(poison);
                    if (dynamic) (fast ? opt : ref).run();
                    else { dispatch(fast, p, nullptr); HIP(hipStreamSynchronize(stream)); }
                    const std::string test = std::string(fast ? "TopK fast" : "TopK upstream") +
                        " rows=" + std::to_string(rows) + " pos=" + std::to_string(p) +
                        " pattern=" + std::to_string(pattern) + (dynamic ? " replay" : " direct");
                    compare(count, gold_count, test + " count");
                    compare(ids, gold_ids, test + " ids");
                    ++cases;
                }
            }
        }
    }
    ids.fill(poison); count.fill(poison);
    require(!gm::try_rocm_qsa_topk(scores.ptr(), stride, ids.ptr(), cap, count.ptr(), 511, 4,
                                    2361, rows, stream, nullptr), "unexpected TopK block-count dispatch");
    HIP(hipStreamSynchronize(stream));
    compare(ids, std::vector<int32_t>(ids.host.size(), poison), "declined TopK ids");
    compare(count, std::vector<int32_t>(count.host.size(), poison), "declined TopK count");
    std::printf("TopK rows=%d cases=%d\n", rows, cases);
    if (timing) std::printf("TopK replay us upstream=%.3f fast=%.3f\n", ref.time_us(), opt.time_us());
}

uint16_t fp16(float x) { return std::bit_cast<uint16_t>(_Float16(x)); }

void attention(hipStream_t stream, int rows, int heads, int kv, bool timing) {
    const int slots = rows * heads * chunks;
    const size_t need = size_t(slots) * (dim + 2);
    Buffer<uint16_t> keys(4096 * kv * dim), vals(4096 * kv * dim);
    Buffer<float> q(rows * heads * dim), parts(need), output(rows * heads * dim);
    Buffer<int32_t> ids(rows * cap), count(rows);
    // Distinct K and V for each cell, dimension and KV head; make the FP16
    // dot-product contraction order observable directly in the first part_m.
    for (int i = 0; i < 4096 * kv * dim; ++i) {
        keys[i] = fp16(float((i * 31 + 1) % 503 - 251) / 211.f);
        vals[i] = fp16(float((i * 19 + 7) % 331 - 165) / 71.f);
    }
    keys[0] = fp16(1.f + 0x1p-10f); keys[1] = fp16(1.f);
    keys.upload(); vals.upload();
    for (int i = 0; i < rows * heads * dim; ++i) q[i] = float((i * 71) % 1031 - 515) / 457.f;
    std::fill_n(&q[0], dim, 0.f);
    q[0] = 1.f + 0x1p-23f; q[1] = -1.f - 0x1p-10f;
    q.upload();
    const auto fast = [&](size_t space, int ring, poly::Kvq8 packed) {
        return gm::try_rocm_qsa_attend(q.ptr(), keys.ptr(), vals.ptr(), packed, packed, ids.ptr(), cap,
                                       count.ptr(), output.ptr(), parts.ptr(), space, dim, heads, kv,
                                       rows, 0.0625f, ring, stream);
    };
    const auto upstream = [&] {
        poly::q4_qsa_attend(q.ptr(), keys.ptr(), vals.ptr(), {}, {}, ids.ptr(), cap, count.ptr(),
                            output.ptr(), parts.ptr(), need, dim, heads, kv, rows, 0.0625f, 0, stream);
    };
    Replay ref(stream, upstream);
    Replay opt(stream, [&] { require(fast(need, 0, {}), "eligible attention declined"); });
    const std::string shape = " rows=" + std::to_string(rows) + " heads=" + std::to_string(heads) +
                              " kv=" + std::to_string(kv);
    count.fill(1); ids.fill(0); parts.fill(untouched); output.fill(untouched);
    const poly::Kvq8 packed{reinterpret_cast<const int8_t*>(keys.ptr()), vals.ptr()};
    require(!fast(need, 2048, {}), "unexpected ring dispatch");
    require(!fast(need, 0, packed), "unexpected Q8 dispatch");
    require(!fast(need - 1, 0, {}), "short scratch accepted");
    HIP(hipStreamSynchronize(stream));
    compare(output, std::vector<float>(output.host.size(), untouched), "declined output" + shape);
    compare(parts, std::vector<float>(parts.host.size(), untouched), "declined scratch" + shape);
    int cases = 0;
    for (int n : {0, 1, 63, 64, 65, 2048, 2049, 2050, 2051, 0, 2051}) {
        for (int r = 0; r < rows; ++r) {
            count[r] = r == 0 ? n : (n == 2051 ? 2048 : 2051 - n);
            for (int c = 0; c < cap; ++c) {
                // Invalid positions read a different but allocated cell, to
                // expose masked loads without provoking a device fault.
                ids[r * cap + c] = c >= count[r] ? 4095 : n == 1 && !r ? 0 :
                    (c / 4 * 7 + c % 4 + 4 * ((cases + r) % 3));
            }
        }
        count.upload(); ids.upload();
        const std::string test = "attention" + shape + " count=" + std::to_string(n);
        parts.fill(untouched); output.fill(untouched);
        ref.run(); parts.download(); output.download();
        parts.check_guards(untouched, test + " reference scratch overflow");
        output.check_guards(untouched, test + " reference output overflow");
        const auto gold = parts.host, result = output.host;
        for (int i = 0; i < rows * heads * dim; ++i) require(std::isfinite(output[i]), test + " invalid reference");
        for (int slot = 0; slot < slots; ++slot) {
            const bool valid = slot % chunks * 64 < count[slot / (heads * chunks)];
            const float m = parts[slots * dim + slot], l = parts[slots * (dim + 1) + slot];
            require(valid ? std::isfinite(m) && l > 0.f : m == -FLT_MAX && l == 0.f, test + " bad M/L");
            require(valid ? std::isfinite(parts[slot * dim]) : std::isnan(parts[slot * dim]), test + " bad part mask");
        }
        parts.fill(untouched); output.fill(untouched);
        opt.run();
        compare(parts, gold, test + " partials");
        compare(output, result, test + " output");
        ++cases;
    }
    std::printf("attention%s cases=%d\n", shape.c_str(), cases);
    if (timing) std::printf("attention replay us upstream=%.3f fast=%.3f\n", ref.time_us(), opt.time_us());

    // Both slots reuse IDs, counts, partials and output within one graph.
    // Snapshot the first output before the second selection overwrites scratch.
    Buffer<float> scores(rows * stride), first(rows * heads * dim);
    Buffer<long long> at(2);
    for (int i = 0; i < rows * stride; ++i) scores[i] = score(7, i % stride, i / stride);
    scores.upload();
    const auto pair = [&](bool candidate) {
        for (int slot = 0; slot < 2; ++slot) {
            if (candidate) {
                require(gm::try_rocm_qsa_topk(scores.ptr(), stride, ids.ptr(), cap, count.ptr(), 512, 4,
                                              0, rows, stream, at.ptr() + slot), "paired TopK declined");
                require(fast(need, 0, {}), "paired attention declined");
            } else {
                poly::q4_qsa_topk(scores.ptr(), stride, ids.ptr(), cap, count.ptr(), 512, 4,
                                  0, rows, stream, at.ptr() + slot);
                upstream();
            }
            if (slot == 0) HIP(hipMemcpyAsync(first.ptr(), output.ptr(), rows * heads * dim * sizeof(float),
                                              hipMemcpyDeviceToDevice, stream));
        }
    };
    Replay pair_ref(stream, [&] { pair(false); });
    Replay pair_opt(stream, [&] { pair(true); });
    const auto reset = [&] {
        ids.fill(poison); count.fill(poison); parts.fill(untouched);
        first.fill(untouched); output.fill(untouched);
    };
    for (int start : {2046, 2051, 2050, 2054}) {
        at[0] = start; at[1] = start < 2051 ? 2054 : 2046; at.upload();
        reset(); pair_ref.run(); first.download(); output.download();
        const auto a = first.host, b = output.host;
        reset(); pair_opt.run();
        compare(first, a, "paired slot A" + shape);
        compare(output, b, "paired slot B" + shape);
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool timing = argc == 2 && std::string(argv[1]) == "--time";
        require(argc == 1 || timing, "usage: qsa_parity [--time]");
        hipStream_t stream;
        HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        for (int rows : {1, 2}) {
            selection(stream, rows, timing);
            attention(stream, rows, 6, 1, timing);
            attention(stream, rows, 4, 2, timing);
        }
        HIP(hipStreamDestroy(stream));
        std::puts("PASS");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
