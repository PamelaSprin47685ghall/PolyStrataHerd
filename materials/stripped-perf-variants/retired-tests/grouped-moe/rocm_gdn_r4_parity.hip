/* Link unmodified upstream kernels and the same grouped-moe objects as strata-poly.
   f=features/grouped-moe; b=build/rocm-gfx1030; e=third_party/upstream/engine
   o=$b/$f/CMakeFiles/herd_feature_grouped-moe.dir/src
   hipcc --offload-arch=gfx1030 -std=c++20 -DSTRATA_USE_HIP -O3 -I$f/src -I$e/include -I$e/src/poly \
     -c $f/tests/rocm_gdn_r4_parity.hip -o /tmp/gdn_check.o
   hipcc --offload-arch=gfx1030 /tmp/gdn_check.o $b/upstream/CMakeFiles/strata-poly.dir/src/poly/{kernels,qwen4}.cu.o \
     $o/imma_{repack,gr_u4_asym,u4_experts}.hip.o $o/rocm_gdn_r4*.hip.o -L/opt/rocm/lib -lhipblas -o /tmp/gdn_check
   LD_LIBRARY_PATH=/opt/rocm/lib /tmp/gdn_check --time
*/
#include "rocm_gdn_r4.hpp"
#include "qwen4_kernels.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
namespace gm = herd::grouped_moe;
namespace poly = strata::poly;
using Plan = gm::RocmGdnR4;
constexpr int rows = 4, width = 2048, dim = 128;
constexpr float ba_scale = 0.731f, alpha_weight = 0.000173f;
constexpr float alpha_dot = float((127 * width - 1) * 127);
constexpr float alpha_projection = alpha_dot * (alpha_weight * ba_scale);

void require(bool ok, const std::string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
void check(hipError_t err, int line) {
    if (err != hipSuccess)
        throw std::runtime_error(std::to_string(line) + ": " + hipGetErrorString(err));
}
#define HIP(x) check((x), __LINE__)

// All sizes are in dwords, including packed weights and CompactX.
struct Buffer {
    static constexpr int pad = 64;
    static constexpr uint32_t poison = 0xffffffffu;
    uint32_t *base{};
    int n;
    explicit Buffer(int count) : n(count) {
        HIP(hipMalloc(&base, (n + 2 * pad) * 4));
        HIP(hipMemset(base, 0xff, (n + 2 * pad) * 4));
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() { (void)hipFree(base); }
    float *ptr() const { return reinterpret_cast<float *>(base + pad); }
    void upload(const void *src) const { HIP(hipMemcpy(ptr(), src, 4 * n, hipMemcpyHostToDevice)); }
    template <class F> void fill(F fn) const {
        std::vector<float> data(n);
        for (int i = 0; i < n; ++i)
            data[i] = fn(i);
        upload(data.data());
    }
    void restore(const Buffer &src) const {
        require(src.n == n, "wrong snapshot length");
        HIP(hipMemcpy(ptr(), src.ptr(), n * 4, hipMemcpyDeviceToDevice));
    }
    std::vector<uint32_t> read() const {
        std::vector<uint32_t> data(n);
        HIP(hipMemcpy(data.data(), ptr(), n * 4, hipMemcpyDeviceToHost));
        return data;
    }
    void guards() const {
        std::array<uint32_t, pad> data;
        for (auto p : {base, base + pad + n}) {
            HIP(hipMemcpy(data.data(), p, pad * 4, hipMemcpyDeviceToHost));
            for (auto v : data)
                require(v == poison, "guard overwritten");
        }
    }
};

void same(const std::string &label, const Buffer &ref, const Buffer &opt, bool finite = true) {
    const auto a = ref.read(), b = opt.read();
    require(a.size() == b.size(), label + " size mismatch");
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i] || (finite && !std::isfinite(std::bit_cast<float>(a[i])))) {
            std::fprintf(stderr, "%s index=%zu reference=%08x actual=%08x\n", label.c_str(), i, a[i], b[i]);
            throw std::runtime_error("bitwise or finite check failed");
        }
    }
}

// Generate exactly the packed U4/U8 layout. No reference arithmetic is simulated here.
template <class Meta> Meta matrix(Buffer &dst, int k, int n) {
    constexpr bool u4 = std::is_same_v<Meta, gm::ImmaU4DenseMeta>;
    const int padded = gm::imma_pad64(n);
    Meta w{};
    w.base = dst.ptr();
    w.n_in = k;
    w.n_out = n;
    w.n_out_padded = padded;
    w.scales_off = u4 ? gm::imma_u4_scales_off(k, padded) : gm::imma_u8_scales_off(k, padded);
    w.wsums_off = w.scales_off + padded * 4;
    w.total_bytes = w.wsums_off + padded * 4;
    require(w.total_bytes == size_t(dst.n) * 4, "bad matrix size");
    std::vector<uint8_t> data(w.total_bytes);
    uint32_t rng = 0xabc123u + k + n;
    for (int r = 0; r < padded; ++r) {
        uint32_t sum = 0;
        for (int t = 0; t < k / (u4 ? 128 : 64); ++t) {
            const int pos = ((r / 64) * (k / (u4 ? 128 : 64)) + t) * 4096 + (r % 64) * 64;
            for (int i = 0; i < 64; ++i) {
                rng = 1664525u * rng + 1013904223u;
                uint8_t v = u4 ? rng >> 24 : 1 + (rng >> 16) % 255;
                if (!u4 && r == n / 2)
                    v = i == 0 && !t ? 254 : 255;
                if (!u4 && (r == n / 2 + 1 || r == n / 2 + 2))
                    v = 128;
                data[pos + i] = v;
                sum += u4 ? (v & 15) + (v >> 4) : v;
            }
        }
        const float sc = u4 ? (r % 31 + 1) / 17003.f : alpha_weight;
        std::memcpy(data.data() + w.scales_off + 4 * r, &sc, 4);
        std::memcpy(data.data() + w.wsums_off + 4 * r, &sum, 4);
    }
    dst.upload(data.data());
    return w;
}

struct Inputs {
    int v, d;
    Buffer qweight, baweight, oweight;
    gm::ImmaU4DenseMeta q, wo;
    gm::ImmaU8Meta ba;
    Buffer xn{rows * width}, conv, dt, a, norm{dim};
    explicit Inputs(int heads)
        : v(heads), d(v * dim), qweight(gm::imma_u4_bytes(width, 3 * d) / 4),
          baweight(gm::imma_u8_bytes(width, 64) / 4), oweight(gm::imma_u4_bytes(d, width) / 4),
          q(matrix<gm::ImmaU4DenseMeta>(qweight, width, 3 * d)), wo(matrix<gm::ImmaU4DenseMeta>(oweight, d, width)),
          ba(matrix<gm::ImmaU8Meta>(baweight, width, 2 * v)), conv(8 * d), dt(v), a(v) {
        conv.fill([](int i) { return ((i * 57 + 23) % 257 - 128) / 311.f; });
        norm.fill([](int i) { return ((i * 17 + 3) % 151 - 75) / 61.f; });
        a.fill([](int i) { return -1.f / (i + 1); });
        // Row 0 has exactly scale 1. Its rounded BA projection cancels dt;
        // a contracted multiply-add instead leaves a nonzero residual.
        require(std::fma(alpha_dot, alpha_weight * ba_scale, -alpha_projection) != 0.f, "weak cancellation witness");
        dt.fill([](int i) {
            return i == 0 ? -alpha_projection : i == 1 ? 20.f : i == 2 ? std::nextafter(20.f, 21.f) : (i - 5) / 7.f;
        });
    }
    void change(int step, bool zero) const {
        xn.fill([=](int i) {
            const int r = i / width, c = i % width;
            if (zero || (step == 0 && r == 1))
                return 0.f;
            if (!step && r == 0)
                return 127.f;
            if (!step && r == 2)
                return -127.f;
            if (c == 0)
                return 127.f;
            if (c <= 4)
                return c - 2.5f;
            return ((i * 31 + step * 317 + (i >> 4) * 17) % 4093 - 2046) / 59.f;
        });
    }
};

struct Work {
    int v, d;
    Buffer qkv, merged, alpha, beta, raw, ao{rows * width}, scratch{int(gm::imma_compact_x_bytes(width, rows) / 4)};
    Buffer proj, z, ba;
    Buffer past[2], state[2], ps[2], ss[2];
    Plan p{};
    Work(Inputs &x, hipStream_t stream)
        : v(x.v), d(x.d), qkv(rows * 2 * d), merged(rows * 3 * d), alpha(rows * v), beta(rows * v), raw(rows * d),
          proj(rows * 2 * d), z(rows * d), ba(rows * 2 * v), past{Buffer(6 * d), Buffer(6 * d)},
          state{Buffer(d * dim), Buffer(d * dim)}, ps{Buffer(6 * d), Buffer(6 * d)},
          ss{Buffer(d * dim), Buffer(d * dim)} {
        p.wqkv = &x.q;
        p.wo = &x.wo;
        p.ba = &x.ba;
        p.v_heads = v;
        p.eps = 1.e-6f;
        p.qkv_scale = 0.371f;
        p.ba_scale = ba_scale;
        p.wo_scale = -0.877f;
        p.xn = x.xn.ptr();
        p.conv = x.conv.ptr();
        p.dt = x.dt.ptr();
        p.a = x.a.ptr();
        p.o_norm = x.norm.ptr();
        p.qkv = qkv.ptr();
        p.qkv_gate = merged.ptr();
        p.alpha = alpha.ptr();
        p.beta = beta.ptr();
        p.gated = raw.ptr();
        p.ao = ao.ptr();
        p.scratch = scratch.ptr();
        p.scratch_bytes = scratch.n * 4;
        p.stream = stream;
    }
    void bind(int swap, int snaps) {
        for (int s = 0; s < 2; ++s) {
            p.past[s] = past[s ^ swap].ptr();
            p.state[s] = state[s ^ swap].ptr();
            p.past_snap[s] = (snaps >> s & 1) ? ps[s].ptr() : nullptr;
            p.state_snap[s] = (snaps >> s & 1) ? ss[s].ptr() : nullptr;
        }
    }
    void init(bool zero) const {
        for (int s = 0; s < 2; ++s) {
            past[s].fill([=](int i) { return zero ? 0.f : ((i * 71 + s * 101) % 317 - 158) / 441.f; });
            state[s].fill([=](int i) { return zero ? 0.f : ((i * 23 + s * 107) % 191 - 95) / 513.f; });
            HIP(hipMemset(ps[s].ptr(), 0xff, ps[s].n * 4));
            HIP(hipMemset(ss[s].ptr(), 0xff, ss[s].n * 4));
        }
    }
    void rollback(int mask, int swap) const {
        for (int s = 0; s < 2; ++s)
            if (mask >> s & 1) {
                past[s ^ swap].restore(ps[s]);
                state[s ^ swap].restore(ss[s]);
            }
    }
    void reference() const {
        require(gm::imma_u4_dense_decode(*p.wqkv, p.xn, p.qkv_gate, rows, p.stream, p.scratch, p.scratch_bytes, nullptr,
                                         p.qkv_scale),
                "qkv");
        poly::q4_split_2d(p.qkv_gate, proj.ptr(), z.ptr(), 2 * d, d, rows, p.stream);
        require(gm::imma_u8_decode(*p.ba, p.xn, ba.ptr(), rows, p.stream, p.scratch, p.scratch_bytes, nullptr, nullptr,
                                   nullptr, p.ba_scale),
                "ba");
        poly::q4_split_2d(ba.ptr(), p.beta, p.alpha, v, v, rows, p.stream);
        poly::SeqStates c{}, delta{};
        c.n = delta.n = 2;
        for (int s = 0; s < 2; ++s) {
            c.first[s] = delta.first[s] = 2 * s;
            c.rows[s] = delta.rows[s] = 2;
            c.state[s] = p.past[s];
            c.snap[s] = p.past_snap[s];
            delta.state[s] = p.state[s];
            delta.snap[s] = p.state_snap[s];
        }
        poly::conv4_silu_seqs(proj.ptr(), c, p.conv, p.qkv, 2 * d, p.stream);
        poly::gdn_step_seqs_sigmoid(p.qkv, p.alpha, p.beta, p.dt, p.a, delta, z.ptr(), p.o_norm, p.gated, dim, v, v / 2,
                                    rows, p.eps, p.stream);
        require(gm::imma_u4_dense_decode(*p.wo, p.gated, p.ao, rows, p.stream, p.scratch, p.scratch_bytes, nullptr,
                                         p.wo_scale),
                "wo");
    }
    void guards() const {
        for (auto b : {&qkv, &merged, &alpha, &beta, &raw, &ao, &scratch, &proj, &z, &ba})
            b->guards();
        for (int s = 0; s < 2; ++s)
            for (auto b : {&past[s], &state[s], &ps[s], &ss[s]})
                b->guards();
    }
};

// Slice the captured single-stream graph at kernel boundaries. The reference
// state output is overwritten by gdn_out<true>, so an end-only comparison
// cannot see it. Use a fresh capture for each slice, never modify production.
struct Graph {
    hipGraphExec_t exec{};
    hipStream_t stream;
    Graph(Work &w, bool fast, int first, int end) : stream(static_cast<hipStream_t>(w.p.stream)) {
        hipGraph_t graph;
        HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        if (fast)
            require(gm::try_rocm_gdn_r4(w.p), "candidate declined");
        else
            w.reference();
        HIP(hipStreamEndCapture(stream, &graph));
        size_t count = 0;
        HIP(hipGraphGetNodes(graph, nullptr, &count));
        require(count == (fast ? 6u : 12u), "unexpected chain length");
        hipGraphNode_t node{};
        size_t n = 1;
        HIP(hipGraphGetRootNodes(graph, &node, &n));
        for (int i = 0; i < int(count); ++i) {
            require(n == 1 && node, "not a linear capture");
            hipKernelNodeParams params{};
            HIP(hipGraphKernelNodeGetParams(node, &params));
            if (!fast && i == 1)
                require(params.gridDim.x == unsigned(3 * w.d / 8), "reference not PQ256");
            if (!fast && i == 3)
                require(params.gridDim.x == 8, "reference not SN8");
            if (!fast && i == 8)
                require(params.gridDim.y == 2 && params.blockDim.x == 1024, "reference state geometry");
            hipGraphNode_t next{};
            n = 1;
            HIP(hipGraphNodeGetDependentNodes(node, &next, &n));
            if (i < first || i >= end)
                HIP(hipGraphDestroyNode(node));
            node = next;
        }
        require(!n, "unexpected graph successor");
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        HIP(hipGraphDestroy(graph));
    }
    Graph(const Graph &) = delete;
    ~Graph() { (void)hipGraphExecDestroy(exec); }
    void run() const {
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
    }
    double us(int repeats) const {
        hipEvent_t a, b;
        HIP(hipEventCreate(&a));
        HIP(hipEventCreate(&b));
        HIP(hipEventRecord(a, stream));
        for (int i = 0; i < repeats; ++i)
            HIP(hipGraphLaunch(exec, stream));
        HIP(hipEventRecord(b, stream));
        HIP(hipEventSynchronize(b));
        float ms;
        HIP(hipEventElapsedTime(&ms, a, b));
        HIP(hipEventDestroy(a));
        HIP(hipEventDestroy(b));
        return ms * 1000. / repeats;
    }
};

void compare_front(const Work &r, const Work &c) {
    same("qkv", r.qkv, c.qkv);
    const auto z = r.z.read(), merged = c.merged.read();
    for (int i = 0; i < rows * r.d; ++i) {
        const int at = (i / r.d * 3 + 2) * r.d + i % r.d;
        if (!std::isfinite(std::bit_cast<float>(z[i])) || z[i] != merged[at])
            throw std::runtime_error("Z mismatch at packed offset " + std::to_string(at));
    }
    for (int s = 0; s < 2; ++s) {
        same("past", r.past[s], c.past[s]);
        same("past_snap", r.ps[s], c.ps[s], r.p.past_snap[s] != nullptr);
    }
}
void compare_state(const Work &r, const Work &c) {
    compare_front(r, c);
    same("alpha", r.alpha, c.alpha);
    same("beta", r.beta, c.beta);
    for (int s = 0; s < 2; ++s) {
        same("state", r.state[s], c.state[s]);
        same("state_snap", r.ss[s], c.ss[s], r.p.state_snap[s] != nullptr);
    }
}
void compare_output(const Work &r, const Work &c, bool zero) {
    // The unused tail of scratch retains input quantization from the first node.
    same("CompactX", r.scratch, c.scratch, false);
    const auto packed = c.scratch.read();
    for (int i = 0; i < rows; ++i) {
        const auto *bytes = reinterpret_cast<const uint8_t *>(packed.data()) + i * c.d;
        uint32_t sum = 0;
        for (int j = 0; j < c.d; ++j)
            sum += bytes[j];
        const float sc = std::bit_cast<float>(packed[c.d + i]);
        require(std::isfinite(sc) && sc >= 0 && sum == packed[c.d + rows + i], "invalid CompactX metadata");
        if (zero)
            require(sc == 0 && std::all_of(bytes, bytes + c.d, [](auto x) { return x == 128; }),
                    "zero output quantization");
    }
    same("ao", r.ao, c.ao);
    r.guards();
    c.guards();
}

void rejected(Plan p) {
    auto s = static_cast<hipStream_t>(p.stream);
    HIP(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
    const bool taken = gm::try_rocm_gdn_r4(p);
    hipGraph_t g;
    HIP(hipStreamEndCapture(s, &g));
    size_t n = 0;
    HIP(hipGraphGetNodes(g, nullptr, &n));
    HIP(hipGraphDestroy(g));
    require(!taken && !n, "unsafe fallback after launch");
}

void exercise(int v, hipStream_t stream, bool timing) {
    Inputs x(v);
    Work r(x, stream), c(x, stream);
    r.bind(0, 3);
    c.bind(0, 3);
    Plan p = c.p;
    --p.scratch_bytes;
    rejected(p);
    p = c.p;
    p.scratch = static_cast<uint8_t *>(p.scratch) + 4;
    rejected(p);
    p = c.p;
    p.conv += 1;
    rejected(p);
    p = c.p;
    p.past_snap[0] = p.past_snap[1];
    rejected(p);
    p = c.p;
    p.state[0] = p.state[1];
    rejected(p);
    p = c.p;
    p.past_snap[0] = p.past[1];
    rejected(p);
    p = c.p;
    p.v_heads = 8;
    rejected(p);
    auto q = x.q;
    q.is_u3 = true;
    p = c.p;
    p.wqkv = &q;
    rejected(p);
    q = x.q;
    q.smooth_off = q.total_bytes;
    rejected(p);
    q = x.q;
    q.asym_group = 64;
    rejected(p);
    int pairs = 0;
    for (int swap : {0, 1})
        for (int snaps : {3, 1, 2, 0}) {
            r.bind(swap, snaps);
            c.bind(swap, snaps);
            Graph ref(r, false, 0, 12), opt(c, true, 0, 6);
            for (int reject = 0; reject < 4; ++reject) {
                if ((reject & snaps) != reject)
                    continue;
                const bool zero = snaps == 0;
                r.init(zero);
                c.init(zero);
                for (int step = 0; step < 2; ++step) {
                    x.change(step, zero && !step);
                    HIP(hipDeviceSynchronize());
                    ref.run();
                    opt.run();
                    compare_state(r, c);
                    compare_output(r, c, zero && !step);
                    if (!zero && !step)
                        require(std::bit_cast<float>(r.ba.read()[v]) == alpha_projection, "BA witness not exercised");
                    if (!step) {
                        r.rollback(reject, swap);
                        c.rollback(reject, swap);
                    }
                }
                ++pairs;
            }
        }
    r.bind(0, 3);
    c.bind(0, 3);
    Graph rf(r, false, 0, 6), cf(c, true, 0, 2), rs(r, false, 6, 9), cs(c, true, 2, 4), rb(r, false, 9, 12),
        cb(c, true, 4, 6);
    r.init(false);
    c.init(false);
    for (int step : {0, 1}) {
        x.change(step, false);
        HIP(hipDeviceSynchronize());
        rf.run();
        cf.run();
        same("input CompactX", r.scratch, c.scratch, false);
        compare_front(r, c);
        rs.run();
        cs.run();
        compare_state(r, c);
        same("raw state output", r.raw, c.raw);
        rb.run();
        cb.run();
        compare_output(r, c, false);
    }
    for (auto b : {&x.xn, &x.conv, &x.norm, &x.a, &x.dt, &x.qweight, &x.baweight, &x.oweight})
        b->guards();
    std::printf("v=%d two-step pairs=%d staged=2 parity PASS\n", v, pairs);
    if (!timing)
        return;
    // Include normalization in both front intervals: upstream computes gates
    // after normalization, while the candidate folds gates into projection.
    Graph front0(r, false, 0, 8), front1(c, true, 0, 3), all0(r, false, 0, 12), all1(c, true, 0, 6);
    auto measure = [&](const char *name, const Graph &left, const Graph &right, bool back) {
        // gdn_out<true> overwrites its input. Regenerate the same raw tensor
        // before each independently timed back replay, outside the interval.
        const int repeats = back ? 1 : 32;
        std::array<double, 11> a{}, b{};
        for (int i = 0; i < 11; ++i) {
            r.init(false);
            c.init(false);
            HIP(hipDeviceSynchronize());
            if (back) {
                rf.run();
                cf.run();
                rs.run();
                cs.run();
            }
            if (i & 1) {
                b[i] = right.us(repeats);
                a[i] = left.us(repeats);
            } else {
                a[i] = left.us(repeats);
                b[i] = right.us(repeats);
            }
        }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        std::printf("v=%d %s repeats=%d reference_us=%.3f candidate_us=%.3f\n", v, name, repeats, a[5], b[5]);
    };
    measure("front+norm", front0, front1, false);
    measure("out+quant+wo", rb, cb, true);
    measure("full", all0, all1, false);
}
} // namespace

int main(int argc, char **argv) {
    try {
        const bool timing = argc == 2 && std::string(argv[1]) == "--time";
        require(argc == 1 || timing, "usage: gdn_check [--time]");
        for (auto k : {"HERD_ROCM_DENSE_256CTA_R4_N512", "HERD_ROCM_DENSE_PQ256_NPAD4608",
                       "HERD_ROCM_U4_PQ256_R4_FULLSMEM", "HERD_ROCM_U4_PQ256_FS_OPT", "HERD_ROCM_U8_FW256_SN8"})
            require(setenv(k, "1", 1) == 0, "cannot configure reference");
        hipStream_t stream;
        HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        for (int v : {10, 12})
            exercise(v, stream, timing);
        HIP(hipStreamDestroy(stream));
        std::puts("PASS");
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
