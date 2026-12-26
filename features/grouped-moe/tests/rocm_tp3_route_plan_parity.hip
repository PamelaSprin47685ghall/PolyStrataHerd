/* Link one set of production gfx1030 objects and their matching API headers:
   f=features/grouped-moe; o=build/rocm-gfx1030/$f/CMakeFiles/herd_feature_grouped-moe.dir/src
   hipcc --offload-arch=gfx1030 -std=c++20 -O3 -DSTRATA_USE_HIP -I$f/src -c $f/tests/rocm_tp3_route_plan_parity.hip -o
   /tmp/route.o hipcc --offload-arch=gfx1030 /tmp/route.o $o/{imma_repack,imma_u4_experts,imma_gr_u4_asym}.hip.o -o
   /tmp/route env -i LD_LIBRARY_PATH=/opt/rocm/lib /tmp/route 0 [--time] Run only on an admitted, idle card. Synthetic
   routing sensitivity, not a production trace or a multi-device throughput measurement. Arms: FAST,PLAN.
*/
#include "imma_u4_experts.hpp"
#include "rocm_tp3_route_plan.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace gm = herd::grouped_moe;
using Slot = gm::RocmRouteSlot;
using Plan = std::array<Slot, 32>;
using Ids = std::array<int32_t, 32>;
constexpr int dim = 2048, ff = 512, sh = 256, experts = 256, layers = 40;
constexpr int cache = 128 << 10, cx_bytes = 8224;
constexpr uint32_t poison = 0xffc12345u;
constexpr Ids pool{0,  1,  2,  3,  4,  5,  6,   7,   8,   9,   10,  11,  12,  13,  14,  15,
                   31, 32, 63, 64, 95, 96, 127, 128, 159, 160, 191, 192, 223, 224, 254, 255};
constexpr Ids repeated{255, 0,  255, 1, -1, 1,   2, 3,  0,  -1, 1, 255, 255, 2,   0,  -1,
                       1,   -1, 0,   0, -1, 255, 1, -1, -1, 0,  0, -1,  -1,  255, -1, 255};
void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
#define HIP(call)                                                                                                      \
    do {                                                                                                               \
        auto err = (call);                                                                                             \
        if (err != hipSuccess)                                                                                         \
            throw std::runtime_error(std::string(#call) + ": " + hipGetErrorString(err));                              \
    } while (0)

// Group in one forward pass. Later occurrences in the same row are
// independent assignments, never destinations of the cross-row owner.
Plan reference(const int32_t *ids) {
    Plan out;
    out.fill({-1, 0, 0, 0});
    std::array<int, experts> owner, last;
    owner.fill(-1);
    last.fill(-1);
    for (int i = 0; i < 32; ++i) {
        const int e = ids[i], row = i / 8;
        if (e < 0)
            continue;
        require(e < experts, "bad expert");
        if (owner[e] < 0)
            owner[e] = i;
        Slot &p = out[last[e] == row ? i : owner[e]];
        last[e] = row;
        p.eid = e;
        p.dst_pack |= uint32_t(i) << (8 * p.count);
        p.tok_pack |= uint32_t(row) << (8 * p.count++);
    }
    return out;
}

// Eight repeated, mixed fanout (1,2,3,4), disjoint, and an entire
// rank-local row. Rotation moves a repeated expert between slot numbers.
int chosen(int pattern, int row, int k) {
    int i = (k + row * 3) % 8;
    switch (pattern) {
    case 0:
        return pool[i];
    case 1:
        return pool[i < 4 && row <= i ? i : 8 * row + i];
    case 2:
        return pool[8 * row + i];
    default: {
        constexpr int local[]{0, 3, 6, 9, 12, 63, 96, 255};
        return local[i];
    }
    }
}
void cpu_check() {
    const auto p = reference(repeated.data());
    require(p[0].count == 4 && p[0].dst_pack == 0x1d150b00 && p[0].tok_pack == 0x03020100 && p[2].count == 1 &&
                p[2].dst_pack == 2 && !p[4].count && !p[11].count && p[12].count == 1 && p[12].tok_pack == 1 &&
                p[3].count == 3 && p[6].count == 2 && p[7].count == 1,
            "duplicate fixture");
    Ids mixed;
    for (int i = 0; i < 32; ++i)
        mixed[i] = chosen(1, i / 8, i % 8);
    const auto m = reference(mixed.data());
    for (int i = 0; i < 4; ++i)
        require(m[i].count == i + 1, "missing fanout");
    require(gm::imma_compact_x_bytes(dim, 4) == cx_bytes && sizeof(Plan) == 512, "changed scratch ABI");
}

template <class T> struct Device {
    T *p{};
    explicit Device(size_t n) { HIP(hipMalloc(&p, n * sizeof(T))); }
    Device(const Device &) = delete;
    ~Device() { (void)hipFree(p); }
};
void upload(void *dst, const void *src, size_t n) { HIP(hipMemcpy(dst, src, n, hipMemcpyHostToDevice)); }
void same(const void *a, const void *b, size_t bytes, const char *label) {
    if (!std::memcmp(a, b, bytes))
        return;
    const auto *x = static_cast<const uint8_t *>(a), *y = static_cast<const uint8_t *>(b);
    size_t i = 0;
    while (x[i] == y[i])
        ++i;
    throw std::runtime_error(std::string(label) + " differs at byte " + std::to_string(i));
}

// Every output has a trailing red zone. A single D2H copy snapshots one
// layer, including the reserved slot barrier and inactive expert slots.
template <class T, size_t N> struct alignas(64) Field {
    T v[N];
    uint32_t guard[16];
    void check() const {
        for (auto x : guard)
            require(x == poison, "red zone");
    }
};
struct Result {
    uint32_t prefix[16];
    Field<float, 4 * experts> logits;
    Field<float, 4> sg;
    Field<int32_t, 32> ids;
    Field<float, 32> w;
    Field<uint32_t, cache / 4> scratch;
    Field<float, 32 * ff> h;
    Field<float, 32 * dim> d;
    Field<float, 4 * sh> shared_h;
    Field<float, 4 * dim> shared_d;
    Slot *plan() { return reinterpret_cast<Slot *>(scratch.v + cx_bytes / 4); }
    void validate(bool planned, bool shared, bool injected = false) const {
        for (auto x : prefix)
            require(x == poison, "underflow");
        logits.check();
        sg.check();
        ids.check();
        w.check();
        scratch.check();
        h.check();
        d.check();
        shared_h.check();
        shared_d.check();
        if (planned) {
            auto cpu = reference(ids.v);
            same(scratch.v + cx_bytes / 4, cpu.data(), sizeof(cpu), "CPU plan");
        }
        for (int j = (cx_bytes + (planned ? int(sizeof(Plan)) : 0)) / 4; j < cache / 4; ++j)
            require(scratch.v[j] == poison, "scratch suffix or disabled plan written");
        auto valid = [](const float *a, int n, bool active) {
            for (int i = 0; i < n; ++i)
                require(active ? std::isfinite(a[i]) : std::bit_cast<uint32_t>(a[i]) == poison,
                        "missing valid output or invalid slot overwritten");
        };
        valid(logits.v, 4 * experts, true);
        valid(sg.v, 4, true);
        valid(shared_h.v, 4 * sh, shared);
        valid(shared_d.v, 4 * dim, shared);
        for (int r = 0; r < 4; ++r) {
            auto *codes = reinterpret_cast<const uint8_t *>(scratch.v) + r * dim;
            require(std::accumulate(codes, codes + dim, 0u) == scratch.v[dim + 4 + r], "CompactX sum");
            float scale = std::bit_cast<float>(scratch.v[dim + r]);
            require(std::isfinite(scale) && scale >= 0, "CompactX scale");
            if (!scale)
                for (int j = 0; j < dim; ++j)
                    require(codes[j] == 128, "zero row");
            for (int a = r * 8; a < (r + 1) * 8; ++a) {
                valid(h.v + a * ff, ff, ids.v[a] >= 0);
                valid(d.v + a * dim, dim, ids.v[a] >= 0);
                if (!injected && ids.v[a] < 0)
                    require(!std::bit_cast<uint32_t>(w.v[a]), "unowned weight");
            }
        }
    }
    // CPU witness for the original M reader, not a GPU AllReduce test.
    std::vector<float> combine(bool run_shared) const {
        std::vector<float> out(4 * dim);
        for (int i = 0; i < 4 * dim; ++i) {
            int r = i / dim;
            float sum = run_shared ? shared_d.v[i] * (1.f / (1.f + std::exp(-sg.v[r]))) : 0.f;
            for (int a = r * 8; a < (r + 1) * 8; ++a)
                if (ids.v[a] >= 0)
                    sum = std::fma(w.v[a], d.v[a * dim + i % dim], sum);
            require(std::isfinite(sum), "negative slot leaked into M");
            out[i] = sum;
        }
        return out;
    }
    void compare(const Result &ref, bool run_shared) const {
        same(logits.v, ref.logits.v, sizeof(logits.v), "logits");
        same(sg.v, ref.sg.v, sizeof(sg.v), "sg");
        same(ids.v, ref.ids.v, sizeof(ids.v), "IDs");
        same(w.v, ref.w.v, sizeof(w.v), "post-mod weights");
        same(scratch.v, ref.scratch.v, cx_bytes, "CompactX");
        same(h.v, ref.h.v, sizeof(h.v), "GU");
        same(d.v, ref.d.v, sizeof(d.v), "DOWN");
        same(shared_h.v, ref.shared_h.v, sizeof(shared_h.v), "shared GU");
        same(shared_d.v, ref.shared_d.v, sizeof(shared_d.v), "shared DOWN");
        same(combine(run_shared).data(), ref.combine(run_shared).data(), 4 * dim * sizeof(float), "M");
    }
    int top8(int rank) const {
        std::array<bool, experts> seen{};
        for (int r = 0; r < 4; ++r) {
            std::array<int, experts> idx;
            std::iota(idx.begin(), idx.end(), 0);
            auto score = logits.v + r * experts;
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return score[a] > score[b]; });
            double sum = 0;
            for (int k = 0; k < 8; ++k)
                sum += std::exp(double(score[idx[k]]) - score[idx[0]]);
            for (int k = 0; k < 8; ++k) {
                int a = 8 * r + k, e = idx[k];
                bool own = e % 3 == rank;
                require(ids.v[a] == (own ? e : -1), "unstable Top8 or wrong mod3");
                if (own) {
                    seen[e] = true;
                    double expected = std::exp(double(score[e]) - score[idx[0]]) / sum;
                    require(std::abs(w.v[a] - expected) < 2e-6, "softmax applied after filtering");
                }
            }
        }
        return std::count(seen.begin(), seen.end(), true);
    }
};

// Use the production packers. Individual experts differ in scale; all
// accessed matrices have disjoint storage even for numerically tied rows.
struct Matrix {
    int k, n;
    size_t size = gm::imma_u4_bytes(k, n);
    gm::ImmaU4DenseMeta at(const void *p) const {
        return {p, k, n, gm::imma_u4_scales_off(k, n), gm::imma_u4_wsums_off(k, n), size};
    }
    void init(uint8_t *p, std::mt19937 &gen) const {
        std::vector<float> src(k * n);
        for (auto &x : src)
            x = (int(gen() % 2049) - 1024) * 0x1p-15f;
        gm::imma_pack_u4_rows(src.data(), p, k, n, 0, n);
    }
};
struct Weights {
    Matrix gu{dim, ff}, down{ff, dim}, su{dim, sh}, sd{sh, dim};
    size_t stride = gu.size * 2 + down.size, shared_off = 32 * stride, bytes = shared_off + su.size * 2 + sd.size;
    size_t router_bytes = gm::imma_u8_bytes(dim, experts);
    Device<uint8_t> matrices, router;
    Device<const void *> table;
    Device<float> x, gate;
    int count;
    explicit Weights(int n)
        : matrices(n * bytes), router(n * router_bytes), table(n * experts), x(n * 4 * dim), gate(n * dim), count(n) {
        std::mt19937 rng(914);
        std::vector<uint8_t> packed(bytes);
        auto *p = packed.data();
        gu.init(p, rng);
        gu.init(p + gu.size, rng);
        down.init(p + 2 * gu.size, rng);
        for (int j = 1; j < 32; ++j) {
            auto *dst = p + j * stride;
            std::memcpy(dst, p, stride);
            auto *scale = reinterpret_cast<float *>(dst + gu.at(dst).scales_off);
            for (int i = 0; i < ff; ++i)
                scale[i] *= 1.f + j / 32.f;
        }
        p += shared_off;
        su.init(p, rng);
        su.init(p + su.size, rng);
        sd.init(p + 2 * su.size, rng);
        upload(matrices.p, packed.data(), bytes);
        std::vector<const void *> addresses(n * experts);
        std::vector<uint16_t> gate_weights(2 * n * dim);
        for (int j = 0; j < dim; ++j)
            gate_weights[j] = uint16_t(std::bit_cast<uint32_t>((int(rng() % 513) - 256) * 0x1p-13f) >> 16);
        for (int i = 0; i < n; ++i) {
            auto *layer = matrices.p + i * bytes;
            if (i)
                HIP(hipMemcpy(layer, matrices.p, bytes, hipMemcpyDeviceToDevice));
            for (int j = 0; j < 32; ++j)
                addresses[i * experts + pool[j]] = layer + j * stride;
            if (i)
                std::copy_n(gate_weights.data(), dim, gate_weights.data() + i * 2 * dim);
        }
        upload(table.p, addresses.data(), addresses.size() * sizeof(void *));
        upload(gate.p, gate_weights.data(), gate_weights.size() * sizeof(uint16_t));
    }
    void input(int pattern, int swap) const {
        std::vector<float> src(dim * experts), v(4 * dim);
        std::vector<uint8_t> packed(router_bytes);
        // Router columns 0..3 select a row; column 4 pins a common scale.
        // Other coordinates feed the shared gate and both expert projections.
        for (int e = 0; e < experts; ++e) {
            for (int r = 0; r < 4; ++r)
                src[e * dim + r] = -.125f;
            src[e * dim + 4] = 127.f / 16;
        }
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 8; ++k)
                src[chosen(pattern, r, k) * dim + r] = float(24 - k) / 16;
        if (pattern == 4) {
            // Tie across an 8/9 boundary, including lane 31 and id 255.
            for (int e : pool)
                for (int r = 0; r < 4; ++r)
                    src[e * dim + r] = e >= 31 ? 1.f : -1.f;
        }
        gm::imma_pack_u8_rows(src.data(), packed.data(), dim, experts, 0, experts);
        for (int i = 0; i < count; ++i) {
            upload(router.p + i * router_bytes, packed.data(), router_bytes);
            for (int r = 0; r < 4; ++r) {
                int key = r ^ swap;
                auto *y = v.data() + r * dim;
                std::fill_n(y, dim, 0.f);
                if (pattern == 5 || (pattern == 4 && !key))
                    continue;
                y[key] = 1.f;
                for (int j = 5; j < dim; ++j)
                    y[j] = ((j * 193 + key * 721) % 2039 - 1019) * 0x1p-10f;
            }
            upload(x.p + i * 4 * dim, v.data(), v.size() * sizeof(float));
        }
    }
    gm::ImmaCompactX route(int i, Result *y, int mode, int parity, hipStream_t stream, int rows = 4,
                           bool bf16 = true) const {
        gm::ImmaU8Meta m{
            router.p + i * router_bytes,         dim,         experts, gm::imma_u8_scales_off(dim, experts),
            gm::imma_u8_wsums_off(dim, experts), router_bytes};
        gm::ImmaCompactX cx{};
        bool routed = false, wrote = true;
        bool expected = (mode & 1) && rows == 4 && bf16 && parity >= 48 && parity <= 50;
        require(gm::imma_u8_router_and_shgate(m, gate.p + i * dim, bf16, x.p + i * 4 * dim, y->logits.v, y->sg.v, rows,
                                              y->scratch.v, cache - 1024, stream, 1.f, &cx, y->ids.v, y->w.v, parity,
                                              &routed, nullptr, nullptr, nullptr, nullptr, bool(mode & 2),
                                              (mode & 1) ? y->plan() : nullptr, &wrote),
                "router declined");
        require(routed && wrote == expected && cx.rows == rows && cx.n_in == dim && cx.x_u32 == y->scratch.v &&
                    cx.x_scales == reinterpret_cast<float *>(y->scratch.v + rows * dim / 4) &&
                    cx.x_sums == y->scratch.v + rows * dim / 4 + 4,
                "route dispatch or CompactX layout");
        return cx;
    }
    void consume(int i, Result *y, gm::ImmaCompactX cx, bool shared, bool planned, hipStream_t stream) const {
        auto *p = matrices.p + i * bytes + shared_off;
        auto g = su.at(p), u = su.at(p + su.size), d = sd.at(p + su.size * 2);
        gm::ImmaU4SharedAppend append{&g, &u, &d, y->shared_h.v, y->shared_d.v, 1.5f, .5f, .75f, 1.25f};
        gm::ImmaU4ExpertLayer info{this,
                                   dim,
                                   ff,
                                   experts,
                                   0,
                                   gu.size,
                                   gu.size * 2,
                                   gu.at(p).scales_off,
                                   gu.at(p).wsums_off,
                                   down.at(p).scales_off,
                                   down.at(p).wsums_off,
                                   stride};
        bool combined = true;
        require(gm::imma_u4_moe_decode(info, table.p + i * experts, y->ids.v, x.p + i * 4 * dim, y->h.v, y->d.v,
                                       nullptr, 0, nullptr, 0, cx.rows, 8, 2.f, stream, &cx, shared ? &append : nullptr,
                                       nullptr, nullptr, &combined, planned ? y->plan() : nullptr) &&
                    !combined,
                "MoE declined or combined");
    }
};

// Captured addresses and arguments distinguish real hits from a silent
// fallback to the original kernels (same grid and identical numerical result).
const void *pointer_arg(const hipKernelNodeParams &p, int idx) {
    const void *src;
    if (p.kernelParams)
        src = p.kernelParams[idx];
    else {
        require(p.extra && p.extra[0] == HIP_LAUNCH_PARAM_BUFFER_POINTER && p.extra[1] &&
                    p.extra[2] == HIP_LAUNCH_PARAM_BUFFER_SIZE && p.extra[3] &&
                    *static_cast<const size_t *>(p.extra[3]) >= sizeof(void *) * (idx + 1),
                "packed kernel args");
        src = static_cast<const char *>(p.extra[1]) + sizeof(void *) * idx;
    }
    const void *ptr{};
    std::memcpy(&ptr, src, sizeof(ptr));
    return ptr;
}
struct Hits {
    void *router[4]{};
    void *consumers[2][2]{};
    void record(int stage, int mode, const hipKernelNodeParams &p, Result *y, bool shared) {
        require(p.func && p.blockDim.x == 256 && p.gridDim.x == (stage ? 16u : 32u) &&
                    p.gridDim.y == (stage ? 32u + unsigned(shared) : 1u),
                "unexpected launch geometry");
        void *&f = stage ? consumers[stage - 1][mode & 1] : router[mode];
        require(!f || f == p.func, "inconsistent kernel selection");
        f = p.func;
        if (stage) {
            const void *arg = (mode & 1) ? static_cast<void *>(y->plan()) : static_cast<void *>(y->ids.v);
            require(pointer_arg(p, 1) == arg, "consumer read fallback or stale plan");
        } else
            require(pointer_arg(p, 5) == y->scratch.v, "wrong CompactX destination");
    }
    void check() const {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < i; ++j)
                require(router[i] != router[j], "router arm aliased");
        for (auto &pair : consumers)
            require(pair[0] != pair[1], "plan ignored by consumer");
    }
};
struct Graph {
    hipGraphExec_t exec{};
    ~Graph() {
        if (exec)
            (void)hipGraphExecDestroy(exec);
    }
    void capture(const Weights &w, int copies, Result *y, int mode, int rank, bool shared, hipStream_t s, Hits &hits) {
        HIP(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
        for (int i = 0; i < copies; ++i) {
            int j = i % w.count;
            auto cx = w.route(j, y + i, mode, 48 + rank, s);
            w.consume(j, y + i, cx, shared, mode & 1, s);
        }
        hipGraph_t graph;
        HIP(hipStreamEndCapture(s, &graph));
        size_t n = 0;
        HIP(hipGraphGetNodes(graph, nullptr, &n));
        require(n == size_t(copies * 3), "extra launch or missing node");
        hipGraphNode_t node{};
        n = 1;
        HIP(hipGraphGetRootNodes(graph, &node, &n));
        for (int i = 0; i < copies * 3; ++i) {
            require(n == 1 && node, "broken chain");
            hipKernelNodeParams p{};
            HIP(hipGraphKernelNodeGetParams(node, &p));
            hits.record(i % 3, mode, p, y + i / 3, shared);
            hipGraphNode_t next{};
            n = 1;
            HIP(hipGraphNodeGetDependentNodes(node, &next, &n));
            node = next;
        }
        require(!n, "extra successor");
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        HIP(hipGraphDestroy(graph));
    }
};
struct Outputs {
    int copies;
    Device<Result> y;
    explicit Outputs(int n) : copies(n), y(n) {}
    void reset(hipStream_t s) const {
        HIP(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(y.p), poison, copies * sizeof(Result) / 4, s));
    }
    std::vector<Result> read(hipStream_t s) const {
        HIP(hipStreamSynchronize(s));
        std::vector<Result> v(copies);
        HIP(hipMemcpy(v.data(), y.p, v.size() * sizeof(Result), hipMemcpyDeviceToHost));
        return v;
    }
};

void edge_cases(hipStream_t s, const Weights &w) {
    Outputs out(1);
    struct Case {
        int rows, parity;
        bool bf16;
    };
    for (auto c : {Case{3, 48, true}, Case{4, -1, true}, Case{4, 32, true}, Case{4, 48, false}}) {
        std::vector<Result> baseline;
        for (int mode : {0, 3}) {
            out.reset(s);
            auto cx = w.route(0, out.y.p, mode, c.parity, s, c.rows, c.bf16);
            if (c.rows == 3) {
                // A stale but well-formed R4 plan must not override R3 ids.
                Plan empty{};
                HIP(hipStreamSynchronize(s));
                upload(out.y.p->plan(), empty.data(), sizeof(empty));
                w.consume(0, out.y.p, cx, true, mode != 0, s);
            }
            auto v = out.read(s);
            for (int j = cx_bytes / 4 + (c.rows == 3 ? int(sizeof(Plan) / 4) : 0); j < cache / 4; ++j)
                require(v[0].scratch.v[j] == poison, "fallback wrote a plan");
            if (!mode)
                baseline = std::move(v);
            else
                same(v.data(), baseline.data(), sizeof(Result), "non-target router");
        }
    }
    // Top8 never emits repeated ids within one row. Inject them after a
    // real CompactX projection to exercise the consumer contract separately.
    const Plan plan = reference(repeated.data());
    for (bool shared : {false, true}) {
        std::vector<Result> baseline;
        for (bool planned : {false, true}) {
            auto *y = out.y.p;
            out.reset(s);
            auto cx = w.route(0, y, 0, 48, s);
            HIP(hipStreamSynchronize(s));
            upload(y->ids.v, repeated.data(), sizeof(repeated));
            float weight[32];
            for (int i = 0; i < 32; ++i)
                weight[i] = float(i + 1) / 32;
            upload(y->w.v, weight, sizeof(weight));
            if (planned)
                upload(y->plan(), plan.data(), sizeof(plan));
            w.consume(0, y, cx, shared, planned, s);
            auto v = out.read(s);
            v[0].validate(planned, shared, true);
            if (!planned)
                baseline = std::move(v);
            else
                v[0].compare(baseline[0], shared);
        }
    }
}

void measure(Graph (&graphs)[4], hipStream_t s, int rank, int pattern, int addresses, int unique) {
    hipEvent_t a, b;
    HIP(hipEventCreate(&a));
    HIP(hipEventCreate(&b));
    constexpr int reps = 6;
    for (int round = 0; round < 4; ++round)
        for (int step = 0; step < 4; ++step) {
            constexpr int order[4][4] = {{0, 1, 3, 2}, {2, 3, 1, 0}, {1, 2, 0, 3}, {3, 0, 2, 1}};
            int mode = order[round][step];
            auto run = [&] { HIP(hipGraphLaunch(graphs[mode].exec, s)); };
            run();
            run();
            HIP(hipEventRecord(a, s));
            for (int i = 0; i < reps; ++i)
                run();
            HIP(hipEventRecord(b, s));
            HIP(hipEventSynchronize(b));
            float ms;
            HIP(hipEventElapsedTime(&ms, a, b));
            std::printf("synthetic rank=%d pattern=%d U=%d addresses=%d layers=40 FAST_PLAN=%d%d round=%d reps=%d "
                        "chain_ms=%.6f\n",
                        rank, pattern, unique, addresses, mode / 2, mode % 2, round, reps, ms / reps);
        }
    HIP(hipEventDestroy(a));
    HIP(hipEventDestroy(b));
}
void exercise(const Weights &w, hipStream_t s, int rank, bool shared, bool time) {
    const int copies = time ? layers : 1;
    Outputs out(copies);
    Hits hits;
    Graph graphs[4];
    for (int mode = 0; mode < 4; ++mode)
        graphs[mode].capture(w, copies, out.y.p, mode, rank, shared, s, hits);
    hits.check();
    for (int pattern = 0; pattern < (time ? 3 : 6); ++pattern) {
        std::vector<Result> first;
        int unique = -1;
        for (int swap : {0, 2, 0}) {
            w.input(pattern, swap);
            std::vector<Result> baseline;
            for (int mode = 0; mode < 4; ++mode) {
                out.reset(s);
                HIP(hipGraphLaunch(graphs[mode].exec, s));
                auto v = out.read(s);
                for (int i = 0; i < copies; ++i) {
                    const Result &y = v[i];
                    y.validate(mode & 1, shared);
                    int u = y.top8(rank);
                    if (unique < 0)
                        unique = u;
                    require(u == unique, "changed fanout");
                    if (pattern < 4)
                        for (int a = 0; a < 32; ++a) {
                            int e = chosen(pattern, (a / 8) ^ swap, a % 8);
                            require(y.ids.v[a] == (e % 3 == rank ? e : -1),
                                    "unexpected synthetic routing or stale replay");
                        }
                    if (mode)
                        y.compare(baseline[i], shared);
                    else if (!first.empty() && !swap)
                        y.compare(first[i], shared);
                }
                if (!mode)
                    baseline = std::move(v);
            }
            if (first.empty())
                first = std::move(baseline);
        }
        std::printf("parity rank=%d shared=%d pattern=%d U=%d layers=%d addresses=%d arms=00,01,10,11 replays=3 "
                    "hits=4/2/2 PASS\n",
                    rank, int(shared), pattern, unique, copies, w.count);
        if (time)
            measure(graphs, s, rank, pattern, w.count, unique);
    }
}
void configure() {
    for (const char *key : {"HERD_ROCM_ROUTER_R4_OPT", "HERD_ROCM_MOE_GU_R4_FULLSMEM", "HERD_ROCM_MOE_GU_R4_SPLITSP",
                            "HERD_ROCM_MOE_GU_R4_PF_META", "HERD_ROCM_MOE_DOWN_R4_PARQ", "HERD_ROCM_MOE_DOWN_R4_LV64"})
        require(!setenv(key, "1", 1), "setenv");
    require(!setenv("HERD_ROCM_MOE_GU_R4_FS_LV64", "2", 1) && !setenv("HERD_MUSA_MOE_DEDUP_SUBR2", "0", 1) &&
                !setenv("HERD_ROCM_ROUTER_R4_SN", "0", 1),
            "setenv");
}
} // namespace
int main(int argc, char **argv) try {
    cpu_check();
    if (argc == 2 && !std::strcmp(argv[1], "--cpu")) {
        std::puts("CPU duplicate and fanout fixtures PASS");
        return 0;
    }
    require((argc == 2 || (argc == 3 && !std::strcmp(argv[2], "--time"))) && std::strlen(argv[1]) == 1 &&
                argv[1][0] >= '0' && argv[1][0] <= '2',
            "usage: route DEVICE [--time] | --cpu");
    int dev = argv[1][0] - '0';
    configure();
    HIP(hipSetDevice(dev));
    hipStream_t stream;
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    {
        Weights hot(1);
        hot.input(1, 0);
        edge_cases(stream, hot); // Also primes the per-device last-CTA counter outside capture.
        for (int rank = 0; rank < 3; ++rank)
            exercise(hot, stream, rank, true, false);
        exercise(hot, stream, 2, false, false);
        if (argc == 3) {
            exercise(hot, stream, dev, true, true);
            Weights cold(layers);
            exercise(cold, stream, dev, true, true);
        }
    }
    HIP(hipStreamDestroy(stream));
    gm::imma_release_repack_scratch(dev);
    std::puts("production route + GU + DOWN parity PASS");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
