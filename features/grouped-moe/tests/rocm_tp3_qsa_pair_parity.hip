/* Link against the production objects. No seam installation or model files.
   f=features/grouped-moe; b=build/rocm-gfx1030; e=third_party/upstream/engine
   o=$b/$f/CMakeFiles/herd_feature_grouped-moe.dir/src
   hipcc --offload-arch=gfx1030 -std=c++20 -DSTRATA_USE_HIP -O3 -I$f/src -I$e/include -I$e/src/poly \
     -c $f/tests/rocm_tp3_qsa_pair_parity.hip -o /tmp/pair.o
   hipcc --offload-arch=gfx1030 /tmp/pair.o $b/upstream/CMakeFiles/strata-poly.dir/src/poly/{kernels,qwen4}.cu.o \
     $o/imma_{repack,gr_u4_asym,u4_experts}.hip.o $o/rocm_{tp3_qsa_pair,qsa_topk,qsa_attend}.hip.o \
     -L/opt/rocm/lib -lhipblas -o /tmp/pair
   env -i LD_LIBRARY_PATH=/opt/rocm/lib /tmp/pair 0 --time
*/
#include "rocm_qsa.hpp"
#include "rocm_tp3_qsa_pair.hpp"
#include "imma_u4_experts.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace gm = herd::grouped_moe;
namespace poly = strata::poly;
constexpr int dim = 256, blocks = 1024, cells = 4096, cap = 2051, chunks = 33;
constexpr int index_dim = 128, index_heads = 4, rot = 64, width = 2048;
constexpr float eps = 1.e-6f, theta = .6521f;
using Ids = std::vector<int32_t>;

void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
void check(hipError_t err, int line) {
    if (err != hipSuccess)
        throw std::runtime_error(std::to_string(line) + ": " + hipGetErrorString(err));
}
#define HIP(x) check((x), __LINE__)

// A tail never competes with a complete block. Prefer low block numbers on ties,
// then emit the winning blocks in physical order, not score order.
Ids select_host(const float *scores, int p) {
    const int complete = (p + 1) / 4;
    Ids winners(complete), ids;
    std::iota(winners.begin(), winners.end(), 0);
    std::stable_sort(winners.begin(), winners.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    winners.resize(512);
    std::sort(winners.begin(), winners.end());
    for (int b : winners)
        for (int i = 0; i < 4; ++i)
            ids.push_back(4 * b + i);
    for (int i = 4 * complete; i <= p; ++i)
        ids.push_back(i);
    return ids;
}

enum Pattern { noise, ties, evict };
struct Case {
    int pos[2];
    Pattern kind;
};
constexpr Case cases[] = {{{2047, 2047}, noise}, {{2050, 2051}, evict}, {{4094, 2050}, ties},
                          {{2051, 4094}, evict}, {{2048, 2049}, noise}, {{4094, 2051}, noise},
                          {{2051, 2050}, ties},  {{2047, 2047}, noise}, {{2515, 2525}, noise}};

void fixture_check() {
    std::array<float, blocks> scores{};
    for (int p = 2047; p < 4096; ++p) {
        scores.fill(0);
        const auto low = select_host(scores.data(), p);
        std::iota(scores.begin(), scores.end(), 1.f);
        const auto high = select_host(scores.data(), p);
        require(low.size() == 2048 + (p + 1) % 4u && high.size() == low.size(), "host tail size");
        for (int i = 0; i < 2048; ++i)
            require(low[i] == i && high[i] == (p + 1) / 4 * 4 - 2048 + i, "host block order");
        for (size_t i = 2048; i < high.size(); ++i)
            require(low[i] == high[i] && high[i] == p + 1 - int(high.size() - i), "host tail");
    }
    std::puts("CPU complete-block, tie and eviction fixtures PASS");
}

template <class T> struct Buffer {
    static constexpr int pad = 64;
    T *base{};
    int n;
    explicit Buffer(int size) : n(size) {
        HIP(hipMalloc(&base, (n + 2 * pad) * sizeof(T)));
        HIP(hipMemset(base, 0xff, (n + 2 * pad) * sizeof(T)));
    }
    ~Buffer() { (void)hipFree(base); }
    Buffer(const Buffer &) = delete;
    T *ptr() const { return base + pad; }
    void clear() const { HIP(hipMemset(ptr(), 0xff, n * sizeof(T))); }
    void upload(const T *src) const { HIP(hipMemcpy(ptr(), src, n * sizeof(T), hipMemcpyHostToDevice)); }
    template <class Fn> void fill(Fn fn) const {
        std::vector<T> host(n);
        for (int i = 0; i < n; ++i)
            host[i] = fn(i);
        upload(host.data());
    }
    std::vector<T> read() const {
        std::vector<T> host(n + 2 * pad);
        HIP(hipMemcpy(host.data(), base, host.size() * sizeof(T), hipMemcpyDeviceToHost));
        for (int off : {0, n + pad}) {
            auto b = reinterpret_cast<const unsigned char *>(host.data() + off);
            require(std::all_of(b, b + pad * sizeof(T), [](auto x) { return x == 255; }), "guard overwritten");
        }
        return {host.begin() + pad, host.end() - pad};
    }
};
using Floats = Buffer<float>;

template <class T> void compare(const char *label, const std::vector<T> &ref, const std::vector<T> &actual) {
    require(ref.size() == actual.size(), "size mismatch");
    for (size_t i = 0; i < ref.size(); ++i)
        if (std::memcmp(&ref[i], &actual[i], sizeof(T))) {
            std::fprintf(stderr, "%s mismatch at %zu: %.9g vs %.9g\n", label, i, double(ref[i]), double(actual[i]));
            throw std::runtime_error("bitwise mismatch");
        }
}
void same(const char *label, const Floats &a, const Floats &b) {
    const auto ref = a.read();
    require(std::all_of(ref.begin(), ref.end(), [](float v) { return std::isfinite(v); }), "missing/nonfinite output");
    compare(label, ref, b.read());
}
float sample(unsigned i, unsigned salt) {
    unsigned x = (i + salt * 271u) * 2654435761u;
    return (int((x ^ (x >> 13)) % 2003) - 1001) / 897.f;
}
uint16_t half_bits(float v) {
    return std::bit_cast<uint16_t>(_Float16(v));
}

struct Cache {
    Buffer<uint16_t> keys, vals;
    Floats ring{32 * index_dim}, pool{blocks * index_dim};
    explicit Cache(int kv) : keys(cells * kv * dim), vals(keys.n) {}
    void init(int id, Pattern kind) {
        keys.fill([=](int i) { return half_bits(sample(i, id + 1)); });
        vals.fill([=](int i) { return half_bits(sample(i, id + 3)); });
        ring.fill([=](int i) { return kind == evict ? float(i % index_dim == 127) : sample(i, id + 5); });
        pool.fill([=](int i) {
            return kind == evict ? float(i % index_dim == 127 ? 1 + i / index_dim : 0) : sample(i, id + 7);
        });
    }
};

// The same nontrivial output projection consumes both gated Q8_1 streams.
struct Projection {
    Buffer<uint8_t> weights;
    gm::ImmaU4DenseMeta w{};
    explicit Projection(int k) : weights(gm::imma_u4_bytes(k, width)) {
        std::vector<float> dense(k * width);
        for (int i = 0; i < k * width; ++i)
            dense[i] = sample(i, 29) * .03f;
        std::vector<uint8_t> data(weights.n);
        gm::imma_pack_u4_rows(dense.data(), data.data(), k, width, 0, width);
        weights.upload(data.data());
        w.base = weights.ptr();
        w.n_in = k;
        w.n_out = w.n_out_padded = width;
        w.scales_off = gm::imma_u4_scales_off(k, width);
        w.wsums_off = gm::imma_u4_wsums_off(k, width);
        w.total_bytes = weights.n;
    }
};

// Staged comparison uses disjoint scratch for each original slot, so the first
// selection can be examined before attention reuses score. Full replay restores
// the original one-slot scratch alias and the original interleaving.
enum Stage { front, back, full };
struct Work {
    int h, kv, hq, hk, swap;
    hipStream_t stream;
    Cache cache[2];
    Buffer<long long> at{8};
    Floats iqraw{4 * index_heads * index_dim}, iq{iqraw.n}, ik{4 * index_dim}, iw{index_dim};
    Floats qg, kr, v, q, k, w{dim}, score, att;
    Buffer<int32_t> ids{4 * cap}, count{4};
    Buffer<uint8_t> q8, scratch{131072};
    Floats ao{4 * width};
    gm::RocmQsaPair p{};
    poly::Q4IdxSeqs seqs{};
    Work(int heads, int kh, int order, hipStream_t st)
        : h(heads), kv(kh), hq(h * dim), hk(kv * dim), swap(order), stream(st), cache{Cache(kv), Cache(kv)}, qg(8 * hq),
          kr(4 * hk), v(4 * hk), q(4 * hq), k(4 * hk), score(4 * h * chunks * (dim + 2)), att(4 * hq),
          q8(4 * hq / 32 * 36) {
        p = {at.ptr(),    {},        {},        {},          k.ptr(), v.ptr(), iq.ptr(),    q.ptr(),
             score.ptr(), att.ptr(), ids.ptr(), count.ptr(), h,       kv,      index_heads, .0625f};
        for (int slot = 0; slot < 2; ++slot) {
            auto &c = cache[slot ^ swap];
            p.keys[slot] = c.keys.ptr();
            p.vals[slot] = c.vals.ptr();
            p.pool[slot] = c.pool.ptr();
            for (int r : {2 * slot, 2 * slot + 1}) {
                seqs.raw_ring[r] = c.ring.ptr();
                seqs.pool[r] = c.pool.ptr();
            }
        }
    }
    void reset(Case a, int epoch) {
        for (int i = 0; i < 2; ++i)
            cache[i].init(i, a.kind);
        at.fill([&](int i) { return a.pos[i / 4] + (i / 2) % 2 + (i % 2 ? 31 + epoch * 7 + i / 4 * 107 : 0); });
        // Force a new winning block when the second row completes a group of four.
        // Coordinate 127 is outside RoPE. The new block exceeds all old scores.
        iw.fill([&](int i) { return a.kind == evict && i == 127 ? 256.f : 1.f; });
        iqraw.fill(
            [&](int i) { return a.kind == noise ? sample(i, epoch + 11) : float(a.kind == evict && i % 128 == 127); });
        ik.fill([&](int i) { return a.kind == evict ? float(i % 128 == 127) : sample(i, epoch + 15); });
        qg.fill([&](int i) { return sample(i, epoch + 19); });
        kr.fill([&](int i) { return sample(i, epoch + 23); });
        v.fill([&](int i) { return i % dim == 0 ? 1.00048828125f : sample(i, epoch + 27); });
        w.fill([](int i) { return sample(i, 39); });
        for (auto buf : {&iq, &q, &k, &score, &att, &ao})
            buf->clear();
        ids.clear();
        count.clear();
        q8.clear();
        scratch.clear();
    }
    void index() {
        poly::q4_idx_store_pool_seqs(ik.ptr(), iw.ptr(), seqs, at.ptr(), 128, 4, rot, theta, 1, 4, eps, stream);
        poly::head_norm_rope_rows(iqraw.ptr(), 128, iw.ptr(), iq.ptr(), 128, index_heads, rot, theta, 4, eps, stream, 1,
                                  at.ptr() + 1);
    }
    void chain(bool pair, Stage stage) {
        if (pair) {
            if (stage != back) {
                poly::head_norm_rope_rows(qg.ptr(), 2 * dim, w.ptr(), q.ptr(), dim, h, rot, theta, 4, eps, stream, 1,
                                          p.at + 1);
                poly::head_norm_rope_rows(kr.ptr(), dim, w.ptr(), k.ptr(), dim, kv, rot, theta, 4, eps, stream, 1,
                                          p.at + 1);
                gm::rocm_qsa_pair_store(p, stream);
                gm::rocm_qsa_pair_score(p, stream);
                gm::rocm_qsa_pair_topk(p, stream);
            }
            if (stage != front)
                gm::rocm_qsa_pair_attend(p, stream);
            return;
        }
        for (int s = 0; s < 2; ++s) {
            const int r = 2 * s, offset = stage == full ? 0 : r;
            const auto *a = p.at + 4 * s;
            auto *buf = p.score + (stage == front ? offset * blocks : offset * score.n / 4);
            auto *id = p.ids + offset * cap;
            auto *n = p.count + offset;
            if (stage != back) {
                poly::head_norm_rope(qg.ptr() + 2 * r * hq, 2 * dim, w.ptr(), q.ptr() + r * hq, dim, h, rot, theta, 0,
                                     2, eps, stream, nullptr, nullptr, 1, a + 1);
                poly::head_norm_rope(kr.ptr() + r * hk, dim, w.ptr(), k.ptr() + r * hk, dim, kv, rot, theta, 0, 2, eps,
                                     stream, nullptr, nullptr, 1, a + 1);
                poly::store_f16_at(p.k + r * hk, p.keys[s], hk, a, 2, 0, stream);
                poly::store_f16_at(p.v + r * hk, p.vals[s], hk, a, 2, 0, stream);
                poly::q4_qsa_score(p.idx_q + r * index_heads * index_dim, p.pool[s], buf, blocks, blocks, index_heads,
                                   index_dim, 4, 0, 2, stream, a);
                require(gm::try_rocm_qsa_topk(buf, blocks, id, cap, n, 512, 4, 0, 2, stream, a), "old TopK declined");
            }
            if (stage != front)
                require(gm::try_rocm_qsa_attend(p.q + r * hq, p.keys[s], p.vals[s], {}, {}, id, cap, n, p.att + r * hq,
                                                buf, score.n / 2, dim, h, kv, 2, p.scale, 0, stream),
                        "old attention declined");
        }
    }
    void project(const Projection &wo) {
        poly::q4_mul_sigmoid_q8_1(p.att, qg.ptr(), q8.ptr(), dim, h, 4, stream);
        require(gm::imma_u4_dense_decode(wo.w, p.att, ao.ptr(), 4, stream, scratch.ptr(), scratch.n, q8.ptr()),
                "wo declined");
    }
    // Both selections must finish before either slot reuses score.
    void upstream() {
        for (int r : {0, 2})
            poly::q4_qsa_topk(p.score + r * blocks, blocks, p.ids + r * cap, cap, p.count + r, 512, 4, 0, 2, stream,
                              p.at + 2 * r);
        for (int r : {0, 2})
            poly::q4_qsa_attend(p.q + r * hq, p.keys[r / 2], p.vals[r / 2], {}, {}, p.ids + r * cap, cap, p.count + r,
                                p.att + r * hq, p.score + r * (score.n / 4), score.n / 2, dim, h, kv, 2, p.scale, 0,
                                stream);
    }
};

struct Replay {
    hipStream_t stream;
    hipGraphExec_t exec{};
    std::vector<void *> functions;
    template <class F> Replay(hipStream_t st, F dispatch, const std::vector<dim3> &grids = {}) : stream(st) {
        hipGraph_t graph;
        HIP(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
        dispatch();
        HIP(hipStreamEndCapture(st, &graph));
        size_t n = 0;
        HIP(hipGraphGetNodes(graph, nullptr, &n));
        require(n && (grids.empty() || n == grids.size()), "wrong graph length");
        hipGraphNode_t node{};
        size_t roots = 1;
        HIP(hipGraphGetRootNodes(graph, &node, &roots));
        for (size_t i = 0; i < n; ++i) {
            require(roots == 1 && node, "not a linear graph");
            hipKernelNodeParams a{};
            HIP(hipGraphKernelNodeGetParams(node, &a));
            require(a.func, "missing graph kernel");
            functions.push_back(a.func);
            if (!grids.empty()) {
                auto g = grids[i];
                require(a.gridDim.x == g.x && a.gridDim.y == g.y && a.gridDim.z == g.z && a.blockDim.x == 256 &&
                            a.blockDim.y == 1 && a.blockDim.z == 1,
                        "wrong kernel order or shape");
            }
            hipGraphNode_t next{};
            roots = 1;
            HIP(hipGraphNodeGetDependentNodes(node, &next, &roots));
            node = next;
        }
        require(!roots, "dangling successor");
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        HIP(hipGraphDestroy(graph));
    }
    Replay(const Replay &) = delete;
    ~Replay() { (void)hipGraphExecDestroy(exec); }
    void run() const {
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
    }
    double us() const {
        hipEvent_t a, b;
        HIP(hipEventCreate(&a));
        HIP(hipEventCreate(&b));
        for (int i = 0; i < 4; ++i)
            HIP(hipGraphLaunch(exec, stream));
        HIP(hipEventRecord(a, stream));
        for (int i = 0; i < 32; ++i)
            HIP(hipGraphLaunch(exec, stream));
        HIP(hipEventRecord(b, stream));
        HIP(hipEventSynchronize(b));
        float ms;
        HIP(hipEventElapsedTime(&ms, a, b));
        HIP(hipEventDestroy(a));
        HIP(hipEventDestroy(b));
        require(ms > 0 && std::isfinite(ms), "invalid timer");
        return ms * 1000. / 32;
    }
};

std::vector<dim3> grids(const Work &w, bool pair, Stage stage) {
    std::vector<dim3> result;
    const unsigned rows = pair ? 4 : 2;
    for (unsigned r = 0; r < 4; r += rows) {
        if (stage != back) {
            result.emplace_back(rows * w.h);
            result.emplace_back(rows * w.kv);
            if (pair)
                result.emplace_back(w.kv, 4, 2);
            else {
                result.emplace_back(2 * w.kv);
                result.emplace_back(2 * w.kv);
            }
            result.emplace_back(128, rows);
            result.emplace_back(rows);
        }
        if (stage != front) {
            result.emplace_back(chunks, w.kv, rows);
            result.emplace_back(rows * w.h);
        }
    }
    return result;
}
struct Captures {
    Replay idx, first, last, all, complete;
    Captures(Work &w, const Projection &wo, bool pair)
        : idx(w.stream, [&] { w.index(); }), first(
                                                 w.stream, [&] { w.chain(pair, front); }, grids(w, pair, front)),
          last(
              w.stream, [&] { w.chain(pair, back); }, grids(w, pair, back)),
          all(
              w.stream, [&] { w.chain(pair, full); }, grids(w, pair, full)),
          complete(w.stream, [&] {
              w.index();
              w.chain(pair, full);
              w.project(wo);
          }) {
        std::vector<void *> order;
        for (int s = 0; s < (pair ? 1 : 2); ++s) {
            auto f = first.functions.begin() + 6 * s, b = last.functions.begin() + 2 * s;
            order.insert(order.end(), f, f + (pair ? 5 : 6));
            order.insert(order.end(), b, b + 2);
        }
        require(order == all.functions, "full vs staged kernel identity");
        require(complete.functions.size() > idx.functions.size() + order.size() &&
                    std::equal(order.begin(), order.end(), complete.functions.begin() + idx.functions.size()),
                "projection graph lost a stage");
    }
};

void verify_front(Work &a, Work &b, Case c) {
    same("Q", a.q, b.q);
    same("K", a.k, b.k);
    same("idx Q", a.iq, b.iq);
    compare("at", a.at.read(), b.at.read());
    const auto k = a.k.read(), v = a.v.read();
    for (int s = 0; s < 2; ++s) {
        const int id = s ^ a.swap;
        auto &old = a.cache[id];
        auto &opt = b.cache[id];
        same("pool", old.pool, opt.pool);
        same("ring", old.ring, opt.ring);
        auto keys = old.keys.read(), vals = old.vals.read();
        compare("keys", keys, opt.keys.read());
        compare("values", vals, opt.vals.read());
        for (int i = 0; i < 2 * a.hk; ++i) {
            const int ix = c.pos[s] * a.hk + i, src = 2 * s * a.hk + i;
            require(keys[ix] == half_bits(k[src]) && vals[ix] == half_bits(v[src]), "incorrect KV destination");
        }
    }
    auto scores = a.score.read();
    compare("scores before reuse", scores, b.score.read());
    auto ids = a.ids.read(), counts = a.count.read();
    compare("ids", ids, b.ids.read());
    compare("count", counts, b.count.read());
    for (int r = 0; r < 4; ++r) {
        const int pos = c.pos[r / 2] + r % 2, complete = (pos + 1) / 4;
        const float *row = scores.data() + r * blocks;
        for (int i = 0; i < blocks; ++i)
            require(i < complete ? std::isfinite(row[i]) && row[i] >= 0 : row[i] == -INFINITY, "score mask");
        const auto gold = select_host(row, pos);
        require(counts[r] == int(gold.size()) && std::equal(gold.begin(), gold.end(), ids.begin() + r * cap),
                "host TopK disagreement");
        for (int i = counts[r]; i < cap; ++i)
            require(ids[r * cap + i] == -1, "TopK wrote padding");
        if (c.kind == ties)
            require(gold.front() == 0 && gold[2047] == 2047, "unstable ties");
        if (c.kind == evict)
            require(gold.front() == 4 * (complete - 512), "did not discard oldest block");
    }
}
void partials(Work &a, Work &b) {
    const int slots = 2 * a.h * chunks;
    auto gold = a.score.read();
    std::vector<float> expected(gold.size());
    for (int s = 0; s < 2; ++s) {
        auto start = gold.begin() + s * slots * (dim + 2);
        std::copy_n(start, slots * dim, expected.begin() + s * slots * dim);
        for (int i = 0; i < 2; ++i)
            std::copy_n(start + slots * (dim + i), slots, expected.begin() + slots * (2 * (dim + i) + s));
    }
    compare("split partials and maxima/sums", expected, b.score.read());
}
void time_pair(const char *label, const Replay &ref, const Replay &opt) {
    std::array<double, 7> delta{};
    for (int i = 0; i < 7; ++i) {
        double a = ref.us(), b = opt.us(), c = opt.us(), d = ref.us();
        delta[i] = (a + d - b - c) / 2;
        std::printf("%s round=%d ABBA_us=%.4f,%.4f,%.4f,%.4f\n", label, i, a, b, c, d);
    }
    std::sort(delta.begin(), delta.end());
    std::printf("%s paired_median_us=%.4f\n", label, delta[3]);
}
void exercise(int h, int kv, hipStream_t st, bool timing) {
    Projection wo(h * dim);
    for (int swap : {0, 1}) {
        Work a(h, kv, swap, st), b(h, kv, swap, st);
        HIP(hipDeviceSynchronize());
        Captures ref(a, wo, false), opt(b, wo, true);
        Replay pinned(st, [&] { a.upstream(); });
        require(ref.all.functions[0] == opt.all.functions[0] && ref.all.functions[1] == opt.all.functions[1],
                "rope kernel drift");
        for (int i : {2, 3, 4, 5})
            require(std::find(ref.all.functions.begin(), ref.all.functions.end(), opt.all.functions[i]) ==
                        ref.all.functions.end(),
                    "old kernel on pair path");
        int epoch = 0;
        for (Case c : cases) {
            std::printf("heads=%d/%d swap=%d pos=%d,%d kind=%d\n", h, kv, swap, c.pos[0], c.pos[1], int(c.kind));
            a.reset(c, epoch);
            b.reset(c, epoch);
            ref.idx.run();
            opt.idx.run();
            ref.first.run();
            opt.first.run();
            verify_front(a, b, c);
            a.ids.clear();
            a.count.clear();
            pinned.run();
            compare("pinned selection", a.ids.read(), b.ids.read());
            compare("pinned counts", a.count.read(), b.count.read());
            const auto pinned_result = a.att.read();
            a.att.clear();
            a.score.clear();
            b.score.clear();
            ref.last.run();
            opt.last.run();
            partials(a, b);
            same("staged attention", a.att, b.att);
            const auto expected = a.att.read();
            compare("pinned attention", pinned_result, expected);
            a.reset(c, epoch);
            b.reset(c, epoch);
            ref.complete.run();
            opt.complete.run();
            compare("old scratch reuse", expected, a.att.read());
            compare("pair scratch reuse", expected, b.att.read());
            compare("gated Q8_1", a.q8.read(), b.q8.read());
            same("projected output", a.ao, b.ao);
            const auto projected = a.ao.read();
            require(std::any_of(projected.begin(), projected.end(), [](float v) { return v != 0.f; }),
                    "zero projection");
            for (auto side : {&a, &b}) {
                side->ids.read();
                side->count.read();
                side->scratch.read();
                side->score.read();
                for (auto &cache : side->cache) {
                    cache.keys.read();
                    cache.vals.read();
                }
            }
            ++epoch;
        }
        std::printf("PASS heads=%d/%d swap=%d cases=%d nodes=16->7\n", h, kv, swap, epoch);
        if (timing && swap == 0) {
            time_pair("front", ref.first, opt.first);
            time_pair("back", ref.last, opt.last);
            time_pair("full", ref.all, opt.all);
            same("timed attention", a.att, b.att);
        }
    }
}
} // namespace
int main(int argc, char **argv) try {
    fixture_check();
    if (argc == 2 && std::string(argv[1]) == "--cpu")
        return 0;
    const bool timing = argc == 3 && std::string(argv[2]) == "--time";
    require((argc == 2 || timing) && std::strlen(argv[1]) == 1 && argv[1][0] >= '0' && argv[1][0] <= '2',
            "use pair --cpu or pair DEVICE [--time]");
    int device = argv[1][0] - '0';
    HIP(hipSetDevice(device));
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop, device));
    require(std::strncmp(prop.gcnArchName, "gfx1030", 7) == 0 && prop.warpSize == 32, "requires gfx1030 wave32");
    hipStream_t st;
    HIP(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    exercise(6, 1, st, timing);
    exercise(4, 2, st, timing);
    HIP(hipStreamDestroy(st));
    std::puts("PASS");
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
