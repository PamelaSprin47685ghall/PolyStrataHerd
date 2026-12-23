// Diagnostic only. replay --check DIR validates the three files on the host.
// replay --run DIR requires exclusive admission, gfx1030 and the original five-axis objects.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "rocm_tp3_r8_signal.hpp"
#ifdef TP3_PP_PAIRED
#include <openssl/sha.h>
#include <sstream>
#endif
#ifndef REPLAY_HOST_ONLY
#include "rocm_tp3_r8_launch.hpp"
#include <hip/hip_runtime.h>
#ifdef TP3_PP_PAIRED
#include "rocm_tp3_pp_exchange.hpp"
#include <unistd.h>
#endif
#endif

namespace {
using I = int32_t;
using U = uint32_t;
constexpr int K = 8, E = 256, L = 40, ranks = 3, passes = 2, calls = 2 * L;
constexpr int maxRows = 1024, tailRows = 991;
#ifndef REPLAY_HOST_ONLY
constexpr int W = 2048, H = 512;
constexpr U poison = 0xffe185a5u;
#endif
static_assert(sizeof(I) == 4 && sizeof(float) == 4 && std::endian::native == std::endian::little);
constexpr int remainder(int r) { return (r + 1) % 3; }
constexpr int experts(int r) { return (E + 2 - remainder(r)) / 3; }
constexpr int rows(int j) { return (j / L) % 2 == 0 ? maxRows : tailRows; }
static_assert(experts(0) == 85 && experts(1) == 85 && experts(2) == 86);
void demand(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
void read_exact(std::istream &in, I *dest, int n) {
    in.read(reinterpret_cast<char *>(dest), n * sizeof(I));
    demand(bool(in), "truncated PP record");
}
struct Record {
    std::vector<I> ids;
    std::array<I, E + 1> offsets{};
    int valid() const { return offsets[E]; }
    void check_sort(const I *tok, const I *place) const {
        std::vector<bool> used(ids.size());
        for (int e = 0; e < E; ++e)
            for (int j = offsets[e]; j < offsets[e + 1]; ++j) {
                int p = place[j];
                demand(p >= 0 && size_t(p) < ids.size() && ids[p] == e && !used[p] && tok[j] == p / K,
                       "sort mismatch");
                used[p] = true;
            }
        for (size_t p = 0; p < ids.size(); ++p)
            demand(used[p] == (ids[p] >= 0), "missing or extra slot");
    }
    void load(std::istream &in, int rank, int j) {
        I h[5];
        read_exact(in, h, 5);
        int n = rows(j), v = h[4];
        demand(h[0] == rank && h[1] == j / calls && h[2] == j % L && h[3] == n && v >= 0 && v <= n * K,
               "record header/order");
        ids.resize(n * K);
        read_exact(in, ids.data(), n * K);
        read_exact(in, offsets.data(), E + 1);
        demand(offsets[0] == 0 && valid() == v && std::is_sorted(offsets.begin(), offsets.end()),
               "invalid offsets");
        for (int e : ids)
            demand(e == -1 || (e >= 0 && e < E && e % 3 == remainder(rank)), "expert ownership");
        std::vector<I> pair(2 * v + 1);
        read_exact(in, pair.data(), 2 * v);
        check_sort(pair.data(), pair.data() + v);
    }
};
using Inputs = std::array<std::array<Record, calls * passes>, ranks>;
#ifdef TP3_PP_PAIRED
// Shape and sort order do not identify the two requests. Verify the very
// bytes parsed, not the name of a file that could be replaced after a check.
std::istringstream recorded(std::ifstream &file, int rank) {
    constexpr size_t sizes[] = {8700736, 8982872, 8611432};
    constexpr const char *sha[] = {
        "b0c1a3dca535c3156aa86ebc5afed0dbe97095d9473d74fa94df76cbaf2d205b",
        "19f7ac601a67cee3502d42959a0b7493dc3cac6299439a4c0f0a69c67a17f1d6",
        "231ea3ebd413ffa3ef059bfadb73552c8856016c05275d32938fe8510b2f5230"};
    std::string bytes(sizes[rank], '\0');
    file.read(bytes.data(), bytes.size());
    demand(file && file.peek() == std::char_traits<char>::eof() && file.eof() && !file.bad(),
           "recording size mismatch");
    unsigned char hash[SHA256_DIGEST_LENGTH];
    demand(SHA256(reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size(), hash), "SHA256 failed");
    constexpr char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof(hash); ++i)
        demand(sha[rank][2*i] == hex[hash[i] >> 4] && sha[rank][2*i+1] == hex[hash[i] & 15],
               "wrong paired PP recording");
    return std::istringstream(std::move(bytes));
}
#endif
void load_inputs(const std::string &base, Inputs &data) {
    for (int r = 0; r < ranks; ++r) {
        std::ifstream file(base + "/pp" + std::to_string(r) + ".bin", std::ios::binary);
        demand(bool(file), "cannot open pp{0,1,2}.bin");
#ifdef TP3_PP_PAIRED
        auto in = recorded(file, r);
#else
        auto &in = file;
#endif
        for (int req = 0; req < passes; ++req) {
            int count = 0, g = 0, h = 0;
            for (int j = req * calls; j < (req + 1) * calls; ++j) {
                auto &rec = data[r][j];
                rec.load(in, r, j);
                count += rec.valid();
                for (int e = 0; e < E; ++e) {
                    int c = rec.offsets[e + 1] - rec.offsets[e];
                    g += (c + 7) / 8;
                    h += (c + 3) / 4;
                }
            }
            std::printf("request=%d rank=%d experts=%d slots=%d G=%d H=%d\n", req, r, experts(r), count, g,
                        h);
        }
        demand(in.peek() == std::char_traits<char>::eof() && in.eof() && !in.bad(),
               "trailing PP record or input error");
    }
    for (int j = 0; j < calls * passes; ++j)
        for (int i = 0; i < rows(j); ++i) {
            bool seen[E] = {};
            for (int k = 0; k < K; ++k) {
                int owner = -1;
                for (int r = 0; r < ranks; ++r) {
                    int eid = data[r][j].ids[i * K + k];
                    if (eid >= 0) {
                        demand(owner < 0, "overlapping ranks");
                        owner = eid;
                    }
                }
                demand(owner >= 0 && !seen[owner], "missing slot or duplicate expert");
                seen[owner] = true;
            }
        }
    std::puts("INPUT_OK: 2 requests, 160 records/rank, 644800 unique placements/request");
}
#ifndef REPLAY_HOST_ONLY
namespace gm = herd::grouped_moe;
using Clock = std::chrono::steady_clock;
void ck(hipError_t err, int line) {
    if (err != hipSuccess)
        throw std::runtime_error(std::to_string(line) + ": " + hipGetErrorString(err));
}
#define HIP(x) ck((x), __LINE__)
constexpr size_t slot = 1597696, gu = 528384, codeBytes = 524288, red = 256;
constexpr int lanes = 65536;
bool cleanup_failed = false;
void clean(hipError_t rc) noexcept {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "cleanup failed: %s\n", hipGetErrorString(rc));
        cleanup_failed = true;
    }
}
struct RestoreDevice {
    int prev;
    RestoreDevice() { HIP(hipGetDevice(&prev)); }
    ~RestoreDevice() { clean(hipSetDevice(prev)); }
};
struct Buffer {
    unsigned char *base{};
    size_t bytes;
    explicit Buffer(size_t size) : bytes(size) {
        demand(size && size % 4 == 0, "bad buffer size");
        HIP(hipMalloc(&base, bytes + 2 * red));
        try {
            HIP(hipMemset(base, 0x5b, red));
            HIP(hipMemset(base + red + bytes, 0x5b, red));
        } catch (...) {
            clean(hipFree(base));
            throw;
        }
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() { clean(hipFree(base)); }
    template <class T> T *ptr() const { return reinterpret_cast<T *>(base + red); }
    void from(const void *src) const { HIP(hipMemcpy(base + red, src, bytes, hipMemcpyHostToDevice)); }
    void clear(hipStream_t st) const {
        HIP(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(base + red), poison, bytes / 4, st));
    }
    void verify() const {
        std::array<unsigned char, 2 * red> tmp;
        HIP(hipMemcpy(tmp.data(), base, red, hipMemcpyDeviceToHost));
        HIP(hipMemcpy(tmp.data() + red, base + red + bytes, red, hipMemcpyDeviceToHost));
        demand(std::all_of(tmp.begin(), tmp.end(), [](auto v) { return v == 0x5b; }), "guard overwrite");
    }
};
gm::ImmaU4ExpertLayer layout() {
    gm::ImmaU4ExpertLayer m{};
    m.n_embd = W;
    m.n_ff = H;
    m.n_expert = E;
    m.up_off = gm::imma_u4_align256(gm::imma_u4_bytes(W, H));
    m.down_off = 2 * m.up_off;
    m.gu_scales_off = gm::imma_u4_scales_off(W, H);
    m.gu_wsums_off = gm::imma_u4_wsums_off(W, H);
    m.d_scales_off = gm::imma_u4_scales_off(H, W);
    m.d_wsums_off = gm::imma_u4_wsums_off(H, W);
    m.slot_bytes = gm::imma_u4_align256(m.down_off + gm::imma_u4_bytes(H, W)) + 256;
    m.layer_mask = (1ull << L) - 1;
    demand(m.slot_bytes == slot && m.up_off == gu && m.gu_scales_off == codeBytes &&
               m.d_scales_off == codeBytes,
           "U4 metadata mismatch");
    return m;
}
// Variable packed bytes, fixed row sums: each adjacent nibble pair in storage
// represents two K terms whose signed sum is 2. Constant X makes each dot exact.
// Gate is >=31, so FP32 rounds 1+exp(-gate) to 1. DOWN scale encodes expert,
// layer and output column; every local scatter is independently checkable.
__global__ void make_weights(unsigned char *weights, int layer, int rem) {
    int local = int(blockIdx.y);
    int e = 3 * local + rem;
    auto *p = weights + slot * local + gu * blockIdx.z;
    int width = blockIdx.z == 2 ? H : W, out = blockIdx.z == 2 ? W : H;
    int tid = int(blockIdx.x) * 256 + int(threadIdx.x);
    U x = U(tid) + 0x19a6f2d5u * U(1 + e + 256 * layer) + 0x47d589adu * blockIdx.z;
    U v = 0;
    for (int i = 0; i < 4; i++) {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        U lo = 3 + x % 13u, hi = 18 - lo;
        v |= (lo | (hi << 4)) << (i * 8);
    }
    reinterpret_cast<U *>(p)[tid] = v;
    if (tid < out) {
        auto *sc = reinterpret_cast<float *>(p + codeBytes);
        sc[tid] = blockIdx.z == 2 ? tp3_signal::down_scale(e, layer, tid) : 0x1p-11f;
        reinterpret_cast<U *>(sc + out)[tid] = 9u * width;
    }
}
__global__ void fill_x(float *x, int n, int seed) {
    for (int i = int(blockIdx.x) * 256 + int(threadIdx.x); i < n * W; i += lanes)
        x[i] = float(127 * (1024 + ((i / W + seed) & 1023))) * 0x1p-12f;
}
__global__ void verify_dx(const float *dx, const I *ids, int n, int layer, int seed, U *errors) {
    int tid = int(blockIdx.x) * 256 + int(threadIdx.x);
    U bad = 0;
    for (int pos = tid; pos < n * K * W; pos += lanes) {
        int place = pos / W, token = place / K, e = ids[place];
        if (e < 0) {
            if (__float_as_uint(dx[pos]) != poison)
                bad |= 1;
            continue;
        }
        float x = float(127 * (1024 + ((token + seed) & 1023))) * 0x1p-12f;
        float hscale = (x * x) * (1.f / 127.f);
        float w = tp3_signal::down_scale(e, layer, pos % W);
        float reference = float(127 * H) * (w * hscale);
        if (__float_as_uint(reference) != __float_as_uint(dx[pos]))
            bad |= 2;
    }
    errors[tid] = bad;
}
struct Layer {
    Buffer weights, slots{sizeof(void *) * E};
    Layer(int rank, int l, hipStream_t st) : weights(experts(rank) * slot) {
        std::array<const void *, E> entries{};
        auto *w = weights.ptr<unsigned char>();
        entries.fill(w);
        for (int e = remainder(rank); e < E; e += 3)
            entries[e] = w + slot * (e / 3);
        slots.from(entries.data());
        make_weights<<<dim3(codeBytes / (4 * 256), experts(rank), 3), 256, 0, st>>>(w, l, remainder(rank));
        HIP(hipGetLastError());
    }
};
struct Call {
    int n;
    Buffer ids, x, dx, tab, plan{sizeof(tp3_r8::Plan)};
    explicit Call(int count)
        : n(count), ids(n * K * 4), x(n * W * 4), dx(n * K * W * 4), tab((E + 1 + 2 * n * K) * 4) {}
    void load(const Record &rec) const { ids.from(rec.ids.data()); }
    void init(int seed, hipStream_t st) const {
        fill_x<<<lanes / 256, 256, 0, st>>>(x.ptr<float>(), n, seed);
        HIP(hipGetLastError());
        dx.clear(st);
        tab.clear(st);
        plan.clear(st);
    }
    void check_sort(const Record &rec, int rank, bool sliced) const {
        std::vector<I> a(tab.bytes / 4), b(ids.bytes / 4);
        HIP(hipMemcpy(a.data(), tab.ptr<I>(), tab.bytes, hipMemcpyDeviceToHost));
        HIP(hipMemcpy(b.data(), ids.ptr<I>(), ids.bytes, hipMemcpyDeviceToHost));
        demand(rec.ids == b && std::equal(rec.offsets.begin(), rec.offsets.end(), a.begin()),
               "ids or offsets changed");
        const I *tok = a.data() + E + 1;
        const I *place = tok + n * K;
        rec.check_sort(tok, place); // Stable tie order is NOT required by shared-atomic counting sort.
        for (int i = rec.valid(); i < n * K; ++i)
            demand(U(tok[i]) == poison && U(place[i]) == poison, "tab tail modified");
        tp3_r8::Plan got{};
        HIP(hipMemcpy(&got, plan.ptr<tp3_r8::Plan>(), sizeof(got), hipMemcpyDeviceToHost));
        if (sliced)
            demand(tp3_r8::valid(got, a.data(), n, remainder(rank)), "invalid device slice plan");
        else
            demand(got.count == poison, "baseline changed slice count");
        for (U i = sliced ? got.count : 0; i < tp3_r8::capacity; ++i)
            demand(got.words[i] == poison, "slice tail modified");
        plan.verify();
    }
};
struct Work {
    Buffer hx, quant1, quant2;
    explicit Work(int n)
        : hx(n * K * H * 4), quant1(gm::imma_compact_x_bytes(W, n)),
          quant2(gm::imma_compact_x_bytes(H, n * K)) {}
};
struct Device {
    int rank;
    hipStream_t stream{};
    std::array<hipEvent_t, calls + 1> events{};
    gm::ImmaU4ExpertLayer meta = layout();
    std::array<std::unique_ptr<Layer>, L> weights;
    std::array<std::unique_ptr<Call>, calls> ops;
    Work work[2]{Work(maxRows), Work(tailRows)};
    Buffer errors{size_t(lanes) * calls * sizeof(U)};
    explicit Device(int r) : rank(r) {}
    void open(bool allocate_calls = true) {
        HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        for (size_t i = 0; i < (allocate_calls ? events.size() : 2u); ++i)
            HIP(hipEventCreate(&events[i]));
        for (int i = 0; i < L; ++i)
            weights[i] = std::make_unique<Layer>(rank, i, stream);
        if (allocate_calls)
            for (int j = 0; j < calls; ++j)
                ops[j] = std::make_unique<Call>(rows(j));
        HIP(hipStreamSynchronize(stream));
    }
    ~Device() {
        clean(hipSetDevice(rank));
        if (stream)
            clean(hipStreamSynchronize(stream));
        for (auto ev : events)
            if (ev)
                clean(hipEventDestroy(ev));
        if (stream)
            clean(hipStreamDestroy(stream));
    }
    static int seed(int req, int round, int j) { return tp3_signal::seed(req, round, j); }
    void prepare(int req, int round) const {
        HIP(hipSetDevice(rank));
        for (int j = 0; j < calls; ++j)
            ops[j]->init(seed(req, round, j), stream);
        HIP(hipStreamSynchronize(stream));
    }
    void project(const Call &op, int j, bool sliced) const {
        demand(j >= 0 && j < calls && op.n == rows(j), "R8 input shape");
        const auto &w = work[j / L];
        const auto &l = *weights[j % L];
        auto invoke = [&](auto fn, auto... extra) {
            return fn(meta, l.slots.ptr<const void *>(), op.ids.ptr<I>(), op.x.ptr<float>(),
                      w.hx.ptr<float>(), op.dx.ptr<float>(), w.quant1.ptr<U>(), w.quant1.bytes,
                      w.quant2.ptr<U>(), w.quant2.bytes, op.tab.ptr<I>(), op.tab.bytes / 4, op.n, K, 0.f,
                      stream, remainder(rank), 3, extra...);
        };
        if (sliced)
            demand(invoke(tp3_r8::launch, op.plan.ptr<tp3_r8::Plan>()), "slice launcher declined");
        else
            demand(invoke(gm::imma_u4_moe_prefill), "production launcher declined");
        HIP(hipGetLastError());
    }
    void geometry(const Call &op, int j, bool sliced) const {
        struct Capture {
            hipGraph_t graph{};
            ~Capture() {
                if (graph)
                    clean(hipGraphDestroy(graph));
            }
        } capture;
        auto &g = capture.graph;
        HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        try {
            project(op, j, sliced);
        } catch (...) {
            clean(hipStreamEndCapture(stream, &g));
            throw;
        }
        HIP(hipStreamEndCapture(stream, &g));
        const int grid_y = sliced ? tp3_r8::capacity : experts(rank);
        size_t nodes = 0;
        HIP(hipGraphGetNodes(g, nullptr, &nodes));
        demand(nodes == 5, "expected five production launches");
        size_t count = 1;
        hipGraphNode_t node{};
        HIP(hipGraphGetRootNodes(g, &node, &count));
        const int gx[] = {1, rows(j), 16, 8, 64};
        for (int i = 0; i < 5; ++i) {
            demand(count == 1 && node, "non-linear graph");
            hipKernelNodeParams p{};
            HIP(hipGraphKernelNodeGetParams(node, &p));
            demand(p.gridDim.x == U(gx[i]) && p.gridDim.y == U(i < 2 ? 1 : grid_y) &&
                       p.blockDim.x == U(i < 2 ? 256 : 128) && p.gridDim.z == 1 && p.blockDim.y == 1 &&
                       p.blockDim.z == 1,
                   "geometry mismatch");
            hipGraphNode_t next{};
            count = 1;
            HIP(hipGraphNodeGetDependentNodes(node, &next, &count));
            node = next;
        }
        demand(count == 0, "unexpected tail");
    }
    void check(int req, int round, const Inputs &inputs, bool sliced) const {
        HIP(hipSetDevice(rank));
        for (int j = 0; j < calls; ++j) {
            const auto &op = *ops[j];
            verify_dx<<<lanes / 256, 256, 0, stream>>>(op.dx.ptr<float>(), op.ids.ptr<I>(), op.n, j % L,
                                                       seed(req, round, j), errors.ptr<U>() + j * lanes);
            HIP(hipGetLastError());
        }
        HIP(hipStreamSynchronize(stream));
        std::vector<U> e(errors.bytes / 4);
        HIP(hipMemcpy(e.data(), errors.ptr<U>(), errors.bytes, hipMemcpyDeviceToHost));
        for (int j = 0; j < calls; ++j) {
            U mask = 0;
            for (int i = 0; i < lanes; ++i)
                mask |= e[j * lanes + i];
            if (mask)
                throw std::runtime_error("card=" + std::to_string(rank) + " call=" + std::to_string(j) +
                                         " output failure mask=" + std::to_string(mask));
            ops[j]->check_sort(inputs[rank][req * calls + j], rank, sliced);
        }
        check_storage();
        for (auto &o : ops) {
            o->ids.verify();
            o->tab.verify();
            o->x.verify();
            o->dx.verify();
        }
    }
    void check_storage() const {
        errors.verify();
        for (auto &w : work) {
            w.hx.verify();
            w.quant1.verify();
            w.quant2.verify();
        }
        for (auto &l : weights) {
            l->weights.verify();
            l->slots.verify();
        }
    }
};
using Trio = std::array<std::unique_ptr<Device>, ranks>;
void preflight() {
    for (const char *key : {"HERD_ROCM_MOE_PF_R8", "HERD_ROCM_MOE_PF_LOCAL_Q", "HERD_ROCM_MOE_PF_VEC_SX",
                            "HERD_ROCM_MOE_PF_COMPACT_GRID", "HERD_ROCM_MOE_PF_GU_FAST128"}) {
        const char *v = std::getenv(key);
        demand(v && !std::strcmp(v, "1"), "missing required PP option");
    }
    for (const char *key :
         {"HERD_ROCM_MOE_SORT_FAST", "HERD_ROCM_MOE_PF_FAST_EXP", "HERD_ROCM_MOE_PF_DOWN_FAST128",
          "HERD_ROCM_MOE_PF_DOWN_PREFETCH_WCUR", "HERD_ROCM_MOE_PF_LOCAL_Q_DB"})
        demand(!std::getenv(key), "unexpected PP option");
    int count = 0;
    HIP(hipGetDeviceCount(&count));
    demand(count == ranks, "requires three cards");
    for (int r = 0; r < ranks; ++r) {
        HIP(hipSetDevice(r));
        hipDeviceProp_t prop{};
        HIP(hipGetDeviceProperties(&prop, r));
        size_t freeB, allB;
        HIP(hipMemGetInfo(&freeB, &allB));
        demand(std::string(prop.gcnArchName, std::strcspn(prop.gcnArchName, ":")) == "gfx1030" &&
                   prop.warpSize == 32 && freeB >= (size_t(13) << 30),
               "require gfx1030 with 13 GiB available per device");
    }
}
#ifdef TP3_PP_PAIRED
#include "rocm_tp3_pp_replay.cuh"
#endif
void run(const Inputs &inputs) {
    RestoreDevice restore;
    preflight();
    Trio team;
    for (int r = 0; r < ranks; ++r) {
        HIP(hipSetDevice(r));
        team[r] = std::make_unique<Device>(r);
        team[r]->open();
        for (int j : {0, L})
            for (bool sliced : {false, true})
                team[r]->geometry(*team[r]->ops[j], j, sliced);
    }
    for (int req = 0; req < passes; ++req) {
        for (auto &c : team) {
            HIP(hipSetDevice(c->rank));
            for (int j = 0; j < calls; ++j)
                c->ops[j]->load(inputs[c->rank][req * calls + j]);
        }
        std::array<std::array<double, 7>, 2> samples{};
        // Same input seed and rank order within each pair. The first arm
        // alternates both across rounds and across the two requests.
        for (int pass = 0; pass < 20; ++pass) {
            const int t = pass / 2;
            const int arm = (req + t + pass) % 2;
            bool detail = t == 9; // Additional event-marked pass for attribution only.
            for (auto &c : team)
                c->prepare(req, t);
            const auto t0 = Clock::now();
            for (int j = 0; j < calls; ++j)
                for (int a = 0; a < ranks; ++a) {
                    auto &c = *team[(a + t) % 3];
                    HIP(hipSetDevice(c.rank));
                    if (detail || j % L == 0)
                        HIP(hipEventRecord(c.events[j], c.stream));
                    c.project(*c.ops[j], j, arm);
                }
            for (auto &c : team) {
                HIP(hipSetDevice(c->rank));
                HIP(hipEventRecord(c->events[calls], c->stream));
            }
            for (auto &c : team) {
                HIP(hipSetDevice(c->rank));
                HIP(hipStreamSynchronize(c->stream));
            }
            double wall = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            demand(std::isfinite(wall) && wall > 0, "invalid timer");
            std::printf("req=%d arm=%d phase=%s round=%d first=%d wall_ms=%.6f", req, arm,
                        detail  ? "profile"
                        : t < 2 ? "warm"
                                : "timed",
                        t, t % ranks, wall);
            std::array<std::array<float, calls>, ranks> segments{};
            for (auto &c : team) {
                HIP(hipSetDevice(c->rank));
                float ms[2];
                for (int k = 0; k < 2; ++k) {
                    HIP(hipEventElapsedTime(&ms[k], c->events[L * k], c->events[L * (k + 1)]));
                    demand(ms[k] > 0 && std::isfinite(ms[k]), "bad event");
                }
                std::printf(" card%d_ms=%.6f+%.6f", c->rank, double(ms[0]), double(ms[1]));
                if (detail)
                    for (int j = 0; j < calls; ++j) {
                        float &d = segments[c->rank][j];
                        HIP(hipEventElapsedTime(&d, c->events[j], c->events[j + 1]));
                        demand(d > 0 && std::isfinite(d), "bad layer event");
                    }
            }
            for (auto &c : team)
                c->check(req, t, inputs, arm);
            if (t >= 2 && !detail)
                samples[arm][t - 2] = wall;
            std::puts(" exact=1 guards=1 offsets=1 plan_checked=1");
            if (detail) {
                double sum = 0;
                for (int j = 0; j < calls; ++j) {
                    float peak = std::max({segments[0][j], segments[1][j], segments[2][j]});
                    std::printf(
                        "layer_profile req=%d arm=%d rows=%d layer=%d rank_ms=%.7f,%.7f,%.7f max_ms=%.7f\n",
                        req, arm, rows(j), j % L, double(segments[0][j]), double(segments[1][j]),
                        double(segments[2][j]), double(peak));
                    sum += peak;
                }
                std::printf("profile_only req=%d arm=%d sum_layer_max_ms=%.7f\n", req, arm, sum);
            }
            std::fflush(stdout);
        }
        std::array<double, 7> savings{};
        for (size_t t = 0; t < savings.size(); ++t)
            savings[t] = samples[0][t] - samples[1][t];
        std::sort(savings.begin(), savings.end());
        for (int arm = 0; arm < 2; ++arm) {
            auto &a = samples[arm];
            std::sort(a.begin(), a.end());
            std::printf("req=%d arm=%d samples=7 min_ms=%.6f median_ms=%.6f max_ms=%.6f\n", req, arm,
                        a.front(), a[3], a.back());
        }
        std::printf("req=%d paired_median_saved_ms=%.6f\n", req, savings[3]);
    }
}
#endif
} // namespace
int main(int argc, char **argv) {
    try {
#if defined(TP3_PP_PAIRED) && !defined(REPLAY_HOST_ONLY)
        demand(argc == 3, "usage: replay --check|--run|--pair DIR");
#else
        demand(argc == 3, "usage: replay --check|--run DIR");
#endif
        Inputs data;
        load_inputs(argv[2], data);
        if (!std::strcmp(argv[1], "--check"))
            return 0;
#ifndef REPLAY_HOST_ONLY
#ifdef TP3_PP_PAIRED
        if (!std::strcmp(argv[1], "--pair")) {
            paired::run_pairs(data);
            demand(!cleanup_failed, "paired cleanup failed");
            std::puts("PASS: paired PP MoE windows; recorded routes, synthetic weights and activations");
            return 0;
        }
#endif
        demand(!std::strcmp(argv[1], "--run"), "unexpected mode");
        run(data);
        demand(!cleanup_failed, "resource cleanup failed");
        std::puts("PASS: paired production/sliced R8 with synthetic weights and activations");
        return 0;
#else
        throw std::runtime_error("host-only checker needs --check");
#endif
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
