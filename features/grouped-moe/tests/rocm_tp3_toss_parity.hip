// Build with rocm_tp3_toss_build.py --build EXE. Only on an admitted,
// exclusive three-card machine: EXE --device [--time]. No product switches.
#include "rocm_tp3_toss_kernels.cuh"
#include "rocm_tp3_toss_fixture.hpp"
#include <rocm_tp3_toss_masks.inc>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

namespace tp3_toss {
namespace {
using namespace fixture;
using Clock = std::chrono::steady_clock;
constexpr int layers = 38;
constexpr int measured = TP3_TOSS_RECORDED ? 334 : 7;
#if TP3_TOSS_RECORDED
static_assert(sizeof(recorded_masks) == measured * layers * rows * cards);
#endif
constexpr const char *names[] = {"host-fused", "direct-immediate", "direct-overlap"};

void checked(hipError_t rc, const char *op) {
    if (rc != hipSuccess)
        throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(rc));
}
#define HIP(x) checked((x), #x)

template <class T> void upload(T *dst, const T &src) { HIP(hipMemcpy(dst, &src, sizeof(T), hipMemcpyHostToDevice)); }
template <class T> T read_guarded(const Guarded<T> *src) {
    Guarded<T> tmp;
    HIP(hipMemcpy(&tmp, src, sizeof(tmp), hipMemcpyDeviceToHost));
    tmp.check();
    return tmp.value;
}

struct HostBank {
    Guarded<uint4[rows * 256]> payload;
    Guarded<uint32_t[rows * 16]> flags;
};
struct Control {
    State state;
    Sample trace;
    uint32_t seq, done;
};
struct Graph {
    hipGraph_t graph{};
    hipGraphExec_t exec{};
};
struct Rank {
    hipStream_t stream{};
    hipEvent_t start{}, stop{};
    Frame *frames{};
    Guarded<Control> *ctrl{};
    Guarded<Inbox> *boxes[cards]{};
    Graph graph[2][3]; // diagnostic and uninstrumented

    Plan plan(int rank, int layer) const {
        auto &i = frames[layer].input.value;
        auto &o = frames[layer].output.value;
        Plan p{};
        p.rank = rank;
        p.moe = true;
        p.run_shared = rank != 2;
        p.fo = p.run_shared ? i.fo : nullptr;
        p.sg = p.run_shared ? i.sg : nullptr;
        p.ids = i.ids;
        p.d = i.d;
        p.w = i.weights;
        p.n_used = used;
        p.inject = i.injection;
        p.w_norm = i.norm;
        p.r_io = o.residual;
        p.gr_xn = o.xn;
        p.seg_u32 = o.codes;
        p.seg_su = o.sums;
        p.seg_sc = o.scales;
        p.eps = 1.e-6f;
        return p;
    }
};

void check_trace(const Sample &s, bool overlap, int rank, uint32_t seq) {
    uint64_t previous = 0;
    for (int j = 0; j < 4; ++j) {
        const int op = overlap ? j : std::array{0, 2, 1, 3}[j];
        uint64_t last = 0;
        for (int lane = 0; lane < 2; ++lane) {
            const auto begin = s.start[op][lane], end = s.stop[op][lane];
            const auto &p = s.probe[op][lane];
            require(begin && begin >= previous && end > begin && end != UINT64_MAX &&
                        p.first_ticks <= p.ticks && p.ticks <= end - begin && p.first_miss <= 3 &&
                        p.retries != UINT32_MAX && bool(p.first_miss) == bool(p.retries) &&
                        (p.retries || p.first_ticks == p.ticks), "invalid local phase order or probe");
            last = std::max(last, end);
            std::printf("trace rank=%d seq=%u overlap=%d op=%d lane=%d flag=%s begin=%llu end=%llu "
                        "first_miss=%u retries=%u first_ticks=%llu retry_ticks=%llu\n",
                        rank, seq, int(overlap), op, lane, op < 2 ? "ACK" : "READY",
                        (unsigned long long)begin, (unsigned long long)end, p.first_miss, p.retries,
                        (unsigned long long)p.first_ticks, (unsigned long long)(p.ticks - p.first_ticks));
        }
        previous = last;
    }
}

struct Session {
    int original = -1;
    Rank gpu[cards]{};
    bool owned[cards][cards]{};
    HostBank *host{}; // [source * 2 + bank]
    std::vector<std::pair<uintptr_t, size_t>> ranges;

    template <class T> void alloc(T *&dst, int rank, size_t count = 1, bool uncached = false) {
        const size_t bytes = sizeof(T) * count;
        if (uncached)
            HIP(hipExtMallocWithFlags(reinterpret_cast<void **>(&dst), bytes, hipDeviceMallocUncached));
        else
            HIP(hipMalloc(reinterpret_cast<void **>(&dst), bytes));
        hipPointerAttribute_t a{};
        HIP(hipPointerGetAttributes(&a, dst));
        hipDeviceptr_t base{};
        size_t span = 0;
        HIP(hipMemGetAddressRange(&base, &span, reinterpret_cast<hipDeviceptr_t>(dst)));
        const auto addr = reinterpret_cast<uintptr_t>(dst);
        require(dst && a.type == hipMemoryTypeDevice && !a.isManaged && a.device == rank && a.devicePointer == dst &&
                    addr == reinterpret_cast<uintptr_t>(base) && span >= bytes && addr % alignof(T) == 0,
                "invalid VRAM owner, capacity or alignment");
        for (auto [prev, size] : ranges)
            require(addr < prev ? prev - addr >= bytes : addr - prev >= size, "overlapping VRAM");
        ranges.emplace_back(addr, bytes);
        if (uncached)
            std::printf("rx owner=%d requested=%u attributes=%u bytes=%zu\n", rank, unsigned(hipDeviceMallocUncached),
                        a.allocationFlags, bytes);
    }
    void open(bool timing) {
        int n;
        HIP(hipGetDeviceCount(&n));
        require(n == cards, "requires exactly three visible devices");
        HIP(hipGetDevice(&original));
        for (int r = 0; r < cards; ++r) {
            HIP(hipSetDevice(r));
            hipDeviceProp_t prop{};
            HIP(hipGetDeviceProperties(&prop, r));
            int rate;
            HIP(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, r));
            require(std::string(prop.gcnArchName, std::strcspn(prop.gcnArchName, ":")) == "gfx1030" &&
                        prop.warpSize == 32 && prop.maxThreadsPerBlock >= 1024 && rate > 0,
                    "unexpected GPU");
            std::printf("rank=%d bus=%02x clock_kHz=%d\n", r, prop.pciBusID, rate);
            for (int d = 0; d < cards; ++d)
                if (r != d) {
                    int can, native;
                    HIP(hipDeviceCanAccessPeer(&can, r, d));
                    HIP(hipDeviceGetP2PAttribute(&native, hipDevP2PAttrNativeAtomicSupported, r, d));
                    require(can == 1, "incomplete P2P mesh");
                    const auto rc = hipDeviceEnablePeerAccess(d, 0);
                    if (rc == hipErrorPeerAccessAlreadyEnabled)
                        (void)hipGetLastError();
                    else {
                        HIP(rc);
                        owned[r][d] = true;
                    }
                    std::printf("edge=%d->%d native_atomic=%d owned=%d\n", r, d, native, int(owned[r][d]));
                }
        }
        HIP(hipHostMalloc(reinterpret_cast<void **>(&host), cards * 2 * sizeof(HostBank),
                          hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
        for (int r = 0; r < cards; ++r) {
            auto &g = gpu[r];
            HIP(hipSetDevice(r));
            HIP(hipStreamCreateWithFlags(&g.stream, hipStreamNonBlocking));
            HIP(hipEventCreate(&g.start));
            HIP(hipEventCreate(&g.stop));
            alloc(g.frames, r, timing ? layers : 1);
            alloc(g.ctrl, r);
            for (auto &b : g.boxes)
                alloc(b, r, 1, true);
        }
    }
    View view(int r) const {
        View v{};
        for (int peer = 0; peer < cards; ++peer) {
            v.in[peer] = &gpu[r].boxes[peer]->value;
            v.out[peer] = &gpu[peer].boxes[r]->value;
        }
        return v;
    }
    void capture(bool timed) {
        const int calls = timed ? layers : 1;
        require(valid_rows(rows, 2), "not a complete R4 pair");
        for (int r = 0; r < cards; ++r)
            for (int i = 0; i < calls; ++i)
                require(herd::grouped_moe::gr_row_buffers_valid(gpu[r].plan(r, i)), "invalid GR view");
        for (int r = 0; r < cards; ++r) {
            HIP(hipSetDevice(r));
            auto &g = gpu[r];
            auto &c = g.ctrl->value;
            HostBank *mapped{};
            HIP(hipHostGetDevicePointer(reinterpret_cast<void **>(&mapped), host, 0));
            uint4 *tx[cards][2];
            uint32_t *flags[cards][2];
            for (int src = 0; src < cards; ++src)
                for (int b = 0; b < 2; ++b) {
                    tx[src][b] = mapped[src * 2 + b].payload.value;
                    flags[src][b] = mapped[src * 2 + b].flags.value;
                }
            for (int arm = 0; arm < 3; ++arm) {
                auto &dest = g.graph[timed][arm];
                HIP(hipStreamBeginCapture(g.stream, hipStreamCaptureModeThreadLocal));
                try {
                    for (int i = 0; i < calls; ++i) {
                        auto p = g.plan(r, i);
                        if (!arm)
                            baseline(p, tx, flags, &c.seq, &c.done, g.stream);
                        else
                            enqueue(p, view(r), &c.state, arm == 2, g.stream, timed ? nullptr : &c.trace);
                    }
                } catch (...) {
                    (void)hipStreamEndCapture(g.stream, &dest.graph);
                    throw;
                }
                HIP(hipStreamEndCapture(g.stream, &dest.graph));
                size_t nodes = 0;
                HIP(hipGraphGetNodes(dest.graph, nullptr, &nodes));
                require(nodes == size_t(calls) * (arm ? 4 : 1), "wrong captured dispatch count");
                HIP(hipGraphInstantiate(&dest.exec, dest.graph, nullptr, nullptr, 0));
            }
        }
    }
    void reset() {
        std::memset(host, 0, 2 * cards * sizeof(HostBank));
        for (int i = 0; i < 2 * cards; ++i) {
            host[i].payload.initialize();
            host[i].flags.initialize();
        }
        Guarded<Inbox> zero{};
        std::memset(&zero.value, 0, sizeof(zero.value));
        zero.initialize();
        Guarded<Control> ctrl{};
        ctrl.initialize();
        for (int r = 0; r < cards; ++r) {
            HIP(hipSetDevice(r));
            for (auto b : gpu[r].boxes)
                upload(b, zero);
            upload(gpu[r].ctrl, ctrl);
        }
    }
    // Destroy no mapping or allocation until *all* streams, including the
    // two peers of a failed submission, have completed.
    bool close() noexcept {
        if (original < 0)
            return true;
        bool clean = true;
        auto report = [&](hipError_t rc) {
            if (rc == hipSuccess)
                return true;
            std::fprintf(stderr, "cleanup: %s\n", hipGetErrorString(rc));
            clean = false;
            return false;
        };
        for (int r = 0; r < cards; ++r)
            if (gpu[r].stream && report(hipSetDevice(r)))
                report(hipStreamSynchronize(gpu[r].stream));
        if (!clean) {
            report(hipSetDevice(original));
            return false;
        }
        for (int r = 0; r < cards; ++r)
            if (report(hipSetDevice(r))) {
                auto &g = gpu[r];
                for (auto &mode : g.graph)
                    for (auto &x : mode) {
                        if (x.exec)
                            report(hipGraphExecDestroy(x.exec));
                        if (x.graph)
                            report(hipGraphDestroy(x.graph));
                    }
                if (g.start)
                    report(hipEventDestroy(g.start));
                if (g.stop)
                    report(hipEventDestroy(g.stop));
                if (g.stream)
                    report(hipStreamDestroy(g.stream));
            }
        for (int r = 0; r < cards; ++r)
            if (report(hipSetDevice(r))) {
                auto &g = gpu[r];
                for (auto b : g.boxes)
                    if (b)
                        report(hipFree(b));
                if (g.frames)
                    report(hipFree(g.frames));
                if (g.ctrl)
                    report(hipFree(g.ctrl));
                for (int d = 0; d < cards; ++d)
                    if (owned[r][d])
                        report(hipDeviceDisablePeerAccess(d));
            }
        if (host)
            report(hipHostFree(host));
        report(hipSetDevice(original));
        return clean;
    }
};

struct Measurement {
    double wall{}, slow{};
};
Measurement replay(Session &s, int arm, bool timed, int first) {
    const auto start = Clock::now();
    for (int i = 0; i < cards; ++i) {
        const int r = (first + i) % cards;
        HIP(hipSetDevice(r));
        auto &g = s.gpu[r];
        HIP(hipEventRecord(g.start, g.stream));
        HIP(hipGraphLaunch(g.graph[timed][arm].exec, g.stream));
        HIP(hipEventRecord(g.stop, g.stream));
    }
    for (int r = 0; r < cards; ++r) {
        HIP(hipSetDevice(r));
        HIP(hipEventSynchronize(s.gpu[r].stop));
    }
    Measurement result{std::chrono::duration<double, std::milli>(Clock::now() - start).count(), 0};
    for (int r = 0; r < cards; ++r) {
        HIP(hipSetDevice(r));
        auto &g = s.gpu[r];
        float ms;
        HIP(hipEventElapsedTime(&ms, g.start, g.stop));
        require(std::isfinite(ms) && ms > 0, "bad event");
        result.slow = std::max(result.slow, double(ms));
    }
    return result;
}

// Snapshot the entire final receive image, including the older bank. Compare
// against the mapped sender bytes, not another instance of the direct path.
using Mail = std::array<std::array<std::array<uint4, rows * 256>, 2>, cards>;
void verify_mail(Session &s, int arm, uint32_t seq, int seed, Mail &image, bool recorded) {
    for (int r = 0; r < cards; ++r) {
        HIP(hipSetDevice(r));
        const auto ctrl = read_guarded(s.gpu[r].ctrl);
        if (!arm) {
            require(ctrl.seq == seq && !ctrl.done, "reference did not retire");
            for (int b = 0; b < 2; ++b) {
                auto &h = s.host[r * 2 + b];
                h.payload.check();
                h.flags.check();
                std::memcpy(image[r][b].data(), h.payload.value, sizeof(h.payload.value));
                for (int i = 0; i < rows * 16; ++i)
                    require(h.flags.value[i] == (i % 16 ? 0u : seq - (bank(seq) != b)),
                            "reference flag or sticky error");
            }
            // Only synthetic edge cases put the known half values in row 1.
            if (recorded) continue;
            auto *data = reinterpret_cast<const unsigned char *>(s.host[r * 2 + bank(seq)].payload.value);
            for (int i = 0; i < dim; ++i) {
                const auto want = expected(r, seed, i);
                require(!std::memcmp(data + (dim + i) * 2, &want, 2), "incorrect FP16 reference");
            }
        } else {
            for (auto e : ctrl.state.lane)
                require(e.done == seq && !e.error && !e.pushed && !e.consumed, "direct exchange did not retire");
            for (int src = 0; src < cards; ++src) {
                auto box = read_guarded(s.gpu[r].boxes[src]);
                for (int b = 0; b < 2; ++b) {
                    const uint32_t want = r == src ? 0u : seq - (bank(seq) != b);
                    for (int row = 0; row < rows; ++row)
                        require(box.ready[b][row].value == want && box.ack[b][row].value == want, "stale READY/ACK");
                    auto *bytes = image[src][b].data();
                    if (!r)
                        std::memcpy(bytes, box.data[b], sizeof(box.data[b]));
                    else
                        require(!std::memcmp(bytes, box.data[b], sizeof(box.data[b])), "different RX images");
                }
            }
        }
    }
}

void exercise(Session &s, bool timed) {
    s.capture(timed);
    const int calls = timed ? layers : 1;
    using Frames = std::vector<Frame>;
    std::array<Frames, cards> initial, actual;
    for (int r = 0; r < cards; ++r) {
        initial[r].resize(calls);
        actual[r].resize(calls);
    }
    std::array<std::array<Measurement, measured>, 3> samples{};
    // Separate diagnostic sequences test every generation across both banks.
    // Timed graphs carry 38 distinct post-projection frames with no trace writes.
    constexpr int warmups = 2;
    const int rounds = timed ? warmups + measured : 4;
    const bool recorded = timed && TP3_TOSS_RECORDED;
    std::printf("mode=%s routes=%s projections=synthetic calls=%d groups=%d\n",
                timed ? "timing" : "diagnostic", recorded ? "recorded" : "synthetic", calls,
                timed ? measured : rounds);
    std::array<Mail, 3> mail{};
    std::array<std::array<std::vector<Outputs>, cards>, 3> outputs;
    for (auto &arm : outputs)
        for (auto &rank : arm)
            rank.resize(timed ? calls : rounds);
    std::vector<Mail> history(timed ? 0 : rounds);
    // Keep diagnostic graph state alive for four consecutive generations
    // of one variant; switch variants only after both banks were reused.
    for (int round = 0; round < (timed ? rounds : 3); ++round) {
        if (!timed)
            s.reset();
        for (int j = 0; j < (timed ? 3 : rounds); ++j) {
            // Warmups use synthetic frames, never a discarded prefix of the
            // recorded sample. Reuse identical inputs across all three arms.
            const bool use_mask = recorded && round >= warmups;
            const int seed = timed ? (use_mask ? round - warmups : round) * calls : j;
            if (!timed || !j) {
                for (int r = 0; r < cards; ++r)
                    for (int i = 0; i < calls; ++i) {
#if TP3_TOSS_RECORDED
                        if (use_mask) {
                            const auto *mask = recorded_masks + (seed + i) * rows * cards;
                            prepare_masked(initial[r][i], r, seed + i, mask);
                            continue;
                        }
#endif
                        prepare(initial[r][i], r, seed + i);
                    }
            }
            // Save all three outputs before choosing the reference: rotating the
            // order must not privilege host-fused with a cold or warm position.
            const int arm = timed ? (round + j) % 3 : round;
            if (timed)
                s.reset();
            for (int r = 0; r < cards; ++r) {
                HIP(hipSetDevice(r));
                HIP(hipMemcpy(s.gpu[r].frames, initial[r].data(), calls * sizeof(Frame), hipMemcpyHostToDevice));
                if (!timed && arm) {
                    // No field may inherit a plausible value from the preceding generation.
                    Sample empty;
                    std::memset(&empty, 0xff, sizeof(empty));
                    upload(&s.gpu[r].ctrl->value.trace, empty);
                }
            }
            const auto m = replay(s, arm, timed, seed % cards);
            const uint32_t seq = timed ? layers : j + 1;
            if (timed && round >= warmups)
                samples[arm][round - warmups] = m;
            for (int r = 0; r < cards; ++r) {
                HIP(hipSetDevice(r));
                HIP(hipMemcpy(actual[r].data(), s.gpu[r].frames, calls * sizeof(Frame), hipMemcpyDeviceToHost));
                for (int i = 0; i < calls; ++i) {
                    const auto &f = actual[r][i];
                    require(!std::memcmp(&initial[r][i].input, &f.input, sizeof(f.input)), "input mutated");
                    verify(f, seed + i, use_mask);
                    outputs[arm][r][timed ? i : j] = f.output.value;
                }
                if (arm && !timed)
                    check_trace(read_guarded(s.gpu[r].ctrl).trace, arm == 2, r, seq);
            }
            verify_mail(s, arm, seq, seed + calls - 1, mail[arm], use_mask);
            if (!timed && arm)
                require(!std::memcmp(&history[j], &mail[arm], sizeof(Mail)), "wrong RX generation");
            if (!timed && !arm)
                history[j] = mail[0];
        }
        if (timed || round == 2)
            for (int arm = 1; arm < 3; ++arm) {
                require(!std::memcmp(&mail[0], &mail[arm], sizeof(Mail)), "wrong FP16 receive data");
                for (int r = 0; r < cards; ++r)
                    require(!std::memcmp(outputs[0][r].data(), outputs[arm][r].data(),
                                         outputs[0][r].size() * sizeof(Outputs)),
                            "different residual, xn, padding or CompactX");
            }
    }
    if (timed)
        for (int arm = 0; arm < 3; ++arm) {
            std::array<double, measured> wall{}, slow{};
            for (int i = 0; i < measured; ++i) {
                wall[i] = samples[arm][i].wall;
                slow[i] = samples[arm][i].slow;
                std::printf("arm=%s group=%d wall_ms=%.6f slow_event_ms=%.6f\n", names[arm], i + 1, wall[i], slow[i]);
            }
            auto median = [](auto &values) {
                std::sort(values.begin(), values.end());
                return (values[(measured - 1) / 2] + values[measured / 2]) * 0.5;
            };
            const double wall_sum = std::accumulate(wall.begin(), wall.end(), 0.0);
            const double slow_sum = std::accumulate(slow.begin(), slow.end(), 0.0);
            std::printf("arm=%s calls=%d groups=%d sum_wall_ms=%.6f mean_wall_ms=%.6f mean_slow_event_ms=%.6f "
                        "median_wall_ms=%.6f median_slow_event_ms=%.6f\n", names[arm], calls, measured,
                        wall_sum, wall_sum / measured, slow_sum / measured, median(wall), median(slow));
        }
}

void check_rejected(const Rank &g, const Frame &input) {
    Frame actual;
    HIP(hipMemcpy(&actual, g.frames, sizeof(Frame), hipMemcpyDeviceToHost));
    require(!std::memcmp(&actual, &input, sizeof(Frame)), "consumed a rejected row");
}

void check_empty(const Inbox &box) {
    const Inbox zero{};
    require(!std::memcmp(box.data, zero.data, sizeof(box.data)), "published a rejected row");
    for (int b = 0; b < 2; ++b)
        for (int row = 0; row < rows; ++row)
            require(!box.ready[b][row].value && !box.ack[b][row].value, "acknowledged rejected row");
}

// Every sender sees a future first ACK from its clockwise neighbour. If
// only one lane fails, row 1 may publish, but the next node must reject
// both lanes before either can update a residual or publish another row.
void reject_future(Session &s, int failed_lanes) {
    s.reset();
    std::vector<Frame> input(cards);
    for (int r = 0; r < cards; ++r) {
        HIP(hipSetDevice(r));
        prepare(input[r], r, 97);
        upload(s.gpu[r].frames, input[r]);
        for (int lane = 0; lane < failed_lanes; ++lane)
            upload(&s.view(r).in[(r + 1) % cards]->ack[0][lane].value, 1u);
    }
    for (int rep = 0; rep < 2; ++rep) {
        replay(s, 2, false, rep);
        for (int r = 0; r < cards; ++r) {
            HIP(hipSetDevice(r));
            const auto state = read_guarded(s.gpu[r].ctrl).state;
            for (int lane = 0; lane < 2; ++lane) {
                const auto &e = state.lane[lane];
                const bool blocked = lane >= failed_lanes;
                require(e.error == (blocked ? 32u : 2u) && !e.done && !e.consumed && e.pushed == unsigned(blocked),
                        "future ACK accepted, sibling not stopped or sticky lost");
            }
            check_rejected(s.gpu[r], input[r]);
            for (int src = 0; src < cards; ++src) {
                auto box = read_guarded(s.gpu[r].boxes[src]);
                if (!rep && src == (r + 1) % cards)
                    for (int lane = 0; lane < failed_lanes; ++lane) {
                        require(box.ack[0][lane].value == 1, "unexpected ACK write");
                        box.ack[0][lane].value = 0;
                        upload(&s.view(r).in[src]->ack[0][lane].value, 0u);
                    }
                if (failed_lanes == 1) {
                    auto *row = reinterpret_cast<const unsigned char *>(box.data[0][1]);
                    for (int col = 0; col < dim; ++col) {
                        const auto want = expected(src, 97, col);
                        require(!std::memcmp(row + 2 * col, &want, 2), "unaffected row was not published");
                    }
                    require(box.ready[0][1].value == unsigned(r != src), "missing sibling READY");
                    std::memset(box.data[0][1], 0, sizeof(box.data[0][1]));
                    box.ready[0][1].value = 0;
                }
                check_empty(box);
            }
        }
    }
}
// Start an independent session at generation 3 with both acknowledgements
// for generation 1 missing. Nothing can publish, even if a stale payload
// looks plausible. Use a short deadline only for this negative control.
void reject_timeout(Session &s) {
    s.reset();
    std::vector<Frame> input(cards);
    State initial{};
    for (int l = 0; l < 2; ++l) {
        initial.lane[l].done = 2;
        initial.retired[3][l].seq = 2;
    }
    constexpr uint64_t ticks = 100000;
    for (int r = 0; r < cards; ++r) {
        HIP(hipSetDevice(r));
        auto &g = s.gpu[r];
        prepare(input[r], r, 41);
        upload(g.frames, input[r]);
        upload(&g.ctrl->value.state, initial);
    }
    for (int r = 0; r < cards; ++r) {
        HIP(hipSetDevice(r));
        auto &g = s.gpu[r];
        auto &c = g.ctrl->value;
        enqueue(g.plan(r, 0), s.view(r), &c.state, true, g.stream, &c.trace, ticks);
    }
    for (int r = 0; r < cards; ++r) {
        HIP(hipSetDevice(r));
        HIP(hipStreamSynchronize(s.gpu[r].stream));
    }
    for (int r = 0; r < cards; ++r) {
        HIP(hipSetDevice(r));
        const auto &g = s.gpu[r];
        const auto c = read_guarded(g.ctrl);
        for (int l = 0; l < 2; ++l) {
            const auto &e = c.state.lane[l];
            const auto &p = c.trace.probe[0][l];
            require(e.error == 5 && e.done == 2 && !e.pushed && !e.consumed &&
                        p.first_miss == 3 && p.ticks >= ticks, "stale ACKs permitted bank reuse");
        }
        check_rejected(g, input[r]);
        for (const auto *b : g.boxes) check_empty(read_guarded(b));
    }
}
} // namespace
} // namespace tp3_toss

int main(int argc, char **argv) {
    using namespace tp3_toss;
    if ((argc != 2 && argc != 3) || std::strcmp(argv[1], "--device") || (argc == 3 && std::strcmp(argv[2], "--time"))) {
        std::fprintf(stderr, "usage: %s --device [--time]\n", argv[0]);
        return 2;
    }
    Session session;
    try {
        session.open(argc == 3);
        exercise(session, false);
        reject_future(session, 2);
        reject_future(session, 1);
        reject_timeout(session);
        if (argc == 3)
            exercise(session, true);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        session.close();
        return 1;
    }
    if (!session.close())
        return 1;
    std::puts("PASS: three ranks, four R4 generations, immediate/overlap, future ACK, timeout and sticky replay");
}
