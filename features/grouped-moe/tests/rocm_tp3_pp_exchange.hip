// Paired prefill MoE replay only. The production runtime owns the fused
// reference, never the experimental split transports.
#include "rocm_tp3_pp_exchange.hpp"
#include <musa_sym_tp3.hpp>
#include "rocm_tp3_toss_wait.cuh"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

namespace tp3_pp {
namespace {
namespace gm = herd::grouped_moe;
using tp3_toss::Line;
using tp3_toss::Probe;
using tp3_toss::Step;
using tp3_toss::bank;
using tp3_toss::prior;
using Tickets = tp3_toss::Ring<stripes>;

constexpr int cards = 3, threads = 256;
constexpr uint64_t deadline = 500000000ULL;
constexpr float eps = 1.e-6f;

// Pack the six directed edges. The local image never leaves VRAM.
constexpr int edge(int dst, int src) { return dst * (cards - 1) + src - (src > dst); }

struct Flags {
    Line ready[2][2][stripes], ack[2][2][stripes];
};

// box[dst][src] has one writer, src, for both its data and the ACK of
// the reverse direction. Both requests can be live in the same generation.
struct Box {
    Flags flags;
    unsigned char head[256];
    uint4 data[2][2][max_rows * threads];
    unsigned char tail[256];
};
struct View {
    Box *mine, *in_a, *in_b, *out_a, *out_b;
};
struct Mark {
    uint64_t start, stop;
    Probe probe;
};
struct Control {
    Tickets state;
    Mark marks[max_pairs][4][stripes];
    Projection projections[max_pairs][2];
};

// These fragments come from the pinned PP implementation, not the R4
// helper. fo has already been gated, and PP uses one scale for 8192 values.
#include <rocm_tp3_pp_math.inc>

__device__ __forceinline__ void send_rows(Frame f, int row_beg, int row_end,
                                          uint4 *loc_my, uint4 *dst_pa, uint4 *dst_pb) {
    using gm::sym_tp3_pack_f4x2_to_h8;
    const int tid = threadIdx.x;
    constexpr int n_used = 8;
    const auto *fo4 = reinterpret_cast<const float4 *>(f.fo);
    const auto *d4 = reinterpret_cast<const float4 *>(f.dx);
    const auto *ids = f.ids;
    const auto *wts = f.weights;
#include <rocm_tp3_pp_send.inc>
}

__device__ __forceinline__ void receive_rows(Frame f, int row_beg, int row_end,
                                             const uint4 *loc_my, const uint4 *src_a, const uint4 *src_b) {
    using gm::sym_tp3_ld_vol_u4;
    using gm::sym_tp3_unpack_h8_to_f4x2;
    using gm::sym_tp3_sum3_f4_exact;
    using gm::sym_tp3_order3_f4;
    const int tid = threadIdx.x, rank = f.rank;
    if (f.layer == 0 || f.layer == 39) {
        // Boundaries write only fo. No GR update, not even a second gate.
        auto *out = reinterpret_cast<float4 *>(f.fo);
        for (int row = row_beg; row < row_end; ++row) {
            const int i = row * threads + tid;
            float4 m0, m1, a0, a1, b0, b1;
            sym_tp3_unpack_h8_to_f4x2(loc_my[i], m0, m1);
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_a + i), a0, a1);
            sym_tp3_unpack_h8_to_f4x2(sym_tp3_ld_vol_u4(src_b + i), b0, b1);
            out[2 * i] = gm::gr_ordered_sum(rank, m0, a0, b0);
            out[2 * i + 1] = gm::gr_ordered_sum(rank, m1, a1, b1);
        }
        return;
    }
    __shared__ float s_tot[2048], s_a[256], s_inv, s_gw[4], s_qmax[8];
    __shared__ uint32_t s_qsum[8];
    constexpr bool SHFL_RMS = false, QUANT_XN = true;
    const auto *prev_inject = f.inject, *w_norm = f.norm;
    auto *r_io = f.residual, *gr_xn = f.xn, *x_scales = f.scales;
    auto *x_u32_out = f.codes, *x_sums = f.sums;
#include <rocm_tp3_pp_reduce.inc>
}

template<bool Push, bool Trace>
__global__ void __launch_bounds__(threads) exchange(Frame f, View view, Control *ctrl, int stage,
                                                    Step op, int request, int trace) {
    const int lane = blockIdx.x;
    __shared__ uint32_t ticket;
    if (threadIdx.x == 0) {
        const uint64_t start = Trace ? wall_clock64() : 0;
        auto &state = ctrl->state;
        uint32_t seq = state.begin(stage, lane, op);
        if (seq) {
            const auto select = [=](Box *box) -> Line& {
                auto &flags = box->flags;
                return Push ? flags.ack[bank(seq)][request][lane] : flags.ready[bank(seq)][request][lane];
            };
            Probe probe{};
            const auto error = tp3_toss::detail::await_pair<Trace>(select(view.in_a), select(view.in_b),
                                                                   Push ? prior(seq) : seq, deadline, probe);
            if constexpr (Trace) ctrl->marks[trace][stage][lane] = {start, 0, probe};
            if (error) {
                state.retire(stage, lane, op, seq, error);
                seq = 0;
            }
        }
        ticket = seq;
    }
    __syncthreads();
    const auto seq = ticket;
    if (!seq) return;
    const int b = bank(seq), lo = begin_row(lane), hi = end_row(lane, f.rows);
    uint4 *mine = view.mine->data[b][request];
    if constexpr (Push) {
        send_rows(f, lo, hi, mine, view.out_a->data[b][request], view.out_b->data[b][request]);
        __threadfence_system(); // drain every writer, not only the flag writer
    } else {
        receive_rows(f, lo, hi, mine, view.in_a->data[b][request], view.in_b->data[b][request]);
    }
    // All reads must finish before the reverse ACK can permit reuse.
    __syncthreads();
    if (!threadIdx.x) {
        auto publish = [=](Box *box) {
            auto &flags = box->flags;
            auto &line = Push ? flags.ready[b][request][lane] : flags.ack[b][request][lane];
            gm::sym_tp3_store_flag_rel(&line.value, seq);
        };
        publish(view.out_a);
        publish(view.out_b);
        ctrl->state.retire(stage, lane, op, seq, 0);
        if constexpr (Trace) ctrl->marks[trace][stage][lane].stop = wall_clock64();
    }
}

void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
void check_hip(hipError_t rc) {
    if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}

void check_config() {
    require(gm::sym_tp3_prefill_max_rows() == max_rows && gm::sym_tp3_pf_moe_ar_gr_norm_enabled() &&
            gm::sym_tp3_gr_norm_quant_xn_enabled() && !gm::sym_tp3_p2p_enabled_by_env() &&
            !gm::sym_tp3_ar_fmt_moe_mode() && !gm::sym_tp3_is_ready(), "wrong PP reference configuration");
}

void reference(const Frame &f, hipStream_t stream) {
    const bool boundary = f.layer == 0 || f.layer == 39;
    const bool sent = boundary
        ? gm::sym_tp3_moe_sum_allreduce_f32(f.rank, f.dx, f.ids, f.weights, f.fo, 2048, 8, f.rows, stream, f.layer)
        : gm::sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm(f.rank, f.residual, f.fo, f.dx, f.ids, f.weights,
              8, f.inject, f.norm, f.xn, f.rows, 2048, 4, eps, stream, f.codes, f.scales, f.sums, f.layer);
    require(sent, "production PP exchange rejected");
}

// Read pointers from a non-executed capture of the actual production
// kernel. Its sequence spans all windows, including every oracle pass.
struct ReferenceState {
    uint32_t *seq{}, *done{}, *flags[2]{};
    bool observed[2][2]{};
    uint32_t submitted{};

    void bind(const Frame &f, hipStream_t stream) {
        const bool boundary = f.layer == 0 || f.layer == 39;
        auto &known = observed[f.rows != max_rows][boundary];
        if (known) return;
        struct Capture {
            hipGraph_t graph{};
            ~Capture() { if (graph) (void)hipGraphDestroy(graph); }
        } cap;
        check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        try {
            reference(f, stream);
        } catch (...) {
            (void)hipStreamEndCapture(stream, &cap.graph);
            throw;
        }
        check_hip(hipStreamEndCapture(stream, &cap.graph));
        size_t count = 0;
        check_hip(hipGraphGetNodes(cap.graph, nullptr, &count));
        require(count == 1, "reference is not fused");
        hipGraphNode_t node{};
        check_hip(hipGraphGetNodes(cap.graph, &node, &count));
        hipKernelNodeParams p{};
        check_hip(hipGraphKernelNodeGetParams(node, &p));
        require(p.gridDim.x == stripes && p.gridDim.y == 1 && p.gridDim.z == 1 && p.blockDim.x == threads &&
                p.blockDim.y == 1 && p.blockDim.z == 1, "unexpected production PP launch");
        // Through rows/n_vec8 both signatures have isolated i32s followed
        // by aligned pointers. Do not stride past rows: GR packs eps at +4.
        static_assert(sizeof(void *) == 8);
        const int base = boundary ? 15 : 23;
        auto arg = [&](int k) -> const void * {
            if (p.kernelParams) {
                require(p.kernelParams[k], "missing PP argument");
                return p.kernelParams[k];
            }
            const size_t size = (k == 0 || k == base + 2) ? sizeof(int) : sizeof(void *);
            require(p.extra && p.extra[0] == HIP_LAUNCH_PARAM_BUFFER_POINTER && p.extra[1] &&
                    p.extra[2] == HIP_LAUNCH_PARAM_BUFFER_SIZE && p.extra[3] &&
                    8 * size_t(k) + size <= *static_cast<size_t *>(p.extra[3]), "unrecognized PP capture ABI");
            return static_cast<const char *>(p.extra[1]) + 8 * k;
        };
        int rank, extent;
        std::memcpy(&rank, arg(0), sizeof(rank));
        std::memcpy(&extent, arg(base + 2), sizeof(extent));
        require(rank == f.rank && extent == (boundary ? f.rows * threads : f.rows),
                "reference rank or extent mismatch");
        auto bind = [&](uint32_t *&target, int index) {
            uint32_t *ptr{};
            std::memcpy(&ptr, arg(index), sizeof(ptr));
            require(ptr && (!target || target == ptr), "reference switched counter domains");
            target = ptr;
        };
        bind(seq, base);
        bind(done, base + 1);
        bind(flags[0], base - 6);
        bind(flags[1], base - 5);
        require(seq != done && flags[0] != flags[1], "reference counters overlap");
        known = true;
    }

    void verify() const {
        uint32_t n, pending;
        check_hip(hipMemcpy(&n, seq, sizeof(n), hipMemcpyDeviceToHost));
        check_hip(hipMemcpy(&pending, done, sizeof(pending), hipMemcpyDeviceToHost));
        require(n == submitted && !(n & 1u) && !pending, "reference did not complete");
        for (int b = 0; b < 2; ++b) {
            uint32_t words[stripes * gm::kSymTp3FlagStride];
            check_hip(hipMemcpy(words, flags[b], sizeof(words), hipMemcpyDefault));
            for (size_t i = 0; i < std::size(words); ++i)
                require(words[i] == (n && i % gm::kSymTp3FlagStride == 0 ? n - 1 + b : 0u), "reference flag mismatch");
        }
    }
};

void verify_control(const Control &c, int arm, int rank, int pairs, int traces, int first, int round) {
    for (const auto &lane : c.state.lane)
        require(!lane.error && lane.done == unsigned(pairs) && !lane.pushed && !lane.consumed,
                "PP peer timeout, wrong epoch or unfinished pair");
    for (const auto &stage : c.state.retired)
        for (const auto &r : stage) require(r.seq == unsigned(pairs) && !r.error, "missing PP receipt");
    uint64_t previous = 0;
    for (int pair = 0; pair < traces; ++pair) {
        for (int stage = 0; stage < 4; ++stage) {
            const auto op = command(arm, stage);
            uint64_t last = 0;
            uint64_t earliest = UINT64_MAX;
            for (int lane = 0; lane < stripes; ++lane) {
                const auto &m = c.marks[pair][stage][lane];
                const auto &p = m.probe;
                require(m.start && m.start >= previous && m.stop > m.start && m.stop != UINT64_MAX &&
                        valid_poll(m.stop - m.start, p.ticks, p.first_ticks, p.first_miss, p.retries),
                        "missing or unordered PP diagnostic");
                earliest = std::min(earliest, m.start);
                last = std::max(last, m.stop);
                std::printf("pp_probe block=%d layer=%d round=%d rank=%d arm=%d pair=%d stage=%d req=%d lane=%d flag=%s start=%llu stop=%llu "
                            "first_miss=%u retries=%u first_ticks=%llu retry_ticks=%llu\n",
                            first / 40, first % 40 + pair, round, rank, arm, pair, stage, op.request, lane,
                            op.push ? "ACK" : "READY",
                            (unsigned long long)m.start, (unsigned long long)m.stop, p.first_miss, p.retries,
                            (unsigned long long)p.first_ticks, (unsigned long long)(p.ticks - p.first_ticks));
            }
            const int request = stage == 0 ? 0 : 1;
            const bool projected = stage == projection_stage(arm, request);
            require(projected == op.push && (!projected || request == op.request), "wrong PP dispatch order");
            if (projected) {
                const auto &p = c.projections[pair][request];
                require(in_window(p, rank, first + pair, round, arm, request, previous, earliest),
                        "missing, stale or reordered PP projection");
                std::printf("pp_project block=%d layer=%d round=%d rank=%d arm=%d pair=%d req=%d start=%llu stop=%llu\n",
                            first / 40, first % 40 + pair, round, rank, arm, pair, request,
                            (unsigned long long)p.start.tick, (unsigned long long)p.stop.tick);
            }
            previous = last;
        }
    }
}

void verify_box(const Box *box, bool local, bool host, int n, int pairs) {
    auto fetch = [host](void *out, const void *src, size_t bytes) {
        if (host) std::memcpy(out, src, bytes);
        else check_hip(hipMemcpy(out, src, bytes, hipMemcpyDeviceToHost));
    };
    Flags flags;
    fetch(&flags, &box->flags, sizeof(flags));
    for (int b = 0; b < 2; ++b) {
        const unsigned expected = local ? 0u : unsigned(pairs) - (bank(pairs) != b);
        for (int q = 0; q < 2; ++q) {
            for (int i = 0; i < stripes; ++i)
                require(flags.ready[b][q][i].value == expected && flags.ack[b][q][i].value == expected,
                        "stale PP ACK or READY");
        }
    }
    auto guard = [&](const void *ptr, size_t bytes) {
        std::array<unsigned char, 256> g;
        fetch(g.data(), ptr, bytes);
        require(std::all_of(g.begin(), g.begin() + bytes, [](auto v) { return v == 0xa5; }), "PP guard changed");
    };
    guard(box->head, sizeof(box->head));
    guard(box->tail, sizeof(box->tail));
    if (n != max_rows) {
        const size_t bytes = size_t(max_rows - n) * threads * sizeof(uint4);
        std::vector<unsigned char> tail(bytes);
        for (const auto &b : box->data) for (const auto &q : b) {
            fetch(tail.data(), q + n * threads, bytes);
            require(std::all_of(tail.begin(), tail.end(), [](auto v) { return v == 0xa5; }), "PP row overrun");
        }
    }
}
} // namespace

struct Mailboxes::Impl {
    int original = -1;
    bool owned[cards][cards]{}, runtime{};
    Box *device[cards][cards]{}; // [dst][src], including one local image per rank
    Box *host{};
    View views[2][cards]{};
    Control *control[cards]{};
    ReferenceState ref[cards]{};
    int active = -1, submitted[cards]{}, rows = 0;
    hipStream_t streams[cards]{};
    bool verified = true;

    void open() {
        check_config();
        check_hip(hipGetDevice(&original));
        require(gm::sym_tp3_init_runtime(), "cannot initialize PP reference");
        runtime = true;
        require(!gm::sym_tp3_p2p_active(), "expected coherent-host reference");
        check_hip(hipHostMalloc(reinterpret_cast<void **>(&host), cards * (cards - 1) * sizeof(Box),
                                hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
        for (int r = 0; r < cards; ++r) {
            check_hip(hipSetDevice(r));
            int rate;
            check_hip(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, r));
            require(rate == 100000, "unexpected wall clock rate");
            check_hip(hipMalloc(&control[r], sizeof(Control)));
            for (int src = 0; src < cards; ++src) {
                auto &box = device[r][src];
                if (r != src) {
                    int can;
                    check_hip(hipDeviceCanAccessPeer(&can, r, src));
                    require(can == 1, "incomplete PP peer mesh");
                    const auto rc = hipDeviceEnablePeerAccess(src, 0);
                    if (rc == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
                    else {
                        check_hip(rc);
                        owned[r][src] = true;
                    }
                    check_hip(hipExtMallocWithFlags(reinterpret_cast<void **>(&box), sizeof(Box), hipDeviceMallocUncached));
                } else check_hip(hipMalloc(&box, sizeof(Box)));
                hipPointerAttribute_t attr{};
                check_hip(hipPointerGetAttributes(&attr, box));
                hipDeviceptr_t base{};
                size_t bytes;
                check_hip(hipMemGetAddressRange(&base, &bytes, reinterpret_cast<hipDeviceptr_t>(box)));
                require(attr.type == hipMemoryTypeDevice && !attr.isManaged && attr.device == r &&
                        attr.devicePointer == box && uintptr_t(box) == uintptr_t(base) && bytes >= sizeof(Box) &&
                        uintptr_t(box) % alignof(Box) == 0, "bad PP VRAM ownership or extent");
                std::printf("pp_rx dst=%d src=%d owned=%d flags=%u bytes=%zu\n", r, src, int(owned[r][src]),
                            attr.allocationFlags, sizeof(Box));
            }
        }
        for (int r = 0; r < cards; ++r) {
            check_hip(hipSetDevice(r));
            const int a = (r + 1) % cards, b = (r + 2) % cards;
            Box *mapped{};
            check_hip(hipHostGetDevicePointer(reinterpret_cast<void **>(&mapped), host, 0));
            views[0][r] = {device[r][r], mapped + edge(r, a), mapped + edge(r, b),
                           mapped + edge(a, r), mapped + edge(b, r)};
            views[1][r] = {device[r][r], device[r][a], device[r][b], device[a][r], device[b][r]};
        }
        check_hip(hipSetDevice(original));
    }

    ~Impl() { if (original >= 0) close(); }
    bool close() noexcept {
        if (original < 0) return true;
        bool ok = true;
        auto release = [&](hipError_t status) { if (status != hipSuccess) ok = false; return status == hipSuccess; };
        for (int r = 0; r < cards; ++r)
            if (streams[r] && release(hipSetDevice(r))) release(hipStreamSynchronize(streams[r]));
        if (ok) {
            for (int r = 0; r < cards; ++r) if (release(hipSetDevice(r))) {
                for (auto *box : device[r]) if (box) release(hipFree(box));
                if (control[r]) release(hipFree(control[r]));
                for (int d = 0; d < cards; ++d) if (owned[r][d]) release(hipDeviceDisablePeerAccess(d));
            }
            if (host) release(hipHostFree(host));
            if (runtime) gm::sym_tp3_cleanup_all();
        }
        release(hipSetDevice(original));
        original = -1;
        return ok;
    }
};

Mailboxes::Mailboxes() : impl(std::make_unique<Impl>()) { impl->open(); }
Mailboxes::~Mailboxes() = default;
void Mailboxes::close() { require(impl->close(), "PP mailbox cleanup failed"); }

void Mailboxes::observe(Frame f, hipStream_t stream) {
    auto &m = *impl;
    require(m.verified && m.original >= 0 && unsigned(f.rank) < cards && stream, "invalid PP capture");
    auto &ref = m.ref[f.rank];
    ref.bind(f, stream);
    ref.verify();
}

Projection *Mailboxes::projection(int rank, int pair, int request) {
    auto &m = *impl;
    require(!m.verified && m.active > 0 && unsigned(rank) < cards && unsigned(pair) < max_pairs &&
            unsigned(request) < 2, "bad PP trace coordinate");
    return &m.control[rank]->projections[pair][request];
}

void Mailboxes::reset(int arm) {
    auto &m = *impl;
    require(m.verified && m.original >= 0 && unsigned(arm) < arms, "cannot reset an unverified PP window");
    m.verified = false;
    m.active = arm;
    m.rows = 0;
    Control clean{};
    std::memset(clean.marks, 0xff, sizeof(clean.marks));
    for (int r = 0; r < cards; ++r) {
        m.submitted[r] = 0;
        if (!arm) continue;
        check_hip(hipSetDevice(r));
        check_hip(hipMemcpy(m.control[r], &clean, sizeof(clean), hipMemcpyHostToDevice));
        for (int src = 0; src < cards; ++src) {
            if (arm < 3 && src != r) {
                auto *mapped = m.host + edge(r, src);
                std::memset(mapped, 0xa5, sizeof(Box));
                std::memset(&mapped->flags, 0, sizeof(Flags));
            } else {
                auto *box = m.device[r][src];
                check_hip(hipMemset(box, 0xa5, sizeof(Box)));
                check_hip(hipMemset(&box->flags, 0, sizeof(Flags)));
            }
        }
        check_hip(hipDeviceSynchronize());
    }
}

void Mailboxes::submit(Frame f, int arm, int stage, hipStream_t stream, int trace_index) {
    auto &m = *impl;
    const int r = f.rank;
    const auto cmd = command(arm, stage);
    require(m.original >= 0 && !m.verified && unsigned(r) < cards && stream &&
            (f.rows == max_rows || f.rows == 991) && unsigned(f.layer) < 40 &&
            f.fo && f.dx && f.ids && f.weights && f.inject && f.norm && f.residual && f.xn && f.codes &&
            f.scales && f.sums, "invalid PP exchange");
    if (!m.rows) m.rows = f.rows;
    int &count = m.submitted[r];
    require(m.active == arm && m.rows == f.rows && (!m.streams[r] || m.streams[r] == stream) &&
            count < 4 * max_pairs && stage == count % 4 && (trace_index == -1 || trace_index == count / 4),
            "inconsistent PP submission");
    m.streams[r] = stream;
    if (!arm) {
        if (cmd.push) {
            require(m.ref[r].observed[f.rows != max_rows][f.layer == 0 || f.layer == 39], "uncaptured PP ABI");
            reference(f, stream);
            ++m.ref[r].submitted;
        }
    } else {
        const auto op = tp3_toss::step(arm == 2 || arm == 4, stage);
        auto view = m.views[arm >= 3][r];
        auto dispatch = [&]<bool Push, bool Trace>() {
            exchange<Push, Trace><<<stripes, threads, 0, stream>>>(f, view, m.control[r], stage, op, cmd.request, trace_index);
        };
        if (trace_index < 0) {
            if (cmd.push) dispatch.template operator()<true, false>();
            else dispatch.template operator()<false, false>();
        } else {
            if (cmd.push) dispatch.template operator()<true, true>();
            else dispatch.template operator()<false, true>();
        }
        check_hip(hipGetLastError());
    }
    ++count;
}

void Mailboxes::check(int arm, int pairs, int traces, int first, int round) {
    auto &m = *impl;
    require(!m.verified && m.active == arm && pairs > 0 && pairs <= max_pairs &&
            (traces == 0 || traces == pairs), "invalid PP window");
    for (int r = 0; r < cards; ++r) {
        require(m.submitted[r] == pairs * 4, "truncated PP window");
        check_hip(hipSetDevice(r));
        if (!arm) {
            m.ref[r].verify();
            continue;
        }
        Control c;
        check_hip(hipMemcpy(&c, m.control[r], sizeof(c), hipMemcpyDeviceToHost));
        verify_control(c, arm, r, pairs, traces, first, round);
        for (int src = 0; src < cards; ++src) {
            const bool host = arm < 3 && src != r;
            auto *box = host ? m.host + edge(r, src) : m.device[r][src];
            verify_box(box, src == r, host, m.rows, pairs);
        }
    }
    m.verified = true;
}
} // namespace tp3_pp
