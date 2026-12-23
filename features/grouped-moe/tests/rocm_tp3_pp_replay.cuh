// Included by the R8 replay after its production launcher and record checks.
// This measures independent MoE windows, not the transformer or shared projection.
namespace paired {
using namespace tp3_pp;
constexpr int channels = 4, columns = W * channels, window = max_pairs;
static_assert(window == 8 && L % window == 0 && maxRows == max_rows && passes == 2);
constexpr int warm = 2, rounds = 7;
constexpr int blocks = calls / L;
constexpr int samples = warm + rounds;
static_assert(lanes >= columns && lanes >= maxRows * K);

// Each layer owns both its inputs and its reference. Only the R8 sort's
// intermediate projection workspace is reused in stream order.
struct Result {
    Buffer fo, residual, xn, codes, scales, sums;
    explicit Result(int n)
        : fo(n * W * 4), residual(n * columns * 4), xn(n * columns * 4), codes(n * columns),
          scales(n * 4), sums(n * 4) {}
    void guards() const {
        for (auto *b : {&fo, &residual, &xn, &codes, &scales, &sums}) b->verify();
    }
};

using tp3_signal::initial_fo;
__device__ float initial_r(int i, int seed) {
    return float((i + seed) % 29 - 14) * 0x1p-5f;
}
__global__ void init_frame(Frame f, int seed, float *weights, float *inject, float *norm) {
    const int tid = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid < f.rows * K) weights[tid] = tp3_signal::weight(tid % K, seed);
    if (tid < f.rows * channels) inject[tid] = tp3_signal::inject(tid, seed);
    if (tid < columns) norm[tid] = tp3_signal::norm(tid, seed);
    for (int i = tid; i < f.rows * W; i += lanes) f.fo[i] = initial_fo(f.rank, i, seed);
    for (int i = tid; i < f.rows * columns; i += lanes) f.residual[i] = initial_r(i, seed);
}

// Compare every active output word with the original coherent-host result.
// The two boundary layers leave the GR fields untouched; for the other
// layers fo is input only. Read the actual byte sum, not a second scale.
template<bool Save>
__global__ void audit_frame(Frame f, Frame gold, int seed, U *errors) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const bool boundary = f.layer == 0 || f.layer == L - 1;
    U bad = 0, sum = 0;
    if (tid < K && f.weights[row * K + tid] != tp3_signal::weight(tid, seed)) bad |= 256;
    if (tid < channels && f.inject[row * channels + tid] != tp3_signal::inject(row * channels + tid, seed)) bad |= 512;
    if (row * 256 + tid < columns && f.norm[row * 256 + tid] != tp3_signal::norm(row * 256 + tid, seed)) bad |= 1024;
#pragma unroll 1
    for (int i = row * W + tid; i < (row + 1) * W; i += 256) {
        const float fo = f.fo[i];
        if (boundary ? !(fo > initial_fo(f.rank, i, seed) && isfinite(fo)) : fo != initial_fo(f.rank, i, seed)) bad |= 1;
        const U code = f.codes[i];
        if (boundary) {
            if (code != poison) bad |= 2;
        } else {
            for (int k = 0; k < 4; ++k) {
                const U q = (code >> (8 * k)) & 255;
                if (!q) bad |= 4;
                sum += q;
            }
        }
        if constexpr (Save) {
            gold.fo[i] = fo;
            gold.codes[i] = code;
        } else if (__float_as_uint(fo) != __float_as_uint(gold.fo[i]) || code != gold.codes[i]) bad |= 8;
    }
#pragma unroll 1
    for (int i = row * columns + tid; i < (row + 1) * columns; i += 256) {
        const float r = f.residual[i], x = f.xn[i];
        if (boundary ? (r != initial_r(i, seed) || __float_as_uint(x) != poison)
                     : (!isfinite(r) || !isfinite(x) || r == initial_r(i, seed))) bad |= 16;
        if constexpr (Save) {
            gold.residual[i] = r;
            gold.xn[i] = x;
        } else if (__float_as_uint(r) != __float_as_uint(gold.residual[i]) ||
                   __float_as_uint(x) != __float_as_uint(gold.xn[i])) bad |= 32;
    }
    // Reduce both integer fields together. Unrolling two 256-word
    // single-thread LDS scans spills the untimed verifier to scratch.
    __shared__ U sums[256], failures[256];
    sums[tid] = sum;
    failures[tid] = bad;
    __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            failures[tid] |= failures[tid + stride];
        }
        __syncthreads();
    }
    if (!tid) {
        const auto scale = f.scales[row];
        const auto total = f.sums[row];
        bad = failures[0];
        if (boundary ? (__float_as_uint(scale) != poison || total != poison)
                     : (!(scale > 0) || !isfinite(scale) || total != sums[0])) bad |= 64;
        if constexpr (Save) {
            gold.scales[row] = scale;
            gold.sums[row] = total;
        } else if (__float_as_uint(scale) != __float_as_uint(gold.scales[row]) || total != gold.sums[row]) bad |= 128;
        errors[row] = bad;
    }
}

// Diagnostic only. Bind the stream timestamps to a real scatter transition:
// the same recorded positive slot must be untouched before R8, finite after.
__global__ void stamp(Stamp *dest, Stamp value, const float *slot, bool before) {
    const float x = *slot;
    if (before ? __float_as_uint(x) == poison : isfinite(x) && x > 0) {
        value.tick = wall_clock64();
        *dest = value;
    }
}

struct Entry {
    Call op;
    int witness = -1;
    Buffer weights, inject, norm{columns * 4};
    Result actual, reference;
    explicit Entry(int n) : op(n), weights(n * K * 4), inject(n * channels * 4), actual(n), reference(n) {}
    void load(const Record &record) {
        op.load(record);
        auto it = std::find_if(record.ids.begin(), record.ids.end(), [](I id) { return id >= 0; });
        demand(it != record.ids.end(), "no routed slot in recorded table");
        witness = int(it - record.ids.begin()) * W;
    }
    void project(const Device &c, int j, int round, int arm, int request, Projection *trace) const {
        const Stamp mark{0, c.rank, j, round, arm, request};
        if (trace) {
            stamp<<<1, 1, 0, c.stream>>>(&trace->start, mark, op.dx.ptr<float>() + witness, true);
            HIP(hipGetLastError());
        }
        c.project(op, j, false);
        if (trace) {
            stamp<<<1, 1, 0, c.stream>>>(&trace->stop, mark, op.dx.ptr<float>() + witness, false);
            HIP(hipGetLastError());
        }
    }
    Frame view(int rank, int j, const Result &out) const {
        return {rank, op.n, j % L, out.fo.ptr<float>(), op.dx.ptr<float>(), op.ids.ptr<I>(),
                weights.ptr<float>(), inject.ptr<float>(), norm.ptr<float>(), out.residual.ptr<float>(),
                out.xn.ptr<float>(), out.codes.ptr<U>(), out.scales.ptr<float>(), out.sums.ptr<U>()};
    }
    void prepare(Device &c, int j, int seed) const {
        op.init(seed, c.stream);
        for (auto *b : {&actual.xn, &actual.codes, &actual.scales, &actual.sums}) b->clear(c.stream);
        init_frame<<<lanes / 256, 256, 0, c.stream>>>(view(c.rank, j, actual), seed, weights.ptr<float>(),
                                                      inject.ptr<float>(), norm.ptr<float>());
        HIP(hipGetLastError());
    }
    void guards() const {
        for (auto *b : {&op.ids, &op.x, &op.dx, &op.tab, &weights, &inject, &norm}) b->verify();
        actual.guards();
        reference.guards();
    }
};

struct Batch {
    int rank;
    std::array<std::array<std::unique_ptr<Entry>, passes>, window> entries;
    explicit Batch(Device &c, int block) : rank(c.rank) {
        for (auto &pair : entries)
            for (auto &entry : pair) entry = std::make_unique<Entry>(rows(block * L));
        c.geometry(entries[0][0]->op, block * L, false);
    }
    ~Batch() { clean(hipSetDevice(rank)); }
    void check(Device &c, const Inputs &data, int first, int round, bool save) const {
        HIP(hipSetDevice(rank));
        constexpr int count = window * passes;
        static_assert(2 * count <= calls && maxRows < lanes);
        HIP(hipMemsetAsync(c.errors.ptr<U>(), 0, 2 * count * lanes * sizeof(U), c.stream));
        for (int i = 0; i < window; ++i)
            for (int q = 0; q < passes; ++q) {
                const auto &e = *entries[i][q];
                const int j = first + i, seed = Device::seed(q, round, j);
                auto *err = c.errors.ptr<U>() + (i * passes + q) * 2 * lanes;
                verify_dx<<<lanes / 256, 256, 0, c.stream>>>(e.op.dx.ptr<float>(), e.op.ids.ptr<I>(),
                                                            e.op.n, j % L, seed, err);
                HIP(hipGetLastError());
                const auto f = e.view(rank, j, e.actual), gold = e.view(rank, j, e.reference);
                if (save) audit_frame<true><<<f.rows, 256, 0, c.stream>>>(f, gold, seed, err + lanes);
                else audit_frame<false><<<f.rows, 256, 0, c.stream>>>(f, gold, seed, err + lanes);
                HIP(hipGetLastError());
            }
        HIP(hipStreamSynchronize(c.stream));
        std::vector<U> errs(2 * count * lanes);
        HIP(hipMemcpy(errs.data(), c.errors.ptr<U>(), errs.size() * sizeof(U), hipMemcpyDeviceToHost));
        demand(std::all_of(errs.begin(), errs.end(), [](U v) { return !v; }), "paired scatter or GR mismatch");
        for (int i = 0; i < window; ++i)
            for (int q = 0; q < passes; ++q) {
                const auto &e = *entries[i][q];
                e.op.check_sort(data[rank][q * calls + first + i], rank, false);
                e.guards();
            }
        c.check_storage();
    }
};

using Batches = std::array<std::unique_ptr<Batch>, ranks>;

struct Measurement { double wall, slow; };
Measurement measure(const Trio &team, const Batches &batch, Mailboxes &mail, const Inputs &data,
                    int first, int round, int arm, bool save, bool trace) {
    mail.reset(arm);
    for (auto &c : team) {
        HIP(hipSetDevice(c->rank));
        for (int i = 0; i < window; ++i)
            for (int q = 0; q < passes; ++q)
                batch[c->rank]->entries[i][q]->prepare(*c, first + i, Device::seed(q, round, first + i));
        HIP(hipStreamSynchronize(c->stream));
    }
    const auto start = Clock::now();
    for (int i = 0; i < window; ++i)
        for (int stage = 0; stage < 4; ++stage) {
            const auto cmd = command(arm, stage);
            for (int a = 0; a < ranks; ++a) {
                const int r = (a + round + first) % ranks;
                auto &c = *team[r];
                HIP(hipSetDevice(r));
                if (!i && !stage) HIP(hipEventRecord(c.events[0], c.stream));
                const auto &e = *batch[r]->entries[i][cmd.request];
                if (cmd.push) {
                    auto *p = trace && arm ? mail.projection(r, i, cmd.request) : nullptr;
                    e.project(c, first + i, round, arm, cmd.request, p);
                }
                mail.submit(e.view(r, first + i, e.actual), arm, stage, c.stream, trace && arm ? i : -1);
                if (i == window - 1 && stage == 3) HIP(hipEventRecord(c.events[1], c.stream));
            }
        }
    for (auto &c : team) {
        HIP(hipSetDevice(c->rank));
        HIP(hipStreamSynchronize(c->stream));
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    demand(elapsed > 0 && elapsed < 2000, "paired timing outside safe wait window");
    double slow = 0;
    for (auto &c : team) {
        HIP(hipSetDevice(c->rank));
        float ms;
        HIP(hipEventElapsedTime(&ms, c->events[0], c->events[1]));
        demand(ms > 0 && ms < 2000, "invalid PP pair event");
        slow = std::max(slow, double(ms));
    }
    mail.check(arm, window, trace && arm ? window : 0, first, round);
    for (auto &c : team) batch[c->rank]->check(*c, data, first, round, save);
    return {elapsed, slow};
}

void run_pairs(const Inputs &inputs) {
    demand(options(environ), "need exactly the five R8 and three PP reference options");
    RestoreDevice restore;
    preflight();
    Trio team;
    for (int r = 0; r < ranks; ++r) {
        HIP(hipSetDevice(r));
        team[r] = std::make_unique<Device>(r);
        team[r]->open(false);
    }
    Mailboxes mail;
    std::array<std::array<double, arms>, rounds> totals{};
    for (int block = 0; block < blocks; ++block) {
        Batches batch;
        for (auto &c : team) {
            HIP(hipSetDevice(c->rank));
            batch[c->rank] = std::make_unique<Batch>(*c, block);
            // Inspect both dispatches on idle streams, never after another
            // rank has already started waiting for us in the real launch.
            for (int i : {0, 1}) {
                const auto &entry = *batch[c->rank]->entries[i][0];
                mail.observe(entry.view(c->rank, block * L + i, entry.actual), c->stream);
            }
        }
        try {
            for (int first = block * L; first < (block + 1) * L; first += window) {
                for (auto &c : team) {
                    HIP(hipSetDevice(c->rank));
                    for (int i = 0; i < window; ++i)
                        for (int q = 0; q < passes; ++q)
                            batch[c->rank]->entries[i][q]->load(inputs[c->rank][q * calls + first + i]);
                }
                for (int t = 0; t <= samples; ++t) {
                    // The untimed production oracle is independent of the rotation.
                    // A check never reads the result of a different window or seed.
                    measure(team, batch, mail, inputs, first, t, 0, true, false);
                    const bool trace = t == samples;
                    for (int k = 0; k < arms; ++k) {
                        const int arm = (k + t + first / window) % arms;
                        const auto m = measure(team, batch, mail, inputs, first, t, arm, false, trace);
                        if (!trace && t >= warm) totals[t - warm][arm] += m.wall;
                        std::printf("pp_pair block=%d layer=%d pairs=%d round=%d phase=%s arm=%d first_rank=%d "
                                    "wall_ms=%.6f slow_card_ms=%.6f exact=1 guards=1\n",
                                    block, first % L, window, t, trace ? "diagnostic" : t < warm ? "warm" : "timed",
                                    arm, (t + first) % ranks, m.wall, m.slow);
                    }
                    std::fflush(stdout);
                }
            }
        } catch (...) {
            // No rank can release its frame while a command may still read it.
            for (auto &c : team) {
                const auto rc = hipSetDevice(c->rank);
                clean(rc == hipSuccess ? hipStreamSynchronize(c->stream) : rc);
            }
            throw;
        }
        demand(!cleanup_failed, "paired validation failed");
    }
    mail.close();
    // Keep the seven paired samples. Never sum per-card or per-CTA times,
    // or substitute a sum of the fastest individual windows.
    for (int t = 0; t < rounds; ++t) {
        const auto &v = totals[t];
        std::printf("pp_moe round=%d windows=%d per_request_ms=%.6f,%.6f,%.6f,%.6f,%.6f "
                    "host_delay_saved_ms=%.6f peer_delay_saved_ms=%.6f\n",
                    t + warm, calls / window, v[0] / passes, v[1] / passes, v[2] / passes, v[3] / passes,
                    v[4] / passes, (v[1] - v[2]) / passes, (v[3] - v[4]) / passes);
    }
}
} // namespace paired
