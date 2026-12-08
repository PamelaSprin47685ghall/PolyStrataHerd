#include "leapquant/gdn_leap_gpu.hpp"

#if defined(LEAPQUANT_CUDA)
#include <cuda_runtime.h>
#include "../src/cuda_compat.hpp"
#else
#include <hip/hip_runtime_api.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

using namespace herd::leapquant;

void hip_check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "HIP error (%s): %s\n", what, hipGetErrorString(err));
        std::exit(1);
    }
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

float half_bits_to_float(std::uint16_t h) {
    const bool neg = (h >> 15) != 0;
    const unsigned e = (h >> 10) & 0x1fu;
    const unsigned m = h & 0x3ffu;
    float v;
    if (e == 0) {
        v = std::ldexp(static_cast<float>(m), -24);
    } else if (e == 31) {
        v = (m != 0) ? std::numeric_limits<float>::quiet_NaN()
                     : std::numeric_limits<float>::infinity();
    } else {
        v = std::ldexp(static_cast<float>(m | 0x400u), static_cast<int>(e) - 25);
    }
    return neg ? -v : v;
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    std::size_t n = 0;
    explicit DevBuf(std::size_t count) : n(count) {
        if (n > 0) hip_check(hipMalloc(&p, n * sizeof(T)), "hipMalloc");
    }
    ~DevBuf() {
        if (p) (void)hipFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
void upload(T* dst, const std::vector<T>& src) {
    if (!src.empty()) {
        hip_check(hipMemcpy(dst, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice), "H2D");
    }
}

template <typename T>
void download(std::vector<T>& dst, const T* src) {
    if (!dst.empty()) {
        hip_check(hipMemcpy(dst.data(), src, dst.size() * sizeof(T), hipMemcpyDeviceToHost), "D2H");
    }
}

template <class State>
void cpu_gdn_step(
    std::vector<float>& qkv,
    std::vector<float>& alpha,
    std::vector<float>& beta,
    const std::vector<float>& dt,
    const std::vector<float>& a,
    std::vector<State>& s,
    const std::vector<float>& z,
    const std::vector<float>& o_norm,
    std::vector<float>& out,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    bool output_sigmoid = false) {
    constexpr int dim = kHeadDim;
    const std::size_t keys = std::size_t(dim) * k_heads;
    const std::size_t d_inner = std::size_t(dim) * n_head;
    const std::size_t row_n = 2 * keys + d_inner;

    for (int r = 0; r < rows; ++r) {
        float* x = qkv.data() + std::size_t(r) * row_n;
        for (int hk = 0; hk < k_heads; ++hk) {
            float* qp = x + std::size_t(hk) * dim;
            float* kp = x + keys + std::size_t(hk) * dim;
            double qs = 0.0, ks = 0.0;
            for (int j = 0; j < dim; ++j) {
                qs += double(qp[j]) * double(qp[j]);
                ks += double(kp[j]) * double(kp[j]);
            }
            const double qscale = 1.0 / (std::sqrt(qs + double(norm_eps)) * std::sqrt(double(dim)));
            const double kscale = 1.0 / std::sqrt(ks + double(norm_eps));
            for (int j = 0; j < dim; ++j) {
                qp[j] = float(double(qp[j]) * qscale);
                kp[j] = float(double(kp[j]) * kscale);
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < n_head; ++h) {
            const std::size_t at = std::size_t(r) * n_head + h;
            const double g = double(alpha[at]) + double(dt[h]);
            const double sp = (g > 20.0) ? g : std::log(1.0 + std::exp(g));
            alpha[at] = float(std::exp(sp * double(a[h])));
            beta[at] = float(1.0 / (1.0 + std::exp(-double(beta[at]))));
        }
    }

    out.assign(std::size_t(rows) * d_inner, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* x = qkv.data() + std::size_t(r) * row_n;
        for (int h = 0; h < n_head; ++h) {
            const int hk = h % k_heads;
            const float* qn = x + std::size_t(hk) * dim;
            const float* kn = x + keys + std::size_t(hk) * dim;
            const State dc = alpha[std::size_t(r) * n_head + h];
            const State be = beta[std::size_t(r) * n_head + h];
            for (int j = 0; j < dim; ++j) {
                State* col = s.data() + (std::size_t(h) * dim + j) * dim;
                const State v = x[2 * keys + std::size_t(h) * dim + j];
                State sk = 0;
                for (int i = 0; i < dim; ++i) sk += col[i] * dc * State(kn[i]);
                const State d = (v - sk) * be;
                State o = 0;
                for (int i = 0; i < dim; ++i) {
                    col[i] = col[i] * dc + State(kn[i]) * d;
                    o += col[i] * State(qn[i]);
                }
                out[std::size_t(r) * d_inner + std::size_t(h) * dim + j] = float(o);
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < n_head; ++h) {
            float* op = out.data() + std::size_t(r) * d_inner + std::size_t(h) * dim;
            const float* zp = z.data() + std::size_t(r) * d_inner + std::size_t(h) * dim;
            double os = 0.0;
            for (int j = 0; j < dim; ++j) os += double(op[j]) * double(op[j]);
            const double rms = 1.0 / std::sqrt(os / double(dim) + double(norm_eps));
            for (int j = 0; j < dim; ++j) {
                const double g = double(zp[j]);
                const double gate_value = output_sigmoid ? 1.0 / (1.0 + std::exp(-g))
                                                         : g / (1.0 + std::exp(-g));
                op[j] = float(double(op[j]) * rms * double(o_norm[j]) * gate_value);
            }
        }
    }
}

struct StepInputs {
    std::vector<float> qkv, alpha, beta, dt, a, z, o_norm;
};

StepInputs make_inputs(int n_head, int k_heads, int rows, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::uniform_real_distribution<float> a_dist(-0.35f, -0.05f);
    std::uniform_real_distribution<float> dt_dist(-1.0f, 0.5f);
    std::uniform_real_distribution<float> norm_dist(0.7f, 1.3f);

    const std::size_t row_n = (2 * std::size_t(k_heads) + n_head) * kHeadDim;
    const std::size_t d_inner = std::size_t(n_head) * kHeadDim;

    StepInputs in;
    in.qkv.resize(std::size_t(rows) * row_n);
    in.alpha.resize(std::size_t(rows) * n_head);
    in.beta.resize(std::size_t(rows) * n_head);
    in.dt.resize(n_head);
    in.a.resize(n_head);
    in.z.resize(std::size_t(rows) * d_inner);
    in.o_norm.resize(kHeadDim);

    for (float& x : in.qkv) x = dist(rng);
    for (float& x : in.alpha) x = dist(rng);
    for (float& x : in.beta) x = dist(rng);
    for (float& x : in.dt) x = dt_dist(rng);
    for (float& x : in.a) x = a_dist(rng);
    for (float& x : in.z) x = dist(rng);
    for (float& x : in.o_norm) x = norm_dist(rng);
    return in;
}

double rel_l2_finite(const std::vector<float>& got, const std::vector<float>& ref) {
    require(got.size() == ref.size(), "rel_l2 size match");
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        require(std::isfinite(got[i]), "GPU output must be finite");
        const double diff = double(got[i]) - double(ref[i]);
        num += diff * diff;
        den += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(num) / std::max(1e-12, std::sqrt(den));
}

void verify_packed_invariants(const std::vector<float>& compact_state, int n_head, std::uint32_t expect_j) {
    require(compact_state.size() == std::size_t(n_head) * kPackedHeadFloats, "compact buffer size exact");
    for (int h = 0; h < n_head; ++h) {
        PackedHead ph{};
        std::memcpy(&ph, compact_state.data() + std::size_t(h) * kPackedHeadFloats, sizeof(PackedHead));
        require(ph.hdr.magic == kPackMagic, "head must carry LQV8HEAD magic");
        require(ph.hdr.j_count == expect_j, "unexpected journal count");
        require(ph.hdr.rank <= static_cast<std::uint32_t>(kMaxRank), "rank in range");
        for (int j = 0; j < kHeadDim; ++j) {
            for (int g = 0; g < kGroupsPerRow; ++g) {
                const float sc = half_bits_to_float(ph.group_scale[j][g]);
                require(std::isfinite(sc) && sc > 0.0f,
                        "group_scale must be strictly positive finite");
            }
            for (int i = 0; i < kHeadDim; ++i) {
                const bool negative = (ph.residual_sign[j][i / 16] >> (i % 16)) & 1u;
                require(!negative || ph.residual[j][i] != 0, "residual must never emit -256");
            }
        }
    }
}

void test_invalid_dimension_rejected() {
    const pid_t child = fork();
    require(child >= 0, "fork for invalid dimension");
    if (child == 0) {
        const rlimit no_core{0, 0};
        setrlimit(RLIMIT_CORE, &no_core);
        Config cfg{true, kMaxWindow, kMaxRank};
        leap_gdn_step(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr, kHeadDim - 1, 1, 1, 1, 1e-6f, nullptr, nullptr, 0, 0, cfg);
        _exit(0);
    }
    int status = 0;
    require(waitpid(child, &status, 0) == child, "wait for invalid dimension");
    require(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, "invalid dimension must abort");
    std::printf("PASS: invalid dimension rejected before GPU access\n");
}

void test_env_config() {
    auto set_clean = []() {
        unsetenv("HERD_LEAP");
        unsetenv("HERD_LEAP_WINDOW");
        unsetenv("HERD_LEAP_RANK");
    };
    set_clean();
    Config c0 = parse_config_from_env();
    require(!c0.enabled && c0.window == 16 && c0.rank == 4, "unset defaults (window=16 rank=4)");

    setenv("HERD_LEAP", "", 1);
    setenv("HERD_LEAP_WINDOW", "1", 1);
    setenv("HERD_LEAP_RANK", "0", 1);
    Config empty = parse_config_from_env();
    require(!empty.enabled && empty.window == 1 && empty.rank == 0,
            "empty toggle remains disabled with valid boundary overrides");

    setenv("HERD_LEAP", "off", 1);
    require(!parse_config_from_env().enabled, "off disabled");
    setenv("HERD_LEAP", "none", 1);
    require(!parse_config_from_env().enabled, "none disabled");
    setenv("HERD_LEAP", "0", 1);
    require(!parse_config_from_env().enabled, "0 disabled");

    setenv("HERD_LEAP", "1", 1);
    setenv("HERD_LEAP_WINDOW", "6", 1);
    setenv("HERD_LEAP_RANK", "1", 1);
    Config c1 = parse_config_from_env();
    require(c1.enabled && c1.window == 6 && c1.rank == 1, "explicit overrides");

    setenv("HERD_LEAP", "on", 1);
    require(parse_config_from_env().enabled, "on enabled");
    set_clean();
    std::printf("PASS: parse_config_from_env (defaults window=%d rank=%d, compact=%zu B)\n",
                kMaxWindow, kMaxRank, kPackedHeadBytes);
}

void test_sigmoid_output_gate() {
    constexpr int n_head = 4, k_heads = 2, rows = 3;
    constexpr float norm_eps = 1e-6f;
    Config cfg{true, kMaxWindow, kMaxRank};
    cfg.output_sigmoid = true;
    const StepInputs in = make_inputs(n_head, k_heads, rows, 7319u);
    auto ref_qkv = in.qkv, ref_a = in.alpha, ref_b = in.beta;
    std::vector<float> ref_out;
    std::vector<double> ref_s(std::size_t(n_head) * kFp32HeadFloats, 0.0);
    cpu_gdn_step(ref_qkv, ref_a, ref_b, in.dt, in.a, ref_s, in.z, in.o_norm, ref_out,
                 n_head, k_heads, rows, norm_eps, true);

    DevBuf<float> q(in.qkv.size()), a(in.alpha.size()), b(in.beta.size()), dt(in.dt.size()), av(in.a.size());
    DevBuf<float> z(in.z.size()), on(in.o_norm.size()), state(std::size_t(n_head) * kPackedHeadFloats);
    DevBuf<float> out(ref_out.size());
    hip_check(hipMemset(state.p, 0, state.n * sizeof(float)), "zero sigmoid state");
    upload(q.p, in.qkv); upload(a.p, in.alpha); upload(b.p, in.beta);
    upload(dt.p, in.dt); upload(av.p, in.a); upload(z.p, in.z); upload(on.p, in.o_norm);
    leap_gdn_step(q.p, a.p, b.p, dt.p, av.p, state.p, z.p, on.p, out.p,
                  kHeadDim, n_head, k_heads, rows, norm_eps, nullptr, nullptr, 0, 0u, cfg);
    hip_check(hipDeviceSynchronize(), "sigmoid gate sync");
    std::vector<float> got(out.n);
    download(got, out.p);
    const double err = rel_l2_finite(got, ref_out);
    std::printf("PASS: Qwen4 sigmoid output gate rel_l2=%.6g\n", err);
    require(err <= 0.00055, "sigmoid output gate exceeds compact fidelity gate");
}

void test_zero_init_40_steps_compact() {
    constexpr int n_head = 4, k_heads = 2, total_steps = 40;
    constexpr float norm_eps = 1e-6f;
    Config cfg{true, kMaxWindow, 4};

    const StepInputs in = make_inputs(n_head, k_heads, total_steps, 1001u);
    std::vector<float> ref_qkv = in.qkv, ref_a = in.alpha, ref_b = in.beta, ref_out;
    std::vector<double> ref_s(std::size_t(n_head) * kFp32HeadFloats, 0.0);
    cpu_gdn_step(ref_qkv, ref_a, ref_b, in.dt, in.a, ref_s, in.z, in.o_norm, ref_out,
                 n_head, k_heads, total_steps, norm_eps);

    // Allocate exactly the compact stride, with no FP32 backing state.
    DevBuf<float> d_qkv(in.qkv.size()), d_a(in.alpha.size()), d_b(in.beta.size());
    DevBuf<float> d_dt(in.dt.size()), d_avec(in.a.size()), d_z(in.z.size()), d_on(in.o_norm.size());
    DevBuf<float> d_s(std::size_t(n_head) * kPackedHeadFloats);
    DevBuf<float> d_out(std::size_t(total_steps) * n_head * kHeadDim);
    hip_check(hipMemset(d_s.p, 0, d_s.n * sizeof(float)), "zero compact s");
    upload(d_qkv.p, in.qkv);
    upload(d_a.p, in.alpha);
    upload(d_b.p, in.beta);
    upload(d_dt.p, in.dt);
    upload(d_avec.p, in.a);
    upload(d_z.p, in.z);
    upload(d_on.p, in.o_norm);

    leap_gdn_step(d_qkv.p, d_a.p, d_b.p, d_dt.p, d_avec.p, d_s.p, d_z.p, d_on.p, d_out.p,
                  kHeadDim, n_head, k_heads, total_steps, norm_eps, nullptr, nullptr, 0, 0u, cfg);
    hip_check(hipDeviceSynchronize(), "40-step sync");

    std::vector<float> got_out(d_out.n), raw_s(d_s.n);
    download(got_out, d_out.p);
    download(raw_s, d_s.p);

    verify_packed_invariants(raw_s, n_head, total_steps % kMaxWindow);
    const double err = rel_l2_finite(got_out, ref_out);
    std::printf("PASS: 40-step compact (W=%d, rank=%d), output rel_l2=%.6g\n", cfg.window, cfg.rank, err);
    require(err <= 0.00055, "40-step compressed output drift exceeds fidelity gate");

    // Materialize compact -> separate FP32 buffer and compare against CPU FP64 final state.
    DevBuf<float> d_mat(std::size_t(n_head) * kFp32HeadFloats);
    leap_gdn_materialize(d_s.p, d_mat.p, n_head, kHeadDim, nullptr);
    hip_check(hipDeviceSynchronize(), "mat sync");
    std::vector<float> mat_fp32(d_mat.n);
    download(mat_fp32, d_mat.p);

    std::vector<float> ref_sf(ref_s.size());
    for (std::size_t i = 0; i < ref_s.size(); ++i) ref_sf[i] = float(ref_s[i]);
    const double s_err = rel_l2_finite(mat_fp32, ref_sf);
    std::printf("PASS: materialize compact->FP32, state rel_l2=%.6g\n", s_err);
    require(s_err <= 0.00085, "materialized state drift exceeds fidelity gate");

    // The same compact recurrence split across calls must preserve the window phase and result.
    DevBuf<float> chunk_qkv(in.qkv.size()), chunk_a(in.alpha.size()), chunk_b(in.beta.size());
    DevBuf<float> chunk_s(d_s.n), chunk_out(d_out.n);
    upload(chunk_qkv.p, in.qkv); upload(chunk_a.p, in.alpha); upload(chunk_b.p, in.beta);
    hip_check(hipMemset(chunk_s.p, 0, chunk_s.n * sizeof(float)), "zero chunk state");
    const std::size_t row_n = (2 * std::size_t(k_heads) + n_head) * kHeadDim;
    const std::size_t d_inner = std::size_t(n_head) * kHeadDim;
    for (int first = 0; first < total_steps;) {
        const int count = std::min(7, total_steps - first);
        leap_gdn_step(chunk_qkv.p + first * row_n, chunk_a.p + first * n_head,
                      chunk_b.p + first * n_head, d_dt.p, d_avec.p, chunk_s.p,
                      d_z.p + first * d_inner, d_on.p, chunk_out.p + first * d_inner,
                      kHeadDim, n_head, k_heads, count, norm_eps, nullptr, nullptr, 0, 0u, cfg);
        first += count;
    }
    hip_check(hipDeviceSynchronize(), "chunk prefill sync");
    std::vector<float> chunk_result(chunk_out.n), chunk_state(chunk_s.n);
    download(chunk_result, chunk_out.p); download(chunk_state, chunk_s.p);
    require(chunk_result == got_out, "chunked prefill output must match continuous prefill");
    require(std::memcmp(chunk_state.data(), raw_s.data(), raw_s.size() * sizeof(float)) == 0,
            "chunked prefill state must match continuous prefill");
    require(rel_l2_finite(chunk_result, ref_out) <= 0.001002, "chunked prefill output drift");
    std::printf("PASS: chunked compact prefill versus FP32 reference and continuous state\n");
}

void test_skinny_graph_across_boundary() {
    constexpr int heads = 32, keys = 16, rows = 2 * kMaxWindow + 1;
    constexpr std::size_t inner = heads * kHeadDim, width = (heads + 2 * keys) * kHeadDim;
    constexpr float eps = 1e-6f;
    const Config cfg{true, kMaxWindow, kMaxRank};
    const auto in = make_inputs(heads, keys, rows, 2601u);
    DevBuf<float> q(in.qkv.size()), a(in.alpha.size()), b(in.beta.size()), dt(in.dt.size()), av(in.a.size()),
                  z(in.z.size()), on(in.o_norm.size()), out(in.z.size()), state(heads * kPackedHeadFloats),
                  matrix(heads * kFp32HeadFloats);
    upload(dt.p, in.dt); upload(av.p, in.a); upload(z.p, in.z); upload(on.p, in.o_norm);
    hipStream_t stream;
    hipGraph_t graph;
    hipGraphExec_t exec;
    hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "skinny stream");
    hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "skinny capture");
    for (int i = 0; i < rows; ++i)
        leap_gdn_step(q.p + i * width, a.p + i * heads, b.p + i * heads, dt.p, av.p, state.p,
                      z.p + i * inner, on.p, out.p + i * inner, kHeadDim, heads, keys,
                      1, eps, stream, nullptr, 0, 0, cfg);
    hip_check(hipStreamEndCapture(stream, &graph), "skinny end capture");
    hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "skinny instantiate");
    std::vector<float> actual(out.n), materialized(matrix.n);
    auto fetch = [&] {
        leap_gdn_materialize(state.p, matrix.p, heads, kHeadDim, stream);
        hip_check(hipStreamSynchronize(stream), "skinny sync");
        download(actual, out.p);
        download(materialized, matrix.p);
    };
    auto reset = [&] {
        upload(q.p, in.qkv); upload(a.p, in.alpha); upload(b.p, in.beta);
        hip_check(hipMemsetAsync(state.p, 0, state.n * sizeof(float), stream), "skinny reset");
    };
    reset();
    leap_gdn_step(q.p, a.p, b.p, dt.p, av.p, state.p, z.p, on.p, out.p, kHeadDim,
                  heads, keys, rows, eps, stream, nullptr, 0, 0, cfg);
    fetch();
    const auto expected = actual, expected_state = materialized;
    reset();
    hip_check(hipGraphLaunch(exec, stream), "skinny replay");
    fetch();
    const auto o_err = rel_l2_finite(actual, expected), s_err = rel_l2_finite(materialized, expected_state);
    std::printf("Skinny decode / compact verify parity across two commits: output %.6g, state %.6g\n",
                o_err, s_err);
    require(o_err < 2e-4 && s_err < 5e-4, "skinny decode must carry the same recurrence through commit");
    const auto first_output = actual, first_state = materialized;
    for (int replay = 0; replay < 3; ++replay) {
        reset();
        hip_check(hipGraphLaunch(exec, stream), "skinny replay from identical state");
        fetch();
        require(actual == first_output && materialized == first_state,
                "different CTA arrival order must not alter replay output or state");
    }
    hip_check(hipGraphExecDestroy(exec), "skinny destroy executable graph");
    hip_check(hipGraphDestroy(graph), "skinny destroy graph");
    hip_check(hipStreamDestroy(stream), "skinny destroy stream");
}

void test_wy_prefill_differential() {
    constexpr int heads = 3, keys = 2, rows = 419;
    constexpr float eps = 1e-6f;
    constexpr std::size_t inner = heads * kHeadDim, width = (2 * keys + heads) * kHeadDim;
    auto in = make_inputs(heads, keys, rows, 83197u);
    // Cover a hybrid of reset, slow decay, saturated gates, and partial tiles.
    in.a = {-7.0f, -0.003f, 0.0f};
    in.alpha[65 * heads] = 50.0f;  // reset at the first row of a full C=64 chunk
    in.alpha[97 * heads] = 50.0f;  // reset across the two half-chunks
    in.beta[49 * heads + 1] = -30.0f;
    in.beta[64 * heads + 1] = 20.0f;
    for (std::size_t i = 0; i < width; ++i) in.qkv[256 * width + i] *= 1e-5f;
    std::vector<float> start(heads * kFp32HeadFloats);
    for (std::size_t i = 0; i < start.size(); ++i) start[i] = 0.02f * std::sin(float(i) * 0.13f);
    auto rq = in.qkv, ra = in.alpha, rb = in.beta;
    auto rs = start;
    std::vector<float> expected;
    cpu_gdn_step(rq, ra, rb, in.dt, in.a, rs, in.z, in.o_norm, expected, heads, keys, rows, eps);

    DevBuf<float> q(in.qkv.size()), a(in.alpha.size()), b(in.beta.size()), dt(in.dt.size()), av(in.a.size()),
                  z(in.z.size()), on(in.o_norm.size()), state(start.size()), out(in.z.size());
    DevBuf<std::byte> workspace(leap_gdn_prefill_workspace_bytes(heads));
    upload(q.p, in.qkv); upload(a.p, in.alpha); upload(b.p, in.beta);
    upload(dt.p, in.dt); upload(av.p, in.a); upload(z.p, in.z); upload(on.p, in.o_norm);
    upload(state.p, start);

    hipStream_t stream;
    hipGraph_t graph;
    hipGraphExec_t exec;
    hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "WY stream");
    hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "WY capture");
    auto step = [&](int first, int count) {
        leap_gdn_prefill_fp32(q.p + first * width, a.p + first * heads, b.p + first * heads, dt.p, av.p,
                             state.p, z.p + first * inner, on.p, out.p + first * inner,
                             heads, keys, count, eps, stream, workspace.p, false);
    };
    step(0, 1);
    step(1, 64);            // full-chunk specialization
    step(65, rows - 65);    // crosses a workspace slab and ends in a partial chunk
    hip_check(hipStreamEndCapture(stream, &graph), "WY end capture");
    hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "WY instantiate");
    hip_check(hipGraphLaunch(exec, stream), "WY replay");
    hip_check(hipStreamSynchronize(stream), "WY sync");
    std::vector<float> got(out.n), matrix(state.n);
    download(got, out.p);
    download(matrix, state.p);
    const double o_err = rel_l2_finite(got, expected), s_err = rel_l2_finite(matrix, rs);
    std::printf("WY differential (FP32, captured): output rel_l2=%.6g state rel_l2=%.6g\n", o_err, s_err);
    require(o_err < 1e-4 && s_err < 1e-4, "WY output and final state must match the sequential recurrence");
    hip_check(hipGraphExecDestroy(exec), "WY destroy executable graph");
    hip_check(hipGraphDestroy(graph), "WY destroy graph");
    hip_check(hipStreamDestroy(stream), "WY destroy stream");
}

void test_full_journal_on_entry() {
    constexpr int heads = 1;
    const StepInputs in = make_inputs(heads, heads, 1, 9090u);
    PackedHead full{};
    full.hdr.magic = kPackMagic; full.hdr.rank = kMaxRank; full.hdr.j_count = 12;
    for (auto& row : full.group_scale) for (auto& scale : row) scale = 0x3c00u;
    for (auto& slice : full.smooth) for (auto& smooth : slice) smooth = 0x3c00u;
    for (auto& decay : full.decay) decay = 1.0f;
    DevBuf<float> full_s(kPackedHeadFloats), empty_s(kPackedHeadFloats);
    hip_check(hipMemcpy(full_s.p, &full, sizeof(full), hipMemcpyHostToDevice), "upload full journal");
    hip_check(hipMemset(empty_s.p, 0, sizeof(full)), "zero comparison state");
    DevBuf<float> q(in.qkv.size()), a(in.alpha.size()), b(in.beta.size()), dt(in.dt.size()),
                  av(in.a.size()), z(in.z.size()), on(in.o_norm.size()), out(kHeadDim);
    upload(dt.p, in.dt); upload(av.p, in.a); upload(z.p, in.z); upload(on.p, in.o_norm);
    auto run = [&](float* state) {
        upload(q.p, in.qkv); upload(a.p, in.alpha); upload(b.p, in.beta);
        leap_gdn_step(q.p, a.p, b.p, dt.p, av.p, state, z.p, on.p, out.p,
                      kHeadDim, heads, heads, 1, 1e-6f, nullptr, nullptr, 0, 0u, Config{true, 12, 4});
        hip_check(hipDeviceSynchronize(), "full journal sync");
        std::vector<float> result(kHeadDim); download(result, out.p); return result;
    };
    const auto full_out = run(full_s.p);
    const auto empty_out = run(empty_s.p);
    require(full_out == empty_out, "full zero journal commit must preserve output");
    std::vector<float> state(kPackedHeadFloats); download(state, full_s.p);
    verify_packed_invariants(state, heads, 1u);
    std::printf("PASS: full journal committed before append\n");
}

void test_two_wy_prefills_and_checkpoint() {
    constexpr int n_head = 2, k_heads = 2, steps = 20;
    constexpr float norm_eps = 1e-6f;
    Config cfg{true, 8, 4};

    std::mt19937 rng(2025u);
    std::normal_distribution<float> sdist(0.0f, 0.25f);
    std::vector<float> init_s(std::size_t(n_head) * kFp32HeadFloats);
    for (int h = 0; h < n_head; ++h) {
        std::vector<float> u0(kHeadDim), v0(kHeadDim), u1(kHeadDim), v1(kHeadDim);
        for (int i = 0; i < kHeadDim; ++i) {
            u0[i] = std::sin(0.11f * float(i + h + 1));
            v0[i] = std::cos(0.07f * float(i + 2 * h + 1));
            u1[i] = std::cos(0.19f * float(i + 3));
            v1[i] = std::sin(0.13f * float(i + 5));
        }
        for (int j = 0; j < kHeadDim; ++j) {
            for (int i = 0; i < kHeadDim; ++i) {
                init_s[(std::size_t(h) * kHeadDim + j) * kHeadDim + i] =
                    2.5f * u0[j] * v0[i] + 1.2f * u1[j] * v1[i] + 0.05f * sdist(rng);
            }
        }
    }

    const StepInputs prefill = make_inputs(n_head, k_heads, steps, 9103u);
    auto run_prefill = [&](std::vector<double>& state) {
        std::vector<float> q = prefill.qkv, a = prefill.alpha, b = prefill.beta, unused;
        cpu_gdn_step(q, a, b, prefill.dt, prefill.a, state, prefill.z, prefill.o_norm, unused,
                     n_head, k_heads, steps, norm_eps);
    };
    std::vector<double> ref_s(init_s.begin(), init_s.end());
    DevBuf<float> d_fp32(init_s.size()), d_compact(std::size_t(n_head) * kPackedHeadFloats);
    upload(d_fp32.p, init_s);
    leap_gdn_upgrade_from_fp32(d_fp32.p, d_compact.p, n_head, kHeadDim, cfg, nullptr);

    const StepInputs in = make_inputs(n_head, k_heads, steps, 3003u);
    std::vector<float> ref_qkv = in.qkv, ref_a = in.alpha, ref_b = in.beta, ref_out;
    DevBuf<float> d_qkv(in.qkv.size()), d_a(in.alpha.size()), d_b(in.beta.size());
    DevBuf<float> d_dt(in.dt.size()), d_avec(in.a.size()), d_z(in.z.size()), d_on(in.o_norm.size());
    DevBuf<float> d_out(std::size_t(steps) * n_head * kHeadDim);
    upload(d_dt.p, prefill.dt); upload(d_avec.p, prefill.a);
    upload(d_z.p, prefill.z); upload(d_on.p, prefill.o_norm);
    // Re-upload the mutable inputs, not the state: the second GPU prefill
    // must materialize the compact boundary produced by the first.
    for (int chunk = 0; chunk < 2; ++chunk) {
        run_prefill(ref_s);
        upload(d_qkv.p, prefill.qkv); upload(d_a.p, prefill.alpha); upload(d_b.p, prefill.beta);
        leap_gdn_prefill(d_qkv.p, d_a.p, d_b.p, d_dt.p, d_avec.p, d_compact.p, d_z.p, d_on.p, d_out.p,
                         n_head, k_heads, steps, norm_eps, nullptr, cfg);
    }
    cpu_gdn_step(ref_qkv, ref_a, ref_b, in.dt, in.a, ref_s, in.z, in.o_norm, ref_out,
                 n_head, k_heads, steps, norm_eps);

    upload(d_qkv.p, in.qkv);
    upload(d_a.p, in.alpha);
    upload(d_b.p, in.beta);
    upload(d_dt.p, in.dt);
    upload(d_avec.p, in.a);
    upload(d_z.p, in.z);
    upload(d_on.p, in.o_norm);

    leap_gdn_step(d_qkv.p, d_a.p, d_b.p, d_dt.p, d_avec.p, d_compact.p, d_z.p, d_on.p, d_out.p,
                  kHeadDim, n_head, k_heads, steps, norm_eps, nullptr, nullptr, 0, 0u, cfg);
    hip_check(hipDeviceSynchronize(), "WY continuation sync");

    std::vector<float> got_out(d_out.n), raw_s(d_compact.n);
    download(got_out, d_out.p);
    download(raw_s, d_compact.p);
    verify_packed_invariants(raw_s, n_head, 4u);  // 20 % 8 == 4
    const double err = rel_l2_finite(got_out, ref_out);
    leap_gdn_materialize(d_compact.p, d_fp32.p, n_head, kHeadDim, nullptr);
    std::vector<float> materialized(d_fp32.n), expected_state(ref_s.begin(), ref_s.end());
    download(materialized, d_fp32.p);
    const double state_err = rel_l2_finite(materialized, expected_state);
    // A checkpoint after the two prefill codec cycles and the compact continuation
    // must resume from the journal, not just the encoded boundary.
    std::vector<float> checkpoint(raw_s.size());
    leap_gdn_d2h_async(checkpoint.data(), d_compact.p, checkpoint.size() * sizeof(float), nullptr);
    leap_gdn_stream_sync(nullptr);
    DevBuf<float> restored(d_compact.n);
    upload(restored.p, checkpoint);
    auto resume = [&](float* state) {
        upload(d_qkv.p, in.qkv);
        upload(d_a.p, in.alpha);
        upload(d_b.p, in.beta);
        leap_gdn_step(d_qkv.p, d_a.p, d_b.p, d_dt.p, d_avec.p, state, d_z.p, d_on.p, d_out.p,
                      kHeadDim, n_head, k_heads, 4, norm_eps, nullptr, nullptr, 0, 0u, cfg);
        std::vector<float> result(4 * n_head * kHeadDim);
        download(result, d_out.p);
        return result;
    };
    const auto uninterrupted = resume(d_compact.p);
    require(resume(restored.p) == uninterrupted, "restored checkpoint changes continuation output");
    std::vector<float> restored_state(restored.n);
    download(raw_s, d_compact.p);
    download(restored_state, restored.p);
    require(std::memcmp(raw_s.data(), restored_state.data(), raw_s.size() * sizeof(float)) == 0,
            "restored checkpoint changes continuation state");

    std::printf("Two GPU WY prefills -> compact decode -> save/restore: output rel_l2=%.6g state rel_l2=%.6g\n",
                err, state_err);
    require(err <= 0.001002 && state_err <= 0.001942, "Two GPU WY prefills and compact continuation exceed the fidelity gate");
}

void test_tiny_residual_scale() {
    std::vector<float> input(kFp32HeadFloats, 0.0f);
    input[0] = 1e-6f;
    DevBuf<float> src(input.size()), compact(kPackedHeadFloats), dst(input.size());
    upload(src.p, input);
    leap_gdn_upgrade_from_fp32(src.p, compact.p, 1, kHeadDim, Config{true, 12, 0}, nullptr);
    leap_gdn_materialize(compact.p, dst.p, 1, kHeadDim, nullptr);
    hip_check(hipDeviceSynchronize(), "tiny residual sync");
    std::vector<float> result(input.size());
    download(result, dst.p);
    require(result[0] > 0.0f && std::abs(result[0] - input[0]) < 3e-8f,
            "FP16 scale underflow must not erase a representable tiny residual");
    std::printf("PASS: tiny residual survives scale underflow\n");
}

void test_rank_sweep() {
    constexpr int n_head = 2, k_heads = 2, steps = 16;
    constexpr float norm_eps = 1e-6f;
    const std::size_t slot = std::size_t(n_head) * kPackedHeadFloats;

    const StepInputs in = make_inputs(n_head, k_heads, steps, 8181u);
    std::vector<float> ref_qkv = in.qkv, ref_a = in.alpha, ref_b = in.beta, ref_out;
    std::vector<double> ref_s(std::size_t(n_head) * kFp32HeadFloats, 0.0);
    cpu_gdn_step(ref_qkv, ref_a, ref_b, in.dt, in.a, ref_s, in.z, in.o_norm, ref_out,
                 n_head, k_heads, steps, norm_eps);

    double errs[3] = {0.0, 0.0, 0.0};
    const int ranks[3] = {0, 1, 4};
    for (int idx = 0; idx < 3; ++idx) {
        const Config cfg{true, 12, ranks[idx]};
        DevBuf<float> d_qkv(in.qkv.size()), d_a(in.alpha.size()), d_b(in.beta.size());
        DevBuf<float> d_dt(in.dt.size()), d_avec(in.a.size()), d_z(in.z.size()), d_on(in.o_norm.size());
        DevBuf<float> d_s(slot), d_out(std::size_t(steps) * n_head * kHeadDim);
        hip_check(hipMemset(d_s.p, 0, slot * sizeof(float)), "zero s");
        upload(d_qkv.p, in.qkv);
        upload(d_a.p, in.alpha);
        upload(d_b.p, in.beta);
        upload(d_dt.p, in.dt);
        upload(d_avec.p, in.a);
        upload(d_z.p, in.z);
        upload(d_on.p, in.o_norm);
        leap_gdn_step(d_qkv.p, d_a.p, d_b.p, d_dt.p, d_avec.p, d_s.p, d_z.p, d_on.p, d_out.p,
                      kHeadDim, n_head, k_heads, steps, norm_eps, nullptr, nullptr, 0, 0u, cfg);
        hip_check(hipDeviceSynchronize(), "rank sweep sync");
        std::vector<float> got(d_out.n), raw(d_s.n);
        download(got, d_out.p);
        download(raw, d_s.p);
        verify_packed_invariants(raw, n_head, 4u);  // 16 % 12 == 4
        errs[idx] = rel_l2_finite(got, ref_out);
        std::printf("PASS: rank=%d 16-step (1 W=12 commit) output rel_l2=%.6g\n", ranks[idx], errs[idx]);
    }
    require(errs[0] < 4e-3, "rank=0 drift too large");
    require(errs[1] < 2.5e-3, "rank=1 drift too large");
    require(errs[2] < 2.0e-3, "rank=4 drift too large");
    require(errs[2] <= errs[0] * 1.1, "rank=4 must not regress against rank=0");
}

void test_batched_seqs_parity(bool sigmoid) {
    constexpr int n_head = 4, k_heads = 2;
    constexpr int rows0 = 2, rows1 = 1, total_rows = rows0 + rows1;
    constexpr float norm_eps = 1e-6f;
    Config cfg{true, 12, 4};
    cfg.output_sigmoid = sigmoid;

    const StepInputs in = make_inputs(n_head, k_heads, total_rows, 4004u);
    const std::size_t row_n = (2 * std::size_t(k_heads) + n_head) * kHeadDim;
    const std::size_t d_inner = std::size_t(n_head) * kHeadDim;
    const std::size_t slot_floats = std::size_t(n_head) * kPackedHeadFloats;

    DevBuf<float> b_qkv(in.qkv.size()), b_a(in.alpha.size()), b_b(in.beta.size());
    DevBuf<float> d_dt(in.dt.size()), d_avec(in.a.size()), d_z(in.z.size()), d_on(in.o_norm.size());
    DevBuf<float> b_s0(slot_floats), b_s1(slot_floats), b_snap0(slot_floats), b_out(total_rows * d_inner);
    hip_check(hipMemset(b_s0.p, 0, slot_floats * sizeof(float)), "zero b_s0");
    hip_check(hipMemset(b_s1.p, 0, slot_floats * sizeof(float)), "zero b_s1");
    hip_check(hipMemset(b_snap0.p, 0, slot_floats * sizeof(float)), "zero b_snap0");
    upload(b_qkv.p, in.qkv);
    upload(b_a.p, in.alpha);
    upload(b_b.p, in.beta);
    upload(d_dt.p, in.dt);
    upload(d_avec.p, in.a);
    upload(d_z.p, in.z);
    upload(d_on.p, in.o_norm);

    SeqBatch seqs{};
    seqs.n = 2;
    seqs.first[0] = 0; seqs.rows[0] = rows0; seqs.state[0] = b_s0.p; seqs.snap[0] = b_snap0.p;
    seqs.first[1] = rows0; seqs.rows[1] = rows1; seqs.state[1] = b_s1.p; seqs.snap[1] = nullptr;

    leap_gdn_step_seqs(b_qkv.p, b_a.p, b_b.p, d_dt.p, d_avec.p, seqs, d_z.p, d_on.p, b_out.p,
                       kHeadDim, n_head, k_heads, total_rows, norm_eps, nullptr, cfg);
    hip_check(hipDeviceSynchronize(), "seqs sync");

    DevBuf<float> s_qkv(in.qkv.size()), s_a(in.alpha.size()), s_b(in.beta.size());
    DevBuf<float> s_s0(slot_floats), s_s1(slot_floats), s_snap0(slot_floats), s_out(total_rows * d_inner);
    hip_check(hipMemset(s_s0.p, 0, slot_floats * sizeof(float)), "zero s_s0");
    hip_check(hipMemset(s_s1.p, 0, slot_floats * sizeof(float)), "zero s_s1");
    hip_check(hipMemset(s_snap0.p, 0, slot_floats * sizeof(float)), "zero s_snap0");
    upload(s_qkv.p, in.qkv);
    upload(s_a.p, in.alpha);
    upload(s_b.p, in.beta);

    leap_gdn_step(s_qkv.p, s_a.p, s_b.p, d_dt.p, d_avec.p, s_s0.p, d_z.p, d_on.p, s_out.p,
                  kHeadDim, n_head, k_heads, rows0, norm_eps, nullptr, s_snap0.p, 0, 1u, cfg);
    leap_gdn_step(s_qkv.p + rows0 * row_n, s_a.p + rows0 * n_head, s_b.p + rows0 * n_head,
                  d_dt.p, d_avec.p, s_s1.p, d_z.p + rows0 * d_inner, d_on.p, s_out.p + rows0 * d_inner,
                  kHeadDim, n_head, k_heads, rows1, norm_eps, nullptr, nullptr, 0, 0u, cfg);
    hip_check(hipDeviceSynchronize(), "single parity sync");

    std::vector<float> got_b(b_out.n), got_s(s_out.n);
    download(got_b, b_out.p);
    download(got_s, s_out.p);
    require(got_b == got_s, "leap_gdn_step_seqs output must be bit-identical to per-seq leap_gdn_step");

    std::vector<float> hb_snap(slot_floats), hs_snap(slot_floats);
    download(hb_snap, b_snap0.p);
    download(hs_snap, s_snap0.p);
    require(hb_snap == hs_snap, "leap_gdn_step_seqs compact snap mirror must be bit-identical");
    std::printf("PASS: batched leap_gdn_step_seqs bit-exact parity (compact state and snapshot)\n");
}

void test_verifier_graph_masks() {
    constexpr int slots = 8, heads = 1, keys = 1, channels = 3 * kHeadDim;
    constexpr size_t sf = kPackedHeadFloats, pf = channels * 3;
    const Config cfg{true, 16, 4};
    const auto inputs = make_inputs(heads, keys, 2 * slots, 80179u);
    std::vector<float> weights(4 * channels);
    for (size_t j = 0; j < weights.size(); ++j) weights[j] = float(int(j % 13) - 6) / 17.f;
    DevBuf<float> proj(inputs.qkv.size()), conv(weights.size()), dt(heads), a(heads), z(inputs.z.size()), norm(kHeadDim);
    upload(proj.p, inputs.qkv); upload(conv.p, weights); upload(dt.p, inputs.dt);
    upload(a.p, inputs.a); upload(z.p, inputs.z); upload(norm.p, inputs.o_norm);
    struct Arm {
        DevBuf<float> state{slots * sf}, past{slots * pf}, qkv{2 * slots * channels},
            alpha{2 * slots * heads}, beta{2 * slots * heads}, out{2 * slots * kHeadDim},
            ws{leap_gdn_verify_bytes(slots, heads, channels) / sizeof(float)};
    } eager, replay;
    DevBuf<VerifyBatch> plan(1);
    hipStream_t stream;
    hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "mask stream");
    hipGraph_t graph;
    hipGraphExec_t executable;
    hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture mask-independent verifier");
    leap_gdn_verify_layer_device(plan.p, slots, replay.ws.p, proj.p, conv.p, replay.qkv.p,
        replay.alpha.p, replay.beta.p, dt.p, a.p, z.p, norm.p, replay.out.p, heads, keys, 1e-6f, stream, cfg);
    hip_check(hipStreamEndCapture(stream, &graph), "end mask-independent verifier capture");
    hip_check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate mask-independent verifier");
    auto bind = [&](Arm& arm, unsigned mask) {
        VerifyBatch batch;
        batch.n = slots;
        batch.offers = mask;
        for (int i = 0; i < slots; ++i) {
            const int physical = (i + int(mask)) % slots;
            batch.state[i] = arm.state.p + physical * sf;
            batch.past[i] = arm.past.p + physical * pf;
        }
        upload(arm.alpha.p, inputs.alpha); upload(arm.beta.p, inputs.beta);
        hip_check(hipMemsetAsync(arm.state.p, 0, arm.state.n * sizeof(float), stream), "reset mask states");
        hip_check(hipMemsetAsync(arm.past.p, 0, arm.past.n * sizeof(float), stream), "reset mask convolution");
        return batch;
    };
    auto equal = [&](const DevBuf<float>& lhs, const DevBuf<float>& rhs, size_t count) {
        std::vector<float> x(count), y(count);
        download(x, lhs.p); download(y, rhs.p);
        require(std::memcmp(x.data(), y.data(), count * sizeof(float)) == 0, "mask replay output or committed state differs");
    };
    for (unsigned mask = 0; mask < (1u << slots); ++mask) {
        const auto lhs = bind(eager, mask), rhs = bind(replay, mask);
        hip_check(hipMemcpyAsync(plan.p, &rhs, sizeof(rhs), hipMemcpyHostToDevice, stream), "upload current mask and states");
        leap_gdn_verify_layer(lhs, eager.ws.p, proj.p, conv.p, eager.qkv.p, eager.alpha.p, eager.beta.p,
            dt.p, a.p, z.p, norm.p, eager.out.p, heads, keys, 1e-6f, stream, cfg);
        hip_check(hipGraphLaunch(executable, stream), "replay new mask");
        const unsigned kept = mask & 0x5au;
        leap_gdn_verify_keep(lhs, eager.ws.p, kept, heads, keys, stream, cfg);
        leap_gdn_verify_keep(rhs, replay.ws.p, kept, heads, keys, stream, cfg);
        hip_check(hipStreamSynchronize(stream), "finish mask replay");
        equal(eager.out, replay.out, (slots + __builtin_popcount(mask)) * kHeadDim);
        equal(eager.state, replay.state, eager.state.n);
        equal(eager.past, replay.past, eager.past.n);
    }
    hip_check(hipGraphExecDestroy(executable), "destroy mask executable");
    hip_check(hipGraphDestroy(graph), "destroy mask graph");
    hip_check(hipStreamDestroy(stream), "destroy mask stream");
    std::puts("PASS: one verifier graph replays 256 masks with rotated slot pointers and identical committed bytes");
}

void test_multislot_transaction(int slots) {
    if (slots == 8) test_verifier_graph_masks();
    constexpr int heads = 32, keys = 16, channels = (2 * keys + heads) * kHeadDim, inner = heads * kHeadDim;
    constexpr std::size_t sf = heads * kPackedHeadFloats, pf = channels * 3;
    constexpr float eps = 1e-6f;
    const Config cfg{true, 16, 4};
    const auto stride = leap_gdn_verify_bytes(1, heads, channels) / sizeof(float);
    require(leap_gdn_verify_bytes(8, heads, channels) * 30 == 15851520u,
            "eight offers across thirty layers must retain the 15.117 MiB verifier staging bound");
    const auto input = make_inputs(heads, keys, 2 * slots, 38027u);
    std::vector<float> conv(4 * channels);
    for (std::size_t i = 0; i < conv.size(); ++i) conv[i] = float(int(i % 37) - 18) / 31.0f;
    DevBuf<float> dconv(conv.size()), dt(heads), a(heads), norm(kHeadDim);
    upload(dconv.p, conv); upload(dt.p, input.dt); upload(a.p, input.a); upload(norm.p, input.o_norm);
    DevBuf<float> seed_s(slots * sf), seed_p(slots * pf), ws(slots * stride);
    hipStream_t stream;
    hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "transaction stream");

    struct Rows {
        DevBuf<float> proj, qkv, alpha, beta, z, out;
        explicit Rows(int n) : proj(n * channels), qkv(n * channels), alpha(n * heads), beta(n * heads),
                               z(n * inner), out(n * inner) {}
        void load(const StepInputs& f, const std::vector<int>& rows) {
            auto gather = [&](float* dst, const std::vector<float>& src, int width) {
                std::vector<float> packed;
                packed.reserve(rows.size() * width);
                for (int r : rows) packed.insert(packed.end(), src.begin() + r * width, src.begin() + (r + 1) * width);
                upload(dst, packed);
            };
            gather(proj.p, f.qkv, channels); gather(alpha.p, f.alpha, heads);
            gather(beta.p, f.beta, heads); gather(z.p, f.z, inner);
        }
    };
    auto bind = [&](float* s, float* p, unsigned offers) {
        VerifyBatch b;
        b.n = slots;
        b.offers = offers;
        for (int i = 0; i < slots; ++i) { b.state[i] = s + sf * i; b.past[i] = p + pf * i; }
        return b;
    };
    auto run = [&](const VerifyBatch& b, float* scratch, const Rows& r) {
        leap_gdn_verify_layer(b, scratch, r.proj.p, dconv.p, r.qkv.p, r.alpha.p, r.beta.p,
                             dt.p, a.p, r.z.p, norm.p, r.out.p, heads, keys, eps, stream, cfg);
    };
    auto equal = [&](const float* lhs, const float* rhs, std::size_t n, const char* message) {
        std::vector<float> x(n), y(n);
        download(x, lhs); download(y, rhs);
        if (std::memcmp(x.data(), y.data(), n * sizeof(float)) != 0) {
            for (std::size_t i = 0; i < n; ++i) if (std::memcmp(&x[i], &y[i], sizeof(float)) != 0) {
                std::fprintf(stderr, "first mismatch: float %zu, head word %zu, %a vs %a\n",
                             i, i % kPackedHeadFloats, x[i], y[i]);
                break;
            }
            require(false, message);
        }
    };
    auto copy = [&](float* dst, const float* src, std::size_t n) {
        hip_check(hipMemcpyAsync(dst, src, n * sizeof(float), hipMemcpyDeviceToDevice, stream), "state seed copy");
    };
    auto sync = [&] { hip_check(hipStreamSynchronize(stream), "transaction sync"); };
    std::vector<int> anchors, seconds;
    for (int i = 0; i < slots; ++i) { anchors.push_back(2 * i); seconds.push_back(2 * i + 1); }
    Rows seeds(slots);
    const auto init = bind(seed_s.p, seed_p.p, 0);
    // Stagger the initial journal by one so adjacent groups hit the
    // boundary on different rows. Exercise normal and boundary drafts.
    auto seed = [&](int steps) {
        hip_check(hipMemsetAsync(seed_s.p, 0, seed_s.n * sizeof(float), stream), "reset seed state");
        hip_check(hipMemsetAsync(seed_p.p, 0, seed_p.n * sizeof(float), stream), "reset seed conv");
        sync();
        for (int i = 0; i < steps; ++i) {
            seeds.load(input, (i & 1) ? seconds : anchors);
            auto prefix = init;
            if (i == steps - 1) prefix.n = (slots + 1) / 2;
            run(prefix, nullptr, seeds);
            sync();
        }
    };

    // Check the projected batch against a dense oracle, not just against
    // another invocation of the same kernel. Slot zero takes 16 rows here.
    std::vector<float> qref(16 * channels), aref(16 * heads), bref(16 * heads), zref(16 * inner), oref;
    std::vector<double> sref(heads * kFp32HeadFloats, 0.0);
    std::vector<float> carry(pf, 0.0f);
    for (int i = 0; i < 16; ++i) {
        const int row = i == 15 ? 0 : (i & 1);
        for (int c = 0; c < channels; ++c) {
            float* p = carry.data() + 3 * c;
            const float* w = conv.data() + 4 * c;
            const float x = input.qkv[row * channels + c];
            const float y = std::fma(x, w[3], std::fma(p[2], w[2], std::fma(p[1], w[1], p[0] * w[0])));
            qref[i * channels + c] = y / (1.0f + std::exp(-y));
            p[0] = p[1]; p[1] = p[2]; p[2] = x;
        }
        std::copy_n(input.alpha.begin() + row * heads, heads, aref.begin() + i * heads);
        std::copy_n(input.beta.begin() + row * heads, heads, bref.begin() + i * heads);
        std::copy_n(input.z.begin() + row * inner, inner, zref.begin() + i * inner);
    }
    cpu_gdn_step(qref, aref, bref, input.dt, input.a, sref, zref, input.o_norm, oref, heads, keys, 16, eps);

    auto transaction = [&](unsigned offers, int outcome, bool oracle) {
        // Clear only the first offer in each boundary group. They model
        // rejection and EOS/cancel respectively, both keeping the anchor.
        unsigned rejected = offers & ((1u << (slots / 2)) - 1);
        unsigned ended = offers & ~((1u << (slots / 2)) - 1);
        const unsigned kept = outcome == 0 ? 0u : outcome == 2 ? offers :
            offers & ~(rejected & -rejected) & ~(ended & -ended);
        std::vector<int> packed, anchor_at(slots), second_at(slots, -1), accepted_rows, accepted_slots;
        for (int i = 0; i < slots; ++i) {
            anchor_at[i] = packed.size(); packed.push_back(anchors[i]);
            if ((offers >> i) & 1u) { second_at[i] = packed.size(); packed.push_back(seconds[i]); }
            if ((kept >> i) & 1u) { accepted_rows.push_back(seconds[i]); accepted_slots.push_back(i); }
        }
        Rows eager(packed.size()), graph(packed.size()), base(slots), tail(accepted_slots.size());
        Rows next_base(slots), next_spec(slots), next_graph(slots);
        eager.load(input, packed); graph.load(input, packed); base.load(input, anchors); tail.load(input, accepted_rows);
        next_base.load(input, seconds); next_spec.load(input, seconds); next_graph.load(input, seconds);
        DevBuf<float> s0(seed_s.n), s1(seed_s.n), s2(seed_s.n), p0(seed_p.n), p1(seed_p.n), p2(seed_p.n);
        copy(s0.p, seed_s.p, s0.n); copy(s1.p, seed_s.p, s1.n); copy(s2.p, seed_s.p, s2.n);
        copy(p0.p, seed_p.p, p0.n); copy(p1.p, seed_p.p, p1.n); copy(p2.p, seed_p.p, p2.n);
        const auto b0 = bind(s0.p, p0.p, 0), b1 = bind(s1.p, p1.p, offers), b2 = bind(s2.p, p2.p, offers);
        hip_check(hipMemsetAsync(ws.p, 0x5a, ws.n * sizeof(float), stream), "poison offer scratch");
        run(b0, nullptr, base);
        run(b1, offers ? ws.p : nullptr, eager);
        sync();
        equal(s0.p, s1.p, s0.n, "before keep, state must be the anchor checkpoint in every slot");
        equal(p0.p, p1.p, p0.n, "before keep, convolution must be the anchor checkpoint in every slot");
        if (oracle) {
            std::vector<float> got_o(inner), got_s(sref.size()), ref_s(sref.begin(), sref.end());
            const std::vector<float> ref_o(oref.end() - inner, oref.end());
            DevBuf<float> dense(sref.size());
            leap_gdn_materialize(s1.p, dense.p, heads, kHeadDim, stream);
            sync();
            download(got_o, eager.out.p);
            download(got_s, dense.p);
            const auto oerr = rel_l2_finite(got_o, ref_o), serr = rel_l2_finite(got_s, ref_s);
            std::printf("C=%d projected W16 oracle: %.6g / %.6g\n", slots, oerr, serr);
            require(oerr <= 0.001002 && serr <= 0.001942, "projected W16 output or state exceeds fidelity gate");
        }
        for (int i = 0; i < slots; ++i)
            equal(base.out.p + i * inner, eager.out.p + anchor_at[i] * inner, inner, "anchor output parity");
        const auto used = std::size_t(__builtin_popcount(offers)) * stride;
        if (used < ws.n) {
            std::vector<std::uint32_t> guard(ws.n - used);
            hip_check(hipMemcpy(guard.data(), ws.p + used, guard.size() * sizeof(float), hipMemcpyDeviceToHost), "scratch guard");
            require(std::all_of(guard.begin(), guard.end(), [](auto word) { return word == 0x5a5a5a5au; }),
                    "no-offer slots must not write workspace");
        }
        // Settle two independently addressed layers in one launch and compare
        // each with the ordinary per-layer transaction below.
        const std::size_t layer_floats = sf + pf;
        DevBuf<float> layer_data(slots * 2 * layer_floats), layer_ws(2 * ws.n);
        VerifyBatch layered{};
        layered.n = slots;
        layered.offers = offers;
        for (int i = 0; i < slots; ++i) {
            layered.past[i] = layer_data.p + i * 2 * layer_floats;
            layered.state[i] = layered.past[i] + pf;
            for (int layer = 0; layer < 2; ++layer) {
                copy(layered.past[i] + layer * layer_floats, p1.p + i * pf, pf);
                copy(layered.state[i] + layer * layer_floats, s1.p + i * sf, sf);
            }
        }
        copy(layer_ws.p, ws.p, ws.n);
        copy(layer_ws.p + ws.n, ws.p, ws.n);
        hipGraph_t layer_graph;
        hipGraphExec_t layer_exec;
        hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "capture layered keep");
        leap_gdn_verify_keep_layers(layered, layer_ws.p, kept, heads, keys, 2,
                                    layer_floats, ws.n, stream, cfg);
        hip_check(hipStreamEndCapture(stream, &layer_graph), "end layered keep capture");
        hip_check(hipGraphInstantiate(&layer_exec, layer_graph, nullptr, nullptr, 0), "instantiate layered keep");
        hip_check(hipGraphLaunch(layer_exec, stream), "replay layered keep");
        leap_gdn_verify_keep(b1, ws.p, kept, heads, keys, stream, cfg);
        if (kept) {
            VerifyBatch accepted;
            accepted.n = accepted_slots.size();
            for (int i = 0; i < accepted.n; ++i) {
                accepted.past[i] = b0.past[accepted_slots[i]];
                accepted.state[i] = b0.state[accepted_slots[i]];
            }
            run(accepted, nullptr, tail);
        }
        sync();
        for (std::size_t i = 0; i < accepted_slots.size(); ++i)
            equal(tail.out.p + i * inner, eager.out.p + second_at[accepted_slots[i]] * inner,
                  inner, "accepted proposal output parity");
        equal(s0.p, s1.p, s0.n, "mixed keep must match non-speculative packed state bit-for-bit");
        equal(p0.p, p1.p, p0.n, "mixed keep must match non-speculative convolution bit-for-bit");
        hip_check(hipGraphExecDestroy(layer_exec), "destroy layered keep executable");
        hip_check(hipGraphDestroy(layer_graph), "destroy layered keep graph");
        for (int i = 0; i < slots; ++i) for (int layer = 0; layer < 2; ++layer) {
            equal(layered.state[i] + layer * layer_floats, s1.p + i * sf, sf,
                  "batched-layer keep state differs from per-layer keep");
            equal(layered.past[i] + layer * layer_floats, p1.p + i * pf, pf,
                  "batched-layer keep convolution differs from per-layer keep");
        }

        auto gbody = [&] {
            run(b2, offers ? ws.p : nullptr, graph);
            leap_gdn_verify_keep(b2, ws.p, kept, heads, keys, stream, cfg);
            run(bind(s2.p, p2.p, 0), nullptr, next_graph);
        };
        hipGraph_t capture;
        hipGraphExec_t executable;
        hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "capture mixed transaction");
        gbody();
        hip_check(hipStreamEndCapture(stream, &capture), "end mixed capture");
        hip_check(hipGraphInstantiate(&executable, capture, nullptr, nullptr, 0), "instantiate mixed capture");
        hip_check(hipGraphLaunch(executable, stream), "replay mixed capture");
        run(b0, nullptr, next_base);
        run(bind(s1.p, p1.p, 0), nullptr, next_spec);
        sync();
        equal(eager.out.p, graph.out.p, graph.out.n, "eager and graph verifier outputs differ");
        equal(next_base.out.p, next_spec.out.p, next_base.out.n, "next output after mixed outcomes differs");
        equal(next_base.out.p, next_graph.out.p, next_base.out.n, "next graph output after mixed outcomes differs");
        equal(s0.p, s1.p, s0.n, "eager next state differs from non-speculative state");
        equal(s0.p, s2.p, s0.n, "graph next state differs from non-speculative state");
        equal(p0.p, p2.p, p0.n, "graph next conv history differs from non-speculative state");
        hip_check(hipGraphExecDestroy(executable), "destroy transaction exec");
        hip_check(hipGraphDestroy(capture), "destroy transaction graph");
    };
    // A one-slot transaction exercises every pre-anchor journal phase. The
    // wider cohorts retain mixed-outcome checks on ordinary and boundary rows.
    const int phases = slots == 1 ? kMaxWindow : 2;
    for (int phase = 0; phase < phases; ++phase) {
        const int steps = slots == 1 ? phase : (phase == 0 ? 6 : 15);
        seed(steps);
        for (int count = 0; count <= slots; ++count) {
            const unsigned offers = (1u << count) - 1;
            for (int outcome : {0, 1, 2})
                transaction(offers, outcome, steps == 15 && count == slots && outcome == 1);
        }
    }
    hip_check(hipStreamDestroy(stream), "destroy transaction stream");
    std::printf("PASS: C=%d W16 mixed anchor/proposal commits, cancel/EOS/reject/no-offer, scratch guard and graph parity\n", slots);
}

template<int heads>
void test_chain_transaction(int slots, bool fingerprint) {
    constexpr int keys = heads / 2, channels = (2 * keys + heads) * kHeadDim, inner = heads * kHeadDim;
    constexpr int pf = 3 * channels, sf = heads * kPackedHeadFloats, lf = pf + sf;
    constexpr int max_rows = 2 * VerifyBatch::kMax;
    constexpr float eps = 1e-6f;
    const Config cfg{true, kMaxWindow, kMaxRank};
    const auto stride = leap_gdn_verify_bytes(VerifyBatch::kMax, heads, channels) / sizeof(float);
    const auto total = leap_gdn_verify_bytes_v2(1, heads, channels) / sizeof(float);
    require(leap_gdn_verify_bytes_v2(30, 32, 8192) == 20908032u, "Sage v2 arena budget");
    const auto inputs = make_inputs(heads, keys, max_rows, 77337u);
    std::vector<float> weights(4 * channels);
    for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = float(int(i % 37) - 18) / 31.0f;
    DevBuf<float> proj(inputs.qkv.size()), conv(weights.size()), dt(heads), a(heads), z(inputs.z.size()), norm(kHeadDim);
    upload(proj.p, inputs.qkv); upload(conv.p, weights); upload(dt.p, inputs.dt);
    upload(a.p, inputs.a); upload(z.p, inputs.z); upload(norm.p, inputs.o_norm);
    struct Arm {
        DevBuf<float> state, q{max_rows * channels}, alpha{max_rows * heads}, beta{max_rows * heads},
            out{max_rows * inner}, ws;
        Arm(int slots, std::size_t workspace) : state(slots * lf), ws(workspace) {}
    } oracle(slots, 0), eager(slots, total), replay(slots, total);
    DevBuf<float> checkpoint(slots * lf), next_eager(inner), next_replay(inner), next_oracle(inner);
    DevBuf<VerifyBatch> plan(1);
    hipStream_t stream;
    hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "chain stream");
    auto sync = [&] { hip_check(hipStreamSynchronize(stream), "chain sync"); };
    auto copy = [&](float* dst, const float* src, std::size_t n) {
        hip_check(hipMemcpyAsync(dst, src, n * sizeof(float), hipMemcpyDeviceToDevice, stream), "chain D2D");
    };
    auto reset_gates = [&](Arm& arm) {
        hip_check(hipMemcpyAsync(arm.alpha.p, inputs.alpha.data(), arm.alpha.n * sizeof(float),
            hipMemcpyHostToDevice, stream), "chain alpha");
        hip_check(hipMemcpyAsync(arm.beta.p, inputs.beta.data(), arm.beta.n * sizeof(float),
            hipMemcpyHostToDevice, stream), "chain beta");
    };
    auto bind = [&](Arm& arm, unsigned offers, int rotation) {
        VerifyBatch batch{slots, offers};
        for (int i = 0; i < slots; ++i) {
            batch.past[i] = arm.state.p + ((i + rotation) % slots) * lf;
            batch.state[i] = batch.past[i] + pf;
        }
        return batch;
    };
    auto ordinary = [&](Arm& arm, float* past, int row, float* output) {
        VerifyBatch one{};
        one.n = 1;
        one.past[0] = past;
        one.state[0] = past + pf;
        leap_gdn_verify_layer(one, nullptr, proj.p + row * channels, conv.p, arm.q.p + row * channels,
            arm.alpha.p + row * heads, arm.beta.p + row * heads, dt.p, a.p, z.p + row * inner,
            norm.p, output, heads, keys, eps, stream, cfg);
    };
    auto virtual_heads = [&](Arm& arm) { return reinterpret_cast<PackedHead*>(arm.ws.p + stride); };
    hipGraph_t graph;
    hipGraphExec_t executable;
    hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "chain graph capture");
    leap_gdn_verify_layer_device_v2(plan.p, slots, replay.ws.p, virtual_heads(replay), proj.p, conv.p,
        replay.q.p, replay.alpha.p, replay.beta.p, dt.p, a.p, z.p, norm.p, replay.out.p, heads, keys, eps, stream, cfg);
    hip_check(hipStreamEndCapture(stream, &graph), "chain graph end");
    hip_check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "chain graph instantiate");
    std::vector<float> lhs, rhs;
    std::uint64_t digest = 14695981039346656037ull;
    auto equal = [&](const float* x, const float* y, std::size_t n, const char* message, int phase, unsigned offers, unsigned kept) {
        lhs.resize(n); rhs.resize(n);
        download(lhs, x); download(rhs, y);
        if (std::memcmp(lhs.data(), rhs.data(), n * sizeof(float)) != 0) {
            std::size_t i = 0;
            while (std::memcmp(&lhs[i], &rhs[i], sizeof(float)) == 0) ++i;
            std::fprintf(stderr, "C=%d phase=%d offers=%04x keep=%04x word=%zu: %a != %a\n",
                         slots, phase, offers, kept, i, lhs[i], rhs[i]);
            require(false, message);
        }
        if (fingerprint) {
            const auto* bytes = reinterpret_cast<const unsigned char*>(lhs.data());
            for (std::size_t i = 0; i < n * sizeof(float); ++i) digest = (digest ^ bytes[i]) * 1099511628211ull;
        }
    };
    // Build nonzero packed residuals first, then append 0..15 journal rows.
    // Per-slot phase skew also makes simultaneous virtual encodes read distinct data.
    DevBuf<float> seeds(kMaxWindow * checkpoint.n);
    auto seed = [&](int phase, int slot) { return seeds.p + (phase * slots + slot) * lf; };
    hip_check(hipMemsetAsync(oracle.state.p, 0, oracle.state.n * sizeof(float), stream), "chain seed reset");
    for (int row = 0; row < 2 * kMaxWindow - 1; ++row) {
        reset_gates(oracle);
        VerifyBatch all = bind(oracle, 0, 0);
        leap_gdn_verify_layer(all, nullptr, proj.p, conv.p, oracle.q.p, oracle.alpha.p, oracle.beta.p,
            dt.p, a.p, z.p, norm.p, oracle.out.p, heads, keys, eps, stream, cfg);
        if (row >= kMaxWindow - 1) copy(seed(row - (kMaxWindow - 1), 0), oracle.state.p, oracle.state.n);
    }
    // Save the state after each ordinary row once; reuse these byte-exact
    // checkpoints for every possible kept prefix of the same chain.
    DevBuf<float> sequential(max_rows * lf);
    const int max_drafts = std::min(3 * slots, VerifyBatch::kMax);
    for (int phase = 0; phase < kMaxWindow; ++phase) for (int pattern = 0;
         pattern < (phase == 14 ? 5 + max_drafts : 4); ++pattern) {
        const int k = std::min(pattern, 3);
        // At phase 14 the offered prefix can cross the W16 boundary.
        // Sweep every total draft budget there, including the all-anchor case.
        const int target = pattern - 4;
        const int rotation = (phase + pattern) % slots;
        const int leading = target < 0 ? k : std::min(target, 3);
        unsigned offers = leading;
        int budget = (target < 0 ? VerifyBatch::kMax : target) - leading, rows = 1 + leading;
        int row0[VerifyBatch::kMax]{};
        for (int i = 1; i < slots; ++i) {
            row0[i] = rows;
            // k=2, C>=4 saturates all four virtual slots at phase 14;
            // k=3 also interleaves masks containing 0, 1, 2 and 3.
            const int wanted = target >= 0 ? 3 : (k == 2 ? 2 : (k + i) % 4);
            const int n = std::min(budget, wanted);
            offers |= unsigned(n) << (2 * i);
            budget -= n;
            rows += 1 + n;
        }
        auto o = bind(oracle, 0, rotation), e = bind(eager, offers, rotation), g = bind(replay, offers, rotation);
        for (int i = 0; i < slots; ++i) {
            const int p = k == 2 ? phase : (phase + i) % kMaxWindow;
            const float* src = seed(p, i);
            // Test never-initialized engine slots as well as a nonzero phase-0 checkpoint.
            if (phase == 0 && k == 0) {
                hip_check(hipMemsetAsync(o.past[i], 0, lf * sizeof(float), stream), "org fresh slot");
                hip_check(hipMemsetAsync(e.past[i], 0, lf * sizeof(float), stream), "eager fresh slot");
                hip_check(hipMemsetAsync(g.past[i], 0, lf * sizeof(float), stream), "graph fresh slot");
            } else {
                copy(o.past[i], src, lf); copy(e.past[i], src, lf); copy(g.past[i], src, lf);
            }
        }
        hip_check(hipMemsetAsync(eager.ws.p, 0x5a, eager.ws.n * sizeof(float), stream), "poison chain workspace");
        hip_check(hipMemsetAsync(replay.ws.p, 0x69, replay.ws.n * sizeof(float), stream), "poison graph workspace");
        reset_gates(oracle); reset_gates(eager); reset_gates(replay);
        for (int i = 0; i < slots; ++i) {
            for (int j = 0; j <= int((offers >> (2 * i)) & 3u); ++j) {
                const int r = row0[i] + j;
                ordinary(oracle, o.past[i], r, oracle.out.p + r * inner);
                copy(sequential.p + r * lf, o.past[i], lf);
            }
            copy(checkpoint.p + ((i + rotation) % slots) * lf, sequential.p + row0[i] * lf, lf);
        }
        leap_gdn_verify_layer_v2(e, eager.ws.p, virtual_heads(eager), proj.p, conv.p, eager.q.p,
            eager.alpha.p, eager.beta.p, dt.p, a.p, z.p, norm.p, eager.out.p, heads, keys, eps, stream, cfg);
        hip_check(hipMemcpyAsync(plan.p, &g, sizeof(g), hipMemcpyHostToDevice, stream), "install v2 device plan");
        hip_check(hipGraphLaunch(executable, stream), "chain graph replay");
        sync();
        equal(eager.out.p, oracle.out.p, rows * inner, "every eager draft must match ordinary decode", phase, offers, 0);
        equal(replay.out.p, oracle.out.p, rows * inner, "every captured draft must match ordinary decode", phase, offers, 0);
        require(std::all_of(lhs.begin(), lhs.end(), [](float x) { return std::isfinite(x); }),
                "valid anchor/draft produced a non-finite output");
        equal(eager.state.p, checkpoint.p, checkpoint.n, "draft writes escaped the eager arena", phase, offers, 0);
        equal(replay.state.p, checkpoint.p, checkpoint.n, "draft writes escaped the captured arena", phase, offers, 0);
        for (int limit = 0; limit <= 5; ++limit) {
            // Reject, partial prefixes, all-keep, then mixed prefixes and cancel.
            unsigned kept = 0;
            for (int i = 0; i < slots; ++i) {
                const int prefix = limit == 5 ? 0 : limit == 4 ? (phase + i) % 4 : limit;
                const int n = std::min(prefix, int((offers >> (2 * i)) & 3u));
                kept |= unsigned(n) << (2 * i);
                copy(o.past[i], sequential.p + (row0[i] + n) * lf, lf);
            }
            copy(eager.state.p, checkpoint.p, checkpoint.n); copy(replay.state.p, checkpoint.p, checkpoint.n);
            if (limit != 5) {
                leap_gdn_verify_keep_layers_v2(e, eager.ws.p, kept, heads, keys, 1, lf, stride, stream, cfg);
                leap_gdn_verify_keep_layers_v2(g, replay.ws.p, kept, heads, keys, 1, lf, stride, stream, cfg);
            }
            sync();
            equal(eager.state.p, oracle.state.p, oracle.state.n, "eager settle bytes differ", phase, offers, kept);
            equal(replay.state.p, oracle.state.p, oracle.state.n, "captured transaction settle bytes differ", phase, offers, kept);
            reset_gates(oracle); reset_gates(eager); reset_gates(replay);
            ordinary(oracle, o.past[0], max_rows - 1, next_oracle.p);
            ordinary(eager, e.past[0], max_rows - 1, next_eager.p);
            ordinary(replay, g.past[0], max_rows - 1, next_replay.p);
            sync();
            equal(next_eager.p, next_oracle.p, inner, "eager next decode differs", phase, offers, kept);
            equal(next_replay.p, next_oracle.p, inner, "captured next decode differs", phase, offers, kept);
        }
    }
    if (slots == 4) {
        // Reuse the same four virtual slots at all 30 distinct layers. A
        // different journal phase per layer catches residue from a previous
        // encode and wrong layer/record addressing during one captured keep.
        constexpr int layers = 30;
        constexpr unsigned offers = 0xaau, kept = 0x92u;  // [2,0,1,2]
        const auto wg = leap_gdn_verify_bytes_v2(layers, heads, channels) / sizeof(float);
        DevBuf<float> state(slots * layers * lf), want(state.n), arena(wg);
        auto* scratch = reinterpret_cast<PackedHead*>(arena.p + layers * stride);
        std::vector<VerifyBatch> plans(layers);
        for (int l = 0; l < layers; ++l) {
            auto& current = plans[l];
            current = VerifyBatch{slots, offers};
            for (int i = 0; i < slots; ++i) {
                const auto offset = (i * layers + l) * lf;
                const auto* src = seed(12 + (l + i) % 4, i);
                current.past[i] = state.p + offset;
                current.state[i] = current.past[i] + pf;
                copy(current.past[i], src, lf);
                copy(want.p + offset, src, lf);
            }
            reset_gates(oracle);
            for (int i = 0; i < slots; ++i)
                for (int j = 0; j <= int((kept >> (2 * i)) & 3u); ++j)
                    ordinary(oracle, want.p + (i * layers + l) * lf, 3 * i + j, oracle.out.p + (3 * i + j) * inner);
        }
        DevBuf<VerifyBatch> layer_plans(layers);
        DevBuf<float> raw_alpha(replay.alpha.n), raw_beta(replay.beta.n);
        sync();
        upload(layer_plans.p, plans);
        upload(raw_alpha.p, inputs.alpha); upload(raw_beta.p, inputs.beta);
        hipGraph_t layered_graph;
        hipGraphExec_t layered_exec;
        hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "30-layer capture");
        for (int l = 0; l < layers; ++l) {
            copy(replay.alpha.p, raw_alpha.p, raw_alpha.n);
            copy(replay.beta.p, raw_beta.p, raw_beta.n);
            leap_gdn_verify_layer_device_v2(layer_plans.p + l, slots, arena.p + l * stride, scratch,
                proj.p, conv.p, replay.q.p, replay.alpha.p, replay.beta.p, dt.p, a.p, z.p, norm.p,
                replay.out.p, heads, keys, eps, stream, cfg);
        }
        leap_gdn_verify_keep_layers_v2(plans.front(), arena.p, kept, heads, keys, layers, lf, stride, stream, cfg);
        hip_check(hipStreamEndCapture(stream, &layered_graph), "30-layer end capture");
        hip_check(hipGraphInstantiate(&layered_exec, layered_graph, nullptr, nullptr, 0), "30-layer instantiate");
        hip_check(hipGraphLaunch(layered_exec, stream), "30-layer replay");
        sync();
        equal(state.p, want.p, state.n, "30-layer captured verify and settle differs", -1, offers, kept);
        hip_check(hipGraphExecDestroy(layered_exec), "30-layer executable destroy");
        hip_check(hipGraphDestroy(layered_graph), "30-layer graph destroy");
        std::puts("PASS: one captured 30-layer v2 settle with shared four-slot virtual scratch");
    }
    hip_check(hipGraphExecDestroy(executable), "destroy chain executable");
    hip_check(hipGraphDestroy(graph), "destroy chain graph");
    hip_check(hipStreamDestroy(stream), "destroy chain stream");
    std::printf("PASS: chain C=%d phases=0..15 k=0..3, all feasible R, finite byte-exact outputs/prefixes/next rows, rotated graph plans\n", slots);
    if (fingerprint) std::printf("chain-bytes C=%d %016llx\n", slots, static_cast<unsigned long long>(digest));
}

void test_snap_rollback_across_window_commit() {
    constexpr int n_head = 2, k_heads = 2;
    constexpr float norm_eps = 1e-6f;
    Config cfg{true, 4, 4};
    const std::size_t slot_floats = std::size_t(n_head) * kPackedHeadFloats;
    const std::size_t row_n = (2 * std::size_t(k_heads) + n_head) * kHeadDim;
    const std::size_t d_inner = std::size_t(n_head) * kHeadDim;

    const StepInputs prefix = make_inputs(n_head, k_heads, 3, 5005u);
    const StepInputs spec = make_inputs(n_head, k_heads, 2, 6006u);
    const StepInputs next_tok = make_inputs(n_head, k_heads, 1, 7007u);

    DevBuf<float> d_dt(prefix.dt.size()), d_avec(prefix.a.size()), d_on(prefix.o_norm.size());
    upload(d_dt.p, prefix.dt);
    upload(d_avec.p, prefix.a);
    upload(d_on.p, prefix.o_norm);

    auto run_steps = [&](DevBuf<float>& state, const StepInputs& in, int rows,
                         float* snap, unsigned snaps, std::vector<float>& out_host) {
        DevBuf<float> dq(in.qkv.size()), da(in.alpha.size()), db(in.beta.size()), dz(in.z.size());
        DevBuf<float> dout(std::size_t(rows) * d_inner);
        upload(dq.p, in.qkv);
        upload(da.p, in.alpha);
        upload(db.p, in.beta);
        upload(dz.p, in.z);
        leap_gdn_step(dq.p, da.p, db.p, d_dt.p, d_avec.p, state.p, dz.p, d_on.p, dout.p,
                      kHeadDim, n_head, k_heads, rows, norm_eps, nullptr, snap, 0, snaps, cfg);
        hip_check(hipDeviceSynchronize(), "run_steps sync");
        out_host.resize(dout.n);
        download(out_host, dout.p);
    };

    DevBuf<float> sA(slot_floats), snapA(slot_floats), sB(slot_floats);
    hip_check(hipMemset(sA.p, 0, slot_floats * sizeof(float)), "zero sA");
    hip_check(hipMemset(snapA.p, 0, slot_floats * sizeof(float)), "zero snapA");
    hip_check(hipMemset(sB.p, 0, slot_floats * sizeof(float)), "zero sB");

    std::vector<float> tmp_out, outA, outB;
    run_steps(sA, prefix, 2, nullptr, 0u, tmp_out);
    run_steps(sA, spec, 2, snapA.p, 1u, tmp_out);
    std::vector<float> host_sA(slot_floats), host_snapA(slot_floats);
    download(host_sA, sA.p);
    download(host_snapA, snapA.p);
    verify_packed_invariants(host_sA, n_head, 0u);
    verify_packed_invariants(host_snapA, n_head, 3u);

    hip_check(hipMemcpy(sA.p, snapA.p, slot_floats * sizeof(float), hipMemcpyDeviceToDevice), "restore snap");
    run_steps(sA, next_tok, 1, nullptr, 0u, outA);

    StepInputs spec_row0 = spec;
    spec_row0.qkv.resize(row_n);
    spec_row0.alpha.resize(n_head);
    spec_row0.beta.resize(n_head);
    spec_row0.z.resize(d_inner);
    run_steps(sB, prefix, 2, nullptr, 0u, tmp_out);
    run_steps(sB, spec_row0, 1, nullptr, 0u, tmp_out);
    run_steps(sB, next_tok, 1, nullptr, 0u, outB);

    require(outA == outB, "snap rollback across window commit must be bit-identical");
    std::printf("PASS: snap mirror + rollback across window commit bit-exact\n");
}

void test_verify_graph_snapshots(int rows) {
    constexpr int heads = 4, keys = 2, prefix = 10;
    constexpr auto slot = heads * kPackedHeadFloats;
    constexpr auto matrix = heads * kFp32HeadFloats;
    constexpr std::size_t inner = heads * kHeadDim, width = (heads + 2 * keys) * kHeadDim;
    constexpr std::size_t stride = slot + 8;
    const Config cfg{true, 12, 4};
    constexpr float eps = 1e-6f;
    const auto in = make_inputs(heads, keys, prefix + rows, 1001u);
    DevBuf<float> q(in.qkv.size()), a(in.alpha.size()), b(in.beta.size()),
                  dt(in.dt.size()), av(in.a.size()), z(in.z.size()), on(in.o_norm.size()),
                  state(slot), seed(slot), snaps(3 * stride), out(in.z.size()), mat(matrix);
    upload(q.p, in.qkv); upload(a.p, in.alpha); upload(b.p, in.beta);
    upload(dt.p, in.dt); upload(av.p, in.a); upload(z.p, in.z); upload(on.p, in.o_norm);
    hipStream_t stream;
    hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "verify stream");
    hip_check(hipMemsetAsync(state.p, 0, slot * sizeof(float), stream), "verify zero state");
    auto step = [&](int start, int count, float* snap, unsigned mask) {
        leap_gdn_step(q.p + start * width, a.p + start * heads, b.p + start * heads, dt.p, av.p,
                      state.p, z.p + start * inner, on.p, out.p + start * inner,
                      kHeadDim, heads, keys, count, eps, stream, snap, stride, mask, cfg);
    };
    step(0, prefix, nullptr, 0);
    hip_check(hipMemcpyAsync(seed.p, state.p, slot * sizeof(float), hipMemcpyDeviceToDevice, stream), "verify seed");
    hip_check(hipStreamSynchronize(stream), "verify seed sync");

    hipGraph_t graph;
    hipGraphExec_t exec;
    hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "verify begin capture");
    step(prefix, rows, snaps.p, 0b11u | (1u << (rows - 1)));  // before, at, and after commit
    hip_check(hipStreamEndCapture(stream, &graph), "verify end capture");
    hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "verify instantiate");
    for (int replay = 0; replay < 2; ++replay) {
        upload(q.p + prefix * width, std::vector<float>(in.qkv.begin() + prefix * width, in.qkv.end()));
        upload(a.p + prefix * heads, std::vector<float>(in.alpha.begin() + prefix * heads, in.alpha.end()));
        upload(b.p + prefix * heads, std::vector<float>(in.beta.begin() + prefix * heads, in.beta.end()));
        hip_check(hipMemcpyAsync(state.p, seed.p, slot * sizeof(float), hipMemcpyDeviceToDevice, stream), "restore seed");
        hip_check(hipMemsetAsync(snaps.p, 0, snaps.n * sizeof(float), stream), "clear snap slots");
        hip_check(hipGraphLaunch(exec, stream), "verify replay");
        hip_check(hipStreamSynchronize(stream), "verify replay sync");

        auto compare = [&](int count, const float* compact, std::uint32_t pending) {
            auto rq = in.qkv, ra = in.alpha, rb = in.beta;
            std::vector<double> rs(matrix, 0.0);
            std::vector<float> expected;
            cpu_gdn_step(rq, ra, rb, in.dt, in.a, rs, in.z, in.o_norm, expected, heads, keys, count, eps);
            std::vector<float> raw(slot), actual(matrix), got_out(count * inner);
            download(raw, compact);
            verify_packed_invariants(raw, heads, pending);
            leap_gdn_materialize(compact, mat.p, heads, kHeadDim, stream);
            hip_check(hipStreamSynchronize(stream), "verify materialize");
            download(actual, mat.p);
            download(got_out, out.p);
            const std::vector<float> expected_state(rs.begin(), rs.end());
            // Compare only the verify rows, so prefix outputs cannot dilute the metric.
            got_out.erase(got_out.begin(), got_out.begin() + prefix * inner);
            expected.erase(expected.begin(), expected.begin() + prefix * inner);
            const double o_err = rel_l2_finite(got_out, expected), s_err = rel_l2_finite(actual, expected_state);
            if (replay == 0) std::printf("n=%d graph verify through row %d: output rel_l2=%.6g state rel_l2=%.6g\n",
                                         rows, count - prefix, o_err, s_err);
            require(o_err <= 0.001002 && s_err <= 0.001942, "captured verify output and snapshot state drift");
        };
        compare(prefix + 1, snaps.p, 11);
        compare(prefix + 2, snaps.p + stride, 0);
        compare(prefix + rows, snaps.p + 2 * stride, rows - 2);
        compare(prefix + rows, state.p, rows - 2);
    }
    hip_check(hipGraphExecDestroy(exec), "verify destroy executable graph");
    hip_check(hipGraphDestroy(graph), "verify destroy graph");
    hip_check(hipStreamDestroy(stream), "verify destroy stream");
}

void test_nonfinite_poison_and_corrupt_slot() {
    constexpr int n_head = 16, k_heads = 2, rows = 1;
    constexpr float norm_eps = 1e-6f;
    Config cfg{true, 8, 4};

    // (a) FP32 input containing NaN -> upgrade_from_fp32 writes 0x7e00 sentinel -> materialize propagates NaN.
    std::vector<float> init_fp32(std::size_t(n_head) * kFp32HeadFloats, 0.0f);
    constexpr int kPoisonCol = 40;
    constexpr int kPoisonGroup = kPoisonCol / kGroupDim;
    init_fp32[(std::size_t(0) * kHeadDim + 3) * kHeadDim + kPoisonCol] =
        std::numeric_limits<float>::quiet_NaN();

    DevBuf<float> d_fp32(init_fp32.size());
    DevBuf<float> d_compact(std::size_t(n_head) * kPackedHeadFloats);
    upload(d_fp32.p, init_fp32);
    leap_gdn_upgrade_from_fp32(d_fp32.p, d_compact.p, n_head, kHeadDim, cfg, nullptr);
    hip_check(hipDeviceSynchronize(), "nan upgrade sync");

    std::vector<float> raw(d_compact.n);
    download(raw, d_compact.p);
    PackedHead ph{};
    std::memcpy(&ph, raw.data(), sizeof(PackedHead));
    require(ph.hdr.magic == kPackMagic, "NaN FP32 upgrades to LQV8HEAD");
    require(ph.group_scale[3][kPoisonGroup] == kHalfNanBits, "non-finite group carries NaN sentinel");
    for (int g = 0; g < kGroupsPerRow; ++g) {
        if (g == kPoisonGroup) continue;
        const float sc = half_bits_to_float(ph.group_scale[3][g]);
        require(std::isfinite(sc) && sc > 0.0f, "unaffected groups stay finite and positive");
    }

    DevBuf<float> d_mat(init_fp32.size());
    leap_gdn_materialize(d_compact.p, d_mat.p, n_head, kHeadDim, nullptr);
    hip_check(hipDeviceSynchronize(), "nan mat sync");
    std::vector<float> mat(d_mat.n);
    download(mat, d_mat.p);
    for (int j = 0; j < kHeadDim; ++j) {
        for (int i = 0; i < kHeadDim; ++i) {
            const float v = mat[(std::size_t(0) * kHeadDim + j) * kHeadDim + i];
            if (j == 3 && (i / kGroupDim) == kPoisonGroup) {
                require(!std::isfinite(v), "poisoned group must propagate NaN");
            } else {
                require(std::isfinite(v), "unaffected elements must stay finite");
            }
        }
    }

    // (b) Non-zero compact slot lacking kPackMagic must fail-closed with NaN output (never OOB!).
    std::vector<float> corrupt(d_compact.n, 0.0f);
    corrupt[100] = 1.25f;  // garbage without magic
    upload(d_compact.p, corrupt);
    const StepInputs in = make_inputs(n_head, k_heads, rows, 9099u);
    DevBuf<float> d_qkv(in.qkv.size()), d_a(in.alpha.size()), d_b(in.beta.size());
    DevBuf<float> d_dt(in.dt.size()), d_avec(in.a.size()), d_z(in.z.size()), d_on(in.o_norm.size());
    DevBuf<float> d_out(std::size_t(rows) * n_head * kHeadDim);
    upload(d_qkv.p, in.qkv);
    upload(d_a.p, in.alpha);
    upload(d_b.p, in.beta);
    upload(d_dt.p, in.dt);
    upload(d_avec.p, in.a);
    upload(d_z.p, in.z);
    upload(d_on.p, in.o_norm);
    leap_gdn_step(d_qkv.p, d_a.p, d_b.p, d_dt.p, d_avec.p, d_compact.p, d_z.p, d_on.p, d_out.p,
                  kHeadDim, n_head, k_heads, rows, norm_eps, nullptr, nullptr, 0, 0u, cfg);
    hip_check(hipDeviceSynchronize(), "corrupt slot sync");
    std::vector<float> out(d_out.n);
    download(out, d_out.p);
    for (int j = 0; j < kHeadDim; ++j) {
        require(std::isnan(out[j]), "corrupt head 0 must fail-closed to NaN");
        require(std::isfinite(out[kHeadDim + j]), "clean zero head 1 must stay finite");
    }
    std::printf("PASS: non-finite sentinel + honest NaN propagation + corrupt compact slot fail-closed\n");
}

void test_max_norm_row_anisotropic() {
    constexpr int n_head = 2;
    Config cfg{true, 12, 4};
    // Spiked, heavily anisotropic matrix: one dominant row scaled 60x, columns a mix of
    // 40x and 0.5x taps.  Design §8.2 max-norm-row start must recover it to rank-4.
    std::vector<float> init_s(std::size_t(n_head) * kFp32HeadFloats, 0.0f);
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 0.001f);
    for (int h = 0; h < n_head; ++h) {
        float* m = init_s.data() + std::size_t(h) * kFp32HeadFloats;
        const int spike_row = 17 + 5 * h;
        std::vector<float> col(kHeadDim);
        for (int i = 0; i < kHeadDim; ++i) col[i] = (i % 7 == 0 ? 40.0f : 0.5f) * std::sin(0.3f * i + h);
        for (int j = 0; j < kHeadDim; ++j) {
            const float ampc = (j == spike_row ? 60.0f : 0.4f);
            for (int i = 0; i < kHeadDim; ++i)
                m[std::size_t(j) * kHeadDim + i] = ampc * col[i] + nd(rng);
        }
    }
    DevBuf<float> d_fp32(init_s.size()), d_compact(std::size_t(n_head) * kPackedHeadFloats);
    upload(d_fp32.p, init_s);
    leap_gdn_upgrade_from_fp32(d_fp32.p, d_compact.p, n_head, kHeadDim, cfg, nullptr);
    DevBuf<float> d_mat(init_s.size());
    leap_gdn_materialize(d_compact.p, d_mat.p, n_head, kHeadDim, nullptr);
    hip_check(hipDeviceSynchronize(), "maxnorm sync");
    std::vector<float> mat(d_mat.n);
    download(mat, d_mat.p);
    const double err = rel_l2_finite(mat, init_s);
    std::printf("PASS: max-norm-row anisotropic/spiked rank-4 materialize rel_l2=%.6g\n", err);
    require(err < 1.5e-2, "spiked anisotropic reconstruction drift too large");

    // Zero matrix -> exactly zero reconstruction, no NaN, no OOB read.
    std::vector<float> zeros(init_s.size(), 0.0f);
    upload(d_fp32.p, zeros);
    leap_gdn_upgrade_from_fp32(d_fp32.p, d_compact.p, n_head, kHeadDim, cfg, nullptr);
    leap_gdn_materialize(d_compact.p, d_mat.p, n_head, kHeadDim, nullptr);
    hip_check(hipDeviceSynchronize(), "zero sync");
    download(mat, d_mat.p);
    for (float v : mat) require(v == 0.0f, "zero matrix must materialize to exactly zero");
    std::printf("PASS: max-norm-row zero-matrix safety (all-zero, no NaN)\n");
}

#if !defined(LEAPQUANT_CUDA)
// Measure just the 30 GDN verifier layers. Each graph starts at identical
// nonzero packed state with staggered journal phases and raw projection gates.
// Seed/reset and plan transfers are excluded from the GPU event interval.
void benchmark_verify(int iterations, const char* mode, int cohort, int rows, int depth) {
    constexpr int heads = 32, keys = 16, channels = (2 * keys + heads) * kHeadDim;
    constexpr int layers = 30, max_slots = VerifyBatch::kMax, max_rows = 2 * max_slots;
    constexpr int inner = heads * kHeadDim, pf = 3 * channels, lf = pf + heads * kPackedHeadFloats;
    constexpr float eps = 1e-6f;
    const Config cfg{true, kMaxWindow, kMaxRank};
    const auto stride = leap_gdn_verify_bytes(max_slots, heads, channels) / sizeof(float);
    const auto total = leap_gdn_verify_bytes_v2(layers, heads, channels) / sizeof(float);
    const auto inputs = make_inputs(heads, keys, max_rows, 77337u);
    std::vector<float> weights(4 * channels);
    for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = float(int(i % 37) - 18) / 31.0f;
    DevBuf<float> proj(inputs.qkv.size()), conv(weights.size()), dt(heads), a(heads), z(inputs.z.size()), norm(kHeadDim);
    DevBuf<float> q(max_rows * channels), alpha(layers * max_rows * heads), beta(alpha.n), out(max_rows * inner);
    DevBuf<float> raw_alpha(alpha.n), raw_beta(beta.n), arena(total);
    DevBuf<float> state(layers * max_slots * lf), seed(state.n), phases(kMaxWindow * lf);
    DevBuf<VerifyBatch> plan(layers);
    auto* virtual_heads = reinterpret_cast<PackedHead*>(arena.p + layers * stride);
    upload(proj.p, inputs.qkv); upload(conv.p, weights); upload(dt.p, inputs.dt);
    upload(a.p, inputs.a); upload(z.p, inputs.z); upload(norm.p, inputs.o_norm);
    std::vector<float> gates;
    for (int l = 0; l < layers; ++l) gates.insert(gates.end(), inputs.alpha.begin(), inputs.alpha.end());
    upload(raw_alpha.p, gates);
    gates.clear();
    for (int l = 0; l < layers; ++l) gates.insert(gates.end(), inputs.beta.begin(), inputs.beta.end());
    upload(raw_beta.p, gates);
    hipStream_t stream;
    hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "bench stream");
    auto copy = [&](float* dst, const float* src, std::size_t words) {
        hip_check(hipMemcpyAsync(dst, src, words * sizeof(float), hipMemcpyDeviceToDevice, stream), "bench D2D");
    };
    VerifyBatch one{1, 0};
    one.past[0] = state.p;
    one.state[0] = state.p + pf;
    hip_check(hipMemsetAsync(state.p, 0, lf * sizeof(float), stream), "bench seed reset");
    for (int step = 0; step < 2 * kMaxWindow - 1; ++step) {
        copy(alpha.p, raw_alpha.p, heads);
        copy(beta.p, raw_beta.p, heads);
        leap_gdn_verify_layer(one, nullptr, proj.p, conv.p, q.p, alpha.p, beta.p, dt.p, a.p,
            z.p, norm.p, out.p, heads, keys, eps, stream, cfg);
        if (step >= kMaxWindow - 1) copy(phases.p + (step - kMaxWindow + 1) * lf, state.p, lf);
    }
    for (int l = 0; l < layers; ++l) for (int s = 0; s < max_slots; ++s)
        copy(seed.p + (l * max_slots + s) * lf, phases.p + ((l + s) % kMaxWindow) * lf, lf);
    hip_check(hipStreamSynchronize(stream), "bench seed complete");
    hipEvent_t start, stop;
    hip_check(hipEventCreate(&start), "bench start event");
    hip_check(hipEventCreate(&stop), "bench stop event");
    std::puts("path,C,R,k_drafts,iterations,dispatches,ms_per_round");
    for (int slots : {4, 6, 8}) for (bool chain : {false, true}) {
        const char* path = chain ? "chain" : "sliced";
        if ((std::strcmp(mode, "both") && std::strcmp(mode, path)) || (cohort && slots != cohort)) continue;
        hipGraph_t graph;
        hipGraphExec_t executable;
        hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "bench capture");
        for (int l = 0; l < layers; ++l) {
            float* ga = alpha.p + l * max_rows * heads;
            float* gb = beta.p + l * max_rows * heads;
            if (!chain)
                leap_gdn_verify_layer_device(plan.p + l, slots, arena.p + l * stride, proj.p, conv.p, q.p,
                    ga, gb, dt.p, a.p, z.p, norm.p, out.p, heads, keys, eps, stream, cfg);
            else
                leap_gdn_verify_layer_device_v2(plan.p + l, slots, arena.p + l * stride, virtual_heads,
                    proj.p, conv.p, q.p, ga, gb, dt.p, a.p, z.p, norm.p, out.p, heads, keys, eps, stream, cfg);
        }
        hip_check(hipStreamEndCapture(stream, &graph), "bench end capture");
        hip_check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "bench instantiate");
        std::size_t nodes = 0;
        hip_check(hipGraphGetNodes(graph, nullptr, &nodes), "bench count dispatches");
        for (int drafts = 0; drafts <= (chain ? max_slots : slots); ++drafts)
        for (int k = 0; k <= (chain ? 3 : 1); ++k) {
            if ((k == 0) != (drafts == 0) || k > drafts || drafts > slots * k ||
                (rows && (slots + drafts != rows || k != depth))) continue;
            unsigned offers = (1u << drafts) - 1;
            if (chain) {
                offers = 0;
                int remaining = drafts;
                for (int s = 0; s < slots; ++s) {
                    const int n = s == 0 ? k : std::min(k, (remaining + slots - s - 1) / (slots - s));
                    remaining -= n;
                    offers |= unsigned(n) << (2 * s);
                }
            }
            std::vector<VerifyBatch> plans(layers, VerifyBatch{slots, offers});
            for (int l = 0; l < layers; ++l) for (int s = 0; s < slots; ++s) {
                plans[l].past[s] = state.p + (l * max_slots + s) * lf;
                plans[l].state[s] = plans[l].past[s] + pf;
            }
            upload(plan.p, plans);
            double sum = 0;
            for (int i = -4; i < iterations; ++i) {
                copy(state.p, seed.p, state.n);
                copy(alpha.p, raw_alpha.p, alpha.n);
                copy(beta.p, raw_beta.p, beta.n);
                hip_check(hipEventRecord(start, stream), "bench record start");
                hip_check(hipGraphLaunch(executable, stream), "bench replay");
                hip_check(hipEventRecord(stop, stream), "bench record stop");
                hip_check(hipEventSynchronize(stop), "bench wait stop");
                float ms;
                hip_check(hipEventElapsedTime(&ms, start, stop), "bench elapsed");
                if (i >= 0) sum += ms;
            }
            std::printf("%s,%d,%d,%d,%d,%zu,%.6f\n", path, slots, slots + drafts, k, iterations, nodes, sum / iterations);
        }
        hip_check(hipGraphExecDestroy(executable), "bench destroy exec");
        hip_check(hipGraphDestroy(graph), "bench destroy graph");
    }
    hip_check(hipEventDestroy(start), "bench destroy start");
    hip_check(hipEventDestroy(stop), "bench destroy stop");
    hip_check(hipStreamDestroy(stream), "bench destroy stream");
}
#endif

void test_fused_q8_1_parity() {
    struct TestQ8Block {
        std::uint16_t d;
        std::uint16_t s;
        std::int8_t qs[32];
    };
    static_assert(sizeof(TestQ8Block) == 36);
    const auto decode_check = [&](const std::vector<float>& out, const std::vector<TestQ8Block>& q8,
                                  int rows, int n_head, const char* tag) {
        const int inner = n_head * kHeadDim;
        const int blocks_per_row = inner / 32;
        std::vector<float> deq(size_t(rows) * inner);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < blocks_per_row; ++b) {
                const auto& blk = q8[size_t(r) * blocks_per_row + b];
                const float d = half_bits_to_float(blk.d);
                const float s = half_bits_to_float(blk.s);
                require(std::isfinite(d) && std::isfinite(s), "Q8_1 metadata must stay finite");
                for (int k = 0; k < 32; ++k)
                    deq[size_t(r) * inner + b * 32 + k] = d * float(blk.qs[k]);
            }
        }
        const double err = rel_l2_finite(deq, out);
        std::printf("PASS: fused Q8_1 %s rel_l2=%.6g\n", tag, err);
        require(err <= 0.015, "fused Q8_1 dequantized error exceeded tolerance");
    };

    Config cfg{true, kMaxWindow, kMaxRank};
    cfg.output_sigmoid = true;
    constexpr float norm_eps = 1e-6f;
    // (1) rows == 1 skinny kernel path (n_head = 16)
    {
        constexpr int n_head = 16, k_heads = 2, rows = 1;
        const StepInputs in = make_inputs(n_head, k_heads, rows, 4242u);
        DevBuf<float> q(in.qkv.size()), a(in.alpha.size()), b(in.beta.size()), dt(in.dt.size()), av(in.a.size());
        DevBuf<float> z(in.z.size()), on(in.o_norm.size()), state(size_t(n_head) * kPackedHeadFloats);
        DevBuf<float> out(size_t(rows) * n_head * kHeadDim);
        DevBuf<TestQ8Block> out_q8(out.n / 32);
        hip_check(hipMemset(state.p, 0, state.n * sizeof(float)), "q8 skinny zero state");
        upload(q.p, in.qkv); upload(a.p, in.alpha); upload(b.p, in.beta);
        upload(dt.p, in.dt); upload(av.p, in.a); upload(z.p, in.z); upload(on.p, in.o_norm);
        leap_gdn_step(q.p, a.p, b.p, dt.p, av.p, state.p, z.p, on.p, out.p,
                      kHeadDim, n_head, k_heads, rows, norm_eps, nullptr, nullptr, 0, 0u, cfg, out_q8.p);
        hip_check(hipDeviceSynchronize(), "q8 skinny sync");
        std::vector<float> hout(out.n);
        std::vector<TestQ8Block> hq8(out_q8.n);
        download(hout, out.p);
        download(hq8, out_q8.p);
        decode_check(hout, hq8, rows, n_head, "skinny rows=1");
    }
    // (2) rows == 3 out_kernel path (n_head = 8)
    {
        constexpr int n_head = 8, k_heads = 2, rows = 3;
        const StepInputs in = make_inputs(n_head, k_heads, rows, 5151u);
        DevBuf<float> q(in.qkv.size()), a(in.alpha.size()), b(in.beta.size()), dt(in.dt.size()), av(in.a.size());
        DevBuf<float> z(in.z.size()), on(in.o_norm.size()), state(size_t(n_head) * kPackedHeadFloats);
        DevBuf<float> out(size_t(rows) * n_head * kHeadDim);
        DevBuf<TestQ8Block> out_q8(out.n / 32);
        hip_check(hipMemset(state.p, 0, state.n * sizeof(float)), "q8 rows=3 zero state");
        upload(q.p, in.qkv); upload(a.p, in.alpha); upload(b.p, in.beta);
        upload(dt.p, in.dt); upload(av.p, in.a); upload(z.p, in.z); upload(on.p, in.o_norm);
        leap_gdn_step(q.p, a.p, b.p, dt.p, av.p, state.p, z.p, on.p, out.p,
                      kHeadDim, n_head, k_heads, rows, norm_eps, nullptr, nullptr, 0, 0u, cfg, out_q8.p);
        hip_check(hipDeviceSynchronize(), "q8 rows=3 sync");
        std::vector<float> hout(out.n);
        std::vector<TestQ8Block> hq8(out_q8.n);
        download(hout, out.p);
        download(hq8, out_q8.p);
        decode_check(hout, hq8, rows, n_head, "out_kernel rows=3");
    }
}

void test_q4_ple_verify_and_keep() {
    constexpr int channels = 256, conv_k = 4, dil = 3, hist_len = (conv_k - 1) * dil;
    constexpr int slots = 2;
    // V2: slot 0 offers 3 drafts (4 rows), slot 1 offers 2 drafts (3 rows) -> total 7 rows, 5 drafts
    constexpr std::uint32_t offers_v2 = (3u << 0) | (2u << 2);
    constexpr int total_rows = 7;

    std::vector<float> w_conv(channels * conv_k);
    std::vector<float> conv_in(total_rows * channels), gated(total_rows * channels), hidden0(total_rows * channels);
    std::vector<float> init_h0(channels * hist_len), init_h1(channels * hist_len);
    for (int i = 0; i < channels * conv_k; ++i) w_conv[i] = float((i * 19) % 23 - 11) / 37.0f;
    for (int i = 0; i < total_rows * channels; ++i) {
        conv_in[i] = float((i * 31) % 29 - 14) / 25.0f;
        gated[i] = float((i * 13) % 19 - 9) / 31.0f;
        hidden0[i] = float((i * 7) % 17 - 8) / 29.0f;
    }
    for (int i = 0; i < channels * hist_len; ++i) {
        init_h0[i] = float((i * 11) % 27 - 13) / 21.0f;
        init_h1[i] = float((i * 23) % 31 - 15) / 27.0f;
    }

    auto cpu_step = [&](std::vector<float>& hist, int row, int accept_idx, std::vector<float>& hidden_out) {
        for (int r = 0; r <= accept_idx; ++r) {
            for (int c = 0; c < channels; ++c) {
                float sum = 0.0f;
                for (int k = 0; k < conv_k - 1; ++k) sum += hist[c * hist_len + k * dil] * w_conv[c * conv_k + k];
                const float x_cur = conv_in[(row + r) * channels + c];
                sum += x_cur * w_conv[c * conv_k + conv_k - 1];
                const float act = sum * (1.0f / (1.0f + std::exp(-sum)));
                hidden_out[(row + r) * channels + c] += gated[(row + r) * channels + c] + act;
                for (int i = 0; i < hist_len - 1; ++i) hist[c * hist_len + i] = hist[c * hist_len + i + 1];
                hist[c * hist_len + hist_len - 1] = x_cur;
            }
        }
    };

    // Reference: keep 1 draft on slot 0 (out of 3), 2 drafts on slot 1 (out of 2)
    constexpr std::uint32_t kept_v2 = (1u << 0) | (2u << 2);
    std::vector<float> ref_hidden = hidden0;
    std::vector<float> ref_h0_full = init_h0, ref_h1_full = init_h1;
    cpu_step(ref_h0_full, 0, 3, ref_hidden);
    cpu_step(ref_h1_full, 4, 2, ref_hidden);

    // Final accepted states: anchor + kept drafts
    std::vector<float> ref_h0_kept = init_h0, ref_h1_kept = init_h1, dummy_hid = hidden0;
    cpu_step(ref_h0_kept, 0, 1, dummy_hid);
    cpu_step(ref_h1_kept, 4, 2, dummy_hid);

    DevBuf<float> d_w(w_conv.size()), d_ci(conv_in.size()), d_g(gated.size()), d_hid(hidden0.size());
    DevBuf<float> d_h0(init_h0.size()), d_h1(init_h1.size()), d_ws(VerifyBatch::kMax * channels);
    DevBuf<PleVerifyPlan> d_plan(1);
    upload(d_w.p, w_conv); upload(d_ci.p, conv_in); upload(d_g.p, gated); upload(d_hid.p, hidden0);
    upload(d_h0.p, init_h0); upload(d_h1.p, init_h1);

    PleVerifyPlan h_plan{};
    h_plan.n = slots;
    h_plan.offers = offers_v2;
    h_plan.hist[0] = d_h0.p;
    h_plan.hist[1] = d_h1.p;
    hip_check(hipMemcpy(d_plan.p, &h_plan, sizeof(h_plan), hipMemcpyHostToDevice), "upload ple plan");

    leap_q4_ple_conv_res_verify_device(d_plan.p, slots, d_ws.p, d_ci.p, d_g.p, d_w.p, d_hid.p,
                                       channels, conv_k, dil, nullptr, true);
    leap_q4_ple_keep(h_plan, d_ws.p, kept_v2, channels, hist_len, nullptr, true);
    hip_check(hipDeviceSynchronize(), "ple verify+keep sync");

    std::vector<float> got_hid(d_hid.n), got_h0(d_h0.n), got_h1(d_h1.n);
    download(got_hid, d_hid.p);
    download(got_h0, d_h0.p);
    download(got_h1, d_h1.p);

    const auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(double(a[i]) - double(b[i])));
        return m;
    };
    const double err_hid = max_diff(got_hid, ref_hidden);
    const double err_h0 = max_diff(got_h0, ref_h0_kept);
    const double err_h1 = max_diff(got_h1, ref_h1_kept);
    std::printf("PASS: Qwen4 PLE V2 verify+keep max_abs hid=%.3g h0=%.3g h1=%.3g\n", err_hid, err_h0, err_h1);
    require(err_hid < 1e-5 && err_h0 < 1e-5 && err_h1 < 1e-5, "Qwen4 PLE V2 verify+keep mismatch");
}

}  // namespace

int main(int argc, char** argv) {
    test_env_config();
    test_invalid_dimension_rejected();

    int device_count = 0;
    const hipError_t err = hipGetDeviceCount(&device_count);
    if (err != hipSuccess || device_count <= 0) {
        std::printf("SKIP: no HIP device available\n");
        return 77;
    }

#if !defined(LEAPQUANT_CUDA)
    if ((argc == 3 || argc == 4 || argc == 7) && std::strcmp(argv[1], "bench-verify") == 0) {
        const int iterations = std::atoi(argv[2]);
        const char* mode = argc >= 4 ? argv[3] : "both";
        const int cohort = argc == 7 ? std::atoi(argv[4]) : 0;
        const int rows = argc == 7 ? std::atoi(argv[5]) : 0;
        const int depth = argc == 7 ? std::atoi(argv[6]) : 0;
        require(iterations >= 50, "bench-verify requires at least 50 timed rounds per cell");
        require(!std::strcmp(mode, "both") || !std::strcmp(mode, "sliced") || !std::strcmp(mode, "chain"),
                "expected both, sliced or chain");
        if (argc == 7) {
            const int drafts = rows - cohort;
            const int max_depth = !std::strcmp(mode, "sliced") ? 1 : 3;
            require((cohort == 4 || cohort == 6 || cohort == 8) && depth >= 0 && depth <= max_depth &&
                    depth <= drafts && drafts <= VerifyBatch::kMax && drafts <= cohort * depth,
                    "expected legal C, R and max drafts per slot");
        }
        benchmark_verify(iterations, mode, cohort, rows, depth);
        return 0;
    }
#endif

    if (argc == 3 && (std::strcmp(argv[1], "chain") == 0 || std::strcmp(argv[1], "chain-bytes") == 0)) {
        const int slots = std::atoi(argv[2]);
        require(slots >= 1 && slots <= 8, "expected a cohort size of 1 through 8");
        const bool fingerprint = std::strcmp(argv[1], "chain-bytes") == 0;
        if (slots == 1) test_chain_transaction<32>(slots, fingerprint);
        else test_chain_transaction<2>(slots, fingerprint);
        return 0;
    }

    const int repetitions = argc == 2 && std::strcmp(argv[1], "--memory") == 0 ? 20 : 1;
    if (argc == 2 && repetitions == 1) {
        const int slots = std::atoi(argv[1]);
        require(slots >= 1 && slots <= 8, "expected a cohort size of 1 through 8");
        test_multislot_transaction(slots);
        return 0;
    }

    for (int iteration = 0; iteration < repetitions; ++iteration) {
        test_sigmoid_output_gate();
        test_zero_init_40_steps_compact();
        test_skinny_graph_across_boundary();
        test_wy_prefill_differential();
        test_full_journal_on_entry();
        test_two_wy_prefills_and_checkpoint();
        test_tiny_residual_scale();
        test_rank_sweep();
        test_batched_seqs_parity(false);
        test_batched_seqs_parity(true);
        test_snap_rollback_across_window_commit();
        for (int rows : {4, 8}) test_verify_graph_snapshots(rows);
        test_nonfinite_poison_and_corrupt_slot();
        test_max_norm_row_anisotropic();
        test_fused_q8_1_parity();
        test_q4_ple_verify_and_keep();
    }

    std::printf("ALL LEAPQUANT GDN GPU TESTS PASSED\n");
    return 0;
}
