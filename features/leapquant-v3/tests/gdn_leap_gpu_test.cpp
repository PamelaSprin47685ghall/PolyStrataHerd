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
#include <initializer_list>
#include <limits>
#include <memory>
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

void test_q8_subwarp32_isolation_cct() {
    // Targets MTT S80 (warpSize=128) sub-warp 32 shuffle bleed and Sigmoid out_q8 precision.
    // Encode contrasting dynamic ranges across the 4 Q8_1 32-element blocks in 128 dims:
    //   blk0 [0..31]: tiny (0.01x) | blk1 [32..63]: exact 0 | blk2 [64..95]: 1.0x | blk3 [96..127]: spike (150x)
    struct TestQ8Block {
        std::uint16_t d;
        std::uint16_t s;
        std::int8_t qs[32];
    };
    enum class Path { Skinny, MultiRow, Seqs, VerifyV2 };
    struct Case {
        const char* name;
        Path path;
        bool sigmoid;
        int n_head;
        int k_heads;
        int rows;
    };
    const Case cases[] = {
        {"skinny_sigmoid_contrast", Path::Skinny, true, 16, 2, 1},
        {"multi_sigmoid_contrast", Path::MultiRow, true, 8, 2, 3},
        {"seqs_sigmoid_contrast", Path::Seqs, true, 16, 2, 5},
        {"verify_v2_sigmoid_contrast", Path::VerifyV2, true, 8, 2, 4},
        {"skinny_silu_contrast", Path::Skinny, false, 16, 2, 1},
    };
    constexpr float norm_eps = 1e-6f;
    for (const auto& tc : cases) {
        const Config cfg{true, kMaxWindow, kMaxRank, tc.sigmoid};
        StepInputs in = make_inputs(tc.n_head, tc.k_heads, tc.rows, 7001u + unsigned(tc.rows));
        for (int j = 0; j < kHeadDim; ++j) {
            const int blk = j / 32;
            in.o_norm[j] = blk == 0 ? 0.01f : blk == 1 ? 0.0f : blk == 2 ? 1.0f : 150.0f;
            if (blk == 1) {
                for (int r = 0; r < tc.rows; ++r)
                    for (int h = 0; h < tc.n_head; ++h)
                        in.qkv[size_t(r) * (2 * tc.k_heads + tc.n_head) * kHeadDim +
                               size_t(2 * tc.k_heads + h) * kHeadDim + j] = 0.0f;
            }
        }
        DevBuf<float> dq(in.qkv.size()), da(in.alpha.size()), db(in.beta.size()), ddt(in.dt.size()), dav(in.a.size());
        DevBuf<float> dz(in.z.size()), don(in.o_norm.size()), dout(size_t(tc.rows) * tc.n_head * kHeadDim);
        DevBuf<TestQ8Block> dq8(dout.n / 32);
        upload(dq.p, in.qkv); upload(da.p, in.alpha); upload(db.p, in.beta);
        upload(ddt.p, in.dt); upload(dav.p, in.a); upload(dz.p, in.z); upload(don.p, in.o_norm);

        if (tc.path == Path::Seqs) {
            DevBuf<float> ds0(size_t(tc.n_head) * kPackedHeadFloats), ds1(size_t(tc.n_head) * kPackedHeadFloats);
            hip_check(hipMemset(ds0.p, 0, ds0.n * sizeof(float)), "cct seq0");
            hip_check(hipMemset(ds1.p, 0, ds1.n * sizeof(float)), "cct seq1");
            SeqBatch sb{2, {0, 2}, {2, 3}, {ds0.p, ds1.p}, {nullptr, nullptr}};
            leap_gdn_step_seqs(dq.p, da.p, db.p, ddt.p, dav.p, sb, dz.p, don.p, dout.p,
                               kHeadDim, tc.n_head, tc.k_heads, tc.rows, norm_eps, nullptr, cfg, dq8.p);
        } else if (tc.path == Path::VerifyV2) {
            constexpr int slots = 2, conv_k = 4;
            const int ch = (2 * tc.k_heads + tc.n_head) * kHeadDim;
            const int pf = ch * (conv_k - 1);
            std::vector<float> hconv(conv_k * ch, 0.25f);
            DevBuf<float> dstate(slots * size_t(tc.n_head) * kPackedHeadFloats), dpast(slots * size_t(pf));
            DevBuf<float> dconv(hconv.size()), dqkv(tc.rows * ch);
            DevBuf<float> dws(leap_gdn_verify_bytes(VerifyBatch::kMax, tc.n_head, ch) / sizeof(float));
            DevBuf<VerifyBatch> dplan(1);
            DevBuf<PackedHead> dvh(VerifyBatch::kMax * tc.n_head);
            hip_check(hipMemset(dstate.p, 0, dstate.n * sizeof(float)), "cct v2 state");
            hip_check(hipMemset(dpast.p, 0, dpast.n * sizeof(float)), "cct v2 past");
            upload(dconv.p, hconv);
            VerifyBatch vb{slots, (1u << 0) | (1u << 2)};
            vb.state[0] = dstate.p; vb.state[1] = dstate.p + tc.n_head * kPackedHeadFloats;
            vb.past[0] = dpast.p; vb.past[1] = dpast.p + pf;
            hip_check(hipMemcpy(dplan.p, &vb, sizeof(vb), hipMemcpyHostToDevice), "cct v2 plan");
            leap_gdn_verify_layer_device_v2(dplan.p, slots, dws.p, dvh.p, dq.p, dconv.p, dqkv.p,
                                            da.p, db.p, ddt.p, dav.p, dz.p, don.p, dout.p,
                                            tc.n_head, tc.k_heads, norm_eps, nullptr, cfg, dq8.p);
        } else {
            DevBuf<float> dstate(size_t(tc.n_head) * kPackedHeadFloats);
            hip_check(hipMemset(dstate.p, 0, dstate.n * sizeof(float)), "cct step state");
            leap_gdn_step(dq.p, da.p, db.p, ddt.p, dav.p, dstate.p, dz.p, don.p, dout.p,
                          kHeadDim, tc.n_head, tc.k_heads, tc.rows, norm_eps, nullptr, nullptr, 0, 0u, cfg, dq8.p);
        }
        hip_check(hipDeviceSynchronize(), "cct q8 sync");
        std::vector<float> hout(dout.n);
        std::vector<TestQ8Block> hq8(dq8.n);
        download(hout, dout.p); download(hq8, dq8.p);
        // Verify each 32-elem Q8_1 block independently so cross-block 128-lane bleed cannot hide.
        const int blocks_per_head = kHeadDim / 32;
        for (int r = 0; r < tc.rows; ++r) {
            for (int h = 0; h < tc.n_head; ++h) {
                for (int b = 0; b < blocks_per_head; ++b) {
                    const auto& blk = hq8[(size_t(r) * tc.n_head + h) * blocks_per_head + b];
                    const float d = half_bits_to_float(blk.d);
                    const float s = half_bits_to_float(blk.s);
                    require(std::isfinite(d) && std::isfinite(s), "Q8_1 metadata finite");
                    std::vector<float> got_b(32), ref_b(32);
                    for (int k = 0; k < 32; ++k) {
                        got_b[k] = d * float(blk.qs[k]);
                        ref_b[k] = hout[(size_t(r) * tc.n_head + h) * kHeadDim + b * 32 + k];
                    }
                    if (b == 1) {
                        require(d == 0.0f && s == 0.0f, "zero Q8_1 block polluted by sibling sub-warp!");
                    } else {
                        const double err = rel_l2_finite(got_b, ref_b);
                        require(err <= 0.025, "Q8_1 sub-warp32 isolation violated (blk rel_l2 > 2.5%)");
                    }
                }
            }
        }
        std::printf("PASS: CCT Q8_1 subwarp32 isolation [%s]\n", tc.name);
    }
}

void test_qwen4_prefill_to_verify_v2_pipeline_cct() {
    // Verifies continuous Qwen4 pipeline across WY half=32 / chunk=64 boundaries + decode + V2 rollback:
    //   prefill(rows, output_sigmoid) -> step(decode_steps, out_q8) -> verify_v2(4 slots, 6 drafts) -> keep_v2 -> materialize
    struct Case {
        const char* name;
        int prefill_rows;
        int decode_steps;
        bool sigmoid;
    };
    const Case cases[] = {
        {"qwen4_wy65_sigmoid_decode17_v2", 65, 17, true},
        {"qwen4_wy33_sigmoid_decode4_v2", 33, 4, true},
        {"sage_wy33_silu_decode4_v2", 33, 4, false},
    };
    constexpr int n_head = 4, k_heads = 2;
    constexpr float eps = 1e-6f;
    for (const auto& tc : cases) {
        const Config cfg{true, kMaxWindow, kMaxRank, tc.sigmoid};
        const int total_seq = tc.prefill_rows + tc.decode_steps;
        const StepInputs in = make_inputs(n_head, k_heads, total_seq, 8811u + unsigned(tc.prefill_rows));
        std::vector<float> ref_qkv = in.qkv, ref_a = in.alpha, ref_b = in.beta, ref_out;
        std::vector<double> ref_s(size_t(n_head) * kFp32HeadFloats, 0.0);
        cpu_gdn_step(ref_qkv, ref_a, ref_b, in.dt, in.a, ref_s, in.z, in.o_norm, ref_out,
                     n_head, k_heads, total_seq, eps, tc.sigmoid);

        DevBuf<float> dq(in.qkv.size()), da(in.alpha.size()), db(in.beta.size());
        DevBuf<float> ddt(in.dt.size()), dav(in.a.size()), dz(in.z.size()), don(in.o_norm.size());
        DevBuf<float> dstate(size_t(n_head) * kPackedHeadFloats), dout(ref_out.size()), dmat(size_t(n_head) * kFp32HeadFloats);
        hip_check(hipMemset(dstate.p, 0, dstate.n * sizeof(float)), "pipe zero state");
        upload(dq.p, in.qkv); upload(da.p, in.alpha); upload(db.p, in.beta);
        upload(ddt.p, in.dt); upload(dav.p, in.a); upload(dz.p, in.z); upload(don.p, in.o_norm);

        const size_t row_n = size_t(2 * k_heads + n_head) * kHeadDim;
        const size_t d_inner = size_t(n_head) * kHeadDim;
        leap_gdn_prefill(dq.p, da.p, db.p, ddt.p, dav.p, dstate.p, dz.p, don.p, dout.p,
                         n_head, k_heads, tc.prefill_rows, eps, nullptr, cfg);
        leap_gdn_step(dq.p + size_t(tc.prefill_rows) * row_n,
                      da.p + size_t(tc.prefill_rows) * n_head,
                      db.p + size_t(tc.prefill_rows) * n_head,
                      ddt.p, dav.p, dstate.p,
                      dz.p + size_t(tc.prefill_rows) * d_inner, don.p,
                      dout.p + size_t(tc.prefill_rows) * d_inner,
                      kHeadDim, n_head, k_heads, tc.decode_steps, eps, nullptr, nullptr, 0, 0u, cfg);
        leap_gdn_materialize(dstate.p, dmat.p, n_head, kHeadDim, nullptr);
        hip_check(hipDeviceSynchronize(), "pipe sync");

        std::vector<float> got_out(dout.n), got_s(dmat.n), ref_sf(ref_s.size());
        download(got_out, dout.p); download(got_s, dmat.p);
        for (size_t i = 0; i < ref_s.size(); ++i) ref_sf[i] = float(ref_s[i]);
        const double out_err = rel_l2_finite(got_out, ref_out);
        const double state_err = rel_l2_finite(got_s, ref_sf);
        std::printf("PASS: CCT pipeline [%s] out_rel_l2=%.6g state_rel_l2=%.6g\n", tc.name, out_err, state_err);
        require(out_err <= 0.0012 && state_err <= 0.0015, "Qwen4 prefill+decode pipeline exceeded fidelity gate");
    }
}

void test_q4_ple_cct_matrix() {
    struct PleCase {
        const char* name;
        int slots;
        std::uint32_t offers;
        std::uint32_t kept;
        int conv_k;
        int dil;
        bool v2;
        bool use_device;
    };
    const PleCase cases[] = {
        // Error-prone first: 8 slots maxed, 8 total drafts (V2 cap), mixed 0/1/2/3 drafts, ALL drafts rejected (kept=0)
        {"b8_mixed_drafts_all_rejected_dev", 8,
         (3u << 0) | (0u << 2) | (2u << 4) | (0u << 6) | (1u << 8) | (2u << 10) | (0u << 12) | (0u << 14),
         0u, 5, 2, true, true},
        // 8 slots maxed, 8 total drafts, partial/full keep rollback, conv_k=4 dil=1
        {"b8_mixed_drafts_partial_keep_dev", 8,
         (2u << 0) | (1u << 2) | (0u << 4) | (3u << 6) | (1u << 8) | (0u << 10) | (1u << 12) | (0u << 14),
         (1u << 0) | (1u << 2) | (0u << 4) | (2u << 6) | (0u << 8) | (0u << 10) | (1u << 12) | (0u << 14),
         4, 1, true, true},
        // Single slot max 3 drafts host plan
        {"b1_max3_drafts_host", 1, 3u, 3u, 4, 2, true, false},
        // V1 8-slot 1-bit-per-slot compatibility
        {"b8_v1_compat_dev", 8, 0xa5u, 0x21u, 4, 3, false, true},
    };
    constexpr int channels = 256;
    for (const auto& tc : cases) {
        const int hlen = (tc.conv_k - 1) * tc.dil;
        int total_rows = 0;
        for (int s = 0; s < tc.slots; ++s) {
            const int d = tc.v2 ? int((tc.offers >> (2 * s)) & 3u) : int((tc.offers >> s) & 1u);
            total_rows += 1 + d;
        }
        std::vector<float> w_conv(channels * tc.conv_k), conv_in(total_rows * channels),
            gated(total_rows * channels), hidden0(total_rows * channels);
        for (size_t i = 0; i < w_conv.size(); ++i) w_conv[i] = float((int(i * 19) % 23) - 11) / 37.0f;
        for (size_t i = 0; i < conv_in.size(); ++i) {
            conv_in[i] = float((int(i * 31) % 29) - 14) / 25.0f;
            gated[i] = float((int(i * 13) % 19) - 9) / 31.0f;
            hidden0[i] = float((int(i * 7) % 17) - 8) / 29.0f;
        }
        std::vector<std::vector<float>> init_h(tc.slots, std::vector<float>(channels * hlen));
        for (int s = 0; s < tc.slots; ++s)
            for (int i = 0; i < channels * hlen; ++i)
                init_h[s][i] = float((int(i * (11 + s)) % 27) - 13) / 21.0f;

        auto cpu_step = [&](std::vector<float>& hist, int row, int accept_idx, std::vector<float>& hidden_out) {
            for (int r = 0; r <= accept_idx; ++r) {
                for (int c = 0; c < channels; ++c) {
                    float sum = 0.0f;
                    for (int k = 0; k < tc.conv_k - 1; ++k) sum += hist[c * hlen + k * tc.dil] * w_conv[c * tc.conv_k + k];
                    const float x_cur = conv_in[(row + r) * channels + c];
                    sum += x_cur * w_conv[c * tc.conv_k + tc.conv_k - 1];
                    const float act = sum * (1.0f / (1.0f + std::exp(-sum)));
                    hidden_out[(row + r) * channels + c] += gated[(row + r) * channels + c] + act;
                    for (int i = 0; i < hlen - 1; ++i) hist[c * hlen + i] = hist[c * hlen + i + 1];
                    hist[c * hlen + hlen - 1] = x_cur;
                }
            }
        };
        std::vector<float> ref_hidden = hidden0, dummy_hid = hidden0;
        std::vector<std::vector<float>> ref_kept = init_h;
        for (int s = 0, row = 0; s < tc.slots; ++s) {
            const int d = tc.v2 ? int((tc.offers >> (2 * s)) & 3u) : int((tc.offers >> s) & 1u);
            const int k = tc.v2 ? int((tc.kept >> (2 * s)) & 3u) : int((tc.kept >> s) & 1u);
            std::vector<float> tmp = init_h[s];
            cpu_step(tmp, row, d, ref_hidden);
            cpu_step(ref_kept[s], row, k, dummy_hid);
            row += 1 + d;
        }

        DevBuf<float> dw(w_conv.size()), dci(conv_in.size()), dg(gated.size()), dhid(hidden0.size());
        DevBuf<float> dws(VerifyBatch::kMax * channels);
        DevBuf<PleVerifyPlan> dplan(1);
        upload(dw.p, w_conv); upload(dci.p, conv_in); upload(dg.p, gated); upload(dhid.p, hidden0);
        std::vector<std::unique_ptr<DevBuf<float>>> dhist;
        PleVerifyPlan hp{};
        hp.n = tc.slots;
        hp.offers = tc.offers;
        for (int s = 0; s < tc.slots; ++s) {
            dhist.emplace_back(std::make_unique<DevBuf<float>>(init_h[s].size()));
            upload(dhist.back()->p, init_h[s]);
            hp.hist[s] = dhist.back()->p;
        }
        if (tc.use_device) {
            hip_check(hipMemcpy(dplan.p, &hp, sizeof(hp), hipMemcpyHostToDevice), "upload ple cct plan");
            leap_q4_ple_conv_res_verify_device(dplan.p, tc.slots, dws.p, dci.p, dg.p, dw.p, dhid.p,
                                               channels, tc.conv_k, tc.dil, nullptr, tc.v2);
        } else {
            leap_q4_ple_conv_res_verify(hp, dws.p, dci.p, dg.p, dw.p, dhid.p,
                                        channels, tc.conv_k, tc.dil, nullptr, tc.v2);
        }
        leap_q4_ple_keep(hp, dws.p, tc.kept, channels, hlen, nullptr, tc.v2);
        hip_check(hipDeviceSynchronize(), "ple cct sync");

        std::vector<float> got_hid(dhid.n);
        download(got_hid, dhid.p);
        double max_e = 0.0;
        for (size_t i = 0; i < got_hid.size(); ++i)
            max_e = std::max(max_e, std::abs(double(got_hid[i]) - double(ref_hidden[i])));
        for (int s = 0; s < tc.slots; ++s) {
            std::vector<float> gh(init_h[s].size());
            download(gh, dhist[s]->p);
            for (size_t i = 0; i < gh.size(); ++i)
                max_e = std::max(max_e, std::abs(double(gh[i]) - double(ref_kept[s][i])));
        }
        require(max_e < 1e-5, "Qwen4 PLE CCT matrix parity mismatch");
        std::printf("PASS: CCT PLE [%s] max_abs=%.3g\n", tc.name, max_e);
    }

    // Fail-closed guards via fork: out-of-range slots and hist_len > 16 must abort cleanly.
    struct BadPle { int slots; int conv_k; int dil; };
    for (const auto& bad : std::initializer_list<BadPle>{{0, 4, 1}, {9, 4, 1}, {2, 6, 4}}) {
        const pid_t child = fork();
        require(child >= 0, "fork bad ple");
        if (child == 0) {
            const rlimit no_core{0, 0};
            setrlimit(RLIMIT_CORE, &no_core);
            PleVerifyPlan hp{};
            hp.n = bad.slots;
            leap_q4_ple_conv_res_verify(hp, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        256, bad.conv_k, bad.dil, nullptr, true);
            _exit(0);
        }
        int status = 0;
        require(waitpid(child, &status, 0) == child, "wait bad ple");
        require(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, "bad PLE params must abort");
    }
    std::printf("PASS: CCT PLE fail-closed reject table (3/3)\n");
}

void test_q4_fused_decode_cct() {
    struct TestQ8Block {
        std::uint16_t d;
        std::uint16_t s;
        std::int8_t qs[32];
    };
    enum class Outcome { MatchOracle, NoOp, PoisonNaN, AbortReject };
    enum class StateMode { Fresh, Warm, ShrinkFromW16, CorruptNonZero, CorruptHeader };
    struct Case {
        const char* name;
        int s_dim;
        int k_heads;
        int v_heads;
        int rows;
        int window;
        int rank;
        bool sigmoid;
        bool with_xq;
        bool snap_past;
        bool snap_state;
        unsigned snaps;
        StateMode state_mode;
        int prewarm_steps;
        Outcome expect;
    };

    // Ordered 8-dim CCT matrix (error-prone first):
    // N = {s_dim, heads, rows, window, rank, sigmoid, out_xq, state_mode x snap}
    const Case cases[] = {
        // 1. Fail-closed parameter rejects & <=0 no-op guards
        {"abort_bad_sdim_127",        127,  2, 16,  1, 16, 4, true,  true,  false, false, 0u,     StateMode::Fresh,           0, Outcome::AbortReject},
        {"abort_bad_vheads_0",        128,  2,  0,  1, 16, 4, true,  true,  false, false, 0u,     StateMode::Fresh,           0, Outcome::AbortReject},
        {"abort_bad_kheads_0",        128,  0, 16,  1, 16, 4, true,  true,  false, false, 0u,     StateMode::Fresh,           0, Outcome::AbortReject},
        {"noop_rows_0",               128,  2, 16,  0, 16, 4, true,  true,  true,  true,  0b1u,   StateMode::Fresh,           0, Outcome::NoOp},
        {"noop_rows_neg3",            128,  2, 16, -3, 16, 4, true,  true,  true,  true,  0b1u,   StateMode::Fresh,           0, Outcome::NoOp},
        // 2. Corrupt slot fail-closed across all 3 dispatch branches (with stale finite Q8_1 bait)
        {"corrupt_b1_skinny_q8",      128,  2, 16,  2, 16, 4, true,  true,  false, false, 0u,     StateMode::CorruptNonZero,  0, Outcome::PoisonNaN},
        {"corrupt_b2_repair_q8",      128,  2, 16,  1,  4, 4, true,  true,  false, false, 0u,     StateMode::CorruptHeader,   0, Outcome::PoisonNaN},
        {"corrupt_b3_fallback_q8",    128,  2,  8,  2, 16, 4, true,  true,  false, false, 0u,     StateMode::CorruptNonZero,  0, Outcome::PoisonNaN},
        // 3. Branch 1 (rows <= 4 && v_heads >= 16 && window == 16)
        {"b1_r1_k2v16_fresh_q8",      128,  2, 16,  1, 16, 4, true,  true,  false, false, 0u,     StateMode::Fresh,           0, Outcome::MatchOracle},
        {"b1_r4_k16v32_cross_snap",   128, 16, 32,  4, 16, 4, true,  true,  true,  true,  0b1010u,StateMode::Warm,           14, Outcome::MatchOracle},
        {"b1_r3_k2v16_r0_silu_noq8",  128,  2, 16,  3, 16, 0, false, false, false, false, 0u,     StateMode::Warm,            1, Outcome::MatchOracle},
        // 4. Branch 2 (rows == 1 && !sn_s && v_heads >= 16 && window < 16)
        {"b2_r1_w1_fresh_pastonly",   128,  2, 16,  1,  1, 4, true,  true,  true,  false, 0b1u,   StateMode::Fresh,           0, Outcome::MatchOracle},
        {"b2_r1_w4_shrink_repair",    128,  2, 16,  1,  4, 2, true,  true,  false, false, 0u,     StateMode::ShrinkFromW16,  10, Outcome::MatchOracle},
        // 5. Branch 3 (fallback: v_heads < 16, or sn_s with w < 16, or rows > 4)
        {"b3_r1_v8_w16_silu_q8",      128,  2,  8,  1, 16, 4, false, true,  false, false, 0u,     StateMode::Fresh,           0, Outcome::MatchOracle},
        {"b3_r1_v16_w4_snaps_q8",     128,  2, 16,  1,  4, 4, true,  true,  true,  true,  0b1u,   StateMode::Fresh,           0, Outcome::MatchOracle},
        {"b3_r3_v16_w4_cross_snap",   128,  2, 16,  3,  4, 4, true,  true,  true,  true,  0b101u, StateMode::Warm,            2, Outcome::MatchOracle},
        {"b3_r5_k16v32_cross_q8",     128, 16, 32,  5, 16, 4, true,  true,  false, false, 0u,     StateMode::Warm,           13, Outcome::MatchOracle},
        {"b3_r15_k2v16_maxrows_noq8", 128,  2, 16, 15, 16, 2, true,  false, false, false, 0u,     StateMode::Fresh,           0, Outcome::MatchOracle},
    };

    constexpr float kEps = 1e-6f;
    constexpr std::uint32_t kSentinelWord = 0x5a5a5a5au;

    auto cpu_q4_fused_step = [&](const std::vector<float>& qg, const std::vector<float>& ba,
                                 const std::vector<float>& cw, const std::vector<float>& dt,
                                 const std::vector<float>& a, const std::vector<float>& o_norm,
                                 std::vector<float>& past, std::vector<double>& state_fp64,
                                 std::vector<float>& out, std::vector<std::vector<float>>& snap_past_ref,
                                 std::vector<std::vector<double>>& snap_state_ref,
                                 int k_heads, int v_heads, int rows, bool sigmoid,
                                 bool rec_past, bool rec_state, unsigned snaps) {
        const int conv_heads = 2 * k_heads + v_heads;
        const int conv_dim = conv_heads * kHeadDim;
        const int d_inner = v_heads * kHeadDim;
        const size_t qg_stride = size_t(conv_dim + d_inner);
        std::vector<float> qkv(size_t(rows) * conv_dim);
        std::vector<float> alpha(size_t(rows) * v_heads), beta(size_t(rows) * v_heads);
        std::vector<float> z(size_t(rows) * d_inner);

        for (int t = 0; t < rows; ++t) {
            for (int b = 0; b < conv_heads; ++b) {
                double ss = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    const int c = b * kHeadDim + d;
                    const float x = qg[size_t(t) * qg_stride + c];
                    const float* wc = cw.data() + size_t(c) * 4;
                    float* st = past.data() + size_t(c) * 3;
                    const float sum = st[0] * wc[0] + st[1] * wc[1] + st[2] * wc[2] + x * wc[3];
                    st[0] = st[1];
                    st[1] = st[2];
                    st[2] = x;
                    const float y = sum * (1.0f / (1.0f + std::exp(-sum)));
                    qkv[size_t(t) * conv_dim + c] = y;
                    ss += double(y) * double(y);
                }
                if (b < 2 * k_heads) {
                    const double scale = (b < k_heads)
                        ? 1.0 / (std::sqrt(ss + double(kEps)) * std::sqrt(double(kHeadDim)))
                        : 1.0 / std::sqrt(ss + double(kEps));
                    for (int d = 0; d < kHeadDim; ++d)
                        qkv[size_t(t) * conv_dim + b * kHeadDim + d] =
                            float(double(qkv[size_t(t) * conv_dim + b * kHeadDim + d]) * scale);
                }
            }
            if ((snaps >> t) & 1u) {
                if (rec_past) snap_past_ref.push_back(past);
            }
            for (int h = 0; h < v_heads; ++h) {
                alpha[size_t(t) * v_heads + h] = ba[size_t(t) * (2 * v_heads) + v_heads + h];
                beta[size_t(t) * v_heads + h] = ba[size_t(t) * (2 * v_heads) + h];
            }
            std::memcpy(z.data() + size_t(t) * d_inner,
                        qg.data() + size_t(t) * qg_stride + conv_dim, size_t(d_inner) * sizeof(float));
        }

        // cpu_gdn_step expects raw qkv before L2 norm, OR we can compute gates + recurrence directly:
        for (int t = 0; t < rows; ++t) {
            for (int h = 0; h < v_heads; ++h) {
                const size_t at = size_t(t) * v_heads + h;
                const double g = double(alpha[at]) + double(dt[h]);
                const double sp = (g > 20.0) ? g : std::log(1.0 + std::exp(g));
                alpha[at] = float(std::exp(sp * double(a[h])));
                beta[at] = float(1.0 / (1.0 + std::exp(-double(beta[at]))));
            }
        }
        out.assign(size_t(rows) * d_inner, 0.0f);
        for (int t = 0; t < rows; ++t) {
            const float* x = qkv.data() + size_t(t) * conv_dim;
            for (int h = 0; h < v_heads; ++h) {
                const int hk = h % k_heads;
                const float* qn = x + size_t(hk) * kHeadDim;
                const float* kn = x + size_t(k_heads + hk) * kHeadDim;
                const double dc = alpha[size_t(t) * v_heads + h];
                const double be = beta[size_t(t) * v_heads + h];
                double os = 0.0;
                double row_o[kHeadDim];
                for (int j = 0; j < kHeadDim; ++j) {
                    double* col = state_fp64.data() + (size_t(h) * kHeadDim + j) * kHeadDim;
                    const double v = x[2 * size_t(k_heads) * kHeadDim + size_t(h) * kHeadDim + j];
                    double sk = 0.0;
                    for (int i = 0; i < kHeadDim; ++i) sk += col[i] * dc * double(kn[i]);
                    const double d = (v - sk) * be;
                    double o = 0.0;
                    for (int i = 0; i < kHeadDim; ++i) {
                        col[i] = col[i] * dc + double(kn[i]) * d;
                        o += col[i] * double(qn[i]);
                    }
                    row_o[j] = o;
                    os += o * o;
                }
                const double rms = 1.0 / std::sqrt(os / double(kHeadDim) + double(kEps));
                const float* zp = z.data() + size_t(t) * d_inner + size_t(h) * kHeadDim;
                for (int j = 0; j < kHeadDim; ++j) {
                    const double gv = double(zp[j]);
                    const double gate = sigmoid ? 1.0 / (1.0 + std::exp(-gv))
                                                : gv / (1.0 + std::exp(-gv));
                    out[size_t(t) * d_inner + size_t(h) * kHeadDim + j] =
                        float(row_o[j] * rms * double(o_norm[j]) * gate);
                }
            }
            if ((snaps >> t) & 1u) {
                if (rec_state) snap_state_ref.push_back(state_fp64);
            }
        }
    };

    for (const auto& tc : cases) {
        if (tc.expect == Outcome::AbortReject) {
            const pid_t child = fork();
            require(child >= 0, "fork q4 fused abort");
            if (child == 0) {
                const rlimit no_core{0, 0};
                setrlimit(RLIMIT_CORE, &no_core);
                Config cfg{true, tc.window, tc.rank, tc.sigmoid};
                leap_q4_gdn_decode_fused(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                         tc.s_dim, tc.v_heads, tc.k_heads, tc.rows, kEps, nullptr,
                                         nullptr, nullptr, 0, 0u, cfg);
                _exit(0);
            }
            int status = 0;
            require(waitpid(child, &status, 0) == child, "wait q4 fused abort");
            require(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, tc.name);
            std::printf("PASS: CCT Q4-Fused [%s] -> SIGABRT\n", tc.name);
            continue;
        }

        const int conv_heads = 2 * tc.k_heads + tc.v_heads;
        const int conv_dim = conv_heads * kHeadDim;
        const int d_inner = tc.v_heads * kHeadDim;
        const size_t qg_stride = size_t(conv_dim + d_inner);
        const size_t state_floats = size_t(tc.v_heads) * kPackedHeadFloats;
        const size_t past_floats = size_t(conv_dim) * 3;
        const int total_steps = tc.prewarm_steps + std::max(0, tc.rows);

        std::mt19937 rng(9401u + unsigned(tc.v_heads * 37 + tc.rows * 13 + tc.window));
        std::normal_distribution<float> nd(0.0f, 0.55f);
        std::normal_distribution<float> wd(0.0f, 0.25f);
        std::uniform_real_distribution<float> a_dist(-0.35f, -0.05f);
        std::uniform_real_distribution<float> dt_dist(-1.0f, 0.5f);
        std::uniform_real_distribution<float> norm_dist(0.7f, 1.3f);

        std::vector<float> h_qg(size_t(std::max(1, total_steps)) * qg_stride);
        std::vector<float> h_ba(size_t(std::max(1, total_steps)) * 2 * tc.v_heads);
        std::vector<float> h_cw(size_t(conv_dim) * 4);
        std::vector<float> h_past(past_floats);
        std::vector<float> h_dt(tc.v_heads), h_a(tc.v_heads), h_onorm(kHeadDim);
        for (float& x : h_qg) x = nd(rng);
        for (float& x : h_ba) x = nd(rng);
        for (float& x : h_cw) x = wd(rng);
        for (float& x : h_past) x = nd(rng);
        for (float& x : h_dt) x = dt_dist(rng);
        for (float& x : h_a) x = a_dist(rng);
        for (float& x : h_onorm) x = norm_dist(rng);

        const int active_rows = std::max(1, tc.rows);
        DevBuf<float> d_qg(h_qg.size()), d_ba(h_ba.size()), d_cw(h_cw.size()), d_past(past_floats);
        DevBuf<float> d_qkv_tmp(size_t(active_rows) * conv_dim);
        DevBuf<float> d_a_tmp(size_t(active_rows) * tc.v_heads), d_b_tmp(size_t(active_rows) * tc.v_heads);
        DevBuf<float> d_dt(tc.v_heads), d_a(tc.v_heads), d_onorm(kHeadDim);
        DevBuf<float> d_state(state_floats), d_out(size_t(active_rows) * d_inner);
        DevBuf<TestQ8Block> d_xq(tc.with_xq ? d_out.n / 32 : 0);
        const size_t snap_guard = 64;
        const size_t snap_stride = past_floats + state_floats + snap_guard;
        const int snap_slots = std::max(2, active_rows + 1);
        DevBuf<float> d_snap(size_t(snap_slots) * snap_stride);
        upload(d_qg.p, h_qg); upload(d_ba.p, h_ba); upload(d_cw.p, h_cw); upload(d_past.p, h_past);
        upload(d_dt.p, h_dt); upload(d_a.p, h_a); upload(d_onorm.p, h_onorm);
        hip_check(hipMemset(d_state.p, 0, d_state.n * sizeof(float)), "cct q4 zero state");
        hip_check(hipMemset(d_snap.p, int(kSentinelWord & 0xffu), d_snap.n * sizeof(float)), "cct q4 snap poison");

        std::vector<double> ref_state_fp64(size_t(tc.v_heads) * kFp32HeadFloats, 0.0);
        std::vector<float> ref_past = h_past;
        std::vector<std::vector<float>> ref_snap_past;
        std::vector<std::vector<double>> ref_snap_state;

        if (tc.prewarm_steps > 0) {
            const int pw_win = tc.state_mode == StateMode::ShrinkFromW16 ? kMaxWindow : tc.window;
            const Config pw_cfg{true, pw_win, tc.rank, tc.sigmoid};
            DevBuf<float> pw_qkv(size_t(tc.prewarm_steps) * conv_dim);
            DevBuf<float> pw_a(size_t(tc.prewarm_steps) * tc.v_heads);
            DevBuf<float> pw_b(size_t(tc.prewarm_steps) * tc.v_heads);
            DevBuf<float> pw_out(size_t(tc.prewarm_steps) * d_inner);
            leap_q4_gdn_decode_fused(d_qg.p, d_ba.p, d_cw.p, d_past.p, pw_qkv.p, pw_a.p, pw_b.p,
                                     d_dt.p, d_a.p, d_state.p, d_onorm.p, pw_out.p, nullptr,
                                     tc.s_dim, tc.v_heads, tc.k_heads, tc.prewarm_steps, kEps, nullptr,
                                     nullptr, nullptr, 0, 0u, pw_cfg);
            std::vector<float> pw_out_ref;
            cpu_q4_fused_step(h_qg, h_ba, h_cw, h_dt, h_a, h_onorm, ref_past, ref_state_fp64,
                              pw_out_ref, ref_snap_past, ref_snap_state,
                              tc.k_heads, tc.v_heads, tc.prewarm_steps, tc.sigmoid, false, false, 0u);
        }

        if (tc.state_mode == StateMode::CorruptNonZero) {
            std::vector<float> junk(kPackedHeadFloats, 1.0f);
            hip_check(hipMemcpy(d_state.p, junk.data(), junk.size() * sizeof(float), hipMemcpyHostToDevice),
                      "poison head0 nonzero");
        } else if (tc.state_mode == StateMode::CorruptHeader) {
            PackedHead bad{};
            bad.hdr = {kPackMagic, kMaxWindow, 0u};
            hip_check(hipMemcpy(d_state.p, &bad.hdr, sizeof(bad.hdr), hipMemcpyHostToDevice),
                      "poison head0 header");
        }

        std::vector<float> out_bait(d_out.n, 1.25f);
        upload(d_out.p, out_bait);
        std::vector<TestQ8Block> xq_bait(d_xq.n);
        if (tc.with_xq) {
            for (auto& blk : xq_bait) {
                blk.d = 0x3c00u;
                blk.s = 0x3c00u;
                std::memset(blk.qs, 7, sizeof(blk.qs));
            }
            upload(d_xq.p, xq_bait);
        }

        std::vector<float> pre_state, pre_past;
        if (tc.expect == Outcome::NoOp || tc.expect == Outcome::PoisonNaN) {
            pre_state.resize(d_state.n);
            pre_past.resize(d_past.n);
            download(pre_state, d_state.p);
            download(pre_past, d_past.p);
        }

        const size_t qg_off = size_t(tc.prewarm_steps) * qg_stride;
        const size_t ba_off = size_t(tc.prewarm_steps) * 2 * tc.v_heads;
        float* sp_ptr = tc.snap_past ? d_snap.p : nullptr;
        float* ss_ptr = tc.snap_state ? (d_snap.p + past_floats) : nullptr;
        const Config cfg{true, tc.window, tc.rank, tc.sigmoid};

        leap_q4_gdn_decode_fused(d_qg.p + qg_off, d_ba.p + ba_off, d_cw.p, d_past.p,
                                 d_qkv_tmp.p, d_a_tmp.p, d_b_tmp.p, d_dt.p, d_a.p, d_state.p,
                                 d_onorm.p, d_out.p, tc.with_xq ? d_xq.p : nullptr,
                                 tc.s_dim, tc.v_heads, tc.k_heads, tc.rows, kEps, nullptr,
                                 sp_ptr, ss_ptr, snap_stride, tc.snaps, cfg);
        hip_check(hipDeviceSynchronize(), "cct q4 fused sync");

        if (tc.expect == Outcome::NoOp) {
            std::vector<float> got_out(d_out.n), got_state(d_state.n), got_past(d_past.n), got_snap(d_snap.n);
            download(got_out, d_out.p); download(got_state, d_state.p);
            download(got_past, d_past.p); download(got_snap, d_snap.p);
            require(got_out == out_bait && got_state == pre_state && got_past == pre_past,
                    "rows<=0 must not mutate out/state/past");
            for (float f : got_snap) {
                std::uint32_t w; std::memcpy(&w, &f, 4);
                require(w == kSentinelWord, "rows<=0 must not mutate snap");
            }
            if (tc.with_xq) {
                std::vector<TestQ8Block> got_xq(d_xq.n);
                download(got_xq, d_xq.p);
                require(std::memcmp(got_xq.data(), xq_bait.data(), got_xq.size() * sizeof(TestQ8Block)) == 0,
                        "rows<=0 must not mutate out_xq");
            }
            std::printf("PASS: CCT Q4-Fused [%s] -> NoOp\n", tc.name);
            continue;
        }

        if (tc.expect == Outcome::PoisonNaN) {
            std::vector<float> got_out(d_out.n), got_state(d_state.n);
            download(got_out, d_out.p); download(got_state, d_state.p);
            for (int r = 0; r < tc.rows; ++r) {
                for (int j = 0; j < kHeadDim; ++j)
                    require(std::isnan(got_out[size_t(r) * d_inner + j]),
                            "corrupt head 0 out must be poisoned to NaN");
                for (int h = 1; h < tc.v_heads; ++h)
                    for (int j = 0; j < kHeadDim; ++j)
                        require(std::isfinite(got_out[size_t(r) * d_inner + h * kHeadDim + j]),
                                "healthy head must stay finite alongside corrupt head 0");
            }
            // Corrupt head 0 state bytes must not be overwritten.
            require(std::memcmp(got_state.data(), pre_state.data(), kPackedHeadFloats * sizeof(float)) == 0,
                    "corrupt head 0 slot must remain untouched");
            if (tc.with_xq) {
                std::vector<TestQ8Block> got_xq(d_xq.n);
                download(got_xq, d_xq.p);
                for (int r = 0; r < tc.rows; ++r) {
                    for (int b = 0; b < 4; ++b) {
                        const auto& blk = got_xq[size_t(r) * (d_inner / 32) + b];
                        const float d = half_bits_to_float(blk.d);
                        const float s = half_bits_to_float(blk.s);
                        if (std::isfinite(d) || std::isfinite(s)) {
                            std::fprintf(stderr, "FAIL [%s]: corrupt head 0 row=%d blk=%d leaked finite out_xq (d=%g s=%g)\n",
                                         tc.name, r, b, d, s);
                            require(false, "corrupt head out_xq must be poisoned non-finite (no stale finite bait)");
                        }
                    }
                }
            }
            std::printf("PASS: CCT Q4-Fused [%s] -> PoisonNaN\n", tc.name);
            continue;
        }

        // MatchOracle: verify out, past, materialized state, snapshots, and Q8_1 blocks.
        std::vector<float> sub_qg(h_qg.begin() + ptrdiff_t(qg_off), h_qg.end());
        std::vector<float> sub_ba(h_ba.begin() + ptrdiff_t(ba_off), h_ba.end());
        std::vector<float> ref_out;
        cpu_q4_fused_step(sub_qg, sub_ba, h_cw, h_dt, h_a, h_onorm, ref_past, ref_state_fp64,
                          ref_out, ref_snap_past, ref_snap_state,
                          tc.k_heads, tc.v_heads, tc.rows, tc.sigmoid,
                          tc.snap_past, tc.snap_state, tc.snaps);

        std::vector<float> got_out(d_out.n), got_past(d_past.n);
        download(got_out, d_out.p); download(got_past, d_past.p);
        double max_past_err = 0.0;
        for (size_t i = 0; i < past_floats; ++i)
            max_past_err = std::max(max_past_err, std::abs(double(got_past[i]) - double(ref_past[i])));
        require(max_past_err < 1e-5, "conv4 past mismatch");

        DevBuf<float> d_mat(ref_state_fp64.size());
        leap_gdn_materialize(d_state.p, d_mat.p, tc.v_heads, kHeadDim, nullptr);
        hip_check(hipDeviceSynchronize(), "cct q4 mat sync");
        std::vector<float> got_state(d_mat.n), ref_state_f(ref_state_fp64.size());
        download(got_state, d_mat.p);
        for (size_t i = 0; i < ref_state_f.size(); ++i) ref_state_f[i] = float(ref_state_fp64[i]);

        const double out_err = rel_l2_finite(got_out, ref_out);
        const double st_err = rel_l2_finite(got_state, ref_state_f);
        const double out_tol = tc.rank == 0 ? 8e-3 : 3e-3;
        const double st_tol = tc.rank == 0 ? 1.2e-2 : 5e-3;
        require(out_err <= out_tol, "Q4 fused out rel_l2 exceeded gate");
        require(st_err <= st_tol, "Q4 fused state rel_l2 exceeded gate");

        if (tc.with_xq) {
            std::vector<TestQ8Block> got_xq(d_xq.n);
            download(got_xq, d_xq.p);
            const int blks_per_row = d_inner / 32;
            for (int r = 0; r < tc.rows; ++r) {
                for (int b = 0; b < blks_per_row; ++b) {
                    const auto& blk = got_xq[size_t(r) * blks_per_row + b];
                    const float d = half_bits_to_float(blk.d);
                    const float s = half_bits_to_float(blk.s);
                    require(std::isfinite(d) && std::isfinite(s), "Q8_1 metadata finite");
                    std::vector<float> gb(32), rb(32);
                    for (int k = 0; k < 32; ++k) {
                        gb[k] = d * float(blk.qs[k]);
                        rb[k] = got_out[size_t(r) * d_inner + size_t(b) * 32 + k];
                    }
                    require(rel_l2_finite(gb, rb) <= 0.025, "Q4 fused out_xq block rel_l2 > 2.5%");
                }
            }
        }

        if (tc.snap_past || tc.snap_state) {
            std::vector<float> got_snap(d_snap.n);
            download(got_snap, d_snap.p);
            const unsigned active_snaps = tc.snaps & ((1u << tc.rows) - 1u);
            const int n_snaps = __builtin_popcount(active_snaps);
            for (int s = 0; s < n_snaps; ++s) {
                const size_t base = size_t(s) * snap_stride;
                if (tc.snap_past) {
                    double sp_err = 0.0;
                    for (size_t i = 0; i < past_floats; ++i)
                        sp_err = std::max(sp_err, std::abs(double(got_snap[base + i]) - double(ref_snap_past[s][i])));
                    require(sp_err < 1e-5, "snap_past mismatch");
                } else {
                    for (size_t i = 0; i < past_floats; ++i) {
                        std::uint32_t w; std::memcpy(&w, &got_snap[base + i], 4);
                        require(w == kSentinelWord, "snap_past nullptr must not write");
                    }
                }
                if (tc.snap_state) {
                    DevBuf<float> d_smat(ref_state_fp64.size());
                    leap_gdn_materialize(d_snap.p + base + past_floats, d_smat.p, tc.v_heads, kHeadDim, nullptr);
                    hip_check(hipDeviceSynchronize(), "cct q4 snap mat");
                    std::vector<float> gs(d_smat.n), rs(ref_state_fp64.size());
                    download(gs, d_smat.p);
                    for (size_t i = 0; i < rs.size(); ++i) rs[i] = float(ref_snap_state[s][i]);
                    require(rel_l2_finite(gs, rs) <= st_tol, "snap_state mismatch");
                } else {
                    for (size_t i = 0; i < state_floats; ++i) {
                        std::uint32_t w; std::memcpy(&w, &got_snap[base + past_floats + i], 4);
                        require(w == kSentinelWord, "snap_state nullptr must not write");
                    }
                }
                for (size_t i = past_floats + state_floats; i < snap_stride; ++i) {
                    std::uint32_t w; std::memcpy(&w, &got_snap[base + i], 4);
                    require(w == kSentinelWord, "snap guard overwritten");
                }
            }
            for (size_t i = size_t(n_snaps) * snap_stride; i < got_snap.size(); ++i) {
                std::uint32_t w; std::memcpy(&w, &got_snap[i], 4);
                require(w == kSentinelWord, "unused snap slot overwritten");
            }

            // Rollback test: restore first snapshot (if both past+state captured & rows >= 2), replay tail.
            if (tc.snap_past && tc.snap_state && tc.rows >= 2 && n_snaps >= 1) {
                int first_t = 0;
                while (((active_snaps >> first_t) & 1u) == 0u) ++first_t;
                const int rem = tc.rows - (first_t + 1);
                if (rem > 0) {
                    hip_check(hipMemcpy(d_past.p, d_snap.p, past_floats * sizeof(float), hipMemcpyDeviceToDevice),
                              "rollback past");
                    hip_check(hipMemcpy(d_state.p, d_snap.p + past_floats, state_floats * sizeof(float),
                                        hipMemcpyDeviceToDevice), "rollback state");
                    const size_t r_off = size_t(first_t + 1);
                    DevBuf<float> r_out(size_t(rem) * d_inner);
                    leap_q4_gdn_decode_fused(d_qg.p + qg_off + r_off * qg_stride,
                                             d_ba.p + ba_off + r_off * 2 * tc.v_heads,
                                             d_cw.p, d_past.p, d_qkv_tmp.p, d_a_tmp.p, d_b_tmp.p,
                                             d_dt.p, d_a.p, d_state.p, d_onorm.p, r_out.p, nullptr,
                                             tc.s_dim, tc.v_heads, tc.k_heads, rem, kEps, nullptr,
                                             nullptr, nullptr, 0, 0u, cfg);
                    hip_check(hipDeviceSynchronize(), "rollback replay sync");
                    std::vector<float> got_r(r_out.n), ref_tail(ref_out.begin() + ptrdiff_t(r_off * d_inner), ref_out.end());
                    download(got_r, r_out.p);
                    require(rel_l2_finite(got_r, ref_tail) <= out_tol, "rollback replay out mismatch");
                }
            }
        }
        std::printf("PASS: CCT Q4-Fused [%s] out=%.4g state=%.4g\n", tc.name, out_err, st_err);
    }
}

void test_corrupt_out_q8_all_paths() {
    // Adversarial check across all 4 compact-state kernel paths when out_q8 is pre-filled
    // with finite Q8_1 bait (d=1.0, s=1.0, qs=1): a corrupted head slot must fail-closed
    // by writing NaN to out AND non-finite d/s to every Q8_1 block of every affected row,
    // without modifying the corrupted slot bytes or disturbing healthy slots/heads.
    struct TestQ8Block {
        std::uint16_t d;
        std::uint16_t s;
        std::int8_t qs[32];
    };
    static_assert(sizeof(TestQ8Block) == 36, "Q8_1 block size must be 36 bytes");
    constexpr float kEps = 1e-6f;
    constexpr int kBlocksPerHead = kHeadDim / 32;
    const Config cfg{true, kMaxWindow, kMaxRank, true};

    auto make_bait = [](std::size_t n_blocks) {
        TestQ8Block bait{};
        bait.d = 0x3c00u;  // 1.0f
        bait.s = 0x3c00u;  // 1.0f
        std::memset(bait.qs, 1, sizeof(bait.qs));
        return std::vector<TestQ8Block>(n_blocks, bait);
    };
    auto make_corrupt_head = []() {
        std::vector<std::uint8_t> raw(kPackedHeadBytes, 0);
        // Non-zero bytes without kPackMagic -> corrupt compact slot
        raw[0] = 0xDEu;
        raw[1] = 0xADu;
        raw[7] = 0x42u;
        raw[16] = 0x5Au;
        raw[kPackedHeadBytes - 1] = 0xA5u;
        return raw;
    };
    auto verify_results = [&](const char* label,
                              const std::vector<float>& out,
                              const std::vector<TestQ8Block>& q8,
                              int total_rows, int n_head,
                              int corrupt_row_begin, int corrupt_row_end,
                              int corrupt_head,
                              const std::vector<std::uint8_t>& corrupt_before,
                              const std::vector<std::uint8_t>& corrupt_after) {
        require(corrupt_before == corrupt_after, "corrupt compact head slot must not be mutated");
        for (int r = 0; r < total_rows; ++r) {
            for (int h = 0; h < n_head; ++h) {
                const bool is_corrupt = (r >= corrupt_row_begin && r < corrupt_row_end && h == corrupt_head);
                const std::size_t out_base = (std::size_t(r) * n_head + h) * kHeadDim;
                for (int j = 0; j < kHeadDim; ++j) {
                    if (is_corrupt) {
                        require(std::isnan(out[out_base + j]), "corrupt head out must be NaN");
                    } else {
                        require(std::isfinite(out[out_base + j]), "healthy head/slot out must remain finite");
                    }
                }
                const std::size_t q8_base = (std::size_t(r) * n_head + h) * kBlocksPerHead;
                for (int b = 0; b < kBlocksPerHead; ++b) {
                    const auto& blk = q8[q8_base + b];
                    const float d = half_bits_to_float(blk.d);
                    const float s = half_bits_to_float(blk.s);
                    if (is_corrupt) {
                        require(!std::isfinite(d) && !std::isfinite(s),
                                "corrupt head out_q8 block must be poisoned non-finite (no stale finite bait)");
                    } else {
                        require(std::isfinite(d) && std::isfinite(s),
                                "healthy head/slot out_q8 block must remain finite");
                    }
                }
            }
        }
        std::printf("PASS: corrupt out_q8 fail-closed [%s]\n", label);
    };

    const auto corrupt_bytes = make_corrupt_head();

    // 1. leap_gdn_step (skinny decode path: rows=2, n_head=16, window=16)
    {
        constexpr int n_head = 16, k_heads = 2, rows = 2;
        StepInputs in = make_inputs(n_head, k_heads, rows, 9101u);
        DevBuf<float> dq(in.qkv.size()), da(in.alpha.size()), db(in.beta.size()),
                      ddt(in.dt.size()), dav(in.a.size()), dz(in.z.size()), don(in.o_norm.size());
        DevBuf<float> ds(std::size_t(n_head) * kPackedHeadFloats);
        DevBuf<float> dout(std::size_t(rows) * n_head * kHeadDim);
        DevBuf<TestQ8Block> dq8(dout.n / 32);
        upload(dq.p, in.qkv); upload(da.p, in.alpha); upload(db.p, in.beta);
        upload(ddt.p, in.dt); upload(dav.p, in.a); upload(dz.p, in.z); upload(don.p, in.o_norm);
        hip_check(hipMemset(ds.p, 0, ds.n * sizeof(float)), "corrupt skinny zero");
        hip_check(hipMemcpy(ds.p, corrupt_bytes.data(), corrupt_bytes.size(), hipMemcpyHostToDevice),
                  "corrupt skinny head0");
        upload(dq8.p, make_bait(dq8.n));

        leap_gdn_step(dq.p, da.p, db.p, ddt.p, dav.p, ds.p, dz.p, don.p, dout.p,
                      kHeadDim, n_head, k_heads, rows, kEps, nullptr, nullptr, 0, 0u, cfg, dq8.p);
        hip_check(hipDeviceSynchronize(), "corrupt skinny sync");

        std::vector<float> hout(dout.n);
        std::vector<TestQ8Block> hq8(dq8.n);
        std::vector<std::uint8_t> after(kPackedHeadBytes);
        download(hout, dout.p); download(hq8, dq8.p);
        hip_check(hipMemcpy(after.data(), ds.p, after.size(), hipMemcpyDeviceToHost), "corrupt skinny slot");
        verify_results("leap_gdn_step_skinny", hout, hq8, rows, n_head, 0, rows, 0, corrupt_bytes, after);
    }

    // 2. leap_gdn_step_seqs (non-skinny multi-slot path with row0 != 0)
    {
        constexpr int n_head = 8, k_heads = 2, rows = 5;
        StepInputs in = make_inputs(n_head, k_heads, rows, 9102u);
        DevBuf<float> dq(in.qkv.size()), da(in.alpha.size()), db(in.beta.size()),
                      ddt(in.dt.size()), dav(in.a.size()), dz(in.z.size()), don(in.o_norm.size());
        DevBuf<float> ds0(std::size_t(n_head) * kPackedHeadFloats),
                      ds1(std::size_t(n_head) * kPackedHeadFloats);
        DevBuf<float> dout(std::size_t(rows) * n_head * kHeadDim);
        DevBuf<TestQ8Block> dq8(dout.n / 32);
        upload(dq.p, in.qkv); upload(da.p, in.alpha); upload(db.p, in.beta);
        upload(ddt.p, in.dt); upload(dav.p, in.a); upload(dz.p, in.z); upload(don.p, in.o_norm);
        hip_check(hipMemset(ds0.p, 0, ds0.n * sizeof(float)), "corrupt seqs s0");
        hip_check(hipMemset(ds1.p, 0, ds1.n * sizeof(float)), "corrupt seqs s1");
        hip_check(hipMemcpy(ds1.p, corrupt_bytes.data(), corrupt_bytes.size(), hipMemcpyHostToDevice),
                  "corrupt seqs s1 head0");
        upload(dq8.p, make_bait(dq8.n));

        SeqBatch sb{2, {0, 2}, {2, 3}, {ds0.p, ds1.p}, {nullptr, nullptr}};
        leap_gdn_step_seqs(dq.p, da.p, db.p, ddt.p, dav.p, sb, dz.p, don.p, dout.p,
                           kHeadDim, n_head, k_heads, rows, kEps, nullptr, cfg, dq8.p);
        hip_check(hipDeviceSynchronize(), "corrupt seqs sync");

        std::vector<float> hout(dout.n);
        std::vector<TestQ8Block> hq8(dq8.n);
        std::vector<std::uint8_t> after(kPackedHeadBytes);
        download(hout, dout.p); download(hq8, dq8.p);
        hip_check(hipMemcpy(after.data(), ds1.p, after.size(), hipMemcpyDeviceToHost), "corrupt seqs slot1");
        verify_results("leap_gdn_step_seqs_row0_2", hout, hq8, rows, n_head, 2, 5, 0, corrupt_bytes, after);
    }

    // 3. leap_gdn_verify_layer (V1 sliced, row0=2, anchor + draft = 2 rows on slot 1)
    {
        constexpr int slots = 2, n_head = 8, k_heads = 2, rows = 4, conv_k = 4;
        const int ch = (2 * k_heads + n_head) * kHeadDim;
        const int pf = ch * (conv_k - 1);
        StepInputs in = make_inputs(n_head, k_heads, rows, 9103u);
        std::vector<float> hconv(conv_k * ch, 0.25f);
        DevBuf<float> dproj(in.qkv.size()), dconv(hconv.size()), dqkv(rows * ch),
                      da(in.alpha.size()), db(in.beta.size()), ddt(in.dt.size()),
                      dav(in.a.size()), dz(in.z.size()), don(in.o_norm.size());
        DevBuf<float> dstate(slots * std::size_t(n_head) * kPackedHeadFloats),
                      dpast(slots * std::size_t(pf));
        DevBuf<float> dws(leap_gdn_verify_bytes(VerifyBatch::kMax, n_head, ch) / sizeof(float));
        DevBuf<float> dout(std::size_t(rows) * n_head * kHeadDim);
        DevBuf<TestQ8Block> dq8(dout.n / 32);
        upload(dproj.p, in.qkv); upload(dconv.p, hconv); upload(da.p, in.alpha); upload(db.p, in.beta);
        upload(ddt.p, in.dt); upload(dav.p, in.a); upload(dz.p, in.z); upload(don.p, in.o_norm);
        hip_check(hipMemset(dstate.p, 0, dstate.n * sizeof(float)), "corrupt v1 state");
        hip_check(hipMemset(dpast.p, 0, dpast.n * sizeof(float)), "corrupt v1 past");
        float* s1 = dstate.p + std::size_t(n_head) * kPackedHeadFloats;
        hip_check(hipMemcpy(s1, corrupt_bytes.data(), corrupt_bytes.size(), hipMemcpyHostToDevice),
                  "corrupt v1 s1 head0");
        upload(dq8.p, make_bait(dq8.n));

        VerifyBatch vb{slots, 0b11u};  // slot 0: rows 0..1, slot 1: rows 2..3
        vb.state[0] = dstate.p; vb.state[1] = s1;
        vb.past[0] = dpast.p;   vb.past[1] = dpast.p + pf;
        leap_gdn_verify_layer(vb, dws.p, dproj.p, dconv.p, dqkv.p, da.p, db.p,
                              ddt.p, dav.p, dz.p, don.p, dout.p, n_head, k_heads,
                              kEps, nullptr, cfg, dq8.p);
        hip_check(hipDeviceSynchronize(), "corrupt v1 sync");

        std::vector<float> hout(dout.n);
        std::vector<TestQ8Block> hq8(dq8.n);
        std::vector<std::uint8_t> after(kPackedHeadBytes);
        download(hout, dout.p); download(hq8, dq8.p);
        hip_check(hipMemcpy(after.data(), s1, after.size(), hipMemcpyDeviceToHost), "corrupt v1 slot1");
        verify_results("leap_gdn_verify_layer_v1_row0_2", hout, hq8, rows, n_head, 2, 4, 0, corrupt_bytes, after);
    }

    // 4. leap_gdn_verify_layer_v2 (V2 chain, row0=2, anchor + 2 drafts = 3 rows on slot 1)
    {
        constexpr int slots = 2, n_head = 8, k_heads = 2, rows = 5, conv_k = 4;
        const int ch = (2 * k_heads + n_head) * kHeadDim;
        const int pf = ch * (conv_k - 1);
        StepInputs in = make_inputs(n_head, k_heads, rows, 9104u);
        std::vector<float> hconv(conv_k * ch, 0.25f);
        DevBuf<float> dproj(in.qkv.size()), dconv(hconv.size()), dqkv(rows * ch),
                      da(in.alpha.size()), db(in.beta.size()), ddt(in.dt.size()),
                      dav(in.a.size()), dz(in.z.size()), don(in.o_norm.size());
        DevBuf<float> dstate(slots * std::size_t(n_head) * kPackedHeadFloats),
                      dpast(slots * std::size_t(pf));
        DevBuf<float> dws(leap_gdn_verify_bytes(VerifyBatch::kMax, n_head, ch) / sizeof(float));
        DevBuf<PackedHead> dvh(VerifyBatch::kMax * n_head);
        DevBuf<float> dout(std::size_t(rows) * n_head * kHeadDim);
        DevBuf<TestQ8Block> dq8(dout.n / 32);
        upload(dproj.p, in.qkv); upload(dconv.p, hconv); upload(da.p, in.alpha); upload(db.p, in.beta);
        upload(ddt.p, in.dt); upload(dav.p, in.a); upload(dz.p, in.z); upload(don.p, in.o_norm);
        hip_check(hipMemset(dstate.p, 0, dstate.n * sizeof(float)), "corrupt v2 state");
        hip_check(hipMemset(dpast.p, 0, dpast.n * sizeof(float)), "corrupt v2 past");
        float* s1 = dstate.p + std::size_t(n_head) * kPackedHeadFloats;
        hip_check(hipMemcpy(s1, corrupt_bytes.data(), corrupt_bytes.size(), hipMemcpyHostToDevice),
                  "corrupt v2 s1 head0");
        upload(dq8.p, make_bait(dq8.n));

        VerifyBatch vb{slots, (1u << 0) | (2u << 2)};  // slot 0: rows 0..1 (1 draft), slot 1: rows 2..4 (2 drafts)
        vb.state[0] = dstate.p; vb.state[1] = s1;
        vb.past[0] = dpast.p;   vb.past[1] = dpast.p + pf;
        leap_gdn_verify_layer_v2(vb, dws.p, dvh.p, dproj.p, dconv.p, dqkv.p, da.p, db.p,
                                 ddt.p, dav.p, dz.p, don.p, dout.p, n_head, k_heads,
                                 kEps, nullptr, cfg, dq8.p);
        hip_check(hipDeviceSynchronize(), "corrupt v2 sync");

        std::vector<float> hout(dout.n);
        std::vector<TestQ8Block> hq8(dq8.n);
        std::vector<std::uint8_t> after(kPackedHeadBytes);
        download(hout, dout.p); download(hq8, dq8.p);
        hip_check(hipMemcpy(after.data(), s1, after.size(), hipMemcpyDeviceToHost), "corrupt v2 slot1");
        verify_results("leap_gdn_verify_layer_v2_row0_2", hout, hq8, rows, n_head, 2, 5, 0, corrupt_bytes, after);
    }
}

void test_q4_packed_verify_and_seqs_parity() {
    struct TestQ8Block {
        std::uint16_t d;
        std::uint16_t s;
        std::int8_t qs[32];
    };
    static_assert(sizeof(TestQ8Block) == 36, "Q8_1 block size must be 36 bytes");
    constexpr float kEps = 1e-6f;

    Config cfg{};
    cfg.enabled = true;
    cfg.window = kMaxWindow;
    cfg.rank = kMaxRank;
    cfg.output_sigmoid = true;

    constexpr int n_head = 16, k_heads = 4, conv_k = 4;
    const int ch = (2 * k_heads + n_head) * kHeadDim;
    const int inner = n_head * kHeadDim;
    const int pf = ch * (conv_k - 1);
    const int qkv_gate_stride = ch + inner;
    const int ba_stride = 2 * n_head;

    auto pack_inputs = [&](const StepInputs& in, int rows,
                           std::vector<float>& qkv_gate, std::vector<float>& beta_alpha) {
        qkv_gate.assign(std::size_t(rows) * qkv_gate_stride, 0.0f);
        beta_alpha.assign(std::size_t(rows) * ba_stride, 0.0f);
        for (int r = 0; r < rows; ++r) {
            std::copy_n(in.qkv.data() + std::size_t(r) * ch, ch,
                        qkv_gate.data() + std::size_t(r) * qkv_gate_stride);
            std::copy_n(in.z.data() + std::size_t(r) * inner, inner,
                        qkv_gate.data() + std::size_t(r) * qkv_gate_stride + ch);
            // Qwen4 layout: beta FIRST [0..n_head-1], alpha SECOND [n_head..2*n_head-1].
            std::copy_n(in.beta.data() + std::size_t(r) * n_head, n_head,
                        beta_alpha.data() + std::size_t(r) * ba_stride);
            std::copy_n(in.alpha.data() + std::size_t(r) * n_head, n_head,
                        beta_alpha.data() + std::size_t(r) * ba_stride + n_head);
        }
    };

    std::vector<float> hconv(std::size_t(conv_k) * ch);
    for (std::size_t i = 0; i < hconv.size(); ++i)
        hconv[i] = 0.05f * float(int((i * 17 + 3) % 11) - 5);
    DevBuf<float> dconv(hconv.size());
    upload(dconv.p, hconv);

    // 1. V1 verify_layer packed vs unpacked across 18 steps (crosses W=16 commit boundary + keep).
    {
        constexpr int slots = 2, rows = 4;  // slot0: 2 rows (1 draft), slot1: 2 rows (1 draft)
        DevBuf<float> ds_ref(slots * std::size_t(n_head) * kPackedHeadFloats),
                      ds_got(slots * std::size_t(n_head) * kPackedHeadFloats),
                      dp_ref(slots * std::size_t(pf)), dp_got(slots * std::size_t(pf));
        DevBuf<float> dws_ref(leap_gdn_verify_bytes(VerifyBatch::kMax, n_head, ch) / sizeof(float)),
                      dws_got(leap_gdn_verify_bytes(VerifyBatch::kMax, n_head, ch) / sizeof(float));
        hip_check(hipMemset(ds_ref.p, 0, ds_ref.n * sizeof(float)), "v1 packed zero ref");
        hip_check(hipMemset(ds_got.p, 0, ds_got.n * sizeof(float)), "v1 packed zero got");
        hip_check(hipMemset(dp_ref.p, 0, dp_ref.n * sizeof(float)), "v1 packed zero past ref");
        hip_check(hipMemset(dp_got.p, 0, dp_got.n * sizeof(float)), "v1 packed zero past got");

        VerifyBatch vb_ref{slots, 0b11u}, vb_got{slots, 0b11u};
        for (int s = 0; s < slots; ++s) {
            vb_ref.state[s] = ds_ref.p + std::size_t(s) * n_head * kPackedHeadFloats;
            vb_got.state[s] = ds_got.p + std::size_t(s) * n_head * kPackedHeadFloats;
            vb_ref.past[s] = dp_ref.p + std::size_t(s) * pf;
            vb_got.past[s] = dp_got.p + std::size_t(s) * pf;
        }
        DevBuf<float> dproj(rows * ch), dqkv_ref(rows * ch), dqkv_got(rows * ch),
                      da_ref(rows * n_head), db_ref(rows * n_head),
                      da_got(rows * n_head), db_got(rows * n_head),
                      dqg(rows * qkv_gate_stride), dba(rows * ba_stride),
                      ddt(n_head), dav(n_head), dz(rows * inner), don(kHeadDim),
                      dout_ref(rows * inner), dout_got(rows * inner);
        DevBuf<TestQ8Block> dq8_ref(dout_ref.n / 32), dq8_got(dout_got.n / 32);

        for (int step = 0; step < 18; ++step) {
            StepInputs in = make_inputs(n_head, k_heads, rows, 9400u + unsigned(step));
            std::vector<float> hqg, hba;
            pack_inputs(in, rows, hqg, hba);
            upload(dproj.p, in.qkv); upload(da_ref.p, in.alpha); upload(db_ref.p, in.beta);
            upload(ddt.p, in.dt); upload(dav.p, in.a); upload(dz.p, in.z); upload(don.p, in.o_norm);
            upload(dqg.p, hqg); upload(dba.p, hba);

            leap_gdn_verify_layer(vb_ref, dws_ref.p, dproj.p, dconv.p, dqkv_ref.p, da_ref.p, db_ref.p,
                                  ddt.p, dav.p, dz.p, don.p, dout_ref.p, n_head, k_heads,
                                  kEps, nullptr, cfg, dq8_ref.p);
            leap_gdn_verify_layer(vb_got, dws_got.p, dqg.p, dconv.p, dqkv_got.p, da_got.p, db_got.p,
                                  ddt.p, dav.p, dqg.p + ch, don.p, dout_got.p, n_head, k_heads,
                                  kEps, nullptr, cfg, dq8_got.p,
                                  qkv_gate_stride, dba.p + n_head, dba.p, ba_stride);
            const unsigned kept = (step % 3 == 0) ? 0b11u : (step % 3 == 1 ? 0b01u : 0b10u);
            leap_gdn_verify_keep(vb_ref, dws_ref.p, kept, n_head, k_heads, nullptr, cfg);
            leap_gdn_verify_keep(vb_got, dws_got.p, kept, n_head, k_heads, nullptr, cfg);
            hip_check(hipDeviceSynchronize(), "v1 packed step sync");

            std::vector<float> o_ref(dout_ref.n), o_got(dout_got.n);
            std::vector<TestQ8Block> q_ref(dq8_ref.n), q_got(dq8_got.n);
            download(o_ref, dout_ref.p); download(o_got, dout_got.p);
            download(q_ref, dq8_ref.p); download(q_got, dq8_got.p);
            require(std::memcmp(o_ref.data(), o_got.data(), o_ref.size() * sizeof(float)) == 0,
                    "v1 packed verify output must be bitwise identical to split path");
            require(std::memcmp(q_ref.data(), q_got.data(), q_ref.size() * sizeof(TestQ8Block)) == 0,
                    "v1 packed verify out_q8 must be bitwise identical to split path");
        }
        std::vector<std::uint8_t> s_ref(ds_ref.n * sizeof(float)), s_got(ds_got.n * sizeof(float));
        hip_check(hipMemcpy(s_ref.data(), ds_ref.p, s_ref.size(), hipMemcpyDeviceToHost), "v1 state ref");
        hip_check(hipMemcpy(s_got.data(), ds_got.p, s_got.size(), hipMemcpyDeviceToHost), "v1 state got");
        require(std::memcmp(s_ref.data(), s_got.data(), s_ref.size()) == 0,
                "v1 packed verify final state must be bitwise identical to split path");
    }

    // 2. V2 chain verify_layer_v2 packed vs unpacked across 10 steps (1+2 drafts, crosses virtual boundary + keep).
    {
        constexpr int slots = 2, rows = 5;  // slot0: 1 draft (2 rows), slot1: 2 drafts (3 rows)
        const unsigned offers_v2 = (1u << 0) | (2u << 2);
        DevBuf<float> ds_ref(slots * std::size_t(n_head) * kPackedHeadFloats),
                      ds_got(slots * std::size_t(n_head) * kPackedHeadFloats),
                      dp_ref(slots * std::size_t(pf)), dp_got(slots * std::size_t(pf));
        DevBuf<float> dws_ref(leap_gdn_verify_bytes(VerifyBatch::kMax, n_head, ch) / sizeof(float)),
                      dws_got(leap_gdn_verify_bytes(VerifyBatch::kMax, n_head, ch) / sizeof(float));
        DevBuf<PackedHead> dvh_ref(VerifyBatch::kMax * n_head), dvh_got(VerifyBatch::kMax * n_head);
        hip_check(hipMemset(ds_ref.p, 0, ds_ref.n * sizeof(float)), "v2 packed zero ref");
        hip_check(hipMemset(ds_got.p, 0, ds_got.n * sizeof(float)), "v2 packed zero got");
        hip_check(hipMemset(dp_ref.p, 0, dp_ref.n * sizeof(float)), "v2 packed zero past ref");
        hip_check(hipMemset(dp_got.p, 0, dp_got.n * sizeof(float)), "v2 packed zero past got");

        VerifyBatch vb_ref{slots, offers_v2}, vb_got{slots, offers_v2};
        for (int s = 0; s < slots; ++s) {
            vb_ref.state[s] = ds_ref.p + std::size_t(s) * n_head * kPackedHeadFloats;
            vb_got.state[s] = ds_got.p + std::size_t(s) * n_head * kPackedHeadFloats;
            vb_ref.past[s] = dp_ref.p + std::size_t(s) * pf;
            vb_got.past[s] = dp_got.p + std::size_t(s) * pf;
        }
        DevBuf<float> dproj(rows * ch), dqkv_ref(rows * ch), dqkv_got(rows * ch),
                      da_ref(rows * n_head), db_ref(rows * n_head),
                      da_got(rows * n_head), db_got(rows * n_head),
                      dqg(rows * qkv_gate_stride), dba(rows * ba_stride),
                      ddt(n_head), dav(n_head), dz(rows * inner), don(kHeadDim),
                      dout_ref(rows * inner), dout_got(rows * inner);
        DevBuf<TestQ8Block> dq8_ref(dout_ref.n / 32), dq8_got(dout_got.n / 32);

        for (int step = 0; step < 10; ++step) {
            StepInputs in = make_inputs(n_head, k_heads, rows, 9500u + unsigned(step));
            std::vector<float> hqg, hba;
            pack_inputs(in, rows, hqg, hba);
            upload(dproj.p, in.qkv); upload(da_ref.p, in.alpha); upload(db_ref.p, in.beta);
            upload(ddt.p, in.dt); upload(dav.p, in.a); upload(dz.p, in.z); upload(don.p, in.o_norm);
            upload(dqg.p, hqg); upload(dba.p, hba);

            leap_gdn_verify_layer_v2(vb_ref, dws_ref.p, dvh_ref.p, dproj.p, dconv.p, dqkv_ref.p, da_ref.p, db_ref.p,
                                     ddt.p, dav.p, dz.p, don.p, dout_ref.p, n_head, k_heads,
                                     kEps, nullptr, cfg, dq8_ref.p);
            leap_gdn_verify_layer_v2(vb_got, dws_got.p, dvh_got.p, dqg.p, dconv.p, dqkv_got.p, da_got.p, db_got.p,
                                     ddt.p, dav.p, dqg.p + ch, don.p, dout_got.p, n_head, k_heads,
                                     kEps, nullptr, cfg, dq8_got.p,
                                     qkv_gate_stride, dba.p + n_head, dba.p, ba_stride);
            const std::uint32_t kept = (step % 2 == 0) ? ((1u << 0) | (2u << 2)) : ((0u << 0) | (1u << 2));
            leap_gdn_verify_keep_layers_v2(vb_ref, dws_ref.p, kept, n_head, k_heads, 1, 0, 0, nullptr, cfg);
            leap_gdn_verify_keep_layers_v2(vb_got, dws_got.p, kept, n_head, k_heads, 1, 0, 0, nullptr, cfg);
            hip_check(hipDeviceSynchronize(), "v2 packed step sync");

            std::vector<float> o_ref(dout_ref.n), o_got(dout_got.n);
            std::vector<TestQ8Block> q_ref(dq8_ref.n), q_got(dq8_got.n);
            download(o_ref, dout_ref.p); download(o_got, dout_got.p);
            download(q_ref, dq8_ref.p); download(q_got, dq8_got.p);
            require(std::memcmp(o_ref.data(), o_got.data(), o_ref.size() * sizeof(float)) == 0,
                    "v2 packed chain output must be bitwise identical to split path");
            require(std::memcmp(q_ref.data(), q_got.data(), q_ref.size() * sizeof(TestQ8Block)) == 0,
                    "v2 packed chain out_q8 must be bitwise identical to split path");
        }
        std::vector<std::uint8_t> s_ref(ds_ref.n * sizeof(float)), s_got(ds_got.n * sizeof(float));
        hip_check(hipMemcpy(s_ref.data(), ds_ref.p, s_ref.size(), hipMemcpyDeviceToHost), "v2 state ref");
        hip_check(hipMemcpy(s_got.data(), ds_got.p, s_got.size(), hipMemcpyDeviceToHost), "v2 state got");
        require(std::memcmp(s_ref.data(), s_got.data(), s_ref.size()) == 0,
                "v2 packed chain final state must be bitwise identical to split path");
    }

    // 3. leap_q4_gdn_step_seqs_fused (single-row skinny AND multi-row state path, crossing W=16 + past_snap).
    for (int mode = 0; mode < 2; ++mode) {
        constexpr int slots = 2;
        const int r0 = mode == 0 ? 1 : 2;
        const int r1 = mode == 0 ? 1 : 1;
        const int rows = r0 + r1;
        DevBuf<float> ds_ref(slots * std::size_t(n_head) * kPackedHeadFloats),
                      ds_got(slots * std::size_t(n_head) * kPackedHeadFloats),
                      dp_ref(slots * std::size_t(pf)), dp_got(slots * std::size_t(pf)),
                      dsnap_ref(slots * std::size_t(n_head) * kPackedHeadFloats),
                      dsnap_got(slots * std::size_t(n_head) * kPackedHeadFloats),
                      dpsnap_got(slots * std::size_t(pf));
        hip_check(hipMemset(ds_ref.p, 0, ds_ref.n * sizeof(float)), "seqs fused zero ref");
        hip_check(hipMemset(ds_got.p, 0, ds_got.n * sizeof(float)), "seqs fused zero got");
        hip_check(hipMemset(dp_ref.p, 0, dp_ref.n * sizeof(float)), "seqs fused zero past ref");
        hip_check(hipMemset(dp_got.p, 0, dp_got.n * sizeof(float)), "seqs fused zero past got");

        std::vector<float> hpast_ref(slots * std::size_t(pf), 0.0f);
        DevBuf<float> dqkv_ref(rows * ch), dqkv_got(rows * ch),
                      da_ref(rows * n_head), db_ref(rows * n_head),
                      da_got(rows * n_head), db_got(rows * n_head),
                      dqg(rows * qkv_gate_stride), dba(rows * ba_stride),
                      ddt(n_head), dav(n_head), dz(rows * inner), don(kHeadDim),
                      dout_ref(rows * inner), dout_got(rows * inner);
        DevBuf<TestQ8Block> dq8_ref(dout_ref.n / 32), dq8_got(dout_got.n / 32);

        SeqBatch sb_ref{slots, {0, r0}, {r0, r1},
                        {ds_ref.p, ds_ref.p + std::size_t(n_head) * kPackedHeadFloats},
                        {mode == 1 ? dsnap_ref.p : nullptr, nullptr}};
        SeqBatch sb_got{slots, {0, r0}, {r0, r1},
                        {ds_got.p, ds_got.p + std::size_t(n_head) * kPackedHeadFloats},
                        {mode == 1 ? dsnap_got.p : nullptr, nullptr}};
        float* past_ptrs[slots] = {dp_got.p, dp_got.p + pf};
        float* past_snap_ptrs[slots] = {mode == 1 ? dpsnap_got.p : nullptr, nullptr};

        for (int step = 0; step < 18; ++step) {
            StepInputs in = make_inputs(n_head, k_heads, rows, 9600u + unsigned(mode * 100 + step));
            std::vector<float> hqg, hba;
            pack_inputs(in, rows, hqg, hba);
            // CPU reference conv4+SiLU for reference leap_gdn_step_seqs input.
            std::vector<float> hqkv_conv(rows * ch, 0.0f);
            std::vector<float> hpast_snap_exp(pf, 0.0f);
            for (int s = 0; s < slots; ++s) {
                const int first = sb_ref.first[s], cnt = sb_ref.rows[s];
                float* p = hpast_ref.data() + std::size_t(s) * pf;
                for (int r = 0; r < cnt; ++r) {
                    for (int c = 0; c < ch; ++c) {
                        const float x = in.qkv[std::size_t(first + r) * ch + c];
                        float* pc = p + 3 * c;
                        const float y = pc[0] * hconv[4 * c] + pc[1] * hconv[4 * c + 1] +
                                        pc[2] * hconv[4 * c + 2] + x * hconv[4 * c + 3];
                        hqkv_conv[std::size_t(first + r) * ch + c] = y / (1.0f + std::exp(-y));
                        pc[0] = pc[1]; pc[1] = pc[2]; pc[2] = x;
                    }
                    if (mode == 1 && s == 0 && r == 0)
                        std::copy_n(p, pf, hpast_snap_exp.begin());
                }
            }
            upload(dqkv_ref.p, hqkv_conv); upload(da_ref.p, in.alpha); upload(db_ref.p, in.beta);
            upload(ddt.p, in.dt); upload(dav.p, in.a); upload(dz.p, in.z); upload(don.p, in.o_norm);
            upload(dqg.p, hqg); upload(dba.p, hba);

            leap_gdn_step_seqs(dqkv_ref.p, da_ref.p, db_ref.p, ddt.p, dav.p, sb_ref, dz.p, don.p, dout_ref.p,
                               kHeadDim, n_head, k_heads, rows, kEps, nullptr, cfg, dq8_ref.p);
            leap_q4_gdn_step_seqs_fused(dqg.p, dba.p, dconv.p, past_ptrs, past_snap_ptrs,
                                        dqkv_got.p, da_got.p, db_got.p, ddt.p, dav.p, sb_got,
                                        don.p, dout_got.p, kHeadDim, n_head, k_heads, rows,
                                        kEps, nullptr, cfg, dq8_got.p);
            hip_check(hipDeviceSynchronize(), "seqs fused step sync");

            std::vector<float> o_ref(dout_ref.n), o_got(dout_got.n);
            download(o_ref, dout_ref.p); download(o_got, dout_got.p);
            double err2 = 0.0, ref2 = 0.0;
            for (std::size_t i = 0; i < o_ref.size(); ++i) {
                require(std::isfinite(o_got[i]), "seqs fused finite out");
                const double d = double(o_got[i]) - double(o_ref[i]);
                err2 += d * d;
                ref2 += double(o_ref[i]) * double(o_ref[i]);
            }
            const double rel = std::sqrt(err2 / std::max(ref2, 1e-30));
            if (!(rel <= 2e-4)) {
                std::fprintf(stderr, "DIAG seqs_fused mode=%d step=%d rel=%.6g\n", mode, step, rel);
            }
            require(rel <= 2e-4,
                    "leap_q4_gdn_step_seqs_fused output diverged from split conv+step_seqs");
            if (mode == 1) {
                std::vector<float> hps(pf);
                download(hps, dpsnap_got.p);
                require(std::memcmp(hps.data(), hpast_snap_exp.data(), pf * sizeof(float)) == 0,
                        "leap_q4_gdn_step_seqs_fused past_snap mismatch");
            }
        }
        std::vector<float> hpast_got(slots * std::size_t(pf));
        download(hpast_got, dp_got.p);
        require(std::memcmp(hpast_got.data(), hpast_ref.data(), hpast_ref.size() * sizeof(float)) == 0,
                "leap_q4_gdn_step_seqs_fused final past mismatch");
    }

    // 4. Wave 11: window < kMaxWindow (W=4) skinny_seqs repair + multi-step parity + corrupt-header no-touch.
    {
        constexpr int slots = 2;
        constexpr int rows = slots;
        Config cfg_w4 = cfg;
        cfg_w4.window = 4;

        DevBuf<float> ds_ref(slots * std::size_t(n_head) * kPackedHeadFloats),
                      ds_step(slots * std::size_t(n_head) * kPackedHeadFloats),
                      ds_fused(slots * std::size_t(n_head) * kPackedHeadFloats),
                      dp_fused(slots * std::size_t(pf));
        hip_check(hipMemset(ds_ref.p, 0, ds_ref.n * sizeof(float)), "w4 zero ref");
        hip_check(hipMemset(ds_step.p, 0, ds_step.n * sizeof(float)), "w4 zero step");
        hip_check(hipMemset(ds_fused.p, 0, ds_fused.n * sizeof(float)), "w4 zero fused");
        hip_check(hipMemset(dp_fused.p, 0, dp_fused.n * sizeof(float)), "w4 zero past");

        std::vector<float> hpast_ref(slots * std::size_t(pf), 0.0f);
        DevBuf<float> dqkv_ref(rows * ch), dqkv_step(rows * ch), dqkv_fused(rows * ch),
                      da_ref(rows * n_head), db_ref(rows * n_head),
                      da_step(rows * n_head), db_step(rows * n_head),
                      da_fused(rows * n_head), db_fused(rows * n_head),
                      dqg(rows * qkv_gate_stride), dba(rows * ba_stride),
                      ddt(n_head), dav(n_head), dz(rows * inner), don(kHeadDim),
                      dout_ref(rows * inner), dout_step(rows * inner), dout_fused(rows * inner);
        DevBuf<TestQ8Block> dq8_ref(dout_ref.n / 32), dq8_step(dout_step.n / 32), dq8_fused(dout_fused.n / 32);

        const std::size_t slot_floats = std::size_t(n_head) * kPackedHeadFloats;
        SeqBatch sb_step{slots, {0, 1}, {1, 1}, {ds_step.p, ds_step.p + slot_floats}, {nullptr, nullptr}};
        SeqBatch sb_fused{slots, {0, 1}, {1, 1}, {ds_fused.p, ds_fused.p + slot_floats}, {nullptr, nullptr}};
        float* past_ptrs[slots] = {dp_fused.p, dp_fused.p + pf};
        float* past_snap_ptrs[slots] = {nullptr, nullptr};

        // First 6 steps at W=16 populate j_count=6 across all heads & both sequences;
        // then switch to W=4 for 10 steps to exercise leap_q4_repair_seqs_heads_kernel + repeated W=4 commits.
        for (int step = 0; step < 16; ++step) {
            const Config& cur_cfg = step < 6 ? cfg : cfg_w4;
            StepInputs in = make_inputs(n_head, k_heads, rows, 9800u + unsigned(step));
            std::vector<float> hqg, hba;
            pack_inputs(in, rows, hqg, hba);
            std::vector<float> hqkv_conv(rows * ch, 0.0f);
            for (int s = 0; s < slots; ++s) {
                float* p = hpast_ref.data() + std::size_t(s) * pf;
                for (int c = 0; c < ch; ++c) {
                    const float x = in.qkv[std::size_t(s) * ch + c];
                    float* pc = p + 3 * c;
                    const float y = pc[0] * hconv[4 * c] + pc[1] * hconv[4 * c + 1] +
                                    pc[2] * hconv[4 * c + 2] + x * hconv[4 * c + 3];
                    hqkv_conv[std::size_t(s) * ch + c] = y / (1.0f + std::exp(-y));
                    pc[0] = pc[1]; pc[1] = pc[2]; pc[2] = x;
                }
            }
            upload(dqkv_ref.p, hqkv_conv); upload(da_ref.p, in.alpha); upload(db_ref.p, in.beta);
            upload(dqkv_step.p, hqkv_conv); upload(da_step.p, in.alpha); upload(db_step.p, in.beta);
            upload(ddt.p, in.dt); upload(dav.p, in.a); upload(dz.p, in.z); upload(don.p, in.o_norm);
            upload(dqg.p, hqg); upload(dba.p, hba);

            // Ground-truth per-sequence single-stream leap_gdn_step
            for (int s = 0; s < slots; ++s) {
                leap_gdn_step(dqkv_ref.p + std::size_t(s) * ch,
                              da_ref.p + std::size_t(s) * n_head,
                              db_ref.p + std::size_t(s) * n_head,
                              ddt.p, dav.p, ds_ref.p + std::size_t(s) * slot_floats,
                              dz.p + std::size_t(s) * inner, don.p,
                              dout_ref.p + std::size_t(s) * inner,
                              kHeadDim, n_head, k_heads, 1, kEps, nullptr, nullptr, 0, 0u,
                              cur_cfg, dq8_ref.p + std::size_t(s) * (inner / 32));
            }
            leap_gdn_step_seqs(dqkv_step.p, da_step.p, db_step.p, ddt.p, dav.p, sb_step, dz.p, don.p, dout_step.p,
                               kHeadDim, n_head, k_heads, rows, kEps, nullptr, cur_cfg, dq8_step.p);
            leap_q4_gdn_step_seqs_fused(dqg.p, dba.p, dconv.p, past_ptrs, past_snap_ptrs,
                                        dqkv_fused.p, da_fused.p, db_fused.p, ddt.p, dav.p, sb_fused,
                                        don.p, dout_fused.p, kHeadDim, n_head, k_heads, rows,
                                        kEps, nullptr, cur_cfg, dq8_fused.p);
            hip_check(hipDeviceSynchronize(), "w4 seqs step sync");

            std::vector<float> o_ref(dout_ref.n), o_step(dout_step.n), o_fused(dout_fused.n);
            download(o_ref, dout_ref.p); download(o_step, dout_step.p); download(o_fused, dout_fused.p);
            auto check_close = [&](const std::vector<float>& got, const char* tag) {
                double err2 = 0.0, ref2 = 0.0;
                for (std::size_t i = 0; i < o_ref.size(); ++i) {
                    require(std::isfinite(got[i]), tag);
                    const double d = double(got[i]) - double(o_ref[i]);
                    err2 += d * d;
                    ref2 += double(o_ref[i]) * double(o_ref[i]);
                }
                const double rel = std::sqrt(err2 / std::max(ref2, 1e-30));
                require(rel <= 2e-4, tag);
            };
            check_close(o_step, "w4 leap_gdn_step_seqs diverged from per-seq reference");
            check_close(o_fused, "w4 leap_q4_gdn_step_seqs_fused diverged from per-seq reference");
        }

        // Corrupt-header no-touch + NaN poison check at W=4 across BOTH sequences:
        // seq 0 head 3 -> bad magic 0xDEADBEEF; seq 1 head 5 -> bad j_count == kMaxWindow (16).
        std::vector<std::uint32_t> h0(kPackedHeadFloats, 0u), h1(kPackedHeadFloats, 0u);
        hip_check(hipMemcpy(h0.data(), ds_fused.p + std::size_t(3) * kPackedHeadFloats,
                            h0.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost), "copy bad h0");
        hip_check(hipMemcpy(h1.data(), ds_fused.p + slot_floats + std::size_t(5) * kPackedHeadFloats,
                            h1.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost), "copy bad h1");
        h0[0] = 0xDEADBEEFu;  // invalid magic (non-zero slot)
        h1[1] = 16u;          // j_count == kMaxWindow (corrupt header)
        hip_check(hipMemcpy(ds_fused.p + std::size_t(3) * kPackedHeadFloats, h0.data(),
                            h0.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice), "upload bad h0");
        hip_check(hipMemcpy(ds_fused.p + slot_floats + std::size_t(5) * kPackedHeadFloats, h1.data(),
                            h1.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice), "upload bad h1");

        leap_q4_gdn_step_seqs_fused(dqg.p, dba.p, dconv.p, past_ptrs, past_snap_ptrs,
                                    dqkv_fused.p, da_fused.p, db_fused.p, ddt.p, dav.p, sb_fused,
                                    don.p, dout_fused.p, kHeadDim, n_head, k_heads, rows,
                                    kEps, nullptr, cfg_w4, dq8_fused.p);
        hip_check(hipDeviceSynchronize(), "w4 corrupt sync");

        std::vector<std::uint32_t> h0_after(kPackedHeadFloats), h1_after(kPackedHeadFloats);
        hip_check(hipMemcpy(h0_after.data(), ds_fused.p + std::size_t(3) * kPackedHeadFloats,
                            h0_after.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost), "read bad h0");
        hip_check(hipMemcpy(h1_after.data(), ds_fused.p + slot_floats + std::size_t(5) * kPackedHeadFloats,
                            h1_after.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost), "read bad h1");
        require(h0_after == h0, "w4 repair_seqs must NOT touch corrupt-magic slot on seq 0");
        require(h1_after == h1, "w4 repair_seqs must NOT touch corrupt-j_count slot on seq 1");

        std::vector<float> o_bad(dout_fused.n);
        download(o_bad, dout_fused.p);
        for (int s = 0; s < slots; ++s) {
            for (int h = 0; h < n_head; ++h) {
                const bool expect_nan = (s == 0 && h == 3) || (s == 1 && h == 5);
                for (int d = 0; d < kHeadDim; ++d) {
                    const float v = o_bad[(std::size_t(s) * n_head + h) * kHeadDim + d];
                    if (expect_nan) require(std::isnan(v), "w4 corrupt seq head must be poisoned to NaN");
                    else require(std::isfinite(v), "w4 healthy seq head must stay finite");
                }
            }
        }
    }
    std::printf("PASS: test_q4_packed_verify_and_seqs_parity (V1/V2/seqs_fused + W=16 & W=4 repair + past_snap + corrupt)\n");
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
        test_q8_subwarp32_isolation_cct();
        test_qwen4_prefill_to_verify_v2_pipeline_cct();
        test_q4_ple_cct_matrix();
        test_q4_fused_decode_cct();
        test_corrupt_out_q8_all_paths();
        test_q4_packed_verify_and_seqs_parity();
    }

    std::printf("ALL LEAPQUANT GDN GPU TESTS PASSED\n");
    return 0;
}
