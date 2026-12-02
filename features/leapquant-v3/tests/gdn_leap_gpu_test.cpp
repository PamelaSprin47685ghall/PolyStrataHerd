#include "leapquant/gdn_leap_gpu.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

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

void cpu_gdn_step(
    std::vector<float>& qkv,
    std::vector<float>& alpha,
    std::vector<float>& beta,
    const std::vector<float>& dt,
    const std::vector<float>& a,
    std::vector<double>& s,
    const std::vector<float>& z,
    const std::vector<float>& o_norm,
    std::vector<float>& out,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps) {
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
            const double dc = double(alpha[std::size_t(r) * n_head + h]);
            const double be = double(beta[std::size_t(r) * n_head + h]);
            for (int j = 0; j < dim; ++j) {
                double* col = s.data() + (std::size_t(h) * dim + j) * dim;
                const double v = double(x[2 * keys + std::size_t(h) * dim + j]);
                double sk = 0.0;
                for (int i = 0; i < dim; ++i) sk += col[i] * dc * double(kn[i]);
                const double d = (v - sk) * be;
                double o = 0.0;
                for (int i = 0; i < dim; ++i) {
                    col[i] = col[i] * dc + double(kn[i]) * d;
                    o += col[i] * double(qn[i]);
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
                const double silu = g / (1.0 + std::exp(-g));
                op[j] = float(double(op[j]) * rms * double(o_norm[j]) * silu);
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
    require(sizeof(PackedHead) == 41024, "PackedHead must be 41,024 bytes");
    require(kPackedHeadFloats == 10256, "kPackedHeadFloats must be 10,256");
    require(compact_state.size() == std::size_t(n_head) * kPackedHeadFloats, "compact buffer size exact");
    for (int h = 0; h < n_head; ++h) {
        PackedHead ph{};
        std::memcpy(&ph, compact_state.data() + std::size_t(h) * kPackedHeadFloats, sizeof(PackedHead));
        require(ph.hdr.magic == kPackMagic, "head must carry LQV5HEAD magic");
        require(ph.hdr.j_count == expect_j, "unexpected journal count");
        require(ph.hdr.rank <= static_cast<std::uint32_t>(kMaxRank), "rank in range");
        for (int j = 0; j < kHeadDim; ++j) {
            for (int g = 0; g < kGroupsPerRow; ++g) {
                const float sc = half_bits_to_float(ph.group_scale[j][g]);
                require(std::isfinite(sc) && sc > 0.0f,
                        "group_scale must be strictly positive finite");
            }
            for (int i = 0; i < kHeadDim; ++i) {
                require(ph.residual[j][i] != -128, "residual must never emit -128");
            }
        }
    }
}

void test_env_config() {
    auto set_clean = []() {
        unsetenv("HERD_LEAP");
        unsetenv("HERD_LEAP_WINDOW");
        unsetenv("HERD_LEAP_RANK");
    };
    set_clean();
    Config c0 = parse_config_from_env();
    require(!c0.enabled && c0.window == 12 && c0.rank == 4, "unset defaults (window=12 rank=4)");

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
    std::printf("PASS: parse_config_from_env (defaults window=12 rank=4, compact=41024B)\n");
}

void test_zero_init_40_steps_compact() {
    constexpr int n_head = 4, k_heads = 2, total_steps = 40;
    constexpr float norm_eps = 1e-6f;
    Config cfg{true, 12, 4};

    const StepInputs in = make_inputs(n_head, k_heads, total_steps, 1001u);
    std::vector<float> ref_qkv = in.qkv, ref_a = in.alpha, ref_b = in.beta, ref_out;
    std::vector<double> ref_s(std::size_t(n_head) * kFp32HeadFloats, 0.0);
    cpu_gdn_step(ref_qkv, ref_a, ref_b, in.dt, in.a, ref_s, in.z, in.o_norm, ref_out,
                 n_head, k_heads, total_steps, norm_eps);

    // Allocate EXACT compact stride (41,024 B/head) — proving zero OOB past compact slot!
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

    // 40 % 12 == 4 (three W=12 window commits, 4 rows pending in the journal).
    verify_packed_invariants(raw_s, n_head, 4u);
    const double err = rel_l2_finite(got_out, ref_out);
    std::printf("PASS: 40-step compact (41024B/head, 3 W=12 commits, rank=4 g4 int8), output rel_l2=%.6g\n", err);
    require(err < 2.5e-3, "40-step compressed output drift must stay below 2.5e-3");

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
    require(s_err < 2.5e-3, "materialized state drift must stay below 2.5e-3");

    // The same prefill split across calls must preserve the window phase and result.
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
    require(rel_l2_finite(chunk_result, ref_out) < 2.5e-3, "chunked prefill output drift");
    std::printf("PASS: chunked compact prefill versus FP32 reference and continuous state\n");
}

void test_full_journal_on_entry() {
    constexpr int heads = 1;
    const StepInputs in = make_inputs(heads, heads, 1, 9090u);
    PackedHead full{};
    full.hdr.magic = kPackMagic; full.hdr.rank = kMaxRank; full.hdr.j_count = kMaxWindow;
    for (auto& row : full.group_scale) for (auto& scale : row) scale = 0x3c00u;
    for (auto& entry : full.journal) entry.decay = 1.0f;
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

void test_fp32_upgrade_and_scratch_roundtrip() {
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

    // Compress FP32 -> compact via leap_gdn_upgrade_from_fp32, verify zero-loss scratch cycle.
    DevBuf<float> d_fp32(init_s.size()), d_compact(std::size_t(n_head) * kPackedHeadFloats);
    upload(d_fp32.p, init_s);
    leap_gdn_upgrade_from_fp32(d_fp32.p, d_compact.p, n_head, kHeadDim, cfg, nullptr);

    // Exercise spinlock-guarded scratch acquire -> materialize -> re-upgrade -> release.
    float* scratch = leap_gdn_fp32_scratch_acquire(n_head, kHeadDim);
    leap_gdn_materialize(d_compact.p, scratch, n_head, kHeadDim, nullptr);
    leap_gdn_upgrade_from_fp32(scratch, d_compact.p, n_head, kHeadDim, cfg, nullptr);
    leap_gdn_fp32_scratch_release(nullptr);

    const StepInputs in = make_inputs(n_head, k_heads, steps, 3003u);
    std::vector<float> ref_qkv = in.qkv, ref_a = in.alpha, ref_b = in.beta, ref_out;
    std::vector<double> ref_s(init_s.size());
    for (std::size_t i = 0; i < init_s.size(); ++i) ref_s[i] = double(init_s[i]);
    cpu_gdn_step(ref_qkv, ref_a, ref_b, in.dt, in.a, ref_s, in.z, in.o_norm, ref_out,
                 n_head, k_heads, steps, norm_eps);

    DevBuf<float> d_qkv(in.qkv.size()), d_a(in.alpha.size()), d_b(in.beta.size());
    DevBuf<float> d_dt(in.dt.size()), d_avec(in.a.size()), d_z(in.z.size()), d_on(in.o_norm.size());
    DevBuf<float> d_out(std::size_t(steps) * n_head * kHeadDim);
    upload(d_qkv.p, in.qkv);
    upload(d_a.p, in.alpha);
    upload(d_b.p, in.beta);
    upload(d_dt.p, in.dt);
    upload(d_avec.p, in.a);
    upload(d_z.p, in.z);
    upload(d_on.p, in.o_norm);

    leap_gdn_step(d_qkv.p, d_a.p, d_b.p, d_dt.p, d_avec.p, d_compact.p, d_z.p, d_on.p, d_out.p,
                  kHeadDim, n_head, k_heads, steps, norm_eps, nullptr, nullptr, 0, 0u, cfg);
    hip_check(hipDeviceSynchronize(), "fp32 upgrade sync");

    std::vector<float> got_out(d_out.n), raw_s(d_compact.n);
    download(got_out, d_out.p);
    download(raw_s, d_compact.p);
    verify_packed_invariants(raw_s, n_head, 4u);  // 20 % 8 == 4
    const double err = rel_l2_finite(got_out, ref_out);
    std::printf("PASS: FP32->compact->scratch->compact + 20 steps (rank-4), output rel_l2=%.6g\n", err);
    require(err < 5e-3, "FP32 upgrade round-trip output drift too large");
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

void test_batched_seqs_parity() {
    constexpr int n_head = 4, k_heads = 2;
    constexpr int rows0 = 2, rows1 = 1, total_rows = rows0 + rows1;
    constexpr float norm_eps = 1e-6f;
    Config cfg{true, 12, 4};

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
    std::printf("PASS: batched leap_gdn_step_seqs bit-exact parity (compact 41024B + snap)\n");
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
    std::printf("PASS: snap mirror + rollback across window commit bit-exact (compact 41024B)\n");
}

void test_nonfinite_poison_and_corrupt_slot() {
    constexpr int n_head = 2, k_heads = 2, rows = 1;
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
    require(ph.hdr.magic == kPackMagic, "NaN FP32 upgrades to LQV5HEAD");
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

}  // namespace

int main() {
    test_env_config();

    int device_count = 0;
    const hipError_t err = hipGetDeviceCount(&device_count);
    if (err != hipSuccess || device_count <= 0) {
        std::printf("SKIP: no HIP device available\n");
        return 77;
    }

    test_zero_init_40_steps_compact();
    test_full_journal_on_entry();
    test_fp32_upgrade_and_scratch_roundtrip();
    test_tiny_residual_scale();
    test_rank_sweep();
    test_batched_seqs_parity();
    test_snap_rollback_across_window_commit();
    test_nonfinite_poison_and_corrupt_slot();
    test_max_norm_row_anisotropic();

    std::printf("ALL LEAPQUANT GDN GPU TESTS PASSED\n");
    return 0;
}
