#include "leapquant/gdn_leap_gpu.hpp"

#if defined(LEAPQUANT_CUDA) || defined(__MUSA_BUILD__)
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

namespace {

using namespace herd::leapquant;

struct TestQ8Block {
    std::uint16_t d;
    std::uint16_t s;
    std::int8_t qs[32];
};
static_assert(sizeof(TestQ8Block) == 36, "Q8_1 block size must be 36 bytes");

void gpu_check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "GPU error (%s): %s\n", what, hipGetErrorString(err));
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
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = (m != 0) ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else v = std::ldexp(static_cast<float>(m | 0x400u), static_cast<int>(e) - 25);
    return neg ? -v : v;
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    std::size_t n = 0;
    explicit DevBuf(std::size_t count) : n(count) {
        if (n > 0) gpu_check(hipMalloc(&p, n * sizeof(T)), "hipMalloc");
    }
    ~DevBuf() { if (p) (void)hipFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
void upload(T* dst, const std::vector<T>& src) {
    if (!src.empty()) gpu_check(hipMemcpy(dst, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice), "H2D");
}

template <typename T>
void download(std::vector<T>& dst, const T* src) {
    if (!dst.empty()) gpu_check(hipMemcpy(dst.data(), src, dst.size() * sizeof(T), hipMemcpyDeviceToHost), "D2H");
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    require(got.size() == ref.size(), "rel_l2 size mismatch");
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        require(std::isfinite(got[i]) && std::isfinite(ref[i]), "non-finite value in rel_l2");
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
}

void verify_q8(const std::vector<float>& out, const std::vector<TestQ8Block>& q8, int n_head) {
    constexpr int kBlocks = kHeadDim / 32;
    for (int h = 0; h < n_head; ++h) {
        for (int b = 0; b < kBlocks; ++b) {
            const auto& blk = q8[std::size_t(h) * kBlocks + b];
            const float d = half_bits_to_float(blk.d);
            const float s = half_bits_to_float(blk.s);
            require(std::isfinite(d) && std::isfinite(s), "Q8_1 metadata non-finite");
            std::vector<float> gb(32), rb(32);
            for (int k = 0; k < 32; ++k) {
                gb[k] = d * float(blk.qs[k]);
                rb[k] = out[std::size_t(h) * kHeadDim + b * 32 + k];
            }
            require(rel_l2(gb, rb) <= 0.025, "Q8_1 block rel_l2 exceeded 2.5%");
        }
    }
}

void cpu_step_fp64(const std::vector<float>& qkv_in,
                   const std::vector<float>& alpha_in,
                   const std::vector<float>& beta_in,
                   const std::vector<float>& dt,
                   const std::vector<float>& avec,
                   const std::vector<float>& z,
                   const std::vector<float>& o_norm,
                   std::vector<double>& state,
                   std::vector<float>& out,
                   int n_head, int k_heads, float eps, bool output_sigmoid) {
    const int dim = kHeadDim;
    const int keys = k_heads * dim;
    std::vector<double> q(keys), k(keys);
    for (int hk = 0; hk < k_heads; ++hk) {
        double qs = 0.0, ks = 0.0;
        for (int i = 0; i < dim; ++i) {
            const double qv = qkv_in[hk * dim + i];
            const double kv = qkv_in[keys + hk * dim + i];
            qs += qv * qv;
            ks += kv * kv;
        }
        const double qsc = 1.0 / (std::sqrt(qs + eps) * std::sqrt(double(dim)));
        const double ksc = 1.0 / std::sqrt(ks + eps);
        for (int i = 0; i < dim; ++i) {
            q[hk * dim + i] = qkv_in[hk * dim + i] * qsc;
            k[hk * dim + i] = qkv_in[keys + hk * dim + i] * ksc;
        }
    }
    out.assign(std::size_t(n_head) * dim, 0.0f);
    for (int h = 0; h < n_head; ++h) {
        const int hk = h % k_heads;
        const double g = double(alpha_in[h]) + double(dt[h]);
        const double dc = std::exp((g > 20.0 ? g : std::log(1.0 + std::exp(g))) * double(avec[h]));
        const double be = 1.0 / (1.0 + std::exp(-double(beta_in[h])));
        double* s = state.data() + std::size_t(h) * dim * dim;
        std::vector<double> o(dim, 0.0);
        for (int j = 0; j < dim; ++j) {
            double sk = 0.0;
            for (int i = 0; i < dim; ++i) sk += dc * s[j * dim + i] * k[hk * dim + i];
            const double v = double(qkv_in[2 * keys + h * dim + j]);
            const double d = (v - sk) * be;
            double oj = 0.0;
            for (int i = 0; i < dim; ++i) {
                s[j * dim + i] = dc * s[j * dim + i] + d * k[hk * dim + i];
                oj += s[j * dim + i] * q[hk * dim + i];
            }
            o[j] = oj;
        }
        double os = 0.0;
        for (int j = 0; j < dim; ++j) os += o[j] * o[j];
        const double inv = 1.0 / std::sqrt(os / double(dim) + eps);
        for (int j = 0; j < dim; ++j) {
            const double zv = z[h * dim + j];
            const double sig = 1.0 / (1.0 + std::exp(-zv));
            const double gate = output_sigmoid ? sig : zv * sig;
            out[h * dim + j] = float(o[j] * inv * double(o_norm[j]) * gate);
        }
    }
}

// 1. Extreme anisotropic double-boundary test (34 steps: crosses step 16 and step 32)
void test_anisotropic_double_boundary() {
    constexpr int n_head = 16, k_heads = 2, dim = kHeadDim, steps = 34;
    constexpr int ch = (2 * k_heads + n_head) * dim;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(20261208u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<float> dt(n_head), avec(n_head), o_norm(dim);
    for (int h = 0; h < n_head; ++h) { dt[h] = -0.5f + 0.03f * h; avec[h] = -0.25f - 0.01f * h; }
    for (int i = 0; i < dim; ++i) o_norm[i] = 0.5f + 0.01f * (i % 17);

    // Pre-generate 34 adversarial steps with 1000x energy spikes on specific subwarps & (i % 4 == 3)
    std::vector<std::vector<float>> step_qkv(steps), step_a(steps), step_b(steps), step_z(steps);
    for (int t = 0; t < steps; ++t) {
        step_qkv[t].resize(ch);
        step_a[t].resize(n_head);
        step_b[t].resize(n_head);
        step_z[t].resize(n_head * dim);
        for (int hk = 0; hk < k_heads; ++hk) {
            for (int i = 0; i < dim; ++i) {
                // Inject 1000x dynamic range across (i % 4) and (i / 16) lanes
                const float col_amp = ((i % 4) == 3 && ((i / 16) == 0 || (i / 16) == 7)) ? 30.0f :
                                      ((i % 4) == 1) ? 0.03f : 1.0f;
                step_qkv[t][hk * dim + i] = nd(rng) * col_amp;
                step_qkv[t][(k_heads + hk) * dim + i] = nd(rng) * col_amp;
            }
        }
        for (int h = 0; h < n_head; ++h) {
            step_a[t][h] = -0.4f + 0.1f * std::sin(float(t + h));
            step_b[t][h] = -0.8f + 0.2f * std::cos(float(t * 3 + h));
            for (int j = 0; j < dim; ++j) {
                // Concentrate energy in specific warps (warp 0, 3, 4, 7 within each 32-row slice)
                const int slice_row = j % 32;
                const int subwarp = slice_row / 4;
                const float row_amp = (subwarp == 0 || subwarp == 3 || subwarp == 4 || subwarp == 7) ? 25.0f : 0.025f;
                step_qkv[t][(2 * k_heads + h) * dim + j] = nd(rng) * row_amp;
                step_z[t][h * dim + j] = nd(rng) * 1.5f;
            }
        }
    }

    DevBuf<float> dq(ch), da(n_head), db(n_head), ddt(n_head), dav(n_head), dz(n_head * dim), don(dim);
    DevBuf<float> ds(std::size_t(n_head) * kPackedHeadFloats), dout(n_head * dim), dmat(n_head * dim * dim);
    DevBuf<TestQ8Block> dq8(dout.n / 32);
    upload(ddt.p, dt); upload(dav.p, avec); upload(don.p, o_norm);

    for (int rank : {0, 2, 4}) {
        for (bool sigmoid : {false, true}) {
            const Config cfg{true, kMaxWindow, rank, sigmoid};
            gpu_check(hipMemset(ds.p, 0, ds.n * sizeof(float)), "zero state");
            std::vector<double> ref_state(std::size_t(n_head) * dim * dim, 0.0);
            double worst_out = 0.0;
            const double out_tol = (rank == 0) ? 1.5e-2 : 5e-3;
            const double st_tol = (rank == 0) ? 2.0e-2 : 8e-3;

            for (int t = 0; t < steps; ++t) {
                upload(dq.p, step_qkv[t]); upload(da.p, step_a[t]);
                upload(db.p, step_b[t]); upload(dz.p, step_z[t]);
                leap_gdn_step(dq.p, da.p, db.p, ddt.p, dav.p, ds.p, dz.p, don.p, dout.p,
                              dim, n_head, k_heads, 1, eps, nullptr, nullptr, 0, 0u, cfg, dq8.p);
                gpu_check(hipDeviceSynchronize(), "step sync");

                std::vector<float> got_out(dout.n), ref_out;
                std::vector<TestQ8Block> got_q8(dq8.n);
                download(got_out, dout.p); download(got_q8, dq8.p);
                cpu_step_fp64(step_qkv[t], step_a[t], step_b[t], dt, avec, step_z[t], o_norm,
                              ref_state, ref_out, n_head, k_heads, eps, sigmoid);

                const double err = rel_l2(got_out, ref_out);
                worst_out = std::max(worst_out, err);
                if (t == 14 || t == 15 || t == 16 || t == 31 || t == 32 || t == 33) {
                    require(err <= out_tol, "double-boundary step out rel_l2 exceeded gate");
                }
                verify_q8(got_out, got_q8, n_head);
            }
            leap_gdn_materialize(ds.p, dmat.p, n_head, dim, nullptr);
            gpu_check(hipDeviceSynchronize(), "mat sync");
            std::vector<float> got_st(dmat.n), ref_st_f(ref_state.size());
            download(got_st, dmat.p);
            for (std::size_t i = 0; i < ref_st_f.size(); ++i) ref_st_f[i] = float(ref_state[i]);
            const double st_err = rel_l2(got_st, ref_st_f);
            require(st_err <= st_tol, "double-boundary materialized state rel_l2 exceeded gate");
            std::printf("PASS: anisotropic double-boundary [rank=%d sig=%d] worst_out=%.4g st=%.4g\n",
                        rank, int(sigmoid), worst_out, st_err);
        }
    }
}

// 2. Three-entry cross-boundary parity: leap_gdn_step vs leap_gdn_step_seqs(batch=2) vs leap_q4_gdn_decode_fused
void test_three_entry_cross_boundary_parity() {
    constexpr int n_head = 16, k_heads = 2, dim = kHeadDim, steps = 20;
    constexpr int conv_heads = 2 * k_heads + n_head;
    constexpr int ch = conv_heads * dim;
    constexpr int d_inner = n_head * dim;
    constexpr float eps = 1e-6f;
    const Config cfg{true, kMaxWindow, kMaxRank, true};
    std::mt19937 rng(777888u);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    std::vector<float> dt(n_head), avec(n_head), o_norm(dim);
    for (int h = 0; h < n_head; ++h) { dt[h] = -0.3f; avec[h] = -0.2f; }
    for (int i = 0; i < dim; ++i) o_norm[i] = 0.8f + 0.005f * i;

    // Unit impulse conv weights {0,0,0,1} so conv4(x) == x (before SiLU)
    std::vector<float> conv_w(ch * 4, 0.0f);
    for (int c = 0; c < ch; ++c) conv_w[c * 4 + 3] = 1.0f;

    DevBuf<float> ddt(n_head), dav(n_head), don(dim), dcw(conv_w.size()), dpast(ch * 3);
    upload(ddt.p, dt); upload(dav.p, avec); upload(don.p, o_norm); upload(dcw.p, conv_w);
    gpu_check(hipMemset(dpast.p, 0, dpast.n * sizeof(float)), "past zero");

    DevBuf<float> ds_step(n_head * kPackedHeadFloats),
                  ds_seq0(n_head * kPackedHeadFloats),
                  ds_seq1(n_head * kPackedHeadFloats),
                  ds_q4(n_head * kPackedHeadFloats);
    gpu_check(hipMemset(ds_step.p, 0, ds_step.n * sizeof(float)), "s_step");
    gpu_check(hipMemset(ds_seq0.p, 0, ds_seq0.n * sizeof(float)), "s_seq0");
    gpu_check(hipMemset(ds_seq1.p, 0, ds_seq1.n * sizeof(float)), "s_seq1");
    gpu_check(hipMemset(ds_q4.p, 0, ds_q4.n * sizeof(float)), "s_q4");

    DevBuf<float> dq1(ch), da1(n_head), db1(n_head), dz1(d_inner), do1(d_inner);
    DevBuf<float> dq2(2 * ch), da2(2 * n_head), db2(2 * n_head), dz2(2 * d_inner), do2(2 * d_inner);
    DevBuf<float> dqg(ch + d_inner), dba(2 * n_head), dq_tmp(ch), da_tmp(n_head), db_tmp(n_head), do3(d_inner);
    DevBuf<TestQ8Block> dq8_1(d_inner / 32), dq8_2(2 * d_inner / 32), dq8_3(d_inner / 32);

    std::vector<double> ref_q4_state(std::size_t(n_head) * dim * dim, 0.0);

    for (int t = 0; t < steps; ++t) {
        std::vector<float> qkv0(ch), qkv1(ch), a0(n_head), a1(n_head), b0(n_head), b1(n_head), z0(d_inner), z1(d_inner);
        for (float& x : qkv0) x = nd(rng);
        for (int i = 0; i < ch; ++i) qkv1[i] = -1.7f * qkv0[ch - 1 - i];
        for (int h = 0; h < n_head; ++h) { a0[h] = -0.3f + 0.05f * t; a1[h] = -0.8f; b0[h] = -0.5f; b1[h] = 0.6f; }
        for (float& x : z0) x = nd(rng);
        for (int i = 0; i < d_inner; ++i) z1[i] = -z0[i];

        // Path A: leap_gdn_step (rows=1)
        upload(dq1.p, qkv0); upload(da1.p, a0); upload(db1.p, b0); upload(dz1.p, z0);
        leap_gdn_step(dq1.p, da1.p, db1.p, ddt.p, dav.p, ds_step.p, dz1.p, don.p, do1.p,
                      dim, n_head, k_heads, 1, eps, nullptr, nullptr, 0, 0u, cfg, dq8_1.p);

        // Path B: leap_gdn_step_seqs (batch=2, slot0=qkv0, slot1=inverted qkv1)
        std::vector<float> qkv_b = qkv0; qkv_b.insert(qkv_b.end(), qkv1.begin(), qkv1.end());
        std::vector<float> a_b = a0; a_b.insert(a_b.end(), a1.begin(), a1.end());
        std::vector<float> b_b = b0; b_b.insert(b_b.end(), b1.begin(), b1.end());
        std::vector<float> z_b = z0; z_b.insert(z_b.end(), z1.begin(), z1.end());
        upload(dq2.p, qkv_b); upload(da2.p, a_b); upload(db2.p, b_b); upload(dz2.p, z_b);
        SeqBatch sb{2, {0, 1}, {1, 1}, {ds_seq0.p, ds_seq1.p}, {nullptr, nullptr}};
        leap_gdn_step_seqs(dq2.p, da2.p, db2.p, ddt.p, dav.p, sb, dz2.p, don.p, do2.p,
                           dim, n_head, k_heads, 2, eps, nullptr, cfg, dq8_2.p);

        // Path C: leap_q4_gdn_decode_fused (conv4_w={0,0,0,1} => SiLU(qkv0))
        std::vector<float> qg = qkv0; qg.insert(qg.end(), z0.begin(), z0.end());
        std::vector<float> ba(2 * n_head);
        for (int h = 0; h < n_head; ++h) { ba[h] = b0[h]; ba[n_head + h] = a0[h]; }
        upload(dqg.p, qg); upload(dba.p, ba);
        leap_q4_gdn_decode_fused(dqg.p, dba.p, dcw.p, dpast.p, dq_tmp.p, da_tmp.p, db_tmp.p,
                                 ddt.p, dav.p, ds_q4.p, don.p, do3.p, dq8_3.p,
                                 dim, n_head, k_heads, 1, eps, nullptr, nullptr, nullptr, 0, 0u, cfg);
        gpu_check(hipDeviceSynchronize(), "3-entry sync");

        std::vector<float> o1(d_inner), o2(2 * d_inner), o3(d_inner);
        std::vector<TestQ8Block> q1(d_inner / 32), q2(2 * d_inner / 32), q3(d_inner / 32);
        download(o1, do1.p); download(o2, do2.p); download(o3, do3.p);
        download(q1, dq8_1.p); download(q2, dq8_2.p); download(q3, dq8_3.p);

        for (int i = 0; i < d_inner; ++i) {
            require(std::abs(o1[i] - o2[i]) <= 1e-6f, "step vs step_seqs slot0 out mismatch across boundary");
        }
        require(std::memcmp(q1.data(), q2.data(), q1.size() * sizeof(TestQ8Block)) == 0,
                "step vs step_seqs slot0 out_q8 not bit-identical");

        // Compare Path C against FP64 oracle on SiLU(qkv0)
        std::vector<float> silu_qkv(ch);
        for (int i = 0; i < ch; ++i) silu_qkv[i] = qkv0[i] / (1.0f + std::exp(-qkv0[i]));
        std::vector<float> ref_o3;
        cpu_step_fp64(silu_qkv, a0, b0, dt, avec, z0, o_norm, ref_q4_state, ref_o3, n_head, k_heads, eps, true);
        require(rel_l2(o3, ref_o3) <= 5e-3, "q4_gdn_decode_fused cross-boundary out rel_l2 exceeded 5e-3");
        verify_q8(o3, q3, n_head);
    }

    // Materialize step vs step_seqs slot0 states and verify exact parity
    DevBuf<float> dm1(n_head * dim * dim), dm2(n_head * dim * dim);
    leap_gdn_materialize(ds_step.p, dm1.p, n_head, dim, nullptr);
    leap_gdn_materialize(ds_seq0.p, dm2.p, n_head, dim, nullptr);
    gpu_check(hipDeviceSynchronize(), "mat parity sync");
    std::vector<float> m1(dm1.n), m2(dm2.n);
    download(m1, dm1.p); download(m2, dm2.p);
    require(m1 == m2, "step vs step_seqs slot0 final materialized state mismatch");
    std::printf("PASS: 3-entry cross-boundary parity (step == step_seqs[0] bit-exact + q4_fused)\n");
}

// 3. Corrupt head fail-closed across both invalid-magic AND out-of-range j_count==16
void test_two_phase_corrupt_invariants() {
    constexpr int n_head = 16, k_heads = 2, dim = kHeadDim;
    constexpr int ch = (2 * k_heads + n_head) * dim, d_inner = n_head * dim;
    constexpr int kBlocks = dim / 32;
    constexpr float eps = 1e-6f;
    const Config cfg{true, kMaxWindow, kMaxRank, true};

    TestQ8Block bait{};
    bait.d = 0x3c00u; bait.s = 0x3c00u; std::memset(bait.qs, 1, sizeof(bait.qs));

    // Construct two kinds of corrupt heads: (a) bad magic non-zero, (b) valid magic with j_count == 16
    std::vector<std::uint8_t> bad_magic(kPackedHeadBytes, 0);
    bad_magic[0] = 0xBA; bad_magic[1] = 0xAD; bad_magic[100] = 0x55;
    std::vector<std::uint8_t> bad_jcount(kPackedHeadBytes, 0);
    PackedHeadHeader hdr{kPackMagic, kMaxWindow, 2};
    std::memcpy(bad_jcount.data(), &hdr, sizeof(hdr));
    bad_jcount[64] = 0x33;

    std::vector<float> qkv(2 * ch, 0.1f), a(2 * n_head, -0.2f), b(2 * n_head, 0.1f),
                       dt(n_head, -0.1f), av(n_head, -0.1f), z(2 * d_inner, 0.2f), on(dim, 1.0f);
    DevBuf<float> dq(qkv.size()), da(a.size()), db(b.size()), ddt(dt.size()), dav(av.size()), dz(z.size()), don(on.size());
    upload(dq.p, qkv); upload(da.p, a); upload(db.p, b); upload(ddt.p, dt); upload(dav.p, av); upload(dz.p, z); upload(don.p, on);

    // 3a. leap_gdn_step_seqs(batch=2, slot1 head 3 bad_magic, slot1 head 7 bad_jcount)
    {
        DevBuf<float> ds0(n_head * kPackedHeadFloats), ds1(n_head * kPackedHeadFloats), dout(2 * d_inner);
        DevBuf<TestQ8Block> dq8(dout.n / 32);
        gpu_check(hipMemset(ds0.p, 0, ds0.n * sizeof(float)), "s0");
        gpu_check(hipMemset(ds1.p, 0, ds1.n * sizeof(float)), "s1");
        float* h3 = ds1.p + 3 * kPackedHeadFloats;
        float* h7 = ds1.p + 7 * kPackedHeadFloats;
        gpu_check(hipMemcpy(h3, bad_magic.data(), bad_magic.size(), hipMemcpyHostToDevice), "h3");
        gpu_check(hipMemcpy(h7, bad_jcount.data(), bad_jcount.size(), hipMemcpyHostToDevice), "h7");
        upload(dq8.p, std::vector<TestQ8Block>(dq8.n, bait));

        SeqBatch sb{2, {0, 1}, {1, 1}, {ds0.p, ds1.p}, {nullptr, nullptr}};
        leap_gdn_step_seqs(dq.p, da.p, db.p, ddt.p, dav.p, sb, dz.p, don.p, dout.p,
                           dim, n_head, k_heads, 2, eps, nullptr, cfg, dq8.p);
        gpu_check(hipDeviceSynchronize(), "corrupt seqs sync");

        std::vector<float> hout(dout.n); std::vector<TestQ8Block> hq8(dq8.n);
        std::vector<std::uint8_t> a3(kPackedHeadBytes), a7(kPackedHeadBytes);
        download(hout, dout.p); download(hq8, dq8.p);
        gpu_check(hipMemcpy(a3.data(), h3, a3.size(), hipMemcpyDeviceToHost), "a3");
        gpu_check(hipMemcpy(a7.data(), h7, a7.size(), hipMemcpyDeviceToHost), "a7");
        require(a3 == bad_magic && a7 == bad_jcount, "corrupt head bytes mutated in step_seqs!");

        for (int r = 0; r < 2; ++r) {
            for (int h = 0; h < n_head; ++h) {
                const bool corrupt = (r == 1 && (h == 3 || h == 7));
                for (int j = 0; j < dim; ++j) {
                    const float v = hout[(std::size_t(r) * n_head + h) * dim + j];
                    if (corrupt) require(std::isnan(v), "corrupt head out must be NaN");
                    else require(std::isfinite(v), "healthy head out must be finite");
                }
                for (int blk = 0; blk < kBlocks; ++blk) {
                    const auto& q = hq8[(std::size_t(r) * n_head + h) * kBlocks + blk];
                    const float fd = half_bits_to_float(q.d), fs = half_bits_to_float(q.s);
                    if (corrupt) require(!std::isfinite(fd) && !std::isfinite(fs), "corrupt head out_q8 not poisoned!");
                    else require(std::isfinite(fd) && std::isfinite(fs), "healthy head out_q8 non-finite!");
                }
            }
        }
    }

    // 3b. leap_q4_gdn_decode_fused(head 5 bad_jcount, head 11 bad_magic)
    {
        std::vector<float> qg(ch + d_inner, 0.1f), ba(2 * n_head, 0.1f), cw(ch * 4, 0.25f);
        DevBuf<float> dqg(qg.size()), dba(ba.size()), dcw(cw.size()), dpast(ch * 3),
                      dqt(ch), dat(n_head), dbt(n_head), ds(n_head * kPackedHeadFloats), dout(d_inner);
        DevBuf<TestQ8Block> dq8(d_inner / 32);
        upload(dqg.p, qg); upload(dba.p, ba); upload(dcw.p, cw);
        gpu_check(hipMemset(dpast.p, 0, dpast.n * sizeof(float)), "p");
        gpu_check(hipMemset(ds.p, 0, ds.n * sizeof(float)), "ds");
        float* h5 = ds.p + 5 * kPackedHeadFloats;
        float* h11 = ds.p + 11 * kPackedHeadFloats;
        gpu_check(hipMemcpy(h5, bad_jcount.data(), bad_jcount.size(), hipMemcpyHostToDevice), "h5");
        gpu_check(hipMemcpy(h11, bad_magic.data(), bad_magic.size(), hipMemcpyHostToDevice), "h11");
        upload(dq8.p, std::vector<TestQ8Block>(dq8.n, bait));

        leap_q4_gdn_decode_fused(dqg.p, dba.p, dcw.p, dpast.p, dqt.p, dat.p, dbt.p,
                                 ddt.p, dav.p, ds.p, don.p, dout.p, dq8.p,
                                 dim, n_head, k_heads, 1, eps, nullptr, nullptr, nullptr, 0, 0u, cfg);
        gpu_check(hipDeviceSynchronize(), "corrupt q4 sync");

        std::vector<float> hout(dout.n); std::vector<TestQ8Block> hq8(dq8.n);
        std::vector<std::uint8_t> a5(kPackedHeadBytes), a11(kPackedHeadBytes);
        download(hout, dout.p); download(hq8, dq8.p);
        gpu_check(hipMemcpy(a5.data(), h5, a5.size(), hipMemcpyDeviceToHost), "a5");
        gpu_check(hipMemcpy(a11.data(), h11, a11.size(), hipMemcpyDeviceToHost), "a11");
        require(a5 == bad_jcount && a11 == bad_magic, "corrupt head bytes mutated in q4_fused!");
        for (int h = 0; h < n_head; ++h) {
            const bool corrupt = (h == 5 || h == 11);
            for (int j = 0; j < dim; ++j) {
                const float v = hout[std::size_t(h) * dim + j];
                if (corrupt) require(std::isnan(v), "corrupt q4 head out must be NaN");
                else require(std::isfinite(v), "healthy q4 head out must be finite");
            }
            for (int blk = 0; blk < kBlocks; ++blk) {
                const auto& q = hq8[std::size_t(h) * kBlocks + blk];
                const float fd = half_bits_to_float(q.d), fs = half_bits_to_float(q.s);
                if (corrupt) require(!std::isfinite(fd) && !std::isfinite(fs), "corrupt q4 out_q8 not poisoned!");
                else require(std::isfinite(fd) && std::isfinite(fs), "healthy q4 out_q8 non-finite!");
            }
        }
    }
    std::printf("PASS: two-phase corrupt head fail-closed (bad_magic + j_count==16, step_seqs + q4_fused)\n");
}

}  // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("SKIP: no GPU device\n");
        return 77;
    }
    test_anisotropic_double_boundary();
    test_three_entry_cross_boundary_parity();
    test_two_phase_corrupt_invariants();
    std::printf("ALL GDN LEAP BOUNDARY CCT PASSED\n");
    return 0;
}
