// Adversarial CUDA RED/GREEN test suite for QSA row-preserving (no-drop)
// SCB / quantization compression of idx_pool and underlying SAW4 KV planes
// with real 2 MiB VMM hole-punching.

#include "qsa_compress_gpu.hpp"
#include "vmm_kv_plane.hpp"
#include "kv_storage_layout.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void cuda_check(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", msg, cudaGetErrorString(err));
        std::exit(1);
    }
}

// Exact 128-element Rademacher WHT signs matching features/turboquant-kv/src/saw4.hip
constexpr int8_t kSign1[128] = {
    -1,1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,
    -1,1,1,-1,1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,
    -1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,1,-1,
    -1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1
};
constexpr int8_t kSign2[128] = {
     1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,-1,-1,1,-1,1,1,1,
     1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,
     1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,
     1,-1,1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1
};
constexpr float kInvSqrt128 = 0.08838834764831845f;

void fwht128_cpu(float v[128]) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                float a = v[i + j];
                float b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
}

void wht_fwd_128_cpu(const float* in, float* out) {
    float v[128];
    for (int i = 0; i < 128; ++i) v[i] = in[i] * float(kSign1[i]);
    fwht128_cpu(v);
    for (int i = 0; i < 128; ++i) out[i] = v[i] * (kInvSqrt128 * float(kSign2[i]));
}

void wht_inv_128_cpu(const float* in, float* out) {
    float v[128];
    for (int i = 0; i < 128; ++i) v[i] = in[i] * float(kSign2[i]);
    fwht128_cpu(v);
    for (int i = 0; i < 128; ++i) out[i] = v[i] * (kInvSqrt128 * float(kSign1[i]));
}

uint16_t f32_to_f16_bits(float x) {
    __half h = __float2half_rn(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_bits_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

// Packs one 128-dim half-head into exact saw_h128_g128_k4v4_f16_v2 format (64 bytes + 1 FP16 scale).
void encode_saw4_half_cpu(const float* raw128, uint8_t* codes64, uint16_t* scale_out) {
    float y[128];
    wht_fwd_128_cpu(raw128, y);
    float peak = 0.0f;
    for (int i = 0; i < 128; ++i) peak = std::max(peak, std::fabs(y[i]));
    uint16_t sbits = 0x3c00u;
    if (peak > 0.0f) {
        float step = std::max(peak / 7.0f, 1e-6f);
        sbits = f32_to_f16_bits(step);
        if (sbits == 0u) sbits = 0x0001u;
        if (sbits >= 0x7c00u) sbits = 0x7bffu;
    }
    *scale_out = sbits;
    const float sc = f16_bits_to_f32(sbits);
    uint8_t qnib[128];
    for (int i = 0; i < 128; ++i) {
        float mag = std::min(std::fabs(y[i]) / sc, 7.0f);
        int q = std::min(7, int(std::nearbyint(mag)));
        if (y[i] < 0.0f) q = -q;
        qnib[i] = static_cast<uint8_t>(static_cast<unsigned>(q) & 0xFu);
    }
    for (int i = 0; i < 64; ++i) {
        codes64[i] = static_cast<uint8_t>(qnib[2 * i] | (qnib[2 * i + 1] << 4));
    }
}

void decode_saw4_half_cpu(const uint8_t* codes64, uint16_t scale_bits, float* out128) {
    const float sc = f16_bits_to_f32(scale_bits);
    float y[128];
    for (int i = 0; i < 128; ++i) {
        uint8_t byte = codes64[i >> 1];
        uint32_t nib = (uint32_t(byte) >> (4 * (i & 1))) & 0xFu;
        int q = static_cast<int>(nib << 28) >> 28;
        y[i] = float(q) * sc;
    }
    wht_inv_128_cpu(y, out128);
}

void encode_saw4_rows_cpu(const std::vector<float>& raw, int n_rows, int n_kv,
                          std::vector<uint8_t>& codes, std::vector<uint16_t>& scales) {
    const int groups = (n_kv * 256) / 128;
    codes.resize(size_t(n_rows) * size_t(groups) * 64u);
    scales.resize(size_t(n_rows) * size_t(groups));
    for (int r = 0; r < n_rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            const size_t slot = size_t(r) * size_t(groups) + size_t(g);
            encode_saw4_half_cpu(&raw[slot * 128u], &codes[slot * 64u], &scales[slot]);
        }
    }
}

void decode_saw4_rows_cpu(const std::vector<uint8_t>& codes, const std::vector<uint16_t>& scales,
                          int n_rows, int n_kv, std::vector<float>& out) {
    const int groups = (n_kv * 256) / 128;
    out.resize(size_t(n_rows) * size_t(groups) * 128u);
    for (int r = 0; r < n_rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            const size_t slot = size_t(r) * size_t(groups) + size_t(g);
            decode_saw4_half_cpu(&codes[slot * 64u], scales[slot], &out[slot * 128u]);
        }
    }
}

// CPU exact reference oracle for QSA idx_pool scoring
void ref_qsa_score_cpu(const std::vector<float>& q, const std::vector<float>& idx_pool,
                       int rows, int idx_heads, int idx_dim, int idx_block,
                       int score_stride, int64_t pos, const std::vector<int>* at,
                       std::vector<float>& out_scores) {
    out_scores.assign(size_t(rows) * size_t(score_stride), -std::numeric_limits<float>::infinity());
    const float inv_sqrt_d = 1.0f / std::sqrt(float(idx_dim));
    for (int qi = 0; qi < rows; ++qi) {
        const int64_t p = at ? int64_t((*at)[qi]) : (pos + qi);
        const int valid_blocks = (p >= 0) ? int((p + 1) / idx_block) : 0;
        const int lim = std::min(valid_blocks, score_stride);
        for (int b = 0; b < lim; ++b) {
            float acc = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                const float* qh = &q[(size_t(qi) * idx_heads + h) * idx_dim];
                const float* xb = &idx_pool[size_t(b) * idx_dim];
                float dot = 0.0f;
                for (int d = 0; d < idx_dim; ++d) dot += qh[d] * xb[d];
                if (dot > 0.0f) acc += dot;
            }
            out_scores[size_t(qi) * score_stride + b] = acc * inv_sqrt_d;
        }
    }
}

float compute_topk_recall(const float* ref, const float* got, int n, int k) {
    if (n <= 0 || k <= 0) return 1.0f;
    k = std::min(k, n);
    std::vector<int> r_idx(n), g_idx(n);
    std::iota(r_idx.begin(), r_idx.end(), 0);
    std::iota(g_idx.begin(), g_idx.end(), 0);
    std::partial_sort(r_idx.begin(), r_idx.begin() + k, r_idx.end(),
                      [&](int a, int b) { return ref[a] > ref[b]; });
    std::partial_sort(g_idx.begin(), g_idx.begin() + k, g_idx.end(),
                      [&](int a, int b) { return got[a] > got[b]; });
    int hits = 0;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            if (g_idx[i] == r_idx[j]) {
                ++hits;
                break;
            }
        }
    }
    return float(hits) / float(k);
}

float cosine_sim(const float* a, const float* b, size_t n) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ab += double(a[i]) * double(b[i]);
        aa += double(a[i]) * double(a[i]);
        bb += double(b[i]) * double(b[i]);
    }
    if (aa == 0.0 && bb == 0.0) return 1.0f;
    if (aa == 0.0 || bb == 0.0) return 0.0f;
    return float(ab / (std::sqrt(aa) * std::sqrt(bb)));
}

enum class IdxRegime { low_rank_hybrid, low_rank_full128, isotropic };

void generate_idx_blocks(std::vector<float>& idx_pool, int n_blocks, int idx_dim,
                         IdxRegime regime, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    idx_pool.resize(size_t(n_blocks) * idx_dim);
    if (regime == IdxRegime::low_rank_hybrid) {
        // Realistic QSA idx_pool: smooth RoPE [0,64) + rank-16 NoPE [64,128), RMSNorm'd
        const int r = 16;
        std::vector<float> B(size_t(r) * 64);
        for (auto& v : B) v = nd(rng) * 0.35f;
        std::vector<float> mu(64);
        for (auto& v : mu) v = nd(rng) * 0.25f;
        for (int b = 0; b < n_blocks; ++b) {
            float* row = &idx_pool[size_t(b) * idx_dim];
            float angle_base = float(b) * 0.015f;
            for (int p = 0; p < 32; ++p) {
                float theta = angle_base * std::pow(10000.0f, -float(2 * p) / 64.0f);
                float base_x = 0.7f * std::sin(float(p) * 0.3f + float(b % 17) * 0.1f) + 0.25f * nd(rng);
                float base_y = 0.7f * std::cos(float(p) * 0.3f + float(b % 13) * 0.1f) + 0.25f * nd(rng);
                row[2 * p] = base_x * std::cos(theta) - base_y * std::sin(theta);
                row[2 * p + 1] = base_x * std::sin(theta) + base_y * std::cos(theta);
            }
            float coeffs[16];
            for (int k = 0; k < r; ++k) coeffs[k] = nd(rng);
            for (int d = 0; d < 64; ++d) {
                float val = mu[d] + 0.04f * nd(rng);
                for (int k = 0; k < r; ++k) val += coeffs[k] * B[size_t(k) * 64 + d];
                row[64 + d] = val;
            }
            float ss = 0.0f;
            for (int d = 0; d < idx_dim; ++d) ss += row[d] * row[d];
            float inv = 1.0f / std::sqrt(ss / float(idx_dim) + 1e-6f);
            for (int d = 0; d < idx_dim; ++d) row[d] *= inv;
        }
    } else if (regime == IdxRegime::low_rank_full128) {
        // Structured rank-24 across full 128-dim block vectors (operating regime for full-128 SCB)
        const int r = 24;
        std::vector<float> B(size_t(r) * idx_dim);
        for (auto& v : B) v = nd(rng) * 0.30f;
        std::vector<float> mu(idx_dim);
        for (auto& v : mu) v = nd(rng) * 0.20f;
        for (int b = 0; b < n_blocks; ++b) {
            float* row = &idx_pool[size_t(b) * idx_dim];
            float coeffs[24];
            for (int k = 0; k < r; ++k) coeffs[k] = nd(rng);
            for (int d = 0; d < idx_dim; ++d) {
                float val = mu[d] + 0.03f * nd(rng);
                for (int k = 0; k < r; ++k) val += coeffs[k] * B[size_t(k) * idx_dim + d];
                row[d] = val;
            }
            float ss = 0.0f;
            for (int d = 0; d < idx_dim; ++d) ss += row[d] * row[d];
            float inv = 1.0f / std::sqrt(ss / float(idx_dim) + 1e-6f);
            for (int d = 0; d < idx_dim; ++d) row[d] *= inv;
        }
    } else {
        // Adversarial isotropic full-rank high-freq RoPE + near-zero dot boundary
        for (int b = 0; b < n_blocks; ++b) {
            float* row = &idx_pool[size_t(b) * idx_dim];
            float ss = 0.0f;
            for (int d = 0; d < idx_dim; ++d) {
                row[d] = nd(rng);
                ss += row[d] * row[d];
            }
            float inv = 1.0f / std::sqrt(ss / float(idx_dim) + 1e-6f);
            for (int d = 0; d < idx_dim; ++d) row[d] *= inv;
        }
    }
}

void generate_kv_data(std::vector<float>& k_raw, std::vector<float>& v_raw,
                      int n_tokens, int n_kv, int head_dim, int rope_dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int nope_dim = head_dim - rope_dim;
    const int rank = 16;
    k_raw.resize(size_t(n_tokens) * n_kv * head_dim);
    v_raw.resize(size_t(n_tokens) * n_kv * head_dim);

    for (int kh = 0; kh < n_kv; ++kh) {
        std::vector<float> Bk(size_t(rank) * nope_dim), Bv(size_t(rank) * head_dim);
        std::vector<float> muk(nope_dim), muv(head_dim);
        for (auto& x : Bk) x = nd(rng) * 0.30f;
        for (auto& x : Bv) x = nd(rng) * 0.30f;
        for (auto& x : muk) x = nd(rng) * 0.20f;
        for (auto& x : muv) x = nd(rng) * 0.20f;

        for (int t = 0; t < n_tokens; ++t) {
            float* kr = &k_raw[(size_t(t) * n_kv + kh) * head_dim];
            float* vr = &v_raw[(size_t(t) * n_kv + kh) * head_dim];
            for (int p = 0; p < rope_dim / 2; ++p) {
                float theta = float(t) * 0.02f * std::pow(10000.0f, -float(2 * p) / float(rope_dim));
                float x0 = 0.6f * nd(rng);
                float x1 = 0.6f * nd(rng);
                kr[2 * p] = x0 * std::cos(theta) - x1 * std::sin(theta);
                kr[2 * p + 1] = x0 * std::sin(theta) + x1 * std::cos(theta);
            }
            float ck[16], cv[16];
            for (int r = 0; r < rank; ++r) {
                ck[r] = nd(rng);
                cv[r] = nd(rng);
            }
            for (int d = 0; d < nope_dim; ++d) {
                float val = muk[d] + 0.03f * nd(rng);
                for (int r = 0; r < rank; ++r) val += ck[r] * Bk[size_t(r) * nope_dim + d];
                kr[rope_dim + d] = val;
            }
            for (int d = 0; d < head_dim; ++d) {
                float val = muv[d] + 0.03f * nd(rng);
                for (int r = 0; r < rank; ++r) val += cv[r] * Bv[size_t(r) * head_dim + d];
                vr[d] = val;
            }
        }
    }
}

void ref_selected_attn_cpu(const std::vector<float>& q, const std::vector<float>& k_ref,
                           const std::vector<float>& v_ref,
                           const std::vector<int>& sel_ids, const std::vector<int>& sel_count,
                           int sel_cap, int rows, int n_head, int n_kv, int head_dim,
                           float attn_scale, std::vector<float>& out) {
    out.assign(size_t(rows) * n_head * head_dim, 0.0f);
    const int gqa = n_head / n_kv;
    for (int qi = 0; qi < rows; ++qi) {
        const int cnt = sel_count[qi];
        if (cnt <= 0) continue;
        for (int h = 0; h < n_head; ++h) {
            const int kh = h / gqa;
            const float* qh = &q[(size_t(qi) * n_head + h) * head_dim];
            std::vector<float> scores(cnt);
            float mx = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < cnt; ++j) {
                const int p = sel_ids[size_t(qi) * sel_cap + j];
                const float* kp = &k_ref[(size_t(p) * n_kv + kh) * head_dim];
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qh[d] * kp[d];
                scores[j] = dot * attn_scale;
                if (scores[j] > mx) mx = scores[j];
            }
            double sum = 0.0;
            std::vector<double> acc(head_dim, 0.0);
            for (int j = 0; j < cnt; ++j) {
                const double w = std::exp(double(scores[j] - mx));
                sum += w;
                const int p = sel_ids[size_t(qi) * sel_cap + j];
                const float* vp = &v_ref[(size_t(p) * n_kv + kh) * head_dim];
                for (int d = 0; d < head_dim; ++d) acc[d] += w * double(vp[d]);
            }
            float* oh = &out[(size_t(qi) * n_head + h) * head_dim];
            for (int d = 0; d < head_dim; ++d) oh[d] = float(acc[d] / sum);
        }
    }
}

void assert_env_aborts(const char* key, const char* val) {
    pid_t pid = fork();
    require(pid >= 0, "fork for env abort check");
    if (pid == 0) {
        rlimit rl{0, 0};
        setrlimit(RLIMIT_CORE, &rl);
        setenv(key, val, 1);
        freopen("/dev/null", "w", stderr);
        (void)herd::qsa_compress::parse_config_from_env();
        _exit(0);
    }
    int status = 0;
    require(waitpid(pid, &status, 0) == pid, "waitpid for env abort check");
    const bool aborted = WIFSIGNALED(status) || (WIFEXITED(status) && WEXITSTATUS(status) != 0);
    if (!aborted) {
        std::fprintf(stderr, "FAIL: expected %s=%s to fail-closed abort, but exited 0\n", key, val);
        std::exit(1);
    }
}

void test_env_contract() {
    const char* keys[] = {
        "HERD_QSA_COMPRESS_IDX", "HERD_QSA_IDX_RANK", "HERD_QSA_IDX_NOPE_RANK",
        "HERD_QSA_COMPRESS_KV", "HERD_QSA_KV_RANK_K", "HERD_QSA_KV_RANK_V",
        "HERD_QSA_COMPRESS_SEGMENT", "HERD_QSA_COMPRESS_TAIL"
    };
    for (const char* k : keys) unsetenv(k);

    const auto def = herd::qsa_compress::parse_config_from_env();
    require(def.idx_mode == herd::qsa_compress::IdxMode::off, "default idx_mode off");
    require(def.kv_mode == herd::qsa_compress::KvMode::off, "default kv_mode off");
    require(def.idx_rank == 48, "default idx_rank 48");
    require(def.idx_nope_rank == 32, "default idx_nope_rank 32");
    require(def.kv_rank_k == 32, "default kv_rank_k 32");
    require(def.kv_rank_v == 32, "default kv_rank_v 32");
    require(def.segment_tokens == 16384, "default segment_tokens 16384");
    require(def.keep_tail_tokens == 512, "default keep_tail_tokens 512");

    setenv("HERD_QSA_COMPRESS_IDX", "4", 1);
    setenv("HERD_QSA_IDX_NOPE_RANK", "48", 1);
    setenv("HERD_QSA_COMPRESS_KV", "2", 1);
    setenv("HERD_QSA_KV_RANK_K", "64", 1);
    setenv("HERD_QSA_KV_RANK_V", "48", 1);
    const auto ov = herd::qsa_compress::parse_config_from_env();
    require(ov.idx_mode == herd::qsa_compress::IdxMode::hybrid, "override idx_mode hybrid");
    require(ov.idx_nope_rank == 48, "override idx_nope_rank 48");
    require(ov.kv_mode == herd::qsa_compress::KvMode::scb_q4, "override kv_mode scb_q4");
    require(ov.kv_rank_k == 64, "override kv_rank_k 64");
    require(ov.kv_rank_v == 48, "override kv_rank_v 48");
    for (const char* k : keys) unsetenv(k);

    assert_env_aborts("HERD_QSA_COMPRESS_IDX", "9");
    assert_env_aborts("HERD_QSA_COMPRESS_IDX", "-1");
    assert_env_aborts("HERD_QSA_IDX_RANK", "33");
    assert_env_aborts("HERD_QSA_IDX_NOPE_RANK", "20");
    assert_env_aborts("HERD_QSA_COMPRESS_KV", "-1");
    assert_env_aborts("HERD_QSA_COMPRESS_KV", "3");
    assert_env_aborts("HERD_QSA_KV_RANK_K", "12");
    assert_env_aborts("HERD_QSA_KV_RANK_V", "100");
    assert_env_aborts("HERD_QSA_COMPRESS_SEGMENT", "512");
    assert_env_aborts("HERD_QSA_COMPRESS_TAIL", "16");
    std::printf("PASS: QSA compress fail-closed env contract\n");
}

void test_idx_regimes_abc(cudaStream_t stream) {
    using namespace herd::qsa_compress;
    struct Case {
        const char* name;
        IdxMode mode;
        int rank;
        int nope_rank;
        IdxRegime regime;
        float min_recall;
        float max_mae;
    };
    const Case cases[] = {
        {"RegimeA_q8",       IdxMode::q8,     48, 32, IdxRegime::low_rank_hybrid,  0.95f, 0.15f},
        {"RegimeA_q4",       IdxMode::q4,     48, 32, IdxRegime::low_rank_hybrid,  0.88f, 0.25f},
        {"RegimeA_hybrid32", IdxMode::hybrid, 48, 32, IdxRegime::low_rank_hybrid,  0.90f, 0.18f},
        {"RegimeA_scb32",    IdxMode::scb,    32, 32, IdxRegime::low_rank_full128, 0.92f, 0.18f},
        {"RegimeA_scb48",    IdxMode::scb,    48, 32, IdxRegime::low_rank_full128, 0.95f, 0.15f},
        {"RegimeA_scb64",    IdxMode::scb,    64, 32, IdxRegime::low_rank_full128, 0.95f, 0.15f},
        {"RegimeB_iso_q8",   IdxMode::q8,     48, 32, IdxRegime::isotropic,        0.95f, 0.15f},
        {"RegimeB_iso_q4",   IdxMode::q4,     48, 32, IdxRegime::isotropic,        0.90f, 0.25f},
        {"RegimeB_iso_hyb",  IdxMode::hybrid, 48, 32, IdxRegime::isotropic,        0.50f, 0.65f},
    };

    const int idx_dim = 128, idx_heads = 4, idx_block = 4;
    const int n_blocks = 1050;
    const int score_stride = 1088;
    const int rows = 8;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_q(size_t(rows) * idx_heads * idx_dim);
    for (auto& x : h_q) x = nd(rng);

    float* d_q = nullptr;
    float* d_pool = nullptr;
    float* d_scores = nullptr;
    int* d_at = nullptr;
    cuda_check(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "malloc d_q");
    cuda_check(cudaMalloc(&d_pool, size_t(n_blocks) * idx_dim * sizeof(float)), "malloc d_pool");
    cuda_check(cudaMalloc(&d_scores, size_t(rows) * score_stride * sizeof(float)), "malloc d_scores");
    cuda_check(cudaMalloc(&d_at, size_t(rows) * sizeof(int)), "malloc d_at");
    cuda_check(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d q");

    for (const auto& tc : cases) {
        std::vector<float> h_pool;
        generate_idx_blocks(h_pool, n_blocks, idx_dim, tc.regime, 100u + uint32_t(tc.mode));
        cuda_check(cudaMemcpyAsync(d_pool, h_pool.data(), h_pool.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d pool");

        Config cfg;
        cfg.idx_mode = tc.mode;
        cfg.idx_rank = tc.rank;
        cfg.idx_nope_rank = tc.nope_rank;

        IdxBank bank;
        require(seal_idx_segment(bank, cfg, d_pool, 0, 512, idx_dim, idx_block, 0, stream), "seal seg 0");
        require(seal_idx_segment(bank, cfg, d_pool, 512, 1024, idx_dim, idx_block, 0, stream), "seal seg 1");
        require(bank.sealed_blocks == 1024, "sealed_blocks == 1024");
        require(bank.allocated_bytes() > 0, "idx bank allocated_bytes > 0");

        const int64_t pos = int64_t(n_blocks - 2) * idx_block + 1;
        require(score_idx_bank(bank, d_q, d_pool, d_scores, rows, idx_heads, idx_dim, idx_block,
                               score_stride, pos, nullptr, stream), "score_idx_bank prefill");
        std::vector<float> got(size_t(rows) * score_stride);
        cuda_check(cudaMemcpyAsync(got.data(), d_scores, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h scores");
        cuda_check(cudaStreamSynchronize(stream), "sync scores");

        std::vector<float> ref;
        ref_qsa_score_cpu(h_q, h_pool, rows, idx_heads, idx_dim, idx_block, score_stride, pos, nullptr, ref);

        float worst_recall = 1.0f, worst_mae = 0.0f, worst_tail_err = 0.0f;
        for (int qi = 0; qi < rows; ++qi) {
            const int valid = int((pos + qi + 1) / idx_block);
            const float* rrow = &ref[size_t(qi) * score_stride];
            const float* grow = &got[size_t(qi) * score_stride];
            for (int b = valid; b < score_stride; ++b) {
                require(std::isinf(grow[b]) && grow[b] < 0.0f, "causal masked block must be -INF");
            }
            double mae = 0.0;
            for (int b = 0; b < valid; ++b) {
                require(std::isfinite(grow[b]), "valid score must be finite");
                float err = std::fabs(grow[b] - rrow[b]);
                mae += err;
                if (b >= 1024) worst_tail_err = std::max(worst_tail_err, err);
            }
            mae /= double(valid);
            worst_mae = std::max(worst_mae, float(mae));
            worst_recall = std::min(worst_recall, compute_topk_recall(rrow, grow, valid, 64));
        }
        std::printf("  %-18s: recall@64=%.3f mae=%.4f tail_err=%.6f bytes=%zu\n",
                    tc.name, worst_recall, worst_mae, worst_tail_err, bank.allocated_bytes());
        require(worst_recall >= tc.min_recall, tc.name);
        require(worst_mae <= tc.max_mae, tc.name);
        require(worst_tail_err < 1e-3f, "unsealed live tail must match exact FP32");

        std::vector<int> h_at = {300 * 4 + 2, 700 * 4 + 3, 1024 * 4 + 1, 1049 * 4 + 2};
        cuda_check(cudaMemcpyAsync(d_at, h_at.data(), h_at.size() * sizeof(int), cudaMemcpyHostToDevice, stream), "h2d at");
        require(score_idx_bank(bank, d_q, d_pool, d_scores, int(h_at.size()), idx_heads, idx_dim, idx_block,
                               score_stride, 0, d_at, stream), "score_idx_bank decode d_at");
        cuda_check(cudaMemcpyAsync(got.data(), d_scores, h_at.size() * score_stride * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "d2h decode scores");
        cuda_check(cudaStreamSynchronize(stream), "sync decode scores");
        ref_qsa_score_cpu(h_q, h_pool, int(h_at.size()), idx_heads, idx_dim, idx_block, score_stride, 0, &h_at, ref);
        for (int qi = 0; qi < int(h_at.size()); ++qi) {
            const int valid = (h_at[qi] + 1) / idx_block;
            const float* rrow = &ref[size_t(qi) * score_stride];
            const float* grow = &got[size_t(qi) * score_stride];
            for (int b = valid; b < score_stride; ++b) {
                require(std::isinf(grow[b]) && grow[b] < 0.0f, "d_at causal mask must be -INF");
            }
            require(compute_topk_recall(rrow, grow, valid, 32) >= tc.min_recall - 0.03f, "d_at recall");
        }

        bank.reset();
        require(bank.allocated_bytes() == 0 && bank.sealed_blocks == 0, "idx bank reset");
    }

    cudaFree(d_at);
    cudaFree(d_scores);
    cudaFree(d_pool);
    cudaFree(d_q);
    std::printf("PASS: QSA IdxBank Regimes A/B/C across all 4 modes\n");
}

void test_idx_regime_d_vmm_punch(cudaStream_t stream) {
    using namespace herd::qsa_compress;
    const int idx_dim = 128, idx_heads = 4, idx_block = 4;
    const size_t row_bytes = size_t(idx_dim) * sizeof(float);
    const int total_blocks = 16500;
    const int score_stride = 16640;

    herd::vmm::VmmKvPlane idx_plane;
    require(idx_plane.reserve(total_blocks, row_bytes, 0, stream), "reserve idx VMM plane");
    require(idx_plane.ensure_mapped(0, total_blocks, stream), "map idx VMM plane");

    std::vector<float> h_pool;
    generate_idx_blocks(h_pool, total_blocks, idx_dim, IdxRegime::low_rank_hybrid, 777);
    cuda_check(cudaMemcpyAsync(idx_plane.data(), h_pool.data(), h_pool.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream), "h2d idx VMM");
    cuda_check(cudaStreamSynchronize(stream), "sync h2d idx VMM");

    Config cfg;
    cfg.idx_mode = IdxMode::hybrid;
    cfg.idx_nope_rank = 32;

    IdxBank bank;
    float* d_pool = static_cast<float*>(idx_plane.data());
    require(seal_idx_segment(bank, cfg, d_pool, 0, 8192, idx_dim, idx_block, 0, stream), "seal idx VMM seg 0");
    require(seal_idx_segment(bank, cfg, d_pool, 8192, 16384, idx_dim, idx_block, 0, stream), "seal idx VMM seg 1");
    cuda_check(cudaStreamSynchronize(stream), "sync idx seal");

    const size_t freed = idx_plane.punch_hole(0, 16384, stream, /*already_synced=*/true);
    require(freed >= 8u * 1024u * 1024u, "VMM punch freed >= 8 MiB on raw idx_pool");
    require(!idx_plane.is_range_mapped(0, 16384), "raw idx_pool [0, 16384) physically unmapped");
    require(idx_plane.is_range_mapped(16384, total_blocks), "live tail [16384, 16500) still mapped");
    require(bank.allocated_bytes() * 3u < freed, "compressed idx_pool must achieve > 3x compression");

    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int rows = 4;
    std::vector<float> h_q(size_t(rows) * idx_heads * idx_dim);
    for (auto& x : h_q) x = nd(rng);

    float* d_q = nullptr;
    float* d_scores = nullptr;
    float* d_recon = nullptr;
    cuda_check(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "malloc d_q");
    cuda_check(cudaMalloc(&d_scores, size_t(rows) * score_stride * sizeof(float)), "malloc d_scores");
    cuda_check(cudaMalloc(&d_recon, size_t(16384) * idx_dim * sizeof(float)), "malloc d_recon");
    cuda_check(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d q");

    const int64_t pos = int64_t(total_blocks - 1) * idx_block + 3;
    require(score_idx_bank(bank, d_q, d_pool, d_scores, rows, idx_heads, idx_dim, idx_block,
                           score_stride, pos, nullptr, stream), "score_idx_bank over punched VMM");
    std::vector<float> got(size_t(rows) * score_stride);
    cuda_check(cudaMemcpyAsync(got.data(), d_scores, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h punched scores");
    cuda_check(cudaStreamSynchronize(stream), "sync punched scores");

    std::vector<float> ref;
    ref_qsa_score_cpu(h_q, h_pool, rows, idx_heads, idx_dim, idx_block, score_stride, pos, nullptr, ref);
    for (int qi = 0; qi < rows; ++qi) {
        const int valid = int((pos + qi + 1) / idx_block);
        const float* grow = &got[size_t(qi) * score_stride];
        for (int b = 0; b < valid; ++b) {
            require(std::isfinite(grow[b]), "punched VMM idx_pool valid score must be finite");
        }
        for (int b = valid; b < score_stride; ++b) {
            require(std::isinf(grow[b]) && grow[b] < 0.0f, "punched VMM idx_pool causal masked block must be -INF");
        }
        const float rec = compute_topk_recall(&ref[size_t(qi) * score_stride], grow, valid, 256);
        require(rec >= 0.92f, "punched VMM idx_pool top-256 recall >= 0.92");
    }

    require(reconstruct_idx_range(bank, 0, 16384, d_recon, stream), "reconstruct_idx_range");
    std::vector<float> h_recon(size_t(16384) * idx_dim);
    cuda_check(cudaMemcpyAsync(h_recon.data(), d_recon, h_recon.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h recon");
    cuda_check(cudaStreamSynchronize(stream), "sync recon");
    const float cos = cosine_sim(h_pool.data(), h_recon.data(), h_recon.size());
    std::printf("  RegimeD VMM punch: freed=%zu B, compressed=%zu B (%.2fx), recon_cos=%.4f\n",
                freed, bank.allocated_bytes(), double(freed) / double(bank.allocated_bytes()), cos);
    require(cos >= 0.99f, "reconstruct_idx_range cosine >= 0.99");

    bank.reset();
    require(bank.allocated_bytes() == 0, "idx bank reset after VMM punch");
    cuda_check(cudaStreamSynchronize(stream), "sync before idx_plane release");
    idx_plane.release();
    cudaFree(d_recon);
    cudaFree(d_scores);
    cudaFree(d_q);
    std::printf("PASS: QSA IdxBank Regime D (real 2 MiB VMM hole-punching + reconstruct)\n");
}

void test_kv_bank_vmm_punch_and_selected_gather(cudaStream_t stream) {
    using namespace herd::qsa_compress;
    const int n_kv = 2, head_dim = 256, rope_dim = 64, n_head = 16;
    const int total_tokens = 16640;
    const int hot_cold_end = 16576;
    const float attn_scale = 1.0f / std::sqrt(float(head_dim));

    std::vector<float> k_raw, v_raw;
    generate_kv_data(k_raw, v_raw, total_tokens, n_kv, head_dim, rope_dim, 2026);
    std::vector<uint8_t> k_codes, v_codes;
    std::vector<uint16_t> k_scales, v_scales;
    encode_saw4_rows_cpu(k_raw, total_tokens, n_kv, k_codes, k_scales);
    encode_saw4_rows_cpu(v_raw, total_tokens, n_kv, v_codes, v_scales);

    std::vector<float> k_ref, v_ref;
    decode_saw4_rows_cpu(k_codes, k_scales, total_tokens, n_kv, k_ref);
    decode_saw4_rows_cpu(v_codes, v_scales, total_tokens, n_kv, v_ref);

    std::vector<uint16_t> h_hot_k(128u * n_kv * head_dim, 0), h_hot_v(128u * n_kv * head_dim, 0);
    std::vector<float> k_ref_hot = k_ref, v_ref_hot = v_ref;
    for (int t = hot_cold_end; t < total_tokens; ++t) {
        const size_t slot = size_t(t & 127);
        for (int kh = 0; kh < n_kv; ++kh) {
            for (int half = 0; half < 2; ++half) {
                float yk[128], yv[128], rk[128], rv[128];
                const size_t src_off = (size_t(t) * n_kv + kh) * 256u + size_t(half) * 128u;
                wht_fwd_128_cpu(&k_raw[src_off], yk);
                wht_fwd_128_cpu(&v_raw[src_off], yv);
                const size_t dst_off = (slot * n_kv + kh) * 256u + size_t(half) * 128u;
                for (int d = 0; d < 128; ++d) {
                    h_hot_k[dst_off + d] = f32_to_f16_bits(yk[d]);
                    h_hot_v[dst_off + d] = f32_to_f16_bits(yv[d]);
                    yk[d] = f16_bits_to_f32(h_hot_k[dst_off + d]);
                    yv[d] = f16_bits_to_f32(h_hot_v[dst_off + d]);
                }
                wht_inv_128_cpu(yk, rk);
                wht_inv_128_cpu(yv, rv);
                std::memcpy(&k_ref_hot[src_off], rk, 128 * sizeof(float));
                std::memcpy(&v_ref_hot[src_off], rv, 128 * sizeof(float));
            }
        }
    }

    uint16_t *d_hot_k = nullptr, *d_hot_v = nullptr;
    cuda_check(cudaMalloc(&d_hot_k, h_hot_k.size() * sizeof(uint16_t)), "malloc d_hot_k");
    cuda_check(cudaMalloc(&d_hot_v, h_hot_v.size() * sizeof(uint16_t)), "malloc d_hot_v");
    cuda_check(cudaMemcpyAsync(d_hot_k, h_hot_k.data(), h_hot_k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "h2d hot_k");
    cuda_check(cudaMemcpyAsync(d_hot_v, h_hot_v.data(), h_hot_v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "h2d hot_v");

    struct KvCase {
        const char* name;
        KvMode mode;
        int rk;
        int rv;
        float min_cos;
        size_t max_bytes_per_tok;
    };
    const KvCase cases[] = {
        {"scb_q8_r32", KvMode::scb_q8, 32, 32, 0.99f, 240u},
        {"scb_q8_r48", KvMode::scb_q8, 48, 48, 0.99f, 320u},
        {"scb_q4_r32", KvMode::scb_q4, 32, 32, 0.97f, 180u},
    };

    const int max_rows = 4;
    const int sel_cap = 256;
    std::mt19937 rng(31415);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_q(size_t(max_rows) * n_head * head_dim);
    for (auto& x : h_q) x = nd(rng);

    float *d_q = nullptr, *d_out = nullptr;
    int *d_sel_ids = nullptr, *d_sel_count = nullptr;
    cuda_check(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "malloc d_q");
    cuda_check(cudaMalloc(&d_out, h_q.size() * sizeof(float)), "malloc d_out");
    cuda_check(cudaMalloc(&d_sel_ids, size_t(max_rows) * sel_cap * sizeof(int)), "malloc d_sel_ids");
    cuda_check(cudaMalloc(&d_sel_count, size_t(max_rows) * sizeof(int)), "malloc d_sel_count");
    cuda_check(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d q");

    uint8_t *d_rkc = nullptr, *d_rvc = nullptr;
    uint16_t *d_rks = nullptr, *d_rvs = nullptr;
    const int recon_tokens = 256;
    cuda_check(cudaMalloc(&d_rkc, size_t(recon_tokens) * n_kv * 128u), "malloc recon kc");
    cuda_check(cudaMalloc(&d_rvc, size_t(recon_tokens) * n_kv * 128u), "malloc recon vc");
    cuda_check(cudaMalloc(&d_rks, size_t(recon_tokens) * n_kv * 2u * sizeof(uint16_t)), "malloc recon ks");
    cuda_check(cudaMalloc(&d_rvs, size_t(recon_tokens) * n_kv * 2u * sizeof(uint16_t)), "malloc recon vs");

    for (const auto& tc : cases) {
        herd::vmm::VmmKvPlane kc_plane, ks_plane, vc_plane, vs_plane;
        require(kc_plane.reserve(total_tokens, n_kv * 128u, 0, stream), "reserve kc");
        require(vc_plane.reserve(total_tokens, n_kv * 128u, 0, stream), "reserve vc");
        require(ks_plane.reserve(total_tokens, n_kv * 4u, 0, stream), "reserve ks");
        require(vs_plane.reserve(total_tokens, n_kv * 4u, 0, stream), "reserve vs");
        require(kc_plane.ensure_mapped(0, total_tokens, stream), "map kc");
        require(vc_plane.ensure_mapped(0, total_tokens, stream), "map vc");
        require(ks_plane.ensure_mapped(0, total_tokens, stream), "map ks");
        require(vs_plane.ensure_mapped(0, total_tokens, stream), "map vs");

        cuda_check(cudaMemcpyAsync(kc_plane.data(), k_codes.data(), k_codes.size(), cudaMemcpyHostToDevice, stream), "h2d kc");
        cuda_check(cudaMemcpyAsync(vc_plane.data(), v_codes.data(), v_codes.size(), cudaMemcpyHostToDevice, stream), "h2d vc");
        cuda_check(cudaMemcpyAsync(ks_plane.data(), k_scales.data(), k_scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "h2d ks");
        cuda_check(cudaMemcpyAsync(vs_plane.data(), v_scales.data(), v_scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "h2d vs");
        cuda_check(cudaStreamSynchronize(stream), "sync kv h2d");

        Config cfg;
        cfg.kv_mode = tc.mode;
        cfg.kv_rank_k = tc.rk;
        cfg.kv_rank_v = tc.rv;

        KvBank bank;
        const auto* d_kc = static_cast<const uint8_t*>(kc_plane.data());
        const auto* d_vc = static_cast<const uint8_t*>(vc_plane.data());
        const auto* d_ks = static_cast<const uint16_t*>(ks_plane.data());
        const auto* d_vs = static_cast<const uint16_t*>(vs_plane.data());

        require(seal_kv_segment(bank, cfg, d_kc, d_ks, d_vc, d_vs, 0, 8192, n_kv, head_dim, rope_dim, 0, stream), "seal kv seg 0");
        require(seal_kv_segment(bank, cfg, d_kc, d_ks, d_vc, d_vs, 8192, 16384, n_kv, head_dim, rope_dim, 0, stream), "seal kv seg 1");
        require(bank.sealed_tokens == 16384, "sealed_tokens == 16384");
        cuda_check(cudaStreamSynchronize(stream), "sync kv seal");

        const size_t freed_k = kc_plane.punch_hole(0, 16384, stream, /*already_synced=*/true);
        const size_t freed_v = vc_plane.punch_hole(0, 16384, stream, /*already_synced=*/true);
        require(freed_k >= 4u * 1024u * 1024u && freed_v >= 4u * 1024u * 1024u, "VMM punch freed >= 8 MiB raw SAW4");
        require(!kc_plane.is_range_mapped(0, 16384) && !vc_plane.is_range_mapped(0, 16384), "raw SAW4 [0, 16384) unmapped");

        const size_t bytes_per_tok = bank.allocated_bytes() / 16384u;
        require(bytes_per_tok <= tc.max_bytes_per_tok, "compressed KV bytes/tok within budget");

        std::vector<int> h_sel_ids(size_t(max_rows) * sel_cap, 0);
        std::vector<int> h_sel_count = {0, 64, 192, 224};
        for (int j = 0; j < 64; ++j) h_sel_ids[1 * sel_cap + j] = j * 120 + 7;
        for (int j = 0; j < 64; ++j) h_sel_ids[2 * sel_cap + j] = j * 120 + 13;
        for (int j = 0; j < 64; ++j) h_sel_ids[2 * sel_cap + 64 + j] = 8192 + j * 120 + 5;
        for (int j = 0; j < 64; ++j) h_sel_ids[2 * sel_cap + 128 + j] = 16384 + j * 3;
        for (int j = 0; j < 64; ++j) h_sel_ids[3 * sel_cap + j] = j * 115 + 3;
        for (int j = 0; j < 64; ++j) h_sel_ids[3 * sel_cap + 64 + j] = 8192 + j * 115 + 9;
        for (int j = 0; j < 64; ++j) h_sel_ids[3 * sel_cap + 128 + j] = 16384 + j * 3;
        for (int j = 0; j < 32; ++j) h_sel_ids[3 * sel_cap + 192 + j] = 16576 + j * 2;

        cuda_check(cudaMemcpyAsync(d_sel_ids, h_sel_ids.data(), h_sel_ids.size() * sizeof(int), cudaMemcpyHostToDevice, stream), "h2d sel_ids");
        cuda_check(cudaMemcpyAsync(d_sel_count, h_sel_count.data(), h_sel_count.size() * sizeof(int), cudaMemcpyHostToDevice, stream), "h2d sel_count");

        require(attend_selected_kv_bank(bank, d_q, d_kc, d_ks, d_vc, d_vs, nullptr, nullptr,
                                        d_sel_ids, d_sel_count, sel_cap, d_out, 3, n_head, n_kv,
                                        head_dim, attn_scale, hot_cold_end, stream), "attend_selected no hot");
        std::vector<float> got(size_t(max_rows) * n_head * head_dim);
        cuda_check(cudaMemcpyAsync(got.data(), d_out, size_t(3) * n_head * head_dim * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h out");
        cuda_check(cudaStreamSynchronize(stream), "sync out");

        std::vector<float> ref;
        ref_selected_attn_cpu(h_q, k_ref, v_ref, h_sel_ids, h_sel_count, sel_cap, 3, n_head, n_kv, head_dim, attn_scale, ref);

        for (int i = 0; i < n_head * head_dim; ++i) {
            require(got[i] == 0.0f, "empty sel_count must output exact 0.0f");
        }
        const float cos1 = cosine_sim(&ref[1 * n_head * head_dim], &got[1 * n_head * head_dim], n_head * head_dim);
        const float cos2 = cosine_sim(&ref[2 * n_head * head_dim], &got[2 * n_head * head_dim], n_head * head_dim);
        require(cos1 >= tc.min_cos, "seg0-only punched gather cosine");
        require(cos2 >= tc.min_cos, "seg0+seg1+live SAW4 gather cosine");

        require(attend_selected_kv_bank(bank, d_q, d_kc, d_ks, d_vc, d_vs, d_hot_k, d_hot_v,
                                        d_sel_ids, d_sel_count, sel_cap, d_out, 4, n_head, n_kv,
                                        head_dim, attn_scale, hot_cold_end, stream), "attend_selected with hot");
        cuda_check(cudaMemcpyAsync(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h out hot");
        cuda_check(cudaStreamSynchronize(stream), "sync out hot");

        std::vector<float> ref_hot;
        ref_selected_attn_cpu(h_q, k_ref_hot, v_ref_hot, h_sel_ids, h_sel_count, sel_cap, 4, n_head, n_kv, head_dim, attn_scale, ref_hot);
        const float cos3 = cosine_sim(&ref_hot[3 * n_head * head_dim], &got[3 * n_head * head_dim], n_head * head_dim);
        require(cos3 >= tc.min_cos, "seg0+seg1+live+hot_tail gather cosine");

        require(reconstruct_kv_range(bank, 8064, 8064 + recon_tokens, d_rkc, d_rks, d_rvc, d_rvs, stream), "reconstruct_kv_range");
        std::vector<uint8_t> h_rkc(size_t(recon_tokens) * n_kv * 128u), h_rvc(size_t(recon_tokens) * n_kv * 128u);
        std::vector<uint16_t> h_rks(size_t(recon_tokens) * n_kv * 2u), h_rvs(size_t(recon_tokens) * n_kv * 2u);
        cuda_check(cudaMemcpyAsync(h_rkc.data(), d_rkc, h_rkc.size(), cudaMemcpyDeviceToHost, stream), "d2h rkc");
        cuda_check(cudaMemcpyAsync(h_rvc.data(), d_rvc, h_rvc.size(), cudaMemcpyDeviceToHost, stream), "d2h rvc");
        cuda_check(cudaMemcpyAsync(h_rks.data(), d_rks, h_rks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "d2h rks");
        cuda_check(cudaMemcpyAsync(h_rvs.data(), d_rvs, h_rvs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "d2h rvs");
        cuda_check(cudaStreamSynchronize(stream), "sync recon kv");

        for (uint8_t b : h_rkc) require((b & 0xFu) != 0x8u && ((b >> 4) & 0xFu) != 0x8u, "recon K no 0x8 nibble");
        for (uint8_t b : h_rvc) require((b & 0xFu) != 0x8u && ((b >> 4) & 0xFu) != 0x8u, "recon V no 0x8 nibble");
        for (uint16_t s : h_rks) require(s > 0u && s < 0x7c00u, "recon K valid positive finite FP16 scale");
        for (uint16_t s : h_rvs) require(s > 0u && s < 0x7c00u, "recon V valid positive finite FP16 scale");

        std::vector<float> k_recon_f, v_recon_f;
        decode_saw4_rows_cpu(h_rkc, h_rks, recon_tokens, n_kv, k_recon_f);
        decode_saw4_rows_cpu(h_rvc, h_rvs, recon_tokens, n_kv, v_recon_f);
        const size_t base_off = size_t(8064) * n_kv * head_dim;
        const float k_rcos = cosine_sim(&k_ref[base_off], k_recon_f.data(), k_recon_f.size());
        const float v_rcos = cosine_sim(&v_ref[base_off], v_recon_f.data(), v_recon_f.size());
        std::printf("  %-12s: %zu B/tok | cos(seg0)=%.4f cos(mix)=%.4f cos(hot)=%.4f | recon(K=%.4f,V=%.4f)\n",
                    tc.name, bytes_per_tok, cos1, cos2, cos3, k_rcos, v_rcos);
        require(k_rcos >= 0.94f && v_rcos >= 0.94f, "reconstruct_kv_range cosine >= 0.94");

        bank.reset();
        require(bank.allocated_bytes() == 0 && bank.sealed_tokens == 0, "kv bank reset");
        cuda_check(cudaStreamSynchronize(stream), "sync before kv VMM release");
        kc_plane.release();
        vc_plane.release();
        ks_plane.release();
        vs_plane.release();
    }

    cudaFree(d_rvs);
    cudaFree(d_rks);
    cudaFree(d_rvc);
    cudaFree(d_rkc);
    cudaFree(d_sel_count);
    cudaFree(d_sel_ids);
    cudaFree(d_out);
    cudaFree(d_q);
    cudaFree(d_hot_v);
    cudaFree(d_hot_k);
    std::printf("PASS: QSA KvBank VMM hole-punch + selected-row gather + reconstruct\n");
}

} // namespace

int main() {
    // Run fork()-based fail-closed env abort checks BEFORE CUDA context initialization.
    test_env_contract();

    cuda_check(cudaFree(nullptr), "init cuda runtime");
    std::size_t gran = 0;
    require(herd::vmm::query_vmm_support(0, &gran), "CUDA VMM support required");

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");

    test_idx_regimes_abc(stream);
    test_idx_regime_d_vmm_punch(stream);
    test_kv_bank_vmm_punch_and_selected_gather(stream);

    cuda_check(cudaStreamDestroy(stream), "destroy stream");
    std::printf("ALL PASS: qsa_compress_cuda_test (gran=%zu)\n", gran);
    return 0;
}
