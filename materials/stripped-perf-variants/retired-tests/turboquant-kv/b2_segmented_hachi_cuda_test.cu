// Adversarial CUDA RED/GREEN test suite for Option B2:
// 1. Fail-closed HERD_HACHI_AGGRESSIVE / HERD_HACHI_PREFILL_SEGMENT / HERD_HACHI_PREFILL_TAIL env contract
// 2. Aggressive HACHI r32/r32/eb10 fast-path decode (tokens=1 and tokens=4 parity + accuracy + footprint)
// 3. Multi-segment mid-prefill incremental sealing + REAL 2 MiB VMM hole-punching
//    + eval_sealed_prefill_partials + attend_prefill_turbo3_merged (including empty live-tail edge case)
//    + decode_segmented across multiple punched segments + live tail + reset/remap lifecycle.

#include "attention_gpu.hpp"
#include "hachi_gpu.hpp"
#include "vmm_kv_plane.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

void rotate_queries_cpu(const std::vector<float>& q_raw, int rows, int heads, std::vector<float>& q_rot) {
    q_rot.resize(q_raw.size());
    const int total_halves = rows * heads * 2;
    for (int g = 0; g < total_halves; ++g) {
        wht_fwd_128_cpu(&q_raw[size_t(g) * 128u], &q_rot[size_t(g) * 128u]);
    }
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

float cosine_sim_kv_head(const std::vector<float>& a, const std::vector<float>& b,
                         int rows, int heads, int kv_heads, int dim, int target_kh) {
    const int gqa = heads / kv_heads;
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (int qi = 0; qi < rows; ++qi) {
        for (int h = target_kh * gqa; h < (target_kh + 1) * gqa; ++h) {
            const size_t base = (size_t(qi) * heads + h) * dim;
            for (int d = 0; d < dim; ++d) {
                const double x = a[base + d], y = b[base + d];
                ab += x * y;
                aa += x * x;
                bb += y * y;
            }
        }
    }
    if (aa == 0.0 && bb == 0.0) return 1.0f;
    if (aa == 0.0 || bb == 0.0) return 0.0f;
    return float(ab / (std::sqrt(aa) * std::sqrt(bb)));
}

void generate_realistic_kv(std::vector<float>& k_raw, std::vector<float>& v_raw,
                           int n_tokens, int n_kv, int dim, int rope_dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int nope_dim = dim - rope_dim;
    const int rank = 12;
    k_raw.resize(size_t(n_tokens) * n_kv * dim);
    v_raw.resize(size_t(n_tokens) * n_kv * dim);

    for (int kh = 0; kh < n_kv; ++kh) {
        std::vector<float> Bk(size_t(rank) * nope_dim), Bv(size_t(rank) * dim);
        std::vector<float> muk(nope_dim), muv(dim);
        for (auto& x : Bk) x = nd(rng) * 0.25f;
        for (auto& x : Bv) x = nd(rng) * 0.25f;
        for (auto& x : muk) x = nd(rng) * 0.20f;
        for (auto& x : muv) x = nd(rng) * 0.20f;

        const bool eb_spiky = (kh % 2 == 1);
        for (int t = 0; t < n_tokens; ++t) {
            float* kr = &k_raw[(size_t(t) * n_kv + kh) * dim];
            float* vr = &v_raw[(size_t(t) * n_kv + kh) * dim];
            // kh==0: smooth low-rank SCB head; kh==1: spiky heavy-hitter EB head (~6% spikes + sinks)
            const bool heavy = (t < 64) || (eb_spiky && (t % 16 == 0));
            const float boost = eb_spiky ? (heavy ? 3.5f : 0.22f) : ((t < 64) ? 1.8f : 1.0f);
            for (int p = 0; p < rope_dim / 2; ++p) {
                float theta = float(t) * 0.01f * std::pow(1000000.0f, -float(2 * p) / float(rope_dim));
                float x0 = 0.4f * boost * nd(rng);
                float x1 = 0.4f * boost * nd(rng);
                kr[2 * p] = x0 * std::cos(theta) - x1 * std::sin(theta);
                kr[2 * p + 1] = x0 * std::sin(theta) + x1 * std::cos(theta);
            }
            float ck[12], cv[12];
            for (int r = 0; r < rank; ++r) {
                ck[r] = nd(rng) * boost;
                cv[r] = nd(rng) * boost;
            }
            const float k_noise = eb_spiky ? (0.35f * boost) : 0.02f;
            for (int d = 0; d < nope_dim; ++d) {
                float val = (eb_spiky ? 0.0f : muk[d]) + k_noise * nd(rng);
                for (int r = 0; r < rank; ++r) val += ck[r] * Bk[size_t(r) * nope_dim + d];
                kr[rope_dim + d] = val;
            }
            for (int d = 0; d < dim; ++d) {
                float val = muv[d] + 0.02f * nd(rng);
                for (int r = 0; r < rank; ++r) val += cv[r] * Bv[size_t(r) * dim + d];
                vr[d] = val;
            }
        }
    }
}

void ref_causal_attn_cpu(const std::vector<float>& q_raw, const std::vector<float>& k_ref,
                         const std::vector<float>& v_ref, int rows, int heads, int kv_heads,
                         int dim, int64_t pos, float scale, std::vector<float>& out) {
    out.assign(size_t(rows) * heads * dim, 0.0f);
    const int gqa = heads / kv_heads;
    for (int qi = 0; qi < rows; ++qi) {
        const int vis = int(pos + qi + 1);
        for (int h = 0; h < heads; ++h) {
            const int kh = h / gqa;
            const float* qh = &q_raw[(size_t(qi) * heads + h) * dim];
            std::vector<float> scores(vis);
            float mx = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < vis; ++k) {
                const float* kk = &k_ref[(size_t(k) * kv_heads + kh) * dim];
                float dot = 0.0f;
                for (int d = 0; d < dim; ++d) dot += qh[d] * kk[d];
                scores[k] = dot * scale;
                if (scores[k] > mx) mx = scores[k];
            }
            double sum = 0.0;
            std::vector<double> acc(dim, 0.0);
            for (int k = 0; k < vis; ++k) {
                const double w = std::exp(double(scores[k] - mx));
                sum += w;
                const float* vk = &v_ref[(size_t(k) * kv_heads + kh) * dim];
                for (int d = 0; d < dim; ++d) acc[d] += w * double(vk[d]);
            }
            float* oh = &out[(size_t(qi) * heads + h) * dim];
            for (int d = 0; d < dim; ++d) oh[d] = float(acc[d] / sum);
        }
    }
}

void assert_hachi_env_aborts(const char* key, const char* val) {
    pid_t pid = fork();
    require(pid >= 0, "fork for hachi env abort check");
    if (pid == 0) {
        rlimit rl{0, 0};
        setrlimit(RLIMIT_CORE, &rl);
        setenv("HERD_HACHI", "1", 1);
        setenv(key, val, 1);
        freopen("/dev/null", "w", stderr);
        (void)herd::hachi::parse_config_from_env();
        _exit(0);
    }
    int status = 0;
    require(waitpid(pid, &status, 0) == pid, "waitpid for hachi env abort check");
    const bool aborted = WIFSIGNALED(status) || (WIFEXITED(status) && WEXITSTATUS(status) != 0);
    if (!aborted) {
        std::fprintf(stderr, "FAIL: expected %s=%s to fail-closed abort, but exited 0\n", key, val);
        std::exit(1);
    }
}

void test_b2_env_contract() {
    const char* keys[] = {
        "HERD_HACHI", "HERD_HACHI_AGGRESSIVE", "HERD_HACHI_RANK",
        "HERD_HACHI_RANK_K", "HERD_HACHI_RANK_V", "HERD_HACHI_EB_KEEP",
        "HERD_HACHI_PREFILL_SEGMENT", "HERD_HACHI_PREFILL_TAIL"
    };
    for (const char* k : keys) unsetenv(k);

    // Default OFF
    const auto def = herd::hachi::parse_config_from_env();
    require(!def.enabled, "default HERD_HACHI disabled");
    require(def.prefill_segment_tokens == 0, "default prefill_segment_tokens == 0");
    require(def.prefill_tail_tokens == 512, "default prefill_tail_tokens == 512");

    // HERD_HACHI_AGGRESSIVE=1 sets rk=32, rv=32, eb_keep=0.10f
    setenv("HERD_HACHI", "1", 1);
    setenv("HERD_HACHI_AGGRESSIVE", "1", 1);
    const auto agg = herd::hachi::parse_config_from_env();
    require(agg.enabled, "agg enabled");
    require(agg.scb_rank_k == 32 && agg.scb_rank_v == 32, "agg sets rk=32 rv=32");
    require(std::fabs(agg.eb_keep_ratio - 0.10f) < 1e-5f, "agg sets eb_keep=0.10f");

    // Explicit HERD_HACHI_RANK_K overrides aggressive preset
    setenv("HERD_HACHI_RANK_K", "48", 1);
    setenv("HERD_HACHI_PREFILL_SEGMENT", "16384", 1);
    setenv("HERD_HACHI_PREFILL_TAIL", "1024", 1);
    const auto ov = herd::hachi::parse_config_from_env();
    require(ov.scb_rank_k == 48 && ov.scb_rank_v == 32, "explicit RANK_K overrides aggressive");
    require(std::fabs(ov.eb_keep_ratio - 0.10f) < 1e-5f, "eb_keep stays 0.10f");
    require(ov.prefill_segment_tokens == 16384, "prefill_segment_tokens == 16384");
    require(ov.prefill_tail_tokens == 1024, "prefill_tail_tokens == 1024");
    for (const char* k : keys) unsetenv(k);

    // Fail-closed invalid values
    assert_hachi_env_aborts("HERD_HACHI_AGGRESSIVE", "2");
    assert_hachi_env_aborts("HERD_HACHI_PREFILL_SEGMENT", "500");
    assert_hachi_env_aborts("HERD_HACHI_PREFILL_TAIL", "8");
    std::printf("PASS: B2 HACHI fail-closed env contract\n");
}

void test_aggressive_r32_fastpath(cudaStream_t stream) {
    using namespace herd::hachi;
    const int n_kv = 2, dim = 256, heads = 16, rope_dim = 64;
    const int n_tokens = 8448;
    const int seal_end = 8192;
    const float scale = 1.0f / std::sqrt(float(dim));
    const RoPEParams rope = RoPEParams::from_freq_base(rope_dim, 1000000.0f);

    std::vector<float> k_raw, v_raw;
    generate_realistic_kv(k_raw, v_raw, n_tokens, n_kv, dim, rope_dim, 101);
    std::vector<uint8_t> k_codes, v_codes;
    std::vector<uint16_t> k_scales, v_scales;
    encode_saw4_rows_cpu(k_raw, n_tokens, n_kv, k_codes, k_scales);
    encode_saw4_rows_cpu(v_raw, n_tokens, n_kv, v_codes, v_scales);

    std::vector<float> k_ref, v_ref;
    decode_saw4_rows_cpu(k_codes, k_scales, n_tokens, n_kv, k_ref);
    decode_saw4_rows_cpu(v_codes, v_scales, n_tokens, n_kv, v_ref);

    uint8_t *d_kc = nullptr, *d_vc = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    cuda_check(cudaMalloc(&d_kc, k_codes.size()), "malloc kc");
    cuda_check(cudaMalloc(&d_vc, v_codes.size()), "malloc vc");
    cuda_check(cudaMalloc(&d_ks, k_scales.size() * sizeof(uint16_t)), "malloc ks");
    cuda_check(cudaMalloc(&d_vs, v_scales.size() * sizeof(uint16_t)), "malloc vs");
    cuda_check(cudaMemcpyAsync(d_kc, k_codes.data(), k_codes.size(), cudaMemcpyHostToDevice, stream), "h2d kc");
    cuda_check(cudaMemcpyAsync(d_vc, v_codes.data(), v_codes.size(), cudaMemcpyHostToDevice, stream), "h2d vc");
    cuda_check(cudaMemcpyAsync(d_ks, k_scales.data(), k_scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "h2d ks");
    cuda_check(cudaMemcpyAsync(d_vs, v_scales.data(), v_scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "h2d vs");

    Config cfg;
    cfg.enabled = true;
    cfg.scb_rank_k = 32;
    cfg.scb_rank_v = 32;
    cfg.eb_keep_ratio = 0.10f;
    cfg.sink = 64;
    cfg.recent = 128;

    LayerState st;
    require(seal_layer(st, reinterpret_cast<const int8_t*>(d_kc), d_ks, d_vc, d_vs,
                       dim, n_kv, seal_end, herd::turbo3::KvCodec::kSaw4K4V, cfg, stream,
                       nullptr, 0, heads, scale, rope), "seal_layer r32/r32/eb10");
    require(st.sealed && st.scb_rank_k == 32 && st.scb_rank_v == 32, "st sealed r32/r32");
    const size_t bytes_per_tok = st.allocated_bytes() / size_t(seal_end);
    require(bytes_per_tok <= 260u, "aggressive r32/r32/eb10 footprint <= 260 B/layer/tok");

    std::mt19937 rng(202);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_q_raw(size_t(4) * heads * dim), h_q_rot;
    for (auto& x : h_q_raw) x = nd(rng);
    rotate_queries_cpu(h_q_raw, 4, heads, h_q_rot);

    float *d_q = nullptr, *d_out1 = nullptr, *d_out4 = nullptr;
    cuda_check(cudaMalloc(&d_q, h_q_rot.size() * sizeof(float)), "malloc d_q");
    cuda_check(cudaMalloc(&d_out1, size_t(heads) * dim * sizeof(float)), "malloc d_out1");
    cuda_check(cudaMalloc(&d_out4, size_t(4) * heads * dim * sizeof(float)), "malloc d_out4");
    cuda_check(cudaMemcpyAsync(d_q, h_q_rot.data(), h_q_rot.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d q");

    const int64_t pos = n_tokens - 4;
    require(decode_layer(st, d_q, reinterpret_cast<const int8_t*>(d_kc), d_ks, d_vc, d_vs,
                         d_out1, dim, heads, n_kv, pos, 1, false, scale, nullptr, n_tokens,
                         herd::turbo3::KvCodec::kSaw4K4V, stream, rope), "decode_layer tokens=1");
    require(decode_layer(st, d_q, reinterpret_cast<const int8_t*>(d_kc), d_ks, d_vc, d_vs,
                         d_out4, dim, heads, n_kv, pos, 4, false, scale, nullptr, n_tokens,
                         herd::turbo3::KvCodec::kSaw4K4V, stream, rope), "decode_layer tokens=4");

    std::vector<float> got1(size_t(heads) * dim), got4(size_t(4) * heads * dim);
    cuda_check(cudaMemcpyAsync(got1.data(), d_out1, got1.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h out1");
    cuda_check(cudaMemcpyAsync(got4.data(), d_out4, got4.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h out4");
    cuda_check(cudaStreamSynchronize(stream), "sync decode");

    float max_parity_diff = 0.0f;
    for (size_t i = 0; i < got1.size(); ++i) {
        max_parity_diff = std::max(max_parity_diff, std::fabs(got1[i] - got4[i]));
    }
    std::vector<float> ref4;
    ref_causal_attn_cpu(h_q_raw, k_ref, v_ref, 4, heads, n_kv, dim, pos, scale, ref4);
    const float cos4 = cosine_sim(ref4.data(), got4.data(), ref4.size());
    const float cos4_scb = cosine_sim_kv_head(ref4, got4, 4, heads, n_kv, dim, 0);
    const float cos4_eb  = cosine_sim_kv_head(ref4, got4, 4, heads, n_kv, dim, 1);
    std::printf("  Aggressive r32/r32/eb10: %zu B/tok, cos=%.4f (scb=%.4f eb=%.4f), tok1_vs_tok4_diff=%.6f\n",
                bytes_per_tok, cos4, cos4_scb, cos4_eb, max_parity_diff);
    require(cos4_scb >= 0.99f, "r32/r32/eb10 SCB head cosine >= 0.99");
    require(cos4_eb >= 0.95f, "r32/r32/eb10 EB head cosine >= 0.95");
    require(max_parity_diff < 1e-3f, "tokens=1 vs tokens=4 row-0 parity");

    st.release();
    cudaFree(d_out4);
    cudaFree(d_out1);
    cudaFree(d_q);
    cudaFree(d_vs);
    cudaFree(d_ks);
    cudaFree(d_vc);
    cudaFree(d_kc);
    std::printf("PASS: B2 Aggressive HACHI r32/r32/eb10 fast-path decode\n");
}

void test_segmented_prefill_vmm_punch_and_merge(cudaStream_t stream) {
    using namespace herd::hachi;
    const int n_kv = 2, dim = 256, heads = 16, rope_dim = 64;
    const int max_tokens = 17408;
    const int total_tokens = 17152;
    const float scale = 1.0f / std::sqrt(float(dim));
    const RoPEParams rope = RoPEParams::from_freq_base(rope_dim, 1000000.0f);

    std::vector<float> k_raw, v_raw;
    generate_realistic_kv(k_raw, v_raw, total_tokens, n_kv, dim, rope_dim, 505);
    std::vector<uint8_t> k_codes, v_codes;
    std::vector<uint16_t> k_scales, v_scales;
    encode_saw4_rows_cpu(k_raw, total_tokens, n_kv, k_codes, k_scales);
    encode_saw4_rows_cpu(v_raw, total_tokens, n_kv, v_codes, v_scales);

    std::vector<float> k_ref, v_ref;
    decode_saw4_rows_cpu(k_codes, k_scales, total_tokens, n_kv, k_ref);
    decode_saw4_rows_cpu(v_codes, v_scales, total_tokens, n_kv, v_ref);

    herd::vmm::VmmKvPlane kc_plane, ks_plane, vc_plane, vs_plane;
    require(kc_plane.reserve(max_tokens, n_kv * 128u, 0, stream), "reserve kc");
    require(vc_plane.reserve(max_tokens, n_kv * 128u, 0, stream), "reserve vc");
    require(ks_plane.reserve(max_tokens, n_kv * 4u, 0, stream), "reserve ks");
    require(vs_plane.reserve(max_tokens, n_kv * 4u, 0, stream), "reserve vs");
    require(kc_plane.ensure_mapped(0, total_tokens, stream), "map kc");
    require(vc_plane.ensure_mapped(0, total_tokens, stream), "map vc");
    require(ks_plane.ensure_mapped(0, total_tokens, stream), "map ks");
    require(vs_plane.ensure_mapped(0, total_tokens, stream), "map vs");

    auto copy_kv_range = [&](int start, int end) {
        const size_t cnt = size_t(end - start);
        const size_t c_stride = size_t(n_kv) * 128u;
        const size_t s_stride = size_t(n_kv) * 2u;
        cuda_check(cudaMemcpyAsync(static_cast<uint8_t*>(kc_plane.data()) + size_t(start) * c_stride,
                                   &k_codes[size_t(start) * c_stride], cnt * c_stride, cudaMemcpyHostToDevice, stream), "h2d kc range");
        cuda_check(cudaMemcpyAsync(static_cast<uint8_t*>(vc_plane.data()) + size_t(start) * c_stride,
                                   &v_codes[size_t(start) * c_stride], cnt * c_stride, cudaMemcpyHostToDevice, stream), "h2d vc range");
        cuda_check(cudaMemcpyAsync(static_cast<uint16_t*>(ks_plane.data()) + size_t(start) * s_stride,
                                   &k_scales[size_t(start) * s_stride], cnt * s_stride * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "h2d ks range");
        cuda_check(cudaMemcpyAsync(static_cast<uint16_t*>(vs_plane.data()) + size_t(start) * s_stride,
                                   &v_scales[size_t(start) * s_stride], cnt * s_stride * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "h2d vs range");
    };

    const auto* d_kc = static_cast<const int8_t*>(kc_plane.data());
    const auto* d_vc = static_cast<const unsigned char*>(vc_plane.data());
    const auto* d_ks = static_cast<const uint16_t*>(ks_plane.data());
    const auto* d_vs = static_cast<const uint16_t*>(vs_plane.data());

    Config cfg;
    cfg.enabled = true;
    cfg.scb_rank_k = 32;
    cfg.scb_rank_v = 32;
    cfg.eb_keep_ratio = 0.15f;
    cfg.sink = 64;
    cfg.recent = 128;

    SegmentedLayerBank bank;

    // Prefill scratch & query buffers (unrotated d_q_raw for attend_prefill_turbo3_merged, WHT-rotated d_q_rot for HACHI)
    const int q_rows = 16;
    const size_t score_floats = herd::turbo3::prefill_reserve_floats(heads, dim) + (size_t(8) << 20);
    const size_t work_halves = 16u * 1024u * 1024u / sizeof(uint16_t);
    float *d_q_raw = nullptr, *d_q_rot = nullptr, *d_prior_o = nullptr, *d_prior_max = nullptr, *d_prior_sum = nullptr;
    float *d_out = nullptr, *d_score = nullptr;
    void* d_work = nullptr;
    cuda_check(cudaMalloc(&d_q_raw, size_t(q_rows) * heads * dim * sizeof(float)), "malloc d_q_raw");
    cuda_check(cudaMalloc(&d_q_rot, size_t(q_rows) * heads * dim * sizeof(float)), "malloc d_q_rot");
    cuda_check(cudaMalloc(&d_prior_o, size_t(q_rows) * heads * dim * sizeof(float)), "malloc prior_o");
    cuda_check(cudaMalloc(&d_prior_max, size_t(q_rows) * heads * sizeof(float)), "malloc prior_max");
    cuda_check(cudaMalloc(&d_prior_sum, size_t(q_rows) * heads * sizeof(float)), "malloc prior_sum");
    cuda_check(cudaMalloc(&d_out, size_t(q_rows) * heads * dim * sizeof(float)), "malloc d_out");
    cuda_check(cudaMalloc(&d_score, score_floats * sizeof(float)), "malloc d_score");
    cuda_check(cudaMalloc(&d_work, work_halves * sizeof(uint16_t)), "malloc d_work");

    std::mt19937 rng(808);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_q_raw(size_t(q_rows) * heads * dim), h_q_rot;
    for (auto& x : h_q_raw) x = nd(rng);
    rotate_queries_cpu(h_q_raw, q_rows, heads, h_q_rot);
    cuda_check(cudaMemcpyAsync(d_q_raw, h_q_raw.data(), h_q_raw.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d q_raw");
    cuda_check(cudaMemcpyAsync(d_q_rot, h_q_rot.data(), h_q_rot.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d q_rot");

    // Step 1: Prefill chunk 0 [0, 8704), seal segment 0 [0, 8192), punch [0, 8192)
    copy_kv_range(0, 8704);
    require(seal_segment(bank, d_kc, d_ks, d_vc, d_vs, dim, n_kv, 0, 8192,
                         herd::turbo3::KvCodec::kSaw4K4V, cfg, stream, nullptr, 0, heads, scale, rope), "seal seg 0");
    require(bank.num_segments() == 1 && bank.total_seal_end == 8192, "bank after seg 0");
    cuda_check(cudaStreamSynchronize(stream), "sync seg 0");
    const size_t p0_k = kc_plane.punch_hole(0, 8192, stream, /*already_synced=*/true);
    const size_t p0_v = vc_plane.punch_hole(0, 8192, stream, /*already_synced=*/true);
    require(p0_k >= 2u * 1024u * 1024u && p0_v >= 2u * 1024u * 1024u, "seg 0 punched >= 4 MiB");
    require(!kc_plane.is_range_mapped(0, 8192) && !vc_plane.is_range_mapped(0, 8192), "seg 0 physically unmapped");

    // Step 2: Prefill chunk 1 [8704, 16896), eval sealed seg 0 + merge with live tail [8192, 16896)
    copy_kv_range(8704, 16896);
    require(eval_sealed_prefill_partials(bank, d_q_rot, q_rows, heads, n_kv, dim, scale,
                                         d_prior_o, d_prior_max, d_prior_sum, stream), "eval partials seg 0");
    const int64_t pos1 = 16896 - q_rows;
    herd::turbo3::attend_prefill_turbo3_merged(
        d_q_raw, d_kc, d_ks, d_vc, d_out, dim, heads, n_kv, pos1, q_rows, false, scale,
        0, 0, false, nullptr, d_score, score_floats, d_work, work_halves, stream,
        false, d_vs, herd::turbo3::KvCodec::kSaw4K4V, nullptr, 0, nullptr, nullptr, nullptr,
        /*key_start=*/8192, d_prior_o, d_prior_max, d_prior_sum);
    std::vector<float> got1(size_t(q_rows) * heads * dim), ref1;
    cuda_check(cudaMemcpyAsync(got1.data(), d_out, got1.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h chunk1");
    cuda_check(cudaStreamSynchronize(stream), "sync chunk1");
    ref_causal_attn_cpu(h_q_raw, k_ref, v_ref, q_rows, heads, n_kv, dim, pos1, scale, ref1);
    const float cos_c1 = cosine_sim(ref1.data(), got1.data(), ref1.size());
    const float cos_c1_scb = cosine_sim_kv_head(ref1, got1, q_rows, heads, n_kv, dim, 0);
    const float cos_c1_eb  = cosine_sim_kv_head(ref1, got1, q_rows, heads, n_kv, dim, 1);
    std::printf("  Chunk 1 (1 punched seg + live tail): cos=%.4f (scb=%.4f eb=%.4f)\n", cos_c1, cos_c1_scb, cos_c1_eb);
    require(cos_c1_scb >= 0.99f, "chunk 1 SCB head cosine >= 0.99");
    require(cos_c1_eb >= 0.95f, "chunk 1 EB head cosine >= 0.95");

    // Step 3: Seal segment 1 [8192, 16384), punch [0, 16384)
    require(seal_segment(bank, d_kc, d_ks, d_vc, d_vs, dim, n_kv, 8192, 16384,
                         herd::turbo3::KvCodec::kSaw4K4V, cfg, stream, nullptr, 0, heads, scale, rope), "seal seg 1");
    require(bank.num_segments() == 2 && bank.total_seal_end == 16384, "bank after seg 1");
    cuda_check(cudaStreamSynchronize(stream), "sync seg 1");
    const size_t p1_k = kc_plane.punch_hole(0, 16384, stream, /*already_synced=*/true);
    const size_t p1_v = vc_plane.punch_hole(0, 16384, stream, /*already_synced=*/true);
    require(p1_k >= 2u * 1024u * 1024u && p1_v >= 2u * 1024u * 1024u, "seg 1 punched >= 4 MiB more");
    require(!kc_plane.is_range_mapped(0, 16384) && !vc_plane.is_range_mapped(0, 16384), "seg 0+1 physically unmapped");

    // Step 4: Prefill chunk 2 [16896, 17152), eval sealed seg 0+1 + merge with live tail [16384, 17152)
    copy_kv_range(16896, total_tokens);
    require(eval_sealed_prefill_partials(bank, d_q_rot, q_rows, heads, n_kv, dim, scale,
                                         d_prior_o, d_prior_max, d_prior_sum, stream), "eval partials seg 0+1");
    const int64_t pos2 = total_tokens - q_rows;
    herd::turbo3::attend_prefill_turbo3_merged(
        d_q_raw, d_kc, d_ks, d_vc, d_out, dim, heads, n_kv, pos2, q_rows, false, scale,
        0, 0, false, nullptr, d_score, score_floats, d_work, work_halves, stream,
        false, d_vs, herd::turbo3::KvCodec::kSaw4K4V, nullptr, 0, nullptr, nullptr, nullptr,
        /*key_start=*/16384, d_prior_o, d_prior_max, d_prior_sum);
    std::vector<float> got2(size_t(q_rows) * heads * dim), ref2;
    cuda_check(cudaMemcpyAsync(got2.data(), d_out, got2.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h chunk2");
    cuda_check(cudaStreamSynchronize(stream), "sync chunk2");
    ref_causal_attn_cpu(h_q_raw, k_ref, v_ref, q_rows, heads, n_kv, dim, pos2, scale, ref2);
    const float cos_c2 = cosine_sim(ref2.data(), got2.data(), ref2.size());
    const float cos_c2_scb = cosine_sim_kv_head(ref2, got2, q_rows, heads, n_kv, dim, 0);
    const float cos_c2_eb  = cosine_sim_kv_head(ref2, got2, q_rows, heads, n_kv, dim, 1);
    std::printf("  Chunk 2 (2 punched segs + live tail): cos=%.4f (scb=%.4f eb=%.4f)\n", cos_c2, cos_c2_scb, cos_c2_eb);
    require(cos_c2_scb >= 0.99f, "chunk 2 SCB head cosine >= 0.99");
    require(cos_c2_eb >= 0.95f, "chunk 2 EB head cosine >= 0.95");

    // Step 5: Edge case — empty live tail (key_start == pos + rows) normalizes prior_o / prior_sum cleanly
    herd::turbo3::attend_prefill_turbo3_merged(
        d_q_raw, nullptr, nullptr, nullptr, d_out, dim, heads, n_kv, 16384 - q_rows, q_rows, false, scale,
        0, 0, false, nullptr, d_score, score_floats, d_work, work_halves, stream,
        false, nullptr, herd::turbo3::KvCodec::kSaw4K4V, nullptr, 0, nullptr, nullptr, nullptr,
        /*key_start=*/16384, d_prior_o, d_prior_max, d_prior_sum);
    std::vector<float> got_empty(size_t(q_rows) * heads * dim);
    std::vector<float> h_prior_o(size_t(q_rows) * heads * dim);
    std::vector<float> h_prior_sum(size_t(q_rows) * heads);
    cuda_check(cudaMemcpyAsync(got_empty.data(), d_out, got_empty.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h empty tail");
    cuda_check(cudaMemcpyAsync(h_prior_o.data(), d_prior_o, h_prior_o.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h prior_o");
    cuda_check(cudaMemcpyAsync(h_prior_sum.data(), d_prior_sum, h_prior_sum.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h prior_sum");
    cuda_check(cudaStreamSynchronize(stream), "sync empty tail");
    float empty_max_diff = 0.0f, empty_max_abs = 0.0f;
    for (int qi = 0; qi < q_rows; ++qi) {
        for (int h = 0; h < heads; ++h) {
            const float denom = h_prior_sum[size_t(qi) * heads + h];
            require(std::isfinite(denom) && denom > 0.0f, "empty live-tail prior_sum must be positive finite");
            const size_t base = (size_t(qi) * heads + h) * dim;
            float inv_o[256];
            wht_inv_128_cpu(&h_prior_o[base], &inv_o[0]);
            wht_inv_128_cpu(&h_prior_o[base + 128], &inv_o[128]);
            for (int d = 0; d < dim; ++d) {
                const float v = got_empty[base + d];
                require(std::isfinite(v), "empty live-tail merge must be finite");
                const float exp_v = inv_o[d] / denom;
                empty_max_diff = std::max(empty_max_diff, std::fabs(v - exp_v));
                empty_max_abs = std::max(empty_max_abs, std::fabs(v));
            }
        }
    }
    require(empty_max_abs > 1e-3f, "empty live-tail output must be non-zero");
    require(empty_max_diff < 1e-4f, "empty live-tail output must equal prior_o / prior_sum");

    // Step 6: Multi-segment decode across seg 0+1 + live tail [16384, 17152)
    const int64_t dec_pos = total_tokens - 4;
    require(decode_segmented(bank, d_q_rot, d_kc, d_ks, d_vc, d_vs, d_out, dim, heads, n_kv,
                             dec_pos, 4, false, scale, nullptr, total_tokens,
                             herd::turbo3::KvCodec::kSaw4K4V, stream, rope), "decode_segmented 4 tokens");
    std::vector<float> got_dec(size_t(4) * heads * dim), ref_dec;
    cuda_check(cudaMemcpyAsync(got_dec.data(), d_out, got_dec.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h dec");
    cuda_check(cudaStreamSynchronize(stream), "sync dec");
    ref_causal_attn_cpu(h_q_raw, k_ref, v_ref, 4, heads, n_kv, dim, dec_pos, scale, ref_dec);
    const float cos_dec = cosine_sim(ref_dec.data(), got_dec.data(), ref_dec.size());
    const float cos_dec_scb = cosine_sim_kv_head(ref_dec, got_dec, 4, heads, n_kv, dim, 0);
    const float cos_dec_eb  = cosine_sim_kv_head(ref_dec, got_dec, 4, heads, n_kv, dim, 1);
    std::printf("  decode_segmented (2 punched segs + live tail): cos=%.4f (scb=%.4f eb=%.4f)\n", cos_dec, cos_dec_scb, cos_dec_eb);
    require(cos_dec_scb >= 0.99f, "decode_segmented SCB head cosine >= 0.99");
    require(cos_dec_eb >= 0.95f, "decode_segmented EB head cosine >= 0.95");

    // Step 7: Reset & VMM remap lifecycle
    bank.reset();
    require(bank.empty() && bank.allocated_bytes() == 0 && bank.total_seal_end == 0, "bank reset clears all");
    require(kc_plane.ensure_mapped(0, 8192, stream) && vc_plane.ensure_mapped(0, 8192, stream), "VMM remap after reset");
    require(kc_plane.is_range_mapped(0, 8192) && vc_plane.is_range_mapped(0, 8192), "remapped range active");

    cuda_check(cudaStreamSynchronize(stream), "sync before vmm plane release");
    kc_plane.release();
    vc_plane.release();
    ks_plane.release();
    vs_plane.release();
    cudaFree(d_work);
    cudaFree(d_score);
    cudaFree(d_out);
    cudaFree(d_prior_sum);
    cudaFree(d_prior_max);
    cudaFree(d_prior_o);
    cudaFree(d_q_rot);
    cudaFree(d_q_raw);
    std::printf("PASS: B2 segmented mid-prefill seal + VMM punch + merge + decode_segmented\n");
}

} // namespace

int main() {
    test_b2_env_contract();

    cuda_check(cudaFree(nullptr), "init cuda runtime");
    std::size_t gran = 0;
    require(herd::vmm::query_vmm_support(0, &gran), "CUDA VMM support required");

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");

    test_aggressive_r32_fastpath(stream);
    test_segmented_prefill_vmm_punch_and_merge(stream);

    cuda_check(cudaStreamDestroy(stream), "destroy stream");
    std::printf("ALL PASS: b2_segmented_hachi_cuda_test (gran=%zu)\n", gran);
    return 0;
}
