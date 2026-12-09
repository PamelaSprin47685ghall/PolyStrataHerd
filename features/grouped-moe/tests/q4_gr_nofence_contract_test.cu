// Adversarial GPU contract test for herd::grouped_moe::q4_gr_up_nofence (Q6_K=14 & Q8_0=8).
// Compiles cleanly on CUDA (nvcc), MUSA (musa-nvcc -D__MUSA_BUILD__), and HIP (hipcc).
// Explicitly falsifies:
//   1. Non-power-of-2 rows {1,2,3,5,7,8} across MAX_T=1/2/4/8 dispatch & lane<rows guards;
//   2. Q6_K 210B odd-row 2B alignment + signed per-16 scales + extreme 6-bit codes;
//   3. High-pressure geometry hc=8, hc_lr=512 (saturating s_u[8][128] & s_d8[8][16]);
//   4. Block-by-block Q8_1 ds.y == sum(mixed[t, g0..g0+31]) exactness (catches d*sumq bug!);
//   5. All-zero block safety (qs==0, ds=={0,0}, zero NaN/Inf) + mixed_xq==nullptr mode;
//   6. Front/back sentinel guard pages + fail-closed invalid parameter rejection + --bench.

#include "grouped.hpp"

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GGML_COMMON_DECL_HIP
#define GPU_ERR hipError_t
#define GPU_OK hipSuccess
#define GPU_STR hipGetErrorString
#define GPU_MALLOC hipMalloc
#define GPU_FREE hipFree
#define GPU_MEMCPY hipMemcpy
#define GPU_MEMSET hipMemset
#define GPU_H2D hipMemcpyHostToDevice
#define GPU_D2H hipMemcpyDeviceToHost
#define GPU_STREAM hipStream_t
#define GPU_STREAM_CREATE hipStreamCreate
#define GPU_STREAM_DESTROY hipStreamDestroy
#define GPU_STREAM_SYNC hipStreamSynchronize
#define GPU_EVENT hipEvent_t
#define GPU_EVENT_CREATE hipEventCreate
#define GPU_EVENT_DESTROY hipEventDestroy
#define GPU_EVENT_RECORD hipEventRecord
#define GPU_EVENT_SYNC hipEventSynchronize
#define GPU_EVENT_ELAPSED hipEventElapsedTime
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define GGML_COMMON_DECL_CUDA
#define GPU_ERR cudaError_t
#define GPU_OK cudaSuccess
#define GPU_STR cudaGetErrorString
#define GPU_MALLOC cudaMalloc
#define GPU_FREE cudaFree
#define GPU_MEMCPY cudaMemcpy
#define GPU_MEMSET cudaMemset
#define GPU_H2D cudaMemcpyHostToDevice
#define GPU_D2H cudaMemcpyDeviceToHost
#define GPU_STREAM cudaStream_t
#define GPU_STREAM_CREATE cudaStreamCreate
#define GPU_STREAM_DESTROY cudaStreamDestroy
#define GPU_STREAM_SYNC cudaStreamSynchronize
#define GPU_EVENT cudaEvent_t
#define GPU_EVENT_CREATE cudaEventCreate
#define GPU_EVENT_DESTROY cudaEventDestroy
#define GPU_EVENT_RECORD cudaEventRecord
#define GPU_EVENT_SYNC cudaEventSynchronize
#define GPU_EVENT_ELAPSED cudaEventElapsedTime
#endif

#include <strata/quant/strata-quant-common.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void ck(GPU_ERR err, const char* what) {
    if (err == GPU_OK) return;
    std::fprintf(stderr, "FAIL %s: %s\n", what, GPU_STR(err));
    std::exit(1);
}

void need(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL assertion: %s\n", msg);
        std::exit(1);
    }
}

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float rand_f(uint32_t& s, float lo, float hi) {
    return lo + (hi - lo) * (float(lcg(s) >> 8) * (1.0f / 16777216.0f));
}

uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t half_m = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) half_m += 1u;
        return uint16_t(sign | half_m);
    }
    if (exp >= 31) return uint16_t(sign | 0x7bffu);
    uint32_t round_m = mant + 0x1000u;
    if (round_m & 0x800000u) {
        round_m = 0;
        ++exp;
        if (exp >= 31) return uint16_t(sign | 0x7bffu);
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (round_m >> 13));
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3ffu;
            u = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

void write_half(void* dst, float v) {
    const uint16_t h = f32_to_f16(v);
    std::memcpy(dst, &h, 2);
}

void write_ds(block_q8_1& b, float d, float s) {
    uint16_t h[2] = {f32_to_f16(d), f32_to_f16(s)};
    std::memcpy(&b.ds, h, 4);
}

void read_ds(const block_q8_1& b, float& d, float& s) {
    uint16_t h[2] = {};
    std::memcpy(h, &b.ds, 4);
    d = f16_to_f32(h[0]);
    s = f16_to_f32(h[1]);
}

uint16_t read_half_bits(const void* src) {
    uint16_t h = 0;
    std::memcpy(&h, src, 2);
    return h;
}

std::vector<block_q8_1> make_q8_1(const std::vector<float>& x, int rows, int width) {
    const int nb = width / 32;
    std::vector<block_q8_1> out(size_t(rows) * nb);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            auto& dst = out[size_t(r) * nb + b];
            float amax = 0.0f, sum = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float v = x[size_t(r) * width + b * 32 + j];
                amax = std::max(amax, std::fabs(v));
                sum += v;
            }
            const float d = amax == 0.0f ? 0.0f : amax / 127.0f;
            const float id = d == 0.0f ? 0.0f : 1.0f / d;
            for (int j = 0; j < 32; ++j) {
                int q = d == 0.0f ? 0 : int(std::round(x[size_t(r) * width + b * 32 + j] * id));
                dst.qs[j] = int8_t(std::max(-127, std::min(127, q)));
            }
            write_ds(dst, d, sum);
        }
    }
    return out;
}

double dot_q6k_q8_1(const block_q6_K* wrow, int nb256, const block_q8_1* xrow) {
    double acc = 0.0;
    for (int b256 = 0; b256 < nb256; ++b256) {
        const block_q6_K& blk = wrow[b256];
        const double dw = f16_to_f32(read_half_bits(&blk.d));
        for (int part = 0; part < 8; ++part) {
            const int h = part >> 2, k4 = part & 3;
            const uint8_t* ql = blk.ql + 64 * h + 32 * (k4 & 1);
            const uint8_t* qh = blk.qh + 32 * h;
            const int lshift = 4 * (k4 >> 1);
            const int hshift = 2 * k4;
            const block_q8_1& xb = xrow[b256 * 8 + part];
            float xd = 0.0f, xs = 0.0f;
            read_ds(xb, xd, xs);
            for (int half = 0; half < 2; ++half) {
                const double sc = dw * double(blk.scales[2 * part + half]);
                int64_t dot_i = 0;
                for (int j = 0; j < 16; ++j) {
                    const int idx = half * 16 + j;
                    const int lo = (ql[idx] >> lshift) & 0x0f;
                    const int hi = ((qh[idx] >> hshift) & 0x03) << 4;
                    const int wq = (lo | hi) - 32;
                    dot_i += int64_t(wq) * int64_t(xb.qs[idx]);
                }
                acc += double(dot_i) * sc * double(xd);
            }
        }
    }
    return acc;
}

double dot_q8_0_q8_1(const block_q8_0* wrow, int nb32, const block_q8_1* xrow) {
    double acc = 0.0;
    for (int b = 0; b < nb32; ++b) {
        const block_q8_0& wb = wrow[b];
        const block_q8_1& xb = xrow[b];
        const double dw = f16_to_f32(read_half_bits(&wb.d));
        float xd = 0.0f, xs = 0.0f;
        read_ds(xb, xd, xs);
        int64_t dot_i = 0;
        for (int j = 0; j < 32; ++j) dot_i += int64_t(wb.qs[j]) * int64_t(xb.qs[j]);
        acc += double(dot_i) * dw * double(xd);
    }
    return acc;
}

void run_case(const char* name, int w_type, int n_embd, int hc, int hc_lr, int rows,
              bool want_xq, bool include_zero_block, GPU_STREAM stream, uint32_t& seed) {
    const int nb_lo = hc_lr / 32;
    const int nb_out = n_embd / 32;

    std::vector<float> h_lo_f32(size_t(rows) * hc_lr);
    for (auto& v : h_lo_f32) v = rand_f(seed, -1.5f, 1.5f);
    const std::vector<block_q8_1> h_lo_xq = make_q8_1(h_lo_f32, rows, hc_lr);

    // Deliberately inject one outlier channel + 31 small biased channels inside block 0 (d0..d0+31):
    // For 1 large channel (+50.0) and 31 small channels (+0.18 each, below 0.5*d = 0.197 -> quantize to 0!):
    //   true sum(y)   = 50.0 + 31 * 0.18 = 55.58
    //   buggy d*sumq  = 50.0 + 31 * 0    = 50.00  (10% error!! Instantly falsifies buggy d*sumq!)
    std::vector<float> h_xn(size_t(rows) * hc * n_embd);
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < hc; ++c) {
            for (int d = 0; d < n_embd; ++d) {
                float v = rand_f(seed, -2.0f, 2.0f);
                if (d < 32) {
                    v = (d == 0) ? 100.0f : 0.36f;
                } else if (include_zero_block && d >= 32 && d < 64) {
                    v = 0.0f; // Force exact all-zero block 1 to test zero-block safety (no NaN/Inf)!
                }
                h_xn[(size_t(t) * hc + c) * n_embd + d] = v;
            }
        }
    }

    const size_t w_rows = size_t(hc) * n_embd;
    std::vector<uint8_t> h_w;
    if (w_type == 14) {
        const int nb256 = hc_lr / 256;
        std::vector<block_q6_K> w(w_rows * nb256);
        for (size_t i = 0; i < w.size(); ++i) {
            write_half(&w[i].d, rand_f(seed, 0.01f, 0.04f));
            for (int s = 0; s < 16; ++s) w[i].scales[s] = int8_t((s & 1) ? -(5 + int(lcg(seed) % 30u)) : (5 + int(lcg(seed) % 30u)));
            for (int j = 0; j < 128; ++j) w[i].ql[j] = uint8_t(lcg(seed) & 0xffu);
            for (int j = 0; j < 64; ++j) w[i].qh[j] = uint8_t(lcg(seed) & 0xffu);
        }
        h_w.resize(w.size() * sizeof(block_q6_K));
        std::memcpy(h_w.data(), w.data(), h_w.size());
    } else {
        std::vector<block_q8_0> w(w_rows * nb_lo);
        for (size_t i = 0; i < w.size(); ++i) {
            write_half(&w[i].d, rand_f(seed, 0.01f, 0.04f));
            for (int j = 0; j < 32; ++j) w[i].qs[j] = int8_t(int(lcg(seed) % 255u) - 127);
        }
        h_w.resize(w.size() * sizeof(block_q8_0));
        std::memcpy(h_w.data(), w.data(), h_w.size());
    }

    constexpr size_t guard = 256;
    constexpr float f_sentinel = -7777.25f;
    constexpr uint8_t b_sentinel = 0xa5u;
    const size_t mix_elems = size_t(rows) * n_embd;
    const size_t xq_blocks = size_t(rows) * nb_out;
    std::vector<float> h_mix(guard + mix_elems + guard, f_sentinel);
    std::vector<uint8_t> h_xq_buf(guard * sizeof(block_q8_1) + xq_blocks * sizeof(block_q8_1) + guard * sizeof(block_q8_1), b_sentinel);

    void *d_w = nullptr, *d_lo_xq = nullptr;
    float *d_xn = nullptr, *d_mix_all = nullptr;
    uint8_t* d_xq_all = nullptr;
    ck(GPU_MALLOC(&d_w, h_w.size()), "malloc w");
    ck(GPU_MALLOC(&d_lo_xq, h_lo_xq.size() * sizeof(block_q8_1)), "malloc lo_xq");
    ck(GPU_MALLOC(&d_xn, h_xn.size() * sizeof(float)), "malloc xn");
    ck(GPU_MALLOC(&d_mix_all, h_mix.size() * sizeof(float)), "malloc mix");
    ck(GPU_MALLOC(&d_xq_all, h_xq_buf.size()), "malloc xq");
    ck(GPU_MEMCPY(d_w, h_w.data(), h_w.size(), GPU_H2D), "h2d w");
    ck(GPU_MEMCPY(d_lo_xq, h_lo_xq.data(), h_lo_xq.size() * sizeof(block_q8_1), GPU_H2D), "h2d lo_xq");
    ck(GPU_MEMCPY(d_xn, h_xn.data(), h_xn.size() * sizeof(float), GPU_H2D), "h2d xn");
    ck(GPU_MEMCPY(d_mix_all, h_mix.data(), h_mix.size() * sizeof(float), GPU_H2D), "h2d mix");
    ck(GPU_MEMCPY(d_xq_all, h_xq_buf.data(), h_xq_buf.size(), GPU_H2D), "h2d xq");

    float* d_mix = d_mix_all + guard;
    void* d_xq = want_xq ? (d_xq_all + guard * sizeof(block_q8_1)) : nullptr;
    const bool ok = herd::grouped_moe::q4_gr_up_nofence(
        w_type, d_w, d_lo_xq, d_xn, d_mix, d_xq, n_embd, hc, hc_lr, rows, stream);
    need(ok, "q4_gr_up_nofence returned false on valid case");
    ck(GPU_STREAM_SYNC(stream), "sync");

    ck(GPU_MEMCPY(h_mix.data(), d_mix_all, h_mix.size() * sizeof(float), GPU_D2H), "d2h mix");
    ck(GPU_MEMCPY(h_xq_buf.data(), d_xq_all, h_xq_buf.size(), GPU_D2H), "d2h xq");

    for (size_t i = 0; i < guard; ++i) {
        need(h_mix[i] == f_sentinel, "mixed front sentinel overwritten");
        need(h_mix[guard + mix_elems + i] == f_sentinel, "mixed back sentinel overwritten");
    }
    for (size_t i = 0; i < guard * sizeof(block_q8_1); ++i) {
        need(h_xq_buf[i] == b_sentinel, "mixed_xq front sentinel overwritten");
        need(h_xq_buf[guard * sizeof(block_q8_1) + xq_blocks * sizeof(block_q8_1) + i] == b_sentinel,
             "mixed_xq back sentinel overwritten");
    }
    if (!want_xq) {
        for (size_t i = 0; i < xq_blocks * sizeof(block_q8_1); ++i)
            need(h_xq_buf[guard * sizeof(block_q8_1) + i] == b_sentinel, "null mixed_xq buffer modified");
    }

    // CPU FP64 reference.
    std::vector<double> ref_mix(mix_elems, 0.0);
    for (int t = 0; t < rows; ++t) {
        const block_q8_1* xrow = h_lo_xq.data() + size_t(t) * nb_lo;
        for (int d = 0; d < n_embd; ++d) {
            double acc = 0.0;
            for (int c = 0; c < hc; ++c) {
                const size_t wrow = size_t(c) * n_embd + d;
                double g = 0.0;
                if (w_type == 14) {
                    const int nb256 = hc_lr / 256;
                    g = dot_q6k_q8_1(reinterpret_cast<const block_q6_K*>(h_w.data()) + wrow * nb256, nb256, xrow);
                } else {
                    g = dot_q8_0_q8_1(reinterpret_cast<const block_q8_0*>(h_w.data()) + wrow * nb_lo, nb_lo, xrow);
                }
                const double sig = 1.0 / (1.0 + std::exp(-g));
                const double xv = h_xn[(size_t(t) * hc + c) * n_embd + d];
                acc += xv * sig;
            }
            ref_mix[size_t(t) * n_embd + d] = acc / double(hc);
        }
    }

    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < mix_elems; ++i) {
        const float got = h_mix[guard + i];
        need(std::isfinite(got), "non-finite mixed output");
        const double d = double(got) - ref_mix[i];
        err2 += d * d;
        ref2 += ref_mix[i] * ref_mix[i];
        max_abs = std::max(max_abs, std::fabs(d));
    }
    const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-30));
    need(rel_l2 <= 1e-4, "mixed rel_l2 exceeded 1e-4");

    double max_ds_y_rel = 0.0;
    if (want_xq) {
        const auto* got_xq = reinterpret_cast<const block_q8_1*>(h_xq_buf.data() + guard * sizeof(block_q8_1));
        for (int t = 0; t < rows; ++t) {
            for (int b = 0; b < nb_out; ++b) {
                const block_q8_1& gb = got_xq[size_t(t) * nb_out + b];
                float gd = 0.0f, gs = 0.0f;
                read_ds(gb, gd, gs);
                need(std::isfinite(gd) && std::isfinite(gs), "non-finite ds in mixed_xq");

                double amax = 0.0, true_sum = 0.0;
                for (int j = 0; j < 32; ++j) {
                    const double v = h_mix[guard + size_t(t) * n_embd + b * 32 + j];
                    amax = std::max(amax, std::fabs(v));
                    true_sum += v;
                }
                if (amax == 0.0) {
                    need(gd == 0.0f && gs == 0.0f, "zero block must have ds={0,0}");
                    for (int j = 0; j < 32; ++j) need(gb.qs[j] == 0, "zero block must have qs==0");
                    continue;
                }
                const float exp_d = f16_to_f32(f32_to_f16(float(amax / 127.0)));
                const float exp_s = f16_to_f32(f32_to_f16(float(true_sum)));
                const double d_rel = std::fabs(double(gd) - exp_d) / std::max(std::fabs(double(exp_d)), 1e-5);
                const double s_abs = std::fabs(double(gs) - exp_s);
                const double s_rel = s_abs / std::max(std::fabs(double(exp_s)), 1e-3);
                max_ds_y_rel = std::max(max_ds_y_rel, s_rel);
                if (d_rel > 2e-2) {
                    std::fprintf(stderr, "FAIL %s t=%d b=%d ds.x mismatch got=%.6f exp=%.6f\n", name, t, b, gd, exp_d);
                    std::exit(1);
                }
                // Tight 1% tolerance on ds.y == sum(y): instantly catches d*sumq bug (~10% error on block 0!).
                if (s_rel > 1e-2 && s_abs > 5e-3) {
                    std::fprintf(stderr, "FAIL %s t=%d b=%d ds.y mismatch (expected sum(y)): got=%.6f exp=%.6f (rel=%.3e)\n",
                                 name, t, b, gs, exp_s, s_rel);
                    std::exit(1);
                }
                // Verify each quantized byte matches within +-1 LSB.
                const double ref_d = amax / 127.0;
                for (int j = 0; j < 32; ++j) {
                    const double v = h_mix[guard + size_t(t) * n_embd + b * 32 + j];
                    const int exp_q = std::max(-127, std::min(127, int(std::round(v / ref_d))));
                    if (std::abs(int(gb.qs[j]) - exp_q) > 1) {
                        std::fprintf(stderr, "FAIL %s t=%d b=%d j=%d qs mismatch got=%d exp=%d\n",
                                     name, t, b, j, int(gb.qs[j]), exp_q);
                        std::exit(1);
                    }
                }
            }
        }
    }

    std::printf("PASS %-30s wt=%2d embd=%4d hc=%d lr=%3d r=%d xq=%d rel_l2=%.2e ds_y_rel=%.2e\n",
                name, w_type, n_embd, hc, hc_lr, rows, want_xq ? 1 : 0, rel_l2, max_ds_y_rel);

    ck(GPU_FREE(d_w), "free w");
    ck(GPU_FREE(d_lo_xq), "free lo_xq");
    ck(GPU_FREE(d_xn), "free xn");
    ck(GPU_FREE(d_mix_all), "free mix");
    ck(GPU_FREE(d_xq_all), "free xq");
}

void test_fail_closed(GPU_STREAM stream) {
    char dummy[256]{};
    float f[64]{};
    need(!herd::grouped_moe::q4_gr_up_nofence(14, nullptr, dummy, f, f, dummy, 2048, 4, 256, 2, stream), "null w_up");
    need(!herd::grouped_moe::q4_gr_up_nofence(14, dummy, nullptr, f, f, dummy, 2048, 4, 256, 2, stream), "null lo_xq");
    need(!herd::grouped_moe::q4_gr_up_nofence(14, dummy, dummy, nullptr, f, dummy, 2048, 4, 256, 2, stream), "null xn");
    need(!herd::grouped_moe::q4_gr_up_nofence(14, dummy, dummy, f, nullptr, dummy, 2048, 4, 256, 2, stream), "null mixed");
    need(!herd::grouped_moe::q4_gr_up_nofence(14, dummy, dummy, f, f, dummy, 2048, 4, 256, 0, stream), "rows=0");
    need(!herd::grouped_moe::q4_gr_up_nofence(14, dummy, dummy, f, f, dummy, 2048, 4, 256, 9, stream), "rows=9");
    need(!herd::grouped_moe::q4_gr_up_nofence(14, dummy, dummy, f, f, dummy, 2048, 0, 256, 2, stream), "hc=0");
    need(!herd::grouped_moe::q4_gr_up_nofence(14, dummy, dummy, f, f, dummy, 2048, 9, 256, 2, stream), "hc=9");
    need(!herd::grouped_moe::q4_gr_up_nofence(14, dummy, dummy, f, f, dummy, 0,    4, 256, 2, stream), "n_embd=0");
    need(!herd::grouped_moe::q4_gr_up_nofence(14, dummy, dummy, f, f, dummy, 36,   4, 256, 2, stream), "n_embd%32!=0");
    need(!herd::grouped_moe::q4_gr_up_nofence(14, dummy, dummy, f, f, dummy, 2048, 4, 0,   2, stream), "hc_lr=0");
    need(!herd::grouped_moe::q4_gr_up_nofence(14, dummy, dummy, f, f, dummy, 2048, 4, 544, 2, stream), "hc_lr>512");
    need(!herd::grouped_moe::q4_gr_up_nofence(14, dummy, dummy, f, f, dummy, 2048, 4, 128, 2, stream), "Q6_K hc_lr%256!=0");
    need(!herd::grouped_moe::q4_gr_up_nofence(8,  dummy, dummy, f, f, dummy, 2048, 4, 48,  2, stream), "Q8_0 hc_lr%32!=0");
    need(!herd::grouped_moe::q4_gr_up_nofence(12, dummy, dummy, f, f, dummy, 2048, 4, 256, 2, stream), "unsupported wt=12");
    need(!herd::grouped_moe::q4_gr_up_nofence(30, dummy, dummy, f, f, dummy, 2048, 4, 256, 2, stream), "unsupported wt=30");
    std::puts("PASS fail-closed invalid parameter checks");
}

void bench_qwen4(GPU_STREAM stream) {
    const int n_embd = 2048, hc = 4, hc_lr = 256;
    for (int rows : {1, 2, 4}) {
        const size_t w_bytes = size_t(hc) * n_embd * (hc_lr / 256) * sizeof(block_q6_K);
        const size_t lo_bytes = size_t(rows) * (hc_lr / 32) * sizeof(block_q8_1);
        const size_t xn_bytes = size_t(rows) * hc * n_embd * sizeof(float);
        const size_t mix_bytes = size_t(rows) * n_embd * sizeof(float);
        const size_t xq_bytes = size_t(rows) * (n_embd / 32) * sizeof(block_q8_1);
        void *d_w = nullptr, *d_lo = nullptr, *d_xq = nullptr;
        float *d_xn = nullptr, *d_mix = nullptr;
        ck(GPU_MALLOC(&d_w, w_bytes), "bw");
        ck(GPU_MALLOC(&d_lo, lo_bytes), "blo");
        ck(GPU_MALLOC(&d_xn, xn_bytes), "bxn");
        ck(GPU_MALLOC(&d_mix, mix_bytes), "bmix");
        ck(GPU_MALLOC(&d_xq, xq_bytes), "bxq");
        ck(GPU_MEMSET(d_w, 0x22, w_bytes), "msw");
        ck(GPU_MEMSET(d_lo, 0x11, lo_bytes), "mslo");
        ck(GPU_MEMSET(d_xn, 0x00, xn_bytes), "msxn");
        for (int i = 0; i < 20; ++i)
            need(herd::grouped_moe::q4_gr_up_nofence(14, d_w, d_lo, d_xn, d_mix, d_xq, n_embd, hc, hc_lr, rows, stream), "warm");
        ck(GPU_STREAM_SYNC(stream), "warm sync");
        GPU_EVENT e0, e1;
        ck(GPU_EVENT_CREATE(&e0), "e0");
        ck(GPU_EVENT_CREATE(&e1), "e1");
        constexpr int iters = 200;
        ck(GPU_EVENT_RECORD(e0, stream), "r0");
        for (int i = 0; i < iters; ++i)
            need(herd::grouped_moe::q4_gr_up_nofence(14, d_w, d_lo, d_xn, d_mix, d_xq, n_embd, hc, hc_lr, rows, stream), "iter");
        ck(GPU_EVENT_RECORD(e1, stream), "r1");
        ck(GPU_EVENT_SYNC(e1), "s1");
        float ms = 0.0f;
        ck(GPU_EVENT_ELAPSED(&ms, e0, e1), "el");
        const double us = double(ms) * 1000.0 / iters;
        const double gbps = double(w_bytes + lo_bytes + xn_bytes + mix_bytes + xq_bytes) / (us * 1e3);
        std::printf("BENCH q4_gr_up_q6k_nofence [2048x4x256] rows=%d : %6.1f us (%.1f GB/s)\n", rows, us, gbps);
        ck(GPU_EVENT_DESTROY(e0), "d0");
        ck(GPU_EVENT_DESTROY(e1), "d1");
        ck(GPU_FREE(d_w), "fw");
        ck(GPU_FREE(d_lo), "flo");
        ck(GPU_FREE(d_xn), "fxn");
        ck(GPU_FREE(d_mix), "fmix");
        ck(GPU_FREE(d_xq), "fxq");
    }
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    GPU_STREAM stream;
    ck(GPU_STREAM_CREATE(&stream), "stream");

    uint32_t seed = 0xcafebabeu;
    test_fail_closed(stream);

    // Non-power-of-2 rows + real Qwen4 shape + high-pressure hc=8/hc_lr=512 + zero-block + null xq.
    run_case("Q6_K r1 qwen4+zero+xq", 14, 2048, 4, 256, 1, true,  true,  stream, seed);
    run_case("Q6_K r2 qwen4+zero+xq", 14, 2048, 4, 256, 2, true,  true,  stream, seed);
    run_case("Q6_K r3 non-pow2+xq",   14, 128,  4, 256, 3, true,  true,  stream, seed);
    run_case("Q6_K r5 non-pow2+xq",   14, 96,   4, 256, 5, true,  true,  stream, seed);
    run_case("Q6_K r7 non-pow2 noxq", 14, 64,   1, 256, 7, false, true,  stream, seed);
    run_case("Q6_K r8 max-hc8-lr512", 14, 128,  8, 512, 8, true,  true,  stream, seed);

    run_case("Q8_0 r1 small+xq",      8,  96,   3, 64,  1, true,  true,  stream, seed);
    run_case("Q8_0 r2 qwen4+xq",      8,  2048, 4, 256, 2, true,  true,  stream, seed);
    run_case("Q8_0 r5 non-pow2 noxq", 8,  64,   4, 128, 5, false, true,  stream, seed);
    run_case("Q8_0 r8 max-hc8-lr512", 8,  128,  8, 512, 8, true,  true,  stream, seed);

    if (do_bench) bench_qwen4(stream);

    ck(GPU_STREAM_DESTROY(stream), "destroy");
    std::puts("ALL Q4_GR_NOFENCE CONTRACT TESTS PASSED");
    return 0;
}
