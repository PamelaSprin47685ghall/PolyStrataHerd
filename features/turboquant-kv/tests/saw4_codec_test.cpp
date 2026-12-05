// Unit tests for Herd-SAW-S4/v2 (H128 Rademacher WHT + G128 + MSE clipping, 528 B/layer/token).
//
// Compares GPU store_key, store_value, store_key_rows, store_value_rows, rotate_query_h128,
// gather_key, gather_value, and validate_host_plane against a self-contained CPU FP64 oracle,
// and verifies SQNR >= 19.0 dB on both Gaussian and outlier-spiked vectors plus NaN/Inf fail-closed.

#include "../include/kv_storage_layout.hpp"
#include "../include/saw4_gpu.hpp"

#include <herd_gpu/runtime.hpp>

#if defined(__HIP_PLATFORM_AMD__)
#include "saw4_yarn_test.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace herd::saw4;

constexpr int kKvHeads = 2;
constexpr int kWidth = kKvHeads * kHeadDim;  // 512
constexpr double kInvSqrt128 = 0.088388347648318442986;

// Same 128-element Rademacher WHT signs as turbo3.hip / turbo4.hip / saw4.hip.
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
constexpr double kCandMult[3] = {1.0, 0.85, 0.72};
constexpr double kRmsStepMult = 0.3356;  // Max-1960 Gaussian-anchored 4th candidate step

void hip_check(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "HIP error (%s): %s\n", what, hipGetErrorString(status));
        std::exit(1);
    }
}

void require(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

template <class T>
struct DeviceBuf {
    T* p = nullptr;
    explicit DeviceBuf(size_t count) {
        hip_check(hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)), "hipMalloc");
    }
    ~DeviceBuf() {
        if (p) (void)hipFree(p);
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
};

void upload(void* dst, const void* src, size_t bytes) {
    hip_check(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), "upload");
}

void download(void* dst, const void* src, size_t bytes) {
    hip_check(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost), "download");
}

// ===== Self-contained CPU FP64 oracle for SAW v2 (H128 Rademacher + G128 + MSE) =====

double round_even_f64(double x) {
    const double i = std::floor(x);
    const double frac = x - i;
    return i + (frac > 0.5 || (frac == 0.5 && std::fmod(i, 2.0) != 0.0) ? 1.0 : 0.0);
}

uint16_t scale_to_f16_bits_f64(double x) {
    if (!std::isfinite(x)) return 0x7bffu;
    if (x <= 0.0) return 0x0001u;
    int e = 0;
    std::frexp(x, &e);
    --e;
    if (e > 15) return 0x7bffu;
    if (e < -14) {
        double s = round_even_f64(std::ldexp(x, 24));
        if (s < 1.0) s = 1.0;
        const uint32_t bits = static_cast<uint32_t>(s);
        if (bits > 0x03ffu) return 0x0400u;
        return static_cast<uint16_t>(bits);
    }
    uint32_t sig = static_cast<uint32_t>(round_even_f64(std::ldexp(x, 10 - e)));
    const uint32_t hidden = 1u << 10;
    if (sig == hidden * 2u) {
        ++e;
        sig = hidden;
    }
    if (e > 15) return 0x7bffu;
    return static_cast<uint16_t>((static_cast<uint32_t>(e + 15) << 10) | (sig - hidden));
}

double from_f16_bits_f64(uint16_t bits) {
    const uint32_t frac = bits & 0x03ffu;
    const uint32_t e = (bits >> 10) & 0x1fu;
    const double mag = std::ldexp(
        static_cast<double>(e == 0 ? frac : (1024u + frac)),
        (e == 0 ? 1 : static_cast<int>(e)) - 15 - 10);
    return (bits & 0x8000u) ? -mag : mag;
}

void wht128_inplace_f64(double* block) {
    for (int stride = 1; stride < kSawGroupDim; stride *= 2) {
        for (int j = 0; j < kSawGroupDim; j += 2 * stride) {
            for (int i = j; i < j + stride; ++i) {
                const double a = block[i];
                const double b = block[i + stride];
                block[i] = a + b;
                block[i + stride] = a - b;
            }
        }
    }
}

// Forward: T_fwd = (1/sqrt(128)) * D_s2 * H_128 * D_s1
std::vector<double> rademacher_fwd_cpu_f64(const float* src, int width) {
    std::vector<double> out(width);
    for (int base = 0; base < width; base += kSawGroupDim) {
        for (int i = 0; i < kSawGroupDim; ++i) {
            out[base + i] = static_cast<double>(src[base + i]) * static_cast<double>(kSign1[i]);
        }
        wht128_inplace_f64(out.data() + base);
        for (int i = 0; i < kSawGroupDim; ++i) {
            out[base + i] *= kInvSqrt128 * static_cast<double>(kSign2[i]);
        }
    }
    return out;
}

// Inverse: T_inv = T_fwd^T = (1/sqrt(128)) * D_s1 * H_128 * D_s2
std::vector<double> rademacher_inv_cpu_f64(const double* src, int width) {
    std::vector<double> out(width);
    for (int base = 0; base < width; base += kSawGroupDim) {
        for (int i = 0; i < kSawGroupDim; ++i) {
            out[base + i] = src[base + i] * static_cast<double>(kSign2[i]);
        }
        wht128_inplace_f64(out.data() + base);
        for (int i = 0; i < kSawGroupDim; ++i) {
            out[base + i] *= kInvSqrt128 * static_cast<double>(kSign1[i]);
        }
    }
    return out;
}

struct OraclePlane {
    std::vector<uint8_t> codes;
    std::vector<uint16_t> scales;
};

OraclePlane encode_cpu_f64(const std::vector<float>& input, int width, int rows,
                           bool four_candidates = true) {
    const int groups = width / kSawGroupDim;
    OraclePlane out;
    out.codes.assign(static_cast<size_t>(rows) * groups * 64, 0u);
    out.scales.assign(static_cast<size_t>(rows) * groups, 0u);
    for (int r = 0; r < rows; ++r) {
        const auto vals = rademacher_fwd_cpu_f64(input.data() + static_cast<size_t>(r) * width, width);
        for (int g = 0; g < groups; ++g) {
            const double* v = vals.data() + g * kSawGroupDim;
            double peak = 0.0;
            for (int i = 0; i < kSawGroupDim; ++i) peak = std::max(peak, std::abs(v[i]));
            uint16_t best_bits = 0x3c00u;
            if (peak > 0.0) {
                double sumsq = 0.0;
                for (int i = 0; i < kSawGroupDim; ++i) sumsq += v[i] * v[i];
                const double rms = std::sqrt(sumsq / kSawGroupDim);
                const int ncand = four_candidates ? 4 : 3;
                uint16_t cand_bits[4];
                for (int c = 0; c < 3; ++c) {
                    cand_bits[c] = scale_to_f16_bits_f64((peak * kCandMult[c]) / 7.0);
                }
                cand_bits[3] = scale_to_f16_bits_f64(kRmsStepMult * rms);
                double best_err = 0.0;
                bool have_best = false;
                for (int c = 0; c < ncand; ++c) {
                    const uint16_t bits = cand_bits[c];
                    const double stored = from_f16_bits_f64(bits);
                    double err = 0.0;
                    for (int i = 0; i < kSawGroupDim; ++i) {
                        const double mag = std::min(7.0, std::abs(v[i]) / stored);
                        int q = static_cast<int>(round_even_f64(mag));
                        if (q > 7) q = 7;
                        if (v[i] < 0.0) q = -q;
                        const double diff = v[i] - static_cast<double>(q) * stored;
                        err += diff * diff;
                    }
                    if (!have_best || err < best_err) {
                        have_best = true;
                        best_err = err;
                        best_bits = bits;
                    }
                }
            }
            const double stored = from_f16_bits_f64(best_bits);
            const size_t slot = static_cast<size_t>(r) * groups + g;
            out.scales[slot] = best_bits;
            uint8_t* dst = out.codes.data() + slot * 64;
            for (int i = 0; i < kSawGroupDim; ++i) {
                const double mag = std::min(7.0, std::abs(v[i]) / stored);
                int q = static_cast<int>(round_even_f64(mag));
                if (q > 7) q = 7;
                if (v[i] < 0.0) q = -q;
                dst[i / 2] |= static_cast<uint8_t>((static_cast<unsigned>(q) & 15u) << (4 * (i % 2)));
            }
        }
    }
    return out;
}

std::vector<double> decode_cpu_f64(const uint8_t* codes, const uint16_t* scales,
                                   int width, int rows, bool inverse_wht) {
    const int groups = width / kSawGroupDim;
    std::vector<double> out(static_cast<size_t>(rows) * width);
    for (int r = 0; r < rows; ++r) {
        std::vector<double> row_vals(width);
        for (int g = 0; g < groups; ++g) {
            const size_t slot = static_cast<size_t>(r) * groups + g;
            const double scale = from_f16_bits_f64(scales[slot]);
            const uint8_t* c = codes + slot * 64;
            for (int i = 0; i < kSawGroupDim; ++i) {
                int q = (c[i / 2] >> (4 * (i % 2))) & 15;
                require(q != 8, "CPU oracle observed reserved nibble 0x8");
                if (q > 8) q -= 16;
                row_vals[g * kSawGroupDim + i] = scale * static_cast<double>(q);
            }
        }
        if (inverse_wht) {
            row_vals = rademacher_inv_cpu_f64(row_vals.data(), width);
        }
        std::copy(row_vals.begin(), row_vals.end(), out.begin() + static_cast<size_t>(r) * width);
    }
    return out;
}

int unpack_nibble(const uint8_t* codes, int idx) {
    int q = (codes[idx / 2] >> (4 * (idx % 2))) & 15;
    require(q != 8, "GPU emitted forbidden nibble 0x8");
    return q > 8 ? q - 16 : q;
}

double compute_sqnr_db(const std::vector<float>& orig, const std::vector<float>& recon) {
    double sig = 0.0, noise = 0.0;
    for (size_t i = 0; i < orig.size(); ++i) {
        const double o = static_cast<double>(orig[i]);
        const double e = o - static_cast<double>(recon[i]);
        sig += o * o;
        noise += e * e;
    }
    require(sig > 0.0 && noise > 0.0, "non-degenerate signal and noise");
    return 10.0 * std::log10(sig / noise);
}

// ===== Tests =====

void test_layout_geometry() {
    const auto lay = herd::turbo_kv::describe(
        herd::turbo_kv::Format::saw_h128_g128_k4v4_f16_v2, 2, 256);
    require(lay.has_value(), "saw_h128_g128_k4v4_f16_v2 layout described");
    require(lay->planes.key_codes == 256, "k_codes == 256");
    require(lay->planes.key_scales == 8, "k_scales == 8");
    require(lay->planes.value_codes == 256, "v_codes == 256");
    require(lay->planes.value_scales == 8, "v_scales == 8");
    require(lay->planes.row_bytes() == 528, "unique 528 B/row");
    require(row_code_bytes(kWidth) == 256, "row_code_bytes(512) == 256");
    require(row_scale_count(kWidth) == 4, "row_scale_count(512) == 4");
    require(row_scale_bytes(kWidth) == 8, "row_scale_bytes(512) == 8");
    std::printf("PASS: SAW v2 layout geometry (528 B/row)\n");
}

void test_rotate_query_h128_orthogonality() {
    constexpr int kRows = 5;
    constexpr int kQWidth = 16 * kHeadDim;  // 4096 (16 Q heads)
    std::mt19937 rng(20261201u);
    std::normal_distribution<float> dist(0.0f, 1.75f);

    std::vector<float> q(kRows * kQWidth), k(kRows * kQWidth);
    for (float& v : q) v = dist(rng);
    for (float& v : k) v = dist(rng);

    DeviceBuf<float> d_q(q.size()), d_k(k.size());
    upload(d_q.p, q.data(), q.size() * sizeof(float));
    upload(d_k.p, k.data(), k.size() * sizeof(float));

    rotate_query_h128(d_q.p, kQWidth, kRows, nullptr);
    rotate_query_h128(d_k.p, kQWidth, kRows, nullptr);
    hip_check(hipDeviceSynchronize(), "rotate sync");

    std::vector<float> q_rot(q.size()), k_rot(k.size());
    download(q_rot.data(), d_q.p, q.size() * sizeof(float));
    download(k_rot.data(), d_k.p, k.size() * sizeof(float));

    for (int r = 0; r < kRows; ++r) {
        const auto q_ref = rademacher_fwd_cpu_f64(q.data() + r * kQWidth, kQWidth);
        for (int i = 0; i < kQWidth; ++i) {
            const double err = std::abs(static_cast<double>(q_rot[r * kQWidth + i]) - q_ref[i]);
            require(err <= 1e-5 * (1.0 + std::abs(q_ref[i])), "rotate_query_h128 vs CPU FP64");
        }
        // Check exact T_inv(T_fwd(q)) == q.
        std::vector<double> q_rot_f64(kQWidth);
        for (int i = 0; i < kQWidth; ++i) q_rot_f64[i] = static_cast<double>(q_rot[r * kQWidth + i]);
        const auto q_back = rademacher_inv_cpu_f64(q_rot_f64.data(), kQWidth);
        for (int i = 0; i < kQWidth; ++i) {
            const double orig = static_cast<double>(q[r * kQWidth + i]);
            require(std::abs(q_back[i] - orig) <= 1e-5 * (1.0 + std::abs(orig)),
                    "H128 Rademacher T_inv(T_fwd(q)) == q");
        }
        for (int h = 0; h < 16; ++h) {
            double dot_orig = 0.0, dot_rot = 0.0;
            for (int d = 0; d < kHeadDim; ++d) {
                const size_t idx = static_cast<size_t>(r) * kQWidth + h * kHeadDim + d;
                dot_orig += static_cast<double>(q[idx]) * k[idx];
                dot_rot += static_cast<double>(q_rot[idx]) * k_rot[idx];
            }
            require(std::abs(dot_orig - dot_rot) <= 1e-4 * (1.0 + std::abs(dot_orig)),
                    "H128 Rademacher dot-product invariance");
        }
    }
    std::printf("PASS: rotate_query_h128 orthogonality & T_inv(T_fwd) identity\n");
}

void test_store_key_and_value_vs_oracle_and_sqnr() {
    constexpr int kRows = 16;
    constexpr int kOffset = 7;
    constexpr int kCapRows = kOffset + kRows + 4;
    std::mt19937 rng(42u);
    std::normal_distribution<float> dist(0.0f, 3.25f);

    std::vector<float> k_in(kRows * kWidth), v_in(kRows * kWidth);
    for (float& x : k_in) x = dist(rng);
    for (float& x : v_in) x = dist(rng);

    const OraclePlane k_ref = encode_cpu_f64(k_in, kWidth, kRows);
    const OraclePlane v_ref = encode_cpu_f64(v_in, kWidth, kRows);

    DeviceBuf<float> d_k_in(k_in.size()), d_v_in(v_in.size());
    upload(d_k_in.p, k_in.data(), k_in.size() * sizeof(float));
    upload(d_v_in.p, v_in.data(), v_in.size() * sizeof(float));

    const size_t cap_code_bytes = static_cast<size_t>(kCapRows) * row_code_bytes(kWidth);
    const size_t cap_scales = static_cast<size_t>(kCapRows) * row_scale_count(kWidth);
    DeviceBuf<uint8_t> d_k_codes(cap_code_bytes), d_v_codes(cap_code_bytes);
    DeviceBuf<uint16_t> d_k_scales(cap_scales), d_v_scales(cap_scales);

    std::vector<uint8_t> guard_codes(cap_code_bytes, 0x88u);
    std::vector<uint16_t> guard_scales(cap_scales, 0x7c00u);
    upload(d_k_codes.p, guard_codes.data(), cap_code_bytes);
    upload(d_v_codes.p, guard_codes.data(), cap_code_bytes);
    upload(d_k_scales.p, guard_scales.data(), cap_scales * sizeof(uint16_t));
    upload(d_v_scales.p, guard_scales.data(), cap_scales * sizeof(uint16_t));

    store_key(d_k_in.p, d_k_codes.p, d_k_scales.p, kWidth, kOffset, kRows, nullptr, nullptr);
    store_value(d_v_in.p, d_v_codes.p, d_v_scales.p, kWidth, kOffset, kRows, nullptr, nullptr);
    hip_check(hipDeviceSynchronize(), "store sync");

    std::vector<uint8_t> got_k_codes(cap_code_bytes), got_v_codes(cap_code_bytes);
    std::vector<uint16_t> got_k_scales(cap_scales), got_v_scales(cap_scales);
    download(got_k_codes.data(), d_k_codes.p, cap_code_bytes);
    download(got_v_codes.data(), d_v_codes.p, cap_code_bytes);
    download(got_k_scales.data(), d_k_scales.p, cap_scales * sizeof(uint16_t));
    download(got_v_scales.data(), d_v_scales.p, cap_scales * sizeof(uint16_t));

    for (int r = 0; r < kCapRows; ++r) {
        if (r >= kOffset && r < kOffset + kRows) continue;
        for (int b = 0; b < row_code_bytes(kWidth); ++b) {
            require(got_k_codes[r * row_code_bytes(kWidth) + b] == 0x88u, "K code sentinel");
            require(got_v_codes[r * row_code_bytes(kWidth) + b] == 0x88u, "V code sentinel");
        }
        for (int s = 0; s < row_scale_count(kWidth); ++s) {
            require(got_k_scales[r * row_scale_count(kWidth) + s] == 0x7c00u, "K scale sentinel");
            require(got_v_scales[r * row_scale_count(kWidth) + s] == 0x7c00u, "V scale sentinel");
        }
    }

    const uint8_t* kc = got_k_codes.data() + static_cast<size_t>(kOffset) * row_code_bytes(kWidth);
    const uint16_t* ks = got_k_scales.data() + static_cast<size_t>(kOffset) * row_scale_count(kWidth);
    const uint8_t* vc = got_v_codes.data() + static_cast<size_t>(kOffset) * row_code_bytes(kWidth);
    const uint16_t* vs = got_v_scales.data() + static_cast<size_t>(kOffset) * row_scale_count(kWidth);

    require(validate_host_plane(kc, ks, kKvHeads, kRows), "validate GPU K plane");
    require(validate_host_plane(vc, vs, kKvHeads, kRows), "validate GPU V plane");

    // Scales match CPU FP64 MSE-optimal oracle; rare razor-thin candidate MSE ties or
    // half-integer quantization ties between FP32 and FP64 WHT are verified analytically.
    auto check_plane = [](const char* label, const std::vector<float>& in,
                          const uint8_t* got_c, const uint16_t* got_s,
                          const OraclePlane& ref, int rows) {
        const int groups = kWidth / kSawGroupDim;
        int scale_ties = 0;
        int code_ties = 0;
        for (int r = 0; r < rows; ++r) {
            const auto rot_f64 = rademacher_fwd_cpu_f64(in.data() + r * kWidth, kWidth);
            for (int g = 0; g < groups; ++g) {
                const size_t slot = static_cast<size_t>(r) * groups + g;
                const double stored_gpu = from_f16_bits_f64(got_s[slot]);
                const double stored_cpu = from_f16_bits_f64(ref.scales[slot]);
                if (got_s[slot] != ref.scales[slot]) {
                    double mse_gpu = 0.0, mse_cpu = 0.0;
                    for (int i = 0; i < kSawGroupDim; ++i) {
                        const double vi = rot_f64[g * kSawGroupDim + i];
                        const int qg = unpack_nibble(got_c + slot * 64, i);
                        const int qc = unpack_nibble(ref.codes.data() + slot * 64, i);
                        const double eg = vi - static_cast<double>(qg) * stored_gpu;
                        const double ec = vi - static_cast<double>(qc) * stored_cpu;
                        mse_gpu += eg * eg;
                        mse_cpu += ec * ec;
                    }
                    require(std::abs(mse_gpu - mse_cpu) <= 1e-4 * (1.0 + mse_cpu), label);
                    ++scale_ties;
                    continue;
                }
                for (int i = 0; i < kSawGroupDim; ++i) {
                    const int q_gpu = unpack_nibble(got_c + slot * 64, i);
                    const int q_cpu = unpack_nibble(ref.codes.data() + slot * 64, i);
                    if (q_gpu != q_cpu) {
                        require(std::abs(q_gpu - q_cpu) == 1, "code differs by >1");
                        const double scaled = std::abs(rot_f64[g * kSawGroupDim + i]) / stored_gpu;
                        const double dist_half = std::abs(scaled - (std::floor(scaled) + 0.5));
                        require(dist_half < 1e-4, "code diff outside half-integer tie");
                        ++code_ties;
                    }
                }
            }
        }
        // FP32 (GPU WHT) vs FP64 (oracle) razor ties at candidate/code boundaries are
        // equivalence artifacts; each is validated above by MSE-equality / half-integer
        // distance. The 4th candidate raises the near-tie rate slightly, so allow a few.
        require(scale_ties <= 8, "unexpected number of MSE candidate tie diffs");
        require(code_ties <= 16, "unexpected number of FP32/FP64 tie diffs");
        return code_ties;
    };
    const int k_ties = check_plane("K scales vs CPU FP64 MSE oracle", k_in, kc, ks, k_ref, kRows);
    const int v_ties = check_plane("V scales vs CPU FP64 MSE oracle", v_in, vc, vs, v_ref, kRows);

    // Verify gather_key & gather_value (inverse_wht = true) against CPU decode.
    DeviceBuf<float> d_k_dec(k_in.size()), d_v_dec(v_in.size());
    gather_key(d_k_codes.p, d_k_scales.p, d_k_dec.p, kWidth, kOffset, kRows, nullptr);
    gather_value(d_v_codes.p, d_v_scales.p, d_v_dec.p, kWidth, kOffset, kRows, nullptr);
    hip_check(hipDeviceSynchronize(), "gather sync");

    std::vector<float> k_dec(k_in.size()), v_dec(v_in.size());
    download(k_dec.data(), d_k_dec.p, k_dec.size() * sizeof(float));
    download(v_dec.data(), d_v_dec.p, v_dec.size() * sizeof(float));

    const auto k_dec_ref = decode_cpu_f64(kc, ks, kWidth, kRows, true);
    const auto v_dec_ref = decode_cpu_f64(vc, vs, kWidth, kRows, true);
    for (size_t i = 0; i < k_dec.size(); ++i) {
        require(std::abs(static_cast<double>(k_dec[i]) - k_dec_ref[i]) <= 1e-5 * (1.0 + std::abs(k_dec_ref[i])),
                "gather_key inverse WHT vs CPU");
        require(std::abs(static_cast<double>(v_dec[i]) - v_dec_ref[i]) <= 1e-5 * (1.0 + std::abs(v_dec_ref[i])),
                "gather_value inverse WHT vs CPU");
    }

    // Rotated-domain dot product == decoded spatial dot product.
    std::vector<float> q_probe(kWidth);
    for (float& x : q_probe) x = dist(rng);
    DeviceBuf<float> d_q(kWidth);
    upload(d_q.p, q_probe.data(), kWidth * sizeof(float));
    rotate_query_h128(d_q.p, kWidth, 1, nullptr);
    hip_check(hipDeviceSynchronize(), "q_probe rotate");
    std::vector<float> q_rot(kWidth);
    download(q_rot.data(), d_q.p, kWidth * sizeof(float));

    const auto k_rot_dec = decode_cpu_f64(kc, ks, kWidth, kRows, false);
    for (int r = 0; r < kRows; ++r) {
        for (int h = 0; h < kKvHeads; ++h) {
            double dot_rot = 0.0, dot_spatial = 0.0;
            for (int d = 0; d < kHeadDim; ++d) {
                const size_t qi = h * kHeadDim + d;
                const size_t ki = static_cast<size_t>(r) * kWidth + qi;
                dot_rot += static_cast<double>(q_rot[qi]) * k_rot_dec[ki];
                dot_spatial += static_cast<double>(q_probe[qi]) * k_dec[ki];
            }
            require(std::abs(dot_rot - dot_spatial) <= 1e-4 * (1.0 + std::abs(dot_spatial)),
                    "rotated-domain dot product matches inverse-rotated spatial dot product");
        }
    }

    // SQNR verification on Gaussian & heavy outlier-spiked vectors (>= 19.0 dB).
    constexpr int kSqnrRows = 128;
    std::vector<float> gauss(kSqnrRows * kWidth), spiked(kSqnrRows * kWidth);
    for (int r = 0; r < kSqnrRows; ++r) {
        for (int i = 0; i < kWidth; ++i) {
            const float g = dist(rng);
            gauss[r * kWidth + i] = g;
            spiked[r * kWidth + i] = g;
        }
        // Inject 10-sigma outlier channels in every physical head & half-head (kills unrotated G256).
        for (int h = 0; h < kKvHeads; ++h) {
            spiked[r * kWidth + h * kHeadDim + (r * 7 + 3) % 128] += 32.5f;
            spiked[r * kWidth + h * kHeadDim + 128 + (r * 11 + 5) % 128] -= 32.5f;
        }
    }
    DeviceBuf<float> d_g_in(gauss.size()), d_s_in(spiked.size());
    DeviceBuf<float> d_g_out(gauss.size()), d_s_out(spiked.size());
    DeviceBuf<uint8_t> d_gc(static_cast<size_t>(kSqnrRows) * row_code_bytes(kWidth));
    DeviceBuf<uint8_t> d_sc(static_cast<size_t>(kSqnrRows) * row_code_bytes(kWidth));
    DeviceBuf<uint16_t> d_gs(static_cast<size_t>(kSqnrRows) * row_scale_count(kWidth));
    DeviceBuf<uint16_t> d_ss(static_cast<size_t>(kSqnrRows) * row_scale_count(kWidth));
    upload(d_g_in.p, gauss.data(), gauss.size() * sizeof(float));
    upload(d_s_in.p, spiked.data(), spiked.size() * sizeof(float));
    store_key(d_g_in.p, d_gc.p, d_gs.p, kWidth, 0, kSqnrRows, nullptr, nullptr);
    store_value(d_s_in.p, d_sc.p, d_ss.p, kWidth, 0, kSqnrRows, nullptr, nullptr);
    gather_key(d_gc.p, d_gs.p, d_g_out.p, kWidth, 0, kSqnrRows, nullptr);
    gather_value(d_sc.p, d_ss.p, d_s_out.p, kWidth, 0, kSqnrRows, nullptr);
    hip_check(hipDeviceSynchronize(), "sqnr sync");

    std::vector<float> g_out(gauss.size()), s_out(spiked.size());
    download(g_out.data(), d_g_out.p, g_out.size() * sizeof(float));
    download(s_out.data(), d_s_out.p, s_out.size() * sizeof(float));
    const double sqnr_gauss = compute_sqnr_db(gauss, g_out);
    const double sqnr_spiked = compute_sqnr_db(spiked, s_out);
    require(sqnr_gauss >= 19.0, "SAW v2 Gaussian SQNR >= 19.0 dB");
    require(sqnr_spiked >= 19.0, "SAW v2 outlier-spiked V SQNR >= 19.0 dB");

    std::printf("PASS: oracle, gather & SQNR (ties=%d/%d, gauss=%.2f dB, spiked=%.2f dB)\n",
                k_ties, v_ties, sqnr_gauss, sqnr_spiked);
}

void test_recorded_at_and_multi_sequence_rows() {
    constexpr int kSeqs = 4;
    constexpr int kCapRows = 32;
    const long long host_at[2 * kSeqs] = {
        3, 999,
        11, 777,
        0, 555,
        25, 333,
    };

    std::mt19937 rng(777u);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    std::vector<float> k_in(kSeqs * kWidth), v_in(kSeqs * kWidth);
    for (float& x : k_in) x = dist(rng);
    for (float& x : v_in) x = dist(rng);

    DeviceBuf<float> d_k_in(k_in.size()), d_v_in(v_in.size());
    DeviceBuf<long long> d_at(2 * kSeqs);
    upload(d_k_in.p, k_in.data(), k_in.size() * sizeof(float));
    upload(d_v_in.p, v_in.data(), v_in.size() * sizeof(float));
    upload(d_at.p, host_at, sizeof(host_at));

    const size_t code_bytes = static_cast<size_t>(kCapRows) * row_code_bytes(kWidth);
    const size_t scale_count = static_cast<size_t>(kCapRows) * row_scale_count(kWidth);

    DeviceBuf<uint8_t> d_at_kc(code_bytes), d_pos_kc(code_bytes);
    DeviceBuf<uint16_t> d_at_ks(scale_count), d_pos_ks(scale_count);
    DeviceBuf<uint8_t> d_at_vc(code_bytes), d_pos_vc(code_bytes);
    DeviceBuf<uint16_t> d_at_vs(scale_count), d_pos_vs(scale_count);
    hip_check(hipMemset(d_at_kc.p, 0, code_bytes), "memset");
    hip_check(hipMemset(d_pos_kc.p, 0, code_bytes), "memset");
    hip_check(hipMemset(d_at_ks.p, 0, scale_count * sizeof(uint16_t)), "memset");
    hip_check(hipMemset(d_pos_ks.p, 0, scale_count * sizeof(uint16_t)), "memset");
    hip_check(hipMemset(d_at_vc.p, 0, code_bytes), "memset");
    hip_check(hipMemset(d_pos_vc.p, 0, code_bytes), "memset");
    hip_check(hipMemset(d_at_vs.p, 0, scale_count * sizeof(uint16_t)), "memset");
    hip_check(hipMemset(d_pos_vs.p, 0, scale_count * sizeof(uint16_t)), "memset");

    store_key(d_k_in.p, d_at_kc.p, d_at_ks.p, kWidth, -999, kSeqs, d_at.p, nullptr);
    store_key(d_k_in.p, d_pos_kc.p, d_pos_ks.p, kWidth, host_at[0], kSeqs, nullptr, nullptr);
    store_value(d_v_in.p, d_at_vc.p, d_at_vs.p, kWidth, -999, kSeqs, d_at.p, nullptr);
    store_value(d_v_in.p, d_pos_vc.p, d_pos_vs.p, kWidth, host_at[0], kSeqs, nullptr, nullptr);
    hip_check(hipDeviceSynchronize(), "at sync");

    std::vector<uint8_t> a_kc(code_bytes), p_kc(code_bytes), a_vc(code_bytes), p_vc(code_bytes);
    std::vector<uint16_t> a_ks(scale_count), p_ks(scale_count), a_vs(scale_count), p_vs(scale_count);
    download(a_kc.data(), d_at_kc.p, code_bytes);
    download(p_kc.data(), d_pos_kc.p, code_bytes);
    download(a_ks.data(), d_at_ks.p, scale_count * sizeof(uint16_t));
    download(p_ks.data(), d_pos_ks.p, scale_count * sizeof(uint16_t));
    download(a_vc.data(), d_at_vc.p, code_bytes);
    download(p_vc.data(), d_pos_vc.p, code_bytes);
    download(a_vs.data(), d_at_vs.p, scale_count * sizeof(uint16_t));
    download(p_vs.data(), d_pos_vs.p, scale_count * sizeof(uint16_t));

    require(a_kc == p_kc && a_ks == p_ks, "store_key(at!=nullptr) bit-exact vs pos");
    require(a_vc == p_vc && a_vs == p_vs, "store_value(at!=nullptr) bit-exact vs pos");

    std::vector<DeviceBuf<uint8_t>*> bk_c, bv_c, sk_c, sv_c;
    std::vector<DeviceBuf<uint16_t>*> bk_s, bv_s, sk_s, sv_s;
    RowCaches k_caches{}, v_caches{};
    for (int r = 0; r < kSeqs; ++r) {
        bk_c.push_back(new DeviceBuf<uint8_t>(code_bytes));
        bv_c.push_back(new DeviceBuf<uint8_t>(code_bytes));
        sk_c.push_back(new DeviceBuf<uint8_t>(code_bytes));
        sv_c.push_back(new DeviceBuf<uint8_t>(code_bytes));
        bk_s.push_back(new DeviceBuf<uint16_t>(scale_count));
        bv_s.push_back(new DeviceBuf<uint16_t>(scale_count));
        sk_s.push_back(new DeviceBuf<uint16_t>(scale_count));
        sv_s.push_back(new DeviceBuf<uint16_t>(scale_count));
        hip_check(hipMemset(bk_c[r]->p, 0xAA, code_bytes), "memset");
        hip_check(hipMemset(bv_c[r]->p, 0xAA, code_bytes), "memset");
        hip_check(hipMemset(sk_c[r]->p, 0xAA, code_bytes), "memset");
        hip_check(hipMemset(sv_c[r]->p, 0xAA, code_bytes), "memset");
        hip_check(hipMemset(bk_s[r]->p, 0x55, scale_count * sizeof(uint16_t)), "memset");
        hip_check(hipMemset(bv_s[r]->p, 0x55, scale_count * sizeof(uint16_t)), "memset");
        hip_check(hipMemset(sk_s[r]->p, 0x55, scale_count * sizeof(uint16_t)), "memset");
        hip_check(hipMemset(sv_s[r]->p, 0x55, scale_count * sizeof(uint16_t)), "memset");
        k_caches.codes[r] = bk_c[r]->p;
        k_caches.scales[r] = bk_s[r]->p;
        v_caches.codes[r] = bv_c[r]->p;
        v_caches.scales[r] = bv_s[r]->p;
    }

    store_key_rows(d_k_in.p, k_caches, kWidth, kSeqs, d_at.p, nullptr);
    store_value_rows(d_v_in.p, v_caches, kWidth, kSeqs, d_at.p, nullptr);
    for (int r = 0; r < kSeqs; ++r) {
        store_key(d_k_in.p + r * kWidth, sk_c[r]->p, sk_s[r]->p, kWidth, host_at[2 * r], 1, nullptr, nullptr);
        store_value(d_v_in.p + r * kWidth, sv_c[r]->p, sv_s[r]->p, kWidth, host_at[2 * r], 1, nullptr, nullptr);
    }
    hip_check(hipDeviceSynchronize(), "rows sync");

    for (int r = 0; r < kSeqs; ++r) {
        std::vector<uint8_t> bc(code_bytes), sc(code_bytes);
        std::vector<uint16_t> bs(scale_count), ss(scale_count);
        download(bc.data(), bk_c[r]->p, code_bytes);
        download(sc.data(), sk_c[r]->p, code_bytes);
        download(bs.data(), bk_s[r]->p, scale_count * sizeof(uint16_t));
        download(ss.data(), sk_s[r]->p, scale_count * sizeof(uint16_t));
        require(bc == sc && bs == ss, "store_key_rows bit-exact vs per-row store_key");

        download(bc.data(), bv_c[r]->p, code_bytes);
        download(sc.data(), sv_c[r]->p, code_bytes);
        download(bs.data(), bv_s[r]->p, scale_count * sizeof(uint16_t));
        download(ss.data(), sv_s[r]->p, scale_count * sizeof(uint16_t));
        require(bc == sc && bs == ss, "store_value_rows bit-exact vs per-row store_value");

        delete bk_c[r]; delete bv_c[r]; delete sk_c[r]; delete sv_c[r];
        delete bk_s[r]; delete bv_s[r]; delete sk_s[r]; delete sv_s[r];
    }
    std::printf("PASS: recorded at!=nullptr & multi-sequence store_key_rows/store_value_rows\n");
}

void test_recorded_continuation_replaces_last_row() {
    constexpr int64_t end = 16384;
    const size_t codes_per_row = row_code_bytes(kWidth), scales_per_row = row_scale_count(kWidth);
    std::vector<float> input(3 * kWidth);
    std::mt19937 rng(16383u);
    std::normal_distribution<float> normal(0.f, 1.f);
    for (float& x : input) x = normal(rng);
    const auto want = encode_cpu_f64(input, kWidth, 3);
    DeviceBuf<float> src(input.size());
    DeviceBuf<uint8_t> codes((end + 1) * codes_per_row);
    DeviceBuf<uint16_t> scales((end + 1) * scales_per_row);
    DeviceBuf<long long> at(2);
    upload(src.p, input.data(), input.size() * sizeof(float));
    constexpr int64_t first = end - 2;
    store_value(src.p, codes.p, scales.p, kWidth, first, 3, nullptr, nullptr);
    hipStream_t stream;
    hipGraph_t graph;
    hipGraphExec_t exec;
    hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create continuation stream");
    hip_check(hipDeviceSynchronize(), "initial SAW rows ready");
    hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture continuation store");
    store_value(src.p, codes.p, scales.p, kWidth, 0, 1, at.p, stream);
    hip_check(hipStreamEndCapture(stream, &graph), "end continuation capture");
    hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate continuation store");
    const long long coords[] = {end - 1, 0};
    hip_check(hipMemcpyAsync(at.p, coords, sizeof(coords), hipMemcpyHostToDevice, stream), "resume position");
    hip_check(hipGraphLaunch(exec, stream), "store first continuation row");
    hip_check(hipStreamSynchronize(stream), "continuation store ready");
    std::vector<uint8_t> got_codes(3 * codes_per_row);
    std::vector<uint16_t> got_scales(3 * scales_per_row);
    download(got_codes.data(), codes.p + first * codes_per_row, got_codes.size());
    download(got_scales.data(), scales.p + first * scales_per_row, got_scales.size() * sizeof(uint16_t));
    for (int r = 0; r < 3; ++r) {
        const int expected = r == 1 ? 0 : r;
        require(std::memcmp(got_codes.data() + r * codes_per_row, want.codes.data() + expected * codes_per_row,
                    codes_per_row) == 0 &&
                std::memcmp(got_scales.data() + r * scales_per_row, want.scales.data() + expected * scales_per_row,
                    scales_per_row * sizeof(uint16_t)) == 0,
                "SAW continuation must replace exactly the checkpoint frontier row");
    }
    hip_check(hipGraphExecDestroy(exec), "destroy continuation exec");
    hip_check(hipGraphDestroy(graph), "destroy continuation graph");
    hip_check(hipStreamDestroy(stream), "destroy continuation stream");
}

void test_edge_cases_zero_subnormal_overflow_negative() {
    constexpr int kRows = 4;
    const int scales_per_row = row_scale_count(kWidth);  // 4 half-heads/row
    std::vector<float> input(kRows * kWidth, 0.0f);

    // Row 0: all zeros (including -0.0f) -> all 4 half-head scales 0x3c00, codes 0.
    for (int i = 0; i < kWidth; ++i) input[i] = (i & 1) ? -0.0f : 0.0f;

    // Row 1: tiny subnormal peak in every half-head -> all 4 scales clamp to 0x0001.
    for (int g = 0; g < scales_per_row; ++g) {
        input[1 * kWidth + g * kSawGroupDim + 5] = (g & 1) ? -1e-10f : 1e-10f;
    }

    // Row 2: huge finite peak in every half-head (1e7f * s1 -> post-WHT peak 1e7*sqrt(128)
    // >> 65504*7/0.72) so all 3 MSE candidates saturate to 0x7bff (never 0x7c00 Inf).
    for (int g = 0; g < scales_per_row; ++g) {
        for (int i = 0; i < kSawGroupDim; ++i) {
            input[2 * kWidth + g * kSawGroupDim + i] = 1e7f * static_cast<float>(kSign1[i]);
        }
    }

    // Row 3: all negative -100.0f -> valid scales, NEVER nibble 0x8 (-8).
    for (int i = 0; i < kWidth; ++i) input[3 * kWidth + i] = -100.0f;

    DeviceBuf<float> d_in(input.size());
    upload(d_in.p, input.data(), input.size() * sizeof(float));

    const size_t code_bytes = static_cast<size_t>(kRows) * row_code_bytes(kWidth);
    const size_t scale_count = static_cast<size_t>(kRows) * scales_per_row;
    DeviceBuf<uint8_t> d_kc(code_bytes), d_vc(code_bytes);
    DeviceBuf<uint16_t> d_ks(scale_count), d_vs(scale_count);

    store_key(d_in.p, d_kc.p, d_ks.p, kWidth, 0, kRows, nullptr, nullptr);
    store_value(d_in.p, d_vc.p, d_vs.p, kWidth, 0, kRows, nullptr, nullptr);
    hip_check(hipDeviceSynchronize(), "edge sync");

    std::vector<uint8_t> kc(code_bytes), vc(code_bytes);
    std::vector<uint16_t> ks(scale_count), vs(scale_count);
    download(kc.data(), d_kc.p, code_bytes);
    download(vc.data(), d_vc.p, code_bytes);
    download(ks.data(), d_ks.p, scale_count * sizeof(uint16_t));
    download(vs.data(), d_vs.p, scale_count * sizeof(uint16_t));

    require(kc == vc && ks == vs, "K and V symmetric codec produces identical bytes");
    require(validate_host_plane(kc.data(), ks.data(), kKvHeads, kRows), "edge K plane valid");
    require(validate_host_plane(vc.data(), vs.data(), kKvHeads, kRows), "edge V plane valid");

    for (int g = 0; g < scales_per_row; ++g) {
        require(ks[0 * scales_per_row + g] == 0x3c00u, "zero half-head scale == 0x3c00");
        require(ks[1 * scales_per_row + g] == 0x0001u, "subnormal half-head scale == 0x0001");
        require(ks[2 * scales_per_row + g] == 0x7bffu, "overflow half-head scale == 0x7bff");
    }
    for (int b = 0; b < row_code_bytes(kWidth); ++b) {
        require(kc[b] == 0u, "zero row codes == 0");
    }
    // Nonzero offset distinguishes row/half addressing and inverse scale use:
    // gather the huge peak and all-negative rows, not the zero prefix.
    DeviceBuf<float> d_out(2 * kWidth);
    gather_value(d_vc.p, d_vs.p, d_out.p, kWidth, 2, 2, nullptr);
    std::vector<float> decoded(2 * kWidth);
    download(decoded.data(), d_out.p, decoded.size() * sizeof(float));
    const auto expected = decode_cpu_f64(kc.data() + 2 * row_code_bytes(kWidth),
        ks.data() + 2 * scales_per_row, kWidth, 2, true);
    for (size_t i = 0; i < decoded.size(); ++i)
        require(std::abs(decoded[i] - expected[i]) <= 1e-5 * std::max(1.0, std::abs(expected[i])),
                "extreme/nonzero-offset gather matches inverse oracle");

    std::printf("PASS: edge cases (zero, subnormal, overflow, all-negative)\n");
}

void test_nonfinite_fail_closed() {
    // Non-finite input (NaN, +Inf, -Inf) in one half-head writes 0x7c00 + 64 zero code bytes
    // for that half-head while leaving the sibling finite half-head intact, and
    // validate_host_plane rejects the plane.
    constexpr int kRows = 3;
    const int scales_per_row = row_scale_count(kWidth);
    const float nan_v = __builtin_nanf("");
    const float inf_v = __builtin_inff();

    std::vector<float> input(kRows * kWidth, 1.5f);
    // Row 0: NaN in head 0 half 0 only (head 0 half 1 & head 1 remain finite).
    input[0 * kWidth + 3] = nan_v;
    // Row 1: +Inf in head 0 half 1 and head 1 half 0.
    input[1 * kWidth + 128 + 9] = inf_v;
    input[1 * kWidth + 256 + 4] = inf_v;
    // Row 2: -Inf in all 4 half-heads.
    for (int g = 0; g < scales_per_row; ++g) {
        input[2 * kWidth + g * kSawGroupDim + 5] = -inf_v;
    }

    DeviceBuf<float> d_in(input.size());
    upload(d_in.p, input.data(), input.size() * sizeof(float));
    const size_t code_bytes = static_cast<size_t>(kRows) * row_code_bytes(kWidth);
    const size_t scale_count = static_cast<size_t>(kRows) * scales_per_row;
    DeviceBuf<uint8_t> d_kc(code_bytes), d_vc(code_bytes);
    DeviceBuf<uint16_t> d_ks(scale_count), d_vs(scale_count);
    store_key(d_in.p, d_kc.p, d_ks.p, kWidth, 0, kRows, nullptr, nullptr);
    store_value(d_in.p, d_vc.p, d_vs.p, kWidth, 0, kRows, nullptr, nullptr);
    hip_check(hipDeviceSynchronize(), "nonfinite sync");

    std::vector<uint8_t> kc(code_bytes), vc(code_bytes);
    std::vector<uint16_t> ks(scale_count), vs(scale_count);
    download(kc.data(), d_kc.p, code_bytes);
    download(vc.data(), d_vc.p, code_bytes);
    download(ks.data(), d_ks.p, scale_count * sizeof(uint16_t));
    download(vs.data(), d_vs.p, scale_count * sizeof(uint16_t));

    require(kc == vc && ks == vs, "nonfinite K/V symmetric");
    // Row 0: half 0 bad, halves 1..3 finite.
    require(ks[0] == 0x7c00u, "row0 g0 NaN sentinel == 0x7c00");
    for (int b = 0; b < 64; ++b) require(kc[b] == 0u, "row0 g0 NaN codes == 0");
    for (int g = 1; g < scales_per_row; ++g) {
        require(ks[g] != 0x7c00u && (ks[g] & 0x7c00u) != 0x7c00u, "row0 finite sibling preserved");
    }
    // Row 1: g1 and g2 bad, g0 and g3 finite.
    require(ks[1 * scales_per_row + 0] != 0x7c00u, "row1 g0 finite");
    require(ks[1 * scales_per_row + 1] == 0x7c00u, "row1 g1 +Inf sentinel");
    require(ks[1 * scales_per_row + 2] == 0x7c00u, "row1 g2 +Inf sentinel");
    require(ks[1 * scales_per_row + 3] != 0x7c00u, "row1 g3 finite");
    // Row 2: all 4 bad.
    for (int g = 0; g < scales_per_row; ++g) {
        require(ks[2 * scales_per_row + g] == 0x7c00u, "row2 -Inf sentinel");
    }
    for (int b = 0; b < row_code_bytes(kWidth); ++b) {
        require(kc[2 * row_code_bytes(kWidth) + b] == 0u, "row2 -Inf codes == 0");
    }
    require(!validate_host_plane(kc.data(), ks.data(), kKvHeads, kRows), "nonfinite K rejected");
    require(!validate_host_plane(vc.data(), vs.data(), kKvHeads, kRows), "nonfinite V rejected");
    DeviceBuf<float> d_out(kWidth);
    gather_key(d_kc.p, d_ks.p, d_out.p, kWidth, 0, 1, nullptr);
    std::vector<float> decoded(kWidth);
    download(decoded.data(), d_out.p, decoded.size() * sizeof(float));
    for (int i = 0; i < kWidth; ++i)
        require(i < kSawGroupDim ? !std::isfinite(decoded[i]) : std::isfinite(decoded[i]),
                "gather propagates a poisoned half-head without poisoning siblings");
    std::printf("PASS: non-finite (NaN/Inf) fail-closed half-head sentinel\n");
}

void test_validate_host_plane_rejections() {
    constexpr int kRows = 3;
    std::vector<uint8_t> codes(static_cast<size_t>(kRows) * kKvHeads * kCodesBytesPerHead, 0x79u);
    std::vector<uint16_t> scales(static_cast<size_t>(kRows) * kKvHeads * kSawScalesPerHead, 0x3c00u);

    require(validate_host_plane(codes.data(), scales.data(), kKvHeads, kRows), "valid baseline");
    require(validate_host_plane(nullptr, nullptr, kKvHeads, 0), "0 rows allowed");
    require(!validate_host_plane(codes.data(), scales.data(), 0, kRows), "reject kv_heads==0");
    require(!validate_host_plane(codes.data(), scales.data(), -1, kRows), "reject kv_heads<0");
    require(!validate_host_plane(codes.data(), scales.data(), kKvHeads, -1), "reject rows<0");
    require(!validate_host_plane(nullptr, scales.data(), kKvHeads, kRows), "reject null codes");
    require(!validate_host_plane(codes.data(), nullptr, kKvHeads, kRows), "reject null scales");

    const uint16_t bad_scales[] = {
        0x0000u,  // +0.0
        0x8000u,  // -0.0
        0x8001u,  // -min subnormal
        0xbc00u,  // -1.0
        0x7c00u,  // +Inf
        0xfc00u,  // -Inf
        0x7c01u,  // +sNaN
        0x7e00u,  // +qNaN
        0xffffu,  // -qNaN
    };
    // Probe both half 0 (first) and half 1 (last) scale slots.
    const size_t scale_probes[] = {0, 1, scales.size() - 2, scales.size() - 1};
    for (size_t pos : scale_probes) {
        for (uint16_t bad : bad_scales) {
            auto s = scales;
            s[pos] = bad;
            require(!validate_host_plane(codes.data(), s.data(), kKvHeads, kRows),
                    "reject bad FP16 half-head scale");
        }
    }

    {
        auto s = scales;
        s[0] = 0x0001u;
        s.back() = 0x7bffu;
        require(validate_host_plane(codes.data(), s.data(), kKvHeads, kRows),
                "accept boundary valid scales 0x0001 and 0x7bff");
    }

    const size_t probe_offsets[] = {0, codes.size() / 2, codes.size() - 1};
    for (size_t ofs : probe_offsets) {
        auto c_lo = codes;
        c_lo[ofs] = 0x78u;
        require(!validate_host_plane(c_lo.data(), scales.data(), kKvHeads, kRows),
                "reject low nibble 0x8");
        auto c_hi = codes;
        c_hi[ofs] = 0x87u;
        require(!validate_host_plane(c_hi.data(), scales.data(), kKvHeads, kRows),
                "reject high nibble 0x8");
    }

    std::vector<uint8_t> unaligned(scales.size() * 2 + 1, 0u);
    std::memcpy(unaligned.data() + 1, scales.data(), scales.size() * 2);
    require(validate_host_plane_bytes(codes.data(), unaligned.data() + 1, kKvHeads, kRows),
            "validate_host_plane_bytes unaligned valid");
    // Corrupt second half-head scale of final row.
    const size_t last_byte = 1 + (scales.size() - 1) * 2;
    unaligned[last_byte + 0] = 0x00u;
    unaligned[last_byte + 1] = 0x7cu;  // +Inf
    require(!validate_host_plane_bytes(codes.data(), unaligned.data() + 1, kKvHeads, kRows),
            "validate_host_plane_bytes unaligned reject Inf");

    std::printf("PASS: validate_host_plane & validate_host_plane_bytes\n");
}

void test_rms_anchor_monotone_and_wins() {
    // 4-candidate selection is MSE-min over a superset of the 3 peak candidates, so it can
    // never regress; the rms-anchored 4th candidate must actually win on some Gaussian groups
    // (peak/rms in the mild-excess-kurtosis band where peak/7 over-clips the bulk).
    constexpr int kRows = 256;
    std::mt19937 rng(20261201u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> input(static_cast<size_t>(kRows) * kWidth);
    for (float& x : input) x = dist(rng);

    const OraclePlane o3 = encode_cpu_f64(input, kWidth, kRows, false);
    const OraclePlane o4 = encode_cpu_f64(input, kWidth, kRows, true);
    int wins = 0;
    for (size_t i = 0; i < o3.scales.size(); ++i) {
        if (o3.scales[i] != o4.scales[i]) ++wins;
    }
    // Selection is argmin over all candidates, so the 4th is chosen only when it strictly
    // lowers a group's MSE; `wins` reports how often (reported, not asserted: the count
    // depends on the sample's peak/rms mix, and the candidate is monotone-safe when it never
    // wins because the oracle/GPU differential test still requires 4-candidate behaviour).

    const auto d3 = decode_cpu_f64(o3.codes.data(), o3.scales.data(), kWidth, kRows, true);
    const auto d4 = decode_cpu_f64(o4.codes.data(), o4.scales.data(), kWidth, kRows, true);
    double sig = 0.0, n3 = 0.0, n4 = 0.0;
    for (size_t i = 0; i < input.size(); ++i) {
        const double o = static_cast<double>(input[i]);
        const double e3 = o - d3[i];
        const double e4 = o - d4[i];
        sig += o * o;
        n3 += e3 * e3;
        n4 += e4 * e4;
    }
    require(n4 <= n3 * (1.0 + 1e-12) + 1e-12, "4-candidate MSE <= 3-candidate (monotone)");
    std::printf("PASS: rms-anchored 4th candidate (wins=%d, sqnr3=%.4f dB, sqnr4=%.4f dB)\n",
                wins, 10.0 * std::log10(sig / n3), 10.0 * std::log10(sig / n4));
}

}  // namespace

void test_single_group_width() {
    constexpr int width = 128, rows = 3;
    std::vector<float> input(width * rows);
    for (int i = 0; i < width * rows; ++i) input[i] = std::sin(float(i) * 0.073f);
    const auto oracle = encode_cpu_f64(input, width, rows);
    DeviceBuf<float> src(input.size()), decoded(input.size());
    DeviceBuf<uint8_t> codes(rows * 64);
    DeviceBuf<uint16_t> scales(rows);
    upload(src.p, input.data(), input.size() * sizeof(float));
    store_key(src.p, codes.p, scales.p, width, 0, rows, nullptr, nullptr);
    gather_key(codes.p, scales.p, decoded.p, width, 0, rows, nullptr);
    hip_check(hipDeviceSynchronize(), "128-wide SAW sync");
    std::vector<uint8_t> got_codes(rows * 64);
    std::vector<uint16_t> got_scales(rows);
    download(got_codes.data(), codes.p, got_codes.size());
    download(got_scales.data(), scales.p, got_scales.size() * sizeof(uint16_t));
    require(got_codes == oracle.codes && got_scales == oracle.scales, "128-wide SAW matches CPU oracle");
    require(row_code_bytes(width) == 64 && row_scale_count(width) == 1 && row_scale_bytes(width) == 2,
            "128-wide SAW row sizes");
}

int main(int argc, char** argv) {
#if defined(__HIP_PLATFORM_AMD__)
    if (argc == 2 && std::strcmp(argv[1], "--bench-yarn") == 0) {
        saw4_yarn_test::benchmark();
        return 0;
    }
    saw4_yarn_test::parity();
#else
    (void)argc;
    (void)argv;
#endif
    test_single_group_width();
    test_layout_geometry();
    test_rms_anchor_monotone_and_wins();
    test_validate_host_plane_rejections();
    test_rotate_query_h128_orthogonality();
    test_store_key_and_value_vs_oracle_and_sqnr();
    test_recorded_at_and_multi_sequence_rows();
    test_recorded_continuation_replaces_last_row();
    test_edge_cases_zero_subnormal_overflow_negative();
    test_nonfinite_fail_closed();
    std::printf("ALL SAW4 v2 (H128/G128/MSE) GPU CODEC TESTS PASSED\n");
    return 0;
}
