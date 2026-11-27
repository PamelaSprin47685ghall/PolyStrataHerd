#include <dflash2/projection.hpp>

#include <strata/kernels/native_mmvq.hpp>

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
void check(hipError_t e, const char* what) {
    if (e != hipSuccess) { std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e)); std::exit(1); }
}
void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

float half_bits_to_float(uint16_t bits) {
    const int sign = (bits >> 15) & 1;
    const int exponent = (bits >> 10) & 0x1f;
    const int fraction = bits & 0x3ff;
    float value;
    if (exponent == 0) {
        value = std::ldexp(float(fraction), -24);
    } else if (exponent == 31) {
        value = fraction ? NAN : INFINITY;
    } else {
        value = std::ldexp(float(fraction + 1024), exponent - 25);
    }
    return sign ? -value : value;
}

// Independent GGML Q4_K dequantization. The scales/mins are six-bit pairs;
// entries four through seven take their upper bits from the previous four.
void dequant_q4_k_block(const uint8_t* block, float* out) {
    const float d = half_bits_to_float(uint16_t(block[0] | (block[1] << 8)));
    const float dmin = half_bits_to_float(uint16_t(block[2] | (block[3] << 8)));
    const uint8_t* scales = block + 4;
    const uint8_t* qs = block + 16;
    const auto unpack = [&](int j, uint8_t* sc, uint8_t* m) {
        if (j < 4) {
            *sc = scales[j] & 63;
            *m = scales[j + 4] & 63;
        } else {
            *sc = uint8_t((scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4));
            *m = uint8_t((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
        }
    };
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        unpack(is, &sc0, &m0);
        unpack(is + 1, &sc1, &m1);
        const float d0 = d * sc0, m0f = dmin * m0;
        const float d1 = d * sc1, m1f = dmin * m1;
        for (int l = 0; l < 32; ++l) out[j + l] = d0 * float(qs[l] & 0x0f) - m0f;
        for (int l = 0; l < 32; ++l) out[j + 32 + l] = d1 * float(qs[l] >> 4) - m1f;
        qs += 32;
        is += 2;
    }
}

// Independent GGML Q6_K dequantization: six bits from the ql/qh planes, bias
// 32, then one signed scale per 16 values.
void dequant_q6_k_block(const uint8_t* block, float* out) {
    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
    const float d = half_bits_to_float(uint16_t(block[208] | (block[209] << 8)));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = int((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = int((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            out[n + l + 0] = d * scales[is + 0] * float(q1);
            out[n + l + 32] = d * scales[is + 2] * float(q2);
            out[n + l + 64] = d * scales[is + 4] * float(q3);
            out[n + l + 96] = d * scales[is + 6] * float(q4);
        }
        ql += 64;
        qh += 32;
        scales += 8;
    }
}

// The adapter's own composition cannot catch a shared error, so compare each
// output with a CPU decode of the original GGML blocks. GPU activations are
// Q8_1, so use an error bound from the magnitudes that were summed.
void check_against_cpu_oracle(int type, int n_in, int n_out, int ncols,
                              const std::vector<uint8_t>& weights,
                              const std::vector<float>& x,
                              const std::vector<float>& got) {
    std::vector<float> row(static_cast<size_t>(n_in), 0.0f);
    for (int o = 0; o < n_out; ++o) {
        const size_t block_size = type == 12 ? 144 : 210;
        for (int b = 0; b < n_in / 256; ++b) {
            const uint8_t* block = weights.data() + (size_t(o) * (n_in / 256) + b) * block_size;
            if (type == 12) dequant_q4_k_block(block, row.data() + b * 256);
            else dequant_q6_k_block(block, row.data() + b * 256);
        }
        for (int col = 0; col < ncols; ++col) {
            double sum = 0.0, magnitude = 0.0;
            for (int i = 0; i < n_in; ++i) {
                const double product = double(row[i]) * x[size_t(col) * n_in + i];
                sum += product;
                magnitude += std::fabs(product);
            }
            const double actual = got[size_t(col) * n_out + o];
            const double limit = 0.01 * magnitude + 1e-5;
            if (!std::isfinite(actual) || std::fabs(actual - sum) > limit) {
                std::fprintf(stderr,
                             "CPU oracle mismatch type=%d ncols=%d out=%d col=%d got=%.9g cpu=%.9g limit=%.9g\n",
                             type, ncols, o, col, actual, sum, limit);
                std::exit(1);
            }
        }
    }
}

// Compares the adapter with the pinned composition native_*_f32 on identical
// weights and activations. Exact equality is required: the adapter must add no
// arithmetic of its own.
void run_case(int type, int ncols, uint32_t seed, int n_in = 256) {
    constexpr int n_out = 4;
    const size_t block = type == 12 ? 144 : 210;
    std::vector<uint8_t> weights(block * n_out * (n_in / 256));
    std::mt19937 rng(seed);
    for (uint8_t& b : weights) b = uint8_t(rng());
    for (int row = 0; row < n_out * (n_in / 256); ++row) {
        uint8_t* p = weights.data() + row * block;
        // Finite, nonzero block scales keep the synthetic block well formed.
        p[type == 12 ? 0 : 208] = 0x8a;
        p[type == 12 ? 1 : 209] = 0x31;
        if (type == 12) { p[2] = 0x0a; p[3] = 0x2c; }
    }
    std::vector<float> x(size_t(n_in) * ncols);
    std::normal_distribution<float> normal(0, 1.5f);
    for (float& v : x) v = normal(rng);

    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
    herd::dflash2::TensorView tv;
    tv.name = "synthetic"; tv.data = weights.data(); tv.bytes = weights.size();
    tv.type = uint32_t(type); tv.shape = {uint64_t(n_in), uint64_t(n_out)};
    herd::dflash2::Projection proj(tv, stream);
    require(proj.type() == type && proj.n_in() == n_in && proj.n_out() == n_out, "metadata");

    float *dx = nullptr, *dy = nullptr, *dw = nullptr, *dref = nullptr;
    void* ref_scratch = nullptr;
    const size_t out_bytes = sizeof(float) * size_t(n_out) * ncols;
    check(hipMalloc(&dx, x.size() * sizeof(float)), "malloc x");
    check(hipMalloc(&dy, out_bytes), "malloc y");
    check(hipMalloc(&dref, out_bytes), "malloc reference");
    check(hipMalloc(&dw, weights.size()), "malloc weights");
    check(hipMalloc(&ref_scratch, strata::kernels::native_q8_1_bytes(n_in, 8)), "malloc scratch");
    check(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice), "copy x");
    check(hipMemcpy(dw, weights.data(), weights.size(), hipMemcpyHostToDevice), "copy w");

    proj.apply(dx, dy, ncols, stream);
    if (type == 12)
        strata::kernels::native_q4_k_f32(dw, dx, ref_scratch, dref, n_in, n_out, ncols, stream);
    else
        strata::kernels::native_q6_k_f32(dw, dx, ref_scratch, dref, n_in, n_out, ncols, stream);
    check(hipStreamSynchronize(stream), "synchronize");

    std::vector<float> got(size_t(n_out) * ncols), want(size_t(n_out) * ncols);
    check(hipMemcpy(got.data(), dy, out_bytes, hipMemcpyDeviceToHost), "copy y");
    check(hipMemcpy(want.data(), dref, out_bytes, hipMemcpyDeviceToHost), "copy reference");
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
            std::fprintf(stderr, "type=%d ncols=%d seed=%u index=%zu got=%.9g want=%.9g\n",
                         type, ncols, seed, i, got[i], want[i]);
            std::exit(1);
        }
    }
    check_against_cpu_oracle(type, n_in, n_out, ncols, weights, x, got);
    check(hipFree(dx), "free x");
    check(hipFree(dy), "free y");
    check(hipFree(dref), "free reference");
    check(hipFree(dw), "free weights");
    check(hipFree(ref_scratch), "free scratch");
    check(hipStreamDestroy(stream), "destroy stream");
}

void reject_bad(const uint8_t* data, uint64_t bytes, uint32_t type,
                std::vector<uint64_t> shape, const char* why) {
    herd::dflash2::TensorView tv;
    tv.name = "bad"; tv.data = data; tv.bytes = bytes; tv.type = type; tv.shape = std::move(shape);
    try {
        herd::dflash2::Projection p(tv, nullptr);
        (void) p;
    } catch (const std::invalid_argument&) {
        return;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s threw %s\n", why, e.what());
        std::exit(1);
    }
    std::fprintf(stderr, "FAIL: %s was accepted\n", why);
    std::exit(1);
}
} // namespace

int main() {
    int device = 0;
    hipDeviceProp_t prop{};
    check(hipGetDevice(&device), "get device");
    check(hipGetDeviceProperties(&prop, device), "properties");
    require(std::string(prop.gcnArchName).find("gfx1030") == 0, "requires gfx1030");

    std::vector<uint8_t> q4(144), q6(210);
    for (size_t i = 0; i < q4.size(); ++i) q4[i] = uint8_t(i * 37 + 11);
    for (size_t i = 0; i < q6.size(); ++i) q6[i] = uint8_t(i * 53 + 7);
    reject_bad(q4.data(), q4.size(), 8, {256, 1}, "Q8_0 type");
    reject_bad(q4.data(), q4.size() - 1, 12, {256, 1}, "short weight payload");
    reject_bad(q4.data(), q4.size(), 12, {128, 1}, "n_in not a multiple of 256");
    reject_bad(q4.data(), q4.size(), 12, {256, 1, 1}, "rank 3");

    for (uint32_t seed = 1; seed <= 2; ++seed)
        for (int ncols = 1; ncols <= 8; ++ncols) {
            run_case(12, ncols, seed);
            run_case(14, ncols, seed);
        }
    for (int ncols : {1, 3, 8}) {
        run_case(12, ncols, 9, 2048);
        run_case(14, ncols, 9, 6144);
    }
    {
        std::vector<uint8_t> w(144, 0);
        hipStream_t s1 = nullptr, s2 = nullptr;
        check(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking), "stream 1");
        check(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking), "stream 2");
        herd::dflash2::TensorView tv;
        tv.name = "stream"; tv.data = w.data(); tv.bytes = w.size(); tv.type = 12; tv.shape = {256, 1};
        herd::dflash2::Projection p(tv, s1);
        float *x = nullptr, *y = nullptr;
        check(hipMalloc(&x, 256 * sizeof(float)), "stream x");
        check(hipMalloc(&y, sizeof(float)), "stream y");
        bool refused = false;
        try { p.apply(x, y, 1, s2); } catch (const std::invalid_argument&) { refused = true; }
        require(refused, "second stream must be refused");
        refused = false;
        try { p.apply(x, y, 1, nullptr); } catch (const std::invalid_argument&) { refused = true; }
        require(refused, "null stream must be refused");
        p.apply(x, y, 1, s1);
        check(hipStreamSynchronize(s1), "stream 1 sync");
        check(hipFree(x), "stream x free");
        check(hipFree(y), "stream y free");
        check(hipStreamDestroy(s1), "stream 1 destroy");
        check(hipStreamDestroy(s2), "stream 2 destroy");
    }
    std::puts("dflash2 projection tests passed");
}
