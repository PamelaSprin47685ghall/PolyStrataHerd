#include "grouped.hpp"
#include "inkling2_kernels.hpp"
#include <strata/quant/dequant.hpp>
#define GGML_COMMON_DECL_CUDA
#include <strata/quant/strata-quant-common.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
namespace kernel = strata::kernels;
namespace poly = strata::poly;
namespace q = strata::quant;
constexpr int width = 2304, vocab = 201024, keep = 200058, rows = 9, patterns = 97;
constexpr int low = 5, near = 97, high = keep - 1;
constexpr float cap = 30.f;

void ck(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}
void check(bool pass, const char* stage, int type, int row = 0, int id = 0, double got = 0, double want = 0) {
    if (!pass) {
        std::fprintf(stderr, "%s type=%d row=%d id=%d got=%.9g want=%.9g\n", stage, type, row, id, got, want);
        std::exit(1);
    }
}

template<class T> struct Device {
    T* p;
    explicit Device(size_t n) { ck(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { ck(cudaFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

template<class B> void scale(B& b, float d, float m = 0.f) {
    if constexpr (requires { b.dm; }) b.dm = __floats2half2_rn(d, m);
    else b.d = __float2half(d);
}

template<class B> void positive(B& b, float d) {
    if constexpr (requires { b.qh; }) std::memset(b.qh, 255, sizeof(b.qh));
    if constexpr (requires { b.scales; }) std::memset(b.scales, 1, 4), std::memset(b.scales + 8, 1, 4);
    if constexpr (requires { b.scales_h; }) b.scales_h = 0xaaaa, std::memset(b.scales_l, 0x11, sizeof(b.scales_l));
    std::memset(b.qs, sizeof(B) == sizeof(block_q8_0) ? 127 : 255, sizeof(b.qs));
    scale(b, d);
}

template<class B, int unit> void exercise(q::Type format, cudaStream_t stream, const float* input, const void* xq) {
    const int type = int(format);
    constexpr int stride = width / unit;
    constexpr float base = 0x1p-16f;
    std::vector<B> source((patterns + 3) * stride);
    std::mt19937 rng(1701 + type);
    for (int i = 0; i < patterns * stride; ++i) {
        auto& b = source[i];
        auto* raw = reinterpret_cast<unsigned char*>(&b);
        for (size_t j = 0; j < sizeof(B); ++j) raw[j] = rng() & 255;
        scale(b, base / 64, base / 128);
    }
    for (int i = 0; i < stride; ++i) {
        positive(source[patterns * stride + i], base);
        // A 1-FP16-ULP change to one block supplies a distinct but close score.
        positive(source[(patterns + 1) * stride + i], base + (i == 0 ? -0x1p-24f : 0.f));
        positive(source[(patterns + 2) * stride + i], 0x1p-6f);
    }
    auto index = [](int id) {
        if (id >= keep) return patterns + 2;
        if (id == low || id == high) return patterns;
        if (id == near) return patterns + 1;
        return id % patterns;
    };
    std::vector<B> host(size_t(vocab) * stride);
    for (int id = 0; id < vocab; ++id)
        std::memcpy(host.data() + size_t(id) * stride, source.data() + index(id) * stride, stride * sizeof(B));
    Device<B> w(host.size());
    ck(cudaMemcpy(w.p, host.data(), host.size() * sizeof(B), cudaMemcpyHostToDevice));

    // Independent scalar GGUF dequantization, FP64 dot and tanh, rounded to
    // FP32 only after the sum. Inputs are exact on the GPU Q8_1 grid.
    std::array<float, width> decoded;
    double oracle[rows][patterns + 3];
    for (int j = 0; j < patterns + 3; ++j) {
        check(q::dequant_row(format, source.data() + j * stride, decoded.data(), width), "dequant", type);
        for (int r = 0; r < rows; ++r) {
            double sum = 0;
            for (int k = 0; k < width; ++k) sum += double(decoded[k]) * input[r * width + k];
            oracle[r][j] = sum;
        }
    }
    Device<float> scores(size_t(rows) * vocab);
    Device<poly::Likeliest> result(rows);
    const auto validate = [&](int n, bool grouped) {
        if (grouped) {
            herd::grouped_moe::dense(w.p, xq, scores.p, width, vocab, n, stream);
        } else {
            for (int at = 0; at < n; at += 8)
                kernel::native_mmvq(type, w.p, static_cast<const uint8_t*>(xq) + size_t(at) * kernel::native_q8_1_bytes(width),
                                    scores.p + size_t(at) * vocab, width, vocab, std::min(n - at, 8), stream);
        }
        std::vector<float> logits(size_t(n) * vocab);
        ck(cudaMemcpyAsync(logits.data(), scores.p, logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        ck(cudaStreamSynchronize(stream));
        double raw_error = 0;
        for (int r = 0; r < n; ++r) {
            for (int id = 0; id < vocab; ++id) {
                const double want = oracle[r][index(id)], got = logits[size_t(r) * vocab + id];
                raw_error = std::max(raw_error, std::abs(got - want));
                check(std::abs(got - want) <= 3e-5 + 2e-6 * std::abs(want), "raw dot", type, r, id, got, want);
            }
            check(logits[size_t(r) * vocab + keep] > logits[size_t(r) * vocab + low], "pad must win before mask", type, r);
        }
        poly::ink_softcap(scores.p, keep, vocab, n, cap, stream);
        if (n == 1) poly::likeliest(scores.p, vocab, result.p, stream);
        else poly::likeliest_rows(scores.p, vocab, n, result.p, stream);
        std::array<poly::Likeliest, rows> picks;
        ck(cudaMemcpyAsync(picks.data(), result.p, size_t(n) * sizeof(picks[0]), cudaMemcpyDeviceToHost, stream));
        ck(cudaMemcpyAsync(logits.data(), scores.p, logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        ck(cudaStreamSynchronize(stream));
        double capped_error = 0, min_margin = std::numeric_limits<double>::infinity();
        for (int r = 0; r < n; ++r) {
            float best = -std::numeric_limits<float>::infinity();
            int peak = -1;
            for (int id = 0; id < vocab; ++id) {
                const float got = logits[size_t(r) * vocab + id];
                if (id >= keep) {
                    check(std::isinf(got) && got < 0.f, "pad mask", type, r, id, got);
                    continue;
                }
                const float want = float(cap * std::tanh(oracle[r][index(id)] / cap));
                if (want > best) { best = want; peak = id; }
                capped_error = std::max(capped_error, std::abs(double(got) - want));
                check(std::abs(got - want) <= 3e-5, "capped logit", type, r, id, got, want);
            }
            const float* row = logits.data() + size_t(r) * vocab;
            const double margin = row[low] - row[near];
            min_margin = std::min(min_margin, margin);
            check(peak == low && picks[r].token == peak && row[low] == row[high] && margin > 0 && margin < 0.01,
                  "close strict margin and exact tie at top", type, r, picks[r].token, margin, peak);
        }
        std::printf("sm86 LM-head: type=%d rows=%d path=%s raw=%.8g capped=%.8g min_gap=%.8g argmax=%d pad=%d\n",
                    type, n, grouped ? "grouped" : "none-kernels", raw_error, capped_error, min_margin, low, vocab - keep);
        return logits;
    };
    const auto one = validate(1, false);
    const auto many = validate(rows, false);
    if (type == 8) {
        const auto grouped = validate(rows, true);
        check(grouped == many, "grouped vs none logits", type);
    }
    check(std::equal(one.begin(), one.end(), many.begin()), "single vs multi for same row", type);
}
}

int main() {
    int devices = 0;
    const auto st = cudaGetDeviceCount(&devices);
    if (st == cudaErrorNoDevice || (st == cudaSuccess && !devices)) return 77;
    ck(st);
    cudaDeviceProp p{};
    ck(cudaGetDeviceProperties(&p, 0));
    if (p.major != 8 || p.minor != 6) return 77;
    cudaStream_t stream;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::array<float, size_t(rows) * width> input;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < width; ++i) input[size_t(r) * width + i] = float(i % 32 ? 16 + (i * 13 + r * 9) % 97 : 127) / 128;
    Device<float> x(input.size());
    Device<block_q8_1> xq(input.size() / 32);
    ck(cudaMemcpyAsync(x.p, input.data(), sizeof(input), cudaMemcpyHostToDevice, stream));
    kernel::native_quantize_q8_1(x.p, xq.p, width * rows, 1, stream);
    exercise<block_iq4_xs, 256>(q::Type::IQ4_XS, stream, input.data(), xq.p);
    exercise<block_q8_0, 32>(q::Type::Q8_0, stream, input.data(), xq.p);
    exercise<block_q4_K, 256>(q::Type::Q4_K, stream, input.data(), xq.p);
    exercise<block_q5_K, 256>(q::Type::Q5_K, stream, input.data(), xq.p);
    ck(cudaStreamDestroy(stream));
}
