#include <ggml.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
extern "C" void herd_ds_transpose_k(const void*, float*, int, int, int, void*);
extern "C" void herd_ds_markov_input(const float*, const void*, const int32_t*, float*, int, void*);
extern "C" void herd_ds_expand_bf16(const void*, void*, int, int, void*);
extern "C" void herd_ds_markov_fused(const float*, const void*, const int32_t*, const uint16_t*,
                                    const float*, const float*, const float*, float*, float*, int, void*);
#define CHECK(x) do { auto err = (x); if (err != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(err)); return 1; } } while (0)
int main() {
    constexpr int rank = 256, rows = 5;
    float *dstate, *dout, *dtranspose; void* dw; int32_t* dprev;
    CHECK(cudaMalloc(&dtranspose, rows * rank * sizeof(float)));
    CHECK(cudaMalloc(&dstate, rank * sizeof(float))); CHECK(cudaMalloc(&dout, 2 * rank * sizeof(float)));
    CHECK(cudaMalloc(&dw, rows * 210)); CHECK(cudaMalloc(&dprev, sizeof(int32_t)));
    constexpr int nproj = 3 * rank, columns = 2 * rank;
    float *dctx_h, *dctx_f, *dbias;
    uint16_t* dsp;
    void* dpacked;
    CHECK(cudaMalloc(&dctx_h, nproj * sizeof(float)));
    CHECK(cudaMalloc(&dctx_f, nproj * sizeof(float)));
    CHECK(cudaMalloc(&dbias, nproj * sizeof(float)));
    CHECK(cudaMalloc(&dsp, nproj * columns * sizeof(uint16_t)));
    CHECK(cudaMalloc(&dpacked, nproj * 2 * 210));
    std::vector<float> state(rank), source(rows * rank), expected(rows * rank), actual(2 * rank);
    std::vector<float> weights(nproj * columns), dense(weights.size()), h(nproj), f(nproj), bias(nproj);
    for (int j = 0; j < nproj; ++j) {
        h[j] = .13f * std::sin(j * .17f);
        f[j] = .09f * std::cos(j * .13f);
        bias[j] = .07f + j * 1e-4f;
        for (int c = 0; c < columns; ++c) weights[j * columns + c] = .02f * std::cos((j + c) * .17f);
    }
    CHECK(cudaMemcpy(dctx_h, h.data(), nproj * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dctx_f, f.data(), nproj * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dbias, bias.data(), nproj * sizeof(float), cudaMemcpyHostToDevice));
    for (int i = 0; i < rank; ++i) state[i] = std::sin(i * .05f);
    for (int i = 0; i < rows * rank; ++i) {
        const float value = .4f * std::sin(i * .171f) + .13f * std::cos(i * .031f);
        source[i] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(value));
    }
    CHECK(cudaMemcpy(dstate, state.data(), rank * sizeof(float), cudaMemcpyHostToDevice));
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        const size_t n = ggml_row_size(type, rank);
        std::vector<unsigned char> packed(rows * n);
        for (int r = 0; r < rows; ++r) {
            if (ggml_quantize_chunk(type, source.data() + r * rank, packed.data() + r * n, 0, 1, rank, nullptr) != n) return 2;
            ggml_get_type_traits(type)->to_float(packed.data() + r * n, expected.data() + r * rank, rank);
        }
        std::vector<uint8_t> proj(nproj * 2 * n);
        if (ggml_quantize_chunk(type, weights.data(), proj.data(), 0, nproj, columns, nullptr) != proj.size()) return 6;
        ggml_get_type_traits(type)->to_float(proj.data(), dense.data(), dense.size());
        for (float& w : dense) w = ggml_bf16_to_fp32(ggml_fp32_to_bf16(w));
        CHECK(cudaMemcpy(dpacked, proj.data(), proj.size(), cudaMemcpyHostToDevice));
        herd_ds_expand_bf16(dpacked, dsp, dense.size(), type, nullptr);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(dw, packed.data(), packed.size(), cudaMemcpyHostToDevice));
        herd_ds_transpose_k(dw, dtranspose, rows, rank, type, nullptr);
        CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
        std::vector<float> transpose(rows * rank);
        CHECK(cudaMemcpy(transpose.data(), dtranspose, transpose.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) for (int i = 0; i < rank; ++i)
            if (!(std::abs(transpose[i * rows + r] - expected[r * rank + i]) <= 1e-5f)) return 5;
        for (int32_t r : {0, 2, 4}) {
            CHECK(cudaMemcpy(dprev, &r, sizeof(r), cudaMemcpyHostToDevice));
            herd_ds_markov_input(dstate, dw, dprev, dout, type, nullptr);
            CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(actual.data(), dout, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double signal = 0, error = 0;
            for (int i = 0; i < rank; ++i) {
                if (actual[i] != state[i] || !(std::abs(actual[rank + i] - expected[r * rank + i]) <= 1e-5f)) return 3;
                const double delta = actual[rank + i] - source[r * rank + i]; error += delta * delta;
                signal += source[r * rank + i] * source[r * rank + i];
            }
            const double sqnr = 10 * std::log10(signal / error);
            std::printf("%s row=%d SQNR=%.2f dB\n", ggml_type_name(type), r, sqnr);
            if (!(sqnr >= (type == GGML_TYPE_Q4_K ? 22 : 32))) return 4;

            herd_ds_markov_fused(dstate, dw, dprev, dsp, dctx_h, dctx_f, dbias, dout, dout + rank, type, nullptr);
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpy(actual.data(), dout, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < rank; ++i) {
                double x[3];
                for (int g = 0; g < 3; ++g) {
                    const int j = g * rank + i;
                    const auto* w = dense.data() + j * columns;
                    x[g] = double(h[j]) + f[j] + bias[j];
                    for (int c = 0; c < rank; ++c) {
                        x[g] += double(w[c]) * state[c] + double(w[rank + c]) * expected[r * rank + c];
                    }
                }
                const double gate = 1. / (1. + std::exp(-x[0]));
                if (!(std::abs(actual[i] - (gate * state[i] + (1. - gate) * std::tanh(x[1]))) < 2e-6 &&
                      std::abs(actual[rank + i] - std::tanh(x[2])) < 2e-6)) return 7;
            }
        }
    }
    CHECK(cudaFree(dctx_h)); CHECK(cudaFree(dctx_f)); CHECK(cudaFree(dbias));
    CHECK(cudaFree(dsp)); CHECK(cudaFree(dpacked));
    CHECK(cudaFree(dstate)); CHECK(cudaFree(dout)); CHECK(cudaFree(dw)); CHECK(cudaFree(dprev)); CHECK(cudaFree(dtranspose));
}
