#include <ggml.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
extern "C" void herd_ds_transpose_k(const void*, float*, int, int, int, void*);
extern "C" void herd_ds_markov_input(const float*, const void*, const int32_t*, float*, int, void*);
#define CHECK(x) do { auto err = (x); if (err != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(err)); return 1; } } while (0)
int main() {
    constexpr int rank = 256, rows = 5;
    float *dstate, *dout, *dtranspose; void* dw; int32_t* dprev;
    CHECK(cudaMalloc(&dtranspose, rows * rank * sizeof(float)));
    CHECK(cudaMalloc(&dstate, rank * sizeof(float))); CHECK(cudaMalloc(&dout, 2 * rank * sizeof(float)));
    CHECK(cudaMalloc(&dw, rows * 210)); CHECK(cudaMalloc(&dprev, sizeof(int32_t)));
    std::vector<float> state(rank), source(rows * rank), expected(rows * rank), actual(2 * rank);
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
        CHECK(cudaMemcpy(dw, packed.data(), packed.size(), cudaMemcpyHostToDevice));
        herd_ds_transpose_k(dw, dtranspose, rows, rank, type, nullptr);
        CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
        std::vector<float> transpose(rows * rank);
        CHECK(cudaMemcpy(transpose.data(), dtranspose, transpose.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) for (int i = 0; i < rank; ++i)
            if (std::abs(transpose[i * rows + r] - expected[r * rank + i]) > 1e-5f) return 5;
        for (int32_t r : {0, 2, 4}) {
            CHECK(cudaMemcpy(dprev, &r, sizeof(r), cudaMemcpyHostToDevice));
            herd_ds_markov_input(dstate, dw, dprev, dout, type, nullptr);
            CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(actual.data(), dout, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double signal = 0, error = 0;
            for (int i = 0; i < rank; ++i) {
                if (actual[i] != state[i] || std::abs(actual[rank + i] - expected[r * rank + i]) > 1e-5f) return 3;
                const double delta = actual[rank + i] - source[r * rank + i]; error += delta * delta;
                signal += source[r * rank + i] * source[r * rank + i];
            }
            const double sqnr = 10 * std::log10(signal / error);
            std::printf("%s row=%d SQNR=%.2f dB\n", ggml_type_name(type), r, sqnr);
            if (sqnr < (type == GGML_TYPE_Q4_K ? 22 : 32)) return 4;
        }
    }
    CHECK(cudaFree(dstate)); CHECK(cudaFree(dout)); CHECK(cudaFree(dw)); CHECK(cudaFree(dprev)); CHECK(cudaFree(dtranspose));
}
