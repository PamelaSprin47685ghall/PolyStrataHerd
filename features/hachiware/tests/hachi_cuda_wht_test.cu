#include "hachi_gpu.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
int main() {
    constexpr int rows = 3, dim = 256;
    std::vector<float> x(rows * dim), out(rows * dim);
    for (int i = 0; i < rows * dim; ++i) x[i] = std::sin(i * .123f);
    float* device = nullptr;
    if (cudaMalloc(&device, x.size() * sizeof(float)) != cudaSuccess) return 1;
    if (cudaMemcpy(device, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
    herd::hachi::wht_forward_256(device, rows, nullptr);
    herd::hachi::wht_inverse_256(device, rows, nullptr);
    if (cudaMemcpy(out.data(), device, out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    float error = 0;
    for (std::size_t i = 0; i < x.size(); ++i) error = std::fmax(error, std::fabs(x[i] - out[i]));
    cudaFree(device);
    std::printf("WHT roundtrip max_abs=%g\n", error);
    return error < 1e-5f ? 0 : 1;
}
