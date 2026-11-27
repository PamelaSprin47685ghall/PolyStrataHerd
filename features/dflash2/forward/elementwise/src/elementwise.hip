#include <dflash2/elementwise_gpu.hpp>

#include <hip/hip_runtime.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace herd::dflash2::gpu {
namespace {

void check(const hipError_t error, const char* what) {
    if (error != hipSuccess)
        throw std::runtime_error(std::string("DFlash2 elementwise: ") + what + ": " +
                                 hipGetErrorString(error));
}

hipStream_t as_stream(void* stream) { return reinterpret_cast<hipStream_t>(stream); }

int64_t span(std::size_t count) {
    if (count > std::size_t(std::numeric_limits<int64_t>::max()))
        throw std::invalid_argument("DFlash2 elementwise: count out of range");
    return int64_t(count);
}

}  // namespace

// The kernels have external linkage on purpose: an anonymous-namespace
// __global__ keeps hidden visibility and its host stub then fails to launch.

// One block per (row, head) pair. Double accumulation matches the CPU
// reference; the block reduction is a fixed tree, so results are deterministic.
__global__ void rms_norm_kernel(float* x, const float* weight, int dim, float eps) {
    const int64_t block = int64_t(blockIdx.x);
    float* p = x + block * dim;
    __shared__ double shared[256];
    double square = 0.0;
    for (int i = int(threadIdx.x); i < dim; i += int(blockDim.x)) {
        const double v = double(p[i]);
        square += v * v;
    }
    shared[threadIdx.x] = square;
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (int(threadIdx.x) < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    const double variance = shared[0] / double(dim);
    const double scale = variance + double(eps) > 0.0 ? 1.0 / sqrt(variance + double(eps)) : 0.0;
    for (int i = int(threadIdx.x); i < dim; i += int(blockDim.x))
        p[i] = float(double(p[i]) * scale * double(weight[i]));
}

__global__ void swiglu_kernel(float* gate, const float* up, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(blockDim.x) * gridDim.x) {
        const float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void add_kernel(float* dst, const float* src, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(blockDim.x) * gridDim.x)
        dst[i] += src[i];
}

// The in-place kernel above, with the destination split from the source. The
// reduction, its tree order and the scale expression are copied line for line: a
// caller that normalizes out of a residual buffer must get the same bits it would
// have got from the in-place entry.
__global__ void rms_norm_into_kernel(const float* x, float* out, const float* weight, int dim, float eps) {
    const int64_t block = int64_t(blockIdx.x);
    const float* p = x + block * dim;
    float* q = out + block * dim;
    __shared__ double shared[256];
    double square = 0.0;
    for (int i = int(threadIdx.x); i < dim; i += int(blockDim.x)) {
        const double v = double(p[i]);
        square += v * v;
    }
    shared[threadIdx.x] = square;
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (int(threadIdx.x) < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    const double variance = shared[0] / double(dim);
    const double scale = variance + double(eps) > 0.0 ? 1.0 / sqrt(variance + double(eps)) : 0.0;
    for (int i = int(threadIdx.x); i < dim; i += int(blockDim.x))
        q[i] = float(double(p[i]) * scale * double(weight[i]));
}

void rms_norm_heads(float* x, int rows, int heads, int dim, const float* weight, float eps,
                    void* stream) {
    if (rows < 0 || heads <= 0 || dim <= 0)
        throw std::invalid_argument("DFlash2 elementwise: invalid rms_norm shape");
    if (!(eps >= 0.0f) || !std::isfinite(eps))
        throw std::invalid_argument("DFlash2 elementwise: invalid eps");
    if (rows == 0) return;
    if (!x) throw std::invalid_argument("DFlash2 elementwise: null x");
    if (!weight) throw std::invalid_argument("DFlash2 elementwise: null weight");
    const int threads = 256;
    hipLaunchKernelGGL(rms_norm_kernel, dim3(unsigned(int64_t(rows) * heads)), dim3(unsigned(threads)),
                       0, as_stream(stream), x, weight, dim, eps);
    check(hipGetLastError(), "rms_norm launch");
}

void rms_norm_heads_into(const float* x, float* out, int rows, int heads, int dim,
                         const float* weight, float eps, void* stream) {
    if (rows < 0 || heads <= 0 || dim <= 0)
        throw std::invalid_argument("DFlash2 elementwise: invalid rms_norm shape");
    if (!(eps >= 0.0f) || !std::isfinite(eps))
        throw std::invalid_argument("DFlash2 elementwise: invalid eps");
    if (rows == 0) return;
    if (!x) throw std::invalid_argument("DFlash2 elementwise: null x");
    if (!out) throw std::invalid_argument("DFlash2 elementwise: null out");
    if (!weight) throw std::invalid_argument("DFlash2 elementwise: null weight");
    const int threads = 256;
    hipLaunchKernelGGL(rms_norm_into_kernel, dim3(unsigned(int64_t(rows) * heads)), dim3(unsigned(threads)),
                       0, as_stream(stream), x, out, weight, dim, eps);
    check(hipGetLastError(), "rms_norm launch");
}

void swiglu(float* gate, const float* up, std::size_t count, void* stream) {
    const int64_t n = span(count);
    if (n == 0) return;
    if (!gate || !up) throw std::invalid_argument("DFlash2 elementwise: null swiglu operand");
    const int threads = 256;
    const int64_t blocks = (n + threads - 1) / threads;
    hipLaunchKernelGGL(swiglu_kernel, dim3(unsigned(blocks < 65535 ? blocks : 65535)), dim3(threads),
                       0, as_stream(stream), gate, up, n);
    check(hipGetLastError(), "swiglu launch");
}

void add_inplace(float* dst, const float* src, std::size_t count, void* stream) {
    const int64_t n = span(count);
    if (n == 0) return;
    if (!dst || !src) throw std::invalid_argument("DFlash2 elementwise: null residual operand");
    const int threads = 256;
    const int64_t blocks = (n + threads - 1) / threads;
    hipLaunchKernelGGL(add_kernel, dim3(unsigned(blocks < 65535 ? blocks : 65535)), dim3(threads),
                       0, as_stream(stream), dst, src, n);
    check(hipGetLastError(), "add launch");
}

}  // namespace herd::dflash2::gpu
