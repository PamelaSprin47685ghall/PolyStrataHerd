#include "leapquant/gpu.hpp"
#if defined(LEAPQUANT_CUDA)
#include "cuda_compat.hpp"
#else
#include <hip/hip_runtime.h>
#endif
#include <cmath>

namespace herd::leapquant::gpu {
namespace {
constexpr int kRank = 8, kCount = 64, kBlock = 128;
bool valid(const View& v) {
  return v.rows >= 1 && v.rows <= 256 && v.cols >= 1 && v.cols <= 256 &&
      v.rank >= 0 && v.rank <= kRank && v.count >= 0 && v.count <= kCount &&
      std::isfinite(v.quant_scale) && v.quant_scale > 0 && v.residual && v.row_scale &&
      (!v.rank || (v.left && v.right)) && (!v.count || (v.alpha && v.keys && v.deltas));
}
__device__ float compute_dot(const float* a, const float* b, int n) {
  float out = 0;
  for (int i = 0; i < n; ++i) out = fmaf(a[i], b[i], out);
  return out;
}
__device__ float weights_of(const View& v, float* suffix) {
  float base = 1;
  for (int t = v.count - 1; t >= 0; --t) {
    suffix[t] = base;
    base *= v.alpha[t];
  }
  return base;
}
__global__ void read_kernel(View v, const float* x, float* out) {
  __shared__ float suffix[kCount], base, coeff[kCount + kRank];
  const int tid = threadIdx.x;
  if (tid == 0) base = weights_of(v, suffix);
  __syncthreads();
  if (tid < v.count) {
    const float weight = suffix[tid];
    coeff[tid] = weight == 0 ? 0 : weight * compute_dot(x, v.keys + tid * v.rows, v.rows);
  } else if (tid < v.count + v.rank) {
    coeff[tid] = base == 0 ? 0 : base * compute_dot(x, v.left + (tid - v.count) * v.rows, v.rows);
  }
  __syncthreads();
  for (int j = tid; j < v.cols; j += blockDim.x) {
    float y = 0;
    if (base != 0) {
      for (int i = 0; i < v.rows; ++i) {
        const float r = (float(v.residual[i * v.cols + j]) * v.quant_scale) * v.row_scale[i];
        y = fmaf(x[i] * base, r, y);
      }
    }
    for (int k = 0; k < v.rank; ++k) y = fmaf(coeff[v.count + k], v.right[k * v.cols + j], y);
    for (int t = v.count - 1; t >= 0; --t) y = fmaf(coeff[t], v.deltas[t * v.cols + j], y);
    out[j] = y;
  }
}
__global__ void materialize_kernel(View v, float* dst) {
  __shared__ float suffix[kCount], base;
  if (threadIdx.x == 0) base = weights_of(v, suffix);
  __syncthreads();
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= v.rows * v.cols) return;
  const int i = p / v.cols, j = p % v.cols;
  float x = 0;
  if (base != 0) {
    x = (float(v.residual[p]) * v.quant_scale) * (v.row_scale[i] * base);
    for (int k = 0; k < v.rank; ++k)
      x = fmaf(base * v.left[k * v.rows + i], v.right[k * v.cols + j], x);
  }
  for (int t = v.count - 1; t >= 0; --t)
    x = fmaf(suffix[t] * v.keys[t * v.rows + i], v.deltas[t * v.cols + j], x);
  dst[p] = x;
}
}  // namespace
hipError_t readout(View v, const float* query, float* out, hipStream_t stream) {
  if (!valid(v) || !query || !out || query == out) return hipErrorInvalidValue;
  read_kernel<<<1, kBlock, 0, stream>>>(v, query, out);
  return hipGetLastError();
}
hipError_t materialize(View v, float* dst, hipStream_t stream) {
  if (!valid(v) || !dst) return hipErrorInvalidValue;
  const int blocks = (v.rows * v.cols + kBlock - 1) / kBlock;
  materialize_kernel<<<blocks, kBlock, 0, stream>>>(v, dst);
  return hipGetLastError();
}
}  // namespace herd::leapquant::gpu
