#pragma once
#include <cstdint>
#if defined(LEAPQUANT_CUDA)
#include <cuda_runtime_api.h>
#else
#include <hip/hip_runtime_api.h>
#endif

namespace herd::leapquant::gpu {
#if defined(LEAPQUANT_CUDA)
using Error = cudaError_t;
using Stream = cudaStream_t;
#else
using Error = hipError_t;
using Stream = hipStream_t;
#endif
// Reference GPU view of a single scalar-decay head. All pointers are to
// immutable device buffers except the separate output. Buffers must not alias
// each other or output, and remain alive until the supplied stream completes.
// Use checked host packing and finite FP32 input; kernels do not validate
// contents asynchronously. If rank/count is zero, the corresponding pointers
// may be null. K/U and left/right are [term][coordinate] contiguous.
struct View {
  const std::int8_t* residual = nullptr;  // row-major [key,value]
  const float* row_scale = nullptr;
  const float* left = nullptr;
  const float* right = nullptr;
  const float* alpha = nullptr;
  const float* keys = nullptr;
  const float* deltas = nullptr;
  float quant_scale = 0;
  int rows = 0;
  int cols = 0;
  int rank = 0;
  int count = 0;
};
// Both calls are asynchronous and return launch status, not execution status.
// Output and input query sizes must be cols and rows respectively.
Error readout(View, const float* query, float* out, Stream);
Error materialize(View, float* state, Stream);
}  // namespace herd::leapquant::gpu
