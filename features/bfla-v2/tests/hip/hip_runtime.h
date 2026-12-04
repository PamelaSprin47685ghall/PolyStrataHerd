#pragma once
#include <herd_gpu/runtime.hpp>
#undef hipGraphInstantiate
#define hipGraphInstantiate(exec, graph, ...) cudaGraphInstantiate(exec, graph, 0)
using hipEvent_t = cudaEvent_t;
#define hipEventCreate cudaEventCreate
#define hipEventDestroy cudaEventDestroy
#define hipEventElapsedTime cudaEventElapsedTime
#define hipEventRecord cudaEventRecord
#define hipEventSynchronize cudaEventSynchronize
#include <cuda.h>
inline cudaError_t herd_cuda_address_range(void** base, size_t* bytes, const void* p) {
    CUdeviceptr start;
    CUresult result = cuMemGetAddressRange(&start, bytes, reinterpret_cast<CUdeviceptr>(p));
    *base = reinterpret_cast<void*>(start);
    return result == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}
#define hipMemGetAddressRange herd_cuda_address_range
#define hipStreamCaptureModeGlobal cudaStreamCaptureModeGlobal
