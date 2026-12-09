#pragma once
#include <cuda_runtime.h>
using hipError_t = cudaError_t;
using hipStream_t = cudaStream_t;
using hipStreamCaptureStatus = cudaStreamCaptureStatus;
using hipGraph_t = cudaGraph_t;
using hipGraphExec_t = cudaGraphExec_t;
#define hipSuccess cudaSuccess
#define hipErrorInvalidValue cudaErrorInvalidValue
#define hipErrorNoDevice cudaErrorNoDevice
#define hipGetErrorString cudaGetErrorString
#define hipGetLastError cudaGetLastError
#define hipMalloc cudaMalloc
#define hipFree cudaFree
#define hipMemcpy cudaMemcpy
#define hipMemcpyAsync cudaMemcpyAsync
#define hipMemcpyHostToDevice cudaMemcpyHostToDevice
#define hipMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define hipMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define hipMemset cudaMemset
#define hipMemsetAsync cudaMemsetAsync
#define hipDeviceSynchronize cudaDeviceSynchronize
#define hipGetDeviceCount cudaGetDeviceCount
#define hipStreamSynchronize cudaStreamSynchronize
#define hipStreamIsCapturing cudaStreamIsCapturing
#define hipStreamCaptureStatusNone cudaStreamCaptureStatusNone
#define hipStreamCaptureModeGlobal cudaStreamCaptureModeGlobal
#define hipStreamCaptureModeThreadLocal cudaStreamCaptureModeThreadLocal
#define hipStreamCreateWithFlags cudaStreamCreateWithFlags
#define hipStreamNonBlocking cudaStreamNonBlocking
#define hipStreamDestroy cudaStreamDestroy
#define hipStreamBeginCapture cudaStreamBeginCapture
#define hipStreamEndCapture cudaStreamEndCapture
#define hipGraphInstantiate cudaGraphInstantiate
#define hipGraphLaunch cudaGraphLaunch
#define hipGraphDestroy cudaGraphDestroy
#define hipGraphExecDestroy cudaGraphExecDestroy
#ifdef __CUDACC__
#if !defined(__MUSA_BUILD__)
#include <cuda/atomic>
#endif
#if defined(__MUSA_BUILD__)
// MUSA mp_21 has warpSize=128; __activemask() incurs ~18x overhead vs full 32-lane subwarp mask.
#define __shfl_xor(v, lane, width) __shfl_xor_sync(0xffffffffu, v, lane, width)
#define __shfl_down(v, lane, width) __shfl_down_sync(0xffffffffu, v, lane, width)
#define __shfl(v, lane, width) __shfl_sync(0xffffffffu, v, lane, width)
#else
#define __shfl_xor(v, lane, width) __shfl_xor_sync(__activemask(), v, lane, width)
#define __shfl_down(v, lane, width) __shfl_down_sync(__activemask(), v, lane, width)
#define __shfl(v, lane, width) __shfl_sync(__activemask(), v, lane, width)
#endif
__device__ __forceinline__ unsigned leap_arrive(unsigned* p) {
#if defined(__MUSA_BUILD__)
    __threadfence();
    const unsigned prev = atomicAdd(p, 1u);
    __threadfence();
    return prev;
#else
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrival(*p);
    return arrival.fetch_add(1, cuda::memory_order_acq_rel);
#endif
}
#endif
