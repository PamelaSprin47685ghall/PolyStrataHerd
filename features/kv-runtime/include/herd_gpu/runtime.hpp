#pragma once

// Shared runtime vocabulary for the existing HIP kernels. CUDA compilation must
// not transitively include HIP headers; both backends execute the same kernels.
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
using hipError_t = cudaError_t;
using hipStream_t = cudaStream_t;
using hipDeviceProp_t = cudaDeviceProp;
using hipGraph_t = cudaGraph_t;
using hipGraphExec_t = cudaGraphExec_t;
constexpr auto hipStreamNonBlocking = cudaStreamNonBlocking;
constexpr auto hipStreamCaptureModeThreadLocal = cudaStreamCaptureModeThreadLocal;
#define hipStreamCreateWithFlags cudaStreamCreateWithFlags
#define hipStreamBeginCapture cudaStreamBeginCapture
#define hipStreamEndCapture cudaStreamEndCapture
#define hipGraphInstantiate cudaGraphInstantiate
#define hipGraphLaunch cudaGraphLaunch
#define hipGraphExecDestroy cudaGraphExecDestroy
#define hipGraphDestroy cudaGraphDestroy
#define hipGetDevice cudaGetDevice
#define hipGetDeviceProperties cudaGetDeviceProperties
constexpr auto hipSuccess = cudaSuccess;
constexpr auto hipMemcpyHostToDevice = cudaMemcpyHostToDevice;
constexpr auto hipMemcpyDeviceToHost = cudaMemcpyDeviceToHost;
constexpr auto hipMemcpyDeviceToDevice = cudaMemcpyDeviceToDevice;
#if defined(__MUSA_BUILD__)
#define HERD_GPU_TRAP() __trap()
// MUSA mp_21 has warpSize=128; __activemask() incurs ~18x overhead vs full 32-lane subwarp mask.
#define __shfl_xor(value, lane, width) __shfl_xor_sync(0xffffffffu, value, lane, width)
#define __shfl_down(value, lane, width) __shfl_down_sync(0xffffffffu, value, lane, width)
#define __shfl(value, lane, width) __shfl_sync(0xffffffffu, value, lane, width)
#else
#define HERD_GPU_TRAP() asm volatile("trap;")
#define __shfl_xor(value, lane, width) __shfl_xor_sync(__activemask(), value, lane, width)
#define __shfl_down(value, lane, width) __shfl_down_sync(__activemask(), value, lane, width)
#define __shfl(value, lane, width) __shfl_sync(__activemask(), value, lane, width)
#endif
#define hipGetErrorString cudaGetErrorString
#define hipGetLastError cudaGetLastError
#define hipDeviceSynchronize cudaDeviceSynchronize
#define hipMalloc cudaMalloc
#define hipFree cudaFree
#define hipMemcpy cudaMemcpy
#define hipMemcpyAsync cudaMemcpyAsync
#define hipMemset cudaMemset
#define hipMemsetAsync cudaMemsetAsync
#define hipStreamCreate cudaStreamCreate
#define hipStreamDestroy cudaStreamDestroy
#define hipStreamSynchronize cudaStreamSynchronize
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...) \
    kernel<<<grid, block, shared, stream>>>(__VA_ARGS__)
#else
#define HERD_GPU_TRAP() __builtin_trap()
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif
