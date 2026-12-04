#pragma once

// CUDA Driver VMM adapters for the common VmmKvPlane implementation.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

using hipMemGenericAllocationHandle_t = CUmemGenericAllocationHandle;
using hipMemAllocationProp = CUmemAllocationProp;
using hipMemAccessDesc = CUmemAccessDesc;
using hipError_t = cudaError_t;
using hipStream_t = cudaStream_t;
constexpr auto hipSuccess = cudaSuccess;
constexpr auto hipMemcpyDeviceToDevice = cudaMemcpyDeviceToDevice;
constexpr auto hipMemAllocationTypePinned = CU_MEM_ALLOCATION_TYPE_PINNED;
constexpr auto hipMemLocationTypeDevice = CU_MEM_LOCATION_TYPE_DEVICE;
constexpr auto hipMemAccessFlagsProtReadWrite = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
constexpr auto hipMemAllocationGranularityRecommended = CU_MEM_ALLOC_GRANULARITY_RECOMMENDED;
constexpr auto hipMemAllocationGranularityMinimum = CU_MEM_ALLOC_GRANULARITY_MINIMUM;
constexpr auto hipDeviceAttributeVirtualMemoryManagementSupported = CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED;
inline cudaError_t vmm_device_attribute(int* out, CUdevice_attribute attr, int device) { return cuDeviceGetAttribute(out, attr, device) == CUDA_SUCCESS ? cudaSuccess : cudaErrorUnknown; }
#define hipGetDevice cudaGetDevice
#define hipSetDevice cudaSetDevice
#define hipGetLastError cudaGetLastError
#define hipGetErrorString cudaGetErrorString
#define hipDeviceGetAttribute vmm_device_attribute
#define hipMalloc cudaMalloc
#define hipFree cudaFree
#define hipMemsetAsync cudaMemsetAsync
#define hipMemcpyAsync cudaMemcpyAsync
#define hipStreamSynchronize cudaStreamSynchronize
inline cudaError_t vmm_result(CUresult r) { return r == CUDA_SUCCESS ? cudaSuccess : cudaErrorUnknown; }
inline cudaError_t hipMemGetAllocationGranularity(std::size_t* n, const CUmemAllocationProp* p, CUmemAllocationGranularity_flags f) { return vmm_result(cuMemGetAllocationGranularity(n, p, f)); }
inline cudaError_t hipMemAddressReserve(void** p, std::size_t n, std::size_t a, void* requested, unsigned long long flags) { CUdeviceptr d = 0; auto r = cuMemAddressReserve(&d, n, a, reinterpret_cast<CUdeviceptr>(requested), flags); *p = reinterpret_cast<void*>(d); return vmm_result(r); }
inline cudaError_t hipMemAddressFree(void* p, std::size_t n) { return vmm_result(cuMemAddressFree(reinterpret_cast<CUdeviceptr>(p), n)); }
inline cudaError_t hipMemCreate(CUmemGenericAllocationHandle* h, std::size_t n, const CUmemAllocationProp* p, unsigned long long flags) { return vmm_result(cuMemCreate(h, n, p, flags)); }
inline cudaError_t hipMemMap(void* p, std::size_t n, std::size_t offset, CUmemGenericAllocationHandle h, unsigned long long flags) { return vmm_result(cuMemMap(reinterpret_cast<CUdeviceptr>(p), n, offset, h, flags)); }
inline cudaError_t hipMemSetAccess(void* p, std::size_t n, const CUmemAccessDesc* a, std::size_t count) { return vmm_result(cuMemSetAccess(reinterpret_cast<CUdeviceptr>(p), n, a, count)); }
inline cudaError_t hipMemUnmap(void* p, std::size_t n) { return vmm_result(cuMemUnmap(reinterpret_cast<CUdeviceptr>(p), n)); }
inline cudaError_t hipMemRelease(CUmemGenericAllocationHandle h) { return vmm_result(cuMemRelease(h)); }
