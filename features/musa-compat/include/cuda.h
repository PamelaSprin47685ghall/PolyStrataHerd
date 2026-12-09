#pragma once

#include <musa.h>

using CUresult = MUresult;
using CUdevice = MUdevice;
using CUdeviceptr = MUdeviceptr;
using CUstream = MUstream;
using CUevent = MUevent;
using CUdevice_attribute = MUdevice_attribute;
using CUmemGenericAllocationHandle = MUmemGenericAllocationHandle;
using CUmemAllocationProp = MUmemAllocationProp;
using CUmemAllocationType = MUmemAllocationType;
using CUmemLocation = MUmemLocation;
using CUmemLocationType = MUmemLocationType;
using CUmemAccessDesc = MUmemAccessDesc;
using CUmemAccess_flags = MUmemAccess_flags;
using CUmemAllocationGranularity_flags = MUmemAllocationGranularity_flags;
using CUmemAllocationHandleType = MUmemAllocationHandleType;
using CUstreamWaitValue_flags = MUstreamWaitValue_flags;

constexpr CUresult CUDA_SUCCESS = MUSA_SUCCESS;
constexpr CUresult CUDA_ERROR_INVALID_VALUE = MUSA_ERROR_INVALID_VALUE;
constexpr CUresult CUDA_ERROR_OUT_OF_MEMORY = MUSA_ERROR_OUT_OF_MEMORY;
constexpr CUresult CUDA_ERROR_NOT_SUPPORTED = MUSA_ERROR_NOT_SUPPORTED;
constexpr CUresult CUDA_ERROR_UNKNOWN = MUSA_ERROR_UNKNOWN;

constexpr CUdevice_attribute CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED =
    MU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED;
constexpr CUdevice_attribute CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED =
    MU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED;
constexpr CUdevice_attribute CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID = MU_DEVICE_ATTRIBUTE_HOST_NUMA_ID;

constexpr CUmemAllocationType CU_MEM_ALLOCATION_TYPE_PINNED = MU_MEM_ALLOCATION_TYPE_PINNED;
constexpr CUmemLocationType CU_MEM_LOCATION_TYPE_DEVICE = MU_MEM_LOCATION_TYPE_DEVICE;
constexpr CUmemLocationType CU_MEM_LOCATION_TYPE_HOST = MU_MEM_LOCATION_TYPE_HOST;
constexpr CUmemLocationType CU_MEM_LOCATION_TYPE_HOST_NUMA = MU_MEM_LOCATION_TYPE_HOST_NUMA;

constexpr CUmemAccess_flags CU_MEM_ACCESS_FLAGS_PROT_NONE = MU_MEM_ACCESS_FLAGS_PROT_NONE;
constexpr CUmemAccess_flags CU_MEM_ACCESS_FLAGS_PROT_READ = MU_MEM_ACCESS_FLAGS_PROT_READ;
constexpr CUmemAccess_flags CU_MEM_ACCESS_FLAGS_PROT_READWRITE = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;

constexpr CUmemAllocationGranularity_flags CU_MEM_ALLOC_GRANULARITY_MINIMUM = MU_MEM_ALLOC_GRANULARITY_MINIMUM;
constexpr CUmemAllocationGranularity_flags CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = MU_MEM_ALLOC_GRANULARITY_RECOMMENDED;

constexpr CUmemAllocationHandleType CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
constexpr CUstreamWaitValue_flags CU_STREAM_WAIT_VALUE_GEQ = MU_STREAM_WAIT_VALUE_GEQ;

inline CUresult cuInit(unsigned int flags) { return muInit(flags); }
inline CUresult cuDeviceGet(CUdevice* dev, int ordinal) { return muDeviceGet(dev, ordinal); }
inline CUresult cuDeviceGetAttribute(int* pi, CUdevice_attribute attrib, CUdevice dev) {
    return muDeviceGetAttribute(pi, attrib, dev);
}
inline CUresult cuGetErrorName(CUresult error, const char** pStr) { return muGetErrorName(error, pStr); }
inline CUresult cuGetErrorString(CUresult error, const char** pStr) { return muGetErrorString(error, pStr); }

inline CUresult cuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp* prop,
                                              CUmemAllocationGranularity_flags option) {
    return muMemGetAllocationGranularity(granularity, prop, option);
}
inline CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size, const CUmemAllocationProp* prop,
                            unsigned long long flags) {
    return muMemCreate(handle, size, prop, flags);
}
inline CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment, CUdeviceptr addr,
                                    unsigned long long flags) {
    return muMemAddressReserve(ptr, size, alignment, addr, flags);
}
inline CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle,
                         unsigned long long flags) {
    return muMemMap(ptr, size, offset, handle, flags);
}
inline CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count) {
    return muMemSetAccess(ptr, size, desc, count);
}
inline CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) { return muMemUnmap(ptr, size); }
inline CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) { return muMemAddressFree(ptr, size); }
inline CUresult cuMemRelease(CUmemGenericAllocationHandle handle) { return muMemRelease(handle); }
inline CUresult cuMemGetAddressRange(CUdeviceptr* pbase, size_t* psize, CUdeviceptr dptr) {
    return muMemGetAddressRange(pbase, psize, dptr);
}
inline CUresult cuMemExportToShareableHandle(void* shareableHandle, CUmemGenericAllocationHandle handle,
                                             CUmemAllocationHandleType handleType, unsigned long long flags) {
    return muMemExportToShareableHandle(shareableHandle, handle, handleType, flags);
}
inline CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle* handle, void* osHandle,
                                               CUmemAllocationHandleType shHandleType) {
    return muMemImportFromShareableHandle(handle, osHandle, shHandleType);
}
inline CUresult cuStreamWaitValue32(CUstream stream, CUdeviceptr addr, uint32_t value, unsigned int flags) {
    return muStreamWaitValue32(stream, addr, value, flags);
}
inline CUresult cuStreamWriteValue32(CUstream stream, CUdeviceptr addr, uint32_t value, unsigned int flags) {
    return muStreamWriteValue32(stream, addr, value, flags);
}
