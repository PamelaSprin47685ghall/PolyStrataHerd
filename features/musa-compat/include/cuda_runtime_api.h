#pragma once

#include <musa_runtime_api.h>
#include <library_types.h>

#if !defined(__MUSACC_RTC__)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#endif

#ifndef CUDART_VERSION
#define CUDART_VERSION 12000
#endif

using cudaError_t = musaError_t;
using cudaStream_t = musaStream_t;
using cudaEvent_t = musaEvent_t;
using cudaGraph_t = musaGraph_t;
using cudaGraphExec_t = musaGraphExec_t;
using cudaGraphNode_t = musaGraphNode_t;
using cudaGraphNodeType = enum musaGraphNodeType;
using cudaGraphEdgeData = musaGraphEdgeData_st;
using cudaGraphDependencyType = musaGraphDependencyType;
using cudaGraphExecUpdateResult = enum musaGraphExecUpdateResult;
using cudaGraphExecUpdateResultInfo = musaGraphExecUpdateResultInfo;
using cudaDeviceProp = struct musaDeviceProp;
using cudaDeviceAttr = enum musaDeviceAttr;
using cudaDeviceP2PAttr = enum musaDeviceP2PAttr;
using cudaFuncAttributes = struct musaFuncAttributes;
using cudaFuncAttribute = enum musaFuncAttribute;
using cudaFuncCache = enum musaFuncCache;
using cudaSharedMemConfig = enum musaSharedMemConfig;
using cudaLimit = enum musaLimit;
using cudaMemcpyKind = enum musaMemcpyKind;
using cudaMemoryType = enum musaMemoryType;
using cudaPointerAttributes = struct musaPointerAttributes;
using cudaStreamCaptureMode = enum musaStreamCaptureMode;
using cudaStreamCaptureStatus = enum musaStreamCaptureStatus;
using cudaDriverEntryPointQueryResult = enum musaDriverEntryPointQueryResult;
using cudaAccessProperty = enum musaAccessProperty;
using cudaLaunchConfig_t = musaLaunchConfig_t;
using cudaLaunchAttribute = musaLaunchAttribute;
using cudaLaunchAttributeID = enum musaLaunchAttributeID;

constexpr cudaError_t cudaSuccess = musaSuccess;
constexpr cudaError_t cudaErrorInvalidValue = musaErrorInvalidValue;
constexpr cudaError_t cudaErrorMemoryAllocation = musaErrorMemoryAllocation;
constexpr cudaError_t cudaErrorInitializationError = musaErrorInitializationError;
constexpr cudaError_t cudaErrorInvalidDeviceFunction = musaErrorInvalidDeviceFunction;
constexpr cudaError_t cudaErrorNoDevice = musaErrorNoDevice;
constexpr cudaError_t cudaErrorInvalidDevice = musaErrorInvalidDevice;
constexpr cudaError_t cudaErrorNotReady = musaErrorNotReady;
constexpr cudaError_t cudaErrorPeerAccessAlreadyEnabled = musaErrorPeerAccessAlreadyEnabled;
constexpr cudaError_t cudaErrorPeerAccessNotEnabled = musaErrorPeerAccessNotEnabled;
constexpr cudaError_t cudaErrorNotSupported = musaErrorNotSupported;
constexpr cudaError_t cudaErrorStreamCaptureUnsupported = musaErrorStreamCaptureUnsupported;
constexpr cudaError_t cudaErrorGraphExecUpdateFailure = musaErrorGraphExecUpdateFailure;
constexpr cudaError_t cudaErrorSymbolNotFound = musaErrorSymbolNotFound;
constexpr cudaError_t cudaErrorUnknown = musaErrorUnknown;

#ifndef cudaStreamLegacy
#define cudaStreamLegacy musaStreamLegacy
#endif
#ifndef cudaStreamPerThread
#define cudaStreamPerThread musaStreamPerThread
#endif

constexpr cudaMemcpyKind cudaMemcpyHostToHost = musaMemcpyHostToHost;
constexpr cudaMemcpyKind cudaMemcpyHostToDevice = musaMemcpyHostToDevice;
constexpr cudaMemcpyKind cudaMemcpyDeviceToHost = musaMemcpyDeviceToHost;
constexpr cudaMemcpyKind cudaMemcpyDeviceToDevice = musaMemcpyDeviceToDevice;
constexpr cudaMemcpyKind cudaMemcpyDefault = musaMemcpyDefault;

constexpr cudaMemoryType cudaMemoryTypeUnregistered = musaMemoryTypeUnregistered;
constexpr cudaMemoryType cudaMemoryTypeHost = musaMemoryTypeHost;
constexpr cudaMemoryType cudaMemoryTypeDevice = musaMemoryTypeDevice;
constexpr cudaMemoryType cudaMemoryTypeManaged = musaMemoryTypeManaged;

constexpr cudaStreamCaptureMode cudaStreamCaptureModeGlobal = musaStreamCaptureModeGlobal;
constexpr cudaStreamCaptureMode cudaStreamCaptureModeThreadLocal = musaStreamCaptureModeThreadLocal;
constexpr cudaStreamCaptureMode cudaStreamCaptureModeRelaxed = musaStreamCaptureModeRelaxed;
constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusNone = musaStreamCaptureStatusNone;
constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusActive = musaStreamCaptureStatusActive;
constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusInvalidated = musaStreamCaptureStatusInvalidated;
constexpr cudaLaunchAttributeID cudaLaunchAttributeClusterDimension = musaLaunchAttributeClusterDimension;
constexpr cudaLaunchAttributeID cudaLaunchAttributeProgrammaticStreamSerialization = musaLaunchAttributeProgrammaticStreamSerialization;

constexpr cudaDriverEntryPointQueryResult cudaDriverEntryPointSuccess = musaDriverEntryPointSuccess;
constexpr cudaDriverEntryPointQueryResult cudaDriverEntryPointSymbolNotFound = musaDriverEntryPointSymbolNotFound;
constexpr cudaDriverEntryPointQueryResult cudaDriverEntryPointVersionNotSufficent = musaDriverEntryPointVersionNotSufficent;

constexpr cudaFuncAttribute cudaFuncAttributeMaxDynamicSharedMemorySize = musaFuncAttributeMaxDynamicSharedMemorySize;
constexpr cudaFuncAttribute cudaFuncAttributePreferredSharedMemoryCarveout = musaFuncAttributePreferredSharedMemoryCarveout;

constexpr cudaAccessProperty cudaAccessPropertyStreaming = musaAccessPropertyStreaming;
constexpr cudaAccessProperty cudaAccessPropertyPersisting = musaAccessPropertyPersisting;

constexpr cudaGraphNodeType cudaGraphNodeTypeKernel = musaGraphNodeTypeKernel;
constexpr cudaGraphNodeType cudaGraphNodeTypeMemcpy = musaGraphNodeTypeMemcpy;
constexpr cudaGraphNodeType cudaGraphNodeTypeMemset = musaGraphNodeTypeMemset;
constexpr cudaGraphDependencyType cudaGraphDependencyTypeDefault = musaGraphDependencyTypeDefault;
constexpr cudaGraphDependencyType cudaGraphDependencyTypeProgrammatic = musaGraphDependencyTypeProgrammatic;
constexpr cudaGraphExecUpdateResult cudaGraphExecUpdateSuccess = musaGraphExecUpdateSuccess;

constexpr cudaDeviceAttr cudaDevAttrMaxThreadsPerBlock = musaDevAttrMaxThreadsPerBlock;
constexpr cudaDeviceAttr cudaDevAttrMaxSharedMemoryPerBlock = musaDevAttrMaxSharedMemoryPerBlock;
constexpr cudaDeviceAttr cudaDevAttrWarpSize = musaDevAttrWarpSize;
constexpr cudaDeviceAttr cudaDevAttrClockRate = musaDevAttrClockRate;
constexpr cudaDeviceAttr cudaDevAttrMultiProcessorCount = musaDevAttrMultiProcessorCount;
constexpr cudaDeviceAttr cudaDevAttrIntegrated = musaDevAttrIntegrated;
constexpr cudaDeviceAttr cudaDevAttrCanMapHostMemory = musaDevAttrCanMapHostMemory;
constexpr cudaDeviceAttr cudaDevAttrMemoryClockRate = musaDevAttrMemoryClockRate;
constexpr cudaDeviceAttr cudaDevAttrGlobalMemoryBusWidth = musaDevAttrGlobalMemoryBusWidth;
constexpr cudaDeviceAttr cudaDevAttrL2CacheSize = musaDevAttrL2CacheSize;
constexpr cudaDeviceAttr cudaDevAttrUnifiedAddressing = musaDevAttrUnifiedAddressing;
constexpr cudaDeviceAttr cudaDevAttrComputeCapabilityMajor = musaDevAttrComputeCapabilityMajor;
constexpr cudaDeviceAttr cudaDevAttrComputeCapabilityMinor = musaDevAttrComputeCapabilityMinor;
constexpr cudaDeviceAttr cudaDevAttrMaxSharedMemoryPerMultiprocessor = musaDevAttrMaxSharedMemoryPerMultiprocessor;
constexpr cudaDeviceAttr cudaDevAttrCooperativeLaunch = musaDevAttrCooperativeLaunch;
constexpr cudaDeviceAttr cudaDevAttrMaxSharedMemoryPerBlockOptin = musaDevAttrMaxSharedMemoryPerBlockOptin;
constexpr cudaDeviceAttr cudaDevAttrReservedSharedMemoryPerBlock = musaDevAttrReservedSharedMemoryPerBlock;
constexpr cudaDeviceAttr cudaDevAttrMaxAccessPolicyWindowSize = musaDevAttrMaxAccessPolicyWindowSize;
constexpr cudaDeviceAttr cudaDevAttrMaxPersistingL2CacheSize = musaDevAttrMaxPersistingL2CacheSize;
constexpr cudaDeviceAttr cudaDevAttrCanUseHostPointerForRegisteredMem = musaDevAttrCanUseHostPointerForRegisteredMem;

constexpr cudaDeviceP2PAttr cudaDevP2PAttrPerformanceRank = musaDevP2PAttrPerformanceRank;
constexpr cudaDeviceP2PAttr cudaDevP2PAttrAccessSupported = musaDevP2PAttrAccessSupported;
constexpr cudaDeviceP2PAttr cudaDevP2PAttrNativeAtomicSupported = musaDevP2PAttrNativeAtomicSupported;

#ifndef cudaStreamDefault
#define cudaStreamDefault musaStreamDefault
#define cudaStreamNonBlocking musaStreamNonBlocking
#define cudaEventDefault musaEventDefault
#define cudaEventBlockingSync musaEventBlockingSync
#define cudaEventDisableTiming musaEventDisableTiming
#define cudaHostAllocDefault musaHostAllocDefault
#define cudaHostAllocPortable musaHostAllocPortable
#define cudaHostAllocMapped musaHostAllocMapped
#define cudaHostAllocWriteCombined musaHostAllocWriteCombined
#define cudaHostRegisterDefault musaHostRegisterDefault
#define cudaHostRegisterPortable musaHostRegisterPortable
#define cudaHostRegisterMapped musaHostRegisterMapped
#define cudaHostRegisterReadOnly musaHostRegisterReadOnly
#define cudaMemAttachGlobal musaMemAttachGlobal
#define cudaDeviceScheduleSpin musaDeviceScheduleSpin
#define cudaDeviceScheduleYield musaDeviceScheduleYield
#define cudaDeviceScheduleBlockingSync musaDeviceScheduleBlockingSync
#define cudaDeviceMapHost musaDeviceMapHost
#define cudaEnableDefault musaEnableDefault
#define cudaGraphInstantiateFlagUseNodePriority musaGraphInstantiateFlagUseNodePriority
#endif

inline cudaError_t cudaGetLastError() { return musaGetLastError(); }
inline cudaError_t cudaPeekAtLastError() { return musaPeekAtLastError(); }
inline const char* cudaGetErrorName(cudaError_t err) { return musaGetErrorName(err); }
inline const char* cudaGetErrorString(cudaError_t err) { return musaGetErrorString(err); }
inline cudaError_t cudaDriverGetVersion(int* ver) { return musaDriverGetVersion(ver); }

inline cudaError_t cudaGetDevice(int* dev) { return musaGetDevice(dev); }
inline cudaError_t cudaSetDevice(int dev) { return musaSetDevice(dev); }
inline cudaError_t cudaGetDeviceCount(int* count) { return musaGetDeviceCount(count); }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int dev) {
    const cudaError_t e = musaGetDeviceProperties(prop, dev);
    if (e == cudaSuccess && prop && prop->major < 6) {
        prop->major = 7;
        prop->minor = 5;
    }
    return e;
}
inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int dev) {
    const cudaError_t e = musaDeviceGetAttribute(val, attr, dev);
    if (e == cudaSuccess && val && (attr == cudaDevAttrComputeCapabilityMajor || attr == cudaDevAttrComputeCapabilityMinor)) {
        int maj = 0;
        if (musaDeviceGetAttribute(&maj, musaDevAttrComputeCapabilityMajor, dev) == musaSuccess && maj < 6) {
            *val = (attr == cudaDevAttrComputeCapabilityMajor) ? 7 : 5;
        }
    }
    return e;
}
inline cudaError_t cudaDeviceGetP2PAttribute(int* val, cudaDeviceP2PAttr attr, int src, int dst) { return musaDeviceGetP2PAttribute(val, attr, src, dst); }
inline cudaError_t cudaDeviceCanAccessPeer(int* can, int dev, int peer) { return musaDeviceCanAccessPeer(can, dev, peer); }
inline cudaError_t cudaDeviceEnablePeerAccess(int peer, unsigned int flags) { return musaDeviceEnablePeerAccess(peer, flags); }
inline cudaError_t cudaDeviceDisablePeerAccess(int peer) { return musaDeviceDisablePeerAccess(peer); }
inline cudaError_t cudaDeviceGetPCIBusId(char* pci, int len, int dev) { return musaDeviceGetPCIBusId(pci, len, dev); }
inline cudaError_t cudaDeviceGetLimit(size_t* val, cudaLimit limit) { return musaDeviceGetLimit(val, limit); }
inline cudaError_t cudaDeviceSetLimit(cudaLimit limit, size_t val) { return musaDeviceSetLimit(limit, val); }
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* least, int* greatest) { return musaDeviceGetStreamPriorityRange(least, greatest); }
inline cudaError_t cudaDeviceSynchronize() { return musaDeviceSynchronize(); }

inline cudaError_t cudaMalloc(void** p, size_t bytes) { return musaMalloc(p, bytes); }
template <class T>
inline cudaError_t cudaMalloc(T** p, size_t bytes) { return musaMalloc(reinterpret_cast<void**>(p), bytes); }
inline cudaError_t cudaFree(void* p) { return musaFree(p); }
inline cudaError_t cudaMallocHost(void** p, size_t bytes) { return musaMallocHost(p, bytes); }
template <class T>
inline cudaError_t cudaMallocHost(T** p, size_t bytes) { return musaMallocHost(reinterpret_cast<void**>(p), bytes); }
inline cudaError_t cudaHostAlloc(void** p, size_t bytes, unsigned int flags = 0) { return musaHostAlloc(p, bytes, flags); }
template <class T>
inline cudaError_t cudaHostAlloc(T** p, size_t bytes, unsigned int flags = 0) { return musaHostAlloc(reinterpret_cast<void**>(p), bytes, flags); }
inline cudaError_t cudaFreeHost(void* p) { return musaFreeHost(p); }
inline cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                                size_t width, size_t height, cudaMemcpyKind kind) {
    return musaMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}
inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t st = nullptr) {
    return musaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, st);
}
inline cudaError_t cudaMallocManaged(void** p, size_t bytes, unsigned int flags = cudaMemAttachGlobal) { return musaMallocManaged(p, bytes, flags); }
inline cudaError_t cudaHostRegister(void* p, size_t bytes, unsigned int flags) { return musaHostRegister(p, bytes, flags); }
inline cudaError_t cudaHostUnregister(void* p) { return musaHostUnregister(p); }
inline cudaError_t cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned int flags = 0) {
    return musaHostGetDevicePointer(pDevice, pHost, flags);
}
template <class T>
inline cudaError_t cudaHostGetDevicePointer(T** pDevice, void* pHost, unsigned int flags = 0) {
    return musaHostGetDevicePointer(reinterpret_cast<void**>(pDevice), pHost, flags);
}
inline cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) { return musaMemGetInfo(free_bytes, total_bytes); }
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) { return musaMemcpy(dst, src, bytes, kind); }
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t st = nullptr) { return musaMemcpyAsync(dst, src, bytes, kind, st); }
inline cudaError_t cudaMemset(void* p, int val, size_t bytes) { return musaMemset(p, val, bytes); }
inline cudaError_t cudaMemsetAsync(void* p, int val, size_t bytes, cudaStream_t st = nullptr) { return musaMemsetAsync(p, val, bytes, st); }
inline cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attr, const void* ptr) { return musaPointerGetAttributes(attr, ptr); }
inline cudaError_t cudaGetSymbolAddress(void** devPtr, const void* symbol) { return musaGetSymbolAddress(devPtr, symbol); }

inline cudaError_t cudaStreamCreate(cudaStream_t* st) { return musaStreamCreate(st); }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* st, unsigned int flags) { return musaStreamCreateWithFlags(st, flags); }
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* st, unsigned int flags, int priority) {
    return musaStreamCreateWithPriority(st, flags, priority);
}
inline cudaError_t cudaStreamDestroy(cudaStream_t st) { return musaStreamDestroy(st); }
inline cudaError_t cudaStreamSynchronize(cudaStream_t st) { return musaStreamSynchronize(st); }
inline cudaError_t cudaStreamQuery(cudaStream_t st) { return musaStreamQuery(st); }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t st, cudaEvent_t ev, unsigned int flags = 0) { return musaStreamWaitEvent(st, ev, flags); }
#if !defined(__MUSACC_RTC__)
struct HerdMusaTp2GraphHooks {
    void (*on_begin_capture)(void* stream0) noexcept = nullptr;
    void (*on_end_capture)(void* stream0, void* graph0) noexcept = nullptr;
    void (*on_instantiate)(void* graph0, void* exec0) noexcept = nullptr;
    void (*on_launch)(void* exec0, void* stream0) noexcept = nullptr;
    void (*on_destroy_graph)(void* graph0) noexcept = nullptr;
    void (*on_destroy_exec)(void* exec0) noexcept = nullptr;
};
inline HerdMusaTp2GraphHooks& herd_musa_tp2_graph_hooks() noexcept {
    static HerdMusaTp2GraphHooks hooks{};
    return hooks;
}
#endif

inline cudaError_t cudaStreamBeginCapture(cudaStream_t st, cudaStreamCaptureMode mode) {
    cudaError_t err = musaStreamBeginCapture(st, mode);
#if !defined(__MUSACC_RTC__)
    if (err == cudaSuccess) {
        if (auto fn = herd_musa_tp2_graph_hooks().on_begin_capture) fn(static_cast<void*>(st));
    }
#endif
    return err;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t st, cudaGraph_t* g) {
    cudaError_t err = musaStreamEndCapture(st, g);
#if !defined(__MUSACC_RTC__)
    if (auto fn = herd_musa_tp2_graph_hooks().on_end_capture) {
        fn(static_cast<void*>(st), (err == cudaSuccess && g) ? static_cast<void*>(*g) : nullptr);
    }
#endif
    return err;
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t st, cudaStreamCaptureStatus* status) { return musaStreamIsCapturing(st, status); }
inline cudaError_t cudaRuntimeGetVersion(int* version) { return musaRuntimeGetVersion(version); }

inline cudaError_t cudaEventCreate(cudaEvent_t* ev) { return musaEventCreate(ev); }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned int flags) { return musaEventCreateWithFlags(ev, flags); }
inline cudaError_t cudaEventRecord(cudaEvent_t ev, cudaStream_t st = nullptr) { return musaEventRecord(ev, st); }
inline cudaError_t cudaEventSynchronize(cudaEvent_t ev) { return musaEventSynchronize(ev); }
inline cudaError_t cudaEventQuery(cudaEvent_t ev) { return musaEventQuery(ev); }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) { return musaEventElapsedTime(ms, start, end); }
inline cudaError_t cudaEventDestroy(cudaEvent_t ev) { return musaEventDestroy(ev); }

inline cudaError_t cudaFuncSetAttribute(const void* fn, cudaFuncAttribute attr, int val) { return musaFuncSetAttribute(fn, attr, val); }
template <typename T>
inline cudaError_t cudaFuncSetAttribute(T* fn, cudaFuncAttribute attr, int val) {
    return musaFuncSetAttribute(reinterpret_cast<const void*>(fn), attr, val);
}
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void* fn) { return musaFuncGetAttributes(attr, fn); }
template <typename T>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, T* fn) {
    return musaFuncGetAttributes(attr, reinterpret_cast<const void*>(fn));
}
inline cudaError_t cudaFuncGetName(const char** name, const void* fn) { return musaFuncGetName(name, fn); }
inline cudaError_t cudaOccupancyMaxActiveClusters(int* numClusters, const void* fn, const cudaLaunchConfig_t* cfg) {
    return musaOccupancyMaxActiveClusters(numClusters, fn, cfg);
}
template <typename T>
inline cudaError_t cudaOccupancyMaxActiveClusters(int* numClusters, T* fn, const cudaLaunchConfig_t* cfg) {
    return musaOccupancyMaxActiveClusters(numClusters, reinterpret_cast<const void*>(fn), cfg);
}
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, const void* fn, int blockSize, size_t dynamicSMemSize) {
    return musaOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, fn, blockSize, dynamicSMemSize);
}
template <typename T>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, T* fn, int blockSize, size_t dynamicSMemSize) {
    return musaOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, reinterpret_cast<const void*>(fn), blockSize, dynamicSMemSize);
}

inline cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim,
                                    void** args, size_t sharedMem = 0, cudaStream_t stream = nullptr) {
    return musaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
}
template <typename T>
inline cudaError_t cudaLaunchKernel(T* func, dim3 gridDim, dim3 blockDim,
                                    void** args, size_t sharedMem = 0, cudaStream_t stream = nullptr) {
    return musaLaunchKernel(reinterpret_cast<const void*>(func), gridDim, blockDim, args, sharedMem, stream);
}

inline cudaError_t cudaGraphDestroy(cudaGraph_t g) {
#if !defined(__MUSACC_RTC__)
    if (auto fn = herd_musa_tp2_graph_hooks().on_destroy_graph) fn(static_cast<void*>(g));
#endif
    return musaGraphDestroy(g);
}
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec) {
#if !defined(__MUSACC_RTC__)
    if (auto fn = herd_musa_tp2_graph_hooks().on_destroy_exec) fn(static_cast<void*>(exec));
#endif
    return musaGraphExecDestroy(exec);
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t st) {
#if !defined(__MUSACC_RTC__)
    if (auto fn = herd_musa_tp2_graph_hooks().on_launch) fn(static_cast<void*>(exec), static_cast<void*>(st));
#endif
    return musaGraphLaunch(exec, st);
}
inline cudaError_t cudaGraphUpload(cudaGraphExec_t exec, cudaStream_t st) {
#if !defined(__MUSACC_RTC__)
    using fn_t = musaError_t (*)(musaGraphExec_t, musaStream_t);
    if (auto fn = reinterpret_cast<fn_t>(dlsym(RTLD_DEFAULT, "musaGraphUpload"))) return fn(exec, st);
#endif
    (void)exec;
    (void)st;
    return cudaErrorNotSupported;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t g, unsigned long long flags = 0) {
    cudaError_t err = musaGraphInstantiate(exec, g, flags);
#if !defined(__MUSACC_RTC__)
    if (err == cudaSuccess && exec && *exec) {
        if (auto fn = herd_musa_tp2_graph_hooks().on_instantiate) fn(static_cast<void*>(g), static_cast<void*>(*exec));
    }
#endif
    return err;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t g, cudaGraphNode_t*, char*, size_t) {
    return cudaGraphInstantiate(exec, g, 0ULL);
}
inline cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* exec, cudaGraph_t g, unsigned long long flags = 0) {
    const cudaError_t prev_err = musaPeekAtLastError();
    cudaError_t err = musaGraphInstantiateWithFlags(exec, g, flags);
#if !defined(__MUSACC_RTC__)
    if (err == cudaSuccess && exec && *exec) {
        if (auto fn = herd_musa_tp2_graph_hooks().on_instantiate) fn(static_cast<void*>(g), static_cast<void*>(*exec));
        return err;
    }
    if (err != cudaSuccess) {
        if (err == cudaErrorMemoryAllocation) {
            (void)musaGetLastError();
            return err;
        }
        int dev = -1;
        size_t free_b = 0, total_b = 0, num_nodes = 0;
        (void)musaGetDevice(&dev);
        (void)musaMemGetInfo(&free_b, &total_b);
        (void)musaGraphGetNodes(g, nullptr, &num_nodes);
        std::fprintf(stderr,
                     "[herd-musa-graph] InstantiateWithFlags failed err=%d (%s) prev=%d dev=%d free=%zu/%zu MiB nodes=%zu\n",
                     (int)err, musaGetErrorString(err), (int)prev_err, dev, free_b >> 20, total_b >> 20, num_nodes);
        // MUSA 4.3 can return musaErrorInvalidValue (1) instead of musaErrorMemoryAllocation (2)
        // when graph instantiation fails due to low driver-pool / device state during multi-slot capture;
        // surface as MemoryAllocation so Engine::instantiate() / record_step() runs its standard
        // trim_step_graphs() -> drop_recordings() -> unrecorded fallback cleanly instead of aborting!
        if (err == cudaErrorInvalidValue) {
            (void)musaGetLastError();
            return cudaErrorMemoryAllocation;
        }
    }
#endif
    return err;
}
inline cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t g, cudaGraphExecUpdateResultInfo* info) {
    return musaGraphExecUpdate(exec, g, info);
}
inline cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t g, cudaGraphNode_t* err_node,
                                       cudaGraphExecUpdateResult* res) {
    cudaGraphExecUpdateResultInfo info{};
    const cudaError_t st = musaGraphExecUpdate(exec, g, &info);
    if (err_node) *err_node = info.errorNode;
    if (res) *res = info.result;
    return st;
}
inline cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t* nodes, size_t* num) {
    return musaGraphGetNodes(g, nodes, num);
}
inline cudaError_t cudaGraphGetEdges(cudaGraph_t g, cudaGraphNode_t* from, cudaGraphNode_t* to, size_t* num) {
    return musaGraphGetEdges(g, from, to, num);
}
inline cudaError_t cudaGraphNodeGetDependencies(cudaGraphNode_t node, cudaGraphNode_t* deps, size_t* num) {
    return musaGraphNodeGetDependencies(node, deps, num);
}
inline cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, cudaGraphNodeType* t) {
    return musaGraphNodeGetType(node, t);
}

#if !defined(__MUSACC_RTC__)
inline cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** funcPtr, unsigned long long /*flags*/,
                                           cudaDriverEntryPointQueryResult* driverStatus = nullptr) {
    if (!symbol || !funcPtr) return cudaErrorInvalidValue;
    *funcPtr = nullptr;
    auto resolve_sym = [](const char* name) -> void* {
        void* p = dlsym(RTLD_DEFAULT, name);
        if (!p) {
            void* lib = dlopen("libmusa.so", RTLD_LAZY | RTLD_NOLOAD);
            if (!lib) lib = dlopen("libmusa.so", RTLD_LAZY);
            if (lib) p = dlsym(lib, name);
        }
        return p;
    };
    void* p = nullptr;
    if (symbol[0] == 'c' && symbol[1] == 'u') {
        char buf[128];
        const size_t len = std::strlen(symbol);
        if (len + 4 < sizeof(buf)) {
            buf[0] = 'm';
            buf[1] = 'u';
            std::memcpy(buf + 2, symbol + 2, len - 1);
            p = resolve_sym(buf);
            if (!p) {
                std::memcpy(buf + 2 + len - 2, "_v2", 4);
                p = resolve_sym(buf);
            }
        }
    }
    if (!p) p = resolve_sym(symbol);
    if (!p) {
        if (driverStatus) *driverStatus = cudaDriverEntryPointSymbolNotFound;
        return cudaErrorSymbolNotFound;
    }
    *funcPtr = p;
    if (driverStatus) *driverStatus = cudaDriverEntryPointSuccess;
    return cudaSuccess;
}

inline cudaError_t cudaGetDriverEntryPointByVersion(const char* symbol, void** funcPtr, unsigned int /*cudaVersion*/,
                                                    unsigned long long flags,
                                                    cudaDriverEntryPointQueryResult* driverStatus = nullptr) {
    return cudaGetDriverEntryPoint(symbol, funcPtr, flags, driverStatus);
}
#endif
