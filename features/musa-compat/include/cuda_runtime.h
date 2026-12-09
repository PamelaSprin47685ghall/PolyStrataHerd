#pragma once

#include <musa_runtime.h>
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <utility>

#ifdef __cplusplus
template <class T>
inline cudaError_t cudaMemcpyToSymbol(const T& symbol, const void* src, size_t count,
                                      size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyHostToDevice) {
    return ::musaMemcpyToSymbol(symbol, src, count, offset, kind);
}

inline cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* src, size_t count,
                                      size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyHostToDevice) {
    return ::musaMemcpyToSymbol(symbol, src, count, offset, kind);
}

template <class T>
inline cudaError_t cudaMemcpyToSymbolAsync(const T& symbol, const void* src, size_t count,
                                           size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyHostToDevice,
                                           cudaStream_t st = nullptr) {
    return ::musaMemcpyToSymbolAsync(symbol, src, count, offset, kind, st);
}

template <class T>
inline cudaError_t cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t count,
                                        size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyDeviceToHost) {
    return ::musaMemcpyFromSymbol(dst, symbol, count, offset, kind);
}

inline cudaError_t cudaMemcpyFromSymbol(void* dst, const void* symbol, size_t count,
                                        size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyDeviceToHost) {
    return ::musaMemcpyFromSymbol(dst, symbol, count, offset, kind);
}

template <class T>
inline cudaError_t cudaMemcpyFromSymbolAsync(void* dst, const T& symbol, size_t count,
                                             size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyDeviceToHost,
                                             cudaStream_t st = nullptr) {
    return ::musaMemcpyFromSymbolAsync(dst, symbol, count, offset, kind, st);
}

template <typename... ExpTypes, typename... ActTypes>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* config,
                                      void (*kernel)(ExpTypes...),
                                      ActTypes&&... args) {
    return ::musaLaunchKernelEx(config, kernel, std::forward<ActTypes>(args)...);
}
#endif
