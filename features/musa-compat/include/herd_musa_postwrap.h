#pragma once

/* Applied after clang's __clang_musa_runtime_wrapper.h (which undefs __CUDACC__). */
#if defined(__MUSACC__) && !defined(__CUDACC__)
#define __CUDACC__ 1
#endif

#if defined(__MUSACC__)
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 310
__device__ __forceinline__ void __nanosleep(unsigned) {}
__device__ __forceinline__ float herd_musa_ulp_up(float r) {
    if (r != r || r == __int_as_float(0x7f800000)) return r;
    if (r == 0.0f) return __int_as_float(0x00000001);
    int b = __float_as_int(r);
    return __int_as_float(r > 0.0f ? (b + 1) : (b - 1));
}
__device__ __forceinline__ float herd_musa_ulp_down(float r) {
    if (r != r || r == __int_as_float(0xff800000)) return r;
    if (r == 0.0f) return __int_as_float(0x80000001);
    int b = __float_as_int(r);
    return __int_as_float(r > 0.0f ? (b - 1) : (b + 1));
}
__device__ __forceinline__ float __fmaf_ru(float a, float b, float c) { return herd_musa_ulp_up(__fmaf_rn(a, b, c)); }
__device__ __forceinline__ float __fmaf_rd(float a, float b, float c) { return herd_musa_ulp_down(__fmaf_rn(a, b, c)); }
__device__ __forceinline__ float __fadd_ru(float a, float b) { return herd_musa_ulp_up(__fadd_rn(a, b)); }
__device__ __forceinline__ float __fsub_rd(float a, float b) { return herd_musa_ulp_down(__fsub_rn(a, b)); }
#endif
__device__ __forceinline__ double __dsqrt_rn(double a) {
#if defined(__MUSA_ARCH__)
    return 0.5 * (__dsqrt_rd(a) + __dsqrt_ru(a));
#else
    return __builtin_sqrt(a);
#endif
}
template <typename T>
__device__ __forceinline__ void __stcs(T* ptr, T val) {
    *ptr = val;
}
template <typename T>
__device__ __forceinline__ T __ldcs(const T* ptr) {
    return *ptr;
}
template <typename T>
__device__ __forceinline__ void __stcg(T* ptr, T val) {
    *ptr = val;
}
template <typename T>
__device__ __forceinline__ T __ldcg(const T* ptr) {
    return *ptr;
}
#endif
