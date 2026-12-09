#pragma once
#include <musa_fp8.h>

#ifndef __nv_fp8_storage_t
using __nv_fp8_storage_t = __mt_fp8_storage_t;
using __nv_fp8x2_storage_t = __mt_fp8x2_storage_t;
using __nv_fp8x4_storage_t = __mt_fp8x4_storage_t;
using __nv_fp8_interpretation_t = __mt_fp8_interpretation_t;
constexpr __mt_fp8_interpretation_t __NV_E4M3 = __MT_E4M3;
constexpr __mt_fp8_interpretation_t __NV_E5M2 = __MT_E5M2;
using __nv_fp8_e4m3 = __mt_fp8_e4m3;
using __nv_fp8x2_e4m3 = __mt_fp8x2_e4m3;
using __nv_fp8x4_e4m3 = __mt_fp8x4_e4m3;
using __nv_fp8_e5m2 = __mt_fp8_e5m2;
using __nv_fp8x2_e5m2 = __mt_fp8x2_e5m2;
using __nv_fp8x4_e5m2 = __mt_fp8x4_e5m2;
#endif

#ifndef __NV_SATFINITE
enum __herd_nv_fp8_sat { __NV_NOSAT = 0, __NV_SATFINITE = 1 };
__device__ __host__ __forceinline__ unsigned char __nv_cvt_float_to_fp8(float, __herd_nv_fp8_sat, __nv_fp8_interpretation_t) {
    return 0;
}
__device__ __host__ __forceinline__ unsigned short __nv_cvt_fp8_to_halfraw(unsigned char, __nv_fp8_interpretation_t) {
    return 0;
}
#endif
