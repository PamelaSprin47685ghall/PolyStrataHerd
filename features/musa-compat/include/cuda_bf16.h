#pragma once
#include <musa_bf16.h>

#ifndef __nv_bfloat16
using __nv_bfloat16 = __mt_bfloat16;
using __nv_bfloat162 = __mt_bfloat162;
using nv_bfloat16 = __mt_bfloat16;
using nv_bfloat162 = __mt_bfloat162;
#endif

#if defined(__MUSACC__) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
__device__ __forceinline__ __mt_bfloat162 make_bfloat162(const __mt_bfloat16 x, const __mt_bfloat16 y) {
    __mt_bfloat162 t;
    t.x = x;
    t.y = y;
    return t;
}

__device__ __forceinline__ __mt_bfloat162 __float22bfloat162_rn(const float2 a) {
    return __floats2bfloat162_rn(a.x, a.y);
}

__device__ __forceinline__ float2 __bfloat1622float2(const __mt_bfloat162 a) {
    return make_float2(__low2float(a), __high2float(a));
}
#endif
