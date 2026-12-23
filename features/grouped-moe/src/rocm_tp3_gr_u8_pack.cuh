#pragma once

#include "herd_rocm_compat.cuh"
#include "rocm_tp3_gr_u8.hpp"

namespace herd::grouped_moe {
namespace tp3_gr_u8 {

__device__ __forceinline__ float4 inject(float4 r, float4 value, float gate) {
    return {fmaf(value.x, gate, r.x), fmaf(value.y, gate, r.y),
            fmaf(value.z, gate, r.z), fmaf(value.w, gate, r.w)};
}

__device__ __forceinline__ float square_sum(float4 v) {
    // The pinned gfx1030 prep rounds y*y first, then contracts x, z, w.
    float sum = fmaf(v.x, v.x, __fmul_rn(v.y, v.y));
    sum = fmaf(v.z, v.z, sum);
    sum = fmaf(v.w, v.w, sum);
#pragma unroll
    for (int step = 16; step; step >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, step);
    return sum;
}

__device__ __forceinline__ float4 normalize(float4 r, float inv, float4 w) {
    return {(r.x * inv) * w.x, (r.y * inv) * w.y, (r.z * inv) * w.z, (r.w * inv) * w.w};
}

__device__ __forceinline__ float peak(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

__device__ __forceinline__ uint32_t pack(float4 v, float inv) {
    auto code = [inv](float x) { return uint32_t(max(-127, min(127, __float2int_rn(x * inv))) + 128); };
    return code(v.x) | (code(v.y) << 8) | (code(v.z) << 16) | (code(v.w) << 24);
}

}  // namespace tp3_gr_u8

// All 1024 threads enter after the caller has published the ordered AR tile
// in LDS. Each group of 256 threads updates one 2048-element GR stream.
template<bool Moe>
__device__ __forceinline__ void rocm_tp3_gr_u8_pack(const RocmTp3GrU8& p, int row, const float4* tile) {
    __shared__ float squares[4][16];
    __shared__ float maxima[4][8];
    __shared__ uint32_t totals[4][8];
    const int ks = threadIdx.x >> 8;
    const int u = threadIdx.x & 255;
    const int wave = u >> 5;
    const int stream = row * 4 + ks;
    const int offset = stream * 512 + u;
    auto* r = reinterpret_cast<float4*>(p.r_io) + offset;
    auto* xn = reinterpret_cast<float4*>(p.gr_xn) + offset;
    const auto* w = reinterpret_cast<const float4*>(p.w_norm) + ks * 512 + u;
    const float z = -p.inject[stream] * 0.25f;
    // Attention injects in prep; MoE used to inject in the AR epilogue.
    const float gate = Moe ? 2.f / (1.f + __expf(z)) : 2.f * (1.f / (1.f + expf(z)));
    const float4 lo = tp3_gr_u8::inject(r[0], tile[u], gate);
    const float4 hi = tp3_gr_u8::inject(r[256], tile[256 + u], gate);
    r[0] = lo;
    r[256] = hi;

    const float a = tp3_gr_u8::square_sum(lo);
    const float b = tp3_gr_u8::square_sum(hi);
    if (!(u & 31)) {
        squares[ks][wave] = a;
        squares[ks][8 + wave] = b;
    }
    __syncthreads();
    float ss = squares[ks][0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss += squares[ks][i];
    const float inv = rsqrtf(fmaf(ss, 1.f / 2048.f, p.eps));
    const float4 x0 = tp3_gr_u8::normalize(lo, inv, w[0]);
    const float4 x1 = tp3_gr_u8::normalize(hi, inv, w[256]);
    xn[0] = x0;
    xn[256] = x1;

    float m = fmaxf(tp3_gr_u8::peak(x0), tp3_gr_u8::peak(x1));
#pragma unroll
    for (int step = 16; step; step >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, step));
    if (!(u & 31)) maxima[ks][wave] = m;
    __syncthreads();
    const float* peak = maxima[ks];
    const float amax = fmaxf(fmaxf(fmaxf(peak[0], peak[1]), fmaxf(peak[2], peak[3])),
                             fmaxf(fmaxf(peak[4], peak[5]), fmaxf(peak[6], peak[7])));
    uint32_t q0 = 0x80808080u, q1 = 0x80808080u;
    if (amax > 0.f) {
        const float qinv = 127.f / amax;
        q0 = tp3_gr_u8::pack(x0, qinv);
        q1 = tp3_gr_u8::pack(x1, qinv);
    }
    const int seg = ks * 8 + row;
    p.seg_u32[seg * 512 + u] = q0;
    p.seg_u32[seg * 512 + 256 + u] = q1;
    // Include the +128 bias in all eight bytes, including zero streams.
    uint32_t sum = __dp4a(q1, 0x01010101u, __dp4a(q0, 0x01010101u, 0u));
#pragma unroll
    for (int step = 16; step; step >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, step);
    if (!(u & 31)) totals[ks][wave] = sum;
    __syncthreads();
    if (!u) {
        uint32_t total = totals[ks][0];
#pragma unroll
        for (int i = 1; i < 8; ++i) total += totals[ks][i];
        p.seg_sc[seg] = amax > 0.f ? amax * (1.f / 127.f) : 0.f;
        p.seg_su[seg] = total;
    }
}

}  // namespace herd::grouped_moe
