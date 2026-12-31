// ============================================================================
// 4b. Wave I: Zero-LUT 3-Bit Symmetric Odd (2*u - 7) Per-256 Group (U3_g256)
//     0.391 B/param, 1-cycle unsigned __dp4a, 0 B LMEM!
//     (lm_head 505.9 us @ 392.6 GB/s, MoE_GU 34.3 us, MoE_DOWN 33.8 us, -3.6 GiB VRAM!)
// ============================================================================

__device__ __forceinline__ uint32_t u3_dp12_u4(uint32_t w0, uint32_t w1, uint32_t w2,
                                               const uint32_t* __restrict__ xp, uint32_t acc) {
    acc = __dp4a(w0 & 0x07070707u, xp[0], acc);
    acc = __dp4a((w0 >> 3) & 0x07070707u, xp[1], acc);
    acc = __dp4a(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), xp[2], acc);
    acc = __dp4a((w1 >> 1) & 0x07070707u, xp[3], acc);
    acc = __dp4a((w1 >> 4) & 0x07070707u, xp[4], acc);
    acc = __dp4a(((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), xp[5], acc);
    acc = __dp4a((w2 >> 2) & 0x07070707u, xp[6], acc);
    acc = __dp4a((w2 >> 5) & 0x07070707u, xp[7], acc);
    return acc;
}

__device__ __forceinline__ uint32_t u3_stream128_u4(const uint4* __restrict__ wp, size_t stride,
                                                    const uint32_t* __restrict__ xp, uint32_t acc) {
    // Wave L1B + Wave N3: 2-deep uint4 software prefetch with 2-register ping-pong (8 VGPR vs 12 VGPR!).
    uint4 a = wp[0];
    const uint4 b = wp[stride];
    acc = u3_dp12_u4(a.x, a.y, a.z, xp + 0, acc);
    const uint32_t c0 = a.w;
    a = wp[stride * 2u];
    acc = u3_dp12_u4(c0, b.x, b.y, xp + 8, acc);
    acc = u3_dp12_u4(b.z, b.w, a.x, xp + 16, acc);
    acc = u3_dp12_u4(a.y, a.z, a.w, xp + 24, acc);
    return acc;
}

// Dense K=2048 U3_g256 Decode rows==1 (lm_head 3880x256T: 505.9 us @ 392.6 GB/s, 0 LMEM!).
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r1_prequant_kernel(const uint4* __restrict__ w_u4,
                                      const uint2* __restrict__ w_meta,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      float* __restrict__ y,
                                      int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int r = tid >> 2;
    const int k4 = tid & 3;

    __shared__ uint32_t sx[512];
    __shared__ uint32_t sxs[8];
    const uint32_t p0 = x_u32[tid * 2 + 0];
    const uint32_t p1 = x_u32[tid * 2 + 1];
    sx[tid * 2 + 0] = p0;
    sx[tid * 2 + 1] = p1;
    uint32_t ls = __dp4a(p0, 0x01010101u, __dp4a(p1, 0x01010101u, 0u));
    ls += __shfl_xor_sync(0xffffffffu, ls, 16);
    ls += __shfl_xor_sync(0xffffffffu, ls, 8);
    ls += __shfl_xor_sync(0xffffffffu, ls, 4);
    ls += __shfl_xor_sync(0xffffffffu, ls, 2);
    ls += __shfl_xor_sync(0xffffffffu, ls, 1);
    if ((tid & 31) == 0) sxs[tid >> 5] = ls;
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        const int gidx = g * 4 + k4;
        uint32_t a = u3_stream128_u4(wp + size_t(g * 6 + 0) * 256u, 256u, sx + gidx * 64 + 0,  0u);
        a =          u3_stream128_u4(wp + size_t(g * 6 + 3) * 256u, 256u, sx + gidx * 64 + 32, a);
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        acc = fmaf(float(int32_t((a << 1) - ((m >> 16) << 8) - sxs[gidx] * 7u + 256u * 896u)),
                   __half2float(*reinterpret_cast<const __half*>(&hh)), acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int row = b64 * 64 + r;
        if (row < logical_n_out) y[row] = acc * (x_scales[0] * out_scale);
    }
}

// ============================================================================
// Wave K (Road 1): Fused U3_g256 lm_head + Online Softmax Argmax (64-row block -> 1-CTA final)
//   Eliminates 1 MiB logits write + 1 MiB likeliest read + 64-CTA likeliest_p1 node!
//   Tie-breaking strictly picks smallest token id (matching upstream likeliest_rows).
// ============================================================================
// U3LikeliestOut is declared in imma_u4_experts.hpp (shared across independent HIP TUs).

__device__ __forceinline__ void u3_merge_online_argmax(float& m0, int32_t& i0, float& s0,
                                                       float m1, int32_t i1, float s1) {
#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float x) { return herd::musa_math::expf_fast(x); };
#else
    auto u3_exp = [](float x) { return __expf(x); };
#endif
    if (m1 > m0) {
        s0 = s1 + ((m0 > -INFINITY && m0 > m1 - 20.0f) ? s0 * u3_exp(m0 - m1) : 0.0f);
        m0 = m1;
        i0 = i1;
    } else if (m1 == m0) {
        if (m0 > -INFINITY) {
            s0 += s1;
            i0 = min(i0, i1);
        }
    } else if (m1 > -INFINITY && m1 > m0 - 20.0f) {
        s0 += s1 * u3_exp(m1 - m0);
    }
}

__device__ __forceinline__ void u3_reduce64_online_argmax(float* sm, int32_t* si, float* ss,
                                                          int tid, float* out_m, int32_t* out_i, float* out_s) {
    __syncthreads();
    if (tid < 32) {
        float m = sm[tid];
        int32_t idx = si[tid];
        float s = ss[tid];
        u3_merge_online_argmax(m, idx, s, sm[tid + 32], si[tid + 32], ss[tid + 32]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            const float os = __shfl_xor_sync(0xffffffffu, s, off);
            u3_merge_online_argmax(m, idx, s, om, oi, os);
        }
        if (tid == 0) {
            *out_m = m;
            *out_i = idx;
            *out_s = s;
        }
    }
}

// Wave L5: Inline 256T FP32 -> U8 quantization for K=2048 U3 lm_head argmax (0-ULP parity with fast_quant_compact_u8!).
// Computes sx[512] (or padded65 sx[520]) and per-256-group sxs[8] directly in SMEM with zero extra kernel launch.
// Wave X4-B (CF-06): 0-shfl +0 B SMEM inline f32->u8 quantization reusing sx_dst[0..255].
// Guards zero/NaN/Inf/subnormal-overflow rows via valid_scale -> xsc = 0.0f, 0x80808080u, sxs = 256*128 (0 NaN, 0 LMEM).
template <bool PADDED65>
__device__ __forceinline__ float u3_inline_quant_f32_2048_256t(const float* __restrict__ x_row,
                                                               uint32_t* sx_dst,
                                                               uint32_t* sxs_dst,
                                                               float* s_wmax,
                                                               int tid) {
    float4 v0, v1;
    if ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        v0 = x4[tid * 2 + 0];
        v1 = x4[tid * 2 + 1];
    } else {
        const float* xr = x_row + tid * 8;
        v0 = make_float4(xr[0], xr[1], xr[2], xr[3]);
        v1 = make_float4(xr[4], xr[5], xr[6], xr[7]);
    }
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    float* red_f = reinterpret_cast<float*>(sx_dst);
    red_f[tid] = am;
    __syncthreads();
    if (tid < 8) {
        const float* p = red_f + tid * 32;
        float m0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) {
            m0 = fmaxf(m0, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
        }
        s_wmax[tid] = m0;
    }
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                                 fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
    const float inv_raw = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    const bool valid_scale = (row_amax > 0.0f) && isfinite(row_amax) && isfinite(inv_raw);
    const float xsc = valid_scale ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = valid_scale ? inv_raw : 0.0f;
    uint32_t ls = 0u;
    uint32_t p0 = 0x80808080u;
    uint32_t p1 = 0x80808080u;
    if (valid_scale) {
        p0 = u4_pack4_u8(v0, inv, ls);
        p1 = u4_pack4_u8(v1, inv, ls);
    } else {
        ls = 8u * 128u;
    }
    // Convergent WAR before reusing sx_dst[0..255] for 0-shfl 32-lane group sums.
    __syncthreads();
    sx_dst[tid] = ls;
    __syncthreads();
    if (tid < 8) {
        uint32_t* p = sx_dst + tid * 32;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) sum += p[k];
        sxs_dst[tid] = sum;
    }
    __syncthreads();
    const int w0 = tid * 2;
    if constexpr (PADDED65) {
        const int pad_off = (w0 >> 6) * 65 + (w0 & 63);
        sx_dst[pad_off + 0] = p0;
        sx_dst[pad_off + 1] = p1;
    } else {
        sx_dst[w0 + 0] = p0;
        sx_dst[w0 + 1] = p1;
    }
    return xsc;
}

__device__ __forceinline__ float u3_g256_gemv_r1(const uint4* __restrict__ w_u4,
                                                 const uint2* __restrict__ w_meta,
                                                 const uint32_t* sx,
                                                 const uint32_t* sxs,
                                                 int b64, int tid, int k4) {
    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        const int gidx = g * 4 + k4;
        uint32_t a = u3_stream128_u4(wp + size_t(g * 6 + 0) * 256u, 256u, sx + gidx * 64 + 0,  0u);
        a =          u3_stream128_u4(wp + size_t(g * 6 + 3) * 256u, 256u, sx + gidx * 64 + 32, a);
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        acc = fmaf(float(int32_t((a << 1) - ((m >> 16) << 8) - sxs[gidx] * 7u + 256u * 896u)),
                   __half2float(*reinterpret_cast<const __half*>(&hh)), acc);
    }
    return acc;
}

// Wave J1b/J2 + Wave M7-A + Wave M8-A: 2-word sliding-window 3-bit unpack across R rows with
// mid-block scheduling barrier (cuts 64-word SMEM load hoist storm -> <=64 VGPR, 0-ULP!).
template <int R, int RowStride = 520, bool CHECK_REM = true>
__device__ __forceinline__ void u3_dp12_u4_rN(uint32_t w0, uint32_t w1, uint32_t w2,
                                              const uint32_t* __restrict__ sx, int xoff, int rem,
                                              uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        auto do_row = [&](int r_idx, uint32_t& acc) {
            const uint32_t* p = sx + r_idx * RowStride + xoff + off;
            acc = __dp4a(ka, p[0], acc);
            acc = __dp4a(kb, p[1], acc);
        };
        do_row(0, a0);
        if constexpr (R >= 2) { if constexpr (!CHECK_REM) do_row(1, a1); else if (1 < rem) do_row(1, a1); }
        if constexpr (R >= 3) { if constexpr (!CHECK_REM) do_row(2, a2); else if (2 < rem) do_row(2, a2); }
        if constexpr (R >= 4) { if constexpr (!CHECK_REM) do_row(3, a3); else if (3 < rem) do_row(3, a3); }
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

// Wave N3 (Bomb 1): Unified 2-deep 128-bit uint4 streaming U3_g256 multi-row helper (8 VGPR ping-pong,
// 4x fewer LDGs than legacy 32-bit scalar loads, strictly 0-ULP identical accumulation order!).
template <int R, int RowStride, bool CHECK_REM = true>
__device__ __forceinline__ void u3_stream128_u4_rN(const uint4* __restrict__ wp, size_t stride,
                                                   const uint32_t* __restrict__ sx, int xoff, int rem,
                                                   uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    uint4 a = wp[0];
    uint4 b = wp[stride];
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        HERD_KEEP_REG_1(c);
        uint32_t w0, w1, w2;
        if (c == 0) {
            w0 = a.x; w1 = a.y; w2 = a.z;
        } else if (c == 1) {
            w0 = a.w; w1 = b.x; w2 = b.y;
            a = wp[stride * 2u];
        } else if (c == 2) {
            w0 = b.z; w1 = b.w; w2 = a.x;
        } else {
            w0 = a.y; w1 = a.z; w2 = a.w;
        }
        // Decode eight activation words at one call site for each packed triplet.
        const int xo = c * 8;
        u3_dp12_u4_rN<R, RowStride, CHECK_REM>(w0, w1, w2, sx, xoff + xo, rem, a0, a1, a2, a3);
        asm volatile("" ::: "memory");
    }
}

// Wave X16-B + Wave X32-A: Straight-line 2-row U3_g256 lean helpers (strictly 0-ULP identical
// accumulation order to u3_stream128_u4_rN<2>).
// Hardware discipline (mp_21 mcc 4.3.0):
//   1) Use __ldg(const uint4*) on MUSA to emit branch-free 128-bit LD_B128 (eliminates generic
//      addrspace(0) 3-way CONDST_P0 branches and scalar LD_B32 splitting).
//   2) NEVER put multiple "+R" tied operands in one asm statement (mp_21 erratum), and NEVER pin
//      a weight register before its first dp2 consumer has waited its load scoreboard!
//   3) Wave X36-C: Pin ONLY already-consumed w0/w1/w2 (1-operand "+R" each) + mid memory fence;
//      dropping redundant a0/a1 pins preserves V<=46 4-Cluster/PRIV=0/B!=0=0 across all 24 R2..R16
//      instances while cutting INLINEASM -53%..-55% and NOP stalls -13%..-18% (strict 0-ULP).
template <int RowStride, bool HAS1>
__device__ __forceinline__ void u3_dp12_u4_r2(uint32_t w0, uint32_t w1, uint32_t w2,
                                              const uint32_t* __restrict__ sx, int xoff,
                                              uint32_t& a0, uint32_t& a1) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        const uint32_t* p0 = sx + xoff + off;
        a0 = __dp4a(ka, p0[0], a0);
        a0 = __dp4a(kb, p0[1], a0);
        if constexpr (HAS1) {
            const uint32_t* p1 = p0 + RowStride;
            a1 = __dp4a(ka, p1[0], a1);
            a1 = __dp4a(kb, p1[1], a1);
        }
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w0));
#endif
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w1));
#endif
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w2));
#endif
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

template <int RowStride, bool HAS1, bool DEFER_LOAD = false>
__device__ __forceinline__ void u3_stream128_u4_r2_lean(const uint4* __restrict__ wp, size_t stride,
                                                        const uint32_t* __restrict__ sx, int xoff,
                                                        uint32_t& a0, uint32_t& a1) {
    auto ld_u4 = [](const uint4* p) -> uint4 {
#if defined(__MUSA_ARCH__)
        return __ldg(p);
#else
        return *p;
#endif
    };
    uint4 a = ld_u4(wp);
    uint4 b{};
    if constexpr (!DEFER_LOAD) {
        b = ld_u4(wp + stride);
    }
    u3_dp12_u4_r2<RowStride, HAS1>(a.x, a.y, a.z, sx, xoff + 0, a0, a1);
    asm volatile("" ::: "memory");
    const uint32_t a0_w = a.w;
    if constexpr (DEFER_LOAD) {
        b = ld_u4(wp + stride);
    } else {
        a = ld_u4(wp + stride * 2u);
    }
    u3_dp12_u4_r2<RowStride, HAS1>(a0_w, b.x, b.y, sx, xoff + 8, a0, a1);
    asm volatile("" ::: "memory");
    if constexpr (DEFER_LOAD) {
        a = ld_u4(wp + stride * 2u);
    }
    u3_dp12_u4_r2<RowStride, HAS1>(b.z, b.w, a.x, sx, xoff + 16, a0, a1);
    asm volatile("" ::: "memory");
    u3_dp12_u4_r2<RowStride, HAS1>(a.y, a.z, a.w, sx, xoff + 24, a0, a1);
}

// Wave X41-C2: 4-Cluster SubR=4 (m_sub in {3, 4}) U3_g256 dp12 & single-uint4 DEFER_LOAD streamer.
// Keeps only 1 live uint4 weight vector at a time (-4 VGPR) while 24-32x __dp4a/word hides LD_B128 latency.
template <int RowStride, bool HAS3>
__device__ __forceinline__ void u3_dp12_u4_r4(uint32_t w0, uint32_t w1, uint32_t w2,
                                              const uint32_t* __restrict__ sx, int xoff,
                                              uint32_t& a0, uint32_t& a1,
                                              uint32_t& a2, uint32_t& a3) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        const uint32_t* p0 = sx + xoff + off;
        a0 = __dp4a(ka, p0[0], a0);
        a0 = __dp4a(kb, p0[1], a0);
        const uint32_t* p1 = p0 + RowStride;
        a1 = __dp4a(ka, p1[0], a1);
        a1 = __dp4a(kb, p1[1], a1);
        const uint32_t* p2 = p1 + RowStride;
        a2 = __dp4a(ka, p2[0], a2);
        a2 = __dp4a(kb, p2[1], a2);
        if constexpr (HAS3) {
            const uint32_t* p3 = p2 + RowStride;
            a3 = __dp4a(ka, p3[0], a3);
            a3 = __dp4a(kb, p3[1], a3);
        }
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w0));
#endif
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w1));
#endif
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w2));
#endif
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

template <int RowStride, bool HAS3>
__device__ __forceinline__ void u3_stream128_u4_r4_lean(const uint4* __restrict__ wp, size_t stride,
                                                        const uint32_t* __restrict__ sx, int xoff,
                                                        uint32_t& a0, uint32_t& a1,
                                                        uint32_t& a2, uint32_t& a3) {
    auto ld_u4 = [](const uint4* p) -> uint4 {
#if defined(__MUSA_ARCH__)
        return __ldg(p);
#else
        return *p;
#endif
    };
    uint4 a = ld_u4(wp);
    u3_dp12_u4_r4<RowStride, HAS3>(a.x, a.y, a.z, sx, xoff + 0, a0, a1, a2, a3);
    asm volatile("" ::: "memory");
    const uint32_t a0_w = a.w;
    uint4 b = ld_u4(wp + stride);
    u3_dp12_u4_r4<RowStride, HAS3>(a0_w, b.x, b.y, sx, xoff + 8, a0, a1, a2, a3);
    asm volatile("" ::: "memory");
    a = ld_u4(wp + stride * 2u);
    u3_dp12_u4_r4<RowStride, HAS3>(b.z, b.w, a.x, sx, xoff + 16, a0, a1, a2, a3);
    asm volatile("" ::: "memory");
    u3_dp12_u4_r4<RowStride, HAS3>(a.y, a.z, a.w, sx, xoff + 24, a0, a1, a2, a3);
}

// Wave O-1A + Wave X2: 0-shfl + native SFU + 0 B extra SMEM (reclaims 512 B implicit shfl SMEM!).
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r1_argmax_kernel(const uint4* __restrict__ w_u4,
                                    const uint2* __restrict__ w_meta,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx,
                                    float* __restrict__ bsum,
                                    int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int r = tid >> 2;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[8];
    __shared__ int32_t s_ep[2]; // [0]=b64, [1]=logical_n_out
    static_assert(sizeof(u) == 2048u && sizeof(u) + sizeof(sxs) + sizeof(s_ep) <= 2540u,
                  "U3 r1 argmax must fit the mp_21 shared-memory budget");
    if (tid == 0) {
        s_ep[0] = b64;
        s_ep[1] = logical_n_out;
    }

    // Wave X3.5: 256T parallel DP4A + 2-level tree (64T x 4 -> 8T x 8 = 12 steps, cuts 64-step serial DP4A!).
    const uint32_t x0 = x_u32[tid * 2 + 0];
    const uint32_t x1 = x_u32[tid * 2 + 1];
    u.sx[tid] = __dp4a(x0, 0x01010101u, __dp4a(x1, 0x01010101u, 0u));
    __syncthreads();
    if (tid < 64) {
        const int b = tid * 4;
        u.sx[256 + tid] = (u.sx[b] + u.sx[b + 1]) + (u.sx[b + 2] + u.sx[b + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const uint32_t* p = u.sx + 256 + tid * 8;
        sxs[tid] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    }
    __syncthreads();
    u.sx[tid * 2 + 0] = x0;
    u.sx[tid * 2 + 1] = x1;
    __syncthreads();

    int k_b64 = s_ep[0];
    HERD_KEEP_REG_1(k_b64);
    const uint4* wp = w_u4 + size_t(k_b64) * 12u * 256u + size_t(tid);
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        HERD_KEEP_REG_1(g);
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        const int gidx = g * 4 + k4;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            HERD_KEEP_REG_1(seg);
            u3_stream128_u4_rN<1, 512>(wp + size_t(g * 6 + seg * 3) * 256u, 256u,
                                       u.sx, gidx * 64 + seg * 32, 1, a0, d1, d2, d3);
        }
        const uint2 wm = w_meta[size_t(k_b64) * 256u + size_t(tid)];
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
        const uint32_t wsu8 = (m >> 16) << 8;
        acc = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc);
    }

    // Convergent WAR barrier: all warps finish reading u.sx before writing union-aliased u.ep!
    __syncthreads();
    u.ep.sr[tid] = acc;
    __syncthreads();
    int e_b64 = s_ep[0];
    int e_n_out = s_ep[1];
    HERD_KEEP_REG_2(e_b64, e_n_out);
    if (k4 == 0) {
        const float a = (u.ep.sr[tid] + u.ep.sr[tid + 1]) + (u.ep.sr[tid + 2] + u.ep.sr[tid + 3]);
        const int row = e_b64 * 64 + r;
        const float v = a * (x_scales[0] * out_scale);
        u.ep.sm[r] = (row < e_n_out && !isnan(v)) ? v : -INFINITY;
    }
    __syncthreads();
    // Wave X3.5: 4-barrier parallel 8-way argmax + warp-0 broadcast m + 0-array staged e32 tree!
    if (tid < 8) {
        const int base8 = tid * 8;
        float m = u.ep.sm[base8];
        int32_t idx = (m > -INFINITY) ? (e_b64 * 64 + base8) : e_n_out;
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float ov = u.ep.sm[base8 + k];
            const int32_t oi = (ov > -INFINITY) ? (e_b64 * 64 + base8 + k) : e_n_out;
            if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
        }
        u.ep.m32[tid] = m;
        u.ep.i32[tid] = idx;
    }
    __syncthreads();
    if (tid < 32) {
        float m = u.ep.m32[0];
        int32_t idx = u.ep.i32[0];
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float om = u.ep.m32[k];
            const int32_t oi = u.ep.i32[k];
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        if (tid == 0) {
            u.ep.m_all = m;
            u.ep.i_all = idx;
        }
        const float v0 = u.ep.sm[tid];
        const float v1 = u.ep.sm[tid + 32];
        float e = 0.0f;
        if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
            if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
            if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
        }
        u.ep.e32[tid] = e;
    }
    __syncthreads();
    if (tid == 0) {
        const float* p = u.ep.e32;
        auto g4 = [p](int j) -> float {
            return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
        };
        const float e0 = g4(0) + g4(4);
        asm volatile("" ::: "memory");
        const float e1 = g4(2) + g4(6);
        const float even = e0 + e1;
        asm volatile("" ::: "memory");
        const float o0 = g4(1) + g4(5);
        asm volatile("" ::: "memory");
        const float o1 = g4(3) + g4(7);
        bmax[e_b64] = u.ep.m_all;
        bidx[e_b64] = u.ep.i_all;
        bsum[e_b64] = even + (o0 + o1);
    }
}

// Wave X4-B (CF-06/CF-08) + Wave X7-C: 0-shfl + native SFU + union SMEM (2,112 B <= 2,200 B) +
// u3_stream128_u4_rN<1, 512> + retired rw.wmax/ep scalar parking (V=83 -> <=48 VGPR, 0-ULP!).
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r1_inline_f32_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const float* __restrict__ x_f32,
                                               float* __restrict__ bmax,
                                               int32_t* __restrict__ bidx,
                                               float* __restrict__ bsum,
                                               int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int r = tid >> 2;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[8];
    __shared__ union {
        float wmax[8];
        int32_t ep[8];
    } rw;
    static_assert(sizeof(u) == 2048u && sizeof(u) + sizeof(sxs) + sizeof(rw) <= 2200u,
                  "U3 r1 inline f32 argmax must stay within <=2200 B SMEM");

    const float xsc = u3_inline_quant_f32_2048_256t<false>(x_f32, u.sx, sxs, rw.wmax, tid);
    if (tid == 0) {
        rw.wmax[0] = xsc;
        rw.ep[1] = b64;
        rw.ep[2] = logical_n_out;
    }
    __syncthreads();

    int k_b64 = b64;
#if defined(__MUSA_ARCH__)
    HERD_KEEP_REG_1(k_b64);
#endif
    const uint4* wp = w_u4 + size_t(k_b64) * 12u * 256u + size_t(tid);
    float acc_lane = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
#if defined(__MUSA_ARCH__)
        HERD_KEEP_REG_1(g);
#endif
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        const int gidx = g * 4 + k4;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
#if defined(__MUSA_ARCH__)
            HERD_KEEP_REG_1(seg);
#endif
            u3_stream128_u4_rN<1, 512>(wp + size_t(g * 6 + seg * 3) * 256u, 256u,
                                       u.sx, gidx * 64 + seg * 32, 1, a0, d1, d2, d3);
        }
        const uint2 wm = w_meta[size_t(k_b64) * 256u + size_t(tid)];
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
        const uint32_t wsu8 = (m >> 16) << 8;
        acc_lane = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc_lane);
    }

    // Convergent WAR barrier: all warps finish reading u.sx before writing union-aliased u.ep!
    __syncthreads();
    u.ep.sr[tid] = acc_lane;
    __syncthreads();
    const float e_xsc = rw.wmax[0];
    int e_b64 = rw.ep[1];
    int e_n_out = rw.ep[2];
#if defined(__MUSA_ARCH__)
    HERD_KEEP_REG_2(e_b64, e_n_out);
#endif
    if (k4 == 0) {
        const float acc = (u.ep.sr[tid] + u.ep.sr[tid + 1]) + (u.ep.sr[tid + 2] + u.ep.sr[tid + 3]);
        const int row = e_b64 * 64 + r;
        const float v = acc * (e_xsc * out_scale);
        u.ep.sm[r] = (row < e_n_out && !isnan(v)) ? v : -INFINITY;
    }
    __syncthreads();
    if (tid < 8) {
        const int base8 = tid * 8;
        float m = u.ep.sm[base8];
        int32_t idx = (m > -INFINITY) ? (e_b64 * 64 + base8) : e_n_out;
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float ov = u.ep.sm[base8 + k];
            const int32_t oi = (ov > -INFINITY) ? (e_b64 * 64 + base8 + k) : e_n_out;
            if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
        }
        u.ep.m32[tid] = m;
        u.ep.i32[tid] = idx;
    }
    __syncthreads();
    if (tid < 32) {
        float m = u.ep.m32[0];
        int32_t idx = u.ep.i32[0];
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float om = u.ep.m32[k];
            const int32_t oi = u.ep.i32[k];
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        if (tid == 0) {
            u.ep.m_all = m;
            u.ep.i_all = idx;
        }
        const float v0 = u.ep.sm[tid];
        const float v1 = u.ep.sm[tid + 32];
        float e = 0.0f;
        if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
            if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
            if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
        }
        u.ep.e32[tid] = e;
    }
    __syncthreads();
    if (tid == 0) {
        const float* p = u.ep.e32;
        auto g4 = [p](int j) -> float {
            return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
        };
        const float e0 = g4(0) + g4(4);
        asm volatile("" ::: "memory");
        const float e1 = g4(2) + g4(6);
        const float even = e0 + e1;
        asm volatile("" ::: "memory");
        const float o0 = g4(1) + g4(5);
        asm volatile("" ::: "memory");
        const float o1 = g4(3) + g4(7);
        bmax[e_b64] = u.ep.m_all;
        bidx[e_b64] = u.ep.i_all;
        bsum[e_b64] = even + (o0 + o1);
    }
}

__global__ void __launch_bounds__(512)
imma_u3_argmax_final_kernel(const float* __restrict__ bmax,
                            const int32_t* __restrict__ bidx,
                            const float* __restrict__ bsum,
                            int num_blocks, int n_vocab,
                            U3LikeliestOut* __restrict__ out,
                            const int32_t* __restrict__ remap = nullptr) {
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const size_t base = size_t(row) * size_t(num_blocks);

    float m = -INFINITY;
    int32_t at = n_vocab;
    float s = 0.0f;
    for (int b = tid; b < num_blocks; b += 512) {
        u3_merge_online_argmax(m, at, s, bmax[base + b], bidx[base + b], bsum[base + b]);
    }
    // Wave X2 (CF-06): 0-shfl 128-slot staged SMEM reduction (1,536 B <= 2,500 B).
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ float ss[128];
    if (tid < 128) { sm[tid] = m; si[tid] = at; ss[tid] = s; }
    __syncthreads();
    if (tid >= 128 && tid < 256) {
        const int i = tid - 128;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
    if (tid >= 256 && tid < 384) {
        const int i = tid - 256;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
    if (tid >= 384) {
        const int i = tid - 384;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
#pragma unroll
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) {
            float m0 = sm[tid], s0 = ss[tid]; int32_t i0 = si[tid];
            u3_merge_online_argmax(m0, i0, s0, sm[tid + st], si[tid + st], ss[tid + st]);
            sm[tid] = m0; si[tid] = i0; ss[tid] = s0;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int32_t i0 = si[0];
        const float s0 = ss[0];
        const int32_t raw_tok = (i0 >= 0 && i0 < n_vocab) ? i0 : 0;
        out[row].token = (remap != nullptr) ? remap[raw_tok] : raw_tok;
        out[row].prob = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    }
}

// Wave X70: Standalone diagnostic Top-4 kernels for HERD_MUSA_MTP_TOPK_DIAG=1 (default OFF, 0-shfl, 0-atomics).
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r1_inline_f32_topk4_diag_kernel(const uint4* __restrict__ w_u4,
                                                   const uint2* __restrict__ w_meta,
                                                   const float* __restrict__ x_f32,
                                                   float* __restrict__ bmax4,
                                                   int32_t* __restrict__ bidx4,
                                                   int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int r = tid >> 2;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        struct {
            float sr[256];
            float sm[64];
        } ep;
    } u;
    __shared__ uint32_t sxs[8];
    __shared__ union {
        float wmax[8];
        int32_t ep[8];
    } rw;

    const float xsc = u3_inline_quant_f32_2048_256t<false>(x_f32, u.sx, sxs, rw.wmax, tid);
    if (tid == 0) {
        rw.wmax[0] = xsc;
        rw.ep[1] = b64;
        rw.ep[2] = logical_n_out;
    }
    __syncthreads();

    int k_b64 = b64;
#if defined(__MUSA_ARCH__)
    HERD_KEEP_REG_1(k_b64);
#endif
    const uint4* wp = w_u4 + size_t(k_b64) * 12u * 256u + size_t(tid);
    float acc_lane = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
#if defined(__MUSA_ARCH__)
        HERD_KEEP_REG_1(g);
#endif
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        const int gidx = g * 4 + k4;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
#if defined(__MUSA_ARCH__)
            HERD_KEEP_REG_1(seg);
#endif
            u3_stream128_u4_rN<1, 512>(wp + size_t(g * 6 + seg * 3) * 256u, 256u,
                                       u.sx, gidx * 64 + seg * 32, 1, a0, d1, d2, d3);
        }
        const uint2 wm = w_meta[size_t(k_b64) * 256u + size_t(tid)];
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
        const uint32_t wsu8 = (m >> 16) << 8;
        acc_lane = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc_lane);
    }

    __syncthreads();
    u.ep.sr[tid] = acc_lane;
    __syncthreads();
    const float e_xsc = rw.wmax[0];
    const int e_b64 = rw.ep[1];
    const int e_n_out = rw.ep[2];
    if (k4 == 0) {
        const float acc = (u.ep.sr[tid] + u.ep.sr[tid + 1]) + (u.ep.sr[tid + 2] + u.ep.sr[tid + 3]);
        const int row = e_b64 * 64 + r;
        const float v = acc * (e_xsc * out_scale);
        u.ep.sm[r] = (row < e_n_out && !isnan(v)) ? v : -INFINITY;
    }
    __syncthreads();
    if (tid == 0) {
        float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int32_t ti[4] = {e_n_out, e_n_out, e_n_out, e_n_out};
        for (int j = 0; j < 64; ++j) {
            const float v = u.ep.sm[j];
            const int32_t id = (v > -INFINITY) ? (e_b64 * 64 + j) : e_n_out;
            for (int k = 0; k < 4; ++k) {
                if (v > tv[k] || (v == tv[k] && id < ti[k])) {
                    for (int s = 3; s > k; --s) { tv[s] = tv[s - 1]; ti[s] = ti[s - 1]; }
                    tv[k] = v; ti[k] = id;
                    break;
                }
            }
        }
        for (int k = 0; k < 4; ++k) {
            bmax4[e_b64 * 4 + k] = tv[k];
            bidx4[e_b64 * 4 + k] = ti[k];
        }
    }
}

__global__ void __launch_bounds__(1)
imma_u3_topk4_final_diag_kernel(const float* __restrict__ bmax4,
                                const int32_t* __restrict__ bidx4,
                                int total_cands, int n_vocab,
                                int32_t* __restrict__ out_top4,
                                const int32_t* __restrict__ remap) {
    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t ti[4] = {n_vocab, n_vocab, n_vocab, n_vocab};
    for (int i = 0; i < total_cands; ++i) {
        const float v = bmax4[i];
        const int32_t id = bidx4[i];
        for (int k = 0; k < 4; ++k) {
            if (v > tv[k] || (v == tv[k] && id < ti[k])) {
                for (int s = 3; s > k; --s) { tv[s] = tv[s - 1]; ti[s] = ti[s - 1]; }
                tv[k] = v; ti[k] = id;
                break;
            }
        }
    }
    for (int k = 0; k < 4; ++k) {
        const int32_t raw_tok = (ti[k] >= 0 && ti[k] < n_vocab) ? ti[k] : 0;
        out_top4[k] = (remap != nullptr) ? remap[raw_tok] : raw_tok;
    }
}

// Wave M10-G: 8-row scalar 2-word sliding-window 3-bit unpack (0 local arrays -> 0 B LMEM, 0-ULP).
template <int RowStride = 66>
__device__ __forceinline__ void u3_dp12_u4_r8(uint32_t w0, uint32_t w1, uint32_t w2,
                                              const uint32_t* __restrict__ sx, int xoff, int rem,
                                              uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                              uint32_t& a4, uint32_t& a5, uint32_t& a6, uint32_t& a7) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        const uint32_t* p0 = sx + 0 * RowStride + xoff + off;
        a0 = __dp4a(ka, p0[0], a0); a0 = __dp4a(kb, p0[1], a0);
        if (1 < rem) { const uint32_t* p1 = sx + 1 * RowStride + xoff + off; a1 = __dp4a(ka, p1[0], a1); a1 = __dp4a(kb, p1[1], a1); }
        if (2 < rem) { const uint32_t* p2 = sx + 2 * RowStride + xoff + off; a2 = __dp4a(ka, p2[0], a2); a2 = __dp4a(kb, p2[1], a2); }
        if (3 < rem) { const uint32_t* p3 = sx + 3 * RowStride + xoff + off; a3 = __dp4a(ka, p3[0], a3); a3 = __dp4a(kb, p3[1], a3); }
        if (4 < rem) { const uint32_t* p4 = sx + 4 * RowStride + xoff + off; a4 = __dp4a(ka, p4[0], a4); a4 = __dp4a(kb, p4[1], a4); }
        if (5 < rem) { const uint32_t* p5 = sx + 5 * RowStride + xoff + off; a5 = __dp4a(ka, p5[0], a5); a5 = __dp4a(kb, p5[1], a5); }
        if (6 < rem) { const uint32_t* p6 = sx + 6 * RowStride + xoff + off; a6 = __dp4a(ka, p6[0], a6); a6 = __dp4a(kb, p6[1], a6); }
        if (7 < rem) { const uint32_t* p7 = sx + 7 * RowStride + xoff + off; a7 = __dp4a(ka, p7[0], a7); a7 = __dp4a(kb, p7[1], a7); }
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

// Wave M5-A2 + Wave M8-A + Wave X2: 0-shfl zero-reload 2-Pass (g=0/g=1) SMEM<=2,176 B helpers (+0 B SMEM, 0-ULP).
__device__ __forceinline__ void
u3_load_prequant_r2_g0(const uint32_t* __restrict__ x_u32, int row_base, int rem,
                       uint32_t* sx, uint32_t* sxs,
                       uint32_t& q_hi0, uint32_t& q_hi1) {
    const int tid = int(threadIdx.x);
    const int row_half = tid >> 7; // 0 -> row 0, 1 -> row 1
    const int lt = tid & 127;      // 4 warps x 32 threads = 4 groups x 64 words
    const int grp = lt >> 5;
    const int dst_pad = grp * 65 + (lt & 31) * 2;
    uint32_t lo0 = 0x80808080u, lo1 = 0x80808080u;
    q_hi0 = 0x80808080u;
    q_hi1 = 0x80808080u;
    uint32_t ls_lo = 0u, ls_hi = 0u;
    if (row_half < rem) {
        const uint32_t* xr = x_u32 + size_t(row_base + row_half) * 512u;
        lo0 = xr[lt * 2 + 0];
        lo1 = xr[lt * 2 + 1];
        ls_lo = __dp4a(lo0, 0x01010101u, __dp4a(lo1, 0x01010101u, 0u));
        q_hi0 = xr[256 + lt * 2 + 0];
        q_hi1 = xr[256 + lt * 2 + 1];
        ls_hi = __dp4a(q_hi0, 0x01010101u, __dp4a(q_hi1, 0x01010101u, 0u));
    }
    // Wave X3.5: 2-level parallel 0-shfl group-sum tree in sx[0..511] (128T x 4 -> 16T x 8, cuts 32-step serial loop).
    sx[tid] = ls_lo;
    sx[256 + tid] = ls_hi;
    __syncthreads();
    if (tid < 128) {
        const int b = tid * 4;
        sx[b] = (sx[b] + sx[b + 1]) + (sx[b + 2] + sx[b + 3]);
    }
    __syncthreads();
    if (tid < rem * 8) {
        const int ri = tid >> 3;
        const int g8 = tid & 7;
        const uint32_t* sp = (g8 < 4) ? (sx + (ri * 4 + g8) * 32)
                                      : (sx + 256 + (ri * 4 + (g8 - 4)) * 32);
        sxs[ri * 8 + g8] = ((sp[0] + sp[4]) + (sp[8] + sp[12])) +
                           ((sp[16] + sp[20]) + (sp[24] + sp[28]));
    }
    __syncthreads();
    if (row_half < rem) {
        sx[row_half * 260 + dst_pad + 0] = lo0;
        sx[row_half * 260 + dst_pad + 1] = lo1;
    }
    __syncthreads();
}

__device__ __forceinline__ void
u3_quant_f32_r2_g0(const float* __restrict__ x_f32, int row_base, int rem,
                   uint32_t* sx, uint32_t* sxs, float* s_wmax, uint32_t* s_wsum,
                   uint32_t& q0_hi, uint32_t& q1_hi) {
    (void)s_wsum;
    const int tid = int(threadIdx.x);
    const int pad_t = (tid >> 6) * 65 + (tid & 63);
    float sc0 = 0.0f, sc1 = 0.0f;
    q0_hi = 0x80808080u; q1_hi = 0x80808080u;
    // Upper half sx[260..515] is strictly disjoint from row-0 sx[0..259] across both ri=0 and ri=1!
    uint32_t* red_u = sx + 260;
    float* red_f = reinterpret_cast<float*>(red_u);
#pragma unroll 1
    for (int ri = 0; ri < rem; ++ri) {
        const float4* x4 = reinterpret_cast<const float4*>(x_f32 + size_t(row_base + ri) * 2048u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        red_f[tid] = am;
        __syncthreads();
        if (tid < 8) {
            const float* p = red_f + tid * 32;
            float m0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
            for (int j = 1; j < 8; ++j) {
                m0 = fmaxf(m0, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
            }
            s_wmax[tid] = m0;
        }
        __syncthreads();
        const float row_amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                                     fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
        const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        if (ri == 0) sc0 = sc; else sc1 = sc;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t p0 = 0x80808080u, p1 = 0x80808080u;
        uint32_t ls0 = 4u * 128u, ls1 = 4u * 128u;
        if (row_amax > 0.0f) {
            ls0 = 0u; ls1 = 0u;
            p0 = u4_pack4_u8(v0, inv, ls0);
            p1 = u4_pack4_u8(v1, inv, ls1);
        }
        if (ri == 0) q0_hi = p1; else q1_hi = p1;
        // 0-shfl 64-lane group-sum reductions in red_u[0..255] before publishing p0 to sx[ri*260..].
        red_u[tid] = ls0;
        __syncthreads();
        if (tid < 4) {
            uint32_t* p = red_u + tid * 64;
            uint32_t sum = 0u;
#pragma unroll 1
            for (int k = 0; k < 64; ++k) sum += p[k];
            sxs[ri * 8 + tid] = sum;
        }
        __syncthreads();
        red_u[tid] = ls1;
        __syncthreads();
        if (tid < 4) {
            uint32_t* p = red_u + tid * 64;
            uint32_t sum = 0u;
#pragma unroll 1
            for (int k = 0; k < 64; ++k) sum += p[k];
            sxs[ri * 8 + 4 + tid] = sum;
        }
        __syncthreads();
        sx[ri * 260 + pad_t] = p0;
        __syncthreads();
    }
    // Wave M8-A: Park CTA-uniform row scales in retired s_wmax[0..1] (kills cross-4-step xsc0/xsc1 live VGPRs!).
    if (tid == 0) {
        s_wmax[0] = sc0;
        s_wmax[1] = sc1;
    }
    __syncthreads();
}

// Wave M10-A4 + Wave X2: 0-shfl zero-reload 4-Pass (step=0..3) helpers for R==4 U3_g256 dense/argmax kernels (+0 B SMEM).
__device__ __forceinline__ void
u3_load_prequant_r4_step0(const uint32_t* __restrict__ x_u32, int row_base, int rem,
                          uint32_t* sx, uint32_t* sxs,
                          uint32_t& p0_0, uint32_t& p0_1, uint32_t& p1_0, uint32_t& p1_1,
                          uint32_t& p2_0, uint32_t& p2_1, uint32_t& p3_0, uint32_t& p3_1) {
    const int tid = int(threadIdx.x);
    const int w0 = tid * 2;
    const int grp = tid >> 5;                            // 0..7 (1 warp = 64 words = 256 elems)
    const int in_g = (tid & 31) * 2;                     // 0, 2, ..., 62
    const int my_step = ((grp >> 2) << 1) | (in_g >> 5); // 0..3 = g*2 + c
    const int dst_off = (grp & 3) * 33 + (in_g & 31);    // 0..129 (+1 <= 130 < 132)
    auto load_row = [&](int ri, uint32_t& o0, uint32_t& o1) {
        o0 = 0x80808080u;
        o1 = 0x80808080u;
        uint32_t ls = 0u;
        if (ri < rem) {
            const uint32_t* xr = x_u32 + size_t(row_base + ri) * 512u;
            o0 = xr[w0 + 0];
            o1 = xr[w0 + 1];
            ls = __dp4a(o0, 0x01010101u, __dp4a(o1, 0x01010101u, 0u));
        }
        sx[tid] = ls;
        __syncthreads();
        if (ri < rem && tid < 8) {
            uint32_t* p = sx + tid * 32;
            uint32_t sum = 0u;
#pragma unroll 1
            for (int k = 0; k < 32; ++k) sum += p[k];
            sxs[ri * 8 + tid] = sum;
        }
        __syncthreads();
    };
    load_row(0, p0_0, p0_1);
    load_row(1, p1_0, p1_1);
    load_row(2, p2_0, p2_1);
    load_row(3, p3_0, p3_1);
    if (my_step == 0) {
        sx[0 * 132 + dst_off + 0] = p0_0; sx[0 * 132 + dst_off + 1] = p0_1;
        if (1 < rem) { sx[1 * 132 + dst_off + 0] = p1_0; sx[1 * 132 + dst_off + 1] = p1_1; }
        if (2 < rem) { sx[2 * 132 + dst_off + 0] = p2_0; sx[2 * 132 + dst_off + 1] = p2_1; }
        if (3 < rem) { sx[3 * 132 + dst_off + 0] = p3_0; sx[3 * 132 + dst_off + 1] = p3_1; }
    }
    __syncthreads();
}

__device__ __forceinline__ void
u3_swap_prequant_r4_step(int next_step, int rem, uint32_t* sx,
                         uint32_t p0_0, uint32_t p0_1, uint32_t p1_0, uint32_t p1_1,
                         uint32_t p2_0, uint32_t p2_1, uint32_t p3_0, uint32_t p3_1) {
    const int tid = int(threadIdx.x);
    const int grp = tid >> 5;
    const int in_g = (tid & 31) * 2;
    const int my_step = ((grp >> 2) << 1) | (in_g >> 5);
    const int dst_off = (grp & 3) * 33 + (in_g & 31);
    __syncthreads(); // Convergent WAR barrier: all warps finish reading current step sx!
    if (my_step == next_step) {
        sx[0 * 132 + dst_off + 0] = p0_0; sx[0 * 132 + dst_off + 1] = p0_1;
        if (1 < rem) { sx[1 * 132 + dst_off + 0] = p1_0; sx[1 * 132 + dst_off + 1] = p1_1; }
        if (2 < rem) { sx[2 * 132 + dst_off + 0] = p2_0; sx[2 * 132 + dst_off + 1] = p2_1; }
        if (3 < rem) { sx[3 * 132 + dst_off + 0] = p3_0; sx[3 * 132 + dst_off + 1] = p3_1; }
    }
    __syncthreads(); // Convergent RAW barrier: next step sx ready!
}

__device__ __forceinline__ void
u3_quant_f32_r4_step0(const float* __restrict__ x_f32, int row_base, int rem,
                      uint32_t* sx, uint32_t* sxs, float* s_wmax, uint32_t* s_wsum,
                      uint32_t& p0_0, uint32_t& p0_1, uint32_t& p1_0, uint32_t& p1_1,
                      uint32_t& p2_0, uint32_t& p2_1, uint32_t& p3_0, uint32_t& p3_1) {
    (void)s_wsum;
    const int tid = int(threadIdx.x);
    const int g4 = tid >> 6;                  // 0..3
    const int my_c = (tid >> 5) & 1;          // 0 -> step 0/2, 1 -> step 1/3
    const int dst_off = g4 * 33 + (tid & 31); // 0..130 < 132
    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
    p0_0 = p0_1 = p1_0 = p1_1 = p2_0 = p2_1 = p3_0 = p3_1 = 0x80808080u;
    float* red_f = reinterpret_cast<float*>(sx);
#pragma unroll 1
    for (int ri = 0; ri < rem; ++ri) {
        const float4* x4 = reinterpret_cast<const float4*>(x_f32 + size_t(row_base + ri) * 2048u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        red_f[tid] = am;
        __syncthreads();
        if (tid < 8) {
            const float* p = red_f + tid * 32;
            float m0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
            for (int j = 1; j < 8; ++j) {
                m0 = fmaxf(m0, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
            }
            s_wmax[tid] = m0;
        }
        __syncthreads();
        const float row_amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])),
                                     fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7])));
        const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        if (ri == 0) sc0 = sc; else if (ri == 1) sc1 = sc; else if (ri == 2) sc2 = sc; else sc3 = sc;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t q0 = 0x80808080u, q1 = 0x80808080u;
        uint32_t ls0 = 4u * 128u, ls1 = 4u * 128u;
        if (row_amax > 0.0f) {
            ls0 = 0u; ls1 = 0u;
            q0 = u4_pack4_u8(v0, inv, ls0);
            q1 = u4_pack4_u8(v1, inv, ls1);
        }
        if (ri == 0) { p0_0 = q0; p0_1 = q1; }
        else if (ri == 1) { p1_0 = q0; p1_1 = q1; }
        else if (ri == 2) { p2_0 = q0; p2_1 = q1; }
        else { p3_0 = q0; p3_1 = q1; }
        sx[tid] = ls0;
        __syncthreads();
        if (tid < 4) {
            uint32_t* p = sx + tid * 64;
            uint32_t sum = 0u;
#pragma unroll 1
            for (int k = 0; k < 64; ++k) sum += p[k];
            sxs[ri * 8 + tid] = sum;
        }
        __syncthreads();
        sx[tid] = ls1;
        __syncthreads();
        if (tid < 4) {
            uint32_t* p = sx + tid * 64;
            uint32_t sum = 0u;
#pragma unroll 1
            for (int k = 0; k < 64; ++k) sum += p[k];
            sxs[ri * 8 + 4 + tid] = sum;
        }
        __syncthreads();
    }
    // Deferred step-0 write after all 0-shfl reductions retire sx[0..255].
    // Inactive rows hold 0x80808080u in p1..p3 and sxs=0u so R==4 K-loop is 100% branchless!
    if (tid < 32 && (tid >> 3) >= rem && (tid >> 3) < 4) sxs[tid] = 0u;
    if (my_c == 0) {
        sx[0 * 132 + dst_off] = p0_0;
        sx[1 * 132 + dst_off] = p1_0;
        sx[2 * 132 + dst_off] = p2_0;
        if (3 < rem) sx[3 * 132 + dst_off] = p3_0;
    }
    // Park CTA-uniform row scales in retired s_wmax[0..3] (0 extra SMEM, kills cross-loop xsc0..3 VGPRs!).
    if (tid == 0) {
        s_wmax[0] = sc0; s_wmax[1] = sc1; s_wmax[2] = sc2; s_wmax[3] = sc3;
    }
    __syncthreads();
}

__device__ __forceinline__ void
u3_swap_f32_r4_step(int next_step, int rem, uint32_t* sx,
                    uint32_t p0_0, uint32_t p0_1, uint32_t p1_0, uint32_t p1_1,
                    uint32_t p2_0, uint32_t p2_1, uint32_t p3_0, uint32_t p3_1) {
    (void)rem;
    const int tid = int(threadIdx.x);
    const int g4 = tid >> 6;
    const int my_c = (tid >> 5) & 1;
    const int dst_off = g4 * 33 + (tid & 31);
    const int want_c = next_step & 1;
    const bool use_hi = (next_step >= 2);
    __syncthreads(); // Convergent WAR barrier: all warps finish reading current step sx!
    if (my_c == want_c) {
        sx[0 * 132 + dst_off] = use_hi ? p0_1 : p0_0;
        sx[1 * 132 + dst_off] = use_hi ? p1_1 : p1_0;
        sx[2 * 132 + dst_off] = use_hi ? p2_1 : p2_0;
        if (3 < rem) sx[3 * 132 + dst_off] = use_hi ? p3_1 : p3_0;
    }
    __syncthreads(); // Convergent RAW barrier: next step sx ready!
}

// Dense K=2048 U3_g256 Multi-Row Decode & Prefill (R in {2, 4}; R==2 2-Pass 2,144 B & R==4 4-Pass 2,240 B <= 3 KiB!).
template <int R, bool SWIZZLE_XY = false>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_rN_prequant_kernel(const uint4* __restrict__ w_u4,
                                      const uint2* __restrict__ w_meta,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      float* __restrict__ y,
                                      int logical_n_out, int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = SWIZZLE_XY ? int(blockIdx.y) : int(blockIdx.x);
    const int row_base = (SWIZZLE_XY ? int(blockIdx.x) : int(blockIdx.y)) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;

    const int r = tid >> 2;
    const int k4 = tid & 3;
    constexpr int kRowStride = (R == 2) ? 260 : 132;

    __shared__ uint32_t sx[R * kRowStride];
    __shared__ uint32_t sxs[R * 8];
    uint32_t q_hi0 = 0x80808080u, q_hi1 = 0x80808080u;
    uint32_t p0_0 = 0x80808080u, p0_1 = 0x80808080u, p1_0 = 0x80808080u, p1_1 = 0x80808080u;
    uint32_t p2_0 = 0x80808080u, p2_1 = 0x80808080u, p3_0 = 0x80808080u, p3_1 = 0x80808080u;

    if constexpr (R == 2) {
        u3_load_prequant_r2_g0(x_u32, row_base, rem, sx, sxs, q_hi0, q_hi1);
    } else {
        u3_load_prequant_r4_step0(x_u32, row_base, rem, sx, sxs,
                                  p0_0, p0_1, p1_0, p1_1, p2_0, p2_1, p3_0, p3_1);
    }

    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Wave M2 (O-10b) + Wave M5-A2 + Wave M7-A + Wave M8-A + Wave M10-A4: Flattened 4-step advancing wp += 768u +
    // post-prefetch scheduling barriers + R==4 4-Pass kRowStride=132 (<= 2,772 B ELF SMEM <= 3 KiB, 0-ULP!).
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint4 wa = wp[0];
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        const int gidx = g * 4 + k4;
        const int xoff = (R == 2) ? (k4 * 65 + c * 32) : (k4 * 33);
        const uint4* wc = wp;
        const uint4 wbv = wc[256u];
        u3_dp12_u4_rN<R, kRowStride>(wa.x, wa.y, wa.z, sx, xoff + 0, rem, a0, a1, a2, a3);
        asm volatile("" ::: "memory");
        const uint32_t c0 = wa.w;
        const uint4 wcv = wc[512u];
        u3_dp12_u4_rN<R, kRowStride>(c0, wbv.x, wbv.y, sx, xoff + 8, rem, a0, a1, a2, a3);
        asm volatile("" ::: "memory");
        u3_dp12_u4_rN<R, kRowStride>(wbv.z, wbv.w, wcv.x, sx, xoff + 16, rem, a0, a1, a2, a3);
        if (step + 1 < 4) wa = wc[768u];
        asm volatile("" ::: "memory");
        u3_dp12_u4_rN<R, kRowStride>(wcv.y, wcv.z, wcv.w, sx, xoff + 24, rem, a0, a1, a2, a3);
        wp += 768u;
        if (c == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 8 + gidx] * 7u + 256u * 896u)), sc, acc0);
            if constexpr (R >= 2) if (1 < rem) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 8 + gidx] * 7u + 256u * 896u)), sc, acc1);
            if constexpr (R >= 3) if (2 < rem) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 8 + gidx] * 7u + 256u * 896u)), sc, acc2);
            if constexpr (R >= 4) if (3 < rem) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 8 + gidx] * 7u + 256u * 896u)), sc, acc3);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            if constexpr (R == 2) {
                if (g == 0) {
                    __syncthreads(); // Convergent WAR barrier before swapping g=1 into sx!
                    const int rh = tid >> 7;
                    const int lt = tid & 127;
                    const int dp = (lt >> 5) * 65 + (lt & 31) * 2;
                    if (rh < rem) {
                        sx[rh * 260 + dp + 0] = q_hi0;
                        sx[rh * 260 + dp + 1] = q_hi1;
                    }
                    __syncthreads();
                }
            }
        }
        if constexpr (R == 4) {
            if (step + 1 < 4) {
                u3_swap_prequant_r4_step(step + 1, rem, sx,
                                         p0_0, p0_1, p1_0, p1_1, p2_0, p2_1, p3_0, p3_1);
            }
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    if constexpr (R >= 2) { acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2); }
    if constexpr (R >= 3) { acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2); }
    if constexpr (R >= 4) { acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2); }
    if (k4 == 0) {
        const int row = b64 * 64 + r;
        if (row < logical_n_out) {
            y[size_t(row_base + 0) * size_t(logical_n_out) + size_t(row)] = acc0 * (x_scales[row_base + 0] * out_scale);
            if constexpr (R >= 2) if (1 < rem) y[size_t(row_base + 1) * size_t(logical_n_out) + size_t(row)] = acc1 * (x_scales[row_base + 1] * out_scale);
            if constexpr (R >= 3) if (2 < rem) y[size_t(row_base + 2) * size_t(logical_n_out) + size_t(row)] = acc2 * (x_scales[row_base + 2] * out_scale);
            if constexpr (R >= 4) if (3 < rem) y[size_t(row_base + 3) * size_t(logical_n_out) + size_t(row)] = acc3 * (x_scales[row_base + 3] * out_scale);
        }
    }
}

// One 16-lane group supplies 128 activations of one row. Each step
// reads a different quarter; only the 256-element group sum survives (Wave X2/X8-B1: 0-shfl, +0 B SMEM,
// inactive rows deterministically zero-filled to 0x80808080u / sxs=0u for branchless R==4 K-loop).
__device__ __forceinline__ void
u3_load_prequant_r4_tile(const uint32_t* __restrict__ x_u32, int row_base, int rem,
                         int step, uint32_t* sx, uint32_t* sxs) {
    const int tid = int(threadIdx.x);
    const int ri = tid >> 6;
    const int group = ((step >> 1) * 4) + ((tid >> 4) & 3);
    const int pair = (tid & 15) * 2;
    const int dst = ri * 132 + (group & 3) * 33 + pair;
    if (ri < rem) {
        const int src = group * 64 + (step & 1) * 32 + pair;
        const uint32_t* row = x_u32 + size_t(row_base + ri) * 512u;
        sx[dst] = row[src];
        sx[dst + 1] = row[src + 1];
    } else if (ri < 4) {
        sx[dst] = 0x80808080u;
        sx[dst + 1] = 0x80808080u;
    }
    __syncthreads();
    if (tid < 16) {
        const int rr = tid >> 2;
        const int g4 = tid & 3;
        const int i = rr * 8 + ((step >> 1) * 4 + g4);
        if (rr < rem) {
            uint32_t* gp = sx + rr * 132 + g4 * 33;
            uint32_t sum = 0u;
#pragma unroll 1
            for (int k = 0; k < 32; k += 4) {
                sum = __dp4a(gp[k + 0], 0x01010101u, sum);
                sum = __dp4a(gp[k + 1], 0x01010101u, sum);
                sum = __dp4a(gp[k + 2], 0x01010101u, sum);
                sum = __dp4a(gp[k + 3], 0x01010101u, sum);
            }
            sxs[i] = (step & 1) ? (sxs[i] + sum) : sum;
        } else {
            sxs[i] = 0u;
        }
    }
    __syncthreads();
}

// Stream one weight tile for all rows, with per-row online softmax and argmax (Wave X2: 0-shfl + SFU + 0 B SMEM growth).
template <int R, bool INLINE_F32 = false, bool SWIZZLE_XY = false>
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_rN_argmax_kernel(const uint4* __restrict__ w_u4,
                                    const uint2* __restrict__ w_meta,
                                    const float* __restrict__ x_f32,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx,
                                    float* __restrict__ bsum,
                                    int num_blocks, int logical_n_out,
                                    int total_rows, float out_scale) {
    static_assert(R == 2 || R == 3 || R == 4);
    const int tid = int(threadIdx.x);
    const int b64 = SWIZZLE_XY ? int(blockIdx.y) : int(blockIdx.x);
    const int row_base = (SWIZZLE_XY ? int(blockIdx.x) : int(blockIdx.y)) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;

    const int k4 = tid & 3;
    constexpr int kRowStride = (R == 2) ? 260 : 132;
    constexpr bool kCheckRem = (R == 2);

    __shared__ union {
        uint32_t sx[(R == 2 ? R : 4) * kRowStride];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[(R == 2 ? R : 4) * 8];
    __shared__ union {
        float s_wmax[8];
        uint32_t s_wsum[8];
        int32_t s_ep[8];
    } rw;
    __shared__ uint64_t s_ptrs[2]; // Wave X8-B1: +16 B SMEM (R=2: 2192<=2208 B, R=4: 2288<=2304 B), parks x_u32/w_meta!
    uint32_t q_hi0 = 0x80808080u, q_hi1 = 0x80808080u;
    uint32_t p0_0 = 0x80808080u, p0_1 = 0x80808080u, p1_0 = 0x80808080u, p1_1 = 0x80808080u;
    uint32_t p2_0 = 0x80808080u, p2_1 = 0x80808080u, p3_0 = 0x80808080u, p3_1 = 0x80808080u;

    // Park 64-bit pointers BEFORE quant/load barriers (+0 barriers, 0 RAW race!).
    if (tid == 0) {
        s_ptrs[0] = reinterpret_cast<uint64_t>(x_u32);
        s_ptrs[1] = reinterpret_cast<uint64_t>(w_meta);
    }

    if constexpr (R == 2) {
        if constexpr (INLINE_F32) {
            u3_quant_f32_r2_g0(x_f32, row_base, rem, u.sx, sxs, rw.s_wmax, rw.s_wsum, q_hi0, q_hi1);
        } else {
            u3_load_prequant_r2_g0(x_u32, row_base, rem, u.sx, sxs, q_hi0, q_hi1);
        }
    } else {
        if constexpr (INLINE_F32) {
            u3_quant_f32_r4_step0(x_f32, row_base, rem, u.sx, sxs, rw.s_wmax, rw.s_wsum,
                                  p0_0, p0_1, p1_0, p1_1, p2_0, p2_1, p3_0, p3_1);
        } else {
            u3_load_prequant_r4_tile(x_u32, row_base, rem, 0, u.sx, sxs);
        }
    }
    // Wave X7-C/X8-B1: Park epilogue-only scalars + rem in rw.s_ep[4..7] AFTER quant/load
    // (disjoint from rw.s_wmax[0..3]; visible after step-0/epilogue __syncthreads(), +0 barriers, 0 RAW race!).
    if constexpr (INLINE_F32) {
        if (tid == 0) {
            rw.s_ep[4] = b64;
            rw.s_ep[5] = num_blocks;
            rw.s_ep[6] = logical_n_out;
            rw.s_ep[7] = (row_base << 3) | (rem & 7);
        }
    } else {
        if (tid == 0) {
            rw.s_ep[4] = b64;
            rw.s_ep[5] = num_blocks;
            rw.s_ep[6] = logical_n_out;
            rw.s_ep[7] = (row_base << 3) | (rem & 7);
        }
    }

    int k_b64 = b64;
#if defined(__MUSA_ARCH__)
    HERD_KEEP_REG_1(k_b64);
#endif
    const uint4* wp = w_u4 + size_t(k_b64) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Each step consumes three uint4 vectors per lane. Keep one triplet
    // decoder live and share the weights across all active rows.
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        const int gidx = g * 4 + k4;
        const int xoff = (R == 2) ? (k4 * 65 + c * 32) : (k4 * 33);
        u3_stream128_u4_rN<R, kRowStride, kCheckRem>(wp, 256u, u.sx, xoff, kCheckRem ? rem : R, a0, a1, a2, a3);
        wp += 768u;
        if (c == 1) {
            const uint2* wm_p = reinterpret_cast<const uint2*>(s_ptrs[1]);
            const uint2 wm = wm_p[size_t(k_b64) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 8 + gidx] * 7u + 256u * 896u)), sc, acc0);
            if constexpr (R >= 2) if (R == 4 || 1 < rem) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 8 + gidx] * 7u + 256u * 896u)), sc, acc1);
            if constexpr (R >= 3) if (R == 4 || 2 < rem) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 8 + gidx] * 7u + 256u * 896u)), sc, acc2);
            if constexpr (R >= 4) if (R == 4 || 3 < rem) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 8 + gidx] * 7u + 256u * 896u)), sc, acc3);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            if constexpr (R == 2) {
                if (g == 0) {
                    __syncthreads(); // Convergent WAR barrier before swapping g=1 into u.sx!
                    if constexpr (INLINE_F32) {
                        const int pad_t = (tid >> 6) * 65 + (tid & 63);
                        u.sx[0 * 260 + pad_t] = q_hi0;
                        if (1 < rem) u.sx[1 * 260 + pad_t] = q_hi1;
                    } else {
                        const int rh = tid >> 7;
                        const int lt = tid & 127;
                        const int dp = (lt >> 5) * 65 + (lt & 31) * 2;
                        if (rh < rem) {
                            u.sx[rh * 260 + dp + 0] = q_hi0;
                            u.sx[rh * 260 + dp + 1] = q_hi1;
                        }
                    }
                    __syncthreads();
                }
            }
        }
        if constexpr (R >= 3) {
            if (step + 1 < 4) {
                if constexpr (INLINE_F32) {
                    u3_swap_f32_r4_step(step + 1, R, u.sx,
                                        p0_0, p0_1, p1_0, p1_1, p2_0, p2_1, p3_0, p3_1);
                } else {
                    __syncthreads();
                    const int p7 = rw.s_ep[7];
                    u3_load_prequant_r4_tile(reinterpret_cast<decltype(x_u32)>(s_ptrs[0]),
                                             p7 >> 3, p7 & 7, step + 1, u.sx, sxs);
                }
            }
        }
    }
    // Convergent WAR barrier: all warps finish reading u.sx before emit_row writes union-aliased u.ep!
    // Also serves as RAW barrier for rw.s_ep[4..7].
    __syncthreads();
    int e_b64 = rw.s_ep[4];
    int e_nblk = rw.s_ep[5];
    int e_nout = rw.s_ep[6];
    int e_p7 = rw.s_ep[7];
#if defined(__MUSA_ARCH__)
    HERD_KEEP_REG_4(e_b64, e_nblk, e_nout, e_p7);
#endif
    const int e_rbase = e_p7 >> 3;
    const int e_rem = e_p7 & 7;
    auto emit_row = [&](int ri, float acc_v, float row_xsc, bool need_end_sync) {
        const int etid = int(threadIdx.x);
        const int er = etid >> 2;
        const int ek4 = etid & 3;
        u.ep.sr[etid] = acc_v;
        __syncthreads();
        if (ek4 == 0) {
            const float a = (u.ep.sr[etid] + u.ep.sr[etid + 1]) + (u.ep.sr[etid + 2] + u.ep.sr[etid + 3]);
            const int row = e_b64 * 64 + er;
            const float v = a * (row_xsc * out_scale);
            u.ep.sm[er] = (row < e_nout && !isnan(v)) ? v : -INFINITY;
        }
        __syncthreads();
        if (tid < 8) {
            const int base8 = tid * 8;
            float m = u.ep.sm[base8];
            int32_t idx = (m > -INFINITY) ? (e_b64 * 64 + base8) : e_nout;
#pragma unroll 1
            for (int k = 1; k < 8; ++k) {
                const float ov = u.ep.sm[base8 + k];
                const int32_t oi = (ov > -INFINITY) ? (e_b64 * 64 + base8 + k) : e_nout;
                if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
            }
            u.ep.m32[tid] = m;
            u.ep.i32[tid] = idx;
        }
        __syncthreads();
        if (tid < 32) {
            float m = u.ep.m32[0];
            int32_t idx = u.ep.i32[0];
#pragma unroll 1
            for (int k = 1; k < 8; ++k) {
                const float om = u.ep.m32[k];
                const int32_t oi = u.ep.i32[k];
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            if (tid == 0) {
                u.ep.m_all = m;
                u.ep.i_all = idx;
            }
            const float v0 = u.ep.sm[tid];
            const float v1 = u.ep.sm[tid + 32];
            float e = 0.0f;
            if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
                if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
            }
            u.ep.e32[tid] = e;
        }
        __syncthreads();
        if (tid == 0) {
            const float* p = u.ep.e32;
            auto g4 = [p](int j) -> float {
                return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
            };
            const float e0 = g4(0) + g4(4);
            asm volatile("" ::: "memory");
            const float e1 = g4(2) + g4(6);
            const float even = e0 + e1;
            asm volatile("" ::: "memory");
            const float o0 = g4(1) + g4(5);
            asm volatile("" ::: "memory");
            const float o1 = g4(3) + g4(7);
            const size_t o = size_t(e_rbase + ri) * size_t(e_nblk) + size_t(e_b64);
            bmax[o] = u.ep.m_all;
            bidx[o] = u.ep.i_all;
            bsum[o] = even + (o0 + o1);
        }
        if (need_end_sync) __syncthreads();
    };
#pragma unroll 1
    for (int ri = 0; ri < e_rem; ++ri) {
        float acc_v = acc0;
        if constexpr (R >= 2) { if (ri == 1) acc_v = acc1; }
        if constexpr (R >= 3) { if (ri == 2) acc_v = acc2; }
        if constexpr (R >= 4) { if (ri == 3) acc_v = acc3; }
        const float row_xsc = INLINE_F32 ? rw.s_wmax[ri] : x_scales[e_rbase + ri];
        emit_row(ri, acc_v, row_xsc, ri + 1 < e_rem);
    }
}

// Wave X33-D: Fixed 8-row 64-col single-pass U3_g256 argmax helpers & kernel (V=56, 2-Cluster, 0-__shfl,
// 0-PRIV, 0-ATOM, strict 0-ULP). Halves weight reads, 3-bit unpack ALU, and CTA waves vs split4 for rows in {8, 16}.
template <int RowStride = 132>
__device__ __forceinline__ void u3_dp12_u4_r8_full(uint32_t w0, uint32_t w1, uint32_t w2,
                                                   const uint32_t* __restrict__ sx, int xoff,
                                                   uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                                   uint32_t& a4, uint32_t& a5, uint32_t& a6, uint32_t& a7) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        auto do_row = [&](int r_idx, uint32_t& acc) {
            const uint32_t* p = sx + r_idx * RowStride + xoff + off;
            acc = __dp4a(ka, p[0], acc);
            acc = __dp4a(kb, p[1], acc);
        };
        do_row(0, a0);
        do_row(1, a1);
        do_row(2, a2);
        do_row(3, a3);
        asm volatile("" ::: "memory");
        do_row(4, a4);
        do_row(5, a5);
        do_row(6, a6);
        do_row(7, a7);
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

template <int RowStride = 132>
__device__ __forceinline__ void u3_stream128_u4_r8_full(const uint4* __restrict__ wp, size_t stride,
                                                        const uint32_t* __restrict__ sx, int xoff,
                                                        uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                                        uint32_t& a4, uint32_t& a5, uint32_t& a6, uint32_t& a7) {
    uint4 a = wp[0];
    uint4 b = wp[stride];
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(c) :: "memory");
#endif
        uint32_t w0, w1, w2;
        if (c == 0) {
            w0 = a.x; w1 = a.y; w2 = a.z;
        } else if (c == 1) {
            w0 = a.w; w1 = b.x; w2 = b.y;
            a = wp[stride * 2u];
        } else if (c == 2) {
            w0 = b.z; w1 = b.w; w2 = a.x;
        } else {
            w0 = a.y; w1 = a.z; w2 = a.w;
        }
        const int xo = c * 8;
        u3_dp12_u4_r8_full<RowStride>(w0, w1, w2, sx, xoff + xo, a0, a1, a2, a3, a4, a5, a6, a7);
        asm volatile("" ::: "memory");
    }
}

__device__ __forceinline__ void
u3_load_prequant_r8_full(const uint32_t* __restrict__ x_u32, int row_base,
                         int step, uint32_t* sx, uint32_t* sxs) {
    const int tid = int(threadIdx.x);
    const int ri = tid >> 5;
    const int kg = (tid >> 3) & 3;
    const int q4 = (tid & 7) * 4;
    const int group = ((step >> 1) * 4) + kg;
    const int dst = ri * 132 + kg * 33 + q4;
    const int src = group * 64 + (step & 1) * 32 + q4;
    const uint32_t* row = x_u32 + size_t(row_base + ri) * 512u;
    sx[dst + 0] = row[src + 0];
    sx[dst + 1] = row[src + 1];
    sx[dst + 2] = row[src + 2];
    sx[dst + 3] = row[src + 3];
    __syncthreads();
    if (tid < 32) {
        const int rr = tid >> 2;
        const int g4 = tid & 3;
        const int i = rr * 8 + ((step >> 1) * 4 + g4);
        const uint32_t* gp = sx + rr * 132 + g4 * 33;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; k += 4) {
            sum = __dp4a(gp[k + 0], 0x01010101u, sum);
            sum = __dp4a(gp[k + 1], 0x01010101u, sum);
            sum = __dp4a(gp[k + 2], 0x01010101u, sum);
            sum = __dp4a(gp[k + 3], 0x01010101u, sum);
        }
        sxs[i] = (step & 1) ? (sxs[i] + sum) : sum;
    }
    __syncthreads();
}

template <bool SWIZZLE_XY = false>
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_64col_argmax_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int num_blocks, int logical_n_out,
                                          int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = SWIZZLE_XY ? int(blockIdx.y) : int(blockIdx.x);
    const int row_base = (SWIZZLE_XY ? int(blockIdx.x) : int(blockIdx.y)) * 8;
    if (row_base + 8 > total_rows) return;

    const int k4 = tid & 3;
    constexpr int kRowStride = 132;

    __shared__ union {
        uint32_t sx[8 * kRowStride];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[8 * 8];
    __shared__ union {
        float s_wmax[8];
        uint32_t s_wsum[8];
        int32_t s_ep[8];
    } rw;
    __shared__ uint64_t s_ptrs[2];
    static_assert(sizeof(u) + sizeof(sxs) + sizeof(rw) + sizeof(s_ptrs) <= 4608u,
                  "u3_g256_dense_r8_64col_argmax raw SMEM must stay <= 4608 B (2-Cluster safe)");

    if (tid == 0) {
        s_ptrs[0] = reinterpret_cast<uint64_t>(x_u32);
        s_ptrs[1] = reinterpret_cast<uint64_t>(w_meta);
    }
    u3_load_prequant_r8_full(x_u32, row_base, 0, u.sx, sxs);
    if (tid == 0) {
        rw.s_ep[4] = b64;
        rw.s_ep[5] = num_blocks;
        rw.s_ep[6] = logical_n_out;
        rw.s_ep[7] = row_base;
    }

    int k_b64 = b64;
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(k_b64) :: "memory");
#endif
    const uint4* wp = w_u4 + size_t(k_b64) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint32_t a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        const int gidx = g * 4 + k4;
        const int xoff = k4 * 33;
        u3_stream128_u4_r8_full<kRowStride>(wp, 256u, u.sx, xoff, a0, a1, a2, a3, a4, a5, a6, a7);
        wp += 768u;
        if (c == 1) {
            const uint2* wm_p = reinterpret_cast<const uint2*>(s_ptrs[1]);
            const uint2 wm = wm_p[size_t(k_b64) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 8 + gidx] * 7u + 256u * 896u)), sc, acc0);
            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 8 + gidx] * 7u + 256u * 896u)), sc, acc1);
            acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 8 + gidx] * 7u + 256u * 896u)), sc, acc2);
            acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 8 + gidx] * 7u + 256u * 896u)), sc, acc3);
            acc4 = fmaf(float(int32_t((a4 << 1) - wsu8 - sxs[4 * 8 + gidx] * 7u + 256u * 896u)), sc, acc4);
            acc5 = fmaf(float(int32_t((a5 << 1) - wsu8 - sxs[5 * 8 + gidx] * 7u + 256u * 896u)), sc, acc5);
            acc6 = fmaf(float(int32_t((a6 << 1) - wsu8 - sxs[6 * 8 + gidx] * 7u + 256u * 896u)), sc, acc6);
            acc7 = fmaf(float(int32_t((a7 << 1) - wsu8 - sxs[7 * 8 + gidx] * 7u + 256u * 896u)), sc, acc7);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            a4 = 0u; a5 = 0u; a6 = 0u; a7 = 0u;
        }
        if (step + 1 < 4) {
            __syncthreads();
            const int rb = rw.s_ep[7];
            u3_load_prequant_r8_full(reinterpret_cast<const uint32_t*>(s_ptrs[0]),
                                     rb, step + 1, u.sx, sxs);
        }
    }
    __syncthreads();
    int e_b64 = rw.s_ep[4];
    int e_nblk = rw.s_ep[5];
    int e_nout = rw.s_ep[6];
    int e_rbase = rw.s_ep[7];
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(e_b64) :: "memory");
    asm volatile("" : "+R"(e_nblk) :: "memory");
    asm volatile("" : "+R"(e_nout) :: "memory");
    asm volatile("" : "+R"(e_rbase) :: "memory");
#endif
    auto emit_row = [&](int ri, float acc_v, float row_xsc, bool need_end_sync) {
        const int etid = int(threadIdx.x);
        const int er = etid >> 2;
        const int ek4 = etid & 3;
        u.ep.sr[etid] = acc_v;
        __syncthreads();
        if (ek4 == 0) {
            const float a = (u.ep.sr[etid] + u.ep.sr[etid + 1]) + (u.ep.sr[etid + 2] + u.ep.sr[etid + 3]);
            const int row = e_b64 * 64 + er;
            const float v = a * (row_xsc * out_scale);
            u.ep.sm[er] = (row < e_nout && !isnan(v)) ? v : -INFINITY;
        }
        __syncthreads();
        if (tid < 8) {
            const int base8 = tid * 8;
            float m = u.ep.sm[base8];
            int32_t idx = (m > -INFINITY) ? (e_b64 * 64 + base8) : e_nout;
#pragma unroll 1
            for (int k = 1; k < 8; ++k) {
                const float ov = u.ep.sm[base8 + k];
                const int32_t oi = (ov > -INFINITY) ? (e_b64 * 64 + base8 + k) : e_nout;
                if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
            }
            u.ep.m32[tid] = m;
            u.ep.i32[tid] = idx;
        }
        __syncthreads();
        if (tid < 32) {
            float m = u.ep.m32[0];
            int32_t idx = u.ep.i32[0];
#pragma unroll 1
            for (int k = 1; k < 8; ++k) {
                const float om = u.ep.m32[k];
                const int32_t oi = u.ep.i32[k];
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            if (tid == 0) {
                u.ep.m_all = m;
                u.ep.i_all = idx;
            }
            const float v0 = u.ep.sm[tid];
            const float v1 = u.ep.sm[tid + 32];
            float e = 0.0f;
            if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
                if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
            }
            u.ep.e32[tid] = e;
        }
        __syncthreads();
        if (tid == 0) {
            const float* p = u.ep.e32;
            auto g4 = [p](int j) -> float {
                return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
            };
            const float e0 = g4(0) + g4(4);
            asm volatile("" ::: "memory");
            const float e1 = g4(2) + g4(6);
            const float even = e0 + e1;
            asm volatile("" ::: "memory");
            const float o0 = g4(1) + g4(5);
            asm volatile("" ::: "memory");
            const float o1 = g4(3) + g4(7);
            const size_t o = size_t(e_rbase + ri) * size_t(e_nblk) + size_t(e_b64);
            bmax[o] = u.ep.m_all;
            bidx[o] = u.ep.i_all;
            bsum[o] = even + (o0 + o1);
        }
        if (need_end_sync) __syncthreads();
    };
#pragma unroll 1
    for (int ri = 0; ri < 8; ++ri) {
        float acc_v = acc0;
        if (ri == 1) acc_v = acc1;
        else if (ri == 2) acc_v = acc2;
        else if (ri == 3) acc_v = acc3;
        else if (ri == 4) acc_v = acc4;
        else if (ri == 5) acc_v = acc5;
        else if (ri == 6) acc_v = acc6;
        else if (ri == 7) acc_v = acc7;
        emit_row(ri, acc_v, x_scales[e_rbase + ri], ri < 7);
    }
}

// Wave X26-A1: 2-Cluster (V<=62, 0-__shfl, 0-LMEM, 0-ULP) U3_g256 4-row prequant dense logits kernel.
// Mirrors rN_argmax_kernel<4, false, SWIZZLE_XY> (V=62 2-Cluster vs legacy rN_prequant<4> V=114 1-Cluster)
// with a 0-shfl SMEM 4-lane epilogue writing y[(row_base+ri)*logical_n_out + row].
template <bool SWIZZLE_XY = false>
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r4_2c_prequant_kernel(const uint4* __restrict__ w_u4,
                                         const uint2* __restrict__ w_meta,
                                         const uint32_t* __restrict__ x_u32,
                                         const float* __restrict__ x_scales,
                                         float* __restrict__ y,
                                         int logical_n_out, int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = SWIZZLE_XY ? int(blockIdx.y) : int(blockIdx.x);
    const int row_base = (SWIZZLE_XY ? int(blockIdx.x) : int(blockIdx.y)) * 4;
    const int rem = min(4, total_rows - row_base);
    if (rem <= 0) return;

    const int k4 = tid & 3;
    __shared__ union {
        uint32_t sx[4 * 132];
        float sr[256];
    } u;
    __shared__ uint32_t sxs[4 * 8];
    __shared__ uint64_t s_ptrs[2];
    __shared__ volatile int s_ep[4];
    static_assert(sizeof(u) + sizeof(sxs) + sizeof(s_ptrs) + sizeof(s_ep) <= 2560u,
                  "u3_r4_2c_prequant raw SMEM must stay <= 2,560 B");

    if (tid == 0) {
        s_ptrs[0] = reinterpret_cast<uint64_t>(x_u32);
        s_ptrs[1] = reinterpret_cast<uint64_t>(w_meta);
        s_ep[0] = b64;
        s_ep[1] = row_base;
        s_ep[2] = rem;
        s_ep[3] = logical_n_out;
    }
    u3_load_prequant_r4_tile(x_u32, row_base, rem, 0, u.sx, sxs);

    int k_b64 = b64;
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(k_b64) :: "memory");
#endif
    const uint4* wp = w_u4 + size_t(k_b64) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        const int gidx = g * 4 + k4;
        const int xoff = k4 * 33;
        u3_stream128_u4_rN<4, 132, false>(wp, 256u, u.sx, xoff, 4, a0, a1, a2, a3);
        wp += 768u;
        if (c == 1) {
            const uint2* wm_p = reinterpret_cast<const uint2*>(s_ptrs[1]);
            const uint2 wm = wm_p[size_t(k_b64) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 8 + gidx] * 7u + 256u * 896u)), sc, acc0);
            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 8 + gidx] * 7u + 256u * 896u)), sc, acc1);
            acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 8 + gidx] * 7u + 256u * 896u)), sc, acc2);
            acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 8 + gidx] * 7u + 256u * 896u)), sc, acc3);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
        }
        if (step + 1 < 4) {
            __syncthreads();
            u3_load_prequant_r4_tile(reinterpret_cast<const uint32_t*>(s_ptrs[0]),
                                     s_ep[1], s_ep[2], step + 1, u.sx, sxs);
        }
    }

    // Convergent WAR barrier: all warps finish reading u.sx before reusing union u.sr[256] for 0-shfl reduction.
    __syncthreads();
    const int e_b64 = s_ep[0];
    const int e_rbase = s_ep[1];
    const int e_rem = s_ep[2];
    const int e_nout = s_ep[3];
    const int er = tid >> 2;
    const int row = e_b64 * 64 + er;
#pragma unroll 1
    for (int ri = 0; ri < e_rem; ++ri) {
        const float av = (ri == 0) ? acc0 : (ri == 1) ? acc1 : (ri == 2) ? acc2 : acc3;
        u.sr[tid] = av;
        __syncthreads();
        if (k4 == 0 && row < e_nout) {
            const float a = (u.sr[tid] + u.sr[tid + 1]) + (u.sr[tid + 2] + u.sr[tid + 3]);
            y[size_t(e_rbase + ri) * size_t(e_nout) + size_t(row)] = a * (x_scales[e_rbase + ri] * out_scale);
        }
        if (ri + 1 < e_rem) __syncthreads();
    }
}

// Wave CDM-9C1-v2: Single-pass 32-row/CTA, Warp-Shuffle 2-group x 4-row U3_g256 r8 lm_head argmax.
// 7,760 CTAs (same as split4!), 1x 198.5 MiB weight read (half of split4!), ZERO s_w SMEM traffic
// (warp-local __shfl_sync broadcasts uint4 weight slices between r_grp=0 and r_grp=1), 2-deep weight
// prefetch, 2,240 B raw SMEM (~2,772 B ELF <= 3,072 B cliff), <= 64 VGPR, 0 LMEM, 0 ATOM, 0-ULP!
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_32row_argmax_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int num_blocks, int logical_n_out,
                                          int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int half32 = b32 & 1;
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    if (rem <= 0) return;

    const int warp = tid >> 5;   // 0..7 (each warp owns 4 output rows x 4 k4 = 16 weight slots)
    const int lane = tid & 31;   // 0..31
    const int r_grp = lane >> 4; // 0 -> rows 0..3, 1 -> rows 4..7
    const int lt16 = lane & 15;  // r4*4 + k4
    const int r4 = lt16 >> 2;    // 0..3
    const int k4 = lt16 & 3;     // 0..3
    const int w_slot = half32 * 128 + warp * 16 + lt16;

    constexpr int kRowStride = 66; // [0..15]=g0, [16..31]=g1, [32]=pad, [33..48]=g2, [49..64]=g3, [65]=pad
    __shared__ union {
        uint32_t sx[8 * kRowStride]; // 2,112 B
        float sm[8][32];             // 1,024 B (epilogue: 8 rows x 32 output cols)
    } u;
    __shared__ uint32_t sxs[8 * 4];  //   128 B -> 2,240 B total raw SMEM (~2,772 B ELF <= 3,072 B!)
    static_assert(sizeof(u) + sizeof(sxs) == 2240u, "r8_32row raw SMEM must stay 2,240 B");

    const int my_r0 = r_grp * 4;
    const int rem_g = (my_r0 < rem) ? min(4, rem - my_r0) : 0;
    const int xoff = (k4 >> 1) * 33 + (k4 & 1) * 16;

    auto load_sub = [&](int g, int q) {
        const int load_row = tid >> 5;
        if (load_row < rem) {
            const int load_grp4 = (tid & 31) >> 3;
            const int load_l8 = tid & 7;
            const int load_dst = (load_grp4 >> 1) * 33 + (load_grp4 & 1) * 16 + load_l8 * 2;
            const uint32_t* xr = x_u32 + size_t(row_base + load_row) * 512u;
            const int x_idx = (g * 4 + load_grp4) * 64 + q * 16 + load_l8 * 2;
            const uint32_t lo0 = xr[x_idx + 0];
            const uint32_t lo1 = xr[x_idx + 1];
            u.sx[load_row * kRowStride + load_dst + 0] = lo0;
            u.sx[load_row * kRowStride + load_dst + 1] = lo1;
            uint32_t ls = __dp4a(lo0, 0x01010101u, __dp4a(lo1, 0x01010101u, 0u));
            ls += __shfl_xor_sync(0xffffffffu, ls, 4);
            ls += __shfl_xor_sync(0xffffffffu, ls, 2);
            ls += __shfl_xor_sync(0xffffffffu, ls, 1);
            if (load_l8 == 0) {
                const int sidx = load_row * 4 + load_grp4;
                if (q == 0) sxs[sidx] = ls;
                else sxs[sidx] += ls;
            }
        }
        __syncthreads();
    };

    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(w_slot);
    // r_grp==0 holds wa (wp[0]), r_grp==1 holds wb (wp[256u]).
    uint4 w_cur = wp[size_t(r_grp) * 256u];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    auto from0 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 0) ? v : peer;
    };
    auto from1 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 1) ? v : peer;
    };

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;

        // Unconditional barrier structure (no "+R" on barrier-containing loops) + single-site triplet decoder
        // + zero-SMEM __shfl_xor_sync(16) + zero-extra-VGPR in-place 2-deep prefetch!
#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            load_sub(g, c * 2 + sub);
            if (sub == 1) wp += 768u;
#pragma unroll 1
            for (int t = 0; t < 2; ++t) {
                const int idx = sub * 2 + t;
                uint32_t w0, w1, w2;
                if (idx == 0) {
                    w0 = from0(w_cur.x);
                    w1 = from0(w_cur.y);
                    w2 = from0(w_cur.z);
                } else if (idx == 1) {
                    w0 = from0(w_cur.w);
                    w1 = from1(w_cur.x);
                    w2 = from1(w_cur.y);
                    if (r_grp == 0) w_cur = wp[512u];
                } else if (idx == 2) {
                    w0 = from1(w_cur.z);
                    w1 = from1(w_cur.w);
                    w2 = from0(w_cur.x);
                    if (r_grp == 1 && step + 1 < 4) w_cur = wp[256u];
                } else {
                    w0 = from0(w_cur.y);
                    w1 = from0(w_cur.z);
                    w2 = from0(w_cur.w);
                    if (r_grp == 0 && step + 1 < 4) w_cur = wp[0];
                }
                if (rem_g > 0) {
                    u3_dp12_u4_rN<4, kRowStride>(w0, w1, w2, u.sx + my_r0 * kRowStride, xoff + (t << 3), rem_g, a0, a1, a2, a3);
                }
                asm volatile("" ::: "memory");
            }
            if (sub == 0) __syncthreads();
        }

        if (c == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(w_slot)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            if (rem_g >= 1) acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[(my_r0 + 0) * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
            if (rem_g >= 2) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[(my_r0 + 1) * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
            if (rem_g >= 3) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[(my_r0 + 2) * 4 + k4] * 7u + 256u * 896u)), sc, acc2);
            if (rem_g >= 4) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[(my_r0 + 3) * 4 + k4] * 7u + 256u * 896u)), sc, acc3);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
        }
        if (step < 3) __syncthreads();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);

    // Convergent WAR barrier before union-aliased u.sm write!
    __syncthreads();
    if (k4 == 0) {
        const int col32 = warp * 4 + r4;
        const int row_out = b32 * 32 + col32;
        auto store_sm = [&](int ri, float a_v) {
            const float v = a_v * (x_scales[row_base + ri] * out_scale);
            u.sm[ri][col32] = (row_out < logical_n_out && !isnan(v)) ? v : -INFINITY;
        };
        if (rem_g >= 1) store_sm(my_r0 + 0, acc0);
        if (rem_g >= 2) store_sm(my_r0 + 1, acc1);
        if (rem_g >= 3) store_sm(my_r0 + 2, acc2);
        if (rem_g >= 4) store_sm(my_r0 + 3, acc3);
    }
    __syncthreads();

    // All 8 warps reduce all 8 rows in parallel (warp w owns row w, 32 lanes = 32 output cols).
    if (warp < rem) {
        const float v = u.sm[warp][lane];
        const int32_t row_out = b32 * 32 + lane;
        int32_t idx = (v > -INFINITY) ? row_out : logical_n_out;
        float m = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
        if (lane == 0) {
            const size_t o = size_t(row_base + warp) * size_t(num_blocks) + size_t(b32);
            bmax[o] = m;
            bidx[o] = idx;
            bsum[o] = e;
        }
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R9-C (HIP-only): Single-pass 32-row/CTA, Warp-Shuffle 2-group x 8-row U3_g256 r16 lm_head argmax.
// Wave R12-A2: Precompute 8x256-elem unsigned byte sums per row ONCE (<= 16 CTAs, 0 LDS, 0 barrier, < 2 us)
// so 3,880 LM-head CTAs skip redundant inner-loop dp4a+swizzle sxs reductions & free 256 B LDS + VGPRs.
__global__ void __launch_bounds__(256, 4)
imma_u3_precompute_x_gsums_kernel(const uint32_t* __restrict__ x_u32,
                                  uint32_t* __restrict__ x_gsums,
                                  int rows) {
    const int r = int(blockIdx.x);
    if (r >= rows) return;
    const int tid = int(threadIdx.x);
    const int g8 = tid >> 5;   // 0..7 (each group has 64 u32 = 256 u8)
    const int lane = tid & 31; // 0..31 (each lane loads 2 u32 = 8 u8)
    const uint2 v = reinterpret_cast<const uint2*>(x_u32 + size_t(r) * 512u + size_t(g8) * 64u)[lane];
    uint32_t s = __dp4a(v.x, 0x01010101u, __dp4a(v.y, 0x01010101u, 0u));
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    if (lane == 0) {
        x_gsums[size_t(r) * 8u + size_t(g8)] = s;
    }
}

// Eliminates 2x 99.5 MiB Sym-TP2 half-vocab rescan on B=8 --batch-mtp (16-row verify) while fitting
// strictly inside the 896 KiB decode scratch (16 * 3880 * 12 + 32896 + 512 = 778,368 B <= 917,504 B):
//   - Wave R12-A2: __launch_bounds__(256, 4) (<= 64 VGPR -> 4 CTAs/CU!), precomputed x_gsums[rows*8],
//     zero-loop 1x uint4 coalesced load_sub, and unblocked 2-deep weight prefetch (no memory clobbers).
//   - 4,288 B raw LDS (u.sx[16*67]), 0 LMEM spill, 0 flat_load_dwordx4, 0-ULP exact!
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r16_32row_argmax_kernel(const uint4* __restrict__ w_u4,
                                           const uint2* __restrict__ w_meta,
                                           const uint32_t* __restrict__ x_u32,
                                           const float* __restrict__ x_scales,
                                           const uint32_t* __restrict__ x_gsums,
                                           float* __restrict__ bmax,
                                           int32_t* __restrict__ bidx,
                                           float* __restrict__ bsum,
                                           int num_blocks, int logical_n_out,
                                           int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int half32 = b32 & 1;
    const int row_base = int(blockIdx.y) * 16;
    const int rem = min(16, total_rows - row_base);
    if (rem <= 0) return;

    const int warp = tid >> 5;   // 0..7 (each warp owns 4 output rows x 4 k4 = 16 weight slots)
    const int lane = tid & 31;   // 0..31
    const int r_grp = lane >> 4; // 0 -> rows 0..7, 1 -> rows 8..15
    const int lt16 = lane & 15;  // r4*4 + k4
    const int r4 = lt16 >> 2;    // 0..3
    const int k4 = lt16 & 3;     // 0..3
    const int w_slot = half32 * 128 + warp * 16 + lt16;

    constexpr int kRowStride = 67; // [0..15]=g0, [16..31]=g1, [32]=pad, [33..48]=g2, [49..64]=g3, [65..66]=pad; 8*67=536==24(mod 32) -> 0-way RDNA2 LDS bank conflict!
    __shared__ union {
        uint32_t sx[16 * kRowStride]; // 4,288 B
        float sm[16][32];             // 2,048 B (epilogue: 16 rows x 32 output cols)
    } u;
    static_assert(sizeof(u) == 4288u, "r16_32row raw LDS must stay 4,288 B");

    const int my_r0 = r_grp * 8;
    const int xoff = (k4 >> 1) * 33 + (k4 & 1) * 16;

    // CTA-uniform 64-bit SGPR base pointers + compact 32-bit per-lane offsets (saves ~12 VGPRs).
    const uint32_t* const x_base = x_u32 + size_t(row_base) * 512u;
    const uint4* const w_base = w_u4 + size_t(b64) * 12u * 256u;
    const uint2* const wm_base = w_meta + size_t(b64) * 256u;
    const uint32_t* const xg_base = x_gsums + size_t(row_base) * 8u;

    const int load_row = tid >> 4;        // 0..15
    const int load_grp4 = (tid >> 2) & 3; // 0..3
    const int load_u4 = tid & 3;          // 0..3
    const int load_dst = load_row * kRowStride + (load_grp4 >> 1) * 33 + (load_grp4 & 1) * 16 + load_u4 * 4;
    const uint32_t load_x_off = uint32_t(load_row * 512 + load_grp4 * 64 + load_u4 * 4);

    auto load_sub = [&](int g, int q) {
        uint4 v = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (load_row < rem) {
            const uint32_t off = load_x_off + uint32_t(g * 256 + q * 16);
            v = *reinterpret_cast<const uint4*>(x_base + off);
        }
        uint32_t* dst = u.sx + load_dst;
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
        __syncthreads();
    };

    // r_grp==0 holds wa (w_base[w_slot]), r_grp==1 holds wb (w_base[256 + w_slot]).
    uint32_t w_off = uint32_t(w_slot);
    uint4 w_cur = w_base[w_off + uint32_t(r_grp * 256)];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint32_t a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    auto from0 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 0) ? v : peer;
    };
    auto from1 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 1) ? v : peer;
    };

    // Wave R17-E: Branchless 4-step SWAR 6-bit-per-byte shift-register loop.
    // Keeps #pragma unroll 1 (bounding peak LDS read VGPRs <= 64, 0 spill, 4 CTA/CU) while
    // eliminating all 40x s_and_saveexec/s_cbranch_execz branches from dynamic if (p == 0..3).
    auto run_triplet = [&](uint32_t w0, uint32_t w1, uint32_t w2, int sx_t_off) {
        const uint32_t* const sx_g = u.sx + my_r0 * kRowStride + xoff + sx_t_off;
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t ka = w0 & 0x07070707u;
            const uint32_t kb = (w0 >> 3) & 0x07070707u;
            w0 = ((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0xFCFCFCFCu);
            w1 = ((w1 >> 6) & 0x03030303u) | ((w2 << 2) & 0xFCFCFCFCu);
            w2 = (w2 >> 6) & 0x03030303u;
            const uint32_t* q = sx_g + (p << 1);
            a0 = __dp4a(ka, q[0 * kRowStride + 0], a0); a0 = __dp4a(kb, q[0 * kRowStride + 1], a0);
            a1 = __dp4a(ka, q[1 * kRowStride + 0], a1); a1 = __dp4a(kb, q[1 * kRowStride + 1], a1);
            a2 = __dp4a(ka, q[2 * kRowStride + 0], a2); a2 = __dp4a(kb, q[2 * kRowStride + 1], a2);
            a3 = __dp4a(ka, q[3 * kRowStride + 0], a3); a3 = __dp4a(kb, q[3 * kRowStride + 1], a3);
            a4 = __dp4a(ka, q[4 * kRowStride + 0], a4); a4 = __dp4a(kb, q[4 * kRowStride + 1], a4);
            a5 = __dp4a(ka, q[5 * kRowStride + 0], a5); a5 = __dp4a(kb, q[5 * kRowStride + 1], a5);
            a6 = __dp4a(ka, q[6 * kRowStride + 0], a6); a6 = __dp4a(kb, q[6 * kRowStride + 1], a6);
            a7 = __dp4a(ka, q[7 * kRowStride + 0], a7); a7 = __dp4a(kb, q[7 * kRowStride + 1], a7);
        }
    };

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;

        // sub = 0: load q = c * 2
        load_sub(g, c * 2);
        {
            const uint32_t w0 = from0(w_cur.x);
            const uint32_t w1 = from0(w_cur.y);
            const uint32_t w2 = from0(w_cur.z);
            run_triplet(w0, w1, w2, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.w);
            const uint32_t w1 = from1(w_cur.x);
            const uint32_t w2 = from1(w_cur.y);
            // Prefetch wc into r_grp==0 while all 64 dp4a instructions execute!
            if (r_grp == 0) w_cur = w_base[w_off + 512u];
            run_triplet(w0, w1, w2, 8);
        }
        __syncthreads();

        // sub = 1: load q = c * 2 + 1
        load_sub(g, c * 2 + 1);
        w_off += 768u;
        {
            const uint32_t w0 = from1(w_cur.z);
            const uint32_t w1 = from1(w_cur.w);
            const uint32_t w2 = from0(w_cur.x);
            run_triplet(w0, w1, w2, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.y);
            const uint32_t w1 = from0(w_cur.z);
            const uint32_t w2 = from0(w_cur.w);
            // Single uniform prefetch for next step's wa (r_grp==0) / wb (r_grp==1); saves 2 divergent execz branches.
            if (step + 1 < 4) w_cur = w_base[w_off + uint32_t(r_grp * 256)];
            run_triplet(w0, w1, w2, 8);
        }

        if (c == 1) {
            const uint2 wm = wm_base[w_slot];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            const int g_k = g * 4 + k4;
            const int r_lim = rem - 1;
            auto xg_safe = [&](int r_local) -> uint32_t {
                const int rr = min(my_r0 + r_local, r_lim);
                return xg_base[uint32_t(rr * 8 + g_k)];
            };
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - xg_safe(0) * 7u + 256u * 896u)), sc, acc0);
            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - xg_safe(1) * 7u + 256u * 896u)), sc, acc1);
            acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - xg_safe(2) * 7u + 256u * 896u)), sc, acc2);
            acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - xg_safe(3) * 7u + 256u * 896u)), sc, acc3);
            acc4 = fmaf(float(int32_t((a4 << 1) - wsu8 - xg_safe(4) * 7u + 256u * 896u)), sc, acc4);
            acc5 = fmaf(float(int32_t((a5 << 1) - wsu8 - xg_safe(5) * 7u + 256u * 896u)), sc, acc5);
            acc6 = fmaf(float(int32_t((a6 << 1) - wsu8 - xg_safe(6) * 7u + 256u * 896u)), sc, acc6);
            acc7 = fmaf(float(int32_t((a7 << 1) - wsu8 - xg_safe(7) * 7u + 256u * 896u)), sc, acc7);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            a4 = 0u; a5 = 0u; a6 = 0u; a7 = 0u;
        }
        if (step < 3) __syncthreads();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    acc4 += __shfl_xor_sync(0xffffffffu, acc4, 1); acc4 += __shfl_xor_sync(0xffffffffu, acc4, 2);
    acc5 += __shfl_xor_sync(0xffffffffu, acc5, 1); acc5 += __shfl_xor_sync(0xffffffffu, acc5, 2);
    acc6 += __shfl_xor_sync(0xffffffffu, acc6, 1); acc6 += __shfl_xor_sync(0xffffffffu, acc6, 2);
    acc7 += __shfl_xor_sync(0xffffffffu, acc7, 1); acc7 += __shfl_xor_sync(0xffffffffu, acc7, 2);

    // Convergent WAR barrier before union-aliased u.sm write!
    __syncthreads();
    if (k4 == 0) {
        const int col32 = warp * 4 + r4;
        const int row_out = b32 * 32 + col32;
        const int r_lim = rem - 1;
        auto store_sm = [&](int r_local, float a_v) {
            const int ri = my_r0 + r_local;
            const int ri_safe = min(ri, r_lim);
            const float v = a_v * (x_scales[row_base + ri_safe] * out_scale);
            u.sm[ri][col32] = (row_out < logical_n_out && !isnan(v)) ? v : -INFINITY;
        };
        store_sm(0, acc0);
        store_sm(1, acc1);
        store_sm(2, acc2);
        store_sm(3, acc3);
        store_sm(4, acc4);
        store_sm(5, acc5);
        store_sm(6, acc6);
        store_sm(7, acc7);
    }
    __syncthreads();

    // 8 warps reduce up to 16 rows in 2 passes (warp w owns rows w and w+8, 32 lanes = 32 output cols).
#pragma unroll 1
    for (int half_r = 0; half_r < 2; ++half_r) {
        const int ri = half_r * 8 + warp;
        if (ri < rem) {
            const float v = u.sm[ri][lane];
            const int32_t row_out = b32 * 32 + lane;
            int32_t idx = (v > -INFINITY) ? row_out : logical_n_out;
            float m = v;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, m, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
            if (lane == 0) {
                const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b32);
                bmax[o] = m;
                bidx[o] = idx;
                bsum[o] = e;
            }
        }
    }
}

// Wave R19-B2b: Fail-closed toggle for HIP rows in [2..4] 1-pass 3-barrier branchless SWAR U3 LM-Head
// (replaces 28-barrier legacy imma_u3_g256_dense_rN_argmax_kernel<2|4, false> on B=2 Verify/Draft).

static inline bool imma_rocm_lmhead_r4_1pass_enabled() noexcept { return true; }

// Wave R19-B2b: 1-pass 8,576 B LDS, 3-barrier, 0-branch SWAR U3_g256 32-col/CTA LM-Head argmax for rows in [2..4].
// Loads full 2048-dim (512 u32/row) once into bank-conflict-free LDS (kRowStride=536 = 2*(4*66)+8),
// eliminates all 7 intra-loop barriers and all 40 dynamic if(p==0..3) branches, and uses 4-warp Wave32 epilogue.
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r4_32row_argmax_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          const uint32_t* __restrict__ x_gsums,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int num_blocks, int logical_n_out,
                                          int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int half32 = b32 & 1;
    const int row_base = int(blockIdx.y) * 4;
    const int rem = min(4, total_rows - row_base);
    if (rem <= 0) return;

    const int warp = tid >> 5;   // 0..7 (each warp owns 4 output rows x 4 k4 = 16 weight slots)
    const int lane = tid & 31;   // 0..31
    const int r_grp = lane >> 4; // 0 -> rows 0..1, 1 -> rows 2..3
    const int lt16 = lane & 15;  // r4*4 + k4
    const int r4 = lt16 >> 2;    // 0..3
    const int k4 = lt16 & 3;     // 0..3
    const int w_slot = half32 * 128 + warp * 16 + lt16;

    // 2 halves (g=0,1) x 4 k4-groups x 66 words (64 active + 2 pad -> 0 bank conflict across k4) + 8 pad = 536.
    // 2*536 % 32 == 16 -> r_grp=0 uses banks 0..7 while r_grp=1 uses banks 16..23 (strict 0-way conflict!).
    constexpr int kRowStride = 536;
    __shared__ union {
        uint32_t sx[4 * kRowStride]; // 8,576 B (4 CTA/CU on gfx1030)
        float sm[4][32];             //   512 B (epilogue: 4 rows x 32 output cols)
    } u;
    static_assert(sizeof(u) == 8576u, "r4_32row raw LDS must stay 8,576 B");

    const int my_r0 = r_grp * 2;
    const uint32_t* const x_base = x_u32 + size_t(row_base) * 512u;
    const uint4* const w_base = w_u4 + size_t(b64) * 12u * 256u;
    const uint2* const wm_base = w_meta + size_t(b64) * 256u;
    const uint32_t* const xg_base = x_gsums + size_t(row_base) * 8u;

    // Single coalesced 1-pass load: 4 rows x 512 u32 = 512 uint4 (2 uint4 loads per thread).
#pragma unroll
    for (int pass_ld = 0; pass_ld < 2; ++pass_ld) {
        const int u4_idx = pass_ld * 256 + tid; // 0..511
        const int load_row = u4_idx >> 7;       // 0..3
        const int in_row_u4 = u4_idx & 127;     // 0..127
        const int lg = in_row_u4 >> 6;          // 0..1
        const int lk4 = (in_row_u4 >> 4) & 3;   // 0..3
        const int lw4 = in_row_u4 & 15;         // 0..15
        uint4 v = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (load_row < rem) {
            v = *reinterpret_cast<const uint4*>(x_base + uint32_t(load_row * 512 + in_row_u4 * 4));
        }
        uint32_t* dst = u.sx + load_row * kRowStride + lg * 264 + lk4 * 66 + lw4 * 4;
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
    }
    __syncthreads(); // Barrier #1: all 4 rows x 2048 dim resident in LDS (0 intra-loop barriers!)

    uint32_t w_off = uint32_t(w_slot);
    uint4 w_cur = w_base[w_off + uint32_t(r_grp * 256)];

    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u;
    auto from0 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 0) ? v : peer;
    };
    auto from1 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 1) ? v : peer;
    };

    const uint32_t* const sx_row_k4 = u.sx + my_r0 * kRowStride + k4 * 66;
    auto run_triplet = [&](uint32_t w0, uint32_t w1, uint32_t w2, int g, int q, int sx_t_off) {
        const uint32_t* const sx_g = sx_row_k4 + g * 264 + q * 16 + sx_t_off;
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t ka = w0 & 0x07070707u;
            const uint32_t kb = (w0 >> 3) & 0x07070707u;
            w0 = ((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0xFCFCFCFCu);
            w1 = ((w1 >> 6) & 0x03030303u) | ((w2 << 2) & 0xFCFCFCFCu);
            w2 = (w2 >> 6) & 0x03030303u;
            const uint32_t* qp = sx_g + (p << 1);
            a0 = __dp4a(ka, qp[0], a0);              a0 = __dp4a(kb, qp[1], a0);
            a1 = __dp4a(ka, qp[kRowStride + 0], a1); a1 = __dp4a(kb, qp[kRowStride + 1], a1);
        }
    };

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;

        {
            const uint32_t w0 = from0(w_cur.x);
            const uint32_t w1 = from0(w_cur.y);
            const uint32_t w2 = from0(w_cur.z);
            run_triplet(w0, w1, w2, g, c * 2, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.w);
            const uint32_t w1 = from1(w_cur.x);
            const uint32_t w2 = from1(w_cur.y);
            if (r_grp == 0) w_cur = w_base[w_off + 512u];
            run_triplet(w0, w1, w2, g, c * 2, 8);
        }

        w_off += 768u;
        {
            const uint32_t w0 = from1(w_cur.z);
            const uint32_t w1 = from1(w_cur.w);
            const uint32_t w2 = from0(w_cur.x);
            if (r_grp == 1 && step + 1 < 4) w_cur = w_base[w_off + 256u];
            run_triplet(w0, w1, w2, g, c * 2 + 1, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.y);
            const uint32_t w1 = from0(w_cur.z);
            const uint32_t w2 = from0(w_cur.w);
            if (r_grp == 0 && step + 1 < 4) w_cur = w_base[w_off];
            run_triplet(w0, w1, w2, g, c * 2 + 1, 8);
        }

        if (c == 1) {
            const uint2 wm = wm_base[w_slot];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            const int g_k = g * 4 + k4;
            const int r_lim = rem - 1;
            const uint32_t xg0 = xg_base[uint32_t(min(my_r0 + 0, r_lim) * 8 + g_k)];
            const uint32_t xg1 = xg_base[uint32_t(min(my_r0 + 1, r_lim) * 8 + g_k)];
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - xg0 * 7u + 256u * 896u)), sc, acc0);
            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - xg1 * 7u + 256u * 896u)), sc, acc1);
            a0 = 0u;
            a1 = 0u;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    // Barrier #2: convergent WAR barrier before union-aliased u.sm write!
    __syncthreads();
    if (k4 == 0) {
        const int col32 = warp * 4 + r4;
        const int row_out = b32 * 32 + col32;
        const int r_lim = rem - 1;
        auto store_sm = [&](int r_local, float a_v) {
            const int ri = my_r0 + r_local;
            const int ri_safe = min(ri, r_lim);
            const float v = a_v * (x_scales[row_base + ri_safe] * out_scale);
            u.sm[ri][col32] = (row_out < logical_n_out && !isnan(v)) ? v : -INFINITY;
        };
        store_sm(0, acc0);
        store_sm(1, acc1);
    }
    __syncthreads(); // Barrier #3: publish u.sm[4][32] for 4-warp Wave32 argmax

    // First rem warps reduce rows 0..rem-1 in parallel in a single pass (32 lanes = 32 output cols).
    if (warp < rem) {
        const float v = u.sm[warp][lane];
        const int32_t row_out = b32 * 32 + lane;
        int32_t idx = (v > -INFINITY) ? row_out : logical_n_out;
        float m = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
        if (lane == 0) {
            const size_t o = size_t(row_base + warp) * size_t(num_blocks) + size_t(b32);
            bmax[o] = m;
            bidx[o] = idx;
            bsum[o] = e;
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r4_32row_argmax_opt_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          const uint32_t* __restrict__ x_gsums,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int num_blocks, int logical_n_out,
                                          int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int half32 = b32 & 1;
    const int row_base = int(blockIdx.y) * 4;
    const int rem = min(4, total_rows - row_base);
    if (rem <= 0) return;

    const int warp = tid >> 5;   // 0..7 (each warp owns 4 output rows x 4 k4 = 16 weight slots)
    const int lane = tid & 31;   // 0..31
    const int r_grp = lane >> 4; // 0 -> rows 0..1, 1 -> rows 2..3
    const int lt16 = lane & 15;  // r4*4 + k4
    const int r4 = lt16 >> 2;    // 0..3
    const int k4 = lt16 & 3;     // 0..3
    const int w_slot = half32 * 128 + warp * 16 + lt16;

    // 2 halves (g=0,1) x 4 k4-groups x 66 words (64 active + 2 pad -> 0 bank conflict across k4) + 8 pad = 536.
    // 2*536 % 32 == 16 -> r_grp=0 uses banks 0..7 while r_grp=1 uses banks 16..23 (strict 0-way conflict!).
    constexpr int kRowStride = 536;
    __shared__ union {
        uint32_t sx[4 * kRowStride]; // 8,576 B (4 CTA/CU on gfx1030)
        float sm[4][32];             //   512 B (epilogue: 4 rows x 32 output cols)
    } u;
    static_assert(sizeof(u) == 8576u, "r4_32row raw LDS must stay 8,576 B");

    const int my_r0 = r_grp * 2;
    const uint32_t* const x_base = x_u32 + size_t(row_base) * 512u;
    const uint4* const w_base = w_u4 + size_t(b64) * 12u * 256u;
    const uint2* const wm_base = w_meta + size_t(b64) * 256u;
    const uint32_t* const xg_base = x_gsums + size_t(row_base) * 8u;

    // Single coalesced 1-pass load: 4 rows x 512 u32 = 512 uint4 (2 uint4 loads per thread).
#pragma unroll
    for (int pass_ld = 0; pass_ld < 2; ++pass_ld) {
        const int u4_idx = pass_ld * 256 + tid; // 0..511
        const int load_row = u4_idx >> 7;       // 0..3
        const int in_row_u4 = u4_idx & 127;     // 0..127
        const int lg = in_row_u4 >> 6;          // 0..1
        const int lk4 = (in_row_u4 >> 4) & 3;   // 0..3
        const int lw4 = in_row_u4 & 15;         // 0..15
        uint4 v = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (load_row < rem) {
            v = *reinterpret_cast<const uint4*>(x_base + uint32_t(load_row * 512 + in_row_u4 * 4));
        }
        uint32_t* dst = u.sx + load_row * kRowStride + lg * 264 + lk4 * 66 + lw4 * 4;
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
    }
    __syncthreads(); // Barrier #1: all 4 rows x 2048 dim resident in LDS (0 intra-loop barriers!)

    uint32_t w_off = uint32_t(w_slot);
    uint4 w_cur = w_base[w_off + uint32_t(r_grp * 256)];
    const uint2 wm_pre = wm_base[w_slot];

    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u;
    auto from0 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 0) ? v : peer;
    };
    auto from1 = [&](uint32_t v) -> uint32_t {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 16);
        return (r_grp == 1) ? v : peer;
    };

    const uint32_t* const sx_row_k4 = u.sx + my_r0 * kRowStride + k4 * 66;
    auto run_triplet = [&](uint32_t w0, uint32_t w1, uint32_t w2, int g, int q, int sx_t_off) {
        const uint32_t* const sx_g = sx_row_k4 + g * 264 + q * 16 + sx_t_off;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t ka = w0 & 0x07070707u;
            const uint32_t kb = (w0 >> 3) & 0x07070707u;
            w0 = ((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0xFCFCFCFCu);
            w1 = ((w1 >> 6) & 0x03030303u) | ((w2 << 2) & 0xFCFCFCFCu);
            w2 = (w2 >> 6) & 0x03030303u;
            const uint32_t* qp = sx_g + (p << 1);
            a0 = __dp4a(ka, qp[0], a0);              a0 = __dp4a(kb, qp[1], a0);
            a1 = __dp4a(ka, qp[kRowStride + 0], a1); a1 = __dp4a(kb, qp[kRowStride + 1], a1);
        }
    };

#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;

        {
            const uint32_t w0 = from0(w_cur.x);
            const uint32_t w1 = from0(w_cur.y);
            const uint32_t w2 = from0(w_cur.z);
            run_triplet(w0, w1, w2, g, c * 2, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.w);
            const uint32_t w1 = from1(w_cur.x);
            const uint32_t w2 = from1(w_cur.y);
            if (r_grp == 0) w_cur = w_base[w_off + 512u];
            run_triplet(w0, w1, w2, g, c * 2, 8);
        }

        w_off += 768u;
        {
            const uint32_t w0 = from1(w_cur.z);
            const uint32_t w1 = from1(w_cur.w);
            const uint32_t w2 = from0(w_cur.x);
            if (r_grp == 1 && step + 1 < 4) w_cur = w_base[w_off + 256u];
            run_triplet(w0, w1, w2, g, c * 2 + 1, 0);
        }
        {
            const uint32_t w0 = from0(w_cur.y);
            const uint32_t w1 = from0(w_cur.z);
            const uint32_t w2 = from0(w_cur.w);
            if (r_grp == 0 && step + 1 < 4) w_cur = w_base[w_off];
            run_triplet(w0, w1, w2, g, c * 2 + 1, 8);
        }

        if (c == 1) {
            const uint2 wm = wm_pre;
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            const int g_k = g * 4 + k4;
            const int r_lim = rem - 1;
            const uint32_t xg0 = xg_base[uint32_t(min(my_r0 + 0, r_lim) * 8 + g_k)];
            const uint32_t xg1 = xg_base[uint32_t(min(my_r0 + 1, r_lim) * 8 + g_k)];
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - xg0 * 7u + 256u * 896u)), sc, acc0);
            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - xg1 * 7u + 256u * 896u)), sc, acc1);
            a0 = 0u;
            a1 = 0u;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    // Barrier #2: convergent WAR barrier before union-aliased u.sm write!
    __syncthreads();
    if (k4 == 0) {
        const int col32 = warp * 4 + r4;
        const int row_out = b32 * 32 + col32;
        const int r_lim = rem - 1;
        auto store_sm = [&](int r_local, float a_v) {
            const int ri = my_r0 + r_local;
            const int ri_safe = min(ri, r_lim);
            const float v = a_v * (x_scales[row_base + ri_safe] * out_scale);
            u.sm[ri][col32] = (row_out < logical_n_out && !isnan(v)) ? v : -INFINITY;
        };
        store_sm(0, acc0);
        store_sm(1, acc1);
    }
    __syncthreads(); // Barrier #3: publish u.sm[4][32] for 4-warp Wave32 argmax

    // First rem warps reduce rows 0..rem-1 in parallel in a single pass (32 lanes = 32 output cols).
    if (warp < rem) {
        const float v = u.sm[warp][lane];
        const int32_t row_out = b32 * 32 + lane;
        int32_t idx = (v > -INFINITY) ? row_out : logical_n_out;
        float m = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
        if (lane == 0) {
            const size_t o = size_t(row_base + warp) * size_t(num_blocks) + size_t(b32);
            bmax[o] = m;
            bidx[o] = idx;
            bsum[o] = e;
        }
    }
}


static inline bool imma_u3_try_launch_r4_32row_argmax(
    const uint4* w_u4, const uint2* w_meta,
    const ImmaCompactX& cx, uint8_t* base, size_t x_need, size_t scratch_bytes,
    int local_eff, int n_pad, int rows, float out_scale, cudaStream_t st,
    float*& d_bmax, int32_t*& d_bidx, float*& d_bsum, int& out_blk) noexcept {
    if (rows < 2 || rows > 4 || !imma_rocm_lmhead_r4_1pass_enabled()) return false;
    const int blocks32 = (local_eff + 31) / 32;
    const size_t gsums_b = imma_u4_align16(size_t(rows) * 8u * sizeof(uint32_t));
    const size_t bm32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
    const size_t bi32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(int32_t));
    const size_t bs32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
    if (blocks32 < 1 || blocks32 * 32 > n_pad ||
        x_need + gsums_b + bm32 + bi32 + bs32 > scratch_bytes ||
        ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) != 0u)) {
        return false;
    }
    auto* d_xgsums = reinterpret_cast<uint32_t*>(base);
    auto* b32_base = base + gsums_b;
    d_bmax = reinterpret_cast<float*>(b32_base);
    d_bidx = reinterpret_cast<int32_t*>(b32_base + bm32);
    d_bsum = reinterpret_cast<float*>(b32_base + bm32 + bi32);
    imma_u3_precompute_x_gsums_kernel<<<unsigned(rows), 256u, 0, st>>>(
        cx.x_u32, d_xgsums, rows);
    constexpr bool kLmheadR4Opt = false;
    if (kLmheadR4Opt) {
        imma_u3_g256_dense_r4_32row_argmax_opt_kernel<<<dim3(unsigned(blocks32), 1u), 256u, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_xgsums,
            d_bmax, d_bidx, d_bsum, blocks32, local_eff, rows, out_scale);
    } else {
        imma_u3_g256_dense_r4_32row_argmax_kernel<<<dim3(unsigned(blocks32), 1u), 256u, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_xgsums,
            d_bmax, d_bidx, d_bsum, blocks32, local_eff, rows, out_scale);
    }
    out_blk = blocks32;
    return true;
}
#endif

// Wave CDM-9C1: Single-pass 16-row/CTA, 4-group x 64T U3_g256 r8 lm_head argmax.
// Eliminates 2x 198.5 MiB vocab rescan on B=8 while holding <= 2,048 B raw SMEM, <= 64 VGPR, 0 LMEM, 0 ATOM, 0-ULP!
// Thread mapping (256T): grp = tid >> 6 in {0..3} owns rows [grp*2, grp*2+1]; lt64 = tid & 63 = r16*4 + k4.
// Front 192 threads (grp < 3) load all 3 x 64 uint4 weight slices for the 16-row tile once per step,
// publishing one triplet at a time through u.work.s_w[3][64] (768 B) while u.work.sx[8 * 36] (1,152 B) streams 8 words/k4.
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_16row_argmax_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int num_blocks, int logical_n_out,
                                          int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b16 = int(blockIdx.x);
    const int b64 = b16 >> 2;
    const int sub4 = b16 & 3;
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    if (rem <= 0) return;

    const int grp = tid >> 6;  // 0..3: weight-slice loader (0..2) AND row-pair worker (rows grp*2, grp*2+1)
    const int lt64 = tid & 63; // r16 * 4 + k4
    const int r16 = lt64 >> 2; // 0..15
    const int k4 = lt64 & 3;   // 0..3

    constexpr int kRowStride = 36; // 4 k4 groups x 9 words (8 active + 1 pad -> 0 bank conflict)
    __shared__ union {
        struct {
            uint32_t sx[8 * kRowStride]; // 1,152 B
            uint32_t s_w[3][64];         //   768 B -> 1,920 B
        } work;
        float sm[8][16];                 //   512 B
    } u;
    __shared__ uint32_t sxs[8 * 4];      //   128 B -> 2,048 B total raw SMEM (<= 3,072 B cliff!)
    static_assert(sizeof(u) + sizeof(sxs) == 2048u, "r8_16row raw SMEM must stay exactly 2,048 B");

    const uint4* const wp_base = w_u4 + size_t(b64) * 12u * 256u + size_t(sub4 * 64 + lt64);
    uint4 w_ld = (grp < 3) ? wp_base[size_t(grp) * 256u] : make_uint4(0u, 0u, 0u, 0u);

    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u;
    const int my_r0 = grp * 2;
    const int rem_g = (my_r0 < rem) ? min(2, rem - my_r0) : 0;

    const int load_row = tid >> 5;       // 0..7
    const int load_k4 = (tid >> 3) & 3;  // 0..3
    const int load_w8 = tid & 7;         // 0..7
    const int sx_dst = load_row * kRowStride + load_k4 * 9 + load_w8;

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int seg = step & 1;
#pragma unroll 1
        for (int c_idx = 0; c_idx < 4; ++c_idx) {
            if (step > 0 || c_idx > 0) __syncthreads();
            if (load_row < rem) {
                const int x_idx = (g * 4 + load_k4) * 64 + seg * 32 + c_idx * 8 + load_w8;
                const uint32_t xv = x_u32[size_t(row_base + load_row) * 512u + size_t(x_idx)];
                u.work.sx[sx_dst] = xv;
                uint32_t ls = __dp4a(xv, 0x01010101u, 0u);
                ls += __shfl_xor_sync(0xffffffffu, ls, 4);
                ls += __shfl_xor_sync(0xffffffffu, ls, 2);
                ls += __shfl_xor_sync(0xffffffffu, ls, 1);
                if (load_w8 == 0) {
                    const int sidx = load_row * 4 + load_k4;
                    if (seg == 0 && c_idx == 0) sxs[sidx] = ls;
                    else sxs[sidx] += ls;
                }
            }
            if (c_idx == 0) {
                if (grp == 0) {
                    u.work.s_w[0][lt64] = w_ld.x;
                    u.work.s_w[1][lt64] = w_ld.y;
                    u.work.s_w[2][lt64] = w_ld.z;
                }
            } else if (c_idx == 1) {
                if (grp == 0) {
                    u.work.s_w[0][lt64] = w_ld.w;
                } else if (grp == 1) {
                    u.work.s_w[1][lt64] = w_ld.x;
                    u.work.s_w[2][lt64] = w_ld.y;
                }
            } else if (c_idx == 2) {
                if (grp == 1) {
                    u.work.s_w[0][lt64] = w_ld.z;
                    u.work.s_w[1][lt64] = w_ld.w;
                } else if (grp == 2) {
                    u.work.s_w[2][lt64] = w_ld.x;
                }
            } else {
                if (grp == 2) {
                    u.work.s_w[0][lt64] = w_ld.y;
                    u.work.s_w[1][lt64] = w_ld.z;
                    u.work.s_w[2][lt64] = w_ld.w;
                }
            }
            __syncthreads();
            if (c_idx == 3 && step + 1 < 4 && grp < 3) {
                w_ld = wp_base[size_t((step + 1) * 3 + grp) * 256u];
            }
            if (rem_g > 0) {
                const uint32_t w0 = u.work.s_w[0][lt64];
                const uint32_t w1 = u.work.s_w[1][lt64];
                const uint32_t w2 = u.work.s_w[2][lt64];
                uint32_t d2 = 0u, d3 = 0u;
                u3_dp12_u4_rN<2, kRowStride>(w0, w1, w2, u.work.sx + my_r0 * kRowStride, k4 * 9, rem_g, a0, a1, d2, d3);
            }
        }
        if (seg == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(sub4 * 64 + lt64)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            if (rem_g >= 1) {
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[my_r0 * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
            }
            if (rem_g >= 2) {
                acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[(my_r0 + 1) * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
            }
            a0 = 0u;
            a1 = 0u;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    // Convergent WAR barrier before union-aliased u.sm write!
    __syncthreads();
    if (k4 == 0) {
        const int row_out = b16 * 16 + r16;
        if (rem_g >= 1) {
            const float v0 = acc0 * (x_scales[row_base + my_r0] * out_scale);
            u.sm[my_r0][r16] = (row_out < logical_n_out && !isnan(v0)) ? v0 : -INFINITY;
        }
        if (rem_g >= 2) {
            const float v1 = acc1 * (x_scales[row_base + my_r0 + 1] * out_scale);
            u.sm[my_r0 + 1][r16] = (row_out < logical_n_out && !isnan(v1)) ? v1 : -INFINITY;
        }
    }
    __syncthreads();
    if (tid < 128) {
        const int ri = tid >> 4;
        const int l16 = tid & 15;
        const float v = (ri < rem) ? u.sm[ri][l16] : -INFINITY;
        const int32_t row_out = b16 * 16 + l16;
        int32_t idx = (v > -INFINITY) ? row_out : logical_n_out;
        float m = v;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        float e = (m > -INFINITY && v > -INFINITY && v > m - 20.0f) ? __expf(v - m) : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
        if (l16 == 0 && ri < rem) {
            const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b16);
            bmax[o] = m;
            bidx[o] = idx;
            bsum[o] = e;
        }
    }
}

// Wave X19-C: Single-pass 16-row/CTA, 4-group x 64T U3_g256 r8 dense logits kernel (for FastDF2 head).
// Reuses the proven V=61 2-Cluster r8_16row weight broadcast/SMEM layout, replacing the online-softmax
// epilogue with direct FP32 logits writeback (identical p-order accumulation -> 0-ULP vs rN_prequant).
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_16row_logits_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ y,
                                          int logical_n_out,
                                          int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b16 = int(blockIdx.x);
    const int b64 = b16 >> 2;
    const int sub4 = b16 & 3;
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    if (rem <= 0) return;

    const int grp = tid >> 6;  // 0..3: weight-slice loader (0..2) AND row-pair worker (my_r0, my_r0+1)
    const int lt64 = tid & 63; // r16 * 4 + k4
    const int r16 = lt64 >> 2; // 0..15
    const int k4 = lt64 & 3;   // 0..3

    constexpr int kRowStride = 36; // 4 k4 groups x 9 words (8 active + 1 pad -> 0 bank conflict)
    __shared__ struct {
        uint32_t sx[8 * kRowStride]; // 1,152 B
        uint32_t s_w[3][64];         //   768 B -> 1,920 B
    } work;
    __shared__ uint32_t sxs[8 * 4];  // 128 B -> 2,048 B total raw SMEM (<= 3,072 B cliff!)
    static_assert(sizeof(work) + sizeof(sxs) == 2048u, "r8_16row logits raw SMEM must stay exactly 2,048 B");

    const uint4* const wp_base = w_u4 + size_t(b64) * 12u * 256u + size_t(sub4 * 64 + lt64);
    uint4 w_ld = (grp < 3) ? wp_base[size_t(grp) * 256u] : make_uint4(0u, 0u, 0u, 0u);

    float acc0 = 0.0f, acc1 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u;
    const int my_r0 = grp * 2;
    const int rem_g = (my_r0 < rem) ? min(2, rem - my_r0) : 0;

    const int load_row = tid >> 5;      // 0..7
    const int load_k4 = (tid >> 3) & 3; // 0..3
    const int load_w8 = tid & 7;        // 0..7
    const int sx_dst = load_row * kRowStride + load_k4 * 9 + load_w8;

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int seg = step & 1;
#pragma unroll 1
        for (int c_idx = 0; c_idx < 4; ++c_idx) {
            if (step > 0 || c_idx > 0) __syncthreads();
            if (load_row < rem) {
                const int x_idx = (g * 4 + load_k4) * 64 + seg * 32 + c_idx * 8 + load_w8;
                const uint32_t xv = x_u32[size_t(row_base + load_row) * 512u + size_t(x_idx)];
                work.sx[sx_dst] = xv;
                uint32_t ls = __dp4a(xv, 0x01010101u, 0u);
                ls += __shfl_xor_sync(0xffffffffu, ls, 4);
                ls += __shfl_xor_sync(0xffffffffu, ls, 2);
                ls += __shfl_xor_sync(0xffffffffu, ls, 1);
                if (load_w8 == 0) {
                    const int sidx = load_row * 4 + load_k4;
                    if (seg == 0 && c_idx == 0) sxs[sidx] = ls;
                    else sxs[sidx] += ls;
                }
            }
            if (c_idx == 0) {
                if (grp == 0) {
                    work.s_w[0][lt64] = w_ld.x;
                    work.s_w[1][lt64] = w_ld.y;
                    work.s_w[2][lt64] = w_ld.z;
                }
            } else if (c_idx == 1) {
                if (grp == 0) {
                    work.s_w[0][lt64] = w_ld.w;
                } else if (grp == 1) {
                    work.s_w[1][lt64] = w_ld.x;
                    work.s_w[2][lt64] = w_ld.y;
                }
            } else if (c_idx == 2) {
                if (grp == 1) {
                    work.s_w[0][lt64] = w_ld.z;
                    work.s_w[1][lt64] = w_ld.w;
                } else if (grp == 2) {
                    work.s_w[2][lt64] = w_ld.x;
                }
            } else {
                if (grp == 2) {
                    work.s_w[0][lt64] = w_ld.y;
                    work.s_w[1][lt64] = w_ld.z;
                    work.s_w[2][lt64] = w_ld.w;
                }
            }
            __syncthreads();
            if (c_idx == 3 && step + 1 < 4 && grp < 3) {
                w_ld = wp_base[size_t((step + 1) * 3 + grp) * 256u];
            }
            if (rem_g > 0) {
                const uint32_t w0 = work.s_w[0][lt64];
                const uint32_t w1 = work.s_w[1][lt64];
                const uint32_t w2 = work.s_w[2][lt64];
                uint32_t d2 = 0u, d3 = 0u;
                u3_dp12_u4_rN<2, kRowStride>(w0, w1, w2, work.sx + my_r0 * kRowStride, k4 * 9, rem_g, a0, a1, d2, d3);
            }
        }
        if (seg == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(sub4 * 64 + lt64)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            if (rem_g >= 1) {
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[my_r0 * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
            }
            if (rem_g >= 2) {
                acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[(my_r0 + 1) * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
            }
            a0 = 0u;
            a1 = 0u;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    const int row_out = b16 * 16 + r16;
    if (k4 == 0 && row_out < logical_n_out) {
        if (rem_g >= 1) {
            y[size_t(row_base + my_r0) * size_t(logical_n_out) + size_t(row_out)] =
                acc0 * (x_scales[row_base + my_r0] * out_scale);
        }
        if (rem_g >= 2) {
            y[size_t(row_base + my_r0 + 1) * size_t(logical_n_out) + size_t(row_out)] =
                acc1 * (x_scales[row_base + my_r0 + 1] * out_scale);
        }
    }
}

// Wave M10-G: Single-pass 8-row U3_g256 lm_head argmax (eliminates 2x 198.7 MB vocab rescan on B=8!).
// 8-Pass L1/SLC streaming load (kRowStride=66, 0 bank conflict, 0-reload total X traffic, 0 staging VGPRs)
// + half-reused sxs[32] -> 2,240 B raw SMEM (~2,772 B ELF <= 3,072 B 4-Cluster cliff), 0 LMEM, 0 ATOM, 0-ULP!
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_argmax_kernel(const uint4* __restrict__ w_u4,
                                    const uint2* __restrict__ w_meta,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx,
                                    float* __restrict__ bsum,
                                    int num_blocks, int logical_n_out,
                                    int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    if (rem <= 0) return;

    const int r = tid >> 2;
    const int k4 = tid & 3;
    constexpr int kRowStride = 66; // [0..15]=g0, [16..31]=g1, [32]=pad, [33..48]=g2, [49..64]=g3, [65]=pad

    __shared__ union {
        uint32_t sx[8 * kRowStride]; // 2,112 B
        float sm[64];
    } u;
    __shared__ uint32_t sxs[8 * 4];  // 128 B (half-reused across g=0 and g=1) -> 2,240 B total raw SMEM!
#if defined(__MUSA_ARCH__)
    __shared__ union {
        uint32_t u[128];
        float f[128];
        int32_t i[128];
    } s_red; // 512 B -> 2,752 B total raw SMEM (<= 3,072 B)
#endif

    const int xoff = (k4 >> 1) * 33 + (k4 & 1) * 16;

    auto load_sub = [&](int g, int q) {
        const int load_row = tid >> 5;
        const int load_grp4 = (tid & 31) >> 3;
        const int load_l8 = tid & 7;
        uint32_t ls = 0u;
        if (load_row < rem) {
            const int load_dst = (load_grp4 >> 1) * 33 + (load_grp4 & 1) * 16 + load_l8 * 2;
            const uint32_t* xr = x_u32 + size_t(row_base + load_row) * 512u;
            const int x_idx = (g * 4 + load_grp4) * 64 + q * 16 + load_l8 * 2;
            const uint32_t lo0 = xr[x_idx + 0];
            const uint32_t lo1 = xr[x_idx + 1];
            u.sx[load_row * kRowStride + load_dst + 0] = lo0;
            u.sx[load_row * kRowStride + load_dst + 1] = lo1;
            ls = __dp4a(lo0, 0x01010101u, __dp4a(lo1, 0x01010101u, 0u));
#if !defined(__MUSA_ARCH__)
            ls += __shfl_xor_sync(0xffffffffu, ls, 4);
            ls += __shfl_xor_sync(0xffffffffu, ls, 2);
            ls += __shfl_xor_sync(0xffffffffu, ls, 1);
            if (load_l8 == 0) {
                const int sidx = load_row * 4 + load_grp4;
                if (q == 0) sxs[sidx] = ls;
                else sxs[sidx] += ls;
            }
#endif
        }
#if defined(__MUSA_ARCH__)
        if ((tid & 1) == 0) s_red.u[tid >> 1] = ls;
        __syncthreads();
        if ((tid & 1) == 1) s_red.u[tid >> 1] += ls;
        __syncthreads();
        if ((tid & 3) == 0) s_red.u[tid >> 1] += s_red.u[(tid >> 1) + 1];
        __syncthreads();
        if (load_l8 == 0 && load_row < rem) {
            const int sidx = load_row * 4 + load_grp4;
            const uint32_t sum8 = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 2];
            if (q == 0) sxs[sidx] = sum8;
            else sxs[sidx] += sum8;
        }
#endif
        __syncthreads();
    };

    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint32_t a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    // Wave M10-U2: 2-deep weight prefetch overlapping load_sub() SMEM staging & __syncthreads()!
    uint4 wa_cur = wp[0];

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;

        // Sub-pass 0: q = 2*c (words 0..15 of each of the 4 active groups)
        load_sub(g, c * 2);
        const uint4 wbv = wp[256u];
        u3_dp12_u4_r8<kRowStride>(wa_cur.x, wa_cur.y, wa_cur.z, u.sx, xoff + 0, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        asm volatile("" ::: "memory");
        u3_dp12_u4_r8<kRowStride>(wa_cur.w, wbv.x, wbv.y, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        const uint32_t wbv_z = wbv.z;
        const uint32_t wbv_w = wbv.w;
        const uint4 wcv = wp[512u];
        // Convergent WAR barrier before sub-pass 1 overwrites u.sx!
        __syncthreads();

        // Sub-pass 1: q = 2*c + 1 (words 16..31 of each of the 4 active groups)
        load_sub(g, c * 2 + 1);
        wp += 768u;
        u3_dp12_u4_r8<kRowStride>(wbv_z, wbv_w, wcv.x, u.sx, xoff + 0, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        if (step + 1 < 4) wa_cur = wp[0];
        asm volatile("" ::: "memory");
        u3_dp12_u4_r8<kRowStride>(wcv.y, wcv.z, wcv.w, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);

        if (c == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
            if (1 < rem) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
            if (2 < rem) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 4 + k4] * 7u + 256u * 896u)), sc, acc2);
            if (3 < rem) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 4 + k4] * 7u + 256u * 896u)), sc, acc3);
            if (4 < rem) acc4 = fmaf(float(int32_t((a4 << 1) - wsu8 - sxs[4 * 4 + k4] * 7u + 256u * 896u)), sc, acc4);
            if (5 < rem) acc5 = fmaf(float(int32_t((a5 << 1) - wsu8 - sxs[5 * 4 + k4] * 7u + 256u * 896u)), sc, acc5);
            if (6 < rem) acc6 = fmaf(float(int32_t((a6 << 1) - wsu8 - sxs[6 * 4 + k4] * 7u + 256u * 896u)), sc, acc6);
            if (7 < rem) acc7 = fmaf(float(int32_t((a7 << 1) - wsu8 - sxs[7 * 4 + k4] * 7u + 256u * 896u)), sc, acc7);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            a4 = 0u; a5 = 0u; a6 = 0u; a7 = 0u;
        }
        // Convergent WAR barrier before next step overwrites u.sx (and sxs when advancing g=0 -> g=1)!
        if (step < 3) __syncthreads();
    }

#if defined(__MUSA_ARCH__)
    auto red4_f32 = [&](float& v) {
        if ((tid & 1) == 0) s_red.f[tid >> 1] = v;
        __syncthreads();
        if ((tid & 1) == 1) s_red.f[tid >> 1] += v;
        __syncthreads();
        if ((tid & 3) == 0) v = s_red.f[tid >> 1] + s_red.f[(tid >> 1) + 1];
        __syncthreads();
    };
    red4_f32(acc0);
    if (1 < rem) red4_f32(acc1);
    if (2 < rem) red4_f32(acc2);
    if (3 < rem) red4_f32(acc3);
    if (4 < rem) red4_f32(acc4);
    if (5 < rem) red4_f32(acc5);
    if (6 < rem) red4_f32(acc6);
    if (7 < rem) red4_f32(acc7);
#else
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    acc4 += __shfl_xor_sync(0xffffffffu, acc4, 1); acc4 += __shfl_xor_sync(0xffffffffu, acc4, 2);
    acc5 += __shfl_xor_sync(0xffffffffu, acc5, 1); acc5 += __shfl_xor_sync(0xffffffffu, acc5, 2);
    acc6 += __shfl_xor_sync(0xffffffffu, acc6, 1); acc6 += __shfl_xor_sync(0xffffffffu, acc6, 2);
    acc7 += __shfl_xor_sync(0xffffffffu, acc7, 1); acc7 += __shfl_xor_sync(0xffffffffu, acc7, 2);
#endif

    // Convergent WAR barrier before union-aliased u.sm[64] reuse!
    __syncthreads();
    auto emit_row = [&](int ri, float acc_v, float row_xsc, bool need_end_sync) {
        if (k4 == 0) {
            const int row = b64 * 64 + r;
            const float v = acc_v * (row_xsc * out_scale);
            u.sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY;
        }
        __syncthreads();
#if defined(__MUSA_ARCH__)
        float v0 = 0.0f, v1 = 0.0f;
        if (tid < 32) {
            v0 = u.sm[tid];
            v1 = u.sm[tid + 32];
            const int32_t i0 = (v0 > -INFINITY) ? (b64 * 64 + tid) : logical_n_out;
            const int32_t i1 = (v1 > -INFINITY) ? (b64 * 64 + tid + 32) : logical_n_out;
            const bool take1 = (v1 > v0 || (v1 == v0 && i1 < i0));
            s_red.f[tid] = take1 ? v1 : v0;
            s_red.i[32 + tid] = take1 ? i1 : i0;
        }
        __syncthreads();
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            if (tid < off) {
                const float om = s_red.f[tid + off];
                const int32_t oi = s_red.i[32 + tid + off];
                const float cm = s_red.f[tid];
                const int32_t ci = s_red.i[32 + tid];
                if (om > cm || (om == cm && oi < ci)) {
                    s_red.f[tid] = om;
                    s_red.i[32 + tid] = oi;
                }
            }
            __syncthreads();
        }
        const float m = s_red.f[0];
        const int32_t idx = s_red.i[32];
        if (tid < 32) {
            float e = 0.0f;
            if (m > -INFINITY) {
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
            }
            s_red.f[64 + tid] = e;
        }
        __syncthreads();
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            if (tid < off) s_red.f[64 + tid] += s_red.f[64 + tid + off];
            __syncthreads();
        }
        if (tid == 0) {
            const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b64);
            bmax[o] = m;
            bidx[o] = idx;
            bsum[o] = s_red.f[64];
        }
#else
        if (tid < 32) {
            const float v0 = u.sm[tid];
            const float v1 = u.sm[tid + 32];
            const int32_t i0 = (v0 > -INFINITY) ? (b64 * 64 + tid) : logical_n_out;
            const int32_t i1 = (v1 > -INFINITY) ? (b64 * 64 + tid + 32) : logical_n_out;
            float m = (v1 > v0) ? v1 : v0;
            int32_t idx = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, m, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            float e = 0.0f;
            if (m > -INFINITY) {
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
            if (tid == 0) {
                const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b64);
                bmax[o] = m;
                bidx[o] = idx;
                bsum[o] = e;
            }
        }
#endif
        if (need_end_sync) __syncthreads();
    };
#pragma unroll 1
    for (int ri = 0; ri < rem; ++ri) {
        float acc_v = acc0;
        if (ri == 1) acc_v = acc1;
        else if (ri == 2) acc_v = acc2;
        else if (ri == 3) acc_v = acc3;
        else if (ri == 4) acc_v = acc4;
        else if (ri == 5) acc_v = acc5;
        else if (ri == 6) acc_v = acc6;
        else if (ri == 7) acc_v = acc7;
        emit_row(ri, acc_v, x_scales[row_base + ri], ri + 1 < rem);
    }
}

// ============================================================================
// Wave M1B (O-22): Single-Stream Dual-S80 Split U3_g256 lm_head
//   GPU0 computes blocks [0, half_blocks) on its 99.5 MiB half mirror;
//   GPU1 computes blocks [half_blocks, total_blocks) in-place on its full 199 MiB weight,
//   then a SINGLE CTA (512T) merges both halves with strict smallest-id tie-break (0 race, 0 LMEM!).
// ============================================================================
// Wave O-1B + Wave X2: 0-shfl + native SFU + 0 B extra SMEM (reclaims 512 B implicit shfl SMEM!).
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r1_argmax_range_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int block_start, int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int local_b = int(blockIdx.x);
    const int glob_b64 = block_start + local_b;
    const int r = tid >> 2;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[8];
    __shared__ int32_t s_ep[3]; // [0]=local_b, [1]=glob_b64, [2]=logical_n_out
    static_assert(sizeof(u) == 2048u && sizeof(u) + sizeof(sxs) + sizeof(s_ep) <= 2540u,
                  "U3 r1 range argmax must fit the mp_21 shared-memory budget");
    if (tid == 0) {
        s_ep[0] = local_b;
        s_ep[1] = glob_b64;
        s_ep[2] = logical_n_out;
    }

    // Wave X3.5: 256T parallel DP4A + 2-level tree (64T x 4 -> 8T x 8 = 12 steps, cuts 64-step serial DP4A!).
    const uint32_t x0 = x_u32[tid * 2 + 0];
    const uint32_t x1 = x_u32[tid * 2 + 1];
    u.sx[tid] = __dp4a(x0, 0x01010101u, __dp4a(x1, 0x01010101u, 0u));
    __syncthreads();
    if (tid < 64) {
        const int b = tid * 4;
        u.sx[256 + tid] = (u.sx[b] + u.sx[b + 1]) + (u.sx[b + 2] + u.sx[b + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const uint32_t* p = u.sx + 256 + tid * 8;
        sxs[tid] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    }
    __syncthreads();
    u.sx[tid * 2 + 0] = x0;
    u.sx[tid * 2 + 1] = x1;
    __syncthreads();

    int k_local_b = s_ep[0];
    HERD_KEEP_REG_1(k_local_b);
    const uint4* wp = w_u4 + size_t(k_local_b) * 12u * 256u + size_t(tid);
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        HERD_KEEP_REG_1(g);
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        const int gidx = g * 4 + k4;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            HERD_KEEP_REG_1(seg);
            u3_stream128_u4_rN<1, 512>(wp + size_t(g * 6 + seg * 3) * 256u, 256u,
                                       u.sx, gidx * 64 + seg * 32, 1, a0, d1, d2, d3);
        }
        const uint2 wm = w_meta[size_t(k_local_b) * 256u + size_t(tid)];
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
        const uint32_t wsu8 = (m >> 16) << 8;
        acc = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc);
    }

    // Convergent WAR barrier: all warps finish reading u.sx before writing union-aliased u.ep!
    __syncthreads();
    u.ep.sr[tid] = acc;
    __syncthreads();
    int e_local_b = s_ep[0];
    int e_glob_b64 = s_ep[1];
    int e_n_out = s_ep[2];
    HERD_KEEP_REG_3(e_local_b, e_glob_b64, e_n_out);
    if (k4 == 0) {
        const float a = (u.ep.sr[tid] + u.ep.sr[tid + 1]) + (u.ep.sr[tid + 2] + u.ep.sr[tid + 3]);
        const int row = e_glob_b64 * 64 + r;
        const float v = a * (x_scales[0] * out_scale);
        u.ep.sm[r] = (row < e_n_out && !isnan(v)) ? v : -INFINITY;
    }
    __syncthreads();
    if (tid < 8) {
        const int base8 = tid * 8;
        float m = u.ep.sm[base8];
        int32_t idx = (m > -INFINITY) ? (e_glob_b64 * 64 + base8) : e_n_out;
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float ov = u.ep.sm[base8 + k];
            const int32_t oi = (ov > -INFINITY) ? (e_glob_b64 * 64 + base8 + k) : e_n_out;
            if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
        }
        u.ep.m32[tid] = m;
        u.ep.i32[tid] = idx;
    }
    __syncthreads();
    if (tid < 32) {
        float m = u.ep.m32[0];
        int32_t idx = u.ep.i32[0];
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float om = u.ep.m32[k];
            const int32_t oi = u.ep.i32[k];
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        if (tid == 0) {
            u.ep.m_all = m;
            u.ep.i_all = idx;
        }
        const float v0 = u.ep.sm[tid];
        const float v1 = u.ep.sm[tid + 32];
        float e = 0.0f;
        if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
            if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
            if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
        }
        u.ep.e32[tid] = e;
    }
    __syncthreads();
    if (tid == 0) {
        const float* p = u.ep.e32;
        auto g4 = [p](int j) -> float {
            return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
        };
        const float e0 = g4(0) + g4(4);
        asm volatile("" ::: "memory");
        const float e1 = g4(2) + g4(6);
        const float even = e0 + e1;
        asm volatile("" ::: "memory");
        const float o0 = g4(1) + g4(5);
        asm volatile("" ::: "memory");
        const float o1 = g4(3) + g4(7);
        bmax[e_local_b] = u.ep.m_all;
        bidx[e_local_b] = u.ep.i_all;
        bsum[e_local_b] = even + (o0 + o1);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_rN_argmax_range_kernel(const uint4* __restrict__ w_u4,
                                          const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          float* __restrict__ bmax,
                                          int32_t* __restrict__ bidx,
                                          float* __restrict__ bsum,
                                          int block_start, int num_blocks,
                                          int logical_n_out, int total_rows, float out_scale) {
    static_assert(R == 2 || R == 3 || R == 4);
    const int tid = int(threadIdx.x);
    const int local_b = int(blockIdx.x);
    const int glob_b64 = block_start + local_b;
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;

    const int k4 = tid & 3;
    // Wave M10-A4 + Wave X2: 0-shfl + SFU + 0 B SMEM growth (reclaims 512 B implicit shfl SMEM!).
    constexpr int kRowStride = (R == 2) ? 260 : 132;
    constexpr bool kCheckRem = (R == 2);

    __shared__ union {
        uint32_t sx[(R == 2 ? R : 4) * kRowStride];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[(R == 2 ? R : 4) * 8];
    __shared__ int32_t s_ep[6]; // Wave X7-C: +24 B SMEM
    __shared__ uint64_t s_ptrs[2]; // Wave X8-B1: +16 B SMEM (R=2: 2184<=2208 B, R=4: 2280<=2304 B), parks x_u32/w_meta!
    uint32_t q_hi0 = 0x80808080u, q_hi1 = 0x80808080u;
    if (tid == 0) {
        s_ptrs[0] = reinterpret_cast<uint64_t>(x_u32);
        s_ptrs[1] = reinterpret_cast<uint64_t>(w_meta);
    }
    if constexpr (R == 2) {
        u3_load_prequant_r2_g0(x_u32, row_base, rem, u.sx, sxs, q_hi0, q_hi1);
    } else {
        u3_load_prequant_r4_tile(x_u32, row_base, rem, 0, u.sx, sxs);
    }
    if (tid == 0) {
        s_ep[0] = local_b;
        s_ep[1] = glob_b64;
        s_ep[2] = num_blocks;
        s_ep[3] = logical_n_out;
        s_ep[4] = row_base;
        s_ep[5] = rem;
    }

    int k_lb = local_b;
#if defined(__MUSA_ARCH__)
    HERD_KEEP_REG_1(k_lb);
#endif
    const uint4* wp = w_u4 + size_t(k_lb) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Each step consumes three uint4 vectors per lane. Keep one triplet
    // decoder live and share the weights across all active rows.
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        const int gidx = g * 4 + k4;
        const int xoff = (R == 2) ? (k4 * 65 + c * 32) : (k4 * 33);
        u3_stream128_u4_rN<R, kRowStride, kCheckRem>(wp, 256u, u.sx, xoff, kCheckRem ? rem : R, a0, a1, a2, a3);
        wp += 768u;
        if (c == 1) {
            const uint2* wm_p = reinterpret_cast<const uint2*>(s_ptrs[1]);
            const uint2 wm = wm_p[size_t(k_lb) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 8 + gidx] * 7u + 256u * 896u)), sc, acc0);
            if constexpr (R >= 2) if (R == 4 || 1 < rem) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 8 + gidx] * 7u + 256u * 896u)), sc, acc1);
            if constexpr (R >= 3) if (R == 4 || 2 < rem) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 8 + gidx] * 7u + 256u * 896u)), sc, acc2);
            if constexpr (R >= 4) if (R == 4 || 3 < rem) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 8 + gidx] * 7u + 256u * 896u)), sc, acc3);
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            if constexpr (R == 2) {
                if (g == 0) {
                    __syncthreads(); // Convergent WAR barrier before swapping g=1 into u.sx!
                    const int rh = tid >> 7;
                    const int lt = tid & 127;
                    const int dp = (lt >> 5) * 65 + (lt & 31) * 2;
                    if (rh < rem) {
                        u.sx[rh * 260 + dp + 0] = q_hi0;
                        u.sx[rh * 260 + dp + 1] = q_hi1;
                    }
                    __syncthreads();
                }
            }
        }
        if constexpr (R >= 3) {
            if (step + 1 < 4) {
                __syncthreads();
                u3_load_prequant_r4_tile(reinterpret_cast<decltype(x_u32)>(s_ptrs[0]),
                                         s_ep[4], s_ep[5], step + 1, u.sx, sxs);
            }
        }
    }
    // Convergent WAR barrier before reusing union-aliased u.ep! Also RAW barrier for s_ep[0..5].
    __syncthreads();
    int e_lb = s_ep[0];
    int e_gb64 = s_ep[1];
    int e_nblk = s_ep[2];
    int e_nout = s_ep[3];
    int e_rbase = s_ep[4];
    int e_rem = s_ep[5];
#if defined(__MUSA_ARCH__)
    HERD_KEEP_REG_6(e_lb, e_gb64, e_nblk, e_nout, e_rbase, e_rem);
#endif
    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {
        const int etid = int(threadIdx.x);
        const int er = etid >> 2;
        const int ek4 = etid & 3;
        u.ep.sr[etid] = acc_v;
        __syncthreads();
        if (ek4 == 0) {
            const float a = (u.ep.sr[etid] + u.ep.sr[etid + 1]) + (u.ep.sr[etid + 2] + u.ep.sr[etid + 3]);
            const int row = e_gb64 * 64 + er;
            const float v = a * (x_scales[e_rbase + ri] * out_scale);
            u.ep.sm[er] = (row < e_nout && !isnan(v)) ? v : -INFINITY;
        }
        __syncthreads();
        if (tid < 8) {
            const int base8 = tid * 8;
            float m = u.ep.sm[base8];
            int32_t idx = (m > -INFINITY) ? (e_gb64 * 64 + base8) : e_nout;
#pragma unroll 1
            for (int k = 1; k < 8; ++k) {
                const float ov = u.ep.sm[base8 + k];
                const int32_t oi = (ov > -INFINITY) ? (e_gb64 * 64 + base8 + k) : e_nout;
                if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
            }
            u.ep.m32[tid] = m;
            u.ep.i32[tid] = idx;
        }
        __syncthreads();
        if (tid < 32) {
            float m = u.ep.m32[0];
            int32_t idx = u.ep.i32[0];
#pragma unroll 1
            for (int k = 1; k < 8; ++k) {
                const float om = u.ep.m32[k];
                const int32_t oi = u.ep.i32[k];
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            if (tid == 0) {
                u.ep.m_all = m;
                u.ep.i_all = idx;
            }
            const float v0 = u.ep.sm[tid];
            const float v1 = u.ep.sm[tid + 32];
            float e = 0.0f;
            if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
                if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
            }
            u.ep.e32[tid] = e;
        }
        __syncthreads();
        if (tid == 0) {
            const float* p = u.ep.e32;
            auto g4 = [p](int j) -> float {
                return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
            };
            const float e0 = g4(0) + g4(4);
            asm volatile("" ::: "memory");
            const float e1 = g4(2) + g4(6);
            const float even = e0 + e1;
            asm volatile("" ::: "memory");
            const float o0 = g4(1) + g4(5);
            asm volatile("" ::: "memory");
            const float o1 = g4(3) + g4(7);
            const size_t o = size_t(e_rbase + ri) * size_t(e_nblk) + size_t(e_lb);
            bmax[o] = u.ep.m_all;
            bidx[o] = u.ep.i_all;
            bsum[o] = even + (o0 + o1);
        }
        if (need_end_sync) __syncthreads();
    };
#pragma unroll 1
    for (int ri = 0; ri < e_rem; ++ri) {
        float acc_v = acc0;
        if constexpr (R >= 2) { if (ri == 1) acc_v = acc1; }
        if constexpr (R >= 3) { if (ri == 2) acc_v = acc2; }
        if constexpr (R >= 4) { if (ri == 3) acc_v = acc3; }
        emit_row(ri, acc_v, ri + 1 < e_rem);
    }
}

// O-06a (lm_head last-arriver) result type: defined locally so the finish
// helper below is self-contained for host-extraction witnesses; the
// dispatcher passes the same-layout rows of U3LikeliestOut storage.



// Wave X4-B (CF-06): DRY 0-shfl 512T -> 128-slot staged SMEM online-argmax reducer (1,536 B <= 2,500 B).
__device__ __forceinline__ void u3_reduce512_online_argmax_smem(
    float m, int32_t at, float s,
    float* sm, int32_t* si, float* ss, int tid) {
    if (tid < 128) { sm[tid] = m; si[tid] = at; ss[tid] = s; }
    __syncthreads();
    if (tid >= 128 && tid < 256) {
        const int i = tid - 128;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
    if (tid >= 256 && tid < 384) {
        const int i = tid - 256;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
    if (tid >= 384) {
        const int i = tid - 384;
        float m0 = sm[i], s0 = ss[i]; int32_t i0 = si[i];
        u3_merge_online_argmax(m0, i0, s0, m, at, s);
        sm[i] = m0; si[i] = i0; ss[i] = s0;
    }
    __syncthreads();
#pragma unroll
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) {
            float m0 = sm[tid], s0 = ss[tid]; int32_t i0 = si[tid];
            u3_merge_online_argmax(m0, i0, s0, sm[tid + st], si[tid + st], ss[tid + st]);
            sm[tid] = m0; si[tid] = i0; ss[tid] = s0;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(512)
imma_u3_argmax_partial_kernel(const float* __restrict__ bmax,
                              const int32_t* __restrict__ bidx,
                              const float* __restrict__ bsum,
                              int num_blocks, int n_vocab,
                              U3SplitPartial* __restrict__ out_partial) {
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const size_t base = size_t(row) * size_t(num_blocks);

    float m = -INFINITY;
    int32_t at = n_vocab;
    float s = 0.0f;
    for (int b = tid; b < num_blocks; b += 512) {
        u3_merge_online_argmax(m, at, s, bmax[base + b], bidx[base + b], bsum[base + b]);
    }
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ float ss[128];
    u3_reduce512_online_argmax_smem(m, at, s, sm, si, ss, tid);
    if (tid == 0) {
        out_partial[row] = U3SplitPartial{sm[0], si[0], ss[0], 0u};
    }
}

// Wave M3 (O-22c) + Wave X4-B: 0-shfl Single-CTA (grid=1, 512T, 0 atomicAdd, 0 B LMEM) fused GPU0 partial argmax + BAR2 push!
__global__ void __launch_bounds__(512)
imma_u3_argmax_partial_and_bar2_push_kernel(const float* __restrict__ bmax,
                                            const int32_t* __restrict__ bidx,
                                            const float* __restrict__ bsum,
                                            int num_blocks, int n_vocab, int rows,
                                            U3SplitPartial* __restrict__ out_partial,
                                            U3SplitPartial* __restrict__ peer_partial,
                                            uint32_t* __restrict__ local_seq_tx,
                                            volatile uint32_t* __restrict__ peer_flag) {
    const int tid = int(threadIdx.x);
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ float ss[128];

    for (int row = 0; row < rows; ++row) {
        const size_t base = size_t(row) * size_t(num_blocks);
        float m = -INFINITY;
        int32_t at = n_vocab;
        float s = 0.0f;
        for (int b = tid; b < num_blocks; b += 512) {
            u3_merge_online_argmax(m, at, s, bmax[base + b], bidx[base + b], bsum[base + b]);
        }
        u3_reduce512_online_argmax_smem(m, at, s, sm, si, ss, tid);
        if (tid == 0) {
            const U3SplitPartial res{sm[0], si[0], ss[0], 0u};
            out_partial[row] = res;
            peer_partial[row] = res;
        }
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence_system();
        const uint32_t nxt = local_seq_tx[0] + 1u;
        local_seq_tx[0] = nxt;
        peer_flag[0] = nxt;
    }
}

// Single-CTA (grid=1, 512T) 0-shfl final reducer + peer merge for rows in [1..8] (1,664 B <= 2,500 B).
__global__ void __launch_bounds__(512)
imma_u3_argmax_final_merge_peer_kernel(const float* __restrict__ bmax,
                                       const int32_t* __restrict__ bidx,
                                       const float* __restrict__ bsum,
                                       int num_blocks, int n_vocab, int rows,
                                       volatile uint32_t* __restrict__ my_flag,
                                       uint32_t* __restrict__ local_seq_rx,
                                       const U3SplitPartial* __restrict__ peer_partial,
                                       U3LikeliestOut* __restrict__ out) {
    const int tid = int(threadIdx.x);
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ float ss[128];
    __shared__ U3SplitPartial s_loc[8];

    for (int row = 0; row < rows; ++row) {
        const size_t base = size_t(row) * size_t(num_blocks);
        float m = -INFINITY;
        int32_t at = n_vocab;
        float s = 0.0f;
        for (int b = tid; b < num_blocks; b += 512) {
            u3_merge_online_argmax(m, at, s, bmax[base + b], bidx[base + b], bsum[base + b]);
        }
        u3_reduce512_online_argmax_smem(m, at, s, sm, si, ss, tid);
        if (tid == 0) {
            s_loc[row] = U3SplitPartial{sm[0], si[0], ss[0], 0u};
        }
        __syncthreads();
    }

    if (tid == 0) {
        const uint32_t want = local_seq_rx[0] + 1u;
        uint32_t polls = 0u;
        while (my_flag[0] < want) {
            const long long t0 = clock64();
            while ((clock64() - t0) < 8LL) {}
            if (++polls > 20000000u) break;
        }
        __threadfence_system();
        local_seq_rx[0] = want;

        for (int row = 0; row < rows; ++row) {
            float m = s_loc[row].max_val;
            int32_t at = s_loc[row].idx;
            float s = s_loc[row].sum_exp;
            const U3SplitPartial p = peer_partial[row];
            u3_merge_online_argmax(m, at, s, p.max_val, p.idx, p.sum_exp);
            out[row].token = (at < n_vocab) ? at : 0;
            out[row].prob = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
    }
}

// Wave X4-B (CF-06): Pure per-lane U3 group scaling (0 __shfl); callers reduce 4 lanes via SMEM after h-loop.
__device__ __forceinline__ float u3_gu_half_sum(uint32_t acc, uint32_t meta, uint32_t xsum) {
    const uint16_t bits = uint16_t(meta);
    __half scale;
    static_assert(sizeof(scale) == sizeof(bits));
    __builtin_memcpy(&scale, &bits, sizeof(bits));
    return float(int32_t((acc << 1) - ((meta >> 16) << 8) - xsum * 7u + 256u * 896u)) * __half2float(scale);
}

// One half of the CTA computes Gate, the other Up. Both use the same staged input.
template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 2)
imma_u3_moe_decode_gu_sk2_256_kernel(const void* const* __restrict__ d_slots_layer,
                                     const float* __restrict__ rl, int n_expert,
                                     int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ h_buf,
                                     size_t gate_off, size_t up_off, size_t gu_meta_off,
                                     int rr, float clamp_limit,
                                     const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                     const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                     float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x); // 0..15 (32 rows/CTA)
    const int a = int(blockIdx.y);   // 0..rr-1 routed U3, rr..rr+n-1 shared U4
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);
    const int tok = is_sh ? (a - rr) : (a >> 3);
    const int slot = a & 7;

    __shared__ union {
        struct {
            uint64_t sk[128];
            float s_tv[8];
            float s_e[8];
            int32_t s_ti[8];
        } rt;
        uint32_t sx[520];
        struct {
            unsigned int sp_u[32];
        } sp_u4;
        struct {
            float sfu[32];
        } sp_f;
    } sm;
    __shared__ uint32_t sxs[8];
    __shared__ int32_t s_eid;

    int eid = 0;
    if (!is_sh) {
        if constexpr (INLINE_TOP8) {
            const float* lg = rl + size_t(tok) * size_t(n_expert);
            float v0 = -3.4e38f, v1 = -3.4e38f;
            uint64_t k0 = 0ULL, k1 = 0ULL;
            if (tid < 128) {
                if (tid < n_expert) {
                    v0 = lg[tid];
                    k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
                }
                if (tid + 128 < n_expert) {
                    v1 = lg[tid + 128];
                    k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128));
                }
            }
            auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
            for (int j = 0; j < 8; ++j) {
                if (tid < 128) sm.rt.sk[tid] = mx2(k0, k1);
                __syncthreads();
                if (tid < 32) sm.rt.sk[tid] = mx2(mx2(sm.rt.sk[tid], sm.rt.sk[tid + 32]), mx2(sm.rt.sk[tid + 64], sm.rt.sk[tid + 96]));
                __syncthreads();
                if (tid < 8)  sm.rt.sk[tid] = mx2(mx2(sm.rt.sk[tid], sm.rt.sk[tid + 8]),  mx2(sm.rt.sk[tid + 16], sm.rt.sk[tid + 24]));
                __syncthreads();
                if (tid < 2)  sm.rt.sk[tid] = mx2(mx2(sm.rt.sk[tid], sm.rt.sk[tid + 2]),  mx2(sm.rt.sk[tid + 4],  sm.rt.sk[tid + 6]));
                __syncthreads();
                const uint64_t win = mx2(sm.rt.sk[0], sm.rt.sk[1]);
                const int win_id = 255 - int(win & 0xFFu);
                if (tid == 0) sm.rt.s_ti[j] = win_id;
                if (tid < 128) {
                    if (tid == win_id) { sm.rt.s_tv[j] = v0; k0 = 0ULL; }
                    if (tid + 128 == win_id) { sm.rt.s_tv[j] = v1; k1 = 0ULL; }
                }
                __syncthreads();
            }
            if (b32 == 0 && slot == 0) {
#if defined(__MUSA_ARCH__)
                if (tid < 8) sm.rt.s_e[tid] = herd::musa_math::expf_fast(sm.rt.s_tv[tid] - sm.rt.s_tv[0]);
#else
                if (tid < 8) sm.rt.s_e[tid] = __expf(sm.rt.s_tv[tid] - sm.rt.s_tv[0]);
#endif
                __syncthreads();
                if (tid < 8) {
                    const float sum = ((sm.rt.s_e[0] + sm.rt.s_e[1]) + (sm.rt.s_e[2] + sm.rt.s_e[3])) +
                                      ((sm.rt.s_e[4] + sm.rt.s_e[5]) + (sm.rt.s_e[6] + sm.rt.s_e[7]));
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    d_ids[size_t(tok) * 8u + size_t(tid)] = sm.rt.s_ti[tid];
                    d_wts[size_t(tok) * 8u + size_t(tid)] = sm.rt.s_e[tid] / denom;
                }
            }
            if (tid == 0) s_eid = sm.rt.s_ti[slot];
            // Convergent WAR barrier: all warps finish reading sm.rt before Phase 1 writes union-aliased sm.sx!
            __syncthreads();
            eid = s_eid;
        } else {
            eid = d_ids[a];
        }
    }

    const uint32_t* x_row = x_u32 + size_t(tok) * 512u;
    const int w0 = tid * 2;
    const uint32_t p0 = x_row[w0 + 0];
    const uint32_t p1 = x_row[w0 + 1];
    const uint32_t ls = __dp4a(p0, 0x01010101u, __dp4a(p1, 0x01010101u, 0u));
    sm.sx[tid] = ls;
    __syncthreads();
    if (tid < 8) {
        const uint32_t* p = sm.sx + tid * 32;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) sum += p[k];
        sxs[tid] = sum;
    }
    __syncthreads();
    const int s_off = is_sh ? w0 : ((w0 >> 6) * 65 + (w0 & 63));
    sm.sx[s_off + 0] = p0;
    sm.sx[s_off + 1] = p1;
    __syncthreads();

    const int proj = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 2;
    const int k4 = l128 & 3;

    if constexpr (HAS_SHARED) {
        if (is_sh) {
            // Wave CDM-15D + X4-B: SPLIT_PROJ (proj=0 Gate, proj=1 Up) + 0-shfl +0 B SMEM reduction.
            const int b64 = b32 >> 1;
            const int lane_off = (b32 & 1) * 128 + l128;
            const uint4* wp = reinterpret_cast<const uint4*>(proj ? sh_up_base : sh_gate_base) +
                              size_t(b64) * 16u * 256u + size_t(lane_off);
            unsigned int acc = 0u;
#pragma unroll 1
            for (int kt = 0; kt < 16; ++kt) {
                HERD_KEEP_REG_1(kt);
                const uint4 w = wp[size_t(kt) * 256u];
                const uint32_t* xp = sm.sx + kt * 32 + k4;
                acc = __dp4a(w.x & 0x0F0F0F0Fu, xp[0],  acc);
                acc = __dp4a((w.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
                acc = __dp4a(w.y & 0x0F0F0F0Fu, xp[8],  acc);
                acc = __dp4a((w.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
                acc = __dp4a(w.z & 0x0F0F0F0Fu, xp[16], acc);
                acc = __dp4a((w.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
                acc = __dp4a(w.w & 0x0F0F0F0Fu, xp[24], acc);
                acc = __dp4a((w.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
            }
            // Convergent WAR barrier: finish sm.sx reads before 0-shfl 4-lane reduction in sm.sx[0..255].
            __syncthreads();
            sm.sx[tid] = acc;
            __syncthreads();
            if (k4 == 0) acc = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
            __syncthreads();
            if (proj == 1 && k4 == 0) sm.sp_u4.sp_u[r] = acc;
            __syncthreads();
            if (proj == 0 && k4 == 0) {
                const int row = b32 * 32 + r;
                const uint32_t xsu = x_sums[tok];
                const float xs = x_scales[tok];
                const float* wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);
                const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sh_gate_base + sh_g_su_off);
                const float* wu_sc = reinterpret_cast<const float*>(sh_up_base + sh_u_sc_off);
                const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(sh_up_base + sh_u_su_off);
                float gv = float(int32_t(acc - (wg_sum[row] << 7) - (xsu << 3) + (2048u << 10))) * (wg_sc[row] * sh_g_scale * xs);
                float uv = float(int32_t(sm.sp_u4.sp_u[r] - (wu_sum[row] << 7) - (xsu << 3) + (2048u << 10))) * (wu_sc[row] * sh_u_scale * xs);
                if (sh_clamp > 0.0f) { gv = fminf(gv, sh_clamp); uv = fminf(fmaxf(uv, -sh_clamp), sh_clamp); }
#if defined(__MUSA_ARCH__)
                sh_h_buf[size_t(tok) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                sh_h_buf[size_t(tok) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
            }
            return;
        }
    }

    if (eid < 0) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;
    const uint8_t* p_base = exp_base + (proj ? up_off : gate_off);
    const uint4* weight = reinterpret_cast<const uint4*>(p_base) + size_t(b32) * 12u * 128u + size_t(l128);
    const auto* meta = reinterpret_cast<const uint32_t*>(p_base + gu_meta_off) + size_t(b32) * 256u + size_t(l128);
    float f_h0 = 0.0f, f_h1 = 0.0f;
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        HERD_KEEP_REG_1(h);
        const int group = h * 4 + k4;
        const uint32_t* xp = sm.sx + group * 65;
        const uint4* wp = weight + size_t(h) * 6u * 128u;
        uint32_t acc = 0u;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            HERD_KEEP_REG_1(seg);
            acc = u3_stream128_u4(wp + size_t(seg) * 3u * 128u, 128u, xp + seg * 32, acc);
        }
        const float f = u3_gu_half_sum(acc, meta[h * 128], sxs[group]);
        if (h == 0) f_h0 = f; else f_h1 = f;
    }

    // Exact 0-ULP per-half binary32 4-lane reduction reusing retired sm.sx[0..511] (+0 B SMEM, 0-shfl).
    __syncthreads();
    float* sf = reinterpret_cast<float*>(sm.sx);
    sf[tid] = f_h0;
    sf[256 + tid] = f_h1;
    __syncthreads();
    float f_tot = 0.0f;
    if (k4 == 0) {
        const float h0 = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
        const float h1 = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
        f_tot = h0 + h1;
    }
    __syncthreads();
    if (proj == 1 && k4 == 0) sm.sp_f.sfu[r] = f_tot;
    __syncthreads();
    if (proj == 0 && k4 == 0) {
        const float xsc = x_scales[tok];
        float gv = f_tot * xsc;
        float uv = sm.sp_f.sfu[r] * xsc;
        if (clamp_limit > 0.0f) { gv = fminf(gv, clamp_limit); uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit); }
#if defined(__MUSA_ARCH__)
        h_buf[size_t(a) * 512u + size_t(b32 * 32 + r)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
        h_buf[size_t(a) * 512u + size_t(b32 * 32 + r)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
    }
}

// Wave I MoE_DOWN U3_g256 (8x(rr+n)x512T with inline q512 + optional U4 Shared Expert, 0 B LMEM!).
template <bool HAS_SHARED>
__global__ void __launch_bounds__(512, 2)
imma_u3_moe_decode_down_fw512_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                 const int32_t* __restrict__ d_ids,
                                                 const float* __restrict__ h_buf,
                                                 float* __restrict__ d_buf,
                                                 size_t down_off, size_t d_meta_off,
                                                 int n_embd, int rr,
                                                 const uint8_t* __restrict__ sh_down_base,
                                                 size_t sh_d_sc_off, size_t sh_d_su_off,
                                                 const float* __restrict__ sh_h_buf,
                                                 float* __restrict__ sh_out, float sh_d_scale) {
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const float* h_row_ptr = nullptr;
    float* out_row_ptr = nullptr;
    const uint8_t* d_ptr = nullptr;
    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
        out_row_ptr = sh_out + size_t(tok) * size_t(n_embd);
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
        out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
    }

    const int tid = int(threadIdx.x);
    __shared__ uint32_t sh[130];
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_sub4[4];
    __shared__ uint32_t s_red[256]; // 1,024 B (total 1,576 B <= 2,500 B, 0-shfl)

    float4 v0 = {0.0f, 0.0f, 0.0f, 0.0f};
    float am = 0.0f;
    if (tid < 128) {
        v0 = reinterpret_cast<const float4*>(h_row_ptr)[tid];
        am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        reinterpret_cast<float*>(s_red)[tid] = am;
    }
    __syncthreads();
    if (tid < 4) {
        const float* p = reinterpret_cast<const float*>(s_red) + tid * 32;
        float m0 = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) {
            m0 = fmaxf(m0, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
        }
        s_wmax[tid] = m0;
    }
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    __syncthreads();
    const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid < 128) {
        uint32_t lsum = 0u;
        uint32_t packed = 0x80808080u;
        if (row_amax > 0.0f) {
            packed = u4_pack4_u8(v0, hinv, lsum);
        } else {
            lsum = 4u * 128u;
        }
        sh[is_sh ? tid : ((tid >> 6) * 65 + (tid & 63))] = packed;
        s_red[tid] = lsum;
    }
    __syncthreads();
    if (tid < 4) {
        const uint32_t* p = s_red + tid * 32;
        uint32_t sum = 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) sum += p[k];
        s_sub4[tid] = sum;
    }
    __syncthreads();
    const uint32_t shs0 = s_sub4[0] + s_sub4[1];
    const uint32_t shs1 = s_sub4[2] + s_sub4[3];

    if constexpr (HAS_SHARED) {
        if (is_sh) {
            const uint32_t hsu = shs0 + shs1;
            const int half = tid >> 8;
            const int l256 = tid & 255;
            const int k4 = l256 & 3;
            const int b64_0 = bx * 4 + half * 2;
            const int b64_1 = b64_0 + 1;
            const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
            const float* wd_sc = reinterpret_cast<const float*>(d_ptr + sh_d_sc_off);
            const uint32_t* wd_sum = reinterpret_cast<const uint32_t*>(d_ptr + sh_d_su_off);
            const uint4* wp0 = wd_u4 + size_t(b64_0) * 4u * 256u + size_t(l256);
            const uint4* wp1 = wd_u4 + size_t(b64_1) * 4u * 256u + size_t(l256);
            unsigned int acc0 = 0u, acc1 = 0u;
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                const uint4 w0 = wp0[size_t(kt) * 256u];
                const uint4 w1 = wp1[size_t(kt) * 256u];
                const uint32_t* xp = sh + kt * 32 + k4;
                const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
                const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
                acc0 = __dp4a(w0.x & 0x0F0F0F0Fu, x0, acc0); acc0 = __dp4a((w0.x >> 4) & 0x0F0F0F0Fu, x1, acc0);
                acc0 = __dp4a(w0.y & 0x0F0F0F0Fu, x2, acc0); acc0 = __dp4a((w0.y >> 4) & 0x0F0F0F0Fu, x3, acc0);
                acc0 = __dp4a(w0.z & 0x0F0F0F0Fu, x4, acc0); acc0 = __dp4a((w0.z >> 4) & 0x0F0F0F0Fu, x5, acc0);
                acc0 = __dp4a(w0.w & 0x0F0F0F0Fu, x6, acc0); acc0 = __dp4a((w0.w >> 4) & 0x0F0F0F0Fu, x7, acc0);
                acc1 = __dp4a(w1.x & 0x0F0F0F0Fu, x0, acc1); acc1 = __dp4a((w1.x >> 4) & 0x0F0F0F0Fu, x1, acc1);
                acc1 = __dp4a(w1.y & 0x0F0F0F0Fu, x2, acc1); acc1 = __dp4a((w1.y >> 4) & 0x0F0F0F0Fu, x3, acc1);
                acc1 = __dp4a(w1.z & 0x0F0F0F0Fu, x4, acc1); acc1 = __dp4a((w1.z >> 4) & 0x0F0F0F0Fu, x5, acc1);
                acc1 = __dp4a(w1.w & 0x0F0F0F0Fu, x6, acc1); acc1 = __dp4a((w1.w >> 4) & 0x0F0F0F0Fu, x7, acc1);
            }
            auto reduce4_512 = [&](unsigned int& v) {
                if (half == 0) s_red[l256] = v;
                __syncthreads();
                if (half == 0 && k4 == 0) v = (s_red[l256] + s_red[l256 + 1]) + (s_red[l256 + 2] + s_red[l256 + 3]);
                __syncthreads();
                if (half == 1) s_red[l256] = v;
                __syncthreads();
                if (half == 1 && k4 == 0) v = (s_red[l256] + s_red[l256 + 1]) + (s_red[l256 + 2] + s_red[l256 + 3]);
                __syncthreads();
            };
            reduce4_512(acc0);
            reduce4_512(acc1);
            if (k4 == 0) {
                const int r0 = b64_0 * 64 + (l256 >> 2);
                const int r1 = b64_1 * 64 + (l256 >> 2);
                out_row_ptr[r0] = float(int32_t(acc0 - (wd_sum[r0] << 7) - (hsu << 3) + (512u << 10))) * (wd_sc[r0] * sh_d_scale * hsc);
                out_row_ptr[r1] = float(int32_t(acc1 - (wd_sum[r1] << 7) - (hsu << 3) + (512u << 10))) * (wd_sc[r1] * sh_d_scale * hsc);
            }
            return;
        }
    }

    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;
    const int b64 = bx * 4 + sub;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr) + size_t(b64) * 6u * 128u + size_t(l128);
    uint32_t acc = 0u;
#pragma unroll 1
    for (int seg = 0; seg < 2; ++seg) {
        HERD_KEEP_REG_1(seg);
        acc = u3_stream128_u4(wp + size_t(seg) * 3u * 128u, 128u, sh + k2 * 65 + seg * 32, acc);
    }
    const uint32_t m = reinterpret_cast<const uint32_t*>(d_ptr + d_meta_off)[size_t(b64) * 128u + size_t(l128)];
    const uint16_t hh = uint16_t(m & 0xffffu);
    const uint32_t shs_k = (k2 == 0) ? shs0 : shs1;
    const float f = float(int32_t((acc << 1) - ((m >> 16) << 8) - shs_k * 7u + 256u * 896u)) * __half2float(*reinterpret_cast<const __half*>(&hh));
    if (k2 == 1) reinterpret_cast<float*>(s_red)[tid >> 1] = f;
    __syncthreads();
    if (k2 == 0) out_row_ptr[b64 * 64 + r] = (f + reinterpret_cast<const float*>(s_red)[tid >> 1]) * hsc;
}

struct U4DownRow {
    float* out;
    float scale;
    uint32_t sum;
};

// Wave X4-B (CF-06): 0-shfl +0 B SMEM two-tile U4 down projection.
// Both tiles finish reading quantized `sh[0..127]` (or `sh[0..255]` if has1) in strict tile order,
// then retire `sh` to perform 0-shfl 4-lane reduction in place (0 extra SMEM!).
__device__ __forceinline__ void u4_down_two_tiles(const uint8_t* weights, size_t scale_off, size_t sum_off,
                                                  uint32_t* sh, U4DownRow row0, U4DownRow row1,
                                                  float dscale, int first_tile, int tid) {
    const int k4 = tid & 3;
    const bool has1 = row1.out != nullptr;
    uint32_t a0_t0 = 0u, a1_t0 = 0u, a0_t1 = 0u, a1_t1 = 0u;
#pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
        HERD_KEEP_REG_1(tile);
        const int b64 = first_tile + tile;
        const auto* wp = reinterpret_cast<const uint4*>(weights) + size_t(b64) * 4u * 256u + size_t(tid);
        uint32_t a0 = 0u, a1 = 0u;
        uint4 w = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t* xp = sh + kt * 32 + k4;
            auto dot = [&](uint32_t word, int off) {
                const uint32_t lo = word & 0x0F0F0F0Fu;
                const uint32_t hi = (word >> 4) & 0x0F0F0F0Fu;
                a0 = __dp4a(lo, xp[off], a0);
                a0 = __dp4a(hi, xp[off + 4], a0);
                if (has1) {
                    a1 = __dp4a(lo, xp[128 + off], a1);
                    a1 = __dp4a(hi, xp[128 + off + 4], a1);
                }
            };
            dot(w.x, 0); dot(w.y, 8); dot(w.z, 16); dot(w.w, 24);
            if (kt + 1 < 4) w = wp[size_t(kt + 1) * 256u];
        }
        if (tile == 0) { a0_t0 = a0; a1_t0 = a1; }
        else { a0_t1 = a0; a1_t1 = a1; }
    }
    // Convergent WAR barrier: all warps finish reading `sh` before reusing `sh[0..127]` for 0-shfl reduction!
    __syncthreads();
    auto reduce4_sh128 = [&](uint32_t& v) {
        if (tid < 128) sh[tid] = v;
        __syncthreads();
        if (tid < 128 && k4 == 0) v = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
        __syncthreads();
        if (tid >= 128) sh[tid - 128] = v;
        __syncthreads();
        if (tid >= 128 && k4 == 0) v = (sh[tid - 128] + sh[tid - 127]) + (sh[tid - 126] + sh[tid - 125]);
        __syncthreads();
    };
    reduce4_sh128(a0_t0);
    reduce4_sh128(a0_t1);
    if (has1) {
        reduce4_sh128(a1_t0);
        reduce4_sh128(a1_t1);
    }
    if (k4 == 0) {
        auto emit_tile = [&](int tile, uint32_t a0, uint32_t a1) {
            const int b64 = first_tile + tile;
            const int col = b64 * 64 + (tid >> 2);
            const float scale = reinterpret_cast<const float*>(weights + scale_off)[col] * dscale;
            const uint32_t bias = reinterpret_cast<const uint32_t*>(weights + sum_off)[col] << 7;
            auto emit = [&](U4DownRow row, uint32_t a) {
                const int32_t centered = int32_t(a - bias - (row.sum << 3) + (512u << 10));
                row.out[col] = float(centered) * (scale * row.scale);
            };
            emit(row0, a0);
            if (has1) emit(row1, a1);
        };
        emit_tile(0, a0_t0, a1_t0);
        emit_tile(1, a0_t1, a1_t1);
    }
}

// U3 down projection. Each CTA writes two tiles of 64 output columns (strict 584 B SMEM, 0-shfl).
template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                      const int32_t* __restrict__ d_ids,
                                                      const float* __restrict__ h_buf,
                                                      float* __restrict__ d_buf,
                                                      size_t down_off, size_t d_meta_off,
                                                      int n_embd, int rr,
                                                      const uint8_t* __restrict__ sh_down_base,
                                                      size_t sh_d_sc_off, size_t sh_d_su_off,
                                                      const float* __restrict__ sh_h_buf,
                                                      float* __restrict__ sh_out, float sh_d_scale) {
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);

    const uint8_t* d_ptr = nullptr;
    const float* h_row_ptr = nullptr;
    if (is_sh) {
        const int tok = a - rr;
        d_ptr = sh_down_base;
        h_row_ptr = sh_h_buf + size_t(tok) * 512u;
    } else {
        const int eid = d_ids[a];
        if (eid < 0) return;
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
        if (!exp_base) return;
        d_ptr = exp_base + down_off;
        h_row_ptr = h_buf + size_t(a) * 512u;
    }

    __shared__ uint32_t sh[130];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    float hsc = 0.0f;
    uint32_t shs0 = 0u, shs1 = 0u;
    u3_quant_h512_256t(h_row_ptr, sh, s_wmax, s_wsum, tid, !is_sh, hsc, shs0, shs1);

    if constexpr (HAS_SHARED) {
        if (is_sh) {
            const U4DownRow row0{sh_out + size_t(a - rr) * size_t(n_embd), hsc, shs0 + shs1};
            u4_down_two_tiles(d_ptr, sh_d_sc_off, sh_d_su_off, sh, row0, {}, sh_d_scale, bx * 2, tid);
            return;
        }
    }

    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;
    const int b64 = bx * 2 + sub;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr) + size_t(b64) * 6u * 128u + size_t(l128);
    uint32_t acc = 0u;
#pragma unroll 1
    for (int seg = 0; seg < 2; ++seg) {
        HERD_KEEP_REG_1(seg);
        acc = u3_stream128_u4(wp + size_t(seg) * 3u * 128u, 128u, sh + k2 * 65 + seg * 32, acc);
    }
    const uint32_t m = reinterpret_cast<const uint32_t*>(d_ptr + d_meta_off)[size_t(b64) * 128u + size_t(l128)];
    const uint16_t hh = uint16_t(m & 0xffffu);
    const uint32_t shs_k = (k2 == 0) ? shs0 : shs1;
    const float f = float(int32_t((acc << 1) - ((m >> 16) << 8) - shs_k * 7u + 256u * 896u)) * __half2float(*reinterpret_cast<const __half*>(&hh));
    // Convergent WAR barrier: retire sh[0..129] to perform 0-shfl 2-lane reduction (128 floats <= 130 slots).
    __syncthreads();
    if (k2 == 1) reinterpret_cast<float*>(sh)[tid >> 1] = f;
    __syncthreads();
    if (k2 == 0) {
        float* out_row_ptr = d_buf + size_t(a) * size_t(n_embd);
        out_row_ptr[b64 * 64 + r] = (f + reinterpret_cast<const float*>(sh)[tid >> 1]) * hsc;
    }
}

// U3 gated projection with cross-token expert deduplication (R=2,4,8).
// The first slots handle two-row U4 Shared experts. Each routed chunk stages one
// K half at a time for use by both projections (2,128 B raw shared memory).
template <int R, bool HAS_SHARED, bool DEFER_LOAD = false>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                              const int32_t* __restrict__ d_ids,
                                              const uint32_t* __restrict__ x_u32,
                                              const float* __restrict__ x_scales,
                                              const uint32_t* __restrict__ x_sums,
                                              float* __restrict__ h_buf,
                                              size_t gate_off, size_t up_off, size_t gu_meta_off,
                                              int n, int rr, float clamp_limit,
                                              const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                              const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                              float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    constexpr int kHalfStride = 4 * 65;
    int b32 = int(blockIdx.x);   // 0..15 (32 rows/CTA)
    const int by = int(blockIdx.y);
    const int sh_slots = (n + 1) >> 1;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = HAS_SHARED ? (by - sh_slots) : by;
    int tid = int(threadIdx.x);

    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sx[kSubR * kHalfStride];
            uint32_t sxs[kSubR * 4];
        } work;
        struct {
            float sfu[kSubR * 32];
        } sp;
        struct {
            unsigned int sp_u[kSubR * 32];
        } sp_u4;
    } sm;
    // Wave CDM-15D: 64 B scalar-only parking (zero raw T* members -> blocks LLVM LICM across loops,
    // total raw SMEM = 2,112 + 64 = 2,176 B <= 2,500 B budget, ELF ~2,708 B << 3,072 B cliff!).
    __shared__ union {
        struct {
            uint64_t x_u32_addr;
            uint64_t x_sc_addr;
            uint64_t h_buf_addr;
            uint64_t gate_base_addr;
            uint64_t up_base_addr;
            uint64_t gu_meta_off;
            uint32_t cnt;
            uint32_t dst[(R <= 8) ? 2 : 4];
            float clamp_limit;
        } rt;
        struct {
            uint64_t x_sc_addr;
            uint64_t x_su_addr;
            uint64_t sh_h_addr;
            uint64_t sh_gate_addr;
            uint64_t sh_up_addr;
            uint32_t sh_g_sc_off;
            uint32_t sh_g_su_off;
            uint32_t sh_u_sc_off;
            uint32_t sh_u_su_off;
            float sh_clamp;
            float sh_g_scale;
        } sh;
    } s_park;

    // Mutually exclusive Shared-First LPT U4 Shared Expert early-exit (SPLIT_PROJ: 1 ptr + 2 accumulators -> <=64 VGPR!).
    if constexpr (HAS_SHARED) {
        if (is_sh) {
            const int tk_base = by * 2;
            const int m_sub = min(2, n - tk_base);
            if (m_sub <= 0) return;

            if (tid == 0) {
                s_park.sh.x_sc_addr = reinterpret_cast<uintptr_t>(x_scales);
                s_park.sh.x_su_addr = reinterpret_cast<uintptr_t>(x_sums);
                s_park.sh.sh_h_addr = reinterpret_cast<uintptr_t>(sh_h_buf);
                s_park.sh.sh_gate_addr = reinterpret_cast<uintptr_t>(sh_gate_base);
                s_park.sh.sh_up_addr = reinterpret_cast<uintptr_t>(sh_up_base);
                s_park.sh.sh_g_sc_off = uint32_t(sh_g_sc_off);
                s_park.sh.sh_g_su_off = uint32_t(sh_g_su_off);
                s_park.sh.sh_u_sc_off = uint32_t(sh_u_sc_off);
                s_park.sh.sh_u_su_off = uint32_t(sh_u_su_off);
                s_park.sh.sh_clamp = sh_clamp;
                s_park.sh.sh_g_scale = sh_g_scale;
            }
            sm.work.sx[tid] = x_u32[size_t(tk_base + 0) * 512u + tid];
            if (m_sub >= 2) {
                sm.work.sx[256 + tid] = x_u32[size_t(tk_base + 1) * 512u + tid];
            }
            __syncthreads();

            const int proj = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            const int b64 = b32 >> 1;
            const int lane_off = (b32 & 1) * 128 + lt;
            HERD_MOE_SMEM_RO_REF(pks, s_park.sh);
            const uint4* wp = reinterpret_cast<const uint4*>(
                uintptr_t(proj ? pks.sh_up_addr : pks.sh_gate_addr)) +
                size_t(b64) * 16u * 256u + size_t(lane_off);

            auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0, const uint32_t* xp1,
                               unsigned int& a0, unsigned int& a1, bool has1) {
                auto step_w = [&](uint32_t ww, int off) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    a0 = __dp4a(lo, xp0[off],     a0);
                    a0 = __dp4a(hi, xp0[off + 4], a0);
                    if (has1) {
                        a1 = __dp4a(lo, xp1[off],     a1);
                        a1 = __dp4a(hi, xp1[off + 4], a1);
                    }
                };
                step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
            };

            unsigned int a0 = 0u, a1 = 0u;
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                HERD_KEEP_REG_1(pass);
                const size_t p_off = size_t(pass) * 8u * 256u;
#pragma unroll 1
                for (int k = 0; k < 8; ++k) {
                    HERD_KEEP_REG_1(k);
                    const int ko = k * 32 + k4;
                    const uint4 w = wp[p_off + size_t(k) * 256u];
                    dp_u4_r2(w, sm.work.sx + ko, sm.work.sx + 256 + ko, a0, a1, m_sub >= 2);
                }
                if (pass == 0) {
                    __syncthreads();
                    sm.work.sx[tid] = x_u32[size_t(tk_base + 0) * 512u + 256u + tid];
                    if (m_sub >= 2) sm.work.sx[256 + tid] = x_u32[size_t(tk_base + 1) * 512u + 256u + tid];
                    __syncthreads();
                }
            }
            // Wave X4-B (CF-06): 0-shfl +0 B SMEM 4-lane reduction reusing retired sm.work.sx[0..511].
            __syncthreads();
            sm.work.sx[tid] = a0;
            if (m_sub >= 2) sm.work.sx[256 + tid] = a1;
            __syncthreads();
            if (k4 == 0) {
                a0 = (sm.work.sx[tid] + sm.work.sx[tid + 1]) + (sm.work.sx[tid + 2] + sm.work.sx[tid + 3]);
                if (m_sub >= 2) {
                    a1 = (sm.work.sx[256 + tid] + sm.work.sx[256 + tid + 1]) +
                         (sm.work.sx[256 + tid + 2] + sm.work.sx[256 + tid + 3]);
                }
            }
            __syncthreads();
            if (proj == 1 && k4 == 0) {
                const int col = lt >> 2;
                sm.sp_u4.sp_u[0 * 32 + col] = a0;
                if (m_sub >= 2) sm.sp_u4.sp_u[1 * 32 + col] = a1;
            }
            __syncthreads();
            if (proj == 0 && k4 == 0) {
                const int col = lt >> 2;
                const int row = b32 * 32 + col;
                const uint8_t* sg_base = reinterpret_cast<const uint8_t*>(uintptr_t(pks.sh_gate_addr));
                const uint8_t* su_base = reinterpret_cast<const uint8_t*>(uintptr_t(pks.sh_up_addr));
                const float* wg_sc = reinterpret_cast<const float*>(sg_base + size_t(pks.sh_g_sc_off));
                const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sg_base + size_t(pks.sh_g_su_off));
                const float* wu_sc = reinterpret_cast<const float*>(su_base + size_t(pks.sh_u_sc_off));
                const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(su_base + size_t(pks.sh_u_su_off));
                const uint32_t* xsu_ptr = reinterpret_cast<const uint32_t*>(uintptr_t(pks.x_su_addr));
                const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(pks.x_sc_addr));
                float* sh_out_h = reinterpret_cast<float*>(uintptr_t(pks.sh_h_addr));
                const float cl = pks.sh_clamp;
                const uint32_t wgs7 = wg_sum[row] << 7;
                const uint32_t wus7 = wu_sum[row] << 7;
                const float wgs_c = wg_sc[row] * pks.sh_g_scale;
                const float wus_c = wu_sc[row] * sh_u_scale;
                auto emit_sh = [&](int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = xsu_ptr[tk];
                    const float xs = xsc_ptr[tk];
                    float gv = float(int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10))) * (wgs_c * xs);
                    float uv = float(int32_t(du - wus7 - (xsu << 3) + (2048u << 10))) * (wus_c * xs);
                    if (cl > 0.0f) { gv = fminf(gv, cl); uv = fminf(fmaxf(uv, -cl), cl); }
#if defined(__MUSA_ARCH__)
                    sh_out_h[size_t(tk) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                    sh_out_h[size_t(tk) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
                };
                emit_sh(tk_base + 0, a0, sm.sp_u4.sp_u[0 * 32 + col]);
                if (m_sub >= 2) emit_sh(tk_base + 1, a1, sm.sp_u4.sp_u[1 * 32 + col]);
            }
            return;
        }
    }

    // Routed cross-token deduplication (identical algorithm across R={2,4,8}).
    if (tid < rr) sm.s_ti[tid] = d_ids[tid];
    __syncthreads();
    const int tok = a >> 3;
    const int slot = a & 7;
    const int eid = sm.s_ti[a];
    if (eid < 0) return;
    bool first_in_tok = true;
    for (int s = 0; s < slot; ++s) {
        if (sm.s_ti[tok * 8 + s] == eid) first_in_tok = false;
    }
    int cnt = 1;
    uint64_t dst_lo = uint64_t(a), dst_hi = 0ULL;
    if (first_in_tok) {
        for (int idx = 0; idx < tok * 8; ++idx) {
            if (sm.s_ti[idx] == eid) return;
        }
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (sm.s_ti[tn * 8 + s] == eid) {
                    const int da = tn * 8 + s;
                    if (cnt < 8) {
                        dst_lo |= uint64_t(da) << (cnt * 8);
                    } else if constexpr (R == 16) {
                        if (cnt < 16) dst_hi |= uint64_t(da) << ((cnt - 8) * 8);
                    }
                    ++cnt;
                    break;
                }
            }
        }
    }
    const uint8_t* exp_base0 = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base0) return;
    if (tid == 0) {
        s_park.rt.x_u32_addr = reinterpret_cast<uintptr_t>(x_u32);
        s_park.rt.x_sc_addr = reinterpret_cast<uintptr_t>(x_scales);
        s_park.rt.h_buf_addr = reinterpret_cast<uintptr_t>(h_buf);
        s_park.rt.gate_base_addr = reinterpret_cast<uintptr_t>(exp_base0 + gate_off);
        s_park.rt.up_base_addr = reinterpret_cast<uintptr_t>(exp_base0 + up_off);
        s_park.rt.gu_meta_off = uint64_t(gu_meta_off);
        s_park.rt.cnt = uint32_t(cnt);
        s_park.rt.dst[0] = uint32_t(dst_lo & 0xFFFFFFFFULL);
        s_park.rt.dst[1] = uint32_t(dst_lo >> 32);
        if constexpr (R == 16) {
            s_park.rt.dst[2] = uint32_t(dst_hi & 0xFFFFFFFFULL);
            s_park.rt.dst[3] = uint32_t(dst_hi >> 32);
        }
        s_park.rt.clamp_limit = clamp_limit;
    }
    // Finish reading the routes before reusing the union.
    __syncthreads();

    HERD_MOE_SMEM_RO_REF(pk, s_park.rt);
    int tot_cnt = int(pk.cnt);
    HERD_KEEP_REG_1(tot_cnt);
    const int proj = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 2;
    const int k4 = l128 & 3;
    const int load_row = tid >> 7;
    const int group = l128 >> 5;
    const int l32 = tid & 31;

    auto project_chunk = [&](int off_idx, int m_sub) {
        float f0 = 0.0f, f1 = 0.0f;
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            HERD_KEEP_REG_1(h);
#if defined(__MUSA_ARCH__)
            // Wave X32-A: Single-operand LICM barriers block mp_21 mcc from hoisting tid/b32 offsets across h-loop.
            asm volatile("" : "+R"(tid));
            asm volatile("" : "+R"(b32));
#endif
            const uint32_t d_sub_ld = pk.dst[off_idx >> 2] >> ((off_idx & 2) * 8);
            const int load_row = tid >> 7;
            if (load_row < m_sub) {
                const int l128_l = tid & 127;
                const int group_l = l128_l >> 5;
                const int l32_l = l128_l & 31;
                const int dst_idx = int((d_sub_ld >> (load_row * 8)) & 0xFFu);
                const int tk = dst_idx >> 3;
                const uintptr_t xb = uintptr_t(pk.x_u32_addr);
                const uint32_t word_off = uint32_t(tk) * 512u + uint32_t((h * 4 + group_l) * 64 + l32_l);
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(xb + size_t(word_off) * 4u);
                const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(xb + size_t(word_off + 32u) * 4u);
#if defined(__MUSA_ARCH__)
                const uint32_t lo = __ldg(xp0), hi = __ldg(xp1);
#else
                const uint32_t lo = *xp0, hi = *xp1;
#endif
                const int to = load_row * kHalfStride + group_l * 65 + l32_l;
                sm.work.sx[to] = lo;
                sm.work.sx[to + 32] = hi;
            }
            __syncthreads();
            // Wave X4-B (CF-06): 0-shfl +0-VGPR group sums directly over staged sm.work.sx.
            if (tid < m_sub * 4) {
                const int lr = tid >> 2;
                const int gr = tid & 3;
                const uint32_t* xp_g = sm.work.sx + lr * kHalfStride + gr * 65;
                uint32_t sum = 0u;
#pragma unroll 1
                for (int k = 0; k < 32; ++k) {
                    sum = __dp4a(0x01010101u, xp_g[k], __dp4a(0x01010101u, xp_g[k + 32], sum));
                }
                sm.work.sxs[tid] = sum;
            }
            __syncthreads();

            const int proj_w = tid >> 7;
            const int l128 = tid & 127;
            const int k4 = l128 & 3;
            const uint8_t* p_base = reinterpret_cast<const uint8_t*>(
                uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr));
            const uint4* wp = reinterpret_cast<const uint4*>(p_base) +
                              size_t(b32) * 12u * 128u + size_t(l128) + size_t(h) * 6u * 128u;
            uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
            for (int seg = 0; seg < 2; ++seg) {
                HERD_KEEP_REG_1(seg);
                const uint4* wseg = wp + size_t(seg) * 3u * 128u;
                if (m_sub >= 2) {
                    u3_stream128_u4_r2_lean<kHalfStride, true, DEFER_LOAD>(wseg, 128u, sm.work.sx,
                                                                           k4 * 65 + seg * 32, a0, a1);
                } else {
                    u3_stream128_u4_r2_lean<kHalfStride, false, DEFER_LOAD>(wseg, 128u, sm.work.sx,
                                                                            k4 * 65 + seg * 32, a0, a1);
                }
            }
            const uintptr_t mbase = uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr) + size_t(pk.gu_meta_off);
            const uint32_t midx = uint32_t(b32) * 256u + uint32_t(l128) + uint32_t(h) * 128u;
            const uint32_t* mp = reinterpret_cast<const uint32_t*>(mbase + size_t(midx) * 4u);
#if defined(__MUSA_ARCH__)
            const uint32_t m = __ldg(mp);
#else
            const uint32_t m = *mp;
#endif
            const float v0 = u3_gu_half_sum(a0, m, sm.work.sxs[k4]);
            const float v1 = (m_sub >= 2) ? u3_gu_half_sum(a1, m, sm.work.sxs[4 + k4]) : 0.0f;
            // Exact 0-ULP per-half binary32 4-lane reduction reusing retired sm.work.sx[0..511] (+0 B SMEM, 0-shfl).
            __syncthreads();
            float* sf = reinterpret_cast<float*>(sm.work.sx);
            sf[tid] = v0;
            if (m_sub >= 2) sf[256 + tid] = v1;
            __syncthreads();
            if (k4 == 0) {
                const float h0_sum = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
                f0 = (h == 0) ? h0_sum : (f0 + h0_sum);
                if (m_sub >= 2) {
                    const float h1_sum = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
                    f1 = (h == 0) ? h1_sum : (f1 + h1_sum);
                }
            }
            // The next K half reuses the activation storage.
            if (h == 0) __syncthreads();
        }

        __syncthreads();
        const int proj_e = tid >> 7;
        const int l128_e = tid & 127;
        const int k4_e = l128_e & 3;
        const int r_e = l128_e >> 2;
        if (proj_e == 1 && k4_e == 0) {
            sm.sp.sfu[r_e] = f0;
            if (m_sub >= 2) sm.sp.sfu[32 + r_e] = f1;
        }
        __syncthreads();

        if (proj_e == 0 && k4_e == 0) {
            const int row = b32 * 32 + r_e;
            const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(pk.x_sc_addr));
            float* h_out = reinterpret_cast<float*>(uintptr_t(pk.h_buf_addr));
            const float cl = pk.clamp_limit;
            auto emit_u3 = [&](int dst_idx, float fg_sum, float fu_sum) {
                const int tk = dst_idx >> 3;
                const float xsc = xsc_ptr[tk];
                float gv = fg_sum * xsc;
                float uv = fu_sum * xsc;
                if (cl > 0.0f) {
                    gv = fminf(gv, cl);
                    uv = fminf(fmaxf(uv, -cl), cl);
                }
#if defined(__MUSA_ARCH__)
                h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
            };
            const uint32_t d_sub_ep = pk.dst[off_idx >> 2] >> ((off_idx & 2) * 8);
            emit_u3(int(d_sub_ep & 0xFFu), f0, sm.sp.sfu[r_e]);
            if (m_sub >= 2) emit_u3(int((d_sub_ep >> 8) & 0xFFu), f1, sm.sp.sfu[32 + r_e]);
        }
    };

    if constexpr (R == 2) {
        // Deduplication adds at most one row from the other token.
        project_chunk(0, tot_cnt);
    } else {
#pragma unroll 1
        for (int off = 0; off < tot_cnt; off += kSubR) {
            HERD_KEEP_REG_1(off);
            project_chunk(off, min(kSubR, tot_cnt - off));
            // Finish reading the Up result before staging the next chunk.
            if (off + kSubR < tot_cnt) __syncthreads();
        }
    }
}

// Wave M10-B2B + Wave M10-M3 + Wave N3 (Bomb 1): Cross-Token Deduplicated U3_g256 MoE_DOWN fw256_r128 + Shared-First LPT.
//   - Unified kSubR=2 + 128-bit uint4 2-deep streaming (u3_stream128_u4_rN<2, 130>) across ALL R in {2, 4, 8}!
//   - Keeps s_wmax/s_wsum strictly disjoint (M10-M3 NoAlias UB guard); raw SMEM = 1,144 B (~1,676 B ELF <= 3 KiB!).
//   - Shared-First LPT; both output tiles reuse the same quantized rows.
template <int R, bool HAS_SHARED, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                          const int32_t* __restrict__ d_ids,
                                                          const float* __restrict__ h_buf,
                                                          float* __restrict__ d_buf,
                                                          uint32_t down_off, uint32_t d_meta_off,
                                                          int n_embd, int n, int rr,
                                                          const uint8_t* __restrict__ sh_down_base,
                                                          uint32_t sh_d_sc_off, uint32_t sh_d_su_off,
                                                          const float* __restrict__ sh_h_buf,
                                                          float* __restrict__ sh_out, float sh_d_scale,
                                                          const uint32_t* __restrict__ h_u32_preq = nullptr,
                                                          const float* __restrict__ h_sc_preq = nullptr,
                                                          const uint32_t* __restrict__ h_shs_preq = nullptr) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x); // 0..n_embd/128-1 (128 rows/CTA = 2 x b64)
    const int by = int(blockIdx.y);
    const int sh_slots = (n + 1) >> 1;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = HAS_SHARED ? (by - sh_slots) : by;
    int tid = int(threadIdx.x);

    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sh[kSubR * 130];
            float s_wmax[8];
            uint32_t s_wsum[8];
            float hsc[kSubR];
            uint32_t shs[kSubR * 2];
        } w;
    } sm;
    // Wave CDM-15D: <=48 B scalar-only parking (R=2 raw SMEM = 1,128 + 48 = 1,176 B <= 1,200 B M10-M3 cap!).
    __shared__ union {
        struct {
            uint64_t d_ptr_addr;
            uint64_t h_buf_addr;
            uint64_t d_buf_addr;
            uint32_t d_meta_off;
            int n_embd;
            uint32_t cnt;
            uint32_t dst[(R <= 8) ? 2 : 4];
            int bx;
        } rt;
        struct {
            uint64_t sh_down_addr;
            uint64_t sh_out_addr;
            uint32_t sh_d_sc_off;
            uint32_t sh_d_su_off;
            float sh_d_scale;
            int n_embd;
            int bx;
            int tk_base;
        } sh;
    } s_park;

    // The first slots handle one or two rows of the U4 Shared expert.
    if constexpr (HAS_SHARED) {
        if (is_sh) {
            const int tk_base = by * 2;
            const int m_sub = min(2, n - tk_base);
            if (m_sub <= 0) return;

            if (tid == 0) {
                s_park.sh.sh_down_addr = reinterpret_cast<uintptr_t>(sh_down_base);
                s_park.sh.sh_out_addr = reinterpret_cast<uintptr_t>(sh_out);
                s_park.sh.sh_d_sc_off = sh_d_sc_off;
                s_park.sh.sh_d_su_off = sh_d_su_off;
                s_park.sh.sh_d_scale = sh_d_scale;
                s_park.sh.n_embd = n_embd;
                s_park.sh.bx = bx;
                s_park.sh.tk_base = tk_base;
            }
            if constexpr (PREQUANT_H) {
                const int mi = tid >> 7;
                const int l128 = tid & 127;
                if (mi < m_sub) {
                    const int row = rr + tk_base + mi;
                    sm.w.sh[mi * 128 + l128] = h_u32_preq[size_t(row) * 128u + size_t(l128)];
                    if (l128 == 0) {
                        sm.w.hsc[mi] = h_sc_preq[row];
                        sm.w.shs[mi] = h_shs_preq[size_t(row) * 2u + 0u] + h_shs_preq[size_t(row) * 2u + 1u];
                    }
                }
            } else {
                for (int mi = 0; mi < m_sub; ++mi) {
                    float hsc = 0.0f;
                    uint32_t shs0 = 0u, shs1 = 0u;
                    u3_quant_h512_256t(sh_h_buf + size_t(tk_base + mi) * 512u,
                                       sm.w.sh + mi * 128, sm.w.s_wmax, sm.w.s_wsum,
                                       tid, /*pad65=*/false, hsc, shs0, shs1);
                    if (tid == 0) {
                        sm.w.hsc[mi] = hsc;
                        sm.w.shs[mi] = shs0 + shs1;
                    }
                }
            }
            __syncthreads();

            HERD_MOE_SMEM_RO_REF(pks, s_park.sh);
            const int k4 = tid & 3;
            const bool has1 = (m_sub >= 2);
            uint32_t a0_t0 = 0u, a1_t0 = 0u, a0_t1 = 0u, a1_t1 = 0u;
#pragma unroll 1
            for (int tile = 0; tile < 2; ++tile) {
                HERD_KEEP_REG_1(tile);
                const int b64 = pks.bx * 2 + tile;
                const uint8_t* sh_d_ptr = reinterpret_cast<const uint8_t*>(uintptr_t(pks.sh_down_addr));
                const auto* wp = reinterpret_cast<const uint4*>(sh_d_ptr) + size_t(b64) * 4u * 256u + size_t(tid);
                uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
                    HERD_KEEP_REG_1(kt);
                    const uint4 w = wp[size_t(kt) * 256u];
                    const uint32_t* xp = sm.w.sh + kt * 32 + k4;
                    auto dot = [&](uint32_t word, int off) {
                        const uint32_t lo = word & 0x0F0F0F0Fu;
                        a0 = __dp4a(lo, xp[off], a0);
                        if (has1) a1 = __dp4a(lo, xp[128 + off], a1);
                        asm volatile("" ::: "memory");
                        const uint32_t hi = (word >> 4) & 0x0F0F0F0Fu;
                        a0 = __dp4a(hi, xp[off + 4], a0);
                        if (has1) a1 = __dp4a(hi, xp[128 + off + 4], a1);
                    };
                    dot(w.x, 0);
                    asm volatile("" ::: "memory");
                    dot(w.y, 8);
                    asm volatile("" ::: "memory");
                    dot(w.z, 16);
                    asm volatile("" ::: "memory");
                    dot(w.w, 24);
                }
                if (tile == 0) { a0_t0 = a0; a1_t0 = a1; }
                else { a0_t1 = a0; a1_t1 = a1; }
            }
            // Wave X4-B (CF-06): 0-shfl +0 B SMEM 4-lane reduction reusing retired sm.w.sh[0..255].
            __syncthreads();
            auto reduce4_sh256 = [&](uint32_t& v) {
                sm.w.sh[tid] = v;
                __syncthreads();
                if (k4 == 0) v = (sm.w.sh[tid] + sm.w.sh[tid + 1]) + (sm.w.sh[tid + 2] + sm.w.sh[tid + 3]);
                __syncthreads();
            };
            reduce4_sh256(a0_t0);
            reduce4_sh256(a0_t1);
            if (has1) {
                reduce4_sh256(a1_t0);
                reduce4_sh256(a1_t1);
            }
            if (k4 == 0) {
                auto emit_sh_tile = [&](int tile, uint32_t a0, uint32_t a1) {
                    const int b64 = pks.bx * 2 + tile;
                    const int col = b64 * 64 + (tid >> 2);
                    const uint8_t* sh_ep = reinterpret_cast<const uint8_t*>(uintptr_t(pks.sh_down_addr));
                    const float scale = reinterpret_cast<const float*>(sh_ep + pks.sh_d_sc_off)[col] * pks.sh_d_scale;
                    const uint32_t bias = reinterpret_cast<const uint32_t*>(sh_ep + pks.sh_d_su_off)[col] << 7;
                    const int ne = pks.n_embd;
                    float* out0 = reinterpret_cast<float*>(uintptr_t(pks.sh_out_addr)) + size_t(pks.tk_base) * size_t(ne);
                    out0[col] = float(int32_t(a0 - bias - (sm.w.shs[0] << 3) + (512u << 10))) * (scale * sm.w.hsc[0]);
                    if (has1) {
                        out0[size_t(ne) + col] = float(int32_t(a1 - bias - (sm.w.shs[1] << 3) + (512u << 10))) * (scale * sm.w.hsc[1]);
                    }
                };
                emit_sh_tile(0, a0_t0, a1_t0);
                emit_sh_tile(1, a0_t1, a1_t1);
            }
            return;
        }
    }

    // Routed cross-token deduplication.
    if (tid < rr) sm.s_ti[tid] = d_ids[tid];
    __syncthreads();
    const int tok = a >> 3;
    const int slot = a & 7;
    const int eid = sm.s_ti[a];
    if (eid < 0) return;
    bool first_in_tok = true;
    for (int s = 0; s < slot; ++s) {
        if (sm.s_ti[tok * 8 + s] == eid) first_in_tok = false;
    }
    int cnt = 1;
    uint64_t dst_lo = uint64_t(a), dst_hi = 0ULL;
    if (first_in_tok) {
        for (int idx = 0; idx < tok * 8; ++idx) {
            if (sm.s_ti[idx] == eid) return;
        }
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (sm.s_ti[tn * 8 + s] == eid) {
                    const int da = tn * 8 + s;
                    if (cnt < 8) {
                        dst_lo |= uint64_t(da) << (cnt * 8);
                    } else if constexpr (R == 16) {
                        if (cnt < 16) dst_hi |= uint64_t(da) << ((cnt - 8) * 8);
                    }
                    ++cnt;
                    break;
                }
            }
        }
    }
    const uint8_t* exp_base_dn = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base_dn) return;
    if (tid == 0) {
        s_park.rt.d_ptr_addr = reinterpret_cast<uintptr_t>(exp_base_dn + down_off);
        s_park.rt.h_buf_addr = reinterpret_cast<uintptr_t>(h_buf);
        s_park.rt.d_buf_addr = reinterpret_cast<uintptr_t>(d_buf);
        s_park.rt.d_meta_off = d_meta_off;
        s_park.rt.n_embd = n_embd;
        s_park.rt.cnt = uint32_t(cnt);
        s_park.rt.dst[0] = uint32_t(dst_lo & 0xFFFFFFFFULL);
        s_park.rt.dst[1] = uint32_t(dst_lo >> 32);
        if constexpr (R == 16) {
            s_park.rt.dst[2] = uint32_t(dst_hi & 0xFFFFFFFFULL);
            s_park.rt.dst[3] = uint32_t(dst_hi >> 32);
        }
        s_park.rt.bx = bx;
    }
    // Convergent WAR barrier #1: all warps finish reading sm.s_ti before Phase 2 writes sm.w!
    __syncthreads();

    // U3_g256 Routed Deduplicated Path (128-lane warp -> 1 b64 = 64 output rows, m_inv sunk after for(seg)!).
    HERD_MOE_SMEM_RO_REF(pk, s_park.rt);
    int tot_cnt = int(pk.cnt);
    HERD_KEEP_REG_1(tot_cnt);
    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;

#pragma unroll 1
    for (int off = 0; off < tot_cnt; off += kSubR) {
#if defined(__MUSA_ARCH__)
        // Wave X32-A: Single-operand LICM barrier blocks mp_21 mcc from hoisting tid-derived offsets across off-loop.
        asm volatile("" : "+R"(tid));
#endif
        HERD_KEEP_REG_1(off);
        const int m_sub = min(kSubR, tot_cnt - off);
        const uint32_t d_sub = pk.dst[off >> 2] >> ((off & 2) * 8);

        if constexpr (PREQUANT_H) {
            if (sub < m_sub) {
                const int dst_mi = int((d_sub >> (sub * 8)) & 0xFFu);
                const int dst_off = sub * 130 + (l128 >> 6) * 65 + (l128 & 63);
                sm.w.sh[dst_off] = h_u32_preq[uint32_t(dst_mi) * 128u + uint32_t(l128)];
                if (l128 == 0) {
                    sm.w.hsc[sub] = h_sc_preq[dst_mi];
                    sm.w.shs[sub * 2 + 0] = h_shs_preq[size_t(dst_mi) * 2u + 0u];
                    sm.w.shs[sub * 2 + 1] = h_shs_preq[size_t(dst_mi) * 2u + 1u];
                }
            }
        } else {
#pragma unroll 1
            for (int mi = 0; mi < m_sub; ++mi) {
                const int dst_mi = int((d_sub >> (mi * 8)) & 0xFFu);
                const float* h_base = reinterpret_cast<const float*>(uintptr_t(pk.h_buf_addr));
                float hsc = 0.0f;
                uint32_t shs0 = 0u, shs1 = 0u;
                u3_quant_h512_256t(h_base + size_t(dst_mi) * 512u,
                                   sm.w.sh + mi * 130, sm.w.s_wmax, sm.w.s_wsum,
                                   tid, /*pad65=*/true, hsc, shs0, shs1);
                if (tid == 0) {
                    sm.w.hsc[mi] = hsc;
                    sm.w.shs[mi * 2 + 0] = shs0;
                    sm.w.shs[mi * 2 + 1] = shs1;
                }
            }
        }
        __syncthreads();

        const int b64 = pk.bx * 2 + sub;
        const uint8_t* d_ptr0 = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
        const uint4* wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64) * 6u * 128u + size_t(l128);
        uint32_t a0 = 0u, a1 = 0u;
        // Both segments use the same group scale, loaded AFTER the integer dot loop completes.
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            HERD_KEEP_REG_1(seg);
            const uint4* wseg = wp + size_t(seg) * 3u * 128u;
            if (m_sub >= 2) {
                u3_stream128_u4_r2_lean<130, true, PREQUANT_H>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1);
            } else {
                u3_stream128_u4_r2_lean<130, false, PREQUANT_H>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1);
            }
        }

        // Wave CDM-15D + X32-A: Sink m_inv load strictly after for(seg), 32-bit index + MUSA __ldg.
        const uint8_t* d_ptr_ep = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
        const uint32_t* mp_inv = reinterpret_cast<const uint32_t*>(d_ptr_ep + pk.d_meta_off) + (uint32_t(b64) * 128u + uint32_t(l128));
#if defined(__MUSA_ARCH__)
        const uint32_t m_inv = __ldg(mp_inv);
#else
        const uint32_t m_inv = *mp_inv;
#endif
        const uint16_t hh = uint16_t(m_inv & 0xffffu);
        const float wsc = __half2float(*reinterpret_cast<const __half*>(&hh));
        const uint32_t w_bias = (m_inv >> 16) << 8;

        // Wave X4-B (CF-06): 0-shfl +0 B SMEM 2-lane reduction reusing retired sm.w.sh[0..255] (128 floats/row!).
        const float f0 = float(int32_t((a0 << 1) - w_bias - sm.w.shs[0 * 2 + k2] * 7u + 256u * 896u)) * wsc;
        const float f1 = (m_sub >= 2)
            ? (float(int32_t((a1 << 1) - w_bias - sm.w.shs[1 * 2 + k2] * 7u + 256u * 896u)) * wsc)
            : 0.0f;
        __syncthreads();
        float* rf = reinterpret_cast<float*>(sm.w.sh);
        if (k2 == 1) {
            rf[tid >> 1] = f0;
            if (m_sub >= 2) rf[128 + (tid >> 1)] = f1;
        }
        __syncthreads();
        if (k2 == 0) {
            const int r_ep = l128 >> 1;
            const int b64_ep = pk.bx * 2 + sub;
            const int out_col = b64_ep * 64 + r_ep;
            const int ne = pk.n_embd;
            float* out_r = reinterpret_cast<float*>(uintptr_t(pk.d_buf_addr));
            const uint32_t d_sub_ep = pk.dst[off >> 2] >> ((off & 2) * 8);
            const int dst0 = int(d_sub_ep & 0xFFu);
            out_r[size_t(dst0) * size_t(ne) + size_t(out_col)] = (f0 + rf[tid >> 1]) * sm.w.hsc[0];
            if (m_sub >= 2) {
                const int dst1 = int((d_sub_ep >> 8) & 0xFFu);
                out_r[size_t(dst1) * size_t(ne) + size_t(out_col)] = (f1 + rf[128 + (tid >> 1)]) * sm.w.hsc[1];
            }
        }

        if constexpr (R > 2) {
            // Convergent WAR barrier: finish reading sm.w.{sh,hsc,shs} before next chunk re-quantizes into sm.w!
            if (off + kSubR < tot_cnt) __syncthreads();
        }
    }
}

// ============================================================================
// Wave X41-C2: 4-Cluster Routed-ONLY U3_g256 kSubR=4 MoE R=16 Kernels (0-shfl, 0-ULP)
//   - Leaves legacy kSubR=2 U3 kernels & imma_launch_u3_moe_dedup_rN untouched (protects 10 U3 test locks).
//   - GU: m_sub<=2 keeps 2-pass sx[2*260]; m_sub in {3,4} stages seg in {0,1} into sx[4*132] (2,112 B)
//         and accumulates exact 256-elem byte sums into sxs[16]. Raw SMEM = 2,176 + 64 = 2,240 B <= 2,240 B.
//   - DOWN: 1-pass pre-quantized h_u32_preq into sh[4*130] (2,080 B), 0 HBM reloads, retired sh 2-lane
//         reduction for all 4 rows in 1 round. Raw SMEM = 2,128 + 48 = 2,176 B <= 2,240 B.
// ============================================================================
__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    float* __restrict__ h_buf,
    size_t gate_off, size_t up_off, uint32_t gu_meta_off,
    int n, int rr, float clamp_limit) {
    constexpr int kSubR = 4;
    constexpr int kMaxSlots = 128;
    constexpr int kHalfStride = 4 * 65; // 260 u32/row for m_sub <= 2
    constexpr int kSegStride = 4 * 33;  // 132 u32/row for m_sub in {3, 4} (4x132 = 528 u32 = 2,112 B)
    int b32 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    int tid = int(threadIdx.x);

    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sx[kSubR * kSegStride];
            uint32_t sxs[kSubR * 4];
        } work;
        struct {
            float sfu[kSubR * 32];
        } sp;
    } sm;
    alignas(8) __shared__ struct {
        uint64_t x_u32_addr;
        uint64_t x_sc_addr;
        uint64_t h_buf_addr;
        uint64_t gate_base_addr;
        uint64_t up_base_addr;
        uint32_t gu_meta_off;
        uint32_t cnt;
        uint32_t dst[4];
    } s_park;
    static_assert(sizeof(sm) + sizeof(s_park) <= 2240u,
                  "U3 GU R16 SubR4 raw SMEM must stay <= 2,240 B");

    if (tid < rr) sm.s_ti[tid] = d_ids[tid];
    __syncthreads();
    const int tok = a >> 3;
    const int slot = a & 7;
    const int eid = sm.s_ti[a];
    if (eid < 0) return;
    bool first_in_tok = true;
    for (int s = 0; s < slot; ++s) {
        if (sm.s_ti[tok * 8 + s] == eid) first_in_tok = false;
    }
    int cnt = 1;
    uint64_t dst_lo = uint64_t(a), dst_hi = 0ULL;
    if (first_in_tok) {
        for (int idx = 0; idx < tok * 8; ++idx) {
            if (sm.s_ti[idx] == eid) return;
        }
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (sm.s_ti[tn * 8 + s] == eid) {
                    const int da = tn * 8 + s;
                    if (cnt < 8) {
                        dst_lo |= uint64_t(da) << (cnt * 8);
                    } else if (cnt < 16) {
                        dst_hi |= uint64_t(da) << ((cnt - 8) * 8);
                    }
                    ++cnt;
                    break;
                }
            }
        }
    }
    const uint8_t* exp_base0 = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base0) return;
    if (tid == 0) {
        s_park.x_u32_addr = reinterpret_cast<uintptr_t>(x_u32);
        s_park.x_sc_addr = reinterpret_cast<uintptr_t>(x_scales);
        s_park.h_buf_addr = reinterpret_cast<uintptr_t>(h_buf);
        s_park.gate_base_addr = reinterpret_cast<uintptr_t>(exp_base0 + gate_off);
        s_park.up_base_addr = reinterpret_cast<uintptr_t>(exp_base0 + up_off);
        s_park.gu_meta_off = gu_meta_off;
        s_park.cnt = uint32_t(cnt);
        s_park.dst[0] = uint32_t(dst_lo & 0xFFFFFFFFULL);
        s_park.dst[1] = uint32_t(dst_lo >> 32);
        s_park.dst[2] = uint32_t(dst_hi & 0xFFFFFFFFULL);
        s_park.dst[3] = uint32_t(dst_hi >> 32);
    }
    __syncthreads();

    const volatile auto& pk = s_park;
    const int tot_cnt = int(pk.cnt);

#pragma unroll 1
    for (int off = 0; off < tot_cnt; off += kSubR) {
        const int m_sub = min(kSubR, tot_cnt - off);
        if (m_sub <= 2) {
            float f0 = 0.0f, f1 = 0.0f;
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                #if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(h) :: "memory");
                #endif
#if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(tid));
                asm volatile("" : "+R"(b32));
#endif
                const uint32_t d_sub_ld = pk.dst[off >> 2];
                const int load_row = tid >> 7;
                if (load_row < m_sub) {
                    const int l128_l = tid & 127;
                    const int group_l = l128_l >> 5;
                    const int l32_l = l128_l & 31;
                    const int dst_idx = int((d_sub_ld >> (load_row * 8)) & 0xFFu);
                    const int tk = dst_idx >> 3;
                    const uintptr_t xb = uintptr_t(pk.x_u32_addr);
                    const uint32_t word_off = uint32_t(tk) * 512u + uint32_t((h * 4 + group_l) * 64 + l32_l);
                    const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(xb + size_t(word_off) * 4u);
                    const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(xb + size_t(word_off + 32u) * 4u);
#if defined(__MUSA_ARCH__)
                    const uint32_t lo = __ldg(xp0), hi = __ldg(xp1);
#else
                    const uint32_t lo = *xp0, hi = *xp1;
#endif
                    const int to = load_row * kHalfStride + group_l * 65 + l32_l;
                    sm.work.sx[to] = lo;
                    sm.work.sx[to + 32] = hi;
                }
                __syncthreads();
                if (tid < m_sub * 4) {
                    const int lr = tid >> 2;
                    const int gr = tid & 3;
                    const uint32_t* xp_g = sm.work.sx + lr * kHalfStride + gr * 65;
                    uint32_t sum = 0u;
#pragma unroll 1
                    for (int k = 0; k < 32; ++k) {
                        sum = __dp4a(0x01010101u, xp_g[k], __dp4a(0x01010101u, xp_g[k + 32], sum));
                    }
                    sm.work.sxs[tid] = sum;
                }
                __syncthreads();

                const int proj_w = tid >> 7;
                const int l128 = tid & 127;
                const int k4 = l128 & 3;
                const uint8_t* p_base = reinterpret_cast<const uint8_t*>(
                    uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr));
                const uint4* wp = reinterpret_cast<const uint4*>(p_base) +
                                  size_t(b32) * 12u * 128u + size_t(l128) + size_t(h) * 6u * 128u;
                uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
                for (int seg = 0; seg < 2; ++seg) {
                    #if defined(__MUSA_ARCH__)
                    asm volatile("" : "+R"(seg) :: "memory");
                    #endif
                    const uint4* wseg = wp + size_t(seg) * 3u * 128u;
                    if (m_sub >= 2) {
                        u3_stream128_u4_r2_lean<kHalfStride, true>(wseg, 128u, sm.work.sx,
                                                                   k4 * 65 + seg * 32, a0, a1);
                    } else {
                        u3_stream128_u4_r2_lean<kHalfStride, false>(wseg, 128u, sm.work.sx,
                                                                    k4 * 65 + seg * 32, a0, a1);
                    }
                }
                const uintptr_t mbase = uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr) + size_t(pk.gu_meta_off);
                const uint32_t midx = uint32_t(b32) * 256u + uint32_t(l128) + uint32_t(h) * 128u;
                const uint32_t* mp = reinterpret_cast<const uint32_t*>(mbase + size_t(midx) * 4u);
#if defined(__MUSA_ARCH__)
                const uint32_t m = __ldg(mp);
#else
                const uint32_t m = *mp;
#endif
                const float v0 = u3_gu_half_sum(a0, m, sm.work.sxs[k4]);
                const float v1 = (m_sub >= 2) ? u3_gu_half_sum(a1, m, sm.work.sxs[4 + k4]) : 0.0f;
                __syncthreads();
                float* sf = reinterpret_cast<float*>(sm.work.sx);
                sf[tid] = v0;
                if (m_sub >= 2) sf[256 + tid] = v1;
                __syncthreads();
                if (k4 == 0) {
                    const float h0_sum = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
                    f0 = (h == 0) ? h0_sum : (f0 + h0_sum);
                    if (m_sub >= 2) {
                        const float h1_sum = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
                        f1 = (h == 0) ? h1_sum : (f1 + h1_sum);
                    }
                }
                if (h == 0) __syncthreads();
            }

            __syncthreads();
            const int proj_e = tid >> 7;
            const int l128_e = tid & 127;
            const int k4_e = l128_e & 3;
            const int r_e = l128_e >> 2;
            if (proj_e == 1 && k4_e == 0) {
                sm.sp.sfu[r_e] = f0;
                if (m_sub >= 2) sm.sp.sfu[32 + r_e] = f1;
            }
            __syncthreads();

            if (proj_e == 0 && k4_e == 0) {
                const int row = b32 * 32 + r_e;
                const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(pk.x_sc_addr));
                float* h_out = reinterpret_cast<float*>(uintptr_t(pk.h_buf_addr));
                auto emit_u3 = [&](int dst_idx, float fg_sum, float fu_sum) {
                    const int tk = dst_idx >> 3;
                    const float xsc = xsc_ptr[tk];
                    float gv = fg_sum * xsc;
                    float uv = fu_sum * xsc;
                    if (clamp_limit > 0.0f) {
                        gv = fminf(gv, clamp_limit);
                        uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
                    }
#if defined(__MUSA_ARCH__)
                    h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                    h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
                };
                const uint32_t d_sub_ep = pk.dst[off >> 2];
                emit_u3(int(d_sub_ep & 0xFFu), f0, sm.sp.sfu[r_e]);
                if (m_sub >= 2) emit_u3(int((d_sub_ep >> 8) & 0xFFu), f1, sm.sp.sfu[32 + r_e]);
            }
        } else {
            // CTA-uniform SubR=4 path (m_sub in {3, 4}): seg-split 528 u32 SMEM -> 2x weight bandwidth reduction!
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                #if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(h) :: "memory");
                #endif
#if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(tid));
                asm volatile("" : "+R"(b32));
#endif
                const int proj_w = tid >> 7;
                const int l128 = tid & 127;
                const int k4 = l128 & 3;
                const uint8_t* p_base = reinterpret_cast<const uint8_t*>(
                    uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr));
                const uint4* wp = reinterpret_cast<const uint4*>(p_base) +
                                  size_t(b32) * 12u * 128u + size_t(l128) + size_t(h) * 6u * 128u;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
                for (int seg = 0; seg < 2; ++seg) {
                    #if defined(__MUSA_ARCH__)
                    asm volatile("" : "+R"(seg) :: "memory");
                    #endif
                    {
                        const uint32_t d_sub_ld = pk.dst[off >> 2];
                        const int half2 = tid >> 7;
                        const int group_l = (tid >> 5) & 3;
                        const int l32_l = tid & 31;
                        const uintptr_t xb = uintptr_t(pk.x_u32_addr);
                        const uint32_t seg_off = uint32_t((h * 4 + group_l) * 64 + seg * 32 + l32_l);
                        const int dst_a = int((d_sub_ld >> (half2 * 8)) & 0xFFu);
                        const uint32_t* xpa = reinterpret_cast<const uint32_t*>(
                            xb + size_t(uint32_t(dst_a >> 3) * 512u + seg_off) * 4u);
#if defined(__MUSA_ARCH__)
                        sm.work.sx[half2 * kSegStride + group_l * 33 + l32_l] = __ldg(xpa);
#else
                        sm.work.sx[half2 * kSegStride + group_l * 33 + l32_l] = *xpa;
#endif
                        const int rb = half2 + 2;
                        if (rb < m_sub) {
                            const int dst_b = int((d_sub_ld >> (rb * 8)) & 0xFFu);
                            const uint32_t* xpb = reinterpret_cast<const uint32_t*>(
                                xb + size_t(uint32_t(dst_b >> 3) * 512u + seg_off) * 4u);
#if defined(__MUSA_ARCH__)
                            sm.work.sx[rb * kSegStride + group_l * 33 + l32_l] = __ldg(xpb);
#else
                            sm.work.sx[rb * kSegStride + group_l * 33 + l32_l] = *xpb;
#endif
                        }
                    }
                    __syncthreads();
                    if (tid < m_sub * 4) {
                        const int lr = tid >> 2;
                        const int gr = tid & 3;
                        const uint32_t* xp_g = sm.work.sx + lr * kSegStride + gr * 33;
                        uint32_t sum = 0u;
#pragma unroll 1
                        for (int k = 0; k < 32; ++k) {
                            sum = __dp4a(0x01010101u, xp_g[k], sum);
                        }
                        sm.work.sxs[tid] = (seg == 0) ? sum : (sm.work.sxs[tid] + sum);
                    }
                    const uint4* wseg = wp + size_t(seg) * 3u * 128u;
                    if (m_sub > 3) {
                        u3_stream128_u4_r4_lean<kSegStride, true>(wseg, 128u, sm.work.sx,
                                                                  k4 * 33, a0, a1, a2, a3);
                    } else {
                        u3_stream128_u4_r4_lean<kSegStride, false>(wseg, 128u, sm.work.sx,
                                                                   k4 * 33, a0, a1, a2, a3);
                    }
                    if (seg == 0) __syncthreads();
                }
                // Convergent RAW+WAR barrier: seg=1 finishes writing sm.work.sxs and reading sm.work.sx.
                __syncthreads();

                const uintptr_t mbase = uintptr_t(proj_w ? pk.up_base_addr : pk.gate_base_addr) + size_t(pk.gu_meta_off);
                const uint32_t midx = uint32_t(b32) * 256u + uint32_t(l128) + uint32_t(h) * 128u;
                const uint32_t* mp = reinterpret_cast<const uint32_t*>(mbase + size_t(midx) * 4u);
#if defined(__MUSA_ARCH__)
                const uint32_t m = __ldg(mp);
#else
                const uint32_t m = *mp;
#endif
                const float v0 = u3_gu_half_sum(a0, m, sm.work.sxs[0 * 4 + k4]);
                const float v1 = u3_gu_half_sum(a1, m, sm.work.sxs[1 * 4 + k4]);
                const float v2 = u3_gu_half_sum(a2, m, sm.work.sxs[2 * 4 + k4]);
                const float v3 = (m_sub > 3) ? u3_gu_half_sum(a3, m, sm.work.sxs[3 * 4 + k4]) : 0.0f;

                // 2-round exact 0-ULP 4-lane reduction reusing retired sm.work.sx[0..511] (0-shfl, +0 B SMEM).
                float* sf = reinterpret_cast<float*>(sm.work.sx);
                sf[tid] = v0;
                sf[256 + tid] = v1;
                __syncthreads();
                if (k4 == 0) {
                    const float h0_sum = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
                    const float h1_sum = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
                    f0 = (h == 0) ? h0_sum : (f0 + h0_sum);
                    f1 = (h == 0) ? h1_sum : (f1 + h1_sum);
                }
                __syncthreads();
                sf[tid] = v2;
                if (m_sub > 3) sf[256 + tid] = v3;
                __syncthreads();
                if (k4 == 0) {
                    const float h2_sum = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
                    f2 = (h == 0) ? h2_sum : (f2 + h2_sum);
                    if (m_sub > 3) {
                        const float h3_sum = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
                        f3 = (h == 0) ? h3_sum : (f3 + h3_sum);
                    }
                }
                if (h == 0) __syncthreads();
            }

            __syncthreads();
            const int proj_e = tid >> 7;
            const int l128_e = tid & 127;
            const int k4_e = l128_e & 3;
            const int r_e = l128_e >> 2;
            if (proj_e == 1 && k4_e == 0) {
                sm.sp.sfu[0 * 32 + r_e] = f0;
                sm.sp.sfu[1 * 32 + r_e] = f1;
                sm.sp.sfu[2 * 32 + r_e] = f2;
                if (m_sub > 3) sm.sp.sfu[3 * 32 + r_e] = f3;
            }
            __syncthreads();

            if (proj_e == 0 && k4_e == 0) {
                const int row = b32 * 32 + r_e;
                const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(pk.x_sc_addr));
                float* h_out = reinterpret_cast<float*>(uintptr_t(pk.h_buf_addr));
                auto emit_u3 = [&](int dst_idx, float fg_sum, float fu_sum) {
                    const int tk = dst_idx >> 3;
                    const float xsc = xsc_ptr[tk];
                    float gv = fg_sum * xsc;
                    float uv = fu_sum * xsc;
                    if (clamp_limit > 0.0f) {
                        gv = fminf(gv, clamp_limit);
                        uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
                    }
#if defined(__MUSA_ARCH__)
                    h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
                    h_out[size_t(dst_idx) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
                };
                const uint32_t d_sub_ep = pk.dst[off >> 2];
                emit_u3(int(d_sub_ep & 0xFFu), f0, sm.sp.sfu[0 * 32 + r_e]);
                emit_u3(int((d_sub_ep >> 8) & 0xFFu), f1, sm.sp.sfu[1 * 32 + r_e]);
                emit_u3(int((d_sub_ep >> 16) & 0xFFu), f2, sm.sp.sfu[2 * 32 + r_e]);
                if (m_sub > 3) emit_u3(int((d_sub_ep >> 24) & 0xFFu), f3, sm.sp.sfu[3 * 32 + r_e]);
            }
        }
        if (off + kSubR < tot_cnt) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u3_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel(
    const void* const* __restrict__ d_slots_layer,
    const int32_t* __restrict__ d_ids,
    float* __restrict__ d_buf,
    uint32_t down_off, uint32_t d_meta_off,
    int n_embd, int n, int rr,
    const uint32_t* __restrict__ h_u32_preq,
    const float* __restrict__ h_sc_preq,
    const uint32_t* __restrict__ h_shs_preq) {
    constexpr int kSubR = 4;
    constexpr int kMaxSlots = 128;
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    int tid = int(threadIdx.x);

    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sh[kSubR * 130]; // 4 rows x 130 u32 = 2,080 B (1-pass!)
            float hsc[kSubR];         // 16 B
            uint32_t shs[kSubR * 2];  // 32 B
        } w;
    } sm;
    alignas(8) __shared__ struct {
        uint64_t d_ptr_addr;
        uint64_t d_buf_addr;
        uint32_t d_meta_off;
        int n_embd;
        uint32_t cnt;
        int bx;
        uint32_t dst[4];
    } s_park;
    static_assert(sizeof(sm) + sizeof(s_park) <= 2240u,
                  "U3 DOWN R16 SubR4 raw SMEM must stay <= 2,240 B");

    if (tid < rr) sm.s_ti[tid] = d_ids[tid];
    __syncthreads();
    const int tok = a >> 3;
    const int slot = a & 7;
    const int eid = sm.s_ti[a];
    if (eid < 0) return;
    bool first_in_tok = true;
    for (int s = 0; s < slot; ++s) {
        if (sm.s_ti[tok * 8 + s] == eid) first_in_tok = false;
    }
    int cnt = 1;
    uint64_t dst_lo = uint64_t(a), dst_hi = 0ULL;
    if (first_in_tok) {
        for (int idx = 0; idx < tok * 8; ++idx) {
            if (sm.s_ti[idx] == eid) return;
        }
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (sm.s_ti[tn * 8 + s] == eid) {
                    const int da = tn * 8 + s;
                    if (cnt < 8) {
                        dst_lo |= uint64_t(da) << (cnt * 8);
                    } else if (cnt < 16) {
                        dst_hi |= uint64_t(da) << ((cnt - 8) * 8);
                    }
                    ++cnt;
                    break;
                }
            }
        }
    }
    const uint8_t* exp_base_dn = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base_dn) return;
    if (tid == 0) {
        s_park.d_ptr_addr = reinterpret_cast<uintptr_t>(exp_base_dn + down_off);
        s_park.d_buf_addr = reinterpret_cast<uintptr_t>(d_buf);
        s_park.d_meta_off = d_meta_off;
        s_park.n_embd = n_embd;
        s_park.cnt = uint32_t(cnt);
        s_park.bx = bx;
        s_park.dst[0] = uint32_t(dst_lo & 0xFFFFFFFFULL);
        s_park.dst[1] = uint32_t(dst_lo >> 32);
        s_park.dst[2] = uint32_t(dst_hi & 0xFFFFFFFFULL);
        s_park.dst[3] = uint32_t(dst_hi >> 32);
    }
    __syncthreads();

    const volatile auto& pk = s_park;
    const int tot_cnt = int(pk.cnt);

#pragma unroll 1
    for (int off = 0; off < tot_cnt; off += kSubR) {
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(tid));
#endif
        const int sub = tid >> 7;
        const int l128 = tid & 127;
        const int k2 = l128 & 1;
        const int m_sub = min(kSubR, tot_cnt - off);
        const uint32_t d_sub = pk.dst[off >> 2];

        // 1-pass pre-quantized h_u32_preq load for all m_sub in [1..4] rows.
        if (sub < m_sub) {
            const int dst_mi = int((d_sub >> (sub * 8)) & 0xFFu);
            const int dst_off = sub * 130 + (l128 >> 6) * 65 + (l128 & 63);
            sm.w.sh[dst_off] = h_u32_preq[uint32_t(dst_mi) * 128u + uint32_t(l128)];
            if (l128 == 0) {
                sm.w.hsc[sub] = h_sc_preq[dst_mi];
                sm.w.shs[sub * 2 + 0] = h_shs_preq[size_t(dst_mi) * 2u + 0u];
                sm.w.shs[sub * 2 + 1] = h_shs_preq[size_t(dst_mi) * 2u + 1u];
            }
        }
        if (sub + 2 < m_sub) {
            const int r23 = sub + 2;
            const int dst_mi = int((d_sub >> (r23 * 8)) & 0xFFu);
            const int dst_off = r23 * 130 + (l128 >> 6) * 65 + (l128 & 63);
            sm.w.sh[dst_off] = h_u32_preq[uint32_t(dst_mi) * 128u + uint32_t(l128)];
            if (l128 == 0) {
                sm.w.hsc[r23] = h_sc_preq[dst_mi];
                sm.w.shs[r23 * 2 + 0] = h_shs_preq[size_t(dst_mi) * 2u + 0u];
                sm.w.shs[r23 * 2 + 1] = h_shs_preq[size_t(dst_mi) * 2u + 1u];
            }
        }
        __syncthreads();

        const int b64 = pk.bx * 2 + sub;
        const uint8_t* d_ptr0 = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
        const uint4* wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64) * 6u * 128u + size_t(l128);

        if (m_sub <= 2) {
            uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
            for (int seg = 0; seg < 2; ++seg) {
                #if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(seg) :: "memory");
                #endif
                const uint4* wseg = wp + size_t(seg) * 3u * 128u;
                if (m_sub >= 2) {
                    u3_stream128_u4_r2_lean<130, true, true>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1);
                } else {
                    u3_stream128_u4_r2_lean<130, false, true>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1);
                }
            }
            const uint8_t* d_ptr_ep = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
            const uint32_t* mp_inv = reinterpret_cast<const uint32_t*>(d_ptr_ep + pk.d_meta_off) + (uint32_t(b64) * 128u + uint32_t(l128));
#if defined(__MUSA_ARCH__)
            const uint32_t m_inv = __ldg(mp_inv);
#else
            const uint32_t m_inv = *mp_inv;
#endif
            const uint16_t hh = uint16_t(m_inv & 0xffffu);
            const float wsc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t w_bias = (m_inv >> 16) << 8;

            const float f0 = float(int32_t((a0 << 1) - w_bias - sm.w.shs[0 * 2 + k2] * 7u + 256u * 896u)) * wsc;
            const float f1 = (m_sub >= 2)
                ? (float(int32_t((a1 << 1) - w_bias - sm.w.shs[1 * 2 + k2] * 7u + 256u * 896u)) * wsc)
                : 0.0f;
            __syncthreads();
            float* rf = reinterpret_cast<float*>(sm.w.sh);
            if (k2 == 1) {
                rf[tid >> 1] = f0;
                if (m_sub >= 2) rf[128 + (tid >> 1)] = f1;
            }
            __syncthreads();
            if (k2 == 0) {
                const int r_ep = l128 >> 1;
                const int b64_ep = pk.bx * 2 + sub;
                const int out_col = b64_ep * 64 + r_ep;
                const int ne = pk.n_embd;
                float* out_r = reinterpret_cast<float*>(uintptr_t(pk.d_buf_addr));
                const uint32_t d_sub_ep = pk.dst[off >> 2];
                const int dst0 = int(d_sub_ep & 0xFFu);
                out_r[size_t(dst0) * size_t(ne) + size_t(out_col)] = (f0 + rf[tid >> 1]) * sm.w.hsc[0];
                if (m_sub >= 2) {
                    const int dst1 = int((d_sub_ep >> 8) & 0xFFu);
                    out_r[size_t(dst1) * size_t(ne) + size_t(out_col)] = (f1 + rf[128 + (tid >> 1)]) * sm.w.hsc[1];
                }
            }
        } else {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
            for (int seg = 0; seg < 2; ++seg) {
                #if defined(__MUSA_ARCH__)
                asm volatile("" : "+R"(seg) :: "memory");
                #endif
                const uint4* wseg = wp + size_t(seg) * 3u * 128u;
                if (m_sub > 3) {
                    u3_stream128_u4_r4_lean<130, true>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1, a2, a3);
                } else {
                    u3_stream128_u4_r4_lean<130, false>(wseg, 128u, sm.w.sh, k2 * 65 + seg * 32, a0, a1, a2, a3);
                }
            }
            const uint8_t* d_ptr_ep = reinterpret_cast<const uint8_t*>(uintptr_t(pk.d_ptr_addr));
            const uint32_t* mp_inv = reinterpret_cast<const uint32_t*>(d_ptr_ep + pk.d_meta_off) + (uint32_t(b64) * 128u + uint32_t(l128));
#if defined(__MUSA_ARCH__)
            const uint32_t m_inv = __ldg(mp_inv);
#else
            const uint32_t m_inv = *mp_inv;
#endif
            const uint16_t hh = uint16_t(m_inv & 0xffffu);
            const float wsc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t w_bias = (m_inv >> 16) << 8;

            const float f0 = float(int32_t((a0 << 1) - w_bias - sm.w.shs[0 * 2 + k2] * 7u + 256u * 896u)) * wsc;
            const float f1 = float(int32_t((a1 << 1) - w_bias - sm.w.shs[1 * 2 + k2] * 7u + 256u * 896u)) * wsc;
            const float f2 = float(int32_t((a2 << 1) - w_bias - sm.w.shs[2 * 2 + k2] * 7u + 256u * 896u)) * wsc;
            const float f3 = (m_sub > 3)
                ? (float(int32_t((a3 << 1) - w_bias - sm.w.shs[3 * 2 + k2] * 7u + 256u * 896u)) * wsc)
                : 0.0f;

            // 1-round 0-shfl 2-lane reduction for all 4 rows reusing retired sm.w.sh[0..511] (512 <= 520 u32!).
            __syncthreads();
            float* rf = reinterpret_cast<float*>(sm.w.sh);
            if (k2 == 1) {
                rf[tid >> 1] = f0;
                rf[128 + (tid >> 1)] = f1;
                rf[256 + (tid >> 1)] = f2;
                if (m_sub > 3) rf[384 + (tid >> 1)] = f3;
            }
            __syncthreads();
            if (k2 == 0) {
                const int r_ep = l128 >> 1;
                const int b64_ep = pk.bx * 2 + sub;
                const int out_col = b64_ep * 64 + r_ep;
                const int ne = pk.n_embd;
                float* out_r = reinterpret_cast<float*>(uintptr_t(pk.d_buf_addr));
                const uint32_t d_sub_ep = pk.dst[off >> 2];
                const int dst0 = int(d_sub_ep & 0xFFu);
                const int dst1 = int((d_sub_ep >> 8) & 0xFFu);
                const int dst2 = int((d_sub_ep >> 16) & 0xFFu);
                out_r[size_t(dst0) * size_t(ne) + size_t(out_col)] = (f0 + rf[tid >> 1]) * sm.w.hsc[0];
                out_r[size_t(dst1) * size_t(ne) + size_t(out_col)] = (f1 + rf[128 + (tid >> 1)]) * sm.w.hsc[1];
                out_r[size_t(dst2) * size_t(ne) + size_t(out_col)] = (f2 + rf[256 + (tid >> 1)]) * sm.w.hsc[2];
                if (m_sub > 3) {
                    const int dst3 = int((d_sub_ep >> 24) & 0xFFu);
                    out_r[size_t(dst3) * size_t(ne) + size_t(out_col)] = (f3 + rf[384 + (tid >> 1)]) * sm.w.hsc[3];
                }
            }
        }
        if (off + kSubR < tot_cnt) __syncthreads();
    }
}

// Wave CDM-3 (O-03 + O-20): Dedicated <=48-VGPR Shared-ONLY GU & DOWN kernels so Routed
// <R, false> runs at full 4-CTA/MP (64 VGPR) residency instead of 2-CTA/MP (67-69 VGPR),
// and can execute as a concurrent O-03 no-edge MUSA Graph sibling branch!
__global__ void __launch_bounds__(256, 4)
imma_u4_shared_gu_only_r2_kernel(const uint32_t* __restrict__ x_u32,
                                 const float* __restrict__ x_scales,
                                 const uint32_t* __restrict__ x_sums,
                                 int n,
                                 const uint8_t* __restrict__ sh_gate_base, uint32_t sh_g_sc_off, uint32_t sh_g_su_off,
                                 const uint8_t* __restrict__ sh_up_base, uint32_t sh_u_sc_off, uint32_t sh_u_su_off,
                                 float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int tk_base = by * 2;
    const int m_sub = min(2, n - tk_base);
    if (m_sub <= 0) return;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sp_u[64];
        } sp_u4;
    } sm;
    // Wave CDM-15D: 64 B scalar-only parking + SPLIT_PROJ (1 ptr + 2 accumulators -> <= 48 VGPR 4-Cluster!).
    __shared__ struct {
        uint64_t x_sc_addr;
        uint64_t x_su_addr;
        uint64_t sh_h_addr;
        uint64_t sh_gate_addr;
        uint64_t sh_up_addr;
        uint32_t sh_g_sc_off;
        uint32_t sh_g_su_off;
        uint32_t sh_u_sc_off;
        uint32_t sh_u_su_off;
        float sh_clamp;
        float sh_g_scale;
    } s_ep;

    if (tid == 0) {
        s_ep.x_sc_addr = reinterpret_cast<uintptr_t>(x_scales);
        s_ep.x_su_addr = reinterpret_cast<uintptr_t>(x_sums);
        s_ep.sh_h_addr = reinterpret_cast<uintptr_t>(sh_h_buf);
        s_ep.sh_gate_addr = reinterpret_cast<uintptr_t>(sh_gate_base);
        s_ep.sh_up_addr = reinterpret_cast<uintptr_t>(sh_up_base);
        s_ep.sh_g_sc_off = sh_g_sc_off;
        s_ep.sh_g_su_off = sh_g_su_off;
        s_ep.sh_u_sc_off = sh_u_sc_off;
        s_ep.sh_u_su_off = sh_u_su_off;
        s_ep.sh_clamp = sh_clamp;
        s_ep.sh_g_scale = sh_g_scale;
    }
    sm.sx[tid] = x_u32[size_t(tk_base + 0) * 512u + tid];
    if (m_sub >= 2) sm.sx[256 + tid] = x_u32[size_t(tk_base + 1) * 512u + tid];
    __syncthreads();

    const int proj = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;
    HERD_MOE_SMEM_RO_REF(ep, s_ep);
    const uint4* wp = reinterpret_cast<const uint4*>(
        uintptr_t(proj ? ep.sh_up_addr : ep.sh_gate_addr)) +
        size_t(b64) * 16u * 256u + size_t(lane_off);

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0, const uint32_t* xp1,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp0[off],     a0);
            a0 = __dp4a(hi, xp0[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp1[off],     a1);
                a1 = __dp4a(hi, xp1[off + 4], a1);
            }
        };
        step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
    };

    unsigned int a0 = 0u, a1 = 0u;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        HERD_KEEP_REG_1(pass);
        const size_t p_off = size_t(pass) * 8u * 256u;
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            HERD_KEEP_REG_1(k);
            const int ko = k * 32 + k4;
            const uint4 w = wp[p_off + size_t(k) * 256u];
            dp_u4_r2(w, sm.sx + ko, sm.sx + 256 + ko, a0, a1, m_sub >= 2);
        }
        if (pass == 0) {
            __syncthreads();
            sm.sx[tid] = x_u32[size_t(tk_base + 0) * 512u + 256u + tid];
            if (m_sub >= 2) sm.sx[256 + tid] = x_u32[size_t(tk_base + 1) * 512u + 256u + tid];
            __syncthreads();
        }
    }
    // Wave X4-B (CF-06): 0-shfl +0 B SMEM 4-lane reduction reusing retired sm.sx[0..511].
    __syncthreads();
    sm.sx[tid] = a0;
    if (m_sub >= 2) sm.sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        a0 = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
        if (m_sub >= 2) {
            a1 = (sm.sx[256 + tid] + sm.sx[256 + tid + 1]) + (sm.sx[256 + tid + 2] + sm.sx[256 + tid + 3]);
        }
    }
    __syncthreads();
    if (proj == 1 && k4 == 0) {
        const int col = lt >> 2;
        sm.sp_u4.sp_u[0 * 32 + col] = a0;
        if (m_sub >= 2) sm.sp_u4.sp_u[1 * 32 + col] = a1;
    }
    __syncthreads();
    if (proj == 0 && k4 == 0) {
        const int col = lt >> 2;
        const int row = b32 * 32 + col;
        const uint8_t* sg_base = reinterpret_cast<const uint8_t*>(uintptr_t(ep.sh_gate_addr));
        const uint8_t* su_base = reinterpret_cast<const uint8_t*>(uintptr_t(ep.sh_up_addr));
        const float* wg_sc = reinterpret_cast<const float*>(sg_base + size_t(ep.sh_g_sc_off));
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sg_base + size_t(ep.sh_g_su_off));
        const float* wu_sc = reinterpret_cast<const float*>(su_base + size_t(ep.sh_u_sc_off));
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(su_base + size_t(ep.sh_u_su_off));
        const uint32_t* xsu_ptr = reinterpret_cast<const uint32_t*>(uintptr_t(ep.x_su_addr));
        const float* xsc_ptr = reinterpret_cast<const float*>(uintptr_t(ep.x_sc_addr));
        float* sh_out_h = reinterpret_cast<float*>(uintptr_t(ep.sh_h_addr));
        const float cl = ep.sh_clamp;
        const uint32_t wgs7 = wg_sum[row] << 7;
        const uint32_t wus7 = wu_sum[row] << 7;
        const float wgs_c = wg_sc[row] * ep.sh_g_scale;
        const float wus_c = wu_sc[row] * sh_u_scale;
        auto emit_sh = [&](int tk, unsigned int dg, unsigned int du) {
            const uint32_t xsu = xsu_ptr[tk];
            const float xs = xsc_ptr[tk];
            float gv = float(int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10))) * (wgs_c * xs);
            float uv = float(int32_t(du - wus7 - (xsu << 3) + (2048u << 10))) * (wus_c * xs);
            if (cl > 0.0f) { gv = fminf(gv, cl); uv = fminf(fmaxf(uv, -cl), cl); }
#if defined(__MUSA_ARCH__)
            sh_out_h[size_t(tk) * 512u + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
            sh_out_h[size_t(tk) * 512u + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
#endif
        };
        emit_sh(tk_base + 0, a0, sm.sp_u4.sp_u[0 * 32 + col]);
        if (m_sub >= 2) emit_sh(tk_base + 1, a1, sm.sp_u4.sp_u[1 * 32 + col]);
    }
}

template <bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_shared_down_only_r2_kernel(int n_embd, int n,
                                   const uint8_t* __restrict__ sh_down_base,
                                   uint32_t sh_d_sc_off, uint32_t sh_d_su_off,
                                   const float* __restrict__ sh_h_buf,
                                   float* __restrict__ sh_out, float sh_d_scale,
                                   const uint32_t* __restrict__ h_u32_preq = nullptr,
                                   const float* __restrict__ h_sc_preq = nullptr,
                                   const uint32_t* __restrict__ h_shs_preq = nullptr,
                                   int sh_preq_row_base = 0) {
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int tk_base = by * 2;
    const int m_sub = min(2, n - tk_base);
    if (m_sub <= 0) return;

    __shared__ struct {
        uint32_t sh[256];
        float s_wmax[8];
        uint32_t s_wsum[8];
        float hsc[2];
        uint32_t shs[2];
    } sm;

    if constexpr (PREQUANT_H) {
        const int mi = tid >> 7;
        const int l128 = tid & 127;
        if (mi < m_sub) {
            const int row = sh_preq_row_base + tk_base + mi;
            sm.sh[mi * 128 + l128] = h_u32_preq[size_t(row) * 128u + size_t(l128)];
            if (l128 == 0) {
                sm.hsc[mi] = h_sc_preq[row];
                sm.shs[mi] = h_shs_preq[size_t(row) * 2u + 0u] + h_shs_preq[size_t(row) * 2u + 1u];
            }
        }
    } else {
        for (int mi = 0; mi < m_sub; ++mi) {
            float hsc = 0.0f;
            uint32_t shs0 = 0u, shs1 = 0u;
            u3_quant_h512_256t(sh_h_buf + size_t(tk_base + mi) * 512u,
                               sm.sh + mi * 128, sm.s_wmax, sm.s_wsum,
                               tid, /*pad65=*/false, hsc, shs0, shs1);
            if (tid == 0) {
                sm.hsc[mi] = hsc;
                sm.shs[mi] = shs0 + shs1;
            }
        }
    }
    __syncthreads();

    const int k4 = tid & 3;
    const bool has1 = (m_sub >= 2);
    uint32_t a0_t0 = 0u, a1_t0 = 0u, a0_t1 = 0u, a1_t1 = 0u;
#pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
        HERD_KEEP_REG_1(tile);
        const int b64 = bx * 2 + tile;
        const auto* wp = reinterpret_cast<const uint4*>(sh_down_base) + size_t(b64) * 4u * 256u + size_t(tid);
        uint32_t a0 = 0u, a1 = 0u;
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            HERD_KEEP_REG_1(kt);
            const uint4 w = wp[size_t(kt) * 256u];
            const uint32_t* xp = sm.sh + kt * 32 + k4;
            auto dot = [&](uint32_t word, int off) {
                const uint32_t lo = word & 0x0F0F0F0Fu;
                const uint32_t hi = (word >> 4) & 0x0F0F0F0Fu;
                a0 = __dp4a(lo, xp[off], a0);
                a0 = __dp4a(hi, xp[off + 4], a0);
                if (has1) {
                    a1 = __dp4a(lo, xp[128 + off], a1);
                    a1 = __dp4a(hi, xp[128 + off + 4], a1);
                }
            };
            dot(w.x, 0); dot(w.y, 8); dot(w.z, 16); dot(w.w, 24);
        }
        if (tile == 0) { a0_t0 = a0; a1_t0 = a1; }
        else { a0_t1 = a0; a1_t1 = a1; }
    }
    __syncthreads();
    auto reduce4_sh256 = [&](uint32_t& v) {
        sm.sh[tid] = v;
        __syncthreads();
        if (k4 == 0) v = (sm.sh[tid] + sm.sh[tid + 1]) + (sm.sh[tid + 2] + sm.sh[tid + 3]);
        __syncthreads();
    };
    reduce4_sh256(a0_t0);
    reduce4_sh256(a0_t1);
    if (has1) {
        reduce4_sh256(a1_t0);
        reduce4_sh256(a1_t1);
    }
    if (k4 == 0) {
        auto emit_tile = [&](int tile, uint32_t a0, uint32_t a1) {
            const int b64 = bx * 2 + tile;
            const int col = b64 * 64 + (tid >> 2);
            const float scale = reinterpret_cast<const float*>(sh_down_base + sh_d_sc_off)[col] * sh_d_scale;
            const uint32_t bias = reinterpret_cast<const uint32_t*>(sh_down_base + sh_d_su_off)[col] << 7;
            float* out0 = sh_out + size_t(tk_base) * size_t(n_embd);
            out0[col] = float(int32_t(a0 - bias - (sm.shs[0] << 3) + (512u << 10))) * (scale * sm.hsc[0]);
            if (has1) {
                out0[size_t(n_embd) + col] = float(int32_t(a1 - bias - (sm.shs[1] << 3) + (512u << 10))) * (scale * sm.hsc[1]);
            }
        };
        emit_tile(0, a0_t0, a1_t0);
        emit_tile(1, a0_t1, a1_t1);
    }
}

struct U3SplitShStreamPool {
    cudaStream_t st_sh[8]{};
    cudaEvent_t ev_fork[8]{};
    cudaEvent_t ev_join[8]{};
    bool init[8]{};
    bool ready(cudaStream_t main_st, cudaStream_t& out_st, cudaEvent_t& out_fork, cudaEvent_t& out_join) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) return false;
        if (!init[dev]) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(main_st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
                return false;
            }
            if (cudaStreamCreateWithFlags(&st_sh[dev], cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev_fork[dev], cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev_join[dev], cudaEventDisableTiming) == cudaSuccess) {
                init[dev] = true;
            } else {
                (void)cudaGetLastError();
                return false;
            }
        }
        out_st = st_sh[dev];
        out_fork = ev_fork[dev];
        out_join = ev_join[dev];
        return true;
    }
};

static inline U3SplitShStreamPool& u3_split_sh_pool() {
    static U3SplitShStreamPool pool;
    return pool;
}

template <int R>
static inline void imma_launch_u3_moe_dedup_rN(const void* const* d_slots_layer,
                                               const ImmaU4ExpertLayer& info,
                                               const ImmaCompactX& cx,
                                               const int32_t* ids_use,
                                               const ImmaU4InlineRoute* inline_route,
                                               bool do_inline_route,
                                               const ImmaU4SharedAppend* shared_append,
                                               bool append_sh,
                                               bool run_sh_gu,
                                               float* h_buf,
                                               float* d_buf,
                                               int n,
                                               int rr,
                                               float clamp_limit,
                                               const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
                                               const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
                                               float* sh_h, float sh_cl, float sh_gs, float sh_us,
                                               cudaStream_t st) {
    // Wave N3 (Bomb 1): Shared-First LPT 2-row slots (matches U4 SUBR2: B=4 -> y=34=17.0 waves, B=8 -> y=68=34.0 waves!).
    const int sh_slots = (n + 1) >> 1;
    const int y_gu = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn = append_sh ? (rr + sh_slots) : rr;
    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());
    }
    // Wave X37-C: Default 0 (fused shared in 4-Cluster U3 <R,true> V=46/44) after dual-S80 A/B proved
    // deterministic 128/128 0-ULP parity, 22xRouted -0.91 ms, and +10.6..+11.5 tok/s over mode=1.
    constexpr int split_sh_mode = 0;
    if (split_sh_mode == 2 && run_sh_gu && append_sh) {
        cudaStream_t st_sh = nullptr;
        cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
        if (u3_split_sh_pool().ready(st, st_sh, ev_fork, ev_join)) {
            // TRUE O-03 + O-20: Fork Shared GU+DOWN (<=48 VGPR) as concurrent no-edge Graph sibling
            // while Routed GU+DOWN (<R, false>, 64 VGPR = 4-CTA/MP!) runs at 2x hardware residency!
            (void)cudaEventRecord(ev_fork, st);
            (void)cudaStreamWaitEvent(st_sh, ev_fork, 0);
            imma_u4_shared_gu_only_r2_kernel<<<dim3(16, sh_slots), 256, 0, st_sh>>>(
                cx.x_u32, cx.x_scales, cx.x_sums, n,
                sh_g, uint32_t(sh_g_sc), uint32_t(sh_g_su),
                sh_u, uint32_t(sh_u_sc), uint32_t(sh_u_su),
                sh_h, sh_cl, sh_gs, sh_us);
            imma_u4_shared_down_only_r2_kernel<false><<<dim3(info.n_embd / 128, sh_slots), 256, 0, st_sh>>>(
                info.n_embd, n,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
            (void)cudaEventRecord(ev_join, st_sh);

            if (imma_musa_u3_gu_defer_load_enabled()) {
                imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, true><<<dim3(16, rr), 256, 0, st>>>(
                    d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            } else {
                imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false><<<dim3(16, rr), 256, 0, st>>>(
                    d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off,
                    n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }
            int dev_preq_s2 = 0;
            uint8_t* sb_s2 = (imma_musa_u3_down_prequant_enabled() && size_t(rr) * 528u <= (size_t(128) << 10) &&
                              cudaGetDevice(&dev_preq_s2) == cudaSuccess)
                ? imma_moe_h_preq_scratch(dev_preq_s2, st) : nullptr;
            if (sb_s2) {
                const size_t u32_b = imma_align16(size_t(rr) * 512u);
                const size_t sc_b = imma_align16(size_t(rr) * sizeof(float));
                auto* h_u32_preq = reinterpret_cast<uint32_t*>(sb_s2);
                auto* h_sc_preq = reinterpret_cast<float*>(sb_s2 + u32_b);
                auto* h_shs_preq = reinterpret_cast<uint32_t*>(sb_s2 + u32_b + sc_b);
                imma_u3_quant_h512_batch_kernel<<<unsigned(rr), 128, 0, st>>>(
                    h_buf, nullptr, rr, 0, h_u32_preq, h_sc_preq, h_shs_preq);
                imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, true>
                    <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        h_u32_preq, h_sc_preq, h_shs_preq);
            } else {
                imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false>
                    <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f);
            }
            (void)cudaStreamWaitEvent(st, ev_join, 0);
            return;
        }
    }
    const bool split_gu = (split_sh_mode == 1 || split_sh_mode == 2) && run_sh_gu;
    const bool split_dn = (split_sh_mode >= 1) && append_sh;
    const bool gu_defer = imma_musa_u3_gu_defer_load_enabled();
    if (split_gu) {
        if (gu_defer) {
            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, true><<<dim3(16, rr), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        } else {
            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false><<<dim3(16, rr), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
        imma_u4_shared_gu_only_r2_kernel<<<dim3(16, sh_slots), 256, 0, st>>>(
            cx.x_u32, cx.x_scales, cx.x_sums, n,
            sh_g, uint32_t(sh_g_sc), uint32_t(sh_g_su),
            sh_u, uint32_t(sh_u_sc), uint32_t(sh_u_su),
            sh_h, sh_cl, sh_gs, sh_us);
    } else if (run_sh_gu) {
        if (gu_defer) {
            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, true><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us);
        } else {
            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                sh_h, sh_cl, sh_gs, sh_us);
        }
    } else {
        if (gu_defer) {
            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        } else {
            imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, ids_use, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                info.gate_off, info.up_off, info.gu_scales_off,
                n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
        }
    }
    const int tot_h = append_sh ? (rr + n) : rr;
    int dev_preq = 0;
    uint8_t* h_preq_sb = (imma_musa_u3_down_prequant_enabled() && size_t(tot_h) * 528u <= (size_t(128) << 10) &&
                          cudaGetDevice(&dev_preq) == cudaSuccess)
        ? imma_moe_h_preq_scratch(dev_preq, st) : nullptr;
    uint32_t* h_u32_preq = nullptr;
    float* h_sc_preq = nullptr;
    uint32_t* h_shs_preq = nullptr;
    if (h_preq_sb) {
        const size_t u32_b = imma_align16(size_t(tot_h) * 512u);
        const size_t sc_b = imma_align16(size_t(tot_h) * sizeof(float));
        h_u32_preq = reinterpret_cast<uint32_t*>(h_preq_sb);
        h_sc_preq = reinterpret_cast<float*>(h_preq_sb + u32_b);
        h_shs_preq = reinterpret_cast<uint32_t*>(h_preq_sb + u32_b + sc_b);
        imma_u3_quant_h512_batch_kernel<<<unsigned(tot_h), 128, 0, st>>>(
            h_buf, append_sh ? shared_append->sh_h_buf : nullptr, rr, append_sh ? n : 0,
            h_u32_preq, h_sc_preq, h_shs_preq);
    }
    if (split_dn) {
        if (h_u32_preq) {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, true>
                <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    h_u32_preq, h_sc_preq, h_shs_preq);
            imma_u4_shared_down_only_r2_kernel<true><<<dim3(info.n_embd / 128, sh_slots), 256, 0, st>>>(
                info.n_embd, n,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                h_u32_preq, h_sc_preq, h_shs_preq, rr);
        } else {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false>
                <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f);
            imma_u4_shared_down_only_r2_kernel<false><<<dim3(info.n_embd / 128, sh_slots), 256, 0, st>>>(
                info.n_embd, n,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
        }
    } else if (append_sh) {
        if (h_u32_preq) {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true, true>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
                    h_u32_preq, h_sc_preq, h_shs_preq);
        } else {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    uint32_t(shared_append->w_down->scales_off), uint32_t(shared_append->w_down->wsums_off),
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
        }
    } else {
        if (h_u32_preq) {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false, true>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f,
                    h_u32_preq, h_sc_preq, h_shs_preq);
        } else {
            imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false>
                <<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
                    nullptr, 0, 0, nullptr, nullptr, 1.0f);
        }
    }
}

// Wave X41-C2: Fail-closed toggle for 4-Cluster kSubR=4 Routed-ONLY U3_g256 MoE R=16 + 1x IMMA Shared (default ON).
static inline bool imma_musa_u3_moe_r16_subr4_enabled() noexcept { return true; }

// Wave X41-C2: Dedicated R=16 U3_g256 SubR=4 Routed-ONLY + 1x-Weight-Read Native IMMA Shared launcher.
// Eliminates 2x hot-expert reread (kSubR=2 -> kSubR=4) AND 8x Shared Expert weight reread (246 MB/beat at B=16).
#if defined(__MUSA_BUILD__)
static inline bool imma_try_launch_u3_moe_dedup_subr4_r16(
    const void* const* d_slots_layer,
    const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx,
    const int32_t* ids_use,
    const ImmaU4InlineRoute* inline_route,
    bool do_inline_route,
    const ImmaU4SharedAppend* shared_append,
    bool append_sh,
    bool run_sh_gu,
    float* h_buf,
    float* d_buf,
    int n,
    int rr,
    float clamp_limit,
    const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
    const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
    float* sh_h, float sh_cl, float sh_gs, float sh_us,
    cudaStream_t st) {
    if (!imma_musa_u3_moe_r16_subr4_enabled()) return false;
    if (!imma_musa_u3_down_prequant_enabled()) return false;
    if (info.n_ff != 512 || (info.n_embd & 127) != 0 || info.n_embd <= 0) return false;
    if (n < 9 || n > 16 || rr != n * 8) return false;
    if (run_sh_gu || append_sh) {
        if (!run_sh_gu || !append_sh || !shared_append || !shared_append->w_down ||
            !shared_append->sh_out || !shared_append->sh_h_buf || !sh_g || !sh_u || !sh_h ||
            (reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) != 0u) {
            return false;
        }
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* h_preq_sb = imma_moe_h_preq_scratch(dev, st);
    if (!h_preq_sb) return false;

    const size_t rt_u32_b = imma_align16(size_t(rr) * 512u);
    const size_t rt_sc_b = imma_align16(size_t(rr) * sizeof(float));
    const size_t rt_shs_b = imma_align16(size_t(rr) * 2u * sizeof(uint32_t));
    const size_t rt_tot = rt_u32_b + rt_sc_b + rt_shs_b;

    const size_t sh_u32_b = append_sh ? imma_align16(size_t(n) * 512u) : 0u;
    const size_t sh_sc_b = append_sh ? imma_align16(size_t(n) * sizeof(float)) : 0u;
    const size_t sh_su_b = append_sh ? imma_align16(size_t(n) * sizeof(uint32_t)) : 0u;
    const size_t sh_tot = sh_u32_b + sh_sc_b + sh_su_b;
    if ((rt_tot + sh_tot) > (size_t(128) << 10)) return false;

    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts, imma_musa_moe_topk(), imma_musa_moe_prob_thresh());
    }

    if (run_sh_gu) {
        // 1x-weight-read native IMMA Shared GU (32 CTAs x 128T) eliminates 8x U3 Shared reread!
        imma_u4_shared_gate_up_swiglu_kernel<false, 2>
            <<<unsigned(info.n_ff >> 4), 128, 0, st>>>(
                reinterpret_cast<const uint4*>(sh_g),
                reinterpret_cast<const float*>(sh_g + sh_g_sc),
                reinterpret_cast<const uint32_t*>(sh_g + sh_g_su),
                reinterpret_cast<const uint4*>(sh_u),
                reinterpret_cast<const float*>(sh_u + sh_u_sc),
                reinterpret_cast<const uint32_t*>(sh_u + sh_u_su),
                cx.x_u32, cx.x_scales, cx.x_sums,
                sh_h, info.n_embd, info.n_ff, n,
                sh_cl, sh_gs, sh_us);
    }

    imma_u3_moe_decode_gu_sk2_dedup_subr4_r16_256_kernel
        <<<dim3(16, rr), 256, 0, st>>>(
            d_slots_layer, ids_use, cx.x_u32, cx.x_scales, h_buf,
            info.gate_off, info.up_off, uint32_t(info.gu_scales_off),
            n, rr, clamp_limit);

    auto* rt_u32 = reinterpret_cast<uint32_t*>(h_preq_sb);
    auto* rt_sc = reinterpret_cast<float*>(h_preq_sb + rt_u32_b);
    auto* rt_shs = reinterpret_cast<uint32_t*>(h_preq_sb + rt_u32_b + rt_sc_b);
    imma_u3_quant_h512_batch_kernel<<<unsigned(rr), 128, 0, st>>>(
        h_buf, nullptr, rr, 0, rt_u32, rt_sc, rt_shs);

    if (append_sh) {
        uint8_t* sh_sb = h_preq_sb + rt_tot;
        auto* sh_u32 = reinterpret_cast<uint32_t*>(sh_sb);
        auto* sh_sc = reinterpret_cast<float*>(sh_sb + sh_u32_b);
        auto* sh_su = reinterpret_cast<uint32_t*>(sh_sb + sh_u32_b + sh_sc_b);
        imma_u4_quant_h512_batch_kernel<<<unsigned(n), 128, 0, st>>>(
            shared_append->sh_h_buf, nullptr, n, 0, sh_u32, sh_sc, sh_su);

        const auto* sh_dn_base = static_cast<const uint8_t*>(shared_append->w_down->base);
        const auto* sh_dn_w = reinterpret_cast<const uint4*>(sh_dn_base);
        const auto* sh_dn_sc = reinterpret_cast<const float*>(sh_dn_base + shared_append->w_down->scales_off);
        const auto* sh_dn_su = reinterpret_cast<const uint32_t*>(sh_dn_base + shared_append->w_down->wsums_off);
        if (n == 16) {
            imma_u4_c64_souter_decode_n8_kernel<2, true>
                <<<unsigned(info.n_embd >> 4), 128, 0, st>>>(
                    sh_dn_w, sh_dn_sc, sh_dn_su,
                    sh_u32, sh_sc, sh_su,
                    shared_append->sh_out, info.n_ff, info.n_embd, n, shared_append->down_scale);
        } else {
            imma_u4_c64_souter_decode_n8_kernel<2, false>
                <<<unsigned(info.n_embd >> 4), 128, 0, st>>>(
                    sh_dn_w, sh_dn_sc, sh_dn_su,
                    sh_u32, sh_sc, sh_su,
                    shared_append->sh_out, info.n_ff, info.n_embd, n, shared_append->down_scale);
        }
    }

    imma_u3_moe_decode_down_fw256_dedup_subr4_r16_preq_kernel
        <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
            d_slots_layer, ids_use, d_buf,
            uint32_t(info.down_off), uint32_t(info.d_scales_off), info.n_embd, n, rr,
            rt_u32, rt_sc, rt_shs);
    return true;
}
#endif


// Wave I MoE Prefill U3_g256 (R=4 tokens per weight load -> 4x fewer DRAM reads & 4x less unpack ALU, 0 B LMEM!).
__global__ void __launch_bounds__(256, 3)
imma_u3_moe_prefill_gu_kernel(const void* const* __restrict__ d_slots_layer,
                              const int32_t* __restrict__ offsets,
                              const int32_t* __restrict__ sorted_tok,
                              const uint32_t* __restrict__ x_u32,
                              const float* __restrict__ x_scales,
                              float* __restrict__ hx_buf,
                              size_t gate_off, size_t up_off, size_t gu_meta_off,
                              float clamp_limit) {
    const int b32 = int(blockIdx.x); // 0..15
    const int e = int(blockIdx.y);
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[e]);
    if (!exp_base) return;

    const int tid = int(threadIdx.x);
    const int half = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 2;
    const int k4 = l128 & 3;
    const int gidx = half * 4 + k4;

    const uint8_t* g_ptr = exp_base + gate_off;
    const uint8_t* u_ptr = exp_base + up_off;
    const size_t woff = size_t(b32) * 12u * 128u + size_t(half * 6) * 128u + size_t(l128);
    const uint4* gp = reinterpret_cast<const uint4*>(g_ptr) + woff;
    const uint4* up = reinterpret_cast<const uint4*>(u_ptr) + woff;
    const size_t midx = size_t(b32) * 256u + size_t(tid);
    const uint32_t gm = reinterpret_cast<const uint32_t*>(g_ptr + gu_meta_off)[midx];
    const uint32_t um = reinterpret_cast<const uint32_t*>(u_ptr + gu_meta_off)[midx];
    const uint16_t gh = uint16_t(gm & 0xffffu);
    const uint16_t uh = uint16_t(um & 0xffffu);
    const float gsc = __half2float(*reinterpret_cast<const __half*>(&gh));
    const float usc = __half2float(*reinterpret_cast<const __half*>(&uh));
    const uint32_t gw8 = (gm >> 16) << 8;
    const uint32_t uw8 = (um >> 16) << 8;

    __shared__ uint32_t sx[4 * 512]; // 8 KiB
    __shared__ uint32_t sxs[4 * 8];
    __shared__ float s_xsc[4];
    __shared__ float sfg[4 * 32];
    __shared__ float sfu[4 * 32];

    for (int p0 = start; p0 < end; p0 += 4) {
        const int m = min(4, end - p0);
        for (int ri = 0; ri < m; ++ri) {
            const int tok = sorted_tok[p0 + ri];
            if (tid == 0) s_xsc[ri] = x_scales[tok];
            const uint32_t* x_row = x_u32 + size_t(tok) * 512u;
            const uint32_t v0 = x_row[tid * 2 + 0];
            const uint32_t v1 = x_row[tid * 2 + 1];
            sx[ri * 512 + tid * 2 + 0] = v0;
            sx[ri * 512 + tid * 2 + 1] = v1;
            uint32_t ls = __dp4a(v0, 0x01010101u, __dp4a(v1, 0x01010101u, 0u));
            ls += __shfl_xor_sync(0xffffffffu, ls, 16); ls += __shfl_xor_sync(0xffffffffu, ls, 8);
            ls += __shfl_xor_sync(0xffffffffu, ls, 4);  ls += __shfl_xor_sync(0xffffffffu, ls, 2);
            ls += __shfl_xor_sync(0xffffffffu, ls, 1);
            if ((tid & 31) == 0) sxs[ri * 8 + (tid >> 5)] = ls;
        }
        __syncthreads();

        uint32_t ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
        uint32_t au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            const size_t off = size_t(seg) * 3u * 128u;
            const int xoff = gidx * 64 + seg * 32;
            u3_stream128_u4_rN<4, 512>(gp + off, 128u, sx, xoff, m, ag0, ag1, ag2, ag3);
            u3_stream128_u4_rN<4, 512>(up + off, 128u, sx, xoff, m, au0, au1, au2, au3);
        }

        auto finish_one = [&](int ri, uint32_t ag, uint32_t au) {
            const uint32_t xs = sxs[ri * 8 + gidx];
            float fg = float(int32_t((ag << 1) - gw8 - xs * 7u + 256u * 896u)) * gsc;
            float fu = float(int32_t((au << 1) - uw8 - xs * 7u + 256u * 896u)) * usc;
            fg += __shfl_xor_sync(0xffffffffu, fg, 1); fg += __shfl_xor_sync(0xffffffffu, fg, 2);
            fu += __shfl_xor_sync(0xffffffffu, fu, 1); fu += __shfl_xor_sync(0xffffffffu, fu, 2);
            if (half == 1 && k4 == 0) { sfg[ri * 32 + r] = fg; sfu[ri * 32 + r] = fu; }
            return make_float2(fg, fu);
        };
        const float2 f0 = finish_one(0, ag0, au0);
        const float2 f1 = (1 < m) ? finish_one(1, ag1, au1) : make_float2(0.0f, 0.0f);
        const float2 f2 = (2 < m) ? finish_one(2, ag2, au2) : make_float2(0.0f, 0.0f);
        const float2 f3 = (3 < m) ? finish_one(3, ag3, au3) : make_float2(0.0f, 0.0f);
        __syncthreads();
        if (half == 0 && k4 == 0) {
            auto store_one = [&](int ri, float2 f) {
                const float xsc = s_xsc[ri];
                float gv = (f.x + sfg[ri * 32 + r]) * xsc;
                float uv = (f.y + sfu[ri * 32 + r]) * xsc;
                if (clamp_limit > 0.0f) { gv = fminf(gv, clamp_limit); uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit); }
                hx_buf[size_t(p0 + ri) * 512u + size_t(b32 * 32 + r)] = (gv / (1.0f + __expf(-gv))) * uv;
            };
            store_one(0, f0);
            if (1 < m) store_one(1, f1);
            if (2 < m) store_one(2, f2);
            if (3 < m) store_one(3, f3);
        }
        if (p0 + 4 < end) __syncthreads();
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u3_moe_prefill_down_kernel(const void* const* __restrict__ d_slots_layer,
                                const int32_t* __restrict__ offsets,
                                const int32_t* __restrict__ sorted_place,
                                const float* __restrict__ hx_buf,
                                float* __restrict__ dx_buf,
                                size_t down_off, size_t d_meta_off, int n_embd) {
    const int bx = int(blockIdx.x); // 0..7
    const int e = int(blockIdx.y);
    const int start = offsets[e];
    const int end = offsets[e + 1];
    if (start >= end) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[e]);
    if (!exp_base) return;

    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;
    const int b64 = bx * 4 + sub;

    const uint8_t* d_ptr = exp_base + down_off;
    const uint4* wp = reinterpret_cast<const uint4*>(d_ptr) + size_t(b64) * 6u * 128u + size_t(l128);
    const uint32_t m_w = reinterpret_cast<const uint32_t*>(d_ptr + d_meta_off)[size_t(b64) * 128u + size_t(l128)];
    const uint16_t hh = uint16_t(m_w & 0xffffu);
    const float wsc = __half2float(*reinterpret_cast<const __half*>(&hh));
    const uint32_t wsu8 = (m_w >> 16) << 8;

    __shared__ uint32_t sh[4 * 128]; // 2 KiB
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_sub4[4];
    __shared__ float s_hsc[4];
    __shared__ uint32_t s_shs[4 * 2];

    for (int p0 = start; p0 < end; p0 += 4) {
        const int m = min(4, end - p0);
        for (int ri = 0; ri < m; ++ri) {
            const float* h_row_ptr = hx_buf + size_t(p0 + ri) * 512u;
            float4 v0 = {0.0f, 0.0f, 0.0f, 0.0f};
            float am = 0.0f;
            if (tid < 128) {
                v0 = reinterpret_cast<const float4*>(h_row_ptr)[tid];
                am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            }
            const float row_amax = u4_block_max_512_shfl(am, s_wmax);
            const float hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            if (tid == 0) s_hsc[ri] = hsc;
            if (tid < 128) {
                uint32_t lsum = 0u;
                if (row_amax > 0.0f) sh[ri * 128 + tid] = u4_pack4_u8(v0, hinv, lsum);
                else { sh[ri * 128 + tid] = 0x80808080u; lsum = 4u * 128u; }
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
                if ((tid & 31) == 0) s_sub4[tid >> 5] = lsum;
            }
            __syncthreads();
            if (tid == 0) {
                s_shs[ri * 2 + 0] = s_sub4[0] + s_sub4[1];
                s_shs[ri * 2 + 1] = s_sub4[2] + s_sub4[3];
            }
            __syncthreads();
        }

        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            u3_stream128_u4_rN<4, 128>(wp + size_t(seg) * 3u * 128u, 128u, sh,
                                        k2 * 64 + seg * 32, m, a0, a1, a2, a3);
        }
        auto store_one = [&](int ri, uint32_t acc) {
            float f = float(int32_t((acc << 1) - wsu8 - s_shs[ri * 2 + k2] * 7u + 256u * 896u)) * wsc;
            f += __shfl_xor_sync(0xffffffffu, f, 1);
            if (k2 == 0) {
                dx_buf[size_t(sorted_place[p0 + ri]) * size_t(n_embd) + size_t(b64 * 64 + r)] = f * s_hsc[ri];
            }
        };
        store_one(0, a0);
        if (1 < m) store_one(1, a1);
        if (2 < m) store_one(2, a2);
        if (3 < m) store_one(3, a3);
        if (p0 + 4 < end) __syncthreads();
    }
}

