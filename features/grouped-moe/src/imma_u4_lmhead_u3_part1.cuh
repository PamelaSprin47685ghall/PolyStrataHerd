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
