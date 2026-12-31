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

