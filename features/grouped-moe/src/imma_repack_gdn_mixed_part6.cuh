template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    static_assert(R == 2 || R == 4);
    __shared__ uint32_t sx[512];
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else {
        return;
    }
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_0shfl_r2(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        exec_c64_fw256_tile_2048_0shfl_r2(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
        uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
        const int row_base = int(blockIdx.y) * 4;
        const int rem_rows = min(4, rows - row_base);
        if (rem_rows <= 0) return;
        inline_quant_fp32_2048_0shfl_r4(x + size_t(row_base) * 2048u, rem_rows, sx,
                                        xsc0, xsu0, q_a0, q_b0,
                                        xsc1, xsu1, q_a1, q_b1,
                                        xsc2, xsu2, q_a2, q_b2,
                                        xsc3, xsu3, q_a3, q_b3);
        exec_c64_fw256_tile_2048_0shfl_r4(u4m, bm, scm, wsm, ym + size_t(row_base) * size_t(nom), nom, osm, blk, rem_rows, sx,
                                          xsc0, xsu0, q_a0, q_b0,
                                          xsc1, xsu1, q_a1, q_b1,
                                          xsc2, xsu2, q_a2, q_b2,
                                          xsc3, xsu3, q_a3, q_b3);
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed5_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                           const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
    static_assert(R == 2 || R == 4);
    __shared__ uint32_t sx[512];
    int blk = int(blockIdx.x);
    const void* bm = nullptr; size_t scm = 0u, wsm = 0u; float* ym = nullptr; int nom = 0; float osm = 0.0f; bool u4m = false;
    if (blk < nb0) {
        bm = b0; scm = sc0; wsm = ws0; ym = y0; nom = no0; osm = os0; u4m = u4_0;
    } else if ((blk -= nb0) < nb1) {
        bm = b1; scm = sc1; wsm = ws1; ym = y1; nom = no1; osm = os1; u4m = u4_1;
    } else if ((blk -= nb1) < nb2) {
        bm = b2; scm = sc2; wsm = ws2; ym = y2; nom = no2; osm = os2; u4m = u4_2;
    } else if ((blk -= nb2) < nb3) {
        bm = b3; scm = sc3; wsm = ws3; ym = y3; nom = no3; osm = os3; u4m = u4_3;
    } else if ((blk -= nb3) < nb4) {
        bm = b4; scm = sc4; wsm = ws4; ym = y4; nom = no4; osm = os4; u4m = u4_4;
    } else {
        return;
    }
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_0shfl_r2(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        exec_c64_fw256_tile_2048_0shfl_r2(u4m, bm, scm, wsm, ym, nom, osm, blk, rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
        uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
        const int row_base = int(blockIdx.y) * 4;
        const int rem_rows = min(4, rows - row_base);
        if (rem_rows <= 0) return;
        inline_quant_fp32_2048_0shfl_r4(x + size_t(row_base) * 2048u, rem_rows, sx,
                                        xsc0, xsu0, q_a0, q_b0,
                                        xsc1, xsu1, q_a1, q_b1,
                                        xsc2, xsu2, q_a2, q_b2,
                                        xsc3, xsu3, q_a3, q_b3);
        exec_c64_fw256_tile_2048_0shfl_r4(u4m, bm, scm, wsm, ym + size_t(row_base) * size_t(nom), nom, osm, blk, rem_rows, sx,
                                          xsc0, xsu0, q_a0, q_b0,
                                          xsc1, xsu1, q_a1, q_b1,
                                          xsc2, xsu2, q_a2, q_b2,
                                          xsc3, xsu3, q_a3, q_b3);
    }
}

template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_rN_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ xn_u32_out,
                                       float* __restrict__ xn_sc_out,
                                       uint32_t* __restrict__ xn_su_out,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert, int rows) {
    static_assert(R == 2 || R == 4);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    if (xn_u32_out) xn_u32_out += size_t(row_base) * 512u;
    if (xn_sc_out) xn_sc_out += row_base;
    if (xn_su_out) xn_su_out += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    rows = rem;

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    // Wave M5-A3a + M10-ROUTER-R4 + Wave X7-A: Unified sx[512] across both R==2 and R==4
    // (sf[R*8] <= 128 B fits inside sx[512] = 2,048 B -> 0 B SMEM growth, <= 2,676 B ELF << 3 KiB cliff!).
    __shared__ union {
        float sf[R * 8];
        uint32_t sx[512];
        unsigned int sr[R * 64];
    } sm;

    // Wave M2 (O-20b): Piggyback sh_gate onto CTA 0 so total grid is strictly 32 CTAs (1.00 full wave on 32-MP S80!).
    if (blk == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        const int r1 = (1 < rows) ? 1 : 0;
        const int r2 = (2 < rows) ? 2 : 0;
        const int r3 = (3 < rows) ? 3 : 0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float w0 = __uint_as_float((p.x & 0xffffu) << 16);
            const float w1 = __uint_as_float(p.x & 0xffff0000u);
            const float w2 = __uint_as_float((p.y & 0xffffu) << 16);
            const float w3 = __uint_as_float(p.y & 0xffff0000u);
            const float w4 = __uint_as_float((p.z & 0xffffu) << 16);
            const float w5 = __uint_as_float(p.z & 0xffff0000u);
            const float w6 = __uint_as_float((p.w & 0xffffu) << 16);
            const float w7 = __uint_as_float(p.w & 0xffff0000u);
            auto dot8 = [&](int r_idx) -> float {
                const float4 xa = x4[size_t(r_idx) * 512u + size_t(tid * 2)];
                const float4 xb = x4[size_t(r_idx) * 512u + size_t(tid * 2 + 1)];
                float acc = fmaf(w0, xa.x, 0.0f);
                acc = fmaf(w1, xa.y, acc); acc = fmaf(w2, xa.z, acc); acc = fmaf(w3, xa.w, acc);
                acc = fmaf(w4, xb.x, acc); acc = fmaf(w5, xb.y, acc); acc = fmaf(w6, xb.z, acc);
                return fmaf(w7, xb.w, acc);
            };
            a0 = dot8(0);
            a1 = dot8(r1);
            if constexpr (R == 4) { a2 = dot8(r2); a3 = dot8(r3); }
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            auto dot8 = [&](int r_idx) -> float {
                const float4 xa = x4[size_t(r_idx) * 512u + size_t(tid)];
                const float4 xb = x4[size_t(r_idx) * 512u + 256u + size_t(tid)];
                float acc = fmaf(wa.x, xa.x, 0.0f);
                acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
                acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
                return fmaf(wb.w, xb.w, acc);
            };
            a0 = dot8(0);
            a1 = dot8(r1);
            if constexpr (R == 4) { a2 = dot8(r2); a3 = dot8(r3); }
        }
        // Wave X7-A: 1-barrier combined sh_gate warp-reduction across all R rows (8/4 -> 2 barriers, 0-ULP bit-identical!).
        auto warp_sum_f = [](float v) -> float {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        const int lane = tid & 31;
        const int warp = tid >> 5;
        a0 = warp_sum_f(a0);
        a1 = warp_sum_f(a1);
        if constexpr (R == 4) {
            a2 = warp_sum_f(a2);
            a3 = warp_sum_f(a3);
        }
        if (lane == 0) {
            sm.sf[warp] = a0;
            sm.sf[8 + warp] = a1;
            if constexpr (R == 4) {
                sm.sf[16 + warp] = a2;
                sm.sf[24 + warp] = a3;
            }
        }
        __syncthreads();
        if (tid == 0) {
            auto tree8 = [&](int off) -> float {
                return ((sm.sf[off + 0] + sm.sf[off + 1]) + (sm.sf[off + 2] + sm.sf[off + 3]))
                     + ((sm.sf[off + 4] + sm.sf[off + 5]) + (sm.sf[off + 6] + sm.sf[off + 7]));
            };
            if (0 < rows) sg_out[0] = tree8(0);
            if (1 < rows) sg_out[1] = tree8(8);
            if constexpr (R == 4) {
                if (2 < rows) sg_out[2] = tree8(16);
                if (3 < rows) sg_out[3] = tree8(24);
            }
        }
        __syncthreads();
    }

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q0_hi = 0x80808080u, q_b0 = 0x80808080u;
    uint32_t q1_hi = 0x80808080u, q_b1 = 0x80808080u;
    uint32_t q_a2 = 0x80808080u, q_b2 = 0x80808080u;
    uint32_t q_a3 = 0x80808080u, q_b3 = 0x80808080u;
    if constexpr (R == 2) {
        inline_quant_fp32_2048_r2_half0(xn_f32, rows, sm.sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        inline_quant_fp32_2048_r4_qtr0(xn_f32, rows, sm.sx,
                                       xsc0, xsu0, q0_hi, q_b0,
                                       xsc1, xsu1, q1_hi, q_b1,
                                       xsc2, xsu2, q_a2, q_b2,
                                       xsc3, xsu3, q_a3, q_b3);
    }

    if (blk == 0 && xn_u32_out) {
        if constexpr (R == 2) {
            xn_u32_out[tid] = sm.sx[tid];
            xn_u32_out[256 + tid] = q0_hi;
            if (1 < rows) {
                xn_u32_out[512 + tid] = sm.sx[256 + tid];
                xn_u32_out[768 + tid] = q1_hi;
            }
        } else {
            auto store_row_qtr = [&](int ri, uint32_t qa, uint32_t qb) {
                uint32_t* dst = xn_u32_out + size_t(ri) * 512u;
                if (tid < 128) {
                    dst[tid] = sm.sx[ri * 128 + tid];
                    dst[256 + tid] = qa;
                } else {
                    dst[tid] = qa;
                    dst[256 + tid] = qb;
                }
            };
            store_row_qtr(0, q0_hi, q_b0);
            if (1 < rows) store_row_qtr(1, q1_hi, q_b1);
            if (2 < rows) store_row_qtr(2, q_a2, q_b2);
            if (3 < rows) store_row_qtr(3, q_a3, q_b3);
        }
        if (tid == 0) {
            xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0;
            if (1 < rows) { xn_sc_out[1] = xsc1; xn_su_out[1] = xsu1; }
            if constexpr (R == 4) {
                if (2 < rows) { xn_sc_out[2] = xsc2; xn_su_out[2] = xsu2; }
                if (3 < rows) { xn_sc_out[3] = xsc3; xn_su_out[3] = xsu3; }
            }
        }
    }

    // SK8 across 8 output rows/CTA: 32 lanes (8 rows x 4 k4) x 8 k_sub workers + 2-deep prefetch!
    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32)
            ? wp[size_t(kt + 8) * 256u]
            : make_uint4(0u, 0u, 0u, 0u);
        const int ko = ((R == 2) ? (kt & 15) : (kt & 7)) * 16 + k4;
        const uint32_t* xp0 = sm.sx + ko;
        acc0 = __dp4a(wv.x, xp0[0],  acc0); acc0 = __dp4a(wv.y, xp0[4],  acc0);
        acc0 = __dp4a(wv.z, xp0[8],  acc0); acc0 = __dp4a(wv.w, xp0[12], acc0);

        const uint32_t* xp1 = sm.sx + ((R == 2) ? 256 : 128) + ko;
        acc1 = __dp4a(wv.x, xp1[0],  acc1); acc1 = __dp4a(wv.y, xp1[4],  acc1);
        acc1 = __dp4a(wv.z, xp1[8],  acc1); acc1 = __dp4a(wv.w, xp1[12], acc1);

        if constexpr (R == 4) {
            const uint32_t* xp2 = sm.sx + 256 + ko;
            acc2 = __dp4a(wv.x, xp2[0],  acc2); acc2 = __dp4a(wv.y, xp2[4],  acc2);
            acc2 = __dp4a(wv.z, xp2[8],  acc2); acc2 = __dp4a(wv.w, xp2[12], acc2);

            const uint32_t* xp3 = sm.sx + 384 + ko;
            acc3 = __dp4a(wv.x, xp3[0],  acc3); acc3 = __dp4a(wv.y, xp3[4],  acc3);
            acc3 = __dp4a(wv.z, xp3[8],  acc3); acc3 = __dp4a(wv.w, xp3[12], acc3);
        }
        if constexpr (R == 2) {
            if (kt == k_sub + 8) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (1 < rows) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        } else {
            const int p = kt >> 3;
            if (p < 3) {
                __syncthreads();
                if (p == 0) {
                    if (tid >= 128) {
                        const int lt = tid - 128;
                        sm.sx[0 * 128 + lt] = q0_hi;
                        sm.sx[1 * 128 + lt] = q1_hi;
                        sm.sx[2 * 128 + lt] = q_a2;
                        sm.sx[3 * 128 + lt] = q_a3;
                    }
                } else if (p == 1) {
                    if (tid < 128) {
                        sm.sx[0 * 128 + tid] = q0_hi;
                        sm.sx[1 * 128 + tid] = q1_hi;
                        sm.sx[2 * 128 + tid] = q_a2;
                        sm.sx[3 * 128 + tid] = q_a3;
                    }
                } else {
                    if (tid >= 128) {
                        const int lt = tid - 128;
                        sm.sx[0 * 128 + lt] = q_b0;
                        sm.sx[1 * 128 + lt] = q_b1;
                        sm.sx[2 * 128 + lt] = q_b2;
                        sm.sx[3 * 128 + lt] = q_b3;
                    }
                }
                __syncthreads();
            }
        }
        wv = wv_nxt;
    }

    // Wave X3.5 (CF-06b): 32-CTA router_shgate_inline_rN is contention-free; 4-lane warp-shuffle saves 3 barriers.
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    // Convergent WAR barrier: all warps finish reading sm.sx before writing union-aliased sm.sr!
    __syncthreads();
    if (k4 == 0) {
        const int idx = k_sub * 8 + (lane32 >> 2);
        sm.sr[idx] = acc0;
        sm.sr[64 + idx] = acc1;
        if constexpr (R == 4) {
            sm.sr[128 + idx] = acc2;
            sm.sr[192 + idx] = acc3;
        }
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(n_expert);
            const uint32_t d0 = sm.sr[tid] + sm.sr[8 + tid] + sm.sr[16 + tid] + sm.sr[24 + tid]
                              + sm.sr[32 + tid] + sm.sr[40 + tid] + sm.sr[48 + tid] + sm.sr[56 + tid];
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t d1 = sm.sr[64 + tid] + sm.sr[72 + tid] + sm.sr[80 + tid] + sm.sr[88 + tid]
                                  + sm.sr[96 + tid] + sm.sr[104 + tid] + sm.sr[112 + tid] + sm.sr[120 + tid];
                rl_out[ldo + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
            if constexpr (R == 4) {
                if (2 < rows) {
                    const uint32_t d2 = sm.sr[128 + tid] + sm.sr[136 + tid] + sm.sr[144 + tid] + sm.sr[152 + tid]
                                      + sm.sr[160 + tid] + sm.sr[168 + tid] + sm.sr[176 + tid] + sm.sr[184 + tid];
                    rl_out[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(d2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
                }
                if (3 < rows) {
                    const uint32_t d3 = sm.sr[192 + tid] + sm.sr[200 + tid] + sm.sr[208 + tid] + sm.sr[216 + tid]
                                      + sm.sr[224 + tid] + sm.sr[232 + tid] + sm.sr[240 + tid] + sm.sr[248 + tid];
                    rl_out[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(d3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
                }
            }
        }
    }
}

// Wave X7-A (Layer 2): 4..5-barrier 1-Pass zero-swap 32-CTA Router + Distributed sh_gate & xn_u32_out!
//   - At 32 CTAs (1 CTA/MP on MTT S80), there is NO 3 KiB 4-Cluster cliff: 1-Pass full sx[R*512]
//     (4,192 B for R==2, 8,288 B for R==4) eliminates ALL 2-Pass/4-Pass K-loop swap barriers (0 in K-loop!).
//   - Sub-CTA parallel quantization (R==2: 2x128T register-resident; R==4: 4x64T 2-pass L1) quantizes all R rows
//     in strictly 2 __syncthreads() (vs 36 in legacy r4_qtr0!) with 0-ULP bit-identical scale/sum/codes.
//   - Distributed 0-ULP sh_gate: CTAs blk in [0..rows-1] each compute 1 row in parallel (1 barrier, bit-identical
//     to 256T imma_block_sum_f_256_shfl) while CTAs [rows..2*rows-1] each write 1 row of xn_u32_out -> 0 CTA0 straggler!
// Wave X31-C: 4-Cluster (raw SMEM 2048 B, 0-shfl/0-ballot/0-atomic) Pre-Quantized R<=4 Router + sh_gate.
// Consumes ImmaCompactX (x_u32/x_scales/x_sums) written by imma_quant_compact_u8; 4-pass streaming K-loop
// preserves the exact __dp4a accumulation order and epilogue dequantization of fast_rN (0-ULP bit-identical).
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_preq_r4_kernel(const uint4* __restrict__ w64,
                                     const float* __restrict__ w_scales,
                                     const uint32_t* __restrict__ w_sums,
                                     const void* __restrict__ w_shgate,
                                     const float* __restrict__ xn_f32,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ rl_out,
                                     float* __restrict__ sg_out,
                                     float router_scale, int n_expert, int rows) {
    const int row_base = int(blockIdx.y) * 4;
    const int rem = min(4, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    x_u32 += size_t(row_base) * 512u;
    x_scales += row_base;
    x_sums += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    rows = rem;

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;

    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        uint32_t sx[512];
        unsigned int sr[4][64];
    } sm;
    static_assert(sizeof(sm) <= 2048, "router_preq_r4 SMEM must stay within 2048 B");

    // Phase 0: Distributed 1-row 256T sh_gate on CTAs [0..rows-1] (0-shfl, exact fast_rN tree).
    if (blk < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(blk) * 2048u);
        float acc = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, 0.0f);
            acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            const float4 xa = x4[tid], xb = x4[256 + tid];
            acc = fmaf(wa.x, xa.x, 0.0f);
            acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
            acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
            acc = fmaf(wb.w, xb.w, acc);
        }
        const float tot = imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8);
        if (tid == 0) sg_out[blk] = tot;
    }
    __syncthreads();

    // Phase 1: 4-pass streaming U8 dot product (4x128 u32 per pass into union sm.sx[512]).
    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u
                           + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    const int q_row = tid >> 6;
    const int q_lt = tid & 63;
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        if (q_row < rows) {
            const uint32_t* src = x_u32 + size_t(q_row) * 512u + size_t(p) * 128u;
            sm.sx[q_row * 128 + q_lt] = src[q_lt];
            sm.sx[q_row * 128 + 64 + q_lt] = src[64 + q_lt];
        } else {
            sm.sx[q_row * 128 + q_lt] = 0x80808080u;
            sm.sx[q_row * 128 + 64 + q_lt] = 0x80808080u;
        }
        const uint4 wv_pref = wp[(size_t(p) * 8u + size_t(k_sub)) * 256u];
        __syncthreads();
        const uint32_t* xp0 = sm.sx + k_sub * 16 + k4;
        acc0 = __dp4a(wv_pref.x, xp0[0],   acc0); acc0 = __dp4a(wv_pref.y, xp0[4],   acc0);
        acc0 = __dp4a(wv_pref.z, xp0[8],   acc0); acc0 = __dp4a(wv_pref.w, xp0[12],  acc0);
        acc1 = __dp4a(wv_pref.x, xp0[128], acc1); acc1 = __dp4a(wv_pref.y, xp0[132], acc1);
        acc1 = __dp4a(wv_pref.z, xp0[136], acc1); acc1 = __dp4a(wv_pref.w, xp0[140], acc1);
        acc2 = __dp4a(wv_pref.x, xp0[256], acc2); acc2 = __dp4a(wv_pref.y, xp0[260], acc2);
        acc2 = __dp4a(wv_pref.z, xp0[264], acc2); acc2 = __dp4a(wv_pref.w, xp0[268], acc2);
        acc3 = __dp4a(wv_pref.x, xp0[384], acc3); acc3 = __dp4a(wv_pref.y, xp0[388], acc3);
        acc3 = __dp4a(wv_pref.z, xp0[392], acc3); acc3 = __dp4a(wv_pref.w, xp0[396], acc3);
        if (p + 1 < 4) {
            __syncthreads();
        }
    }
    __syncthreads(); // WAR: all K-loop reads of sm.sx complete before union reuse.

    // Phase 2: 0-shfl SMEM 4-lane reduction reusing union sm.sx[512] (2 rows per round).
    sm.sx[tid] = acc0;
    sm.sx[256 + tid] = acc1;
    __syncthreads();
    unsigned int r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
    if (k4 == 0) {
        r0 = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
        r1 = (sm.sx[256 + tid] + sm.sx[256 + tid + 1]) + (sm.sx[256 + tid + 2] + sm.sx[256 + tid + 3]);
    }
    __syncthreads();
    sm.sx[tid] = acc2;
    sm.sx[256 + tid] = acc3;
    __syncthreads();
    if (k4 == 0) {
        r2 = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
        r3 = (sm.sx[256 + tid] + sm.sx[256 + tid + 1]) + (sm.sx[256 + tid + 2] + sm.sx[256 + tid + 3]);
    }
    __syncthreads(); // WAR before writing union-aliased sm.sr.
    if (k4 == 0) {
        const int rslot = k_sub * 8 + (lane32 >> 2);
        sm.sr[0][rslot] = r0;
        sm.sr[1][rslot] = r1;
        sm.sr[2][rslot] = r2;
        sm.sr[3][rslot] = r3;
    }
    __syncthreads();

    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(n_expert);
            const uint32_t d0 = sm.sr[0][tid] + sm.sr[0][8 + tid] + sm.sr[0][16 + tid] + sm.sr[0][24 + tid]
                              + sm.sr[0][32 + tid] + sm.sr[0][40 + tid] + sm.sr[0][48 + tid] + sm.sr[0][56 + tid];
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + x_sums[0]) << 7) + 2048u * 16384u)) * (ws * x_scales[0]);
            if (1 < rows) {
                const uint32_t d1 = sm.sr[1][tid] + sm.sr[1][8 + tid] + sm.sr[1][16 + tid] + sm.sr[1][24 + tid]
                                  + sm.sr[1][32 + tid] + sm.sr[1][40 + tid] + sm.sr[1][48 + tid] + sm.sr[1][56 + tid];
                rl_out[ldo + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + x_sums[1]) << 7) + 2048u * 16384u)) * (ws * x_scales[1]);
            }
            if (2 < rows) {
                const uint32_t d2 = sm.sr[2][tid] + sm.sr[2][8 + tid] + sm.sr[2][16 + tid] + sm.sr[2][24 + tid]
                                  + sm.sr[2][32 + tid] + sm.sr[2][40 + tid] + sm.sr[2][48 + tid] + sm.sr[2][56 + tid];
                rl_out[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(d2 - ((wsu + x_sums[2]) << 7) + 2048u * 16384u)) * (ws * x_scales[2]);
            }
            if (3 < rows) {
                const uint32_t d3 = sm.sr[3][tid] + sm.sr[3][8 + tid] + sm.sr[3][16 + tid] + sm.sr[3][24 + tid]
                                  + sm.sr[3][32 + tid] + sm.sr[3][40 + tid] + sm.sr[3][48 + tid] + sm.sr[3][56 + tid];
                rl_out[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(d3 - ((wsu + x_sums[3]) << 7) + 2048u * 16384u)) * (ws * x_scales[3]);
            }
        }
    }
}

#if defined(__MUSA_BUILD__)
// Wave X148 (O-24): Single-pass 4-Cluster (16 CTAs x 128T, V<=38, <=1056 B SMEM, 0-shfl, .has_barrier=true, 0-ULP)
// native IMMA m16n8k16 Router + sh_gate for rows in [9..16] (eliminates 4x router weight re-reads!).
static inline bool imma_musa_router_r16_imma_enabled() noexcept {
    return false;
}

template <bool SHGATE_BF16, bool FIXED_FULL>
__global__ void __launch_bounds__(128, 4)
imma_u8_router_shgate_imma_r16_kernel(const uint4* __restrict__ w64,
                                      const float* __restrict__ w_scales,
                                      const uint32_t* __restrict__ w_sums,
                                      const void* __restrict__ w_shgate,
                                      const float* __restrict__ xn_f32,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ rl_out,
                                      float* __restrict__ sg_out,
                                      float router_scale, int n_expert, int rows) {
    const int sub_base = int(blockIdx.x); // 0..15 -> 16 experts/CTA = 256 experts!
    const int lane = int(threadIdx.x);
    __shared__ float s_sg[128];
    __shared__ float s_sg8[8];

    if (sub_base < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(sub_base) * 2048u);
        float acc = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4* p4 = reinterpret_cast<const uint4*>(w_shgate);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = lane * 2 + j;
                const uint4 p = p4[idx];
                const float4 xa = x4[idx * 2];
                const float4 xb = x4[idx * 2 + 1];
                acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, acc);
                acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
                acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
                acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
                acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
                acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
                acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
                acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
            }
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 wv = w4[j * 128 + lane];
                const float4 xv = x4[j * 128 + lane];
                acc = fmaf(wv.x, xv.x, acc);
                acc = fmaf(wv.y, xv.y, acc);
                acc = fmaf(wv.z, xv.z, acc);
                acc = fmaf(wv.w, xv.w, acc);
            }
        }
        s_sg[lane] = acc;
        __syncthreads();
        if (lane < 8) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) s += s_sg[lane * 16 + j];
            s_sg8[lane] = s;
        }
        __syncthreads();
        if (lane == 0) {
            sg_out[sub_base] = ((s_sg8[0] + s_sg8[1]) + (s_sg8[2] + s_sg8[3])) +
                               ((s_sg8[4] + s_sg8[5]) + (s_sg8[6] + s_sg8[7]));
        }
    } else {
        __syncthreads();
        __syncthreads();
    }

    constexpr int k64 = 32;
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w64 + (size_t(b64) * size_t(k64) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);
    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    int32_t acc0 = 0, acc1 = 0;
    uint4 wc = act_a ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        uint4 wn = (kt + 1 < k64 && act_a) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
#if defined(__MUSA_ARCH__)
        int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
        {
            uint4 bc = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (act_b && (FIXED_FULL || b_c8 < rows)) {
                const uint32_t* xp = x_u32 + size_t(b_c8) * 512u + size_t(kt) * 16u + size_t(b_k4);
                bc = make_uint4(xp[0], xp[4], xp[8], xp[12]);
            }
            int bx = int(bc.x), by = int(bc.y), bz = int(bc.z), bw = int(bc.w);
            __musa_imma_m16n8k16_mma(&acc0, &ax, &bx, &acc0, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc0, &ay, &by, &acc0, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc0, &az, &bz, &acc0, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc0, &aw, &bw, &acc0, 0, 0, 0, false, 0, 1);
        }
        {
            uint4 bc = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            const int xr = 8 + b_c8;
            if (act_b && (FIXED_FULL || xr < rows)) {
                const uint32_t* xp = x_u32 + size_t(xr) * 512u + size_t(kt) * 16u + size_t(b_k4);
                bc = make_uint4(xp[0], xp[4], xp[8], xp[12]);
            }
            int bx = int(bc.x), by = int(bc.y), bz = int(bc.z), bw = int(bc.w);
            __musa_imma_m16n8k16_mma(&acc1, &ax, &bx, &acc1, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc1, &ay, &by, &acc1, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc1, &az, &bz, &acc1, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc1, &aw, &bw, &acc1, 0, 0, 0, false, 0, 1);
        }
#else
        (void)act_b; (void)b_c8; (void)b_k4;
#endif
        wc = wn;
    }
    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int mr = sub_base * 16 + r16;
    if (mr < n_expert) {
        const float ws = w_scales[mr] * router_scale;
        const uint32_t wsu = w_sums[mr];
        constexpr uint32_t bias_c = 2048u * 16384u;
        const size_t ldo = size_t(n_expert);
        {
            const int nr = c8;
            const int nr_s = FIXED_FULL ? nr : ((nr < rows) ? nr : 0);
            const int32_t d = static_cast<int32_t>(uint32_t(acc0) - ((wsu + x_sums[nr_s]) << 7) + bias_c);
            if (FIXED_FULL || nr < rows) rl_out[size_t(nr) * ldo + size_t(mr)] = float(d) * (ws * x_scales[nr_s]);
        }
        {
            const int nr = 8 + c8;
            const int nr_s = FIXED_FULL ? nr : ((nr < rows) ? nr : 0);
            const int32_t d = static_cast<int32_t>(uint32_t(acc1) - ((wsu + x_sums[nr_s]) << 7) + bias_c);
            if (FIXED_FULL || nr < rows) rl_out[size_t(nr) * ldo + size_t(mr)] = float(d) * (ws * x_scales[nr_s]);
        }
    }
}
#endif

// Wave X69-B: 128-CTA Router+ShGate for rows==2 (2 experts/CTA, 100% of 128 MPs, <=2048 B SMEM, 0-shfl, 0-ULP).
// INLINE_QUANT=true: 1-launch inline quant (eliminates 2-CTA quant_compact_u8 micro-launch).
// INLINE_QUANT=false: 2-launch prequant (4x less SLC broadcast traffic, tests Anti-Broadcast Law).
template <bool SHGATE_BF16, bool INLINE_QUANT>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_128cta_r2_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ x_u32,
                                       float* __restrict__ x_scales,
                                       uint32_t* __restrict__ x_sums,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert, int rows) {
    const int blk = int(blockIdx.x); // 0..127 (2 experts per CTA)
    const int tid = int(threadIdx.x);
    const int lane8 = tid & 7;       // 2 experts x 4 k4
    const int k32 = tid >> 3;        // 0..31 (32 x 64B = 2048B)
    const int k4 = tid & 3;

    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        struct { uint32_t s256[256]; uint32_t sw8[8]; } su;
        uint32_t sx[512];
    } sm;
    static_assert(sizeof(sm) <= 2048, "router_128cta_r2 SMEM must stay <= 2048 B");

    // Phase 0: Prefetch single uint4 router weight tile per thread (100% of 2048 K covered in 1 load!).
    const int b64 = blk >> 5;
    const int sub16 = (blk >> 3) & 3;
    const int sub2 = blk & 7;
    const uint4 wv = w64[((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u
                        + size_t(sub2) * 8u + size_t(lane8)) + size_t(k32) * 256u];

    // Distributed sh_gate on blk < rows (0-shfl, exact fast_rN tree).
    if (blk < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(blk) * 2048u);
        float acc = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, 0.0f);
            acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            const float4 xa = x4[tid], xb = x4[256 + tid];
            acc = fmaf(wa.x, xa.x, 0.0f);
            acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
            acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
            acc = fmaf(wb.w, xb.w, acc);
        }
        const float tot = imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8);
        if (tid == 0) sg_out[blk] = tot;
    }
    __syncthreads();

    uint32_t u0_lo = 0x80808080u, u0_hi = 0x80808080u;
    uint32_t u1_lo = 0x80808080u, u1_hi = 0x80808080u;
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;

    if constexpr (INLINE_QUANT) {
        auto quant_row = [&](int r, uint32_t& u_lo, uint32_t& u_hi, float& xsc_o, uint32_t& xsu_o) {
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(r) * 2048u);
            const float4 f0 = x4[tid];
            const float4 f1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            const float amax = imma_block_max_256_smem(am, sm.sg.s256, sm.sg.sw8);
            __syncthreads();
            xsc_o = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            uint32_t lsum = 0u;
            if (amax > 0.0f) {
                u_lo = pack4_u8_from_f4(f0, qinv, lsum);
                u_hi = pack4_u8_from_f4(f1, qinv, lsum);
            } else {
                u_lo = 0x80808080u;
                u_hi = 0x80808080u;
                lsum = 8u * 128u;
            }
            xsu_o = imma_block_sum_u_256_smem(lsum, sm.su.s256, sm.su.sw8);
            __syncthreads();
            if (blk == 0 && x_u32) {
                x_u32[size_t(r) * 512u + size_t(tid)] = u_lo;
                x_u32[size_t(r) * 512u + 256u + size_t(tid)] = u_hi;
                if (tid == 0) {
                    x_scales[r] = xsc_o;
                    x_sums[r] = xsu_o;
                }
            }
        };
        quant_row(0, u0_lo, u0_hi, xsc0, xsu0);
        if (1 < rows) quant_row(1, u1_lo, u1_hi, xsc1, xsu1);
    } else {
        u0_lo = x_u32[tid];
        u0_hi = x_u32[256 + tid];
        xsc0 = x_scales[0];
        xsu0 = x_sums[0];
        if (1 < rows) {
            u1_lo = x_u32[512 + tid];
            u1_hi = x_u32[768 + tid];
            xsc1 = x_scales[1];
            xsu1 = x_sums[1];
        }
    }

    unsigned int acc0 = 0u, acc1 = 0u;
    // Pass 0: K-bytes [0..1023] (k32 < 16)
    sm.sx[tid] = u0_lo;
    sm.sx[256 + tid] = u1_lo;
    __syncthreads();
    if (k32 < 16) {
        const uint32_t* xp0 = sm.sx + k32 * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    // Pass 1: K-bytes [1024..2047] (k32 >= 16)
    sm.sx[tid] = u0_hi;
    sm.sx[256 + tid] = u1_hi;
    __syncthreads();
    if (k32 >= 16) {
        const uint32_t* xp0 = sm.sx + (k32 - 16) * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    // Phase 3: 0-shfl SMEM reduction (128 threads/expert x 2 experts x 2 rows).
    const int e_local = lane8 >> 2;     // 0 or 1
    const int e_slot = k32 * 4 + k4;    // 0..127
    sm.sx[e_local * 128 + e_slot] = acc0;
    sm.sx[256 + e_local * 128 + e_slot] = acc1;
    __syncthreads();
    if (tid < 64) {
        const int base = tid * 4;
        sm.sx[base] = (sm.sx[base] + sm.sx[base + 1]) + (sm.sx[base + 2] + sm.sx[base + 3]);
        sm.sx[256 + base] = (sm.sx[256 + base] + sm.sx[256 + base + 1]) + (sm.sx[256 + base + 2] + sm.sx[256 + base + 3]);
    }
    __syncthreads();
    if (tid < 2) {
        const int mr = blk * 2 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            uint32_t d0 = 0u, d1 = 0u;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                d0 += sm.sx[tid * 128 + i * 4];
                d1 += sm.sx[256 + tid * 128 + i * 4];
            }
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                rl_out[size_t(n_expert) + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
        }
    }
}

// Wave X94 (Campaign 2A-PMAX): Standalone O-24 clone of imma_u8_router_shgate_128cta_r2_kernel
// consuming 16-way x_part_sums[rows][16] in epilogue (0-ULP, 0 extra main-loop VGPR). Also backfills
// x_sums[0..rows-1] on blk==0 && tid==0 so downstream MoE routed_gu reusing qcx.x_sums stays 0-ULP.
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_128cta_pxsum_r2_kernel(const uint4* __restrict__ w64,
                                             const float* __restrict__ w_scales,
                                             const uint32_t* __restrict__ w_sums,
                                             const void* __restrict__ w_shgate,
                                             const float* __restrict__ xn_f32,
                                             const uint32_t* __restrict__ x_u32,
                                             const float* __restrict__ x_scales,
                                             uint32_t* __restrict__ x_sums,
                                             const uint32_t* __restrict__ x_part_sums,
                                             float* __restrict__ rl_out,
                                             float* __restrict__ sg_out,
                                             float router_scale, int n_expert, int rows) {
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane8 = tid & 7;
    const int k32 = tid >> 3;
    const int k4 = tid & 3;

    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        uint32_t xbuf[512];
    } sm;
    static_assert(sizeof(sm) <= 2048, "router_128cta_pxsum_r2 SMEM must stay <= 2048 B");

    const int b64 = blk >> 5;
    const int sub16 = (blk >> 3) & 3;
    const int sub2 = blk & 7;
    const uint4 wv = w64[((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u
                        + size_t(sub2) * 8u + size_t(lane8)) + size_t(k32) * 256u];

    if (blk < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(blk) * 2048u);
        float acc = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, 0.0f);
            acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            const float4 xa = x4[tid], xb = x4[256 + tid];
            acc = fmaf(wa.x, xa.x, 0.0f);
            acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
            acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
            acc = fmaf(wb.w, xb.w, acc);
        }
        const float tot = imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8);
        if (tid == 0) sg_out[blk] = tot;
    }
    __syncthreads();

    const uint32_t u0_lo = x_u32[tid];
    const uint32_t u0_hi = x_u32[256 + tid];
    const float xsc0 = x_scales[0];
    uint32_t u1_lo = 0x80808080u, u1_hi = 0x80808080u;
    float xsc1 = 0.0f;
    if (1 < rows) {
        u1_lo = x_u32[512 + tid];
        u1_hi = x_u32[768 + tid];
        xsc1 = x_scales[1];
    }

    unsigned int acc0 = 0u, acc1 = 0u;
    sm.xbuf[tid] = u0_lo;
    sm.xbuf[256 + tid] = u1_lo;
    __syncthreads();
    if (k32 < 16) {
        const uint32_t* xp0 = sm.xbuf + k32 * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    sm.xbuf[tid] = u0_hi;
    sm.xbuf[256 + tid] = u1_hi;
    __syncthreads();
    if (k32 >= 16) {
        const uint32_t* xp0 = sm.xbuf + (k32 - 16) * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    const int e_local = lane8 >> 2;
    const int e_slot = k32 * 4 + k4;
    sm.xbuf[e_local * 128 + e_slot] = acc0;
    sm.xbuf[256 + e_local * 128 + e_slot] = acc1;
    __syncthreads();
    if (tid < 64) {
        const int base = tid * 4;
        sm.xbuf[base] = (sm.xbuf[base] + sm.xbuf[base + 1]) + (sm.xbuf[base + 2] + sm.xbuf[base + 3]);
        sm.xbuf[256 + base] = (sm.xbuf[256 + base] + sm.xbuf[256 + base + 1]) + (sm.xbuf[256 + base + 2] + sm.xbuf[256 + base + 3]);
    }
    __syncthreads();
    if (tid < 2) {
        uint32_t xsu0 = 0u, xsu1 = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) xsu0 += x_part_sums[i];
        if (1 < rows) {
#pragma unroll
            for (int i = 0; i < 16; ++i) xsu1 += x_part_sums[16 + i];
        }
        if (blk == 0 && tid == 0 && x_sums) {
            x_sums[0] = xsu0;
            if (1 < rows) x_sums[1] = xsu1;
        }
        const int mr = blk * 2 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            uint32_t d0 = 0u, d1 = 0u;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                d0 += sm.xbuf[tid * 128 + i * 4];
                d1 += sm.xbuf[256 + tid * 128 + i * 4];
            }
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                rl_out[size_t(n_expert) + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
        }
    }
}

// Campaign 3: Standalone O-24 R=3/4 128-CTA Router+ShGate (prequant, grid=(128, 2) x 256T).
// blockIdx.y selects row-pair [2*y, 2*y+1] -> preserves <=2,048 B SMEM and ~36V, 0-atomic, priv=0, 0-ULP.
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_128cta_r34_kernel(const uint4* __restrict__ w64,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ w_sums,
                                        const void* __restrict__ w_shgate,
                                        const float* __restrict__ xn_f32,
                                        const uint32_t* __restrict__ x_u32,
                                        const float* __restrict__ x_scales,
                                        const uint32_t* __restrict__ x_sums,
                                        float* __restrict__ rl_out,
                                        float* __restrict__ sg_out,
                                        float router_scale, int n_expert, int rows) {
    const int blk = int(blockIdx.x); // 0..127 (2 experts per CTA)
    const int r_base = int(blockIdx.y) * 2;
    if (r_base >= rows) return;
    const bool has_r1 = (r_base + 1) < rows;
    const int tid = int(threadIdx.x);
    const int lane8 = tid & 7;
    const int k32 = tid >> 3;
    const int k4 = tid & 3;

    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        uint32_t xbuf[512];
    } sm;
    static_assert(sizeof(sm) <= 2048, "router_128cta_r34 SMEM must stay <= 2048 B");

    const int b64 = blk >> 5;
    const int sub16 = (blk >> 3) & 3;
    const int sub2 = blk & 7;
    const uint4 wv = w64[((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u
                        + size_t(sub2) * 8u + size_t(lane8)) + size_t(k32) * 256u];

    // Distributed sh_gate: each (blockIdx.y, blk<2) owns row r_base + blk (zero contention).
    if (blk < 2 && (r_base + blk) < rows) {
        const int r_sg = r_base + blk;
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(r_sg) * 2048u);
        float acc = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, 0.0f);
            acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            const float4 xa = x4[tid], xb = x4[256 + tid];
            acc = fmaf(wa.x, xa.x, 0.0f);
            acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
            acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
            acc = fmaf(wb.w, xb.w, acc);
        }
        const float tot = imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8);
        if (tid == 0) sg_out[r_sg] = tot;
    }
    __syncthreads();

    const uint32_t u0_lo = x_u32[size_t(r_base) * 512u + size_t(tid)];
    const uint32_t u0_hi = x_u32[size_t(r_base) * 512u + 256u + size_t(tid)];
    const float xsc0 = x_scales[r_base];
    const uint32_t xsu0 = x_sums[r_base];
    uint32_t u1_lo = 0x80808080u, u1_hi = 0x80808080u;
    float xsc1 = 0.0f;
    uint32_t xsu1 = 0u;
    if (has_r1) {
        u1_lo = x_u32[size_t(r_base + 1) * 512u + size_t(tid)];
        u1_hi = x_u32[size_t(r_base + 1) * 512u + 256u + size_t(tid)];
        xsc1 = x_scales[r_base + 1];
        xsu1 = x_sums[r_base + 1];
    }

    unsigned int acc0 = 0u, acc1 = 0u;
    sm.xbuf[tid] = u0_lo;
    sm.xbuf[256 + tid] = u1_lo;
    __syncthreads();
    if (k32 < 16) {
        const uint32_t* xp0 = sm.xbuf + k32 * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    sm.xbuf[tid] = u0_hi;
    sm.xbuf[256 + tid] = u1_hi;
    __syncthreads();
    if (k32 >= 16) {
        const uint32_t* xp0 = sm.xbuf + (k32 - 16) * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    const int e_local = lane8 >> 2;
    const int e_slot = k32 * 4 + k4;
    sm.xbuf[e_local * 128 + e_slot] = acc0;
    sm.xbuf[256 + e_local * 128 + e_slot] = acc1;
    __syncthreads();
    if (tid < 64) {
        const int base = tid * 4;
        sm.xbuf[base] = (sm.xbuf[base] + sm.xbuf[base + 1]) + (sm.xbuf[base + 2] + sm.xbuf[base + 3]);
        sm.xbuf[256 + base] = (sm.xbuf[256 + base] + sm.xbuf[256 + base + 1]) + (sm.xbuf[256 + base + 2] + sm.xbuf[256 + base + 3]);
    }
    __syncthreads();
    if (tid < 2) {
        const int mr = blk * 2 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            uint32_t d0 = 0u, d1 = 0u;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                d0 += sm.xbuf[tid * 128 + i * 4];
                d1 += sm.xbuf[256 + tid * 128 + i * 4];
            }
            rl_out[size_t(r_base) * size_t(n_expert) + size_t(mr)] =
                float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (has_r1) {
                rl_out[size_t(r_base + 1) * size_t(n_expert) + size_t(mr)] =
                    float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
        }
    }
}

// Wave X94 (Campaign 2A-PMAX): Standalone O-24 clone of imma_u8_router_shgate_128cta_r2_kernel
// Removes the leading `__syncthreads()` where 126/128 CTAs stalled waiting for blk<rows sh_gate reduction!
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_128cta_r2_v2_kernel(const uint4* __restrict__ w64,
                                          const float* __restrict__ w_scales,
                                          const uint32_t* __restrict__ w_sums,
                                          const void* __restrict__ w_shgate,
                                          const float* __restrict__ xn_f32,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          const uint32_t* __restrict__ x_sums,
                                          float* __restrict__ rl_out,
                                          float* __restrict__ sg_out,
                                          float router_scale, int n_expert, int rows) {
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane8 = tid & 7;
    const int k32 = tid >> 3;
    const int k4 = tid & 3;

    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        uint32_t sx[512];
    } sm;
    static_assert(sizeof(sm) <= 2048, "router_128cta_r2_v2 SMEM must stay <= 2048 B");

    const int b64 = blk >> 5;
    const int sub16 = (blk >> 3) & 3;
    const int sub2 = blk & 7;
    const uint4 wv = w64[((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u
                        + size_t(sub2) * 8u + size_t(lane8)) + size_t(k32) * 256u];

    const uint32_t u0_lo = x_u32[tid];
    const uint32_t u0_hi = x_u32[256 + tid];
    const float xsc0 = x_scales[0];
    const uint32_t xsu0 = x_sums[0];
    uint32_t u1_lo = 0x80808080u, u1_hi = 0x80808080u;
    float xsc1 = 0.0f;
    uint32_t xsu1 = 0u;
    if (1 < rows) {
        u1_lo = x_u32[512 + tid];
        u1_hi = x_u32[768 + tid];
        xsc1 = x_scales[1];
        xsu1 = x_sums[1];
    }

    unsigned int acc0 = 0u, acc1 = 0u;
    sm.sx[tid] = u0_lo;
    sm.sx[256 + tid] = u1_lo;
    __syncthreads();
    if (k32 < 16) {
        const uint32_t* xp0 = sm.sx + k32 * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    sm.sx[tid] = u0_hi;
    sm.sx[256 + tid] = u1_hi;
    __syncthreads();
    if (k32 >= 16) {
        const uint32_t* xp0 = sm.sx + (k32 - 16) * 16 + k4;
        acc0 = __dp4a(wv.x, xp0[0],   acc0); acc0 = __dp4a(wv.y, xp0[4],   acc0);
        acc0 = __dp4a(wv.z, xp0[8],   acc0); acc0 = __dp4a(wv.w, xp0[12],  acc0);
        acc1 = __dp4a(wv.x, xp0[256], acc1); acc1 = __dp4a(wv.y, xp0[260], acc1);
        acc1 = __dp4a(wv.z, xp0[264], acc1); acc1 = __dp4a(wv.w, xp0[268], acc1);
    }
    __syncthreads();

    const int e_local = lane8 >> 2;
    const int e_slot = k32 * 4 + k4;
    sm.sx[e_local * 128 + e_slot] = acc0;
    sm.sx[256 + e_local * 128 + e_slot] = acc1;
    __syncthreads();
    if (tid < 64) {
        const int base = tid * 4;
        sm.sx[base] = (sm.sx[base] + sm.sx[base + 1]) + (sm.sx[base + 2] + sm.sx[base + 3]);
        sm.sx[256 + base] = (sm.sx[256 + base] + sm.sx[256 + base + 1]) + (sm.sx[256 + base + 2] + sm.sx[256 + base + 3]);
    }
    __syncthreads();
    if (tid < 2) {
        const int mr = blk * 2 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            uint32_t d0 = 0u, d1 = 0u;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                d0 += sm.sx[tid * 128 + i * 4];
                d1 += sm.sx[256 + tid * 128 + i * 4];
            }
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                rl_out[size_t(n_expert) + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
        }
    }

    // Deferred sh_gate: 126/128 CTAs return immediately with ZERO barrier stall!
    if (blk >= rows) return;
    __syncthreads();
    const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(blk) * 2048u);
    float acc = 0.0f;
    if constexpr (SHGATE_BF16) {
        const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
        const float4 xa = x4[tid * 2];
        const float4 xb = x4[tid * 2 + 1];
        acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, 0.0f);
        acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
        acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
        acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
        acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
        acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
        acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
        acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
    } else {
        const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
        const float4 wa = w4[tid], wb = w4[256 + tid];
        const float4 xa = x4[tid], xb = x4[256 + tid];
        acc = fmaf(wa.x, xa.x, 0.0f);
        acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
        acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
        acc = fmaf(wb.w, xb.w, acc);
    }
    const float tot = imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8);
    if (tid == 0) sg_out[blk] = tot;
}

#if defined(__HIP_DEVICE_COMPILE__)
// Bit-exact IEEE-754 sortable u32 helpers matching grouped.hip::musa_route_top8_kernel (canonicalizes -0.0f -> +0.0f).
__device__ __forceinline__ uint32_t imma_route_float_to_sortable_u32(float f) {
    const uint32_t u = __float_as_uint(f + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float imma_route_sortable_u32_to_float(uint32_t s) {
    const uint32_t u = (s & 0x80000000u) ? (s & 0x7fffffffu) : ~s;
    return __uint_as_float(u);
}
#endif

// Parity / TP-world expert ownership filter: parity_rank < 0 -> all experts;
// 0..15 -> 2-way (eid & 1) == parity_rank; >= 16 -> world = (parity_rank >> 4),
// rem = (parity_rank & 15), (eid % world) == rem (e.g. TP3 uses 48, 49, 50).
__device__ __host__ __forceinline__ bool imma_expert_owned_by_rank(int eid, int parity_rank) {
    if (parity_rank < 0) return true;
    if (parity_rank >= 16) return (eid % (parity_rank >> 4)) == (parity_rank & 15);
    return (eid & 1) == parity_rank;
}

// Wave X7-A + Wave R11-B: 1-Pass zero-swap 32-CTA Router (R in {2, 4, 8}) + Distributed sh_gate & xn_u32_out +
// optional HIP Last-CTA 8-Wave32 Top-8 Softmax & Post-Softmax Parity Filter!
//   - R==2 (4.2 KiB LDS): 2x128T register-resident quant (2 barriers).
//   - R==4 (8.3 KiB LDS): 4x64T L1 quant (2 barriers).
//   - R==8 (16.5 KiB LDS): 8x32T per-Wave32 1-barrier quant (0 cross-warp max/sum barriers!), halves router weight reads.
//   - Optional Phase 4 (HIP): __syncthreads() + __threadfence() + atomicAdd(&d_done_cnt[blockIdx.y], 1u);
//     Last-CTA resets d_done_cnt[blockIdx.y] = 0u (100% HIP Graph Replayable!) and runs 8 parallel Wave32 Top-8
//     via volatile L2 reads of rl_out + exact smaller-id tie-break + global Top-8 softmax + post-softmax parity filter.
