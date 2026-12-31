// ============================================================================
// 3. Wave F: Direct-Reg Contig64 U4 Dense Decode (hits 366.0 GB/s = 98.2% S80 peak!),
//    1-Launch Fused U4 Shared Expert Gate+Up+SwiGLU (25 us vs 192 us = 7.7x!),
//    & U4 Dense Prefill (8 KiB SMEM 128x128 unpacked sA/sB, ~23.1 TOPS!)
// ============================================================================

#if defined(__MUSA_BUILD__)
template <int M_SUBS, bool USE_SMEM, int N8>
__global__ void __launch_bounds__(128)
imma_u4_c64_direct_decode_kernel(const uint4* __restrict__ w_u4,
                                 const float* __restrict__ w_scales,
                                 const uint32_t* __restrict__ w_sums,
                                 const uint32_t* __restrict__ x_u32,
                                 const float* __restrict__ x_scales,
                                 const uint32_t* __restrict__ x_sums,
                                 float* __restrict__ y,
                                 int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(M_SUBS == 1 || M_SUBS == 2 || M_SUBS == 4);
    static_assert(N8 >= 1 && N8 <= 4);

    const int lane = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;

    const int sub_base = int(blockIdx.x) * M_SUBS;
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);

    __shared__ uint32_t sx[USE_SMEM ? 1024 : 1];
    if constexpr (USE_SMEM) {
        for (int i = lane; i < k_u32; i += 128) sx[i] = x_u32[i];
        __syncthreads();
    }

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    int32_t acc[M_SUBS][N8];
#pragma unroll
    for (int s = 0; s < M_SUBS; ++s)
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) acc[s][nb] = 0;

    auto load_b = [&](int kt, uint4 out_b0[N8], uint4 out_b1[N8]) {
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            out_b0[nb] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            out_b1[nb] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        }
        if constexpr (USE_SMEM) {
            if (lane < 4) {
                const int ko = kt * 32 + b_k4;
                out_b0[0] = make_uint4(sx[ko + 0], sx[ko + 4], sx[ko + 8], sx[ko + 12]);
                out_b1[0] = make_uint4(sx[ko + 16], sx[ko + 20], sx[ko + 24], sx[ko + 28]);
            }
        } else if (act_b) {
#pragma unroll
            for (int nb = 0; nb < N8; ++nb) {
                const int xr = nb * 8 + b_c8;
                if (xr < rows) {
                    const uint32_t* xp = x_u32 + size_t(xr) * size_t(k_u32) + size_t(kt) * 32u + size_t(b_k4);
                    out_b0[nb] = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                    out_b1[nb] = make_uint4(xp[16], xp[20], xp[24], xp[28]);
                }
            }
        }
    };

    // Only the first 64 lanes supply weights. All 128 lanes issue IMMA.
    uint4 wc[M_SUBS]{};
    uint4 b0[N8], b1[N8];
    if (act_a) {
#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) wc[s] = wp[size_t(s) * 64u];
    }
    load_b(0, b0, b1);

    for (int kt = 0; kt < k128; ++kt) {
        uint4 wn[M_SUBS]{};
        uint4 nb0[N8]{}, nb1[N8]{};
        if (kt + 1 < k128) {
            const uint4* nwp = wp + size_t(kt + 1) * 256u;
            if (act_a) {
#pragma unroll
                for (int s = 0; s < M_SUBS; ++s) wn[s] = nwp[size_t(s) * 64u];
            }
            load_b(kt + 1, nb0, nb1);
        }

#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) {
            const uint4 w = wc[s];
            const uint32_t w0e = w.x & 0x0F0F0F0Fu, w0o = (w.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t w1e = w.y & 0x0F0F0F0Fu, w1o = (w.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t w2e = w.z & 0x0F0F0F0Fu, w2o = (w.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t w3e = w.w & 0x0F0F0F0Fu, w3o = (w.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int nb = 0; nb < N8; ++nb) {
                imma_u8_m16n8k16(w0e, b0[nb].x, acc[s][nb]); imma_u8_m16n8k16(w0o, b0[nb].y, acc[s][nb]);
                imma_u8_m16n8k16(w1e, b0[nb].z, acc[s][nb]); imma_u8_m16n8k16(w1o, b0[nb].w, acc[s][nb]);
                imma_u8_m16n8k16(w2e, b1[nb].x, acc[s][nb]); imma_u8_m16n8k16(w2o, b1[nb].y, acc[s][nb]);
                imma_u8_m16n8k16(w3e, b1[nb].z, acc[s][nb]); imma_u8_m16n8k16(w3o, b1[nb].w, acc[s][nb]);
            }
        }

#pragma unroll
        for (int s = 0; s < M_SUBS; ++s) wc[s] = wn[s];
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) { b0[nb] = nb0[nb]; b1[nb] = nb1[nb]; }
    }

    const int r16 = lane >> 3;
    const int col8 = lane & 7;
    const uint32_t bias_k = uint32_t(n_in) << 10;

#pragma unroll
    for (int s = 0; s < M_SUBS; ++s) {
        const int row = (sub_base + s) * 16 + r16;
        const float ws = w_scales[row] * out_scale;
        const uint32_t wsu = w_sums[row];
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            const int col = nb * 8 + col8;
            const int col_safe = (col < rows) ? col : 0;
            const int32_t sdot = int32_t(uint32_t(acc[s][nb]) - (wsu << 7) - (x_sums[col_safe] << 3) + bias_k);
            const float val = float(sdot) * (ws * x_scales[col_safe]);
            if (row < logical_n_out && col < rows) {
                y[size_t(col) * size_t(logical_n_out) + size_t(row)] = val;
            }
        }
    }
}

// Wave X34-A1: 4-Cluster (V=46/48 <= 48, 128T, 0-__shfl, 0-BARRIER, 0-PRIV, strict 0-ULP) s-outer U4
// Contig64 IMMA decode kernel for M_SUBS=1 (16 output rows/CTA, grid=n_pad>>4). Keeps 1-deep uint4 W
// prefetch and streams B on-demand per nb to eliminate B double-buffer zero-init/swap MOVs (-39% MIR, -57% MOV).
template <int N8, bool FIXED_FULL>
__global__ void __launch_bounds__(128, 4)
imma_u4_c64_souter_decode_n8_kernel(const uint4* __restrict__ w_u4,
                                    const float* __restrict__ w_scales,
                                    const uint32_t* __restrict__ w_sums,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    const uint32_t* __restrict__ x_sums,
                                    float* __restrict__ y,
                                    int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(N8 >= 1 && N8 <= 4);

    const int lane = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;

    const int sub_base = int(blockIdx.x);
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    int32_t acc[N8];
#pragma unroll
    for (int nb = 0; nb < N8; ++nb) acc[nb] = 0;

    uint4 wc = (k128 > 0 && act_a) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);

    for (int kt = 0; kt < k128; ++kt) {
        uint4 wn = (kt + 1 < k128 && act_a) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);

        const uint32_t w0e = wc.x & 0x0F0F0F0Fu, w0o = (wc.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t w1e = wc.y & 0x0F0F0F0Fu, w1o = (wc.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t w2e = wc.z & 0x0F0F0F0Fu, w2o = (wc.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t w3e = wc.w & 0x0F0F0F0Fu, w3o = (wc.w >> 4) & 0x0F0F0F0Fu;

#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            uint4 b0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            uint4 b1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (act_b) {
                const int xr = nb * 8 + b_c8;
                if constexpr (FIXED_FULL) {
                    const uint32_t* xp = x_u32 + size_t(xr) * size_t(k_u32) + size_t(kt) * 32u + size_t(b_k4);
                    b0 = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                    b1 = make_uint4(xp[16], xp[20], xp[24], xp[28]);
                } else {
                    if (xr < rows) {
                        const uint32_t* xp = x_u32 + size_t(xr) * size_t(k_u32) + size_t(kt) * 32u + size_t(b_k4);
                        b0 = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                        b1 = make_uint4(xp[16], xp[20], xp[24], xp[28]);
                    }
                }
            }
            imma_u8_m16n8k16(w0e, b0.x, acc[nb]); imma_u8_m16n8k16(w0o, b0.y, acc[nb]);
            imma_u8_m16n8k16(w1e, b0.z, acc[nb]); imma_u8_m16n8k16(w1o, b0.w, acc[nb]);
            imma_u8_m16n8k16(w2e, b1.x, acc[nb]); imma_u8_m16n8k16(w2o, b1.y, acc[nb]);
            imma_u8_m16n8k16(w3e, b1.z, acc[nb]); imma_u8_m16n8k16(w3o, b1.w, acc[nb]);
        }

        wc = wn;
    }

    const int r16 = lane >> 3;
    const int col8 = lane & 7;
    const uint32_t bias_k = uint32_t(n_in) << 10;
    const int row = sub_base * 16 + r16;
    const float ws = w_scales[row] * out_scale;
    const uint32_t wsu = w_sums[row];

#pragma unroll
    for (int nb = 0; nb < N8; ++nb) {
        const int col = nb * 8 + col8;
        if constexpr (FIXED_FULL) {
            const int32_t sdot = int32_t(uint32_t(acc[nb]) - (wsu << 7) - (x_sums[col] << 3) + bias_k);
            const float val = float(sdot) * (ws * x_scales[col]);
            if (row < logical_n_out) {
                y[size_t(col) * size_t(logical_n_out) + size_t(row)] = val;
            }
        } else {
            const int col_safe = (col < rows) ? col : 0;
            const int32_t sdot = int32_t(uint32_t(acc[nb]) - (wsu << 7) - (x_sums[col_safe] << 3) + bias_k);
            const float val = float(sdot) * (ws * x_scales[col_safe]);
            if (row < logical_n_out && col < rows) {
                y[size_t(col) * size_t(logical_n_out) + size_t(row)] = val;
            }
        }
    }
#if defined(__MUSA_ARCH__)
    // Wave X148: Dead-branch barrier sets ELF .has_barrier=true (0 runtime cost, eliminates +29 us SplitKick!).
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
#endif
}

// Wave X38-2: 4-Cluster (V<=48, 128T, 2048 B SMEM, 0-__shfl, 0-atomic, 0-bank-conflict XOR swizzle, 0-ULP)
// s-outer U4 Contig64 IMMA decode kernel with 128-lane coalesced LDG.128 B-tile loading into SMEM + 1-deep
// W & X prefetch. Eliminates 16x 8-row scattered LDG.32 (128 -> 16 transactions/CTA/kt) while keeping exact
// IMMA accumulation order and epilogue.
template <int N8, bool FIXED_FULL>
__global__ void __launch_bounds__(128, 4)
imma_u4_c64_souter_smemb_decode_n8_kernel(const uint4* __restrict__ w_u4,
                                          const float* __restrict__ w_scales,
                                          const uint32_t* __restrict__ w_sums,
                                          const uint32_t* __restrict__ x_u32,
                                          const float* __restrict__ x_scales,
                                          const uint32_t* __restrict__ x_sums,
                                          float* __restrict__ y,
                                          int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(N8 == 2);

    const int lane = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u4 = n_in >> 4;

    const int sub_base = int(blockIdx.x);
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub0)) * 64u + size_t(lane & 63);

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    const int bx_r = lane >> 3;
    const int bx_q = lane & 7;
    const bool act_x = FIXED_FULL || (bx_r < rows);
    const int bx_r_safe = act_x ? bx_r : 0;
    const uint4* xp_vec = reinterpret_cast<const uint4*>(x_u32) + size_t(bx_r_safe) * size_t(k_u4) + size_t(bx_q);
    const int wr_idx = (bx_r << 3) | (bx_q ^ (bx_r & 7));

    __shared__ uint4 s_x[128];
    static_assert(sizeof(s_x) == 2048u);
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(s_x);

    int32_t acc[N8];
#pragma unroll
    for (int nb = 0; nb < N8; ++nb) acc[nb] = 0;

    uint4 wc = {0u, 0u, 0u, 0u};
    if (k128 > 0 && act_a) wc = wp[0];
    uint4 xc = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
    if (k128 > 0 && act_x) xc = xp_vec[0];

    const int rb0 = b_c8 << 3;
    const int rb1 = (8 + b_c8) << 3;

#pragma unroll 1
    for (int kt = 0; kt < k128; ++kt) {
        s_x[wr_idx] = xc;
        __syncthreads();

        uint4 wn = {0u, 0u, 0u, 0u};
        if (kt + 1 < k128 && act_a) wn = wp[size_t(kt + 1) * 256u];
        xc = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
        if (kt + 1 < k128 && act_x) xc = xp_vec[size_t(kt + 1) * 8u];

#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            const uint32_t uw = (q == 0) ? wc.x : (q == 1) ? wc.y : (q == 2) ? wc.z : wc.w;
            const int q_base = q << 1;
            const uint32_t we = uw & 0x0F0F0F0Fu;
            const uint32_t wo = (uw >> 4) & 0x0F0F0F0Fu;
            uint32_t b0 = 0x80808080u, b1 = 0x80808080u;
            if (act_b) {
                b0 = sx_u32[((rb0 | ((q_base + 0) ^ b_c8)) << 2) | b_k4];
                b1 = sx_u32[((rb0 | ((q_base + 1) ^ b_c8)) << 2) | b_k4];
            }
            imma_u8_m16n8k16(we, b0, acc[0]);
            imma_u8_m16n8k16(wo, b1, acc[0]);
            b0 = 0x80808080u;
            b1 = 0x80808080u;
            if (act_b) {
                b0 = sx_u32[((rb1 | ((q_base + 0) ^ b_c8)) << 2) | b_k4];
                b1 = sx_u32[((rb1 | ((q_base + 1) ^ b_c8)) << 2) | b_k4];
            }
            imma_u8_m16n8k16(we, b0, acc[1]);
            imma_u8_m16n8k16(wo, b1, acc[1]);
        }

        if (kt + 1 < k128) __syncthreads();
        wc = wn;
    }

    const int r16 = lane >> 3;
    const int col8 = lane & 7;
    const uint32_t bias_k = uint32_t(n_in) << 10;
    const int row = sub_base * 16 + r16;
    const float ws = w_scales[row] * out_scale;
    const uint32_t wsu = w_sums[row];

#pragma unroll
    for (int nb = 0; nb < N8; ++nb) {
        const int col = nb * 8 + col8;
        if constexpr (FIXED_FULL) {
            const int32_t sdot = int32_t(uint32_t(acc[nb]) - (wsu << 7) - (x_sums[col] << 3) + bias_k);
            const float val = float(sdot) * (ws * x_scales[col]);
            if (row < logical_n_out) {
                y[size_t(col) * size_t(logical_n_out) + size_t(row)] = val;
            }
        } else {
            const int col_safe = (col < rows) ? col : 0;
            const int32_t sdot = int32_t(uint32_t(acc[nb]) - (wsu << 7) - (x_sums[col_safe] << 3) + bias_k);
            const float val = float(sdot) * (ws * x_scales[col_safe]);
            if (row < logical_n_out && col < rows) {
                y[size_t(col) * size_t(logical_n_out) + size_t(row)] = val;
            }
        }
    }
}

// Wave F: 1-Launch Fused U4 Shared Expert Gate + Up + SwiGLU (Grid = n_ff/16 = 32 CTAs on S80!)
template <bool USE_SMEM, int N8>
__global__ void __launch_bounds__(128)
imma_u4_shared_gate_up_swiglu_kernel(const uint4* __restrict__ wg_u4,
                                     const float* __restrict__ wg_scales,
                                     const uint32_t* __restrict__ wg_sums,
                                     const uint4* __restrict__ wu_u4,
                                     const float* __restrict__ wu_scales,
                                     const uint32_t* __restrict__ wu_sums,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ h_buf,
                                     int n_in, int n_ff, int rows,
                                     float clamp_limit, float gate_scale, float up_scale) {
    static_assert(N8 >= 1 && N8 <= 4);

    const int sub_global = int(blockIdx.x);
    const int b64 = sub_global >> 2;
    const int sub = sub_global & 3;
    const int lane = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;

    const size_t w_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane);

    __shared__ uint32_t sx[USE_SMEM ? 1024 : 1];
    if constexpr (USE_SMEM) {
        for (int i = lane; i < k_u32; i += 128) sx[i] = x_u32[i];
        __syncthreads();
    }

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    int32_t acc_g[N8], acc_u[N8];
#pragma unroll
    for (int nb = 0; nb < N8; ++nb) { acc_g[nb] = 0; acc_u[nb] = 0; }

    auto load_b = [&](int kt, uint4 out_b0[N8], uint4 out_b1[N8]) {
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            out_b0[nb] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            out_b1[nb] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        }
        if constexpr (USE_SMEM) {
            if (lane < 4) {
                const int ko = kt * 32 + b_k4;
                out_b0[0] = make_uint4(sx[ko + 0], sx[ko + 4], sx[ko + 8], sx[ko + 12]);
                out_b1[0] = make_uint4(sx[ko + 16], sx[ko + 20], sx[ko + 24], sx[ko + 28]);
            }
        } else if (act_b) {
#pragma unroll
            for (int nb = 0; nb < N8; ++nb) {
                const int xr = nb * 8 + b_c8;
                if (xr < rows) {
                    const uint32_t* xp = x_u32 + size_t(xr) * size_t(k_u32) + size_t(kt) * 32u + size_t(b_k4);
                    out_b0[nb] = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                    out_b1[nb] = make_uint4(xp[16], xp[20], xp[24], xp[28]);
                }
            }
        }
    };

    uint4 wg{}, wu{};
    uint4 b0[N8], b1[N8];
    if (act_a) { wg = wg_u4[w_base]; wu = wu_u4[w_base]; }
    load_b(0, b0, b1);

    for (int kt = 0; kt < k128; ++kt) {
        uint4 nwg{}, nwu{};
        uint4 nb0[N8]{}, nb1[N8]{};
        if (kt + 1 < k128) {
            const size_t nw = w_base + size_t(kt + 1) * 256u;
            if (act_a) { nwg = wg_u4[nw]; nwu = wu_u4[nw]; }
            load_b(kt + 1, nb0, nb1);
        }

        const uint32_t g0e = wg.x & 0x0F0F0F0Fu, g0o = (wg.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t g1e = wg.y & 0x0F0F0F0Fu, g1o = (wg.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t g2e = wg.z & 0x0F0F0F0Fu, g2o = (wg.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t g3e = wg.w & 0x0F0F0F0Fu, g3o = (wg.w >> 4) & 0x0F0F0F0Fu;
        const uint32_t u0e = wu.x & 0x0F0F0F0Fu, u0o = (wu.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t u1e = wu.y & 0x0F0F0F0Fu, u1o = (wu.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t u2e = wu.z & 0x0F0F0F0Fu, u2o = (wu.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t u3e = wu.w & 0x0F0F0F0Fu, u3o = (wu.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) {
            imma_u8_m16n8k16(g0e, b0[nb].x, acc_g[nb]); imma_u8_m16n8k16(g0o, b0[nb].y, acc_g[nb]);
            imma_u8_m16n8k16(g1e, b0[nb].z, acc_g[nb]); imma_u8_m16n8k16(g1o, b0[nb].w, acc_g[nb]);
            imma_u8_m16n8k16(g2e, b1[nb].x, acc_g[nb]); imma_u8_m16n8k16(g2o, b1[nb].y, acc_g[nb]);
            imma_u8_m16n8k16(g3e, b1[nb].z, acc_g[nb]); imma_u8_m16n8k16(g3o, b1[nb].w, acc_g[nb]);

            imma_u8_m16n8k16(u0e, b0[nb].x, acc_u[nb]); imma_u8_m16n8k16(u0o, b0[nb].y, acc_u[nb]);
            imma_u8_m16n8k16(u1e, b0[nb].z, acc_u[nb]); imma_u8_m16n8k16(u1o, b0[nb].w, acc_u[nb]);
            imma_u8_m16n8k16(u2e, b1[nb].x, acc_u[nb]); imma_u8_m16n8k16(u2o, b1[nb].y, acc_u[nb]);
            imma_u8_m16n8k16(u3e, b1[nb].z, acc_u[nb]); imma_u8_m16n8k16(u3o, b1[nb].w, acc_u[nb]);
        }

        wg = nwg; wu = nwu;
#pragma unroll
        for (int nb = 0; nb < N8; ++nb) { b0[nb] = nb0[nb]; b1[nb] = nb1[nb]; }
    }

    const int r16 = lane >> 3;
    const int col8 = lane & 7;
    const int row = sub_global * 16 + r16;
    const uint32_t bias_k = uint32_t(n_in) << 10;
    const float wgs = wg_scales[row] * gate_scale;
    const float wus = wu_scales[row] * up_scale;
    const uint32_t wgsu = wg_sums[row];
    const uint32_t wusu = wu_sums[row];

#pragma unroll
    for (int nb = 0; nb < N8; ++nb) {
        const int col = nb * 8 + col8;
        const int col_safe = (col < rows) ? col : 0;
        const float xs = x_scales[col_safe];
        const uint32_t xsu = x_sums[col_safe];
        const int32_t sg = int32_t(uint32_t(acc_g[nb]) - (wgsu << 7) - (xsu << 3) + bias_k);
        const int32_t su = int32_t(uint32_t(acc_u[nb]) - (wusu << 7) - (xsu << 3) + bias_k);
        float gv = float(sg) * (wgs * xs);
        float uv = float(su) * (wus * xs);
        if (clamp_limit > 0.0f) {
            gv = fminf(gv, clamp_limit);
            uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
        }
#if defined(__MUSA_ARCH__)
        const float res = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
#else
        const float res = (gv / (1.0f + expf(-gv))) * uv;
#endif
        if (col < rows) {
            h_buf[size_t(col) * size_t(n_ff) + size_t(row)] = res;
        }
    }
}

// U4 Dense Prefill: 4 waves (512 threads), 128x128 tile (or 64x128 at M-edge), ONLY 8 KiB SMEM!
// Unpacks U4 nibbles into sA once per 32-K step -> ZERO ALU in inner IMMA loop -> ~23.1 TOPS!
__global__ void __launch_bounds__(512, 2)
imma_u4_dense_prefill_128x128_kernel(const uint4* __restrict__ w_u4,
                                     const float* __restrict__ w_scales,
                                     const uint32_t* __restrict__ w_sums,
                                     const uint4* __restrict__ x_tiles,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ y,
                                     int n_in, int logical_n_out, int n_out_padded,
                                     int rows, int rows_pad8, float out_scale) {
    const int bm = blockIdx.x * 2;   // 2 x b64 = 128 rows
    const int bn = blockIdx.y * 16;  // 16 x nb8 = 128 cols
    const int n_b64 = n_out_padded / 64;
    const int n_nb8 = rows_pad8 >> 3;
    const int tid = threadIdx.x;
    const int wave = tid >> 7;
    const int lane = tid & 127;
    const int wm = wave >> 1; // 0..1
    const int wn = wave & 1;  // 0..1
    const int k128 = n_in / 128;

    __shared__ uint2 sA[2][4][64];  // 4096 B (unpacked even/odd 16-K steps)
    __shared__ uint2 sB[16][32];    // 4096 B -> 8 KiB total SMEM (3 CTAs/MP!)

    int32_t acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    const int a_bloc = tid >> 8;       // 0..1
    const int a_sub = (tid >> 6) & 3;  // 0..3
    const int a_l64 = tid & 63;
    const int b_nb = tid >> 5;         // 0..15
    const int b_l32 = tid & 31;

    const bool a_valid = (bm + a_bloc) < n_b64;
    const bool b_valid = (bn + b_nb) < n_nb8;

    for (int kt = 0; kt < k128; ++kt) {
        const uint4 w_reg = a_valid
            ? w_u4[((size_t(bm + a_bloc) * size_t(k128) + size_t(kt)) * 4u + size_t(a_sub)) * 64u + size_t(a_l64)]
            : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);

        uint4 b_reg0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        uint4 b_reg1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (b_valid) {
            const size_t bx = ((size_t(bn + b_nb) * size_t(k128) + size_t(kt)) * 2u) * 32u + size_t(b_l32);
            b_reg0 = x_tiles[bx];
            b_reg1 = x_tiles[bx + 32u];
        }

        const uint32_t ww[4] = {w_reg.x, w_reg.y, w_reg.z, w_reg.w};
        const uint2 bb[4] = {
            make_uint2(b_reg0.x, b_reg0.y), make_uint2(b_reg0.z, b_reg0.w),
            make_uint2(b_reg1.x, b_reg1.y), make_uint2(b_reg1.z, b_reg1.w),
        };

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            sA[a_bloc][a_sub][a_l64] = make_uint2(ww[p] & 0x0F0F0F0Fu, (ww[p] >> 4) & 0x0F0F0F0Fu);
            sB[b_nb][b_l32] = bb[p];
            __syncthreads();

            const uint2 a0 = sA[wm][0][lane & 63];
            const uint2 a1 = sA[wm][1][lane & 63];
            const uint2 a2 = sA[wm][2][lane & 63];
            const uint2 a3 = sA[wm][3][lane & 63];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint2 b = sB[wn * 8 + j][lane & 31];
                imma_u8_m16n8k16(a0.x, b.x, acc[0][j]); imma_u8_m16n8k16(a0.y, b.y, acc[0][j]);
                imma_u8_m16n8k16(a1.x, b.x, acc[1][j]); imma_u8_m16n8k16(a1.y, b.y, acc[1][j]);
                imma_u8_m16n8k16(a2.x, b.x, acc[2][j]); imma_u8_m16n8k16(a2.y, b.y, acc[2][j]);
                imma_u8_m16n8k16(a3.x, b.x, acc[3][j]); imma_u8_m16n8k16(a3.y, b.y, acc[3][j]);
            }
            __syncthreads();
        }
    }

    const int r16 = lane >> 3;
    const int col8 = lane & 7;
    const uint32_t bias_k = uint32_t(n_in) << 10;
    const int b64_w = bm + wm;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = b64_w * 64 + i * 16 + r16;
        const int r_safe = (r < n_out_padded) ? r : 0;
        const float ws = w_scales[r_safe] * out_scale;
        const uint32_t wsu = w_sums[r_safe];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = (bn + wn * 8 + j) * 8 + col8;
            const int c_safe = (c < rows_pad8) ? c : 0;
            const int32_t sd = int32_t(uint32_t(acc[i][j]) - (wsu << 7) - (x_sums[c_safe] << 3) + bias_k);
            const float val = float(sd) * (ws * x_scales[c_safe]);
            if (r < logical_n_out && c < rows) {
                y[size_t(c) * size_t(logical_n_out) + size_t(r)] = val;
            }
        }
    }
}

#endif // defined(__MUSA_BUILD__)

// ============================================================================
// 3b. Wave F2: Full-Width 128T/256T Contig64 U4 Decode for rows == 1 (266-359 GB/s Cold GDDR6!)
//     Reads the EXACT same Contig64 U4 weights with ALL 128/256 lanes issuing uint4 loads!
//     Plus inline 2 KiB K=512 quantization for sh_down (eliminates 40x fast_quant launches!).
// ============================================================================
#include "imma_u4_dense_decode_part1.cuh"
#include "imma_u4_dense_decode_part2.cuh"
__global__ void __launch_bounds__(128, 8)
imma_u4_shared_gu_swiglu_fw128_r1_kernel(const uint4* __restrict__ wg_u4,
                                         const float* __restrict__ wg_scales,
                                         const uint32_t* __restrict__ wg_sums,
                                         const uint4* __restrict__ wu_u4,
                                         const float* __restrict__ wu_scales,
                                         const uint32_t* __restrict__ wu_sums,
                                         const uint32_t* __restrict__ x_u32,
                                         const float* __restrict__ x_scales,
                                         const uint32_t* __restrict__ x_sums,
                                         float* __restrict__ h_buf,
                                         int n_in, int /*n_ff*/,
                                         float clamp_limit, float gate_scale, float up_scale) {
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + int(threadIdx.x);
    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;

    __shared__ uint32_t sx[1024];
    for (int i = tid; i < k_u32; i += 128) sx[i] = x_u32[i];
    __syncthreads();

    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    unsigned int ag = 0u, au = 0u;
    uint4 g_cur = wg_u4[w_base], u_cur = wu_u4[w_base];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 g_nxt, u_nxt;
        if (kt + 1 < k128) {
            const size_t nw = w_base + size_t(kt + 1) * 256u;
            g_nxt = wg_u4[nw]; u_nxt = wu_u4[nw];
        }
        const uint32_t* xp = sx + kt * 32 + k4;
        const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
        const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
        ag = __dp4a(g_cur.x & 0x0F0F0F0Fu, x0, ag); ag = __dp4a((g_cur.x >> 4) & 0x0F0F0F0Fu, x1, ag);
        ag = __dp4a(g_cur.y & 0x0F0F0F0Fu, x2, ag); ag = __dp4a((g_cur.y >> 4) & 0x0F0F0F0Fu, x3, ag);
        ag = __dp4a(g_cur.z & 0x0F0F0F0Fu, x4, ag); ag = __dp4a((g_cur.z >> 4) & 0x0F0F0F0Fu, x5, ag);
        ag = __dp4a(g_cur.w & 0x0F0F0F0Fu, x6, ag); ag = __dp4a((g_cur.w >> 4) & 0x0F0F0F0Fu, x7, ag);
        au = __dp4a(u_cur.x & 0x0F0F0F0Fu, x0, au); au = __dp4a((u_cur.x >> 4) & 0x0F0F0F0Fu, x1, au);
        au = __dp4a(u_cur.y & 0x0F0F0F0Fu, x2, au); au = __dp4a((u_cur.y >> 4) & 0x0F0F0F0Fu, x3, au);
        au = __dp4a(u_cur.z & 0x0F0F0F0Fu, x4, au); au = __dp4a((u_cur.z >> 4) & 0x0F0F0F0Fu, x5, au);
        au = __dp4a(u_cur.w & 0x0F0F0F0Fu, x6, au); au = __dp4a((u_cur.w >> 4) & 0x0F0F0F0Fu, x7, au);
        g_cur = g_nxt; u_cur = u_nxt;
    }

    __shared__ unsigned int sg[128], su[128];
    sg[tid] = ag; su[tid] = au;
    __syncthreads();
    if (tid < 32) {
        const int row = b32 * 32 + tid;
        const uint32_t dg = sg[tid * 4] + sg[tid * 4 + 1] + sg[tid * 4 + 2] + sg[tid * 4 + 3];
        const uint32_t du = su[tid * 4] + su[tid * 4 + 1] + su[tid * 4 + 2] + su[tid * 4 + 3];
        const uint32_t bias_k = uint32_t(n_in) << 10;
        const uint32_t xsu = x_sums[0];
        const float xs = x_scales[0];
        const int32_t sg_i = int32_t(dg - (wg_sums[row] << 7) - (xsu << 3) + bias_k);
        const int32_t su_i = int32_t(du - (wu_sums[row] << 7) - (xsu << 3) + bias_k);
        float gv = float(sg_i) * (wg_scales[row] * gate_scale * xs);
        float uv = float(su_i) * (wu_scales[row] * up_scale * xs);
        if (clamp_limit > 0.0f) {
            gv = fminf(gv, clamp_limit);
            uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
        }
        h_buf[row] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

// Wave X93 Campaign 1: Standalone O-24 16x128T U4 Shared Expert Gate + Up + SwiGLU for rows == 2.
// Strictly 0-ULP aligned with imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel (uses sigmoidf_fast and
// (wg_sc * gate_scale) * xs parenthesization), <=48V, priv=0, atom=0, 0-shfl, sx[1024] = 4,096 B.
__global__ void __launch_bounds__(128, 8)
imma_u4_shared_gu_swiglu_fw128_r2_kernel(const uint4* __restrict__ wg_u4,
                                         const float* __restrict__ wg_scales,
                                         const uint32_t* __restrict__ wg_sums,
                                         const uint4* __restrict__ wu_u4,
                                         const float* __restrict__ wu_scales,
                                         const uint32_t* __restrict__ wu_sums,
                                         const uint32_t* __restrict__ x_u32,
                                         const float* __restrict__ x_scales,
                                         const uint32_t* __restrict__ x_sums,
                                         float* __restrict__ h_buf,
                                         int n_in, int n_ff,
                                         float clamp_limit, float gate_scale, float up_scale) {
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + int(threadIdx.x);
    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;

    __shared__ uint32_t sx[1024];
    const int tot_x = 2 * k_u32;
    for (int i = tid; i < tot_x; i += 128) sx[i] = x_u32[i];
    __syncthreads();

    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
    uint4 g_cur = wg_u4[w_base], u_cur = wu_u4[w_base];
#pragma unroll 1
    for (int kt = 0; kt < k128; ++kt) {
        uint4 g_nxt, u_nxt;
        if (kt + 1 < k128) {
            const size_t nw = w_base + size_t(kt + 1) * 256u;
            g_nxt = wg_u4[nw]; u_nxt = wu_u4[nw];
        }
        const uint32_t* xp0 = sx + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        auto step_pair = [&](uint32_t gw, uint32_t uw, int off) {
            const uint32_t glo = gw & 0x0F0F0F0Fu;
            const uint32_t ghi = (gw >> 4) & 0x0F0F0F0Fu;
            const uint32_t ulo = uw & 0x0F0F0F0Fu;
            const uint32_t uhi = (uw >> 4) & 0x0F0F0F0Fu;
            const uint32_t x0_a = xp0[off],     x0_b = xp0[off + 4];
            const uint32_t x1_a = xp1[off],     x1_b = xp1[off + 4];
            ag0 = __dp4a(glo, x0_a, ag0); ag0 = __dp4a(ghi, x0_b, ag0);
            ag1 = __dp4a(glo, x1_a, ag1); ag1 = __dp4a(ghi, x1_b, ag1);
            au0 = __dp4a(ulo, x0_a, au0); au0 = __dp4a(uhi, x0_b, au0);
            au1 = __dp4a(ulo, x1_a, au1); au1 = __dp4a(uhi, x1_b, au1);
        };
        step_pair(g_cur.x, u_cur.x, 0);
        step_pair(g_cur.y, u_cur.y, 8);
        step_pair(g_cur.z, u_cur.z, 16);
        step_pair(g_cur.w, u_cur.w, 24);
        g_cur = g_nxt; u_cur = u_nxt;
    }

    __shared__ unsigned int sg[128], su[128];
    const int row = b32 * 32 + tid;
    const uint32_t bias_k = uint32_t(n_in) << 10;
    uint32_t wgs7 = 0u, wus7 = 0u;
    float wgs_c = 0.0f, wus_c = 0.0f;
    if (tid < 32) {
        wgs7 = wg_sums[row] << 7;
        wus7 = wu_sums[row] << 7;
        wgs_c = wg_scales[row] * gate_scale;
        wus_c = wu_scales[row] * up_scale;
    }

    sg[tid] = ag0; su[tid] = au0;
    __syncthreads();
    if (tid < 32) {
        const uint32_t dg = (sg[tid * 4] + sg[tid * 4 + 1]) + (sg[tid * 4 + 2] + sg[tid * 4 + 3]);
        const uint32_t du = (su[tid * 4] + su[tid * 4 + 1]) + (su[tid * 4 + 2] + su[tid * 4 + 3]);
        const uint32_t xsu = x_sums[0];
        const float xs = x_scales[0];
        const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + bias_k);
        const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + bias_k);
        float gv = float(sg_i) * (wgs_c * xs);
        float uv = float(su_i) * (wus_c * xs);
        if (clamp_limit > 0.0f) {
            gv = fminf(gv, clamp_limit);
            uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
        }
        h_buf[size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
    }
    __syncthreads();
    sg[tid] = ag1; su[tid] = au1;
    __syncthreads();
    if (tid < 32) {
        const uint32_t dg = (sg[tid * 4] + sg[tid * 4 + 1]) + (sg[tid * 4 + 2] + sg[tid * 4 + 3]);
        const uint32_t du = (su[tid * 4] + su[tid * 4 + 1]) + (su[tid * 4 + 2] + su[tid * 4 + 3]);
        const uint32_t xsu = x_sums[1];
        const float xs = x_scales[1];
        const int32_t sg_i = int32_t(dg - wgs7 - (xsu << 3) + bias_k);
        const int32_t su_i = int32_t(du - wus7 - (xsu << 3) + bias_k);
        float gv = float(sg_i) * (wgs_c * xs);
        float uv = float(su_i) * (wus_c * xs);
        if (clamp_limit > 0.0f) {
            gv = fminf(gv, clamp_limit);
            uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
        }
        h_buf[size_t(n_ff) + size_t(row)] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
    }
}

#if !defined(__MUSA_BUILD__)
// ROCm / 0-IMMA pure udot4 multi-row U4 Shared Expert Gate + Up + SwiGLU (R in {4, 8} rows/CTA, arbitrary rows & n_in).
template <bool USE_SX, int R = 4>
__global__ void __launch_bounds__(128, R == 8 ? 4 : 8)
imma_u4_shared_gu_swiglu_fw128_r4_kernel(const uint4* __restrict__ wg_u4,
                                         const float* __restrict__ wg_scales,
                                         const uint32_t* __restrict__ wg_sums,
                                         const uint4* __restrict__ wu_u4,
                                         const float* __restrict__ wu_scales,
                                         const uint32_t* __restrict__ wu_sums,
                                         const uint32_t* __restrict__ x_u32,
                                         const float* __restrict__ x_scales,
                                         const uint32_t* __restrict__ x_sums,
                                         float* __restrict__ h_buf,
                                         int n_in, int n_ff, int rows,
                                         float clamp_limit, float gate_scale, float up_scale) {
    static_assert(R == 4 || R == 8);
    const int b32 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    const int b64 = b32 >> 1;
    const int tid = int(threadIdx.x);
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;

    __shared__ uint32_t sx[USE_SX ? (R * 512) : 1];
    if constexpr (USE_SX) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
            const uint32_t* gx = x_u32 + size_t(ri) * size_t(k_u32);
            for (int i = tid; i < k_u32; i += 128) {
                sx[r * 512 + i] = gx[i];
            }
        }
        __syncthreads();
    }

    const size_t w_base = size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    unsigned int ag[R];
    unsigned int au[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0u; au[r] = 0u; }
    uint4 g_cur = wg_u4[w_base], u_cur = wu_u4[w_base];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 g_nxt, u_nxt;
        if (kt + 1 < k128) {
            const size_t nw = w_base + size_t(kt + 1) * 256u;
            g_nxt = wg_u4[nw]; u_nxt = wu_u4[nw];
        }
        const uint32_t gl0 = g_cur.x & 0x0F0F0F0Fu, gh0 = (g_cur.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t gl1 = g_cur.y & 0x0F0F0F0Fu, gh1 = (g_cur.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t gl2 = g_cur.z & 0x0F0F0F0Fu, gh2 = (g_cur.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t gl3 = g_cur.w & 0x0F0F0F0Fu, gh3 = (g_cur.w >> 4) & 0x0F0F0F0Fu;
        const uint32_t ul0 = u_cur.x & 0x0F0F0F0Fu, uh0 = (u_cur.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ul1 = u_cur.y & 0x0F0F0F0Fu, uh1 = (u_cur.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ul2 = u_cur.z & 0x0F0F0F0Fu, uh2 = (u_cur.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ul3 = u_cur.w & 0x0F0F0F0Fu, uh3 = (u_cur.w >> 4) & 0x0F0F0F0Fu;
        const int ko = kt * 32 + k4;

        auto step_row = [&](const uint32_t* xp, unsigned int& ag_v, unsigned int& au_v) {
            const uint32_t x0 = xp[0], x1 = xp[4], x2 = xp[8], x3 = xp[12];
            const uint32_t x4 = xp[16], x5 = xp[20], x6 = xp[24], x7 = xp[28];
            ag_v = __dp4a(gl0, x0, ag_v); ag_v = __dp4a(gh0, x1, ag_v);
            ag_v = __dp4a(gl1, x2, ag_v); ag_v = __dp4a(gh1, x3, ag_v);
            ag_v = __dp4a(gl2, x4, ag_v); ag_v = __dp4a(gh2, x5, ag_v);
            ag_v = __dp4a(gl3, x6, ag_v); ag_v = __dp4a(gh3, x7, ag_v);
            au_v = __dp4a(ul0, x0, au_v); au_v = __dp4a(uh0, x1, au_v);
            au_v = __dp4a(ul1, x2, au_v); au_v = __dp4a(uh1, x3, au_v);
            au_v = __dp4a(ul2, x4, au_v); au_v = __dp4a(uh2, x5, au_v);
            au_v = __dp4a(ul3, x6, au_v); au_v = __dp4a(uh3, x7, au_v);
        };
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t* xp = USE_SX
                ? (sx + r * 512 + ko)
                : (x_u32 + size_t((row_base + r < rows) ? (row_base + r) : row_base) * size_t(k_u32) + ko);
            step_row(xp, ag[r], au[r]);
        }

        g_cur = g_nxt; u_cur = u_nxt;
    }

    auto red4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
#pragma unroll
    for (int r = 0; r < R; ++r) {
        red4(ag[r]);
        red4(au[r]);
    }

    if (k4 == 0) {
        const int row = b32 * 32 + (tid >> 2);
        const uint32_t wgs7 = wg_sums[row] << 7;
        const uint32_t wus7 = wu_sums[row] << 7;
        const float wgf = wg_scales[row] * gate_scale;
        const float wuf = wu_scales[row] * up_scale;
        const uint32_t bias_k = uint32_t(n_in) << 10;
        auto emit = [&](int r_idx, unsigned int dg, unsigned int du) {
            if (r_idx >= rows) return;
            const uint32_t xsu3 = x_sums[r_idx] << 3;
            const float xs = x_scales[r_idx];
            float gv = float(int32_t(dg - wgs7 - xsu3 + bias_k)) * (wgf * xs);
            float uv = float(int32_t(du - wus7 - xsu3 + bias_k)) * (wuf * xs);
            if (clamp_limit > 0.0f) {
                gv = fminf(gv, clamp_limit);
                uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
            }
            h_buf[size_t(r_idx) * size_t(n_ff) + size_t(row)] = (gv / (1.0f + expf(-gv))) * uv;
        };
#pragma unroll
        for (int r = 0; r < R; ++r) {
            emit(row_base + r, ag[r], au[r]);
        }
    }
}
#endif // !defined(__MUSA_BUILD__)

