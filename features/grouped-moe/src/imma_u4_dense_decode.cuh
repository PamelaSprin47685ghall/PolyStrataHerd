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
__device__ __forceinline__ uint32_t u4_pack4_u8(float4 v, float inv, uint32_t& lsum) {
    int q0 = __float2int_rn(v.x * inv); q0 = max(-127, min(127, q0));
    int q1 = __float2int_rn(v.y * inv); q1 = max(-127, min(127, q1));
    int q2 = __float2int_rn(v.z * inv); q2 = max(-127, min(127, q2));
    int q3 = __float2int_rn(v.w * inv); q3 = max(-127, min(127, q3));
    const uint32_t u0 = uint32_t(q0 + 128);
    const uint32_t u1 = uint32_t(q1 + 128);
    const uint32_t u2 = uint32_t(q2 + 128);
    const uint32_t u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

template <int THREADS, bool USE_SX>
__global__ void __launch_bounds__(THREADS, THREADS == 256 ? 4 : 8)
imma_u4_c64_fw_r1_kernel(const uint4* __restrict__ w_u4,
                         const float* __restrict__ w_scales,
                         const uint32_t* __restrict__ w_sums,
                         const uint32_t* __restrict__ x_u32,
                         const float* __restrict__ x_scales,
                         const uint32_t* __restrict__ x_sums,
                         float* __restrict__ y,
                         int n_in, int logical_n_out, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    constexpr int kRowsPerCta = THREADS / 4; // 32 or 64

    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;

    int b64, lane_off;
    if constexpr (THREADS == 256) {
        b64 = int(blockIdx.x);
        lane_off = tid;
    } else {
        const int b32 = int(blockIdx.x);
        b64 = b32 >> 1;
        lane_off = (b32 & 1) * 128 + tid;
    }
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);

    __shared__ uint32_t sx[USE_SX ? 1024 : 1];
    if constexpr (USE_SX) {
        for (int i = tid; i < k_u32; i += THREADS) sx[i] = x_u32[i];
        __syncthreads();
    }

    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        const uint32_t* xp = USE_SX ? (sx + ko) : (x_u32 + ko);
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    // Wave H3/H6: 4-lane warp-shuffle epilogue (0 sred SMEM, 0 end barrier!).
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const uint32_t bias_k = uint32_t(n_in) << 10;
            const int32_t sdot = int32_t(acc - (w_sums[row] << 7) - (x_sums[0] << 3) + bias_k);
            y[row] = float(sdot) * (w_scales[row] * out_scale * x_scales[0]);
        }
    }
}

// Wave F5/H6 + Wave R7: Full-Width 128T/256T Contig64 U4 Multi-Row Decode (R in {2, 4, 8, 16}).
// Loads each uint4 weight ONCE and unpacks nibbles ONCE across all R rows + 4-lane shfl epilogue (0 LMEM!).
// SX_STRIDE defaults to 1024 for MUSA compatibility; HIP uses compact SX_STRIDE=512 when n_in<=2048 so R=8 (16 KiB)
// and R=16 (32 KiB) fit comfortably inside RDNA2 64 KiB LDS/CU with 0 register spill.
template <int THREADS, bool USE_SX, int R, int SX_STRIDE = 1024, bool VEC_LOAD = false>
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(THREADS, THREADS == 128 && R == 8 ? 4 : R >= 8 ? 2 : THREADS == 256 ? 3 : 6)
#else
__global__ void __launch_bounds__(THREADS, R >= 8 ? 2 : THREADS == 256 ? 3 : 6)
#endif
imma_u4_c64_fw_rN_kernel(const uint4* __restrict__ w_u4,
                         const float* __restrict__ w_scales,
                         const uint32_t* __restrict__ w_sums,
                         const uint32_t* __restrict__ x_u32,
                         const float* __restrict__ x_scales,
                         const uint32_t* __restrict__ x_sums,
                         float* __restrict__ y,
                         int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    static_assert(SX_STRIDE == 512 || SX_STRIDE == 1024);
    constexpr int kRowsPerCta = THREADS / 4;

    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;

    int b64, lane_off;
    if constexpr (THREADS == 256) {
        b64 = int(blockIdx.x);
        lane_off = tid;
    } else {
        const int b32 = int(blockIdx.x);
        b64 = b32 >> 1;
        lane_off = (b32 & 1) * 128 + tid;
    }
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);

    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    __shared__ unsigned int smem[USE_SX ? (R * SX_STRIDE) : 1];
    if constexpr (USE_SX) {
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (VEC_LOAD && THREADS == 256 && R == 4 && SX_STRIDE == 512) {
            // 256 threads copy 4 rows x 512 u32 (8 KiB) in 2 coalesced uint4 loads/stores!
            const int pair = tid >> 7; // 0..1
            const int col  = tid & 127; // 0..127
            const int ri0 = (row_base + pair < rows) ? (row_base + pair) : row_base;
            const int ri1 = (row_base + pair + 2 < rows) ? (row_base + pair + 2) : row_base;
            const uint4* xr0 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri0) * 512u);
            const uint4* xr1 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri1) * 512u);
            uint4* sr0 = reinterpret_cast<uint4*>(smem + pair * 512);
            uint4* sr1 = reinterpret_cast<uint4*>(smem + (pair + 2) * 512);
            sr0[col] = xr0[col];
            sr1[col] = xr1[col];
        } else {
#pragma unroll 1
        for (int r = 0; r < R; ++r) {
            const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
            const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
            for (int i = tid; i < k_u32; i += THREADS) {
                smem[r * SX_STRIDE + i] = xr[i];
            }
        }
        }
#else
        for (int r = 0; r < R; ++r) {
            const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
            const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
            for (int i = tid; i < k_u32; i += THREADS) {
                smem[r * SX_STRIDE + i] = xr[i];
            }
        }
#endif
        __syncthreads();
    }

    unsigned int acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0u;

    uint4 w_cur = wp[0];
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#pragma unroll 1
#endif
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        auto dp_word = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            auto dp_1 = [&](int r) {
                const uint32_t* xp = USE_SX
                    ? (smem + r * SX_STRIDE + ko + off)
                    : (x_u32 + size_t((row_base + r < rows) ? (row_base + r) : row_base) * size_t(k_u32) + ko + off);
                acc[r] = __dp4a(lo, xp[0], acc[r]);
                acc[r] = __dp4a(hi, xp[4], acc[r]);
            };
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            if constexpr (R == 16) {
                // Wave R20-2A: 4-row scheduling slices keep R=16 <= 64 VGPR (0 spill) on gfx1030.
                dp_1(0); dp_1(1); dp_1(2); dp_1(3);
                __builtin_amdgcn_sched_barrier(0);
                dp_1(4); dp_1(5); dp_1(6); dp_1(7);
                __builtin_amdgcn_sched_barrier(0);
                dp_1(8); dp_1(9); dp_1(10); dp_1(11);
                __builtin_amdgcn_sched_barrier(0);
                dp_1(12); dp_1(13); dp_1(14); dp_1(15);
                __builtin_amdgcn_sched_barrier(0);
            } else {
#pragma unroll
                for (int r = 0; r < R; ++r) dp_1(r);
            }
#else
#pragma unroll
            for (int r = 0; r < R; ++r) dp_1(r);
#endif
        };
        dp_word(w_cur.x, 0);
        dp_word(w_cur.y, 8);
        dp_word(w_cur.z, 16);
        dp_word(w_cur.w, 24);
        w_cur = w_nxt;
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
    }
    if (k4 == 0) {
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t bias_k = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);

            float* y_base = y + size_t(row_base) * ldo;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int ri = row_base + r;
                if (r == 0 || ri < rows) {
                    y_base[size_t(r) * ldo + size_t(row)] =
                        float(int32_t(acc[r] - wsu7 - (x_sums[ri] << 3) + bias_k)) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

#if !defined(__MUSA_BUILD__)
// Wave R7 (HIP/ROCm): Compact-LDS multi-row U4 dense dispatcher shared by decode & prefill,
// calibrated on RX 6800 (60 CU + 128 MiB Infinity Cache) 384 MiB cold-HBM sweeps:
//   - R=16 (32 KiB LDS) needs >= 256 blocks_x (n_pad >= 16384) to avoid CU underfill / VALU stall.
//   - R=8  (16 KiB LDS) beats R=4 on wide outputs (n_pad >= 6144, rows >= 16: 36.23 vs 36.62 us).
//   - R=4  with compact SX_STRIDE=512 (8 KiB LDS) dominates n_pad <= 4096 (14.15 vs 27.77 us at n_out=2048).
// Never uses SX_STRIDE=512 when n_in>2048 and never instantiates (USE_SX=true, R=16, SX_STRIDE=1024).
static inline void launch_u4_c64_fw_rocm(const uint4* w_u4, const float* w_scales, const uint32_t* w_sums,
                                         const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums,
                                         float* y, int n_in, int n_out, int n_pad, int rows,
                                         float out_scale, cudaStream_t st) noexcept {
    if (rows >= 9 && n_in <= 2048 && n_pad >= 16384 && (n_pad / 64) >= 256) {
        const dim3 grid(unsigned(n_pad / 64), unsigned((rows + 15) / 16));
        imma_u4_c64_fw_rN_kernel<256, true, 16, 512><<<grid, 256, 0, st>>>(
            w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        return;
    }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int r8_npad_min = 2048;
#else
    constexpr int r8_npad_min = 6144;
#endif
    if (rows >= 16 && n_pad >= r8_npad_min) {
        const unsigned y_blocks = unsigned((rows + 7) / 8);
        const dim3 grid(unsigned(n_pad / 64), y_blocks);
        if (n_in <= 2048) {
            imma_u4_c64_fw_rN_kernel<256, true, 8, 512><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else if (n_in <= 4096) {
            imma_u4_c64_fw_rN_kernel<256, true, 8, 1024><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw_rN_kernel<256, false, 8, 1024><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        }
        return;
    }
    const unsigned y_blocks = unsigned((rows + 3) / 4);
    if (n_pad >= 2048) {
        const dim3 grid(unsigned(n_pad / 64), y_blocks);
        if (n_in <= 2048) {
            constexpr bool u4_fw_vecload = false;
            if (u4_fw_vecload && n_in == 2048 && ((reinterpret_cast<uintptr_t>(x_u32) & 15u) == 0u)) {
                imma_u4_c64_fw_rN_kernel<256, true, 4, 512, true><<<grid, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
            } else {
                imma_u4_c64_fw_rN_kernel<256, true, 4, 512, false><<<grid, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
            }
        } else if (n_in <= 4096) {
            imma_u4_c64_fw_rN_kernel<256, true, 4, 1024><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw_rN_kernel<256, false, 4, 1024><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        }
    } else {
        const dim3 grid(unsigned(n_pad / 32), y_blocks);
        if (n_in <= 2048) {
            imma_u4_c64_fw_rN_kernel<128, true, 4, 512><<<grid, 128, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else if (n_in <= 4096) {
            imma_u4_c64_fw_rN_kernel<128, true, 4, 1024><<<grid, 128, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw_rN_kernel<128, false, 4, 1024><<<grid, 128, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        }
    }
}
#endif

// Inline 2 KiB K=512 FP32 quantization + Full-Width 256T Contig64 U4 Decode (sh_down 512->2048!)
// Eliminates 40x standalone fast_quant_compact_u8 launches per token!
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_fw256_inline_q512_r1_kernel(const uint4* __restrict__ w_u4,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ w_sums,
                                        const float* __restrict__ x_f32,
                                        float* __restrict__ y,
                                        int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int k4 = tid & 3;

    __shared__ uint32_t sx[128];
    __shared__ float s_max[128];
    __shared__ uint32_t s_sum[128];
    __shared__ float s_xsc;
    __shared__ uint32_t s_xsu;

    // First 128 threads each load 1 float4 = 4 floats -> total 512 floats (2 KiB, L1 hot!)
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < 128) {
        v0 = reinterpret_cast<const float4*>(x_f32)[tid];
        s_max[tid] = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    }
    __syncthreads();
    if (tid < 8) {
        float m = s_max[tid * 16];
#pragma unroll
        for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
        s_max[tid] = m;
    }
    __syncthreads();
    if (tid < 128) {
        float row_amax = s_max[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) row_amax = fmaxf(row_amax, s_max[i]);
        const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            sx[tid] = u4_pack4_u8(v0, inv, lsum);
        } else {
            sx[tid] = 0x80808080u;
            lsum = 4u * 128u;
        }
        s_sum[tid] = lsum;
        if (tid == 0) s_xsc = sc;
    }
    __syncthreads();
    if (tid < 8) {
        uint32_t a = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
        s_sum[tid] = a;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t tot = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_xsu = tot;
    }

    const uint4* wp = w_u4 + size_t(b64) * 4u * 256u + size_t(tid);
    unsigned int acc = 0u;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 wv = wp[size_t(kt) * 256u];
        const uint32_t* xp = sx + kt * 32 + k4;
        acc = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
    }

    __shared__ unsigned int sred[256];
    sred[tid] = acc;
    __syncthreads();
    if (tid < 64) {
        const int row = b64 * 64 + tid;
        if (row < logical_n_out) {
            const uint32_t dot_u = sred[tid * 4 + 0] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
            const int32_t sdot = int32_t(dot_u - (w_sums[row] << 7) - (s_xsu << 3) + (512u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * s_xsc);
        }
    }
}

// Wave CDM-10B: 1-Launch 64-CTA x 128T Inline-Quant K=256 U4 Decode for half-width sh_down (rows in 1..4)!
// Eliminates 40x fast_quant launches & slow 32-CTA direct_decode fallback; SMEM <= 1.2 KiB, 0 LMEM, <=32 VGPR.
template <int R>
__global__ void __launch_bounds__(128, 8)
imma_u4_c64_fw128_inline_q256_rN_kernel(const uint4* __restrict__ w_u4,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ w_sums,
                                        const float* __restrict__ x_f32,
                                        float* __restrict__ y,
                                        int logical_n_out, int rows, float out_scale) {
    static_assert(R == 1 || R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + tid;
    const int k4 = tid & 3;
    const int lane32 = tid & 31;
    const int wid = tid >> 5;

    __shared__ uint32_t sx[R * 64];
    __shared__ float s_xsc[R];
    __shared__ uint32_t s_xsu[R];
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];

#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const int r_src = (ri < rows) ? ri : 0;
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float am = 0.0f;
        if (tid < 64) {
            v0 = reinterpret_cast<const float4*>(x_f32 + size_t(r_src) * 256u)[tid];
            am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        if (lane32 == 0) s_wmax[wid] = am;
        __syncthreads();
        const float row_amax = fmaxf(s_wmax[0], s_wmax[1]);
        const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (tid < 64) {
            if (row_amax > 0.0f) {
                sx[ri * 64 + tid] = u4_pack4_u8(v0, inv, lsum);
            } else {
                sx[ri * 64 + tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        if (lane32 == 0) s_wsum[wid] = lsum;
        __syncthreads();
        if (tid == 0) {
            s_xsc[ri] = sc;
            s_xsu[ri] = s_wsum[0] + s_wsum[1];
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * 2u * 256u + size_t(lane_off);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        const uint4 wv = wp[size_t(kt) * 256u];
        const uint32_t l0 = wv.x & 0x0F0F0F0Fu, h0 = (wv.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t l1 = wv.y & 0x0F0F0F0Fu, h1 = (wv.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t l2 = wv.z & 0x0F0F0F0Fu, h2 = (wv.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t l3 = wv.w & 0x0F0F0F0Fu, h3 = (wv.w >> 4) & 0x0F0F0F0Fu;
        const int ko = kt * 32 + k4;
        const uint32_t* xp0 = sx + ko;
        acc0 = __dp4a(l0, xp0[0],  acc0); acc0 = __dp4a(h0, xp0[4],  acc0);
        acc0 = __dp4a(l1, xp0[8],  acc0); acc0 = __dp4a(h1, xp0[12], acc0);
        acc0 = __dp4a(l2, xp0[16], acc0); acc0 = __dp4a(h2, xp0[20], acc0);
        acc0 = __dp4a(l3, xp0[24], acc0); acc0 = __dp4a(h3, xp0[28], acc0);
        if constexpr (R >= 2) {
            const uint32_t* xp1 = sx + 64 + ko;
            acc1 = __dp4a(l0, xp1[0],  acc1); acc1 = __dp4a(h0, xp1[4],  acc1);
            acc1 = __dp4a(l1, xp1[8],  acc1); acc1 = __dp4a(h1, xp1[12], acc1);
            acc1 = __dp4a(l2, xp1[16], acc1); acc1 = __dp4a(h2, xp1[20], acc1);
            acc1 = __dp4a(l3, xp1[24], acc1); acc1 = __dp4a(h3, xp1[28], acc1);
        }
        if constexpr (R == 4) {
            const uint32_t* xp2 = sx + 128 + ko;
            acc2 = __dp4a(l0, xp2[0],  acc2); acc2 = __dp4a(h0, xp2[4],  acc2);
            acc2 = __dp4a(l1, xp2[8],  acc2); acc2 = __dp4a(h1, xp2[12], acc2);
            acc2 = __dp4a(l2, xp2[16], acc2); acc2 = __dp4a(h2, xp2[20], acc2);
            acc2 = __dp4a(l3, xp2[24], acc2); acc2 = __dp4a(h3, xp2[28], acc2);
            const uint32_t* xp3 = sx + 192 + ko;
            acc3 = __dp4a(l0, xp3[0],  acc3); acc3 = __dp4a(h0, xp3[4],  acc3);
            acc3 = __dp4a(l1, xp3[8],  acc3); acc3 = __dp4a(h1, xp3[12], acc3);
            acc3 = __dp4a(l2, xp3[16], acc3); acc3 = __dp4a(h2, xp3[20], acc3);
            acc3 = __dp4a(l3, xp3[24], acc3); acc3 = __dp4a(h3, xp3[28], acc3);
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    if constexpr (R >= 2) {
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    }
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    if (k4 == 0) {
        const int row = b32 * 32 + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            constexpr uint32_t kBias = 256u << 10;
            const size_t ldo = size_t(logical_n_out);
            y[row] = float(int32_t(acc0 - wsu7 - (s_xsu[0] << 3) + kBias)) * (ws * s_xsc[0]);
            if constexpr (R >= 2) {
                if (1 < rows) y[ldo + size_t(row)] = float(int32_t(acc1 - wsu7 - (s_xsu[1] << 3) + kBias)) * (ws * s_xsc[1]);
            }
            if constexpr (R == 4) {
                if (2 < rows) y[2u * ldo + size_t(row)] = float(int32_t(acc2 - wsu7 - (s_xsu[2] << 3) + kBias)) * (ws * s_xsc[2]);
                if (3 < rows) y[3u * ldo + size_t(row)] = float(int32_t(acc3 - wsu7 - (s_xsu[3] << 3) + kBias)) * (ws * s_xsc[3]);
            }
        }
    }
}

// Wave G3: 32x512T Split-K=2 Inline Q8_1 (K=4096) & Inline Mul-Sigmoid (16x256=4096) U4 Decode!
// Breaks out of the 8,192-thread (32x256T) 261 GB/s bandwidth trough on mp_21 into 16,384 threads (407 GB/s)
// while eliminating 16-way bank-conflicted reductions and fusing QSA q4_mul_sigmoid_q8_1 into attn_output!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_q81_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const block_q8_1* __restrict__ xb,
                                                float* __restrict__ y,
                                                int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ uint32_t sx[1024];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    // 512 threads x 8 int8s = 4096 elements = 128 block_q8_1s
    const block_q8_1& blk = xb[tid >> 2];
    const float d = __half2float(__low2half(blk.ds));
    const int8_t* qp = blk.qs + ((tid & 3) << 3);
    const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);
    const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);

    auto word_max_abs = [](uint32_t w) -> int {
        const int a0 = abs(int(int8_t(w & 0xFFu)));
        const int a1 = abs(int(int8_t((w >> 8) & 0xFFu)));
        const int a2 = abs(int(int8_t((w >> 16) & 0xFFu)));
        const int a3 = abs(int(int8_t((w >> 24) & 0xFFu)));
        return max(max(a0, a1), max(a2, a3));
    };
    const float row_amax = u4_block_max_512_shfl(float(max(word_max_abs(q0), word_max_abs(q1))) * fabsf(d), s_wmax);
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float ratio = (row_amax > 0.0f) ? (d * (127.0f / row_amax)) : 0.0f;

    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        auto requant4 = [&](uint32_t w) -> uint32_t {
            const uint32_t u0 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t(w & 0xFFu)) * ratio))) + 128);
            const uint32_t u1 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 8) & 0xFFu)) * ratio))) + 128);
            const uint32_t u2 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 16) & 0xFFu)) * ratio))) + 128);
            const uint32_t u3 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 24) & 0xFFu)) * ratio))) + 128);
            lsum += u0 + u1 + u2 + u3;
            return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        };
        sx[tid * 2 + 0] = requant4(q0);
        sx[tid * 2 + 1] = requant4(q1);
    } else {
        sx[tid * 2 + 0] = 0x80808080u;
        sx[tid * 2 + 1] = 0x80808080u;
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, s_wsum);

    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 16) * 256u + size_t(l256);
    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < 16; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < 16) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = sx + (half * 16 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    __shared__ unsigned int sp[64];
    if (half == 1 && k4 == 0) sp[l256 >> 2] = acc;
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const uint32_t dot_u = acc + sp[col];
            const int32_t sdot = int32_t(dot_u - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

struct HerdQRow2v { float sc; uint32_t su; };
static_assert(sizeof(HerdQRow2v) == 8, "HerdQRow2v must be 8B by-value return (no hidden ptr)");

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_q81_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const block_q8_1* __restrict__ xb,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ uint32_t sx[2048];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];

    auto word_max_abs = [](uint32_t w) -> int {
        const int a0 = abs(int(int8_t(w & 0xFFu)));
        const int a1 = abs(int(int8_t((w >> 8) & 0xFFu)));
        const int a2 = abs(int(int8_t((w >> 16) & 0xFFu)));
        const int a3 = abs(int(int8_t((w >> 24) & 0xFFu)));
        return max(max(a0, a1), max(a2, a3));
    };

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    auto quant_row = [&](int r_slot) -> HerdQRow2v {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const block_q8_1& blk = xb[size_t(r_src) * 128u + size_t(tid >> 2)];
        const float d = __half2float(__low2half(blk.ds));
        const int8_t* qp = blk.qs + ((tid & 3) << 3);
        const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);
        const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);
        const float row_amax = u4_block_max_512_shfl(float(max(word_max_abs(q0), word_max_abs(q1))) * fabsf(d), s_wmax);
        const float os_c = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float ratio = (row_amax > 0.0f) ? (d * (127.0f / row_amax)) : 0.0f;
        uint32_t* dst = sx + r_slot * 1024;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            auto requant4 = [&](uint32_t w) -> uint32_t {
                const uint32_t u0 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t(w & 0xFFu)) * ratio))) + 128);
                const uint32_t u1 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 8) & 0xFFu)) * ratio))) + 128);
                const uint32_t u2 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 16) & 0xFFu)) * ratio))) + 128);
                const uint32_t u3 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 24) & 0xFFu)) * ratio))) + 128);
                lsum += u0 + u1 + u2 + u3;
                return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
            };
            dst[tid * 2 + 0] = requant4(q0);
            dst[tid * 2 + 1] = requant4(q1);
        } else {
            dst[tid * 2 + 0] = 0x80808080u;
            dst[tid * 2 + 1] = 0x80808080u;
            lsum = 8u * 128u;
        }
        const uint32_t os_u = u4_block_sum_512_shfl(lsum, s_wsum);
        return {os_c, os_u};
    };
    const auto qr0 = quant_row(0); xsc0 = qr0.sc; xsu0 = qr0.su;
    const auto qr1 = quant_row(1); xsc1 = qr1.sc; xsu1 = qr1.su;

    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 16) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < 16; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < 16) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
        const int ko = (half * 16 + kt) * 32 + k4;

        const uint32_t* xp0 = sx + ko;
        acc0 = __dp4a(l0, xp0[0],  acc0); acc0 = __dp4a(h0, xp0[4],  acc0);
        acc0 = __dp4a(l1, xp0[8],  acc0); acc0 = __dp4a(h1, xp0[12], acc0);
        acc0 = __dp4a(l2, xp0[16], acc0); acc0 = __dp4a(h2, xp0[20], acc0);
        acc0 = __dp4a(l3, xp0[24], acc0); acc0 = __dp4a(h3, xp0[28], acc0);

        const uint32_t* xp1 = sx + 1024 + ko;
        acc1 = __dp4a(l0, xp1[0],  acc1); acc1 = __dp4a(h0, xp1[4],  acc1);
        acc1 = __dp4a(l1, xp1[8],  acc1); acc1 = __dp4a(h1, xp1[12], acc1);
        acc1 = __dp4a(l2, xp1[16], acc1); acc1 = __dp4a(h2, xp1[20], acc1);
        acc1 = __dp4a(l3, xp1[24], acc1); acc1 = __dp4a(h3, xp1[28], acc1);
        w_cur = w_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __shared__ unsigned int sp0[64], sp1[64];
    if (half == 1 && k4 == 0) { sp0[l256 >> 2] = acc0; sp1[l256 >> 2] = acc1; }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            y[row] = float(int32_t((acc0 + sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                y[size_t(logical_n_out) + size_t(row)] =
                    float(int32_t((acc1 + sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
        }
    }
}

// Wave M3 (O-09e): 64x512T Split-K=4 Inline FP32 (K=4096) U4 Decode for GDN ssm_out
// Two-pass sx[512] union cuts static SMEM from 4,608 B -> 2,048 B (<= 3 KiB S80 cliff -> full 64 CTAs / 2.00 waves!),
// keeping a single full-row row_amax/xsc, 0 extra GDDR6 reads, 0 atomicAdd, 0 B LMEM, 0-ULP bit-identical math!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        unsigned int sp[96];
    } sm;

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4 v0 = x4[tid];
    const float4 v1 = x4[512 + tid];
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
    __syncthreads();
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    uint32_t q0 = 0x80808080u;
    uint32_t q1 = 0x80808080u;
    if (row_amax > 0.0f) {
        q0 = u4_pack4_u8(v0, inv, lsum);
        q1 = u4_pack4_u8(v1, inv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, sm.s_wsum);
    __syncthreads();

    const uint4* wp0 = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub * 4) * 256u + size_t(lane256);
    const uint4* wp1 = wp0 + 16u * 256u;
    unsigned int acc = 0u;

    // Pass 0: elements [0..2047] (tiles 0..15, 4 tiles per k_sub) in sm.sx[0..511] (2,048 B)
    sm.sx[tid] = q0;
    __syncthreads();
    uint4 w_cur = wp0[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 w_nxt = (kt + 1 < 4) ? wp0[size_t(kt + 1) * 256u] : wp1[0];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    // Pass 1: elements [2048..4095] (tiles 16..31) reusing sm.sx[0..511] (double barrier prevents warp overwrite)
    __syncthreads();
    sm.sx[tid] = q1;
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 4) w_nxt = wp1[size_t(kt + 1) * 256u];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) sm.sp[(k_sub - 1) * 32 + (l128 >> 2)] = acc;
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const uint32_t tot = acc + sm.sp[col] + sm.sp[32 + col] + sm.sp[64 + col];
            const int32_t sdot = int32_t(tot - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

// Wave M5-A2 + Wave M10-P1: 64x512T Split-K=4 Four-Pass sx[2*256] union (matching Wave L4A r1 concurrency!):
//   - Doubles active threads 32x512T (1 CTA/MP) -> 64x512T (2.00 full waves / 32 warps/MP on 32-MP S80)
//   - Keeps static SMEM strictly 2,048 B (ELF ~2,580 B <= 3 KiB 4-Cluster cliff, sp0[96]+sp1[96]=768 B in union)
//   - Replaces 8-VGPR l0..h3 mask hoarding & dual xp0/xp1 pointers with in-place nibble unpack & single xp ptr
//   - 0 extra GDDR6 reads, 0 B LMEM, 0 atomicAdd, cross-pass 2-deep prefetch, 0-ULP bit-identical math!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[512 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 2) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads(); // Convergent WAR barrier before overwriting sm.sx!
        if ((tid >> 8) == (pass & 1)) {
            const int idx = tid & 255;
            sm.sx[idx] = (pass >= 2) ? q01 : q00;
            sm.sx[256 + idx] = (pass >= 2) ? q11 : q10;
        }
        __syncthreads();
        const uint4* wp_p = wp_base + size_t(pass * 8 + k_sub * 2) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp_p[256u];
            else if (pass + 1 < 4) w_nxt = wp_base[size_t((pass + 1) * 8 + k_sub * 2) * 256u];
            const int ko = (k_sub * 2 + kt) * 32 + k4;
            const uint32_t* xp = sm.sx + ko;
            auto step_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp[off],           acc0);
                acc0 = __dp4a(hi, xp[off + 4],       acc0);
                acc1 = __dp4a(lo, xp[256 + off],     acc1);
                acc1 = __dp4a(hi, xp[256 + off + 4], acc1);
            };
            step_w(w_cur.x, 0);
            step_w(w_cur.y, 8);
            step_w(w_cur.z, 16);
            step_w(w_cur.w, 24);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int sp_idx = (k_sub - 1) * 32 + (l128 >> 2);
        sm.sp.sp0[sp_idx] = acc0;
        sm.sp.sp1[sp_idx] = acc1;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[size_t(logical_n_out) + size_t(row)] =
                    float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
        }
    }
}

// Wave M3 (O-09e): Four-pass sx[4*256] union cuts r4 static SMEM from 17,536 B -> 4,096 B (5-6x S80 concurrency!),
// Wave M10-A4: 8-Pass sx[512] (2,048 B -> ~2,580 B ELF <= 3,072 B S80 4-Cluster cliff!),
// keeping 0 extra GDDR6 reads, 0 B LMEM, 0 atomicAdd, 2-deep prefetch, 0-ULP bit-identical math!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[64];
            unsigned int sp1[64];
            unsigned int sp2[64];
            unsigned int sp3[64];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    uint32_t q20 = 0x80808080u, q21 = 0x80808080u;
    uint32_t q30 = 0x80808080u, q31 = 0x80808080u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[512 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* w_base = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 2) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    auto dp_row = [&](const uint32_t* xp, uint32_t l0, uint32_t h0, uint32_t l1, uint32_t h1,
                      uint32_t l2, uint32_t h2, uint32_t l3, uint32_t h3, unsigned int a) -> unsigned int {
        a = __dp4a(l0, xp[0],  a); a = __dp4a(h0, xp[4],  a);
        a = __dp4a(l1, xp[8],  a); a = __dp4a(h1, xp[12], a);
        a = __dp4a(l2, xp[16], a); a = __dp4a(h2, xp[20], a);
        a = __dp4a(l3, xp[24], a); a = __dp4a(h3, xp[28], a);
        return a;
    };

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        const int want_q = pass & 3;
        const bool use_q1 = (pass >= 4);
        if ((tid >> 7) == want_q) {
            const int i = tid & 127;
            sm.sx[0 * 128 + i] = use_q1 ? q01 : q00;
            sm.sx[1 * 128 + i] = use_q1 ? q11 : q10;
            sm.sx[2 * 128 + i] = use_q1 ? q21 : q20;
            sm.sx[3 * 128 + i] = use_q1 ? q31 : q30;
        }
        __syncthreads();
        const uint4* wp = w_base + size_t(pass * 4) * 256u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
            const int ko = (half * 2 + kt) * 32 + k4;
            acc0 = dp_row(sm.sx + 0 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc0);
            acc1 = dp_row(sm.sx + 1 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc1);
            acc2 = dp_row(sm.sx + 2 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc2);
            acc3 = dp_row(sm.sx + 3 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc3);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    __syncthreads();
    if (half == 1 && k4 == 0) {
        const int c = l256 >> 2;
        sm.sp.sp0[c] = acc0; sm.sp.sp1[c] = acc1; sm.sp.sp2[c] = acc2; sm.sp.sp3[c] = acc3;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) y[ldo * 1u + size_t(row)] = float(int32_t((acc1 + sm.sp.sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            if (2 < rows) y[ldo * 2u + size_t(row)] = float(int32_t((acc2 + sm.sp.sp2[col]) - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            if (3 < rows) y[ldo * 3u + size_t(row)] = float(int32_t((acc3 + sm.sp.sp3[col]) - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
        }
    }
}

// Wave M10-S4C: 64x512T Split-K=4 8-Pass sx[512] (2,048 B -> ~2,580 B ELF <= 3 KiB) inline FP32 wo r3/r4 kernel.
// Doubles CTA concurrency 32x512T (1 CTA/MP) -> 64x512T (2.00 full waves / 32 warps/MP), uses in-place nibble
// unpack (-6 VGPR) + cross-pass 2-deep weight prefetch, 0 B LMEM, 0 atomicAdd, 0-ULP bit-identical!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
            unsigned int sp2[96];
            unsigned int sp3[96];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    uint32_t q20 = 0x80808080u, q21 = 0x80808080u;
    uint32_t q30 = 0x80808080u, q31 = 0x80808080u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[512 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub) * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp_base[0];

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        const int want_q = pass & 3;
        const bool use_q1 = (pass >= 4);
        if ((tid >> 7) == want_q) {
            const int i = tid & 127;
            sm.sx[0 * 128 + i] = use_q1 ? q01 : q00;
            sm.sx[1 * 128 + i] = use_q1 ? q11 : q10;
            sm.sx[2 * 128 + i] = use_q1 ? q21 : q20;
            sm.sx[3 * 128 + i] = use_q1 ? q31 : q30;
        }
        __syncthreads();
        uint4 w_nxt{};
        if (pass + 1 < 8) w_nxt = wp_base[size_t((pass + 1) * 4) * 256u];
        const uint32_t* xp = sm.sx + k_sub * 32 + k4;
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp[off],           acc0); acc0 = __dp4a(hi, xp[off + 4],       acc0);
            acc1 = __dp4a(lo, xp[128 + off],     acc1); acc1 = __dp4a(hi, xp[128 + off + 4], acc1);
            acc2 = __dp4a(lo, xp[256 + off],     acc2); acc2 = __dp4a(hi, xp[256 + off + 4], acc2);
            acc3 = __dp4a(lo, xp[384 + off],     acc3); acc3 = __dp4a(hi, xp[384 + off + 4], acc3);
        };
        step_w(w_cur.x, 0);
        step_w(w_cur.y, 8);
        step_w(w_cur.z, 16);
        step_w(w_cur.w, 24);
        w_cur = w_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int sp_idx = (k_sub - 1) * 32 + (l128 >> 2);
        sm.sp.sp0[sp_idx] = acc0;
        sm.sp.sp1[sp_idx] = acc1;
        sm.sp.sp2[sp_idx] = acc2;
        sm.sp.sp3[sp_idx] = acc3;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[ldo * 1u + size_t(row)] = float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
            if (2 < rows) {
                const uint32_t tot2 = acc2 + sm.sp.sp2[col] + sm.sp.sp2[32 + col] + sm.sp.sp2[64 + col];
                y[ldo * 2u + size_t(row)] = float(int32_t(tot2 - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            }
            if (3 < rows) {
                const uint32_t tot3 = acc3 + sm.sp.sp3[col] + sm.sp.sp3[32 + col] + sm.sp.sp3[64 + col];
                y[ldo * 3u + size_t(row)] = float(int32_t(tot3 - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
            }
        }
    }
}

// Wave M10-S4C verdict: 2x MTT S80 A/B showed S4C=0 slightly faster than S4C=1
// (b4_mix 131.09 vs 130.94, b8_mix 172.69 vs 172.15) due to 2x L2=0 FP32 input read.
// Default OFF; explicit =1 opt-in for A/B testing.
static inline bool imma_musa_wo_r4_sk4_enabled() noexcept { return false; }

static inline bool imma_launch_u4_f32_4096_r4_sk4(const uint4* w_u4, const float* w_sc,
                                                  const uint32_t* w_su, const float* x,
                                                  float* y, int n_pad, int logical_n_out,
                                                  int rows, float out_scale, cudaStream_t st) {
    if (!imma_musa_wo_r4_sk4_enabled() || (n_pad & 63) != 0 || n_pad < 1024) return false;
    imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>(
        w_u4, w_sc, w_su, x, y, logical_n_out, rows, out_scale);
    return true;
}

// Wave M10-Q3: 64x512T SK4 (r1/r2) & 32x512T SK2 (r4) Inline GDN per-head inv_rms scaling + U4 Decode (K=4096).
// Pairs with leap_q4_gdn_fp16_splitv_scaled_musa_kernel: reads pre-scaled `x_scaled = o * o_norm * gate(z)`
// and compact 512 B/row `ss[rows, 32, 4]`, applies scalar `inv_rms = rsqrtf(((s.x+s.y)+(s.z+s.w))*(1/128)+eps)`
// in quant_row (0 redundant z/o_norm/expf, 0 extra SMEM = 2,048 B, 0 LMEM, 0 atomic, 0 extra K-loop VGPR!).
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                      const float* __restrict__ w_scales,
                                                      const uint32_t* __restrict__ w_sums,
                                                      const float* __restrict__ x,
                                                      const float* __restrict__ ss,
                                                      float* __restrict__ y,
                                                      int logical_n_out, float out_scale, float eps) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        unsigned int sp[96];
    } sm;

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* ss4 = reinterpret_cast<const float4*>(ss);
    const int h0 = tid >> 5;
    const float4 s0 = ss4[h0];
    const float inv0 = rsqrtf(((s0.x + s0.y) + (s0.z + s0.w)) * (1.0f / 128.0f) + eps);
    const float4 s1 = ss4[16 + h0];
    const float inv1 = rsqrtf(((s1.x + s1.y) + (s1.z + s1.w)) * (1.0f / 128.0f) + eps);
    const float4 r0 = x4[tid];
    const float4 r1 = x4[512 + tid];
    const float4 v0 = {r0.x * inv0, r0.y * inv0, r0.z * inv0, r0.w * inv0};
    const float4 v1 = {r1.x * inv1, r1.y * inv1, r1.z * inv1, r1.w * inv1};
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
    __syncthreads();
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    uint32_t q0 = 0x80808080u;
    uint32_t q1 = 0x80808080u;
    if (row_amax > 0.0f) {
        q0 = u4_pack4_u8(v0, inv, lsum);
        q1 = u4_pack4_u8(v1, inv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, sm.s_wsum);
    __syncthreads();

    const uint4* wp0 = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub * 4) * 256u + size_t(lane256);
    const uint4* wp1 = wp0 + 16u * 256u;
    unsigned int acc = 0u;

    sm.sx[tid] = q0;
    __syncthreads();
    uint4 w_cur = wp0[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 w_nxt = (kt + 1 < 4) ? wp0[size_t(kt + 1) * 256u] : wp1[0];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    __syncthreads();
    sm.sx[tid] = q1;
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 4) w_nxt = wp1[size_t(kt + 1) * 256u];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) sm.sp[(k_sub - 1) * 32 + (l128 >> 2)] = acc;
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const uint32_t tot = acc + sm.sp[col] + sm.sp[32 + col] + sm.sp[64 + col];
            const int32_t sdot = int32_t(tot - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                      const float* __restrict__ w_scales,
                                                      const uint32_t* __restrict__ w_sums,
                                                      const float* __restrict__ x,
                                                      const float* __restrict__ ss,
                                                      float* __restrict__ y,
                                                      int logical_n_out, int rows, float out_scale, float eps) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4* ss4 = reinterpret_cast<const float4*>(ss + size_t(r_src) * 128u);
        const int h0 = tid >> 5;
        const float4 s0 = ss4[h0];
        const float inv0 = rsqrtf(((s0.x + s0.y) + (s0.z + s0.w)) * (1.0f / 128.0f) + eps);
        const float4 s1 = ss4[16 + h0];
        const float inv1 = rsqrtf(((s1.x + s1.y) + (s1.z + s1.w)) * (1.0f / 128.0f) + eps);
        const float4 r0 = x4[tid];
        const float4 r1 = x4[512 + tid];
        const float4 v0 = {r0.x * inv0, r0.y * inv0, r0.z * inv0, r0.w * inv0};
        const float4 v1 = {r1.x * inv1, r1.y * inv1, r1.z * inv1, r1.w * inv1};
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 2) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads();
        if ((tid >> 8) == (pass & 1)) {
            const int idx = tid & 255;
            sm.sx[idx] = (pass >= 2) ? q01 : q00;
            sm.sx[256 + idx] = (pass >= 2) ? q11 : q10;
        }
        __syncthreads();
        const uint4* wp_p = wp_base + size_t(pass * 8 + k_sub * 2) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp_p[256u];
            else if (pass + 1 < 4) w_nxt = wp_base[size_t((pass + 1) * 8 + k_sub * 2) * 256u];
            const int ko = (k_sub * 2 + kt) * 32 + k4;
            const uint32_t* xp = sm.sx + ko;
            auto step_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp[off],           acc0);
                acc0 = __dp4a(hi, xp[off + 4],       acc0);
                acc1 = __dp4a(lo, xp[256 + off],     acc1);
                acc1 = __dp4a(hi, xp[256 + off + 4], acc1);
            };
            step_w(w_cur.x, 0);
            step_w(w_cur.y, 8);
            step_w(w_cur.z, 16);
            step_w(w_cur.w, 24);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int sp_idx = (k_sub - 1) * 32 + (l128 >> 2);
        sm.sp.sp0[sp_idx] = acc0;
        sm.sp.sp1[sp_idx] = acc1;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[size_t(logical_n_out) + size_t(row)] =
                    float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                      const float* __restrict__ w_scales,
                                                      const uint32_t* __restrict__ w_sums,
                                                      const float* __restrict__ x,
                                                      const float* __restrict__ ss,
                                                      float* __restrict__ y,
                                                      int logical_n_out, int rows, float out_scale, float eps) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[64];
            unsigned int sp1[64];
            unsigned int sp2[64];
            unsigned int sp3[64];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    uint32_t q20 = 0x80808080u, q21 = 0x80808080u;
    uint32_t q30 = 0x80808080u, q31 = 0x80808080u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4* ss4 = reinterpret_cast<const float4*>(ss + size_t(r_src) * 128u);
        const int h0 = tid >> 5;
        const float4 s0 = ss4[h0];
        const float inv0 = rsqrtf(((s0.x + s0.y) + (s0.z + s0.w)) * (1.0f / 128.0f) + eps);
        const float4 s1 = ss4[16 + h0];
        const float inv1 = rsqrtf(((s1.x + s1.y) + (s1.z + s1.w)) * (1.0f / 128.0f) + eps);
        const float4 r0 = x4[tid];
        const float4 r1 = x4[512 + tid];
        const float4 v0 = {r0.x * inv0, r0.y * inv0, r0.z * inv0, r0.w * inv0};
        const float4 v1 = {r1.x * inv1, r1.y * inv1, r1.z * inv1, r1.w * inv1};
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* w_base = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 2) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    auto dp_row = [&](const uint32_t* xp, uint32_t l0, uint32_t h0, uint32_t l1, uint32_t h1,
                      uint32_t l2, uint32_t h2, uint32_t l3, uint32_t h3, unsigned int a) -> unsigned int {
        a = __dp4a(l0, xp[0],  a); a = __dp4a(h0, xp[4],  a);
        a = __dp4a(l1, xp[8],  a); a = __dp4a(h1, xp[12], a);
        a = __dp4a(l2, xp[16], a); a = __dp4a(h2, xp[20], a);
        a = __dp4a(l3, xp[24], a); a = __dp4a(h3, xp[28], a);
        return a;
    };

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        const int want_q = pass & 3;
        const bool use_q1 = (pass >= 4);
        if ((tid >> 7) == want_q) {
            const int i = tid & 127;
            sm.sx[0 * 128 + i] = use_q1 ? q01 : q00;
            sm.sx[1 * 128 + i] = use_q1 ? q11 : q10;
            sm.sx[2 * 128 + i] = use_q1 ? q21 : q20;
            sm.sx[3 * 128 + i] = use_q1 ? q31 : q30;
        }
        __syncthreads();
        const uint4* wp = w_base + size_t(pass * 4) * 256u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
            const int ko = (half * 2 + kt) * 32 + k4;
            acc0 = dp_row(sm.sx + 0 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc0);
            acc1 = dp_row(sm.sx + 1 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc1);
            acc2 = dp_row(sm.sx + 2 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc2);
            acc3 = dp_row(sm.sx + 3 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc3);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    __syncthreads();
    if (half == 1 && k4 == 0) {
        const int c = l256 >> 2;
        sm.sp.sp0[c] = acc0; sm.sp.sp1[c] = acc1; sm.sp.sp2[c] = acc2; sm.sp.sp3[c] = acc3;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) y[ldo * 1u + size_t(row)] = float(int32_t((acc1 + sm.sp.sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            if (2 < rows) y[ldo * 2u + size_t(row)] = float(int32_t((acc2 + sm.sp.sp2[col]) - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            if (3 < rows) y[ldo * 3u + size_t(row)] = float(int32_t((acc3 + sm.sp.sp3[col]) - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
        }
    }
}

// Wave M3 (O-09e): 64x512T Split-K=4 Inline mulsig (K=4096) U4 Decode for QSA attn_output
// Two-pass sx[512] union cuts static SMEM from 4,608 B -> 2,048 B (<= 3 KiB S80 cliff -> full 64 CTAs / 2.00 waves!),
// keeping a single full-row row_amax/xsc, 0 extra GDDR6 reads, 0 extra expf, 0 atomicAdd, 0 B LMEM, 0-ULP bit-identical!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, float out_scale) {
    // 16 heads x 256 dim = 4096. 512 threads = 16 warps (1 warp per head, 2x float4 per lane).
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        unsigned int sp[96];
    } sm;

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(head) * 512u + 256u);
    const float4 av0 = a4[lane], av1 = a4[32 + lane];
    const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
    const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};

    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
    __syncthreads();
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    uint32_t q0 = 0x80808080u;
    uint32_t q1 = 0x80808080u;
    if (row_amax > 0.0f) {
        q0 = u4_pack4_u8(y0, inv, lsum);
        q1 = u4_pack4_u8(y1, inv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_shfl(lsum, sm.s_wsum);
    __syncthreads();

    const uint4* wp0 = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub * 4) * 256u + size_t(lane256);
    const uint4* wp1 = wp0 + 16u * 256u;
    unsigned int acc = 0u;

    // Pass 0: heads [0..7] -> elements [0..2047] (tiles 0..15) in sm.sx[0..511] (2,048 B)
    if (head < 8) {
        sm.sx[head * 64 + lane] = q0;
        sm.sx[head * 64 + 32 + lane] = q1;
    }
    __syncthreads();
    uint4 w_cur = wp0[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        const uint4 w_nxt = (kt + 1 < 4) ? wp0[size_t(kt + 1) * 256u] : wp1[0];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    // Pass 1: heads [8..15] -> elements [2048..4095] (tiles 16..31) reusing sm.sx[0..511]
    __syncthreads();
    if (head >= 8) {
        sm.sx[(head - 8) * 64 + lane] = q0;
        sm.sx[(head - 8) * 64 + 32 + lane] = q1;
    }
    __syncthreads();
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 4) w_nxt = wp1[size_t(kt + 1) * 256u];
        const uint32_t* xp = sm.sx + (k_sub * 4 + kt) * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) sm.sp[(k_sub - 1) * 32 + (l128 >> 2)] = acc;
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const uint32_t tot = acc + sm.sp[col] + sm.sp[32 + col] + sm.sp[64 + col];
            const int32_t sdot = int32_t(tot - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

// Wave M5-A2 + Wave M10-P1: 64x512T Split-K=4 Four-Pass sx[2*256] union (matching Wave L4A r1 concurrency!):
//   - Doubles active threads 32x512T (1 CTA/MP) -> 64x512T (2.00 full waves / 32 warps/MP on 32-MP S80)
//   - Keeps static SMEM strictly 2,048 B (ELF ~2,580 B <= 3 KiB 4-Cluster cliff, sp0[96]+sp1[96]=768 B in union)
//   - Replaces 8-VGPR l0..h3 mask hoarding & dual xp0/xp1 pointers with in-place nibble unpack & single xp ptr
//   - 0 extra GDDR6 reads, 0 extra expf, 0 B LMEM, 0 atomicAdd, cross-pass 2-deep prefetch, 0-ULP bit-identical!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r_src) * 4096u + size_t(head) * 256u);
        const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r_src) * 8192u + size_t(head) * 512u + 256u);
        const float4 av0 = a4[lane], av1 = a4[32 + lane];
        const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
        const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
        const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
        float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(y0, inv, lsum);
            oq1 = u4_pack4_u8(y1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 2) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads(); // Convergent WAR barrier before overwriting sm.sx!
        if ((head >> 2) == pass) {
            const int hloc = head & 3;
            sm.sx[0 * 256 + hloc * 64 + lane] = q00;
            sm.sx[0 * 256 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 256 + hloc * 64 + lane] = q10;
            sm.sx[1 * 256 + hloc * 64 + 32 + lane] = q11;
        }
        __syncthreads();
        const uint4* wp_p = wp_base + size_t(pass * 8 + k_sub * 2) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp_p[256u];
            else if (pass + 1 < 4) w_nxt = wp_base[size_t((pass + 1) * 8 + k_sub * 2) * 256u];
            const int ko = (k_sub * 2 + kt) * 32 + k4;
            const uint32_t* xp = sm.sx + ko;
            auto step_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp[off],           acc0);
                acc0 = __dp4a(hi, xp[off + 4],       acc0);
                acc1 = __dp4a(lo, xp[256 + off],     acc1);
                acc1 = __dp4a(hi, xp[256 + off + 4], acc1);
            };
            step_w(w_cur.x, 0);
            step_w(w_cur.y, 8);
            step_w(w_cur.z, 16);
            step_w(w_cur.w, 24);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int sp_idx = (k_sub - 1) * 32 + (l128 >> 2);
        sm.sp.sp0[sp_idx] = acc0;
        sm.sp.sp1[sp_idx] = acc1;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[size_t(logical_n_out) + size_t(row)] =
                    float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
        }
    }
}

// Wave M3 (O-09e): Four-pass sx[4*256] union cuts mulsig r4 static SMEM from 17,536 B -> 4,096 B (5-6x S80 concurrency!),
// Wave M10-A4: 8-Pass sx[512] (2,048 B -> ~2,580 B ELF <= 3,072 B S80 4-Cluster cliff!),
// keeping 0 extra GDDR6 reads, 0 extra expf, 0 B LMEM, 0 atomicAdd, 2-deep prefetch, 0-ULP bit-identical math!
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[64];
            unsigned int sp1[64];
            unsigned int sp2[64];
            unsigned int sp3[64];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    uint32_t q20 = 0x80808080u, q21 = 0x80808080u;
    uint32_t q30 = 0x80808080u, q31 = 0x80808080u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r_src) * 4096u + size_t(head) * 256u);
        const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r_src) * 8192u + size_t(head) * 512u + 256u);
        const float4 av0 = a4[lane], av1 = a4[32 + lane];
        const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
        const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
        const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
        float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(y0, inv, lsum);
            oq1 = u4_pack4_u8(y1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* w_base = w_u4 + size_t(b64) * 32u * 256u + size_t(half * 2) * 256u + size_t(l256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    auto dp_row = [&](const uint32_t* xp, uint32_t l0, uint32_t h0, uint32_t l1, uint32_t h1,
                      uint32_t l2, uint32_t h2, uint32_t l3, uint32_t h3, unsigned int a) -> unsigned int {
        a = __dp4a(l0, xp[0],  a); a = __dp4a(h0, xp[4],  a);
        a = __dp4a(l1, xp[8],  a); a = __dp4a(h1, xp[12], a);
        a = __dp4a(l2, xp[16], a); a = __dp4a(h2, xp[20], a);
        a = __dp4a(l3, xp[24], a); a = __dp4a(h3, xp[28], a);
        return a;
    };

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        if ((head >> 1) == pass) {
            const int hloc = head & 1;
            sm.sx[0 * 128 + hloc * 64 + lane] = q00;
            sm.sx[0 * 128 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 128 + hloc * 64 + lane] = q10;
            sm.sx[1 * 128 + hloc * 64 + 32 + lane] = q11;
            sm.sx[2 * 128 + hloc * 64 + lane] = q20;
            sm.sx[2 * 128 + hloc * 64 + 32 + lane] = q21;
            sm.sx[3 * 128 + hloc * 64 + lane] = q30;
            sm.sx[3 * 128 + hloc * 64 + 32 + lane] = q31;
        }
        __syncthreads();
        const uint4* wp = w_base + size_t(pass * 4) * 256u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
            const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
            const int ko = (half * 2 + kt) * 32 + k4;
            acc0 = dp_row(sm.sx + 0 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc0);
            acc1 = dp_row(sm.sx + 1 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc1);
            acc2 = dp_row(sm.sx + 2 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc2);
            acc3 = dp_row(sm.sx + 3 * 128 + ko, l0, h0, l1, h1, l2, h2, l3, h3, acc3);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    __syncthreads();
    if (half == 1 && k4 == 0) {
        const int c = l256 >> 2;
        sm.sp.sp0[c] = acc0; sm.sp.sp1[c] = acc1; sm.sp.sp2[c] = acc2; sm.sp.sp3[c] = acc3;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int col = l256 >> 2;
        const int row = b64 * 64 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            y[row] = float(int32_t((acc0 + sm.sp.sp0[col]) - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) y[ldo * 1u + size_t(row)] = float(int32_t((acc1 + sm.sp.sp1[col]) - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            if (2 < rows) y[ldo * 2u + size_t(row)] = float(int32_t((acc2 + sm.sp.sp2[col]) - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            if (3 < rows) y[ldo * 3u + size_t(row)] = float(int32_t((acc3 + sm.sp.sp3[col]) - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
        }
    }
}

// Wave M10-T3b: 64x512T SK4 (32-row/CTA, 2.00 full waves on 10L Full-Attn wo n_pad=2048)
// 8-Pass sx[512] union (2,048 B -> ~2,580 B ELF <= 3,072 B cliff, 0 LMEM, 0 atomic, 0 mask hoarding).
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
            unsigned int sp2[96];
            unsigned int sp3[96];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    uint32_t q20 = 0x80808080u, q21 = 0x80808080u;
    uint32_t q30 = 0x80808080u, q31 = 0x80808080u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r_src) * 4096u + size_t(head) * 256u);
        const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r_src) * 8192u + size_t(head) * 512u + 256u);
        const float4 av0 = a4[lane], av1 = a4[32 + lane];
        const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
        const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
        const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
        float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(y0, inv, lsum);
            oq1 = u4_pack4_u8(y1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);
    quant_row(2, xsc2, xsu2, q20, q21);
    quant_row(3, xsc3, xsu3, q30, q31);

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(k_sub) * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp_base[0];

#pragma unroll 1
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        if ((head >> 1) == pass) {
            const int hloc = head & 1;
            sm.sx[0 * 128 + hloc * 64 + lane]      = q00;
            sm.sx[0 * 128 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 128 + hloc * 64 + lane]      = q10;
            sm.sx[1 * 128 + hloc * 64 + 32 + lane] = q11;
            sm.sx[2 * 128 + hloc * 64 + lane]      = q20;
            sm.sx[2 * 128 + hloc * 64 + 32 + lane] = q21;
            sm.sx[3 * 128 + hloc * 64 + lane]      = q30;
            sm.sx[3 * 128 + hloc * 64 + 32 + lane] = q31;
        }
        __syncthreads();
        uint4 w_nxt{};
        if (pass + 1 < 8) w_nxt = wp_base[size_t((pass + 1) * 4) * 256u];
        const uint32_t* xp = sm.sx + k_sub * 32 + k4;
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp[off],           acc0); acc0 = __dp4a(hi, xp[off + 4],       acc0);
            acc1 = __dp4a(lo, xp[128 + off],     acc1); acc1 = __dp4a(hi, xp[128 + off + 4], acc1);
            acc2 = __dp4a(lo, xp[256 + off],     acc2); acc2 = __dp4a(hi, xp[256 + off + 4], acc2);
            acc3 = __dp4a(lo, xp[384 + off],     acc3); acc3 = __dp4a(hi, xp[384 + off + 4], acc3);
        };
        step_w(w_cur.x, 0);
        step_w(w_cur.y, 8);
        step_w(w_cur.z, 16);
        step_w(w_cur.w, 24);
        w_cur = w_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int sp_idx = (k_sub - 1) * 32 + (l128 >> 2);
        sm.sp.sp0[sp_idx] = acc0;
        sm.sp.sp1[sp_idx] = acc1;
        sm.sp.sp2[sp_idx] = acc2;
        sm.sp.sp3[sp_idx] = acc3;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[ldo * 1u + size_t(row)] = float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
            if (2 < rows) {
                const uint32_t tot2 = acc2 + sm.sp.sp2[col] + sm.sp.sp2[32 + col] + sm.sp.sp2[64 + col];
                y[ldo * 2u + size_t(row)] = float(int32_t(tot2 - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
            }
            if (3 < rows) {
                const uint32_t tot3 = acc3 + sm.sp.sp3[col] + sm.sp.sp3[32 + col] + sm.sp.sp3[64 + col];
                y[ldo * 3u + size_t(row)] = float(int32_t(tot3 - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
            }
        }
    }
}

static inline bool imma_launch_u4_mulsig_4096_r4_sk4(const uint4* w_u4, const float* w_sc,
                                                     const uint32_t* w_su, const float* att,
                                                     const float* qg, float* y, int n_pad,
                                                     int logical_n_out, int rows, float out_scale,
                                                     cudaStream_t st) {
    if (!imma_musa_wo_r4_sk4_enabled() || (n_pad & 63) != 0 || n_pad < 1024) return false;
    imma_u4_c64_fw512_sk4_inline_mulsig_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>(
        w_u4, w_sc, w_su, att, qg, y, logical_n_out, rows, out_scale);
    return true;
}

// Wave F3: Inline 4.5 KiB K=4096 Q8_1 -> SMEM sx[1024] + Full-Width 256T Contig64 U4 Decode
// (30L GDN ssm_out + 10L QSA attn_output -> eliminates ALL 40x fast_quant_compact_u8<true> launches!).
// Uses only 4x uint32_t registers (zero local arrays -> 0 LMEM!).
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_fw256_inline_q81_4096_r1_kernel(const uint4* __restrict__ w_u4,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ w_sums,
                                            const block_q8_1* __restrict__ xb,
                                            float* __restrict__ y,
                                            int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int k4 = tid & 3;

    __shared__ uint32_t sx[1024];
    __shared__ float s_max[256];
    __shared__ uint32_t s_sum[256];

    // 256 threads x 16 int8s = 4096 elements = 128 block_q8_1s (each 36B: 4B ds + 32B qs -> 4B aligned!).
    const block_q8_1& blk = xb[tid >> 1];
    const float d = __half2float(__low2half(blk.ds));
    const int8_t* qp = blk.qs + ((tid & 1) << 4);
    const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);
    const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);
    const uint32_t q2 = *reinterpret_cast<const uint32_t*>(qp + 8);
    const uint32_t q3 = *reinterpret_cast<const uint32_t*>(qp + 12);

    auto word_max_abs = [](uint32_t w) -> int {
        int a0 = abs(int(int8_t(w & 0xFFu)));
        int a1 = abs(int(int8_t((w >> 8) & 0xFFu)));
        int a2 = abs(int(int8_t((w >> 16) & 0xFFu)));
        int a3 = abs(int(int8_t((w >> 24) & 0xFFu)));
        return max(max(a0, a1), max(a2, a3));
    };
    const int imax = max(max(word_max_abs(q0), word_max_abs(q1)),
                         max(word_max_abs(q2), word_max_abs(q3)));
    s_max[tid] = float(imax) * fabsf(d);
    __syncthreads();
    if (tid < 16) {
        float m = s_max[tid * 16];
#pragma unroll
        for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
        s_max[tid] = m;
    }
    __syncthreads();
    float row_amax = s_max[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) row_amax = fmaxf(row_amax, s_max[i]);

    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float ratio = (row_amax > 0.0f) ? (d * (127.0f / row_amax)) : 0.0f;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        auto requant4 = [&](uint32_t w) -> uint32_t {
            const uint32_t u0 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t(w & 0xFFu)) * ratio))) + 128);
            const uint32_t u1 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 8) & 0xFFu)) * ratio))) + 128);
            const uint32_t u2 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 16) & 0xFFu)) * ratio))) + 128);
            const uint32_t u3 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 24) & 0xFFu)) * ratio))) + 128);
            lsum += u0 + u1 + u2 + u3;
            return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        };
        sx[tid * 4 + 0] = requant4(q0);
        sx[tid * 4 + 1] = requant4(q1);
        sx[tid * 4 + 2] = requant4(q2);
        sx[tid * 4 + 3] = requant4(q3);
    } else {
        sx[tid * 4 + 0] = 0x80808080u;
        sx[tid * 4 + 1] = 0x80808080u;
        sx[tid * 4 + 2] = 0x80808080u;
        sx[tid * 4 + 3] = 0x80808080u;
        lsum = 16u * 128u;
    }
    s_sum[tid] = lsum;
    __syncthreads();
    if (tid < 16) {
        uint32_t a = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
        s_sum[tid] = a;
    }
    __syncthreads();
    uint32_t xsu = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) xsu += s_sum[i];

    constexpr int k128 = 32; // 4096 / 128
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t* xp = sx + kt * 32 + k4;
        acc = __dp4a(w_cur.x & 0x0F0F0F0Fu, xp[0],  acc); acc = __dp4a((w_cur.x >> 4) & 0x0F0F0F0Fu, xp[4],  acc);
        acc = __dp4a(w_cur.y & 0x0F0F0F0Fu, xp[8],  acc); acc = __dp4a((w_cur.y >> 4) & 0x0F0F0F0Fu, xp[12], acc);
        acc = __dp4a(w_cur.z & 0x0F0F0F0Fu, xp[16], acc); acc = __dp4a((w_cur.z >> 4) & 0x0F0F0F0Fu, xp[20], acc);
        acc = __dp4a(w_cur.w & 0x0F0F0F0Fu, xp[24], acc); acc = __dp4a((w_cur.w >> 4) & 0x0F0F0F0Fu, xp[28], acc);
        w_cur = w_nxt;
    }

    __shared__ unsigned int sred[256];
    sred[tid] = acc;
    __syncthreads();
    if (tid < 64) {
        const int row = b64 * 64 + tid;
        if (row < logical_n_out) {
            const uint32_t dot_u = sred[tid * 4 + 0] + sred[tid * 4 + 1] + sred[tid * 4 + 2] + sred[tid * 4 + 3];
            const int32_t sdot = int32_t(dot_u - (w_sums[row] << 7) - (xsu << 3) + (4096u << 10));
            y[row] = float(sdot) * (w_scales[row] * out_scale * xsc);
        }
    }
}

// Wave F5: Multi-Row (R in {2, 4}) Inline 4.5 KiB/row K=4096 Q8_1 -> SMEM sx[R*1024] + Full-Width 256T U4 Decode
// Eliminates all 40x fast_quant_compact_u8<true> launches AND doubles bandwidth on B=4/B=8 ssm_out + attn_output!
template <int R>
__global__ void __launch_bounds__(256, R == 2 ? 3 : 2)
imma_u4_c64_fw256_inline_q81_4096_rN_kernel(const uint4* __restrict__ w_u4,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ w_sums,
                                            const block_q8_1* __restrict__ xb,
                                            float* __restrict__ y,
                                            int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int k4 = tid & 3;

    __shared__ uint32_t sx[R * 1024]; // R=2 -> 8 KiB, R=4 -> 16 KiB; reused as sred[R*256] after K-loop!
    __shared__ float s_max[256];
    __shared__ uint32_t s_sum[256];

    auto word_max_abs = [](uint32_t w) -> int {
        int a0 = abs(int(int8_t(w & 0xFFu)));
        int a1 = abs(int(int8_t((w >> 8) & 0xFFu)));
        int a2 = abs(int(int8_t((w >> 16) & 0xFFu)));
        int a3 = abs(int(int8_t((w >> 24) & 0xFFu)));
        return max(max(a0, a1), max(a2, a3));
    };

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;

    auto quant_row_q81 = [&](int r_slot, float& out_sc, uint32_t& out_su) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const block_q8_1& blk = xb[size_t(r_src) * 128u + size_t(tid >> 1)];
        const float d = __half2float(__low2half(blk.ds));
        const int8_t* qp = blk.qs + ((tid & 1) << 4);
        const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);
        const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);
        const uint32_t q2 = *reinterpret_cast<const uint32_t*>(qp + 8);
        const uint32_t q3 = *reinterpret_cast<const uint32_t*>(qp + 12);

        const int imax = max(max(word_max_abs(q0), word_max_abs(q1)),
                             max(word_max_abs(q2), word_max_abs(q3)));
        s_max[tid] = float(imax) * fabsf(d);
        __syncthreads();
        if (tid < 16) {
            float m = s_max[tid * 16];
#pragma unroll
            for (int i = 1; i < 16; ++i) m = fmaxf(m, s_max[tid * 16 + i]);
            s_max[tid] = m;
        }
        __syncthreads();
        float row_amax = s_max[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) row_amax = fmaxf(row_amax, s_max[i]);

        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float ratio = (row_amax > 0.0f) ? (d * (127.0f / row_amax)) : 0.0f;
        uint32_t* dst = sx + r_slot * 1024;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            auto requant4 = [&](uint32_t w) -> uint32_t {
                const uint32_t u0 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t(w & 0xFFu)) * ratio))) + 128);
                const uint32_t u1 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 8) & 0xFFu)) * ratio))) + 128);
                const uint32_t u2 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 16) & 0xFFu)) * ratio))) + 128);
                const uint32_t u3 = uint32_t(max(-127, min(127, __float2int_rn(float(int8_t((w >> 24) & 0xFFu)) * ratio))) + 128);
                lsum += u0 + u1 + u2 + u3;
                return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
            };
            dst[tid * 4 + 0] = requant4(q0);
            dst[tid * 4 + 1] = requant4(q1);
            dst[tid * 4 + 2] = requant4(q2);
            dst[tid * 4 + 3] = requant4(q3);
        } else {
            dst[tid * 4 + 0] = 0x80808080u;
            dst[tid * 4 + 1] = 0x80808080u;
            dst[tid * 4 + 2] = 0x80808080u;
            dst[tid * 4 + 3] = 0x80808080u;
            lsum = 16u * 128u;
        }
        s_sum[tid] = lsum;
        __syncthreads();
        if (tid < 16) {
            uint32_t a = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) a += s_sum[tid * 16 + i];
            s_sum[tid] = a;
        }
        __syncthreads();
        uint32_t tot = 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_sum[i];
        out_su = tot;
        __syncthreads();
    };

    quant_row_q81(0, xsc0, xsu0);
    quant_row_q81(1, xsc1, xsu1);
    if constexpr (R == 4) {
        quant_row_q81(2, xsc2, xsu2);
        quant_row_q81(3, xsc3, xsu3);
    }

    constexpr int k128 = 32; // 4096 / 128
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp[0];
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t l2 = w_cur.z & 0x0F0F0F0Fu, h2 = (w_cur.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t l3 = w_cur.w & 0x0F0F0F0Fu, h3 = (w_cur.w >> 4) & 0x0F0F0F0Fu;
        const int ko = kt * 32 + k4;

        const uint32_t* xp0 = sx + ko;
        acc0 = __dp4a(l0, xp0[0],  acc0); acc0 = __dp4a(h0, xp0[4],  acc0);
        acc0 = __dp4a(l1, xp0[8],  acc0); acc0 = __dp4a(h1, xp0[12], acc0);
        acc0 = __dp4a(l2, xp0[16], acc0); acc0 = __dp4a(h2, xp0[20], acc0);
        acc0 = __dp4a(l3, xp0[24], acc0); acc0 = __dp4a(h3, xp0[28], acc0);

        const uint32_t* xp1 = sx + 1024 + ko;
        acc1 = __dp4a(l0, xp1[0],  acc1); acc1 = __dp4a(h0, xp1[4],  acc1);
        acc1 = __dp4a(l1, xp1[8],  acc1); acc1 = __dp4a(h1, xp1[12], acc1);
        acc1 = __dp4a(l2, xp1[16], acc1); acc1 = __dp4a(h2, xp1[20], acc1);
        acc1 = __dp4a(l3, xp1[24], acc1); acc1 = __dp4a(h3, xp1[28], acc1);

        if constexpr (R == 4) {
            const uint32_t* xp2 = sx + 2048 + ko;
            acc2 = __dp4a(l0, xp2[0],  acc2); acc2 = __dp4a(h0, xp2[4],  acc2);
            acc2 = __dp4a(l1, xp2[8],  acc2); acc2 = __dp4a(h1, xp2[12], acc2);
            acc2 = __dp4a(l2, xp2[16], acc2); acc2 = __dp4a(h2, xp2[20], acc2);
            acc2 = __dp4a(l3, xp2[24], acc2); acc2 = __dp4a(h3, xp2[28], acc2);

            const uint32_t* xp3 = sx + 3072 + ko;
            acc3 = __dp4a(l0, xp3[0],  acc3); acc3 = __dp4a(h0, xp3[4],  acc3);
            acc3 = __dp4a(l1, xp3[8],  acc3); acc3 = __dp4a(h1, xp3[12], acc3);
            acc3 = __dp4a(l2, xp3[16], acc3); acc3 = __dp4a(h2, xp3[20], acc3);
            acc3 = __dp4a(l3, xp3[24], acc3); acc3 = __dp4a(h3, xp3[28], acc3);
        }
        w_cur = w_nxt;
    }

    __syncthreads();
    sx[tid] = acc0;
    sx[256 + tid] = acc1;
    if constexpr (R == 4) {
        sx[512 + tid] = acc2;
        sx[768 + tid] = acc3;
    }
    __syncthreads();
    if (tid < 64) {
        const int row = b64 * 64 + tid;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const size_t ldo = size_t(logical_n_out);

            const uint32_t d0 = sx[tid * 4 + 0] + sx[tid * 4 + 1] + sx[tid * 4 + 2] + sx[tid * 4 + 3];
            y[row] = float(int32_t(d0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t d1 = sx[256 + tid * 4 + 0] + sx[256 + tid * 4 + 1] +
                                    sx[256 + tid * 4 + 2] + sx[256 + tid * 4 + 3];
                y[ldo + size_t(row)] = float(int32_t(d1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
            if constexpr (R == 4) {
                if (2 < rows) {
                    const uint32_t d2 = sx[512 + tid * 4 + 0] + sx[512 + tid * 4 + 1] +
                                        sx[512 + tid * 4 + 2] + sx[512 + tid * 4 + 3];
                    y[ldo * 2u + size_t(row)] = float(int32_t(d2 - wsu7 - (xsu2 << 3) + (4096u << 10))) * (ws * xsc2);
                }
                if (3 < rows) {
                    const uint32_t d3 = sx[768 + tid * 4 + 0] + sx[768 + tid * 4 + 1] +
                                        sx[768 + tid * 4 + 2] + sx[768 + tid * 4 + 3];
                    y[ldo * 3u + size_t(row)] = float(int32_t(d3 - wsu7 - (xsu3 << 3) + (4096u << 10))) * (ws * xsc3);
                }
            }
        }
    }
}

// Wave F2: Full-Width 128T U4 Shared Expert Gate + Up + SwiGLU for rows == 1 (16 CTAs x 128T, 100% lane util!)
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

