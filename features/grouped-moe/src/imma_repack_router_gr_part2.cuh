// ============================================================================
// Wave M10-S1: Decoupled full-wave 0-ULP MoE combine kernel (0 atomics, 0 LMEM, 64 B SMEM, <= 24 VGPR).
// Eliminates 68x (B=2/4) / 136x (B=8) redundant d_exp+fo reads (8.5 / 17.0 / 34.0 MiB/layer!)
// inside fused moe_combine_norm_down_r{2,4} by writing comb_buf ONCE and feeding existing
// lightweight imma_gr_fused_norm_down_20x4x256_r{2,4}_kernel<IS_U4, WRITE_PREV=true> (0-ULP identical!).
// ============================================================================
template <int BLOCK_T>
__global__ void __launch_bounds__(BLOCK_T, 4)
imma_gr_moe_combine_only_kernel(const float* __restrict__ fo,
                                const float* __restrict__ sg,
                                const float* __restrict__ d_exp,
                                const float* __restrict__ w_moe,
                                float* __restrict__ comb_out,
                                int n_used) {
    static_assert(BLOCK_T == 128 || BLOCK_T == 256);
    const int tid = int(threadIdx.x);
    const int r_idx = int(blockIdx.y);
    const int idx = int(blockIdx.x) * BLOCK_T + tid; // 0..2047 exact (128B full cache-line coalesced)
    __shared__ float s_wm[16];
    const size_t first = size_t(r_idx) * size_t(n_used);
    if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
    __syncthreads();

    const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
    float f = fo[size_t(r_idx) * 2048u + size_t(idx)] * sgv;
    if (n_used > 0) {
        const float* dp = d_exp + first * 2048u + size_t(idx);
        float d_cur = dp[0];
#pragma unroll 1
        for (int k = 0; k < n_used; ++k) {
            const float wk = s_wm[k];
            float d_nxt = 0.0f;
            if (k + 1 < n_used) d_nxt = dp[size_t(k + 1) * 2048u];
            f = fmaf(wk, d_cur, f);
            d_cur = d_nxt;
        }
    }
    comb_out[size_t(r_idx) * 2048u + size_t(idx)] = f;
}

// ============================================================================
// Wave M9-A1: 0-ULP 2-Row & 4-Row Weight-Sharing GR MoE-Combine + Norm + Down
//   - Shares hc_down weights across 2 or 4 rows on do_moe path (cuts B>=2 MoE-GR down traffic -50%/-75%!).
//   - 0 local stack arrays (0 LMEM), 0 atomics, exact expf + 16-warp RMSNorm tree -> 0-ULP identical to 10x4x512!
// ============================================================================
template <bool IS_U4>
__global__ void __launch_bounds__(256, 2)
imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel(const uint4* __restrict__ w,
                                                       const float* __restrict__ r_io,
                                                       const float* __restrict__ fo,
                                                       const float* __restrict__ sg,
                                                       const float* __restrict__ d_exp,
                                                       const float* __restrict__ w_moe,
                                                       const float* __restrict__ prev_inj,
                                                       const float* __restrict__ w_norm,
                                                       const uint16_t* __restrict__ w_smooth,
                                                       float* __restrict__ gr_xn,
                                                       float* __restrict__ comb_out,
                                                       float* __restrict__ partials,
                                                       int n_out_padded, int n_used, float eps) {
    // Grid: one tile of output columns, one K quarter, exactly two rows.
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512]; // Pass 0: [0..255]=r0_lo, [256..511]=r1_lo; Pass 1: [0..255]=r0_hi, [256..511]=r1_hi
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ float s_wm[16];
    __shared__ uint32_t s_ep[6]; // Row scales, row sums, K quarter, output tile.
    __shared__ float s_sgv[2];   // Wave N1: precompute sgv & gw before for(ri) -> zero expf inside f0/f1 live range!
    __shared__ float s_gw[2];
    __shared__ struct {
        const uint4* w;
        float* partials;
        int n_out_padded;
    } s_proj;
    // Wave O-2B: Park all post-combine pointers & eps in SMEM so they stay dead across MoE combine -> <=64 VGPR!
    __shared__ struct {
        const float* r_io;
        const float* w_norm;
        const uint16_t* w_smooth;
        float* gr_xn;
        float* comb_out;
        float eps;
    } s_post;

    if (tid < 2) {
        if (tid == 0) {
            s_proj = {w, partials, n_out_padded};
            s_post = {r_io, w_norm, w_smooth, gr_xn, comb_out, eps};
            s_ep[4] = uint32_t(ks);
            s_ep[5] = uint32_t(sub_g);
        }
        const int r_idx = tid;
        s_sgv[tid] = 1.0f / (1.0f + expf(-sg[r_idx]));
        s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
    }
    __syncthreads();

    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;

#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        HERD_KEEP_REG_1(ri);
        const int r_idx = ri;
        uint32_t r_qhi;
        const size_t first = size_t(r_idx) * size_t(n_used);
        if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
        __syncthreads();

        const float sgv = s_sgv[ri];
        const float4* fo4 = reinterpret_cast<const float4*>(fo + size_t(r_idx) * 2048u);
        float4 f0 = fo4[tid];
        float4 f1 = fo4[256 + tid];
        f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
        f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
        const float4* d4 = reinterpret_cast<const float4*>(d_exp + first * 2048u);
#pragma unroll 1
        for (int k = 0; k < n_used; ++k, d4 += 512) {
            HERD_KEEP_REG_1(k);
            const float wk = s_wm[k];
            {
                const float4 d0 = d4[tid];
                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
            }
            {
                const float4 d1 = d4[256 + tid];
                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
            }
        }
        // Read these addresses only after the expert accumulation.
        const volatile auto& post = s_post;
        if (sub_g == 0 && ks == 0) {
            float4* co4 = reinterpret_cast<float4*>(post.comb_out + size_t(r_idx) * 2048u);
            co4[tid] = f0;
            co4[256 + tid] = f1;
        }
        asm volatile("" ::: "memory");

        const float gw = s_gw[ri];
        const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
        const float4* r4 = reinterpret_cast<const float4*>(post.r_io + stream_off);
        {
            const float4 r0 = r4[tid];
            f0.x = fmaf(f0.x, gw, r0.x); f0.y = fmaf(f0.y, gw, r0.y);
            f0.z = fmaf(f0.z, gw, r0.z); f0.w = fmaf(f0.w, gw, r0.w);
        }
        {
            const float4 r1 = r4[256 + tid];
            f1.x = fmaf(f1.x, gw, r1.x); f1.y = fmaf(f1.y, gw, r1.y);
            f1.z = fmaf(f1.z, gw, r1.z); f1.w = fmaf(f1.w, gw, r1.w);
        }

        // Preserve Wave J3 16-warp reduction order bit-for-bit (0-ULP identical to 10x4x512).
        float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
        float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = ss0;
            s_wrms[8 + (tid >> 5)] = ss1;
        }
        __syncthreads();
        float ss_tot = s_wrms[0];
#pragma unroll 5
        for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
        const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + post.eps);
        const float4* wn4 = reinterpret_cast<const float4*>(post.w_norm + size_t(ks) * 2048u);
        float4* xn4 = sub_g == 0 ? reinterpret_cast<float4*>(post.gr_xn + stream_off) : nullptr;
        {
            const float4 w0 = wn4[tid];
            f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
            if (sub_g == 0) xn4[tid] = f0;
        }
        {
            const float4 w1 = wn4[256 + tid];
            f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
            if (sub_g == 0) xn4[256 + tid] = f1;
        }

        // Apply SmoothQuant factors ONLY to sx quantization input, leaving gr_xn 100% untouched.
        if constexpr (IS_U4) {
            const uint16_t* sm_base = post.w_smooth;
            if (sm_base) {
                const uint16_t* smooth_s = sm_base + size_t(ks) * 2048u;
                f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
                f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
            }
        }

        float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        const float amax = imma_block_max_256_shfl(am, rbuf.wmax);
        // Convergent WAR barrier before reusing rbuf union for wsum!
        __syncthreads();
        const float r_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t lsum = 0u;
        if (amax > 0.0f) {
            sm.sx[ri * 256 + tid] = pack4_u8_from_f4(f0, qinv, lsum);
            r_qhi = pack4_u8_from_f4(f1, qinv, lsum);
        } else {
            sm.sx[ri * 256 + tid] = 0x80808080u;
            r_qhi = 0x80808080u;
            lsum = 8u * 128u;
        }
        const uint32_t r_xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
        if (tid == 0) {
            s_ep[ri] = __float_as_uint(r_xsc);
            s_ep[2 + ri] = r_xsu;
        }
        if (ri == 0) q0_hi = r_qhi;
        else         q1_hi = r_qhi;
        // Convergent WAR barrier between rows (protects s_wm, s_wrms, and tail-less rbuf.wsum).
        __syncthreads();
        asm volatile("" ::: "memory");
    }
    // The last row barrier also publishes its scale, sum and low words.
    // Only the projection epilogue needs the output pointer and stride.
    const volatile auto& proj = s_proj;
    const uint4* w_proj = proj.w;
    imma_gr_down_project_r2<IS_U4>(w_proj, sm, s_ep, q0_hi, q1_hi, proj, tid);
}

template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(const uint4* __restrict__ w,
                                                       const float* __restrict__ r_io,
                                                       const float* __restrict__ fo,
                                                       const float* __restrict__ sg,
                                                       const float* __restrict__ d_exp,
                                                       const float* __restrict__ w_moe,
                                                       const float* __restrict__ prev_inj,
                                                       const float* __restrict__ w_norm,
                                                       const uint16_t* __restrict__ w_smooth,
                                                       float* __restrict__ gr_xn,
                                                       float* __restrict__ comb_out,
                                                       float* __restrict__ partials,
                                                       int n_in, int n_out_padded, int n_used, int rows, float eps) {
    // Grid: ((n_act + 15) / 16, 4, (rows + 3) / 4), Block: 256. Requires n_in == 8192, hc == 4, n_used <= 16.
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row_base = int(blockIdx.z) * 4;
    const int m_rows = min(4, rows - row_base);
    if (m_rows <= 0) return;
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512]; // 4 rows x 128 words (1 K-Quarter = 512 elements per pass)
        struct {
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_a2[64];
            unsigned int sr_a3[64];
            unsigned int sr_w[64];
        } red; // 5 * 256 B = 1,280 B <= 2,048 B
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ float s_wm[16];
    __shared__ uint32_t s_ep[12]; // [0..3]=xsc[0..3], [4..7]=xsu[0..3], [8..11]={row_base, m_rows, ks, sub_g}

    uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
    uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        asm volatile("" ::: "memory");
        float r_xsc = 0.0f;
        uint32_t r_xsu = 0u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < m_rows) {
            const int r_idx = row_base + ri;
            const size_t first = size_t(r_idx) * size_t(n_used);
            if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
            __syncthreads();

            const uint32_t row_off = uint32_t(r_idx) * 2048u;
            const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
            float4 f0 = reinterpret_cast<const float4*>(fo + row_off)[tid];
            float4 f1 = reinterpret_cast<const float4*>(fo + row_off)[256 + tid];
            f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
            f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
            asm volatile("" ::: "memory");
            const uint32_t first_u = uint32_t(first);
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                asm volatile("" ::: "memory");
                const float wk = s_wm[k];
                const float4* d4 = reinterpret_cast<const float4*>(d_exp + (first_u + uint32_t(k)) * 2048u);
                {
                    const float4 d0 = d4[tid];
                    f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                    f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
                }
                asm volatile("" ::: "memory");
                {
                    const float4 d1 = d4[256 + tid];
                    f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                    f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
                }
            }
            asm volatile("" ::: "memory");
            if (sub_g == 0 && ks == 0) {
                float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u);
                co4[tid] = f0;
                co4[256 + tid] = f1;
            }

            // Wave M10-T1: Defer gw strictly AFTER for(k) so expf never overlaps sgv or stays live across experts!
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
            const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
            const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
            {
                const float4 r0 = r4[tid];
                f0.x = fmaf(f0.x, gw, r0.x); f0.y = fmaf(f0.y, gw, r0.y);
                f0.z = fmaf(f0.z, gw, r0.z); f0.w = fmaf(f0.w, gw, r0.w);
            }
            {
                const float4 r1 = r4[256 + tid];
                f1.x = fmaf(f1.x, gw, r1.x); f1.y = fmaf(f1.y, gw, r1.y);
                f1.z = fmaf(f1.z, gw, r1.z); f1.w = fmaf(f1.w, gw, r1.w);
            }

            // Preserve Wave J3 16-warp reduction order bit-for-bit (0-ULP identical to 10x4x512).
            float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
            float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
            ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
            if ((tid & 31) == 0) {
                s_wrms[tid >> 5] = ss0;
                s_wrms[8 + (tid >> 5)] = ss1;
            }
            __syncthreads();
            float ss_tot = s_wrms[0];
#pragma unroll
            for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
            const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
            const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
            {
                const float4 w0 = wn4[tid];
                f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
                if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
            }
            {
                const float4 w1 = wn4[256 + tid];
                f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
                if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
            }

            // Apply SmoothQuant factors ONLY to sx quantization input, leaving gr_xn 100% untouched.
            if (w_smooth) {
                const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
                f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
                f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
            }

            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            const float amax = imma_block_max_256_shfl(am, rbuf.wmax);
            // Convergent WAR barrier before reusing rbuf union for wsum!
            __syncthreads();
            r_xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u;
            uint32_t v_hi = 0x80808080u;
            if (amax > 0.0f) {
                v_lo = pack4_u8_from_f4(f0, qinv, lsum);
                v_hi = pack4_u8_from_f4(f1, qinv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            if (tid < 128) {
                sm.sx[ri * 128 + tid] = v_lo;
                r_qa = v_hi; // Quarter 2
            } else {
                r_qa = v_lo; // Quarter 1
                r_qb = v_hi; // Quarter 3
            }
            r_xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
        } else if (tid < 128) {
            sm.sx[ri * 128 + tid] = 0x80808080u;
        }
        if (tid == 0) {
            reinterpret_cast<float*>(s_ep)[ri] = r_xsc;
            s_ep[4 + ri] = r_xsu;
        }
        if (ri == 0)      { q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { q_a2 = r_qa; q_b2 = r_qb; }
        else              { q_a3 = r_qa; q_b3 = r_qb; }
        // Convergent WAR barrier between rows (protects s_wm, s_wrms, and tail-less rbuf.wsum).
        __syncthreads();
        asm volatile("" ::: "memory");
    }
    if (tid == 0) {
        reinterpret_cast<int32_t*>(s_ep)[8] = row_base;
        reinterpret_cast<int32_t*>(s_ep)[9] = m_rows;
        reinterpret_cast<int32_t*>(s_ep)[10] = ks;
        reinterpret_cast<int32_t*>(s_ep)[11] = sub_g;
    }
    __syncthreads();

    int k_ks = reinterpret_cast<const int32_t*>(s_ep)[10];
    int k_sub_g = reinterpret_cast<const int32_t*>(s_ep)[11];
    HERD_KEEP_REG_2(k_ks, k_sub_g);
    const int b64 = k_sub_g >> 2;
    const int sub = k_sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u, wsum = 0u;

    auto swap_quarter = [&](int p) {
        __syncthreads(); // Convergent WAR barrier outside any k_sub branch!
        if (p == 0) {
            if (tid >= 128) {
                const int lt = tid - 128;
                sm.sx[0 * 128 + lt] = q_a0;
                sm.sx[1 * 128 + lt] = q_a1;
                sm.sx[2 * 128 + lt] = q_a2;
                sm.sx[3 * 128 + lt] = q_a3;
            }
        } else if (p == 1) {
            if (tid < 128) {
                sm.sx[0 * 128 + tid] = q_a0;
                sm.sx[1 * 128 + tid] = q_a1;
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
        __syncthreads(); // Convergent RAW barrier for next K-Quarter!
    };

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_qtr = k128_seg >> 2; // 4 for seg_k=2048
        const int kt_beg = k_ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_r4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0],         acc0); acc0 = __dp4a(hi, xp0[4],         acc0);
            acc1 = __dp4a(lo, xp0[128 + 0],   acc1); acc1 = __dp4a(hi, xp0[128 + 4],   acc1);
            acc2 = __dp4a(lo, xp0[256 + 0],   acc2); acc2 = __dp4a(hi, xp0[256 + 4],   acc2);
            acc3 = __dp4a(lo, xp0[384 + 0],   acc3); acc3 = __dp4a(hi, xp0[384 + 4],   acc3);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_qtr) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_qtr) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < 4) {
                        wp += size_t(k_qtr + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_u4_r4_w(wv.x, xp0 + 0);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.y, xp0 + 8);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.z, xp0 + 16);
                    asm volatile("" ::: "memory");
                    dp_u4_r4_w(wv.w, xp0 + 24);
                    wv = wv_nxt;
                }
            }
            if (p < 3) swap_quarter(p);
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_qtr = k64_seg >> 2; // 8 for seg_k=2048
        const int kt_beg = k_ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_r4_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0],   acc0);
            acc1 = __dp4a(ww, xp0[128], acc1);
            acc2 = __dp4a(ww, xp0[256], acc2);
            acc3 = __dp4a(ww, xp0[384], acc3);
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_qtr) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (k_sub < k_qtr) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_qtr; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_qtr) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < 4) {
                        wp += size_t(k_qtr + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_r4_w(wv.x, xp0 + 0);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.y, xp0 + 4);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.z, xp0 + 8);
                    asm volatile("" ::: "memory");
                    dp_u8_r4_w(wv.w, xp0 + 12);
                    wv = wv_nxt;
                }
            }
            if (p < 3) swap_quarter(p);
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 1); wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    // Convergent WAR barrier before aliasing sm.sx with sm.red!
    __syncthreads();
    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.red.sr_a0[rslot] = acc0;
        sm.red.sr_a1[rslot] = acc1;
        sm.red.sr_a2[rslot] = acc2;
        sm.red.sr_a3[rslot] = acc3;
        sm.red.sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        int ep_row_base = reinterpret_cast<const int32_t*>(s_ep)[8];
        int m_rows = reinterpret_cast<const int32_t*>(s_ep)[9];
        int ep_ks = reinterpret_cast<const int32_t*>(s_ep)[10];
        int ep_sub_g = reinterpret_cast<const int32_t*>(s_ep)[11];
        HERD_KEEP_REG_4(ep_row_base, m_rows, ep_ks, ep_sub_g);
        const float* s_xsc = reinterpret_cast<const float*>(s_ep);
        const uint32_t* s_xsu = s_ep + 4;
        const uint32_t ws_u = sm.red.sr_w[tid] + sm.red.sr_w[16 + tid] + sm.red.sr_w[32 + tid] + sm.red.sr_w[48 + tid];
        auto emit_r4 = [&](int ri, const unsigned int* sr_a) {
            const uint32_t dot_u = sr_a[tid] + sr_a[16 + tid] + sr_a[32 + tid] + sr_a[48 + tid];
            const uint32_t xsu_r = s_xsu[ri];
            int32_t sd;
            if constexpr (IS_U4) {
                sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
            } else {
                sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
            }
            partials[(size_t(ep_row_base + ri) * 4u + size_t(ep_ks)) * size_t(n_out_padded) + size_t(ep_sub_g * 16 + tid)] =
                float(sd) * s_xsc[ri];
        };
        emit_r4(0, sm.red.sr_a0);
        if (m_rows >= 2) emit_r4(1, sm.red.sr_a1);
        if (m_rows >= 3) emit_r4(2, sm.red.sr_a2);
        if (m_rows >= 4) emit_r4(3, sm.red.sr_a3);
    }
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_32x256_rN_kernel(const float* __restrict__ partials,
                                             const float* __restrict__ wd_scales,
                                             float down_out_scale, int down_n_pad,
                                             float* __restrict__ gr_lo,
                                             float* __restrict__ out_inj,
                                             bool fused_inj,
                                             const uint4* __restrict__ w_up,
                                             const float* __restrict__ wu_scales,
                                             const uint32_t* __restrict__ wu_sums,
                                             const float* __restrict__ gr_xn,
                                             float* __restrict__ out_mixed,
                                             float* __restrict__ r_io,
                                             const float* __restrict__ prev_ao,
                                             const float* __restrict__ prev_inj,
                                             float up_out_scale, int hc_lr, int rows) {
    // Grid: (64, (rows + R - 1) / R), Block: 256. R in {2, 4, 8}.
    // Wave M10-H: Drop s_lo_q[256] via 4-lane warp-shuffle word pack, union s_wmax/s_wsum (32 B),
    // and alias Phase-3 s_mix[R*32] over retired Phase-2 s_lo[R*64]!
    // Static SMEM: R=2 -> 704 B, R=4 -> 1,232 B, R=8 -> 2,288 B (~2,820 B ELF <= 3 KiB 4-Cluster cliff, 0 LMEM, 0 ATOM!).
    static_assert(R == 2 || R == 4 || R == 8);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub32 = b32 & 1;
    const int row_base = int(blockIdx.y) * R;
    const int m_rows = min(R, rows - row_base);
    const int tid = int(threadIdx.x);

    __shared__ struct {
        union {
            float s_wmax[8];
            uint32_t s_wsum[8];
        } rw;
        float s_gw[4];
        float s_ao[32];
    } prep; // 176 B
    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 32];   // R=8: 1,024 B (aliased after Phase 2 WAR sync)
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];

    // Phase 1: Per-row down-finish + SiLU + r_io update + 4-lane shuffle Compact-U8 pack into buf.s_lo[r*64..].
    // Convergent __syncthreads() OUTSIDE `if (r < m_rows)` separates prep.rw.s_wmax -> prep.rw.s_wsum and EVERY row.
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        float y = 0.0f;
        float row_amax = 0.0f;
        if (r < m_rows) {
            const int row = row_base + r;
            if constexpr (UPDATE_R) {
                if (tid < 4) prep.s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(row) * 4u + size_t(tid)] * 0.25f)));
                if (tid < 32) prep.s_ao[tid] = prev_ao[size_t(row) * 2048u + size_t(b32 * 32 + tid)];
            }
            const float* pbase = partials + size_t(row) * 4u * size_t(down_n_pad);
            auto finish_dot = [&](int mr) -> float {
                const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[1 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[2 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[3 * size_t(down_n_pad) + size_t(mr)];
                return sum4 * (wd_scales[mr] * down_out_scale);
            };
            if (b32 == 0 && fused_inj && out_inj && tid < 4) {
                out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
            }
            if (tid < hc_lr) {
                const float v = finish_dot(tid) * 0.25f;
                y = v / (1.0f + __expf(-v));
                if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
            }
            row_amax = imma_block_max_256_shfl(fabsf(y), prep.rw.s_wmax);
        }
        // Convergent WAR barrier OUTSIDE `if (r < m_rows)` before reusing prep.rw union for s_wsum!
        __syncthreads();
        if (r < m_rows) {
            const int row = row_base + r;
            if constexpr (UPDATE_R) {
                if (tid < 128) {
                    const int c = tid >> 5;
                    const int col = tid & 31;
                    const size_t r_off = (size_t(row) * 4u + size_t(c)) * 2048u + size_t(b32 * 32 + col);
                    r_io[r_off] = fmaf(prep.s_ao[col], prep.s_gw[c], r_io[r_off]);
                }
            }
            const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t u = 0u;
            if (tid < hc_lr) {
                u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
            }
            const uint32_t b0 = u & 0xFFu;
            // Use __shfl_xor_sync instead of __shfl_down_sync: mcc on mp_21 emulates __shfl_down_sync
            // with 512 B hidden SMEM (pushing R=8 to 3,332 B > 3 KiB!), while xor uses 0 B hardware butterfly
            // and for (tid & 3) == 0, tid^1 == tid+1, tid^2 == tid+2, tid^3 == tid+3 bit-identically!
            const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
            if (tid < hc_lr && (tid & 3) == 0) {
                buf.s_lo[r * 64 + (tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            const uint32_t lo_su = imma_block_sum_u_256_shfl(u, prep.rw.s_wsum);
            if (tid == 0) {
                s_lo_sc[r] = lo_sc;
                s_lo_su[r] = lo_su;
            }
        } else {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
            if (tid == 0) {
                s_lo_sc[r] = 0.0f;
                s_lo_su[r] = 0u;
            }
        }
        __syncthreads();
    }

    // Phase 2: 1-Pass shared-weight GEMV across all R rows with 0-VGPR ping-pong 2-deep prefetch.
    const int half = tid >> 7;
    const int l128 = tid & 127;
    const int loff = sub32 * 128 + l128;
    const int k4 = tid & 3;
    unsigned int aA0 = 0u, aB0 = 0u, aA1 = 0u, aB1 = 0u;
    unsigned int aA2 = 0u, aB2 = 0u, aA3 = 0u, aB3 = 0u;
    unsigned int aA4 = 0u, aB4 = 0u, aA5 = 0u, aB5 = 0u;
    unsigned int aA6 = 0u, aB6 = 0u, aA7 = 0u, aB7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const size_t step_c = 32u * size_t(k128) * 256u;
            const uint4* wpA = w_up + size_t((half * 2) * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            const uint4* wpB = wpA + step_c;
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 wA = wpA[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 wB = wpB[size_t(kt) * 256u];
                const int off = kt * 32 + k4;
                dp_u4_row(wA, buf.s_lo + 0 * 64 + off, aA0);
                dp_u4_row(wA, buf.s_lo + 1 * 64 + off, aA1);
                if constexpr (R >= 3) dp_u4_row(wA, buf.s_lo + 2 * 64 + off, aA2);
                if constexpr (R >= 4) dp_u4_row(wA, buf.s_lo + 3 * 64 + off, aA3);
                if constexpr (R >= 5) dp_u4_row(wA, buf.s_lo + 4 * 64 + off, aA4);
                if constexpr (R >= 6) dp_u4_row(wA, buf.s_lo + 5 * 64 + off, aA5);
                if constexpr (R >= 7) dp_u4_row(wA, buf.s_lo + 6 * 64 + off, aA6);
                if constexpr (R >= 8) dp_u4_row(wA, buf.s_lo + 7 * 64 + off, aA7);
                if (kt + 1 < k128) {
                    wA = wpA[size_t(kt + 1) * 256u];
                }
                dp_u4_row(wB, buf.s_lo + 0 * 64 + off, aB0);
                dp_u4_row(wB, buf.s_lo + 1 * 64 + off, aB1);
                if constexpr (R >= 3) dp_u4_row(wB, buf.s_lo + 2 * 64 + off, aB2);
                if constexpr (R >= 4) dp_u4_row(wB, buf.s_lo + 3 * 64 + off, aB3);
                if constexpr (R >= 5) dp_u4_row(wB, buf.s_lo + 4 * 64 + off, aB4);
                if constexpr (R >= 6) dp_u4_row(wB, buf.s_lo + 5 * 64 + off, aB5);
                if constexpr (R >= 7) dp_u4_row(wB, buf.s_lo + 6 * 64 + off, aB6);
                if constexpr (R >= 8) dp_u4_row(wB, buf.s_lo + 7 * 64 + off, aB7);
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const size_t step_c = 32u * size_t(k64) * 256u;
            const uint4* wpA = w_up + size_t((half * 2) * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            const uint4* wpB = wpA + step_c;
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 wA = wpA[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 wB = wpB[size_t(kt) * 256u];
                const int off = kt * 16 + k4;
                dp_u8_row(wA, buf.s_lo + 0 * 64 + off, aA0);
                dp_u8_row(wA, buf.s_lo + 1 * 64 + off, aA1);
                if constexpr (R >= 3) dp_u8_row(wA, buf.s_lo + 2 * 64 + off, aA2);
                if constexpr (R >= 4) dp_u8_row(wA, buf.s_lo + 3 * 64 + off, aA3);
                if constexpr (R >= 5) dp_u8_row(wA, buf.s_lo + 4 * 64 + off, aA4);
                if constexpr (R >= 6) dp_u8_row(wA, buf.s_lo + 5 * 64 + off, aA5);
                if constexpr (R >= 7) dp_u8_row(wA, buf.s_lo + 6 * 64 + off, aA6);
                if constexpr (R >= 8) dp_u8_row(wA, buf.s_lo + 7 * 64 + off, aA7);
                if (kt + 1 < k64) {
                    wA = wpA[size_t(kt + 1) * 256u];
                }
                dp_u8_row(wB, buf.s_lo + 0 * 64 + off, aB0);
                dp_u8_row(wB, buf.s_lo + 1 * 64 + off, aB1);
                if constexpr (R >= 3) dp_u8_row(wB, buf.s_lo + 2 * 64 + off, aB2);
                if constexpr (R >= 4) dp_u8_row(wB, buf.s_lo + 3 * 64 + off, aB3);
                if constexpr (R >= 5) dp_u8_row(wB, buf.s_lo + 4 * 64 + off, aB4);
                if constexpr (R >= 6) dp_u8_row(wB, buf.s_lo + 5 * 64 + off, aB5);
                if constexpr (R >= 7) dp_u8_row(wB, buf.s_lo + 6 * 64 + off, aB6);
                if constexpr (R >= 8) dp_u8_row(wB, buf.s_lo + 7 * 64 + off, aB7);
            }
        }
    }

    auto shfl4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
    shfl4(aA0); shfl4(aB0);
    shfl4(aA1); shfl4(aB1);
    if constexpr (R >= 3) { shfl4(aA2); shfl4(aB2); }
    if constexpr (R >= 4) { shfl4(aA3); shfl4(aB3); }
    if constexpr (R >= 5) { shfl4(aA4); shfl4(aB4); }
    if constexpr (R >= 6) { shfl4(aA5); shfl4(aB5); }
    if constexpr (R >= 7) { shfl4(aA6); shfl4(aB6); }
    if constexpr (R >= 8) { shfl4(aA7); shfl4(aB7); }

    // Convergent WAR barrier: all warps finish reading buf.s_lo before Phase 3 writes union-aliased buf.s_mix!
    __syncthreads();

    // Phase 3: Share 1 load of wu_sums/wu_scales across all R rows, then half-exchange via buf.s_mix[R*32].
    const int row32 = l128 >> 2;
    const int d = b32 * 32 + row32;
    float mh0 = 0.0f, mh1 = 0.0f, mh2 = 0.0f, mh3 = 0.0f;
    float mh4 = 0.0f, mh5 = 0.0f, mh6 = 0.0f, mh7 = 0.0f;
    if (k4 == 0) {
        const int cA = half * 2;
        const int cB = half * 2 + 1;
        const int mrA = cA * 2048 + d;
        const int mrB = cB * 2048 + d;
        const uint32_t wu_suA = wu_sums[mrA];
        const uint32_t wu_suB = wu_sums[mrB];
        const float wu_scA = wu_scales[mrA];
        const float wu_scB = wu_scales[mrB];

        auto finish_row = [&](int r, uint32_t dotA, uint32_t dotB) -> float {
            if (r >= m_rows) return 0.0f;
            const int row = row_base + r;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            float mix_half = 0.0f;
            int32_t sdA, sdB;
            if constexpr (IS_U4_UP) {
                sdA = int32_t(dotA - (wu_suA << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
                sdB = int32_t(dotB - (wu_suB << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sdA = int32_t(dotA - ((wu_suA + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
                sdB = int32_t(dotB - ((wu_suB + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gateA = float(sdA) * (wu_scA * lo_sc);
            const float xvA = gr_xn[(size_t(row) * 4u + size_t(cA)) * 2048u + size_t(d)];
            mix_half = fmaf(xvA, 1.0f / (1.0f + __expf(-gateA)), mix_half);
            const float gateB = float(sdB) * (wu_scB * lo_sc);
            const float xvB = gr_xn[(size_t(row) * 4u + size_t(cB)) * 2048u + size_t(d)];
            mix_half = fmaf(xvB, 1.0f / (1.0f + __expf(-gateB)), mix_half);
            if (half == 1) buf.s_mix[r * 32 + row32] = mix_half;
            return mix_half;
        };

        mh0 = finish_row(0, aA0, aB0);
        mh1 = finish_row(1, aA1, aB1);
        if constexpr (R >= 3) mh2 = finish_row(2, aA2, aB2);
        if constexpr (R >= 4) mh3 = finish_row(3, aA3, aB3);
        if constexpr (R >= 5) mh4 = finish_row(4, aA4, aB4);
        if constexpr (R >= 6) mh5 = finish_row(5, aA5, aB5);
        if constexpr (R >= 7) mh6 = finish_row(6, aA6, aB6);
        if constexpr (R >= 8) mh7 = finish_row(7, aA7, aB7);
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        out_mixed[size_t(row_base + 0) * 2048u + size_t(d)] = (mh0 + buf.s_mix[0 * 32 + row32]) * 0.25f;
        if (1 < m_rows) out_mixed[size_t(row_base + 1) * 2048u + size_t(d)] = (mh1 + buf.s_mix[1 * 32 + row32]) * 0.25f;
        if constexpr (R >= 3) if (2 < m_rows) out_mixed[size_t(row_base + 2) * 2048u + size_t(d)] = (mh2 + buf.s_mix[2 * 32 + row32]) * 0.25f;
        if constexpr (R >= 4) if (3 < m_rows) out_mixed[size_t(row_base + 3) * 2048u + size_t(d)] = (mh3 + buf.s_mix[3 * 32 + row32]) * 0.25f;
        if constexpr (R >= 5) if (4 < m_rows) out_mixed[size_t(row_base + 4) * 2048u + size_t(d)] = (mh4 + buf.s_mix[4 * 32 + row32]) * 0.25f;
        if constexpr (R >= 6) if (5 < m_rows) out_mixed[size_t(row_base + 5) * 2048u + size_t(d)] = (mh5 + buf.s_mix[5 * 32 + row32]) * 0.25f;
        if constexpr (R >= 7) if (6 < m_rows) out_mixed[size_t(row_base + 6) * 2048u + size_t(d)] = (mh6 + buf.s_mix[6 * 32 + row32]) * 0.25f;
        if constexpr (R >= 8) if (7 < m_rows) out_mixed[size_t(row_base + 7) * 2048u + size_t(d)] = (mh7 + buf.s_mix[7 * 32 + row32]) * 0.25f;
    }
}

// ============================================================================

// ============================================================================
// Wave CDM-6A: High-Occupancy Zero-Redundancy GR_DOWN_R8 + 128-CTA GR_UP_R8
//   - GR_DOWN: 1x moe_combine + RMSNorm + quantize (dim3(4, rows) = 16/32 CTAs,
//     eliminating 17x redundant moe_combine/RMSNorm!) -> 1x w_down read across
//     all 4 or 8 rows (dim3((n_act+15)/16, 4, 1), full uint4 ping-pong, <=48 VGPR!).
//   - GR_UP: 1x parallel finish_lo_quant (dim3(rows, 1)) -> 128-CTA 4-stream-parallel
//     up_gate_mean (dim3(128, 1) = 100% of all 128 MPs active, half accumulators,
//     full uint4 ping-pong, <=56 VGPR, 0-ULP identical ((c0+c1)+(c2+c3))*0.25f!).
// ============================================================================
static bool imma_gr_prep_0shfl_enabled() noexcept {
    return false;
}

// Wave X90: Default-OFF fail-closed toggle for float4 LD_B128 vectorized GR NOQ down (136 CTA, 25V)
// & GR up f32magic v3 (128 CTA, float4 s_lo4[128]). Strictly 0-ULP vs NOQ_SMEM4K + GR_UP_F32M_V2.
static bool imma_gr_noq_vec4_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

// Wave X100: Default-OFF fail-closed toggle for the standalone __ldg clone of the
// NOQ GR down vec4 kernel. Only the read-only activation/weight cache hints differ.
static bool imma_gr_down_ld128_cache_enabled() noexcept {
    return false;
}

// Wave X94 (Campaign 2A-PMAX): Default-OFF fail-closed toggle for GR_up partial_amax
// + 32-CTA 0-shfl fast_quant_pack_from_pmax + consumer 16-way x_part_sums epilogue (n_in=2048, rows=2).
static bool imma_gr_pmax_quant_enabled() noexcept {
    return false;
}

// Wave X100: Default-OFF fail-closed toggle for the vectorized-tail PMAX producer clone.
static bool imma_gr_pmax_tail_vec_enabled() noexcept {
    return false;
}

// Wave X107: Default-OFF fail-closed toggle for single-warp coalesced epilogue in 2xGR NOQ up (rows<=2, 0-ULP).
static bool imma_gr_up_opt_warp_enabled() noexcept {
    return false;
}

// Wave X112: Default-OFF fail-closed toggle for T97 U7 (gr_down_136_prescale + gr_up_128 U1+U2).
static bool imma_gr_down_prescale_r2_enabled() noexcept {
    return false;
}

// Wave X72: Default OFF + fail-closed 512-thread GR prep_norm_quant (1 float4/thread, <=128 B static SMEM, 0-atomic).
static bool imma_gr_prep_t512_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

union ImmaGrPrepRed256 {
    float s_f[256];
    uint32_t s_u[256];
};
struct ImmaGrPrepRedEmpty {};

__global__ void __launch_bounds__(64, 8)
imma_gr_moe_combine_only_kernel(const float* __restrict__ fo,
                                const float* __restrict__ sg,
                                const float* __restrict__ d_exp,
                                const float* __restrict__ w_moe,
                                float* __restrict__ comb_out,
                                int n_used) {
    const int chunk = int(blockIdx.x); // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..63
    const int idx0 = chunk * 128 + tid;
    const int idx1 = idx0 + 64;
    const uint32_t row_off = uint32_t(r_idx) * 2048u;
#if defined(__MUSA_ARCH__)
    const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
#else
    const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
#endif
    const float4* fo4 = reinterpret_cast<const float4*>(fo + row_off);
    float4 f0 = fo4[idx0];
    float4 f1 = fo4[idx1];
    f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
    f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
    if (n_used > 0) {
        const uint32_t first_u = uint32_t(r_idx * n_used);
        const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + size_t(first_u) * 2048u);
        float4 d0 = d4_cur[idx0];
#pragma unroll 1
        for (int k = 0; k < n_used; ++k) {
            const float wk = w_moe[size_t(first_u) + size_t(k)];
            const float4 d1 = d4_cur[idx1];
            f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
            f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
            if (k + 1 < n_used) {
                d4_cur += 512u;
                d0 = d4_cur[idx0];
            }
            f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
            f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
        }
    }
    float4* co4 = reinterpret_cast<float4*>(comb_out + row_off);
    co4[idx0] = f0;
    co4[idx1] = f1;
}

template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false, bool ZERO_SHFL = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_kernel(float* __restrict__ r_io,
                               const float* __restrict__ block_out,
                               const float* __restrict__ fo,
                               const float* __restrict__ sg,
                               const float* __restrict__ d_exp,
                               const float* __restrict__ w_moe,
                               const float* __restrict__ prev_inj,
                               const float* __restrict__ w_norm,
                               const uint16_t* __restrict__ w_smooth,
                               float* __restrict__ gr_xn,
                               float* __restrict__ comb_out,
                               uint32_t* __restrict__ seg_u32,
                               float* __restrict__ seg_sc,
                               uint32_t* __restrict__ seg_su,
                               int n_used, float eps) {
    const int ks = int(blockIdx.x);   // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..255

    // Wave X3.5 (CF-06b) + Wave X7-C: 8-CTA gr_prep is contention-free; drops s_wm[16]+barrier (-64 B SMEM, -1 barrier)
    // and uses strict serial-fmaf 2-deep d_exp software prefetch (100% 0-ULP, preserves rbuf union for cdm9g).
    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    __shared__ typename std::conditional<ZERO_SHFL, ImmaGrPrepRed256, ImmaGrPrepRedEmpty>::type s_red;

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f0, f1;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        const uint32_t row_off = uint32_t(r_idx) * 2048u;
#if defined(__MUSA_ARCH__)
        const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
#else
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
#endif
        f0 = reinterpret_cast<const float4*>(fo + row_off)[tid];
        f1 = reinterpret_cast<const float4*>(fo + row_off)[256 + tid];
        f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
        f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
        if (n_used > 0) {
            // Wave X9-A: Staggered half-step prefetch (4 live float4s vs 6 -> 53V -> <=45V 3-Wave,
            // pointer advance +=512u eliminates 64-bit offset mul, strict serial fmaf = 100% 0-ULP!).
            const uint32_t first_u = uint32_t(first);
            const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + size_t(first_u) * 2048u);
            float4 d0 = d4_cur[tid];
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = w_moe[first + size_t(k)];
                const float4 d1 = d4_cur[256 + tid];
                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
                if (k + 1 < n_used) {
                    d4_cur += 512u;
                    d0 = d4_cur[tid];
                }
                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
            }
        }
        if (ks == 0 && comb_out) {
            float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u);
            co4[tid] = f0;
            co4[256 + tid] = f1;
        }
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        const float4 r1 = r4[256 + tid];
        f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
        f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f0;
            r4[256 + tid] = f1;
        }
    } else if constexpr (WRITE_PREV) {
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
        const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
        f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f0;
            r4[256 + tid] = f1;
        }
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f0 = r4[tid];
        f1 = r4[256 + tid];
    }

    float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    if constexpr (ZERO_SHFL) {
        s_red.s_f[tid] = ss0;
        __syncthreads();
        if (tid < 8) s_wrms[tid] = imma_tree32_sum_f(s_red.s_f + tid * 32);
        __syncthreads();
        s_red.s_f[tid] = ss1;
        __syncthreads();
        if (tid < 8) s_wrms[8 + tid] = imma_tree32_sum_f(s_red.s_f + tid * 32);
        __syncthreads();
    } else {
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = ss0;
            s_wrms[8 + (tid >> 5)] = ss1;
        }
        __syncthreads();
    }
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
#if defined(__MUSA_ARCH__)
    const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
    {
        const float4 w0 = wn4[tid];
        f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
        reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
    }
    {
        const float4 w1 = wn4[256 + tid];
        f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
        reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
    }
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
        f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
        f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
    }

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    float amax;
    if constexpr (ZERO_SHFL) {
        amax = imma_block_max_256_smem(am, s_red.s_f, rbuf.wmax);
    } else {
        amax = imma_block_max_256_shfl(am, rbuf.wmax);
    }
    __syncthreads();
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    uint32_t v_lo = 0x80808080u;
    uint32_t v_hi = 0x80808080u;
    if (amax > 0.0f) {
        v_lo = pack4_u8_from_f4(f0, qinv, lsum);
        v_hi = pack4_u8_from_f4(f1, qinv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const size_t seg_idx = size_t(ks) * 8u + size_t(r_idx);
    uint32_t* dst = seg_u32 + seg_idx * 512u;
    dst[tid] = v_lo;
    dst[256 + tid] = v_hi;
    uint32_t xsu;
    if constexpr (ZERO_SHFL) {
        xsu = imma_block_sum_u_256_smem(lsum, s_red.s_u, rbuf.wsum);
    } else {
        xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
    }
    if (tid == 0) {
        seg_sc[seg_idx] = xsc;
        seg_su[seg_idx] = xsu;
    }
}

// Wave X72: 512-thread GR prep_norm_quant (1 float4/thread, 16 warps, 128 B static SMEM, 0-atomic).
// Matches 256T s_wrms[0..15] warp ordering 1:1 for 0-ULP RMSNorm/quant parity; halves per-thread live float4s.
template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false>
__global__ void __launch_bounds__(512, 2)
imma_gr_prep_norm_quant_t512_kernel(float* __restrict__ r_io,
                                    const float* __restrict__ block_out,
                                    const float* __restrict__ fo,
                                    const float* __restrict__ sg,
                                    const float* __restrict__ d_exp,
                                    const float* __restrict__ w_moe,
                                    const float* __restrict__ prev_inj,
                                    const float* __restrict__ w_norm,
                                    const uint16_t* __restrict__ w_smooth,
                                    float* __restrict__ gr_xn,
                                    float* __restrict__ comb_out,
                                    uint32_t* __restrict__ seg_u32,
                                    float* __restrict__ seg_sc,
                                    uint32_t* __restrict__ seg_su,
                                    int n_used, float eps) {
    const int ks = int(blockIdx.x);    // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..511

    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[16];
        uint32_t wsum[16];
    } rbuf;

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        const uint32_t row_off = uint32_t(r_idx) * 2048u;
#if defined(__MUSA_ARCH__)
        const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
#else
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
#endif
        f = reinterpret_cast<const float4*>(fo + row_off)[tid];
        f.x *= sgv; f.y *= sgv; f.z *= sgv; f.w *= sgv;
        if (n_used > 0) {
            const uint32_t first_u = uint32_t(first);
            const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + size_t(first_u) * 2048u);
            float4 d_cur = d4_cur[tid];
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = w_moe[first + size_t(k)];
                float4 d_nxt = d_cur;
                if (k + 1 < n_used) {
                    d4_cur += 512u;
                    d_nxt = d4_cur[tid];
                }
                f.x = fmaf(wk, d_cur.x, f.x);
                f.y = fmaf(wk, d_cur.y, f.y);
                f.z = fmaf(wk, d_cur.z, f.z);
                f.w = fmaf(wk, d_cur.w, f.w);
                d_cur = d_nxt;
            }
        }
        if (ks == 0 && comb_out) {
            reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u)[tid] = f;
        }
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        f = {fmaf(f.x, gw, r0.x), fmaf(f.y, gw, r0.y), fmaf(f.z, gw, r0.z), fmaf(f.w, gw, r0.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f;
        }
    } else if constexpr (WRITE_PREV) {
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        const float4 r0 = r4[tid];
        const float4 b0 = b4[tid];
        f = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f;
        }
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f = r4[tid];
    }

    float ss = f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 16);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    if ((tid & 31) == 0) {
        s_wrms[tid >> 5] = ss;
    }
    __syncthreads();
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
#if defined(__MUSA_ARCH__)
    const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
    const float4 w0 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u)[tid];
    f = {(f.x * inv) * w0.x, (f.y * inv) * w0.y, (f.z * inv) * w0.z, (f.w * inv) * w0.w};
    reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f;
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
        f = imma_apply_smooth_f4(f, smooth_s, tid);
    }

    const float am = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
    const float amax = imma_block_max_512_shfl(am, rbuf.wmax);
    __syncthreads();
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    uint32_t v = 0x80808080u;
    if (amax > 0.0f) {
        v = pack4_u8_from_f4(f, qinv, lsum);
    } else {
        lsum = 4u * 128u;
    }
    const size_t seg_idx = size_t(ks) * 8u + size_t(r_idx);
    seg_u32[seg_idx * 512u + size_t(tid)] = v;
    const uint32_t xsu = imma_block_sum_u_512_shfl(lsum, rbuf.wsum);
    if (tid == 0) {
        seg_sc[seg_idx] = xsc;
        seg_su[seg_idx] = xsu;
    }
}

// Wave X22-C: Single-Launch 2-Half GR Prep for rows in [9..16] (grid=(4, rows), 64 CTAs for rows=16).
// Identical 0-ULP math to imma_gr_prep_norm_quant_kernel; stores rows 0..7 in half 0 (slots 0..31)
// and rows 8..rows-1 in half 1 (slots 32..63) back-to-back so down_r8_2half reuses exact R=8 layout.
#if defined(__MUSA_BUILD__)
template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false, bool ZERO_SHFL = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_r16_kernel(float* __restrict__ r_io,
                                   const float* __restrict__ block_out,
                                   const float* __restrict__ fo,
                                   const float* __restrict__ sg,
                                   const float* __restrict__ d_exp,
                                   const float* __restrict__ w_moe,
                                   const float* __restrict__ prev_inj,
                                   const float* __restrict__ w_norm,
                                   const uint16_t* __restrict__ w_smooth,
                                   float* __restrict__ gr_xn,
                                   float* __restrict__ comb_out,
                                   uint32_t* __restrict__ seg_u32,
                                   float* __restrict__ seg_sc,
                                   uint32_t* __restrict__ seg_su,
                                   int n_used, float eps) {
    const int ks = int(blockIdx.x);   // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1 (rows in 9..16)
    const int tid = int(threadIdx.x);  // 0..255

    __shared__ float s_wrms[16];
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    // Wave X30-B: 0-shfl SMEM scratch (+1024 B when ZERO_SHFL -> raw 1,120 B, 4-Cluster safe).
    __shared__ union {
        float s256[ZERO_SHFL ? 256 : 1];
        uint32_t u256[ZERO_SHFL ? 256 : 1];
    } s_red;

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f0, f1;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        const uint32_t row_off = uint32_t(r_idx) * 2048u;
#if defined(__MUSA_ARCH__)
        const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
#else
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
#endif
        f0 = reinterpret_cast<const float4*>(fo + row_off)[tid];
        f1 = reinterpret_cast<const float4*>(fo + row_off)[256 + tid];
        f0.x *= sgv; f0.y *= sgv; f0.z *= sgv; f0.w *= sgv;
        f1.x *= sgv; f1.y *= sgv; f1.z *= sgv; f1.w *= sgv;
        if (n_used > 0) {
            const uint32_t first_u = uint32_t(first);
            const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + size_t(first_u) * 2048u);
            float4 d0 = d4_cur[tid];
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = w_moe[first + size_t(k)];
                const float4 d1 = d4_cur[256 + tid];
                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
                if (k + 1 < n_used) {
                    d4_cur += 512u;
                    d0 = d4_cur[tid];
                }
                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
            }
        }
        if (ks == 0 && comb_out) {
            float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u);
            co4[tid] = f0;
            co4[256 + tid] = f1;
        }
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        const float4 r1 = r4[256 + tid];
        f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
        f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f0;
            r4[256 + tid] = f1;
        }
    } else if constexpr (WRITE_PREV) {
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
        const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
        f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
        if constexpr (WRITE_R_INPLACE) {
            r4[tid] = f0;
            r4[256 + tid] = f1;
        }
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f0 = r4[tid];
        f1 = r4[256 + tid];
    }

    float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    if constexpr (ZERO_SHFL) {
        s_red.s256[tid] = ss0;
        __syncthreads();
        if (tid < 8) s_wrms[tid] = imma_tree32_sum_f(s_red.s256 + tid * 32);
        __syncthreads();
        s_red.s256[tid] = ss1;
        __syncthreads();
        if (tid < 8) s_wrms[8 + tid] = imma_tree32_sum_f(s_red.s256 + tid * 32);
        __syncthreads();
    } else {
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16); ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = ss0;
            s_wrms[8 + (tid >> 5)] = ss1;
        }
        __syncthreads();
    }
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
#if defined(__MUSA_ARCH__)
    const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
    {
        const float4 w0 = wn4[tid];
        f0 = {(f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w};
        reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
    }
    {
        const float4 w1 = wn4[256 + tid];
        f1 = {(f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w};
        reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
    }
    if (w_smooth) {
        const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
        f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
        f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
    }

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    float amax;
    if constexpr (ZERO_SHFL) {
        amax = imma_block_max_256_smem(am, s_red.s256, rbuf.wmax);
    } else {
        amax = imma_block_max_256_shfl(am, rbuf.wmax);
    }
    __syncthreads();
    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    uint32_t v_lo = 0x80808080u;
    uint32_t v_hi = 0x80808080u;
    if (amax > 0.0f) {
        v_lo = pack4_u8_from_f4(f0, qinv, lsum);
        v_hi = pack4_u8_from_f4(f1, qinv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    const int half = r_idx >> 3;
    const int rl = r_idx & 7;
    const size_t seg_idx = size_t(half) * 32u + size_t(ks) * 8u + size_t(rl);
    uint32_t* dst = seg_u32 + seg_idx * 512u;
    dst[tid] = v_lo;
    dst[256 + tid] = v_hi;
    uint32_t xsu;
    if constexpr (ZERO_SHFL) {
        xsu = imma_block_sum_u_256_smem(lsum, s_red.u256, rbuf.wsum);
    } else {
        xsu = imma_block_sum_u_256_shfl(lsum, rbuf.wsum);
    }
    if (tid == 0) {
        seg_sc[seg_idx] = xsc;
        seg_su[seg_idx] = xsu;
    }
}
#endif // defined(__MUSA_BUILD__)

template <int R, bool IS_U4, bool FULL_SMEM = false, bool SPLIT_SM = false, bool U2 = false, bool PF_META = false, bool EPI64 = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_rN_kernel(const uint4* __restrict__ w,
                                const uint32_t* __restrict__ seg_u32,
                                const float* __restrict__ seg_sc,
                                const uint32_t* __restrict__ seg_su,
                                float* __restrict__ partials,
                                int n_in, int n_out_padded, int rows) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[(FULL_SMEM && (R == 2 || R == 4) && !IS_U4) ? (R * 512) : 512];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ unsigned int sr_a_sep[SPLIT_SM ? (R * 64) : 1];
    __shared__ unsigned int sr_w[64];

    const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
    uint32_t xsu_pf0 = 0u, xsu_pf1 = 0u, xsu_pf2 = 0u, xsu_pf3 = 0u;
    float xsc_pf0 = 0.0f, xsc_pf1 = 0.0f, xsc_pf2 = 0.0f, xsc_pf3 = 0.0f;
    if constexpr (PF_META && R == 4 && !IS_U4) {
        if (tid < 16) {
            const size_t sc_b = size_t(ks) * 8u;
            xsu_pf0 = seg_su[sc_b + 0u]; xsc_pf0 = seg_sc[sc_b + 0u];
            xsu_pf1 = seg_su[sc_b + 1u]; xsc_pf1 = seg_sc[sc_b + 1u];
            xsu_pf2 = seg_su[sc_b + 2u]; xsc_pf2 = seg_sc[sc_b + 2u];
            xsu_pf3 = seg_su[sc_b + 3u]; xsc_pf3 = seg_sc[sc_b + 3u];
        }
    }
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]          : 0x80808080u;
            sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)]   : 0x80808080u;
        } else if constexpr (R == 3 || R == 4) {
            const int ri = tid >> 7;        // 0..1
            const int wi = tid & 127;       // 0..127
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]       : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)]   : 0x80808080u;
        } else {
            const int ri = tid >> 6;        // 0..3
            const int wi = tid & 63;        // 0..63
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    constexpr int kStride = (FULL_SMEM && (R == 2 || R == 4) && !IS_U4) ? 512 : ((R == 2) ? 256 : ((R == 3 || R == 4) ? 128 : 64));
    constexpr int kPasses = (FULL_SMEM && (R == 2 || R == 4) && !IS_U4) ? 1 : ((R == 2) ? 2 : ((R == 3 || R == 4) ? 4 : 8));

    if constexpr (FULL_SMEM && (R == 2 || R == 4) && !IS_U4) {
        const uint4* seg_u4 = reinterpret_cast<const uint4*>(seg_base);
        uint4* sx_u4 = reinterpret_cast<uint4*>(sm.sx);
        const int r0 = tid >> 7;
        const int c0 = tid & 127;
        sx_u4[r0 * 128 + c0] = seg_u4[r0 * 128 + c0];
        if constexpr (R == 4) {
            sx_u4[(r0 + 2) * 128 + c0] = seg_u4[(r0 + 2) * 128 + c0];
        }
    } else {
        load_chunk(0);
    }
    __syncthreads();

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses; // 4 for R=4, 2 for R=8
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            if constexpr (R >= 3) {
                acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
            }
            if constexpr (R >= 4) {
                acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
                acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
                acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
                acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            if constexpr (R >= 3) {
                acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
            }
            if constexpr (R >= 4) {
                acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
            }
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        uint4 wv = (k_sub < k_p) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 4 < k_p) {
                    wp += 1024u;
                    wv_nxt = wp[0];
                } else if (p + 1 < kPasses) {
                    wp += size_t(k_p + k_sub - kt) * 256u;
                    wv_nxt = wp[0];
                }
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp0 + 0);
                dp_u4_w(wv.y, xp0 + 8);
                dp_u4_w(wv.z, xp0 + 16);
                dp_u4_w(wv.w, xp0 + 24);
                wv = wv_nxt;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_p = k64_seg / kPasses; // 8 for R=4, 4 for R=8
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            if constexpr (R >= 3) {
                acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
            }
            if constexpr (R >= 4) {
                acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            }
            if constexpr (R == 8) {
                acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        uint4 wv = wp[0];
        if constexpr (FULL_SMEM && (R == 2 || R == 4) && !IS_U4) {
            if constexpr (U2 && R == 4) {
#pragma unroll 2
                for (int kt = k_sub; kt < k64_seg; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k64_seg) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_w(wv.x, xp0 + 0);
                    dp_u8_w(wv.y, xp0 + 4);
                    dp_u8_w(wv.z, xp0 + 8);
                    dp_u8_w(wv.w, xp0 + 12);
                    wv = wv_nxt;
                }
            } else {
#pragma unroll 1
            for (int kt = k_sub; kt < k64_seg; kt += 4) {
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 4 < k64_seg) {
                    wp += 1024u;
                    wv_nxt = wp[0];
                }
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                dp_u8_w(wv.x, xp0 + 0);
                dp_u8_w(wv.y, xp0 + 4);
                dp_u8_w(wv.z, xp0 + 8);
                dp_u8_w(wv.w, xp0 + 12);
                wv = wv_nxt;
            }
            }
        } else {
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (kt + 4 < k_p) {
                        wp += 1024u;
                        wv_nxt = wp[0];
                    } else if (p + 1 < kPasses) {
                        wp += size_t(k_p + k_sub - kt) * 256u;
                        wv_nxt = wp[0];
                    }
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_w(wv.x, xp0 + 0);
                    dp_u8_w(wv.y, xp0 + 4);
                    dp_u8_w(wv.z, xp0 + 8);
                    dp_u8_w(wv.w, xp0 + 12);
                    wv = wv_nxt;
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(p + 1);
                    __syncthreads();
                }
            }
        }
    }

    if constexpr (!SPLIT_SM) { __syncthreads(); } // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }
    if constexpr (R == 3) { imma_reduce4_u32_smem(acc2, sm.sx); }
    imma_reduce4_u32_smem(wsum, sm.sx);

    unsigned int* sr_a_ptr = SPLIT_SM ? sr_a_sep : &sm.sr_a[0][0];
    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sr_a_ptr[0 * 64 + rslot] = acc0;
        sr_a_ptr[1 * 64 + rslot] = acc1;
        if constexpr (R >= 3) {
            sr_a_ptr[2 * 64 + rslot] = acc2;
        }
        if constexpr (R >= 4) {
            sr_a_ptr[3 * 64 + rslot] = acc3;
        }
        if constexpr (R == 8) {
            sr_a_ptr[4 * 64 + rslot] = acc4;
            sr_a_ptr[5 * 64 + rslot] = acc5;
            sr_a_ptr[6 * 64 + rslot] = acc6;
            sr_a_ptr[7 * 64 + rslot] = acc7;
        }
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if constexpr (EPI64 && R == 4 && !IS_U4) {
        if (tid < 64) {
            const int c = tid & 15;
            const int ri = tid >> 4;
            const uint32_t ws_u = sr_w[c] + sr_w[16 + c] + sr_w[32 + c] + sr_w[48 + c];
            if (ri < rows) {
                const uint32_t dot_u = sr_a_ptr[ri * 64 + c] + sr_a_ptr[ri * 64 + 16 + c]
                                     + sr_a_ptr[ri * 64 + 32 + c] + sr_a_ptr[ri * 64 + 48 + c];
                const uint32_t xsu_r = seg_su[size_t(ks) * 8u + size_t(ri)];
                const float xsc_r = seg_sc[size_t(ks) * 8u + size_t(ri)];
                const int32_t sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + c)] =
                    float(sd) * xsc_r;
            }
        }
    } else if (tid < 16) {
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
        const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                const uint32_t dot_u = sr_a_ptr[ri * 64 + tid] + sr_a_ptr[ri * 64 + 16 + tid]
                                     + sr_a_ptr[ri * 64 + 32 + tid] + sr_a_ptr[ri * 64 + 48 + tid];
                uint32_t xsu_r;
                float xsc_r;
                if constexpr (PF_META && R == 4 && !IS_U4) {
                    xsu_r = (ri == 0) ? xsu_pf0 : ((ri == 1) ? xsu_pf1 : ((ri == 2) ? xsu_pf2 : xsu_pf3));
                    xsc_r = (ri == 0) ? xsc_pf0 : ((ri == 1) ? xsc_pf1 : ((ri == 2) ? xsc_pf2 : xsc_pf3));
                } else {
                    xsu_r = seg_su[sc_base + size_t(ri)];
                    xsc_r = seg_sc[sc_base + size_t(ri)];
                }
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                    float(sd) * xsc_r;
            }
        }
    }
}

// Wave X22-C: Single-Launch 2-Half GR Down Prequant for rows in [9..16] (grid=((n_act+15)/16, 4), 256T).
// Runs an unrolled-1 outer 2-half loop reusing the exact R=8 8-accumulator / 2,304 B 4-Cluster SMEM body
// so half 1 hits L1/SLC-hot weight tiles (32 KiB U8 / 16 KiB U4 per CTA) with 0-ULP equivalence & 0 __shfl.
