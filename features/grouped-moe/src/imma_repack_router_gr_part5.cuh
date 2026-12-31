template <bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_prescale_r2_kernel(const float* __restrict__ partials,
                                                                const float* __restrict__ wd_scales,
                                                                float down_out_scale, int down_n_pad,
                                                                float* __restrict__ gr_lo,
                                                                float* __restrict__ out_inj, bool fused_inj,
                                                                const uint4* __restrict__ w_up,
                                                                const float* __restrict__ wu_scales,
                                                                float up_out_scale,
                                                                const float* __restrict__ gr_xn,
                                                                float* __restrict__ out_mixed,
                                                                float* __restrict__ r_io,
                                                                const float* __restrict__ prev_ao,
                                                                const float* __restrict__ prev_inj,
                                                                int hc_lr, int rows) {
    (void)wd_scales;
    (void)down_out_scale;
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ float4 s_lo4[128];
    __shared__ float s_mix[128];
    float* s_lo = reinterpret_cast<float*>(s_lo4);

    {
        const float* p0 = partials;
        const float s0 = (p0[tid] + p0[down_n_pad + tid])
                       + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid]);
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(down_n_pad);
            const float s1 = (p1[tid] + p1[down_n_pad + tid])
                           + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid]);
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[tid] = y0;
                if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r = tid >> 2;
                const int j = tid & 3;
                if (r < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r) * 4u + size_t(j)] = sum4 * 4.0f;
            }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < rows) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    const int k64 = hc_lr >> 6;
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
    auto f32_u8_4v = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const float4* x0 = s_lo4 + kt * 16 + k4;
        const float4* x1 = x0 + 64;
        f32_u8_4v(w_cur.x, x0[0],  x1[0]);
        f32_u8_4v(w_cur.y, x0[4],  x1[4]);
        f32_u8_4v(w_cur.z, x0[8],  x1[8]);
        f32_u8_4v(w_cur.w, x0[12], x1[12]);
        w_cur = w_nxt;
    }
    __syncthreads();
    s_lo[tid] = a0;
    s_lo[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const float s0_r = (s_lo[tid] + s_lo[tid + 1]) + (s_lo[tid + 2] + s_lo[tid + 3]);
        const float s1_r = (s_lo[256 + tid] + s_lo[256 + tid + 1]) + (s_lo[256 + tid + 2] + s_lo[256 + tid + 3]);
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        s_mix[row16 * 4 + c] = gr_xn[size_t(c) * 2048u + size_t(d)] * sig0;
        if (rows > 1) {
            s_mix[(16 + row16) * 4 + c] = gr_xn[(4u + size_t(c)) * 2048u + size_t(d)] * sig1;
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r < rows) {
                const float* m4 = &s_mix[(r * 16 + row16) * 4];
                out_mixed[size_t(r) * 2048u + size_t(d)] = ((m4[0] + m4[1]) + (m4[2] + m4[3])) * 0.25f;
            }
        }
    }
}

// Campaign 3: Standalone O-24 R=3/4 float4-vectorized GR up f32magic v3 (!IS_U4_UP, grid=(128, 2) x 256T).
// Preserves 2,048 B SMEM (<=3,072 B) and ~33V, 0-atomic, priv=0.
template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_r34_kernel(const float* __restrict__ partials,
                                                const float* __restrict__ wd_scales,
                                                float down_out_scale, int down_n_pad,
                                                float* __restrict__ gr_lo,
                                                float* __restrict__ out_inj, bool fused_inj,
                                                const uint4* __restrict__ w_up,
                                                const float* __restrict__ wu_scales,
                                                float up_out_scale,
                                                const float* __restrict__ gr_xn,
                                                float* __restrict__ out_mixed,
                                                float* __restrict__ r_io,
                                                const float* __restrict__ prev_ao,
                                                const float* __restrict__ prev_inj,
                                                int hc_lr, int rows) {
    const int b16 = int(blockIdx.x);
    const int r_base = int(blockIdx.y) * 2;
    if (r_base >= rows) return;
    const bool has_r1 = (r_base + 1) < rows;
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        float s_lo[512];
        float s_mix[128];
    } buf; // 2,048 B

    {
        const float wd_sc = wd_scales[tid] * down_out_scale * 0.25f;
        const float* p0 = partials + size_t(r_base) * 4u * size_t(down_n_pad);
        const float s0 = ((p0[tid] + p0[down_n_pad + tid])
                        + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        buf.s_lo[tid] = y0;
        float y1 = 0.0f;
        if (has_r1) {
            const float* p1 = partials + size_t(r_base + 1) * 4u * size_t(down_n_pad);
            const float s1 = ((p1[tid] + p1[down_n_pad + tid])
                            + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        buf.s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[size_t(r_base) * size_t(hc_lr) + size_t(tid)] = y0;
                if (has_r1) gr_lo[size_t(r_base + 1) * size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r_loc = tid >> 2;
                const int j = tid & 3;
                const int r_abs = r_base + r_loc;
                if (r_abs < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r_abs) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r_abs) * 4u + size_t(j)] = sum4 * (wd_scales[mr] * down_out_scale);
                }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < 2) {
            const int r_abs = r_base + k4;
            if (r_abs < rows) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_abs) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_abs) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(r_abs) * 2048u + size_t(d)];
                const size_t r_off = (size_t(r_abs) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7; // 2
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
        auto f32_u4_4 = [&](uint32_t ww, const float* x0, const float* x1) {
            const float w0 = imma_u4_to_f32_magic(ww);
            const float w1 = imma_u4_to_f32_magic(ww >> 8);
            const float w2 = imma_u4_to_f32_magic(ww >> 16);
            const float w3 = imma_u4_to_f32_magic(ww >> 24);
            a0 = fmaf(w0, x0[0], a0); a1 = fmaf(w0, x1[0], a1);
            a0 = fmaf(w1, x0[1], a0); a1 = fmaf(w1, x1[1], a1);
            a0 = fmaf(w2, x0[2], a0); a1 = fmaf(w2, x1[2], a1);
            a0 = fmaf(w3, x0[3], a0); a1 = fmaf(w3, x1[3], a1);
        };
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int off = kt * 128 + k4 * 4;
            const float* x0 = buf.s_lo + off;
            const float* x1 = buf.s_lo + 256 + off;
            f32_u4_4(w_cur.x & 0x0F0F0F0Fu,        x0 + 0,   x1 + 0);
            f32_u4_4((w_cur.x >> 4) & 0x0F0F0F0Fu, x0 + 16,  x1 + 16);
            f32_u4_4(w_cur.y & 0x0F0F0F0Fu,        x0 + 32,  x1 + 32);
            f32_u4_4((w_cur.y >> 4) & 0x0F0F0F0Fu, x0 + 48,  x1 + 48);
            f32_u4_4(w_cur.z & 0x0F0F0F0Fu,        x0 + 64,  x1 + 64);
            f32_u4_4((w_cur.z >> 4) & 0x0F0F0F0Fu, x0 + 80,  x1 + 80);
            f32_u4_4(w_cur.w & 0x0F0F0F0Fu,        x0 + 96,  x1 + 96);
            f32_u4_4((w_cur.w >> 4) & 0x0F0F0F0Fu, x0 + 112, x1 + 112);
            w_cur = w_nxt;
        }
    } else {
        const int k64 = hc_lr >> 6; // 4
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
        auto f32_u8_4 = [&](uint32_t ww, const float* x0, const float* x1) {
            const float w0 = imma_u8_to_f32_magic(ww);
            const float w1 = imma_u8_to_f32_magic(ww >> 8);
            const float w2 = imma_u8_to_f32_magic(ww >> 16);
            const float w3 = imma_u8_to_f32_magic(ww >> 24);
            a0 = fmaf(w0, x0[0], a0); a1 = fmaf(w0, x1[0], a1);
            a0 = fmaf(w1, x0[1], a0); a1 = fmaf(w1, x1[1], a1);
            a0 = fmaf(w2, x0[2], a0); a1 = fmaf(w2, x1[2], a1);
            a0 = fmaf(w3, x0[3], a0); a1 = fmaf(w3, x1[3], a1);
        };
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k64; ++kt) {
            const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int off = kt * 64 + k4 * 4;
            const float* x0 = buf.s_lo + off;
            const float* x1 = buf.s_lo + 256 + off;
            f32_u8_4(w_cur.x, x0 + 0,  x1 + 0);
            f32_u8_4(w_cur.y, x0 + 16, x1 + 16);
            f32_u8_4(w_cur.z, x0 + 32, x1 + 32);
            f32_u8_4(w_cur.w, x0 + 48, x1 + 48);
            w_cur = w_nxt;
        }
    }
    __syncthreads();
    buf.s_lo[tid] = a0;
    buf.s_lo[256 + tid] = a1;
    __syncthreads();
    float s0_r = 0.0f, s1_r = 0.0f;
    if (k4 == 0) {
        s0_r = (buf.s_lo[tid] + buf.s_lo[tid + 1]) + (buf.s_lo[tid + 2] + buf.s_lo[tid + 3]);
        s1_r = (buf.s_lo[256 + tid] + buf.s_lo[256 + tid + 1]) + (buf.s_lo[256 + tid + 2] + buf.s_lo[256 + tid + 3]);
    }
    __syncthreads();
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        if ((c & 1) == 0) {
            buf.s_mix[row16 * 4 + c] = fmaf(gr_xn[(size_t(r_base) * 4u + size_t(c)) * 2048u + size_t(d)], sig0, 0.0f);
            if (has_r1) {
                buf.s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(size_t(r_base + 1) * 4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            buf.s_mix[row16 * 4 + c] = sig0;
            if (has_r1) buf.s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int r_abs = r_base + r;
            if (r_abs < rows) {
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r_abs) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r_abs) * 4u + 3u) * 2048u + size_t(d)];
                out_mixed[size_t(r_abs) * 2048u + size_t(d)] = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
            }
        }
    }
}

// Wave X94 (Campaign 2A-PMAX): Standalone O-24 clone of imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel
// that also reduces per-CTA (16-elem) partial_amax[rows][128] into already-free s_lo (0 extra SMEM, 0 shfl, 0 atomic).
template <bool UPDATE_R, bool OPT_WARP = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_r2_kernel(const float* __restrict__ partials,
                                                            const float* __restrict__ wd_scales,
                                                            float down_out_scale, int down_n_pad,
                                                            float* __restrict__ gr_lo,
                                                            float* __restrict__ out_inj, bool fused_inj,
                                                            const uint4* __restrict__ w_up,
                                                            const float* __restrict__ wu_scales,
                                                            float up_out_scale,
                                                            const float* __restrict__ gr_xn,
                                                            float* __restrict__ out_mixed,
                                                            float* __restrict__ r_io,
                                                            const float* __restrict__ prev_ao,
                                                            const float* __restrict__ prev_inj,
                                                            int hc_lr, int rows,
                                                            float* __restrict__ partial_amax) {
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ float4 s_lo4[128]; // 2,048 B: aligned for float4 vector SMEM reads!
    __shared__ float s_mix[128];  // 512 B -> total raw SMEM = 2,560 B (<= 3,072 B!)
    float* s_lo = reinterpret_cast<float*>(s_lo4);

    {
        const float wd_sc = wd_scales[tid] * down_out_scale * 0.25f;
        const float* p0 = partials;
        const float s0 = ((p0[tid] + p0[down_n_pad + tid])
                        + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(down_n_pad);
            const float s1 = ((p1[tid] + p1[down_n_pad + tid])
                            + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[tid] = y0;
                if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r = tid >> 2;
                const int j = tid & 3;
                if (r < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r) * 4u + size_t(j)] = sum4 * (wd_scales[mr] * down_out_scale);
                }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < rows) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    const int k64 = hc_lr >> 6; // 4
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
    auto f32_u8_4v = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const float4* x0 = s_lo4 + kt * 16 + k4;
        const float4* x1 = x0 + 64;
        f32_u8_4v(w_cur.x, x0[0],  x1[0]);
        f32_u8_4v(w_cur.y, x0[4],  x1[4]);
        f32_u8_4v(w_cur.z, x0[8],  x1[8]);
        f32_u8_4v(w_cur.w, x0[12], x1[12]);
        w_cur = w_nxt;
    }
    __syncthreads();
    s_lo[tid] = a0;
    s_lo[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const float s0_r = (s_lo[tid] + s_lo[tid + 1]) + (s_lo[tid + 2] + s_lo[tid + 3]);
        const float s1_r = (s_lo[256 + tid] + s_lo[256 + tid + 1]) + (s_lo[256 + tid + 2] + s_lo[256 + tid + 3]);
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        if ((c & 1) == 0) {
            s_mix[row16 * 4 + c] = fmaf(gr_xn[size_t(c) * 2048u + size_t(d)], sig0, 0.0f);
            if (rows > 1) {
                s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            s_mix[row16 * 4 + c] = sig0;
            if (rows > 1) s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if constexpr (OPT_WARP) {
        if (tid < 32) {
            const int r = tid >> 4;
            if (r < rows) {
                const int r16 = tid & 15;
                const int od = b16 * 16 + r16;
                const float* m4 = &s_mix[(r * 16 + r16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(od)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(od)];
                const float val = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
                out_mixed[size_t(r) * 2048u + size_t(od)] = val;
                s_lo[tid] = fabsf(val);
            }
        }
    } else if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r < rows) {
                const float* m4 = &s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float val = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
                out_mixed[size_t(r) * 2048u + size_t(d)] = val;
                s_lo[r * 16 + row16] = fabsf(val);
            }
        }
    }
    __syncthreads();
    if (tid < rows) {
        const float* pm = s_lo + tid * 16;
        float mx = pm[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) mx = fmaxf(mx, pm[i]);
        partial_amax[size_t(tid) * 128u + size_t(b16)] = mx;
    }
}

// Wave X100: Standalone O-24 clone of the PMAX producer with independent vector-tail staging.
// The final fabs values use s_pmax4 instead of aliasing s_lo; the tail reduction reads four
// float4 values per row. The extra tail barrier deliberately remains to isolate one variable.
template <bool UPDATE_R, bool OPT_WARP = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_vec_r2_kernel(const float* __restrict__ partials,
                                                                const float* __restrict__ wd_scales,
                                                                float down_out_scale, int down_n_pad,
                                                                float* __restrict__ gr_lo,
                                                                float* __restrict__ out_inj, bool fused_inj,
                                                                const uint4* __restrict__ w_up,
                                                                const float* __restrict__ wu_scales,
                                                                float up_out_scale,
                                                                const float* __restrict__ gr_xn,
                                                                float* __restrict__ out_mixed,
                                                                float* __restrict__ r_io,
                                                                const float* __restrict__ prev_ao,
                                                                const float* __restrict__ prev_inj,
                                                                int hc_lr, int rows,
                                                                float* __restrict__ partial_amax) {
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ float4 s_lo4[128];  // 2,048 B
    __shared__ float s_mix[128];   // 512 B
    __shared__ float4 s_pmax4[8];  // 128 B -> total raw SMEM = 2,688 B
    float* s_lo = reinterpret_cast<float*>(s_lo4);
    float* s_pmax = reinterpret_cast<float*>(s_pmax4);

    {
        const float wd_sc = wd_scales[tid] * down_out_scale * 0.25f;
        const float* p0 = partials;
        const float s0 = ((p0[tid] + p0[down_n_pad + tid])
                        + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(down_n_pad);
            const float s1 = ((p1[tid] + p1[down_n_pad + tid])
                            + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[tid] = y0;
                if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r = tid >> 2;
                const int j = tid & 3;
                if (r < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r) * 4u + size_t(j)] = sum4 * (wd_scales[mr] * down_out_scale);
                }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < rows) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    const int k64 = hc_lr >> 6; // 4
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
    auto f32_u8_4v = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const float4* x0 = s_lo4 + kt * 16 + k4;
        const float4* x1 = x0 + 64;
        f32_u8_4v(w_cur.x, x0[0],  x1[0]);
        f32_u8_4v(w_cur.y, x0[4],  x1[4]);
        f32_u8_4v(w_cur.z, x0[8],  x1[8]);
        f32_u8_4v(w_cur.w, x0[12], x1[12]);
        w_cur = w_nxt;
    }
    __syncthreads();
    s_lo[tid] = a0;
    s_lo[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const float s0_r = (s_lo[tid] + s_lo[tid + 1]) + (s_lo[tid + 2] + s_lo[tid + 3]);
        const float s1_r = (s_lo[256 + tid] + s_lo[256 + tid + 1]) + (s_lo[256 + tid + 2] + s_lo[256 + tid + 3]);
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        if ((c & 1) == 0) {
            s_mix[row16 * 4 + c] = fmaf(gr_xn[size_t(c) * 2048u + size_t(d)], sig0, 0.0f);
            if (rows > 1) {
                s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            s_mix[row16 * 4 + c] = sig0;
            if (rows > 1) s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if constexpr (OPT_WARP) {
        if (tid < 32) {
            const int r = tid >> 4;
            if (r < rows) {
                const int r16 = tid & 15;
                const int od = b16 * 16 + r16;
                const float* m4 = &s_mix[(r * 16 + r16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(od)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(od)];
                const float val = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
                out_mixed[size_t(r) * 2048u + size_t(od)] = val;
                s_pmax[tid] = fabsf(val);
            }
        }
    } else if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r < rows) {
                const float* m4 = &s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float val = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
                out_mixed[size_t(r) * 2048u + size_t(d)] = val;
                s_pmax[r * 16 + row16] = fabsf(val);
            }
        }
    }
    __syncthreads();
    if (tid < rows) {
        const float4* pm4 = s_pmax4 + tid * 4;
        const float4 q0 = pm4[0];
        const float4 q1 = pm4[1];
        const float4 q2 = pm4[2];
        const float4 q3 = pm4[3];
        float mx = fmaxf(fmaxf(q0.x, q0.y), fmaxf(q0.z, q0.w));
        mx = fmaxf(mx, fmaxf(fmaxf(q1.x, q1.y), fmaxf(q1.z, q1.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(q2.x, q2.y), fmaxf(q2.z, q2.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(q3.x, q3.y), fmaxf(q3.z, q3.w)));
        partial_amax[size_t(tid) * 128u + size_t(b16)] = mx;
    }
}

// Wave X94 (Campaign 2A-PMAX): 32-CTA (16 x 2) x 64T high-occupancy 0-shfl pack kernel for n_in=2048, rows=2.
// Strict 0-ULP: reduces partial_amax[r][0..127] via SMEM tree, packs 32 float4/CTA -> x_u32, writes x_part_sums[r][0..15].
__global__ void __launch_bounds__(64, 4)
fast_quant_pack_from_pmax_32cta_r2_kernel(const float* __restrict__ x,
                                          const float* __restrict__ partial_amax,
                                          uint32_t* __restrict__ x_u32,
                                          float* __restrict__ x_scales,
                                          uint32_t* __restrict__ x_part_sums) {
    const int bx = int(blockIdx.x);   // 0..15 (128 floats = 32 float4 per CTA)
    const int r  = int(blockIdx.y);   // 0..1
    const int tid = int(threadIdx.x); // 0..63

    __shared__ float s_pmax[64];
    __shared__ uint32_t s_sum[32];

    const float* pm = partial_amax + size_t(r) * 128u;
    s_pmax[tid] = fmaxf(pm[tid], pm[tid + 64]);
    __syncthreads();
    if (tid < 32) s_pmax[tid] = fmaxf(s_pmax[tid], s_pmax[tid + 32]);
    __syncthreads();
    if (tid < 16) s_pmax[tid] = fmaxf(s_pmax[tid], s_pmax[tid + 16]);
    __syncthreads();
    if (tid < 8)  s_pmax[tid] = fmaxf(s_pmax[tid], s_pmax[tid + 8]);
    __syncthreads();
    if (tid < 4)  s_pmax[tid] = fmaxf(s_pmax[tid], s_pmax[tid + 4]);
    __syncthreads();
    if (tid < 2)  s_pmax[tid] = fmaxf(s_pmax[tid], s_pmax[tid + 2]);
    __syncthreads();
    if (tid == 0) s_pmax[0]   = fmaxf(s_pmax[0],   s_pmax[1]);
    __syncthreads();

    const float row_amax = s_pmax[0];
    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (bx == 0 && tid == 0) {
        x_scales[r] = scale;
    }

    if (tid < 32) {
        const size_t w_idx = size_t(bx) * 32u + size_t(tid);
        uint32_t lsum = 0u;
        uint32_t packed = 0x80808080u;
        if (row_amax > 0.0f) {
            const float4 v = reinterpret_cast<const float4*>(x + size_t(r) * 2048u)[w_idx];
            packed = pack4_u8_from_f4(v, inv, lsum);
        } else {
            lsum = 4u * 128u;
        }
        x_u32[size_t(r) * 512u + w_idx] = packed;
        s_sum[tid] = lsum;
    }
    __syncthreads();
    if (tid < 16) s_sum[tid] += s_sum[tid + 16];
    __syncthreads();
    if (tid < 8)  s_sum[tid] += s_sum[tid + 8];
    __syncthreads();
    if (tid < 4)  s_sum[tid] += s_sum[tid + 4];
    __syncthreads();
    if (tid < 2)  s_sum[tid] += s_sum[tid + 2];
    __syncthreads();
    if (tid == 0) {
        x_part_sums[size_t(r) * 16u + size_t(bx)] = s_sum[0] + s_sum[1];
    }
}

// Wave X84: Zero-s_qa, 1-fewer-barrier exact 0-ULP optimization of imma_gr_up_gate_mean_128cta_f32magic_r2_kernel.
// Separates s_lo[512] (2,048 B) and s_mix[128] (512 B) so raw SMEM = 2,580 B <= 3,072 B (0-shfl, no 512 B mutex),
// removing the union WAR barrier before writing s_mix and dead s_qa[16] (64 B).
template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_v2_r2_kernel(const float* __restrict__ partials,
                                                  const float* __restrict__ wd_scales,
                                                  float down_out_scale, int down_n_pad,
                                                  float* __restrict__ gr_lo,
                                                  float* __restrict__ out_inj, bool fused_inj,
                                                  const uint4* __restrict__ w_up,
                                                  const float* __restrict__ wu_scales,
                                                  float up_out_scale,
                                                  const float* __restrict__ gr_xn,
                                                  float* __restrict__ out_mixed,
                                                  float* __restrict__ r_io,
                                                  const float* __restrict__ prev_ao,
                                                  const float* __restrict__ prev_inj,
                                                  int hc_lr, int rows) {
    static_assert(!IS_U4_UP, "imma_gr_up_gate_mean_128cta_f32magic_v2_r2_kernel only implements !IS_U4_UP");
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;
    const int l64 = tid & 63;
    const int row16 = l64 >> 2;
    const int k4 = l64 & 3;
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ float s_lo[512]; // strictly 2,048 B (no s_qa[16], no s_mix union!)

    // 1 thread/elem over hc_lr==256
    {
        const float wd_sc = wd_scales[tid] * down_out_scale * 0.25f;
        const float* p0 = partials;
        const float s0 = ((p0[tid] + p0[down_n_pad + tid])
                        + (p0[2 * down_n_pad + tid] + p0[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
        const float y0 = s0 * herd::musa_math::sigmoidf_fast(s0);
#else
        const float y0 = s0 / (1.0f + __expf(-s0));
#endif
        s_lo[tid] = y0;
        float y1 = 0.0f;
        if (rows > 1) {
            const float* p1 = partials + 4u * size_t(down_n_pad);
            const float s1 = ((p1[tid] + p1[down_n_pad + tid])
                            + (p1[2 * down_n_pad + tid] + p1[3 * down_n_pad + tid])) * wd_sc;
#if defined(__MUSA_ARCH__)
            y1 = s1 * herd::musa_math::sigmoidf_fast(s1);
#else
            y1 = s1 / (1.0f + __expf(-s1));
#endif
        }
        s_lo[256 + tid] = y1;
        if (b16 == 0) {
            if (gr_lo) {
                gr_lo[tid] = y0;
                if (rows > 1) gr_lo[size_t(hc_lr) + size_t(tid)] = y1;
            }
            if (fused_inj && out_inj && tid < 8) {
                const int r = tid >> 2;
                const int j = tid & 3;
                if (r < rows) {
                    const int mr = hc_lr + j;
                    const float* pr = partials + size_t(r) * 4u * size_t(down_n_pad);
                    const float sum4 = (pr[mr] + pr[down_n_pad + mr])
                                     + (pr[2 * down_n_pad + mr] + pr[3 * down_n_pad + mr]);
                    out_inj[size_t(r) * 4u + size_t(j)] = sum4 * (wd_scales[mr] * down_out_scale);
                }
            }
        }
    }
    if constexpr (UPDATE_R) {
        if (k4 < rows) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (!IS_U4_UP) {
        const int k64 = hc_lr >> 6; // 4
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
        auto f32_u8_4 = [&](uint32_t ww, const float* x0, const float* x1) {
            const float w0 = imma_u8_to_f32_magic(ww);
            const float w1 = imma_u8_to_f32_magic(ww >> 8);
            const float w2 = imma_u8_to_f32_magic(ww >> 16);
            const float w3 = imma_u8_to_f32_magic(ww >> 24);
            a0 = fmaf(w0, x0[0], a0); a1 = fmaf(w0, x1[0], a1);
            a0 = fmaf(w1, x0[1], a0); a1 = fmaf(w1, x1[1], a1);
            a0 = fmaf(w2, x0[2], a0); a1 = fmaf(w2, x1[2], a1);
            a0 = fmaf(w3, x0[3], a0); a1 = fmaf(w3, x1[3], a1);
        };
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < k64; ++kt) {
            const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int off = kt * 64 + k4 * 4;
            const float* x0 = s_lo + off;
            const float* x1 = s_lo + 256 + off;
            f32_u8_4(w_cur.x, x0 + 0,  x1 + 0);
            f32_u8_4(w_cur.y, x0 + 16, x1 + 16);
            f32_u8_4(w_cur.z, x0 + 32, x1 + 32);
            f32_u8_4(w_cur.w, x0 + 48, x1 + 48);
            w_cur = w_nxt;
        }
    }
    __shared__ float s_mix[128]; // 512 B -> total raw SMEM = 2,580 B (<< 3,072 B 8-CTA/MP cliff!)
    __syncthreads();
    s_lo[tid] = a0;
    s_lo[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const float s0_r = (s_lo[tid] + s_lo[tid + 1]) + (s_lo[tid + 2] + s_lo[tid + 3]);
        const float s1_r = (s_lo[256 + tid] + s_lo[256 + tid + 1]) + (s_lo[256 + tid + 2] + s_lo[256 + tid + 3]);
        const int mr = c * 2048 + d;
        const float wu_sc = wu_scales[mr] * up_out_scale;
#if defined(__MUSA_ARCH__)
        const float sig0 = herd::musa_math::sigmoidf_fast(s0_r * wu_sc);
        const float sig1 = herd::musa_math::sigmoidf_fast(s1_r * wu_sc);
#else
        const float sig0 = 1.0f / (1.0f + __expf(-(s0_r * wu_sc)));
        const float sig1 = 1.0f / (1.0f + __expf(-(s1_r * wu_sc)));
#endif
        if ((c & 1) == 0) {
            s_mix[row16 * 4 + c] = fmaf(gr_xn[size_t(c) * 2048u + size_t(d)], sig0, 0.0f);
            if (rows > 1) {
                s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            s_mix[row16 * 4 + c] = sig0;
            if (rows > 1) s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r < rows) {
                const float* m4 = &s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                out_mixed[size_t(r) * 2048u + size_t(d)] = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
            }
        }
    }
}

template <int R, bool IS_U4_UP, bool UPDATE_R, int CTAS>
__global__ void __launch_bounds__((CTAS == 256) ? 128 : 64, 4)
imma_gr_up_gate_mean_ncta_rN_kernel(const uint32_t* __restrict__ lo_u32,
                                    const float* __restrict__ lo_sc_in,
                                    const uint32_t* __restrict__ lo_su_in,
                                    const uint4* __restrict__ w_up,
                                    const float* __restrict__ wu_scales,
                                    const uint32_t* __restrict__ wu_sums,
                                    const float* __restrict__ gr_xn,
                                    float* __restrict__ out_mixed,
                                    float* __restrict__ r_io,
                                    const float* __restrict__ prev_ao,
                                    const float* __restrict__ prev_inj,
                                    int hc_lr, int rows) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    static_assert(CTAS == 256 || CTAS == 512);
    constexpr int BLOCK_T = (CTAS == 256) ? 128 : 64;
    constexpr int ROWS_PER_CTA = (CTAS == 256) ? 8 : 4;
    constexpr int L_SHIFT = (CTAS == 256) ? 5 : 4;
    constexpr int L_MASK = (CTAS == 256) ? 31 : 15;
    constexpr int SUB_SHIFT = (CTAS == 256) ? 3 : 4;
    constexpr int SUB_MASK = (CTAS == 256) ? 7 : 15;

    const int b_tile = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int c = tid >> L_SHIFT;            // 0..3 (1 quarter per HC stream)
    const int l_tile = tid & L_MASK;         // 0..31 (256 CTA) or 0..15 (512 CTA)
    const int row_local = l_tile >> 2;       // 0..7 (256 CTA) or 0..3 (512 CTA)
    const int k4 = l_tile & 3;               // 0..3
    const int b64 = b_tile >> SUB_SHIFT;     // 0..31
    const int sub = b_tile & SUB_MASK;       // 0..7 (256 CTA) or 0..15 (512 CTA)
    const int loff = sub * (L_MASK + 1) + l_tile; // 0..255
    const int d = b_tile * ROWS_PER_CTA + row_local;

    __shared__ union {
        uint32_t s_lo[R * 64];
        float s_mix[R * ROWS_PER_CTA * 4];
        uint32_t s_red[2 * BLOCK_T];
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    static_assert(sizeof(buf) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2560u,
                  "gr_up_gate_mean_ncta raw SMEM must stay <= 2,560 B");

    constexpr int LO_WORDS = R * 64;
#pragma unroll
    for (int i = tid; i < LO_WORDS; i += BLOCK_T) {
        const int r = i >> 6;
        buf.s_lo[i] = (r < rows) ? lo_u32[i] : 0x80808080u;
    }
    if (tid < R) {
        s_lo_sc[tid] = (tid < rows) ? lo_sc_in[tid] : 0.0f;
        s_lo_su[tid] = (tid < rows) ? lo_su_in[tid] : 0u;
    }
    if constexpr (UPDATE_R) {
#pragma unroll
        for (int r_base = 0; r_base < R; r_base += 4) {
            const int rr = r_base + k4;
            if (rr < rows) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rr) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rr) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(rr) * 2048u + size_t(d)];
                const size_t r_off = (size_t(rr) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 3) {
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                }
                if constexpr (R >= 4) {
                    dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                if constexpr (R >= 3) {
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                }
                if constexpr (R >= 4) {
                    dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                }
                if constexpr (R == 8) {
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                }
                w_cur = w_nxt;
            }
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem_n<BLOCK_T>(a0, a1, buf.s_red);
    if constexpr (R >= 4) {
        imma_reduce4_u32_pair_smem_n<BLOCK_T>(a2, a3, buf.s_red);
    } else if constexpr (R == 3) {
        unsigned int a2_zero = 0u;
        imma_reduce4_u32_pair_smem_n<BLOCK_T>(a2, a2_zero, buf.s_red);
    }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem_n<BLOCK_T>(a4, a5, buf.s_red);
        imma_reduce4_u32_pair_smem_n<BLOCK_T>(a6, a7, buf.s_red);
    }
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * ROWS_PER_CTA + row_local) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * ROWS_PER_CTA + row_local) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        if constexpr (R >= 3) {
            store_stream(2, a2);
        }
        if constexpr (R >= 4) {
            store_stream(3, a3);
        }
        if constexpr (R == 8) {
            store_stream(4, a4);
            store_stream(5, a5);
            store_stream(6, a6);
            store_stream(7, a7);
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r * ROWS_PER_CTA + row_local) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}

// Wave X22-C: Single-Launch 2-Half GR Up-Gate-Mean for rows in [9..16] (grid=128 CTAs, 256T).
// Runs an unrolled-1 outer 2-half loop reusing the exact R=8 2,112 B 4-Cluster SMEM body; each CTA's
// weight slice is only 16 KiB (U8) / 8 KiB (U4) so half 1 hits L1 cache with 0-ULP equivalence & 0 __shfl.
#if defined(__MUSA_BUILD__)
template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_r8_2half_kernel(const uint32_t* __restrict__ lo_u32,
                                            const float* __restrict__ lo_sc_in,
                                            const uint32_t* __restrict__ lo_su_in,
                                            const uint4* __restrict__ w_up,
                                            const float* __restrict__ wu_scales,
                                            const uint32_t* __restrict__ wu_sums,
                                            const float* __restrict__ gr_xn,
                                            float* __restrict__ out_mixed,
                                            float* __restrict__ r_io,
                                            const float* __restrict__ prev_ao,
                                            const float* __restrict__ prev_inj,
                                            int hc_lr, int rows) {
    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[8 * 64]; // 2,048 B
        float s_mix[8 * 64];   // 2,048 B
        uint32_t s_red[512];   // 2,048 B
    } buf;
    __shared__ float s_lo_sc[8];
    __shared__ uint32_t s_lo_su[8];
    static_assert(sizeof(buf) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2560u,
                  "gr_up_gate_mean_128cta_r8_2half raw SMEM must stay <= 2,560 B (<< 3 KiB cliff)");

#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int r_base = half * 8;
        const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;
        if (h_rows <= 0) break;
        if (half > 0) __syncthreads(); // WAR barrier: retire buf.s_mix reads before next half buf.s_lo loads

        const uint32_t* lo_u32_h = lo_u32 + size_t(r_base) * 64u;
        const int r0 = tid >> 6;
        const int r1 = r0 + 4;
        buf.s_lo[tid] = (r0 < h_rows) ? lo_u32_h[tid] : 0x80808080u;
        buf.s_lo[256 + tid] = (r1 < h_rows) ? lo_u32_h[256 + tid] : 0x80808080u;
        if (tid < 8) {
            s_lo_sc[tid] = (tid < h_rows) ? lo_sc_in[r_base + tid] : 0.0f;
            s_lo_su[tid] = (tid < h_rows) ? lo_su_in[r_base + tid] : 0u;
        }
        if constexpr (UPDATE_R) {
            if (k4 < h_rows) {
                const int rg = r_base + k4;
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
                const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
            const int r2 = 4 + k4;
            if (r2 < h_rows) {
                const int rg = r_base + r2;
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
                const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
        __syncthreads();

        unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

        if constexpr (IS_U4_UP) {
            const int k128 = hc_lr >> 7;
            if (k128 > 0) {
                const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
                auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                    a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                    a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                    a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                    a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
                };
                uint4 w_cur = wp[0];
#pragma unroll 1
                for (int kt = 0; kt < k128; ++kt) {
                    const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                    const int off = kt * 32 + k4;
                    dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                    dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                    dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                    w_cur = w_nxt;
                }
            }
        } else {
            const int k64 = hc_lr >> 6;
            if (k64 > 0) {
                const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
                auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                    a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                    a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
                };
                uint4 w_cur = wp[0];
#pragma unroll 1
                for (int kt = 0; kt < k64; ++kt) {
                    const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                    const int off = kt * 16 + k4;
                    dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                    dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                    dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                    dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                    dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                    dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                    dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                    w_cur = w_nxt;
                }
            }
        }

        __syncthreads();
        imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
        imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
        imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
        imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);

        if (k4 == 0) {
            const int mr = c * 2048 + d;
            const uint32_t wu_su = wu_sums[mr];
            const float wu_sc = wu_scales[mr];
            auto store_stream = [&](int r, uint32_t dot) {
                if (r >= h_rows) return;
                const int rg = r_base + r;
                const float lo_sc = s_lo_sc[r];
                const uint32_t lo_su = s_lo_su[r];
                int32_t sd;
                if constexpr (IS_U4_UP) {
                    sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
                } else {
                    sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
                }
                const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
                const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
                const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
                if ((c & 1) == 0) {
                    const float xv = gr_xn[(size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d)];
                    buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
                } else {
                    buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
                }
            };
            store_stream(0, a0);
            store_stream(1, a1);
            store_stream(2, a2);
            store_stream(3, a3);
            store_stream(4, a4);
            store_stream(5, a5);
            store_stream(6, a6);
            store_stream(7, a7);
        }
        __syncthreads();
        if (c == 0 && k4 == 0) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < h_rows) {
                    const int rg = r_base + r;
                    const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                    const float xv1 = gr_xn[(size_t(rg) * 4u + 1u) * 2048u + size_t(d)];
                    const float xv3 = gr_xn[(size_t(rg) * 4u + 3u) * 2048u + size_t(d)];
                    const float mh01 = fmaf(xv1, m4[1], m4[0]);
                    const float mh23 = fmaf(xv3, m4[3], m4[2]);
                    out_mixed[size_t(rg) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
                }
            }
        }
    }
}
#endif // defined(__MUSA_BUILD__)

// Wave X23-A: 0-Loop 4-Cluster 2-Half Grid GR Up-Gate-Mean for rows in [9..16] (grid=256 CTAs, 256T).
// Adjacent CTAs (2*b16, 2*b16+1) map to (half=0, half=1) on the exact same 16 KiB (U8) / 8 KiB (U4) weight slice,
// eliminating the outer 2-half loop (drops V=64..75 1/2-Cluster -> <=48 4-Cluster, 0-ULP, 0 __shfl).
#if defined(__MUSA_BUILD__)
template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel(const uint32_t* __restrict__ lo_u32,
                                                 const float* __restrict__ lo_sc_in,
                                                 const uint32_t* __restrict__ lo_su_in,
                                                 const uint4* __restrict__ w_up,
                                                 const float* __restrict__ wu_scales,
                                                 const uint32_t* __restrict__ wu_sums,
                                                 const float* __restrict__ gr_xn,
                                                 float* __restrict__ out_mixed,
                                                 float* __restrict__ r_io,
                                                 const float* __restrict__ prev_ao,
                                                 const float* __restrict__ prev_inj,
                                                 int hc_lr, int rows) {
    const int half = int(blockIdx.x) & 1;
    const int b16 = int(blockIdx.x) >> 1; // 0..127
    const int r_base = half * 8;
    const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;
    if (h_rows <= 0) return;

    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[8 * 64]; // 2,048 B
        float s_mix[8 * 64];   // 2,048 B
        uint32_t s_red[512];   // 2,048 B
    } buf;
    __shared__ float s_lo_sc[8];
    __shared__ uint32_t s_lo_su[8];
    static_assert(sizeof(buf) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2560u,
                  "gr_up_gate_mean_128cta_r8_2half_grid raw SMEM must stay <= 2,560 B (<< 3 KiB cliff)");

    const uint32_t* lo_u32_h = lo_u32 + size_t(r_base) * 64u;
    const int r0 = tid >> 6;
    const int r1 = r0 + 4;
    buf.s_lo[tid] = (r0 < h_rows) ? lo_u32_h[tid] : 0x80808080u;
    buf.s_lo[256 + tid] = (r1 < h_rows) ? lo_u32_h[256 + tid] : 0x80808080u;
    if (tid < 8) {
        s_lo_sc[tid] = (tid < h_rows) ? lo_sc_in[r_base + tid] : 0.0f;
        s_lo_su[tid] = (tid < h_rows) ? lo_su_in[r_base + tid] : 0u;
    }
    if constexpr (UPDATE_R) {
        if (k4 < h_rows) {
            const int rg = r_base + k4;
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
            const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
        const int r2 = 4 + k4;
        if (r2 < h_rows) {
            const int rg = r_base + r2;
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
            const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
            const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
    }
    __syncthreads();

    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 w_nxt = (kt + 1 < k128) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 32 + k4;
                dp_u4_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u4_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                dp_u4_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                dp_u4_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                dp_u4_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                dp_u4_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                dp_u4_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                w_cur = w_nxt;
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const int off = kt * 16 + k4;
                dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                dp_u8_row(w_cur, buf.s_lo + 4 * 64 + off, a4);
                dp_u8_row(w_cur, buf.s_lo + 5 * 64 + off, a5);
                dp_u8_row(w_cur, buf.s_lo + 6 * 64 + off, a6);
                dp_u8_row(w_cur, buf.s_lo + 7 * 64 + off, a7);
                w_cur = w_nxt;
            }
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
    imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);

    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= h_rows) return;
            const int rg = r_base + r;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            int32_t sd;
            if constexpr (IS_U4_UP) {
                sd = int32_t(dot - (wu_su << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sd = int32_t(dot - ((wu_su + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gate = float(sd) * (wu_sc * lo_sc);
#if defined(__MUSA_ARCH__)
            const float sig = herd::musa_math::sigmoidf_fast(gate);
#else
            const float sig = 1.0f / (1.0f + __expf(-gate));
#endif
            if ((c & 1) == 0) {
                const float xv = gr_xn[(size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d)];
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        store_stream(2, a2);
        store_stream(3, a3);
        store_stream(4, a4);
        store_stream(5, a5);
        store_stream(6, a6);
        store_stream(7, a7);
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < h_rows) {
                const int rg = r_base + r;
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(rg) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(rg) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(rg) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}
#endif // defined(__MUSA_BUILD__)

// Wave X8-C: 32-CTA Single-Pass No-Split-K GR Down (eliminates partials + finish_lo_quant + 68-CTA 4-CTA tail wave!).
// Grid=(hc_lr/8, 1) -> 32 CTAs (1.000 full wave on S80 for hc_lr=256). Each CTA computes 8 gr_lo outputs
// across all 4 ks segments in exact (((p0+p1)+p2)+p3) order (0-ULP); CTAs b8<4 piggyback 1 out_inj row each.
template <int R, bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_singlepass_rN_kernel(const uint4* __restrict__ w,
                                  const uint32_t* __restrict__ seg_u32,
                                  const float* __restrict__ seg_sc,
                                  const uint32_t* __restrict__ seg_su,
                                  const float* __restrict__ wd_scales,
                                  float down_out_scale,
                                  float* __restrict__ gr_lo,
                                  float* __restrict__ out_inj, bool fused_inj,
                                  int n_in, int hc_lr, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int row8 = lane32 >> 2;
    const int k4 = lane32 & 3;
    const int k_sub = tid >> 5; // 0..7

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ float s_sum4[R][8];
    __shared__ float s_inj[R];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_sum4) + sizeof(s_inj) <= 2700u,
                  "gr_down_singlepass_rN raw SMEM must stay <= 2,700 B (<< 3 KiB cliff)");

    constexpr int kStride = (R == 2) ? 256 : ((R == 3 || R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 3 || R == 4) ? 4 : 8);

    auto load_chunk = [&](int ks, int p) {
        const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]        : 0x80808080u;
            sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    const int k_tiles_total = IS_U4 ? (n_in >> 7) : (n_in >> 6);
    const int k_tiles_seg = k_tiles_total >> 2;
    const int k_p = k_tiles_seg / kPasses;
    const uint4* w_row_base = w + size_t(b64) * size_t(k_tiles_total) * 256u + size_t(sub8 * 32 + lane32);

#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        load_chunk(ks, 0);
        __syncthreads();

        unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
        unsigned int wsum = 0u;
        const int kt_beg = ks * k_tiles_seg;

        if constexpr (IS_U4) {
            auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
                acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
                if constexpr (R >= 4) {
                    acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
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
                if constexpr (R >= 4) {
                    acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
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
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 wv = w_row_base[size_t(kt_beg + p * k_p + kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_u4_w(wv.x, xp0 + 0);
                    dp_u4_w(wv.y, xp0 + 8);
                    dp_u4_w(wv.z, xp0 + 16);
                    dp_u4_w(wv.w, xp0 + 24);
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(ks, p + 1);
                    __syncthreads();
                }
            }
        } else {
            auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
                acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
                acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
                if constexpr (R >= 4) {
                    acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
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
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 wv = w_row_base[size_t(kt_beg + p * k_p + kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_u8_w(wv.x, xp0 + 0);
                    dp_u8_w(wv.y, xp0 + 4);
                    dp_u8_w(wv.z, xp0 + 8);
                    dp_u8_w(wv.w, xp0 + 12);
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(ks, p + 1);
                    __syncthreads();
                }
            }
        }

        __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
        imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
        if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
        if constexpr (R == 8) {
            imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
            imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
        }
        imma_reduce4_u32_smem(wsum, sm.sx);

        if (k4 == 0) {
            const int rslot = k_sub * 8 + row8;
            sm.sr_a[0][rslot] = acc0;
            sm.sr_a[1][rslot] = acc1;
            if constexpr (R >= 4) {
                sm.sr_a[2][rslot] = acc2;
                sm.sr_a[3][rslot] = acc3;
            }
            if constexpr (R == 8) {
                sm.sr_a[4][rslot] = acc4;
                sm.sr_a[5][rslot] = acc5;
                sm.sr_a[6][rslot] = acc6;
                sm.sr_a[7][rslot] = acc7;
            }
            sr_w[rslot] = wsum;
        }
        __syncthreads();

        if (tid < 8) {
            uint32_t ws_u = 0u;
#pragma unroll
            for (int k = 0; k < 8; ++k) ws_u += sr_w[k * 8 + tid];
            const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < 8; ++k) dot_u += sm.sr_a[ri][k * 8 + tid];
                    const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                    int32_t sd;
                    if constexpr (IS_U4) {
                        sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                    } else {
                        sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                    }
                    const float p_ks = float(sd) * seg_sc[sc_base + size_t(ri)];
                    s_sum4[ri][tid] = (ks == 0) ? p_ks : (s_sum4[ri][tid] + p_ks);
                }
            }
        }
        if (ks + 1 < 4) __syncthreads();
    }

    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < hc_lr) {
            const float wds = wd_scales[mr] * down_out_scale;
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    const float v = (s_sum4[ri][tid] * wds) * 0.25f;
#if defined(__MUSA_ARCH__)
                    const float y = v * herd::musa_math::sigmoidf_fast(v);
#else
                    const float y = v / (1.0f + __expf(-v));
#endif
                    gr_lo[size_t(ri) * size_t(hc_lr) + size_t(mr)] = y;
                }
            }
        }
    }

    // LPT piggyback of the 4 out_inj rows (hc_lr + 0..3) onto CTAs b8 = 0..3 (CTA-uniform!).
    const bool do_inj = fused_inj && (out_inj != nullptr) && (b8 < 4);
    if (do_inj) {
        __syncthreads(); // WAR guard before reusing sm.sx / sr_w
        const int mr_inj = hc_lr + b8;
        const int b64_i = mr_inj >> 6;
        const int r64_i = mr_inj & 63;
        const int k_sub_i = tid >> 2; // 0..63
        const int k4_i = tid & 3;
        const int active_t = k_p * 4; // <= 64
        const uint4* wi_base = w + size_t(b64_i) * size_t(k_tiles_total) * 256u + size_t(r64_i * 4 + k4_i);

#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            load_chunk(ks, 0);
            __syncthreads();

            unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
            unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
            unsigned int wsum = 0u;
            const int kt_beg = ks * k_tiles_seg;

            if constexpr (IS_U4) {
                auto dp_u4_i = [&](uint32_t ww, const uint32_t* xp0) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
                    acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
                    if constexpr (R >= 4) {
                        acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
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
                    if constexpr (R >= 4) {
                        acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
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
#pragma unroll 1
                for (int p = 0; p < kPasses; ++p) {
                    if (k_sub_i < k_p) {
                        const uint4 wv = wi_base[size_t(kt_beg + p * k_p + k_sub_i) * 256u];
                        const uint32_t* xp0 = sm.sx + k_sub_i * 32 + k4_i;
                        dp_u4_i(wv.x, xp0 + 0);
                        dp_u4_i(wv.y, xp0 + 8);
                        dp_u4_i(wv.z, xp0 + 16);
                        dp_u4_i(wv.w, xp0 + 24);
                    }
                    if (p + 1 < kPasses) {
                        __syncthreads();
                        load_chunk(ks, p + 1);
                        __syncthreads();
                    }
                }
            } else {
                auto dp_u8_i = [&](uint32_t ww, const uint32_t* xp0) {
                    acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
                    acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
                    if constexpr (R >= 4) {
                        acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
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
#pragma unroll 1
                for (int p = 0; p < kPasses; ++p) {
                    if (k_sub_i < k_p) {
                        const uint4 wv = wi_base[size_t(kt_beg + p * k_p + k_sub_i) * 256u];
                        const uint32_t* xp0 = sm.sx + k_sub_i * 16 + k4_i;
                        dp_u8_i(wv.x, xp0 + 0);
                        dp_u8_i(wv.y, xp0 + 4);
                        dp_u8_i(wv.z, xp0 + 8);
                        dp_u8_i(wv.w, xp0 + 12);
                    }
                    if (p + 1 < kPasses) {
                        __syncthreads();
                        load_chunk(ks, p + 1);
                        __syncthreads();
                    }
                }
            }

            __syncthreads(); // WAR guard before reusing sm.sx[0..R*64-1] and sr_w[0..63]
            if (tid < active_t) {
                sr_w[tid] = wsum;
                sm.sx[0 * 64 + tid] = acc0;
                sm.sx[1 * 64 + tid] = acc1;
                if constexpr (R >= 4) {
                    sm.sx[2 * 64 + tid] = acc2;
                    sm.sx[3 * 64 + tid] = acc3;
                }
                if constexpr (R == 8) {
                    sm.sx[4 * 64 + tid] = acc4;
                    sm.sx[5 * 64 + tid] = acc5;
                    sm.sx[6 * 64 + tid] = acc6;
                    sm.sx[7 * 64 + tid] = acc7;
                }
            }
            __syncthreads();

            if (tid < R && tid < rows) {
                uint32_t ws_u = 0u;
                uint32_t dot_u = 0u;
                const uint32_t* ap = sm.sx + tid * 64;
#pragma unroll 1
                for (int k = 0; k < active_t; ++k) {
                    ws_u += sr_w[k];
                    dot_u += ap[k];
                }
                const size_t sc_base = size_t(ks) * 8u;
                const uint32_t xsu_r = seg_su[sc_base + size_t(tid)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                const float p_ks = float(sd) * seg_sc[sc_base + size_t(tid)];
                s_inj[tid] = (ks == 0) ? p_ks : (s_inj[tid] + p_ks);
            }
            if (ks + 1 < 4) __syncthreads();
        }

        if (tid < R && tid < rows) {
            out_inj[size_t(tid) * 4u + size_t(b8)] = s_inj[tid] * (wd_scales[mr_inj] * down_out_scale);
        }
    }
}

// Wave X8-C: 128-CTA 0-shfl Inline-Lo-Quant + Up-Gate-Mean (pairs with imma_gr_down_singlepass_rN_kernel).
// Reads only SLC-hot gr_lo (1 KiB/row -> 4x less traffic than legacy partials), 64T float4 direct pack4_u8
// (0 shfl, 0 expf in prologue, UPDATE_R=false, raw SMEM 2,400 B << 3 KiB 4-Cluster cliff, 0-ULP).
