template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false, bool ZERO_SHFL = false>
__global__ void __launch_bounds__(512, 2)
imma_gr_prep_norm_noq_t512_kernel(float* __restrict__ r_io,
                                  const float* __restrict__ block_out,
                                  const float* __restrict__ fo,
                                  const float* __restrict__ sg,
                                  const float* __restrict__ d_exp,
                                  const float* __restrict__ w_moe,
                                  const float* __restrict__ prev_inj,
                                  const float* __restrict__ w_norm,
                                  float* __restrict__ gr_xn,
                                  float* __restrict__ comb_out,
                                  int n_used, float eps) {
    const int ks = int(blockIdx.x);    // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..511

    __shared__ float s_wrms[16];
    __shared__ typename std::conditional<ZERO_SHFL, ImmaGrNoqRed512Full, ImmaGrNoqRed512Empty>::type s_red_u;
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
    if constexpr (ZERO_SHFL) {
        s_red_u.a[tid] = ss;
        __syncthreads();
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float v = s_red_u.a[tid] + s_red_u.a[tid ^ off];
            __syncthreads();
            s_red_u.a[tid] = v;
            __syncthreads();
        }
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = s_red_u.a[tid];
        }
    } else {
        ss += __shfl_xor_sync(0xffffffffu, ss, 16);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = ss;
        }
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
    const float4 wn = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u)[tid];
    const float4 y = {f.x * inv * wn.x, f.y * inv * wn.y, f.z * inv * wn.z, f.w * inv * wn.w};
    reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = y;
}

// Wave X86: 32-CTA x 128T BAR32 GR prep_noq kernel (grid=(16, 2) = 32 CTAs, 1 CTA/MP on mp_21).
// Eliminates 4x redundant d_exp/fo reads in DO_MOE (576 -> 144 KiB/call, -9.5 MB/beat) and fills
// all 32 MPs instead of leaving 24/32 MPs idle. Strictly 0-atomic, 0-shfl, Graph-replay-safe BAR32.
// Buffer layout (`bar_buf`, >= 1,184 uint32_t words):
//   [0..1023]    : arrive flags (32 CTAs x 32-word stride = 128 B/CTA)
//   [1024]       : monotonic device epoch g_ep
//   [1025]       : timeout diagnostic slot
//   [1056..1183] : float ss_part[2][16][4] (128 floats = 512 B)
template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false>
__global__ void __launch_bounds__(128, 4)
imma_gr_prep_noq_bar32_32cta_kernel(float* __restrict__ r_io,
                                    const float* __restrict__ block_out,
                                    const float* __restrict__ fo,
                                    const float* __restrict__ sg,
                                    const float* __restrict__ d_exp,
                                    const float* __restrict__ w_moe,
                                    const float* __restrict__ prev_inj,
                                    const float* __restrict__ w_norm,
                                    float* __restrict__ gr_xn,
                                    float* __restrict__ comb_out,
                                    uint32_t* __restrict__ bar_buf,
                                    int n_used, float eps) {
    const int c_blk = int(blockIdx.x); // 0..15
    const int r_idx = int(blockIdx.y); // 0..1
    const int bid = r_idx * 16 + c_blk; // 0..31
    const int tid = int(threadIdx.x);   // 0..127
    const int col = c_blk * 128 + tid;  // 0..2047

    __shared__ float s_red[128];
    __shared__ float s_w[4][4]; // 4 ks x 4 warps
    __shared__ float s_part[64]; // 16 c_blk x 4 ks
    __shared__ uint32_t s_ep;
    __shared__ int s_to;

    float comb = 0.0f;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
#if defined(__MUSA_ARCH__)
        const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
#else
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
#endif
        comb = fo[size_t(r_idx) * 2048u + size_t(col)] * sgv;
        if (n_used > 0) {
            const float* d_ptr = d_exp + first * 2048u + size_t(col);
            float d_cur = d_ptr[0];
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = w_moe[first + size_t(k)];
                float d_nxt = d_cur;
                if (k + 1 < n_used) {
                    d_ptr += 2048u;
                    d_nxt = d_ptr[0];
                }
                comb = fmaf(wk, d_cur, comb);
                d_cur = d_nxt;
            }
        }
        if (comb_out) comb_out[size_t(r_idx) * 2048u + size_t(col)] = comb;
    } else if constexpr (WRITE_PREV) {
        comb = block_out[size_t(r_idx) * 2048u + size_t(col)];
    }

    float f[4];
    const size_t r_base = size_t(r_idx) * 4u * 2048u + size_t(col);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const size_t off = r_base + size_t(ks) * 2048u;
        float val = r_io[off];
        if constexpr (DO_MOE || WRITE_PREV) {
#if defined(__MUSA_ARCH__)
            const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
#else
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
#endif
            val = fmaf(comb, gw, val);
            if constexpr (WRITE_R_INPLACE) r_io[off] = val;
        }
        f[ks] = val;
        s_red[tid] = val * val;
        __syncthreads();
        if ((tid & 31) == 0) {
            const float* p = s_red + tid;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc += (p[j] + p[j + 8]) + (p[j + 16] + p[j + 24]);
            }
            s_w[ks][tid >> 5] = acc;
        }
        __syncthreads();
    }

    float* ss_part = reinterpret_cast<float*>(bar_buf + 1056u);
    if (tid < 4) {
        const float s_tot = (s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3]);
        ss_part[bid * 4 + tid] = s_tot;
    }
    if (tid == 0) {
        const uint32_t ep = reinterpret_cast<const volatile uint32_t*>(bar_buf)[1024] + 1u;
        s_ep = ep;
        s_to = 0;
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) {
        reinterpret_cast<volatile uint32_t*>(bar_buf)[bid * 32] = s_ep;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    if (tid < 32) {
#if defined(__MUSA_ARCH__)
        const uint64_t t0 = clock64();
        while (static_cast<int32_t>(reinterpret_cast<const volatile uint32_t*>(bar_buf)[tid * 32] - ep) < 0) {
            if ((clock64() - t0) > 250000ull) {
                s_to = 1;
                break;
            }
        }
#else
        while (static_cast<int32_t>(reinterpret_cast<const volatile uint32_t*>(bar_buf)[tid * 32] - ep) < 0) {}
#endif
    }
    __syncthreads();
    if (s_to != 0) {
        if (tid == 0) reinterpret_cast<volatile uint32_t*>(bar_buf)[1025] = ep;
        return;
    }
    if (bid == 0 && tid == 0) {
        reinterpret_cast<volatile uint32_t*>(bar_buf)[1024] = ep;
    }
    if (tid < 64) {
        s_part[tid] = reinterpret_cast<const volatile float*>(ss_part + r_idx * 64)[tid];
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        float ss_tot = 0.0f;
#pragma unroll
        for (int b = 0; b < 16; ++b) ss_tot += s_part[b * 4 + ks];
#if defined(__MUSA_ARCH__)
        const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
        const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
        const float wn = w_norm[size_t(ks) * 2048u + size_t(col)];
        gr_xn[r_base + size_t(ks) * 2048u] = f[ks] * inv * wn;
    }
}

template <bool IS_U4_DOWN>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_r2_kernel(const uint4* __restrict__ w_down,
                                       const float* __restrict__ gr_xn,
                                       float* __restrict__ partials,
                                       int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x); // 0..33 (136 CTAs @ n_out_padded=260..272)
    const int ks = int(blockIdx.y);  // 0..3
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;

    __shared__ float sx[1024];       // 4,096 B: 2 rows x 512 floats/pass (eliminates GlobalL1=0 SLC repeat blowup!)
    // Alias sr inside sx[512..639] after WAR barrier to keep total raw SMEM == 4,096 B!

    const float* x0b = gr_xn + size_t(ks) * 2048u;
    const float* x1b = gr_xn + 8192u + size_t(ks) * 2048u;
    float a0 = 0.0f, a1 = 0.0f;

    if constexpr (IS_U4_DOWN) {
        const int k128 = n_in >> 7;
        const int k128_s = k128 >> 2;
        const int k_p = k128_s / 4;
        const int kt_b = ks * k128_s;
        const uint4* wp = w_down + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u
                        + size_t(l64) + size_t(kt_b + k_sub) * 256u;
        auto dot4_u4 = [&](uint32_t ww, const float* p0, const float* p1) {
            a0 = fmaf(imma_u4_to_f32_magic(ww),       p0[0], a0); a1 = fmaf(imma_u4_to_f32_magic(ww),       p1[0], a1);
            a0 = fmaf(imma_u4_to_f32_magic(ww >> 8),  p0[1], a0); a1 = fmaf(imma_u4_to_f32_magic(ww >> 8),  p1[1], a1);
            a0 = fmaf(imma_u4_to_f32_magic(ww >> 16), p0[2], a0); a1 = fmaf(imma_u4_to_f32_magic(ww >> 16), p1[2], a1);
            a0 = fmaf(imma_u4_to_f32_magic(ww >> 24), p0[3], a0); a1 = fmaf(imma_u4_to_f32_magic(ww >> 24), p1[3], a1);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            sx[tid] = x0b[p * 512 + tid];
            sx[256 + tid] = x0b[p * 512 + 256 + tid];
            sx[512 + tid] = (rows > 1) ? x1b[p * 512 + tid] : 0.0f;
            sx[768 + tid] = (rows > 1) ? x1b[p * 512 + 256 + tid] : 0.0f;
            __syncthreads();
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 8) {
                const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
                const float* p0 = sx + kt * 128 + k4 * 4;
                const float* p1 = p0 + 512;
                dot4_u4(wv.x & 0x0F0F0F0Fu,        p0 + 0,  p1 + 0);
                dot4_u4((wv.x >> 4) & 0x0F0F0F0Fu, p0 + 16, p1 + 16);
                dot4_u4(wv.y & 0x0F0F0F0Fu,        p0 + 32, p1 + 32);
                dot4_u4((wv.y >> 4) & 0x0F0F0F0Fu, p0 + 48, p1 + 48);
                dot4_u4(wv.z & 0x0F0F0F0Fu,        p0 + 64, p1 + 64);
                dot4_u4((wv.z >> 4) & 0x0F0F0F0Fu, p0 + 80, p1 + 80);
                dot4_u4(wv.w & 0x0F0F0F0Fu,        p0 + 96, p1 + 96);
                dot4_u4((wv.w >> 4) & 0x0F0F0F0Fu, p0 + 112,p1 + 112);
            }
            __syncthreads();
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_s = k64 >> 2;
        const int k_p = k64_s / 4; // 8 for n_in=8192
        const int kt_b = ks * k64_s;
        const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(l64) + size_t(kt_b + k_sub) * 256u;
        auto dot4_u8 = [&](uint32_t ww, const float* p0, const float* p1) {
            a0 = fmaf(imma_u8_to_f32_magic(ww),       p0[0], a0); a1 = fmaf(imma_u8_to_f32_magic(ww),       p1[0], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 8),  p0[1], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 8),  p1[1], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 16), p0[2], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 16), p1[2], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 24), p0[3], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 24), p1[3], a1);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            sx[tid] = x0b[p * 512 + tid];
            sx[256 + tid] = x0b[p * 512 + 256 + tid];
            sx[512 + tid] = (rows > 1) ? x1b[p * 512 + tid] : 0.0f;
            sx[768 + tid] = (rows > 1) ? x1b[p * 512 + 256 + tid] : 0.0f;
            __syncthreads();
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 8) {
                const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
                const float* p0 = sx + kt * 64 + k4 * 4;
                const float* p1 = p0 + 512;
                dot4_u8(wv.x, p0 + 0,  p1 + 0);
                dot4_u8(wv.y, p0 + 16, p1 + 16);
                dot4_u8(wv.z, p0 + 32, p1 + 32);
                dot4_u8(wv.w, p0 + 48, p1 + 48);
            }
            __syncthreads();
        }
    }

    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (rows > 1) {
                partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Wave X90: Standalone float4 LD_B128 vectorized GR down (!IS_U4_DOWN / U8 weights, 136 CTAs x 256T).
// Microbench proven: 21.48 -> 17.97 us/GR (-3.51 us/GR, 44x = -0.154 ms, 25V / 4,128 B / P=0 / 0-ULP).
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_vec4_r2_kernel(const uint4* __restrict__ w_down,
                                            const float* __restrict__ gr_xn,
                                            float* __restrict__ partials,
                                            int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;
    const int r_ld = tid >> 7;
    const int c_ld = tid & 127;

    __shared__ float4 sx4[256]; // 4,096 B: 2 rows x 128 float4/pass (1x LD_B128 per thread!)

    const float4* x0_4 = reinterpret_cast<const float4*>(gr_xn + size_t(ks) * 2048u);
    const float4* x1_4 = reinterpret_cast<const float4*>(gr_xn + 8192u + size_t(ks) * 2048u);
    float a0 = 0.0f, a1 = 0.0f;

    const int k64 = n_in >> 6;
    const int k64_s = k64 >> 2;
    const int k_p = k64_s / 4; // 8 for n_in=8192
    const int kt_b = ks * k64_s;
    const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                    + size_t(l64) + size_t(kt_b + k_sub) * 256u;
    auto dot4v_u8 = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        sx4[tid] = (r_ld == 0) ? x0_4[p * 128 + c_ld]
                               : ((rows > 1) ? x1_4[p * 128 + c_ld] : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        __syncthreads();
#pragma unroll 1
        for (int kt = k_sub; kt < k_p; kt += 8) {
            const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
            const float4* p0 = sx4 + kt * 16 + k4;
            const float4* p1 = p0 + 128;
            dot4v_u8(wv.x, p0[0],  p1[0]);
            dot4v_u8(wv.y, p0[4],  p1[4]);
            dot4v_u8(wv.z, p0[8],  p1[8]);
            dot4v_u8(wv.w, p0[12], p1[12]);
        }
        __syncthreads();
    }

    float* sx = reinterpret_cast<float*>(sx4);
    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (rows > 1) {
                partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Wave X112: T97 U7 coupled prescale clone of gr_down_136_f32m_smem4k_vec4_r2_kernel.
// Multiplies partials by wd_scales[mr] * down_out_scale * 0.25f at store time so paired up skips wd_sc.
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_vec4_prescale_r2_kernel(const uint4* __restrict__ w_down,
                                                     const float* __restrict__ gr_xn,
                                                     const float* __restrict__ wd_scales,
                                                     float down_out_scale,
                                                     float* __restrict__ partials,
                                                     int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;
    const int r_ld = tid >> 7;
    const int c_ld = tid & 127;

    __shared__ float4 sx4[256];

    const float4* x0_4 = reinterpret_cast<const float4*>(gr_xn + size_t(ks) * 2048u);
    const float4* x1_4 = reinterpret_cast<const float4*>(gr_xn + 8192u + size_t(ks) * 2048u);
    float a0 = 0.0f, a1 = 0.0f;

    const int k64 = n_in >> 6;
    const int k64_s = k64 >> 2;
    const int k_p = k64_s / 4;
    const int kt_b = ks * k64_s;
    const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                    + size_t(l64) + size_t(kt_b + k_sub) * 256u;
    auto dot4v_u8 = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        sx4[tid] = (r_ld == 0) ? x0_4[p * 128 + c_ld]
                               : ((rows > 1) ? x1_4[p * 128 + c_ld] : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        __syncthreads();
#pragma unroll 1
        for (int kt = k_sub; kt < k_p; kt += 8) {
            const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
            const float4* p0 = sx4 + kt * 16 + k4;
            const float4* p1 = p0 + 128;
            dot4v_u8(wv.x, p0[0],  p1[0]);
            dot4v_u8(wv.y, p0[4],  p1[4]);
            dot4v_u8(wv.z, p0[8],  p1[8]);
            dot4v_u8(wv.w, p0[12], p1[12]);
        }
        __syncthreads();
    }

    float* sx = reinterpret_cast<float*>(sx4);
    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            const float sc = wd_scales[mr] * down_out_scale * 0.25f;
            partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0 * sc;
            if (rows > 1) {
                partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1 * sc;
            }
        }
    }
}

// Wave X100: Standalone O-24 __ldg clone of imma_gr_down_136_f32m_smem4k_vec4_r2_kernel.
// Only the read-only gr_xn float4 and w_down uint4 global loads use __ldg; the SMEM layout,
// dot order, barriers, reduction tree, and partials stores remain identical to the source kernel.
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_vec4_ldg_r2_kernel(const uint4* __restrict__ w_down,
                                                const float* __restrict__ gr_xn,
                                                float* __restrict__ partials,
                                                int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;
    const int r_ld = tid >> 7;
    const int c_ld = tid & 127;

    __shared__ float4 sx4[256]; // 4,096 B: 2 rows x 128 float4/pass (1x LD_B128 per thread!)

    const float4* x0_4 = reinterpret_cast<const float4*>(gr_xn + size_t(ks) * 2048u);
    const float4* x1_4 = reinterpret_cast<const float4*>(gr_xn + 8192u + size_t(ks) * 2048u);
    float a0 = 0.0f, a1 = 0.0f;

    const int k64 = n_in >> 6;
    const int k64_s = k64 >> 2;
    const int k_p = k64_s / 4; // 8 for n_in=8192
    const int kt_b = ks * k64_s;
    const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                    + size_t(l64) + size_t(kt_b + k_sub) * 256u;
    auto dot4v_u8 = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        sx4[tid] = (r_ld == 0) ? __ldg(x0_4 + p * 128 + c_ld)
                               : ((rows > 1) ? __ldg(x1_4 + p * 128 + c_ld) : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        __syncthreads();
#pragma unroll 1
        for (int kt = k_sub; kt < k_p; kt += 8) {
            const uint4 wv = __ldg(wp + size_t(p * k_p + kt - k_sub) * 256u);
            const float4* p0 = sx4 + kt * 16 + k4;
            const float4* p1 = p0 + 128;
            dot4v_u8(wv.x, p0[0],  p1[0]);
            dot4v_u8(wv.y, p0[4],  p1[4]);
            dot4v_u8(wv.z, p0[8],  p1[8]);
            dot4v_u8(wv.w, p0[12], p1[12]);
        }
        __syncthreads();
    }

    float* sx = reinterpret_cast<float*>(sx4);
    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (rows > 1) {
                partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Wave X81 mode=1: Exact FP32 sx[1024] (4,096 B, 0-ULP vs v1) + cross-pass 2-deep register wv prefetch.
template <bool IS_U4_DOWN>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_pf_r2_kernel(const uint4* __restrict__ w_down,
                                          const float* __restrict__ gr_xn,
                                          float* __restrict__ partials,
                                          int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;

    __shared__ float sx[1024]; // strictly 4,096 B (6 CTA/MP on mp_21, 136 CTA single wave)
    const float* x0b = gr_xn + size_t(ks) * 2048u;
    const float* x1b = gr_xn + 8192u + size_t(ks) * 2048u;
    float a0 = 0.0f, a1 = 0.0f;

    if constexpr (!IS_U4_DOWN) {
        const int k64 = n_in >> 6;
        const int k64_s = k64 >> 2;
        const int k_p = k64_s / 4; // 8 for n_in=8192
        const int kt_b = ks * k64_s;
        const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(l64) + size_t(kt_b + k_sub) * 256u;
        auto dot4_u8 = [&](uint32_t ww, const float* p0, const float* p1) {
            a0 = fmaf(imma_u8_to_f32_magic(ww),       p0[0], a0); a1 = fmaf(imma_u8_to_f32_magic(ww),       p1[0], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 8),  p0[1], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 8),  p1[1], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 16), p0[2], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 16), p1[2], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 24), p0[3], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 24), p1[3], a1);
        };
        // Cross-pass 2-deep register wv prefetch (1x uint4 in flight across barrier + compute).
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            sx[tid] = x0b[p * 512 + tid];
            sx[256 + tid] = x0b[p * 512 + 256 + tid];
            sx[512 + tid] = (rows > 1) ? x1b[p * 512 + tid] : 0.0f;
            sx[768 + tid] = (rows > 1) ? x1b[p * 512 + 256 + tid] : 0.0f;
            __syncthreads();
            const uint4 w_nxt = (p + 1 < 4) ? wp[size_t((p + 1) * k_p) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const float* p0 = sx + k_sub * 64 + k4 * 4;
            const float* p1 = p0 + 512;
            dot4_u8(w_cur.x, p0 + 0,  p1 + 0);
            dot4_u8(w_cur.y, p0 + 16, p1 + 16);
            dot4_u8(w_cur.z, p0 + 32, p1 + 32);
            dot4_u8(w_cur.w, p0 + 48, p1 + 48);
            w_cur = w_nxt;
            __syncthreads();
        }
    }

    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (rows > 1) {
                partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Campaign 3: Standalone O-24 R=3/4 GR down (smem4k, grid=(2*((n_act+15)/16), 4, 2) x 256T).
// blockIdx.z selects row-pair [2*z, 2*z+1] -> preserves 4,096 B SMEM and <=30V, 0-atomic, priv=0.
template <bool IS_U4_DOWN>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_r34_kernel(const uint4* __restrict__ w_down,
                                        const float* __restrict__ gr_xn,
                                        float* __restrict__ partials,
                                        int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int r_base = int(blockIdx.z) * 2;
    if (r_base >= rows) return;
    const bool has_r1 = (r_base + 1) < rows;
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;

    __shared__ float sx[1024]; // 4,096 B: 2 rows x 512 floats/pass

    const float* x0b = gr_xn + (size_t(r_base) * 4u + size_t(ks)) * 2048u;
    const float* x1b = gr_xn + (size_t(r_base + 1) * 4u + size_t(ks)) * 2048u;
    float a0 = 0.0f, a1 = 0.0f;

    if constexpr (IS_U4_DOWN) {
        const int k128 = n_in >> 7;
        const int k128_s = k128 >> 2;
        const int k_p = k128_s / 4;
        const int kt_b = ks * k128_s;
        const uint4* wp = w_down + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u
                        + size_t(l64) + size_t(kt_b + k_sub) * 256u;
        auto dot4_u4 = [&](uint32_t ww, const float* p0, const float* p1) {
            a0 = fmaf(imma_u4_to_f32_magic(ww),       p0[0], a0); a1 = fmaf(imma_u4_to_f32_magic(ww),       p1[0], a1);
            a0 = fmaf(imma_u4_to_f32_magic(ww >> 8),  p0[1], a0); a1 = fmaf(imma_u4_to_f32_magic(ww >> 8),  p1[1], a1);
            a0 = fmaf(imma_u4_to_f32_magic(ww >> 16), p0[2], a0); a1 = fmaf(imma_u4_to_f32_magic(ww >> 16), p1[2], a1);
            a0 = fmaf(imma_u4_to_f32_magic(ww >> 24), p0[3], a0); a1 = fmaf(imma_u4_to_f32_magic(ww >> 24), p1[3], a1);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            sx[tid] = x0b[p * 512 + tid];
            sx[256 + tid] = x0b[p * 512 + 256 + tid];
            sx[512 + tid] = has_r1 ? x1b[p * 512 + tid] : 0.0f;
            sx[768 + tid] = has_r1 ? x1b[p * 512 + 256 + tid] : 0.0f;
            __syncthreads();
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 8) {
                const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
                const float* p0 = sx + kt * 128 + k4 * 4;
                const float* p1 = p0 + 512;
                dot4_u4(wv.x & 0x0F0F0F0Fu,        p0 + 0,  p1 + 0);
                dot4_u4((wv.x >> 4) & 0x0F0F0F0Fu, p0 + 16, p1 + 16);
                dot4_u4(wv.y & 0x0F0F0F0Fu,        p0 + 32, p1 + 32);
                dot4_u4((wv.y >> 4) & 0x0F0F0F0Fu, p0 + 48, p1 + 48);
                dot4_u4(wv.z & 0x0F0F0F0Fu,        p0 + 64, p1 + 64);
                dot4_u4((wv.z >> 4) & 0x0F0F0F0Fu, p0 + 80, p1 + 80);
                dot4_u4(wv.w & 0x0F0F0F0Fu,        p0 + 96, p1 + 96);
                dot4_u4((wv.w >> 4) & 0x0F0F0F0Fu, p0 + 112,p1 + 112);
            }
            __syncthreads();
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_s = k64 >> 2;
        const int k_p = k64_s / 4;
        const int kt_b = ks * k64_s;
        const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(l64) + size_t(kt_b + k_sub) * 256u;
        auto dot4_u8 = [&](uint32_t ww, const float* p0, const float* p1) {
            a0 = fmaf(imma_u8_to_f32_magic(ww),       p0[0], a0); a1 = fmaf(imma_u8_to_f32_magic(ww),       p1[0], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 8),  p0[1], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 8),  p1[1], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 16), p0[2], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 16), p1[2], a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 24), p0[3], a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 24), p1[3], a1);
        };
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            sx[tid] = x0b[p * 512 + tid];
            sx[256 + tid] = x0b[p * 512 + 256 + tid];
            sx[512 + tid] = has_r1 ? x1b[p * 512 + tid] : 0.0f;
            sx[768 + tid] = has_r1 ? x1b[p * 512 + 256 + tid] : 0.0f;
            __syncthreads();
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 8) {
                const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
                const float* p0 = sx + kt * 64 + k4 * 4;
                const float* p1 = p0 + 512;
                dot4_u8(wv.x, p0 + 0,  p1 + 0);
                dot4_u8(wv.y, p0 + 16, p1 + 16);
                dot4_u8(wv.z, p0 + 32, p1 + 32);
                dot4_u8(wv.w, p0 + 48, p1 + 48);
            }
            __syncthreads();
        }
    }

    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            partials[(size_t(r_base) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (has_r1) {
                partials[(size_t(r_base + 1) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Campaign 3: Standalone O-24 R=3/4 float4 LD_B128 vectorized GR down (!IS_U4_DOWN, grid=(34, 4, 2) x 256T).
// Preserves 4,096 B SMEM and ~26V (4-Cluster), 0-atomic, priv=0, 0-ULP.
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_vec4_r34_kernel(const uint4* __restrict__ w_down,
                                             const float* __restrict__ gr_xn,
                                             float* __restrict__ partials,
                                             int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int r_base = int(blockIdx.z) * 2;
    if (r_base >= rows) return;
    const bool has_r1 = (r_base + 1) < rows;
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;
    const int r_ld = tid >> 7;
    const int c_ld = tid & 127;

    __shared__ float4 sx4[256]; // 4,096 B: 2 rows x 128 float4/pass

    const float4* x0_4 = reinterpret_cast<const float4*>(gr_xn + (size_t(r_base) * 4u + size_t(ks)) * 2048u);
    const float4* x1_4 = reinterpret_cast<const float4*>(gr_xn + (size_t(r_base + 1) * 4u + size_t(ks)) * 2048u);
    float a0 = 0.0f, a1 = 0.0f;

    const int k64 = n_in >> 6;
    const int k64_s = k64 >> 2;
    const int k_p = k64_s / 4;
    const int kt_b = ks * k64_s;
    const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                    + size_t(l64) + size_t(kt_b + k_sub) * 256u;
    auto dot4v_u8 = [&](uint32_t ww, float4 v0, float4 v1) {
        const float w0 = imma_u8_to_f32_magic(ww);
        const float w1 = imma_u8_to_f32_magic(ww >> 8);
        const float w2 = imma_u8_to_f32_magic(ww >> 16);
        const float w3 = imma_u8_to_f32_magic(ww >> 24);
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v1.x, a1);
        a0 = fmaf(w1, v0.y, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v0.z, a0); a1 = fmaf(w2, v1.z, a1);
        a0 = fmaf(w3, v0.w, a0); a1 = fmaf(w3, v1.w, a1);
    };
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        sx4[tid] = (r_ld == 0) ? x0_4[p * 128 + c_ld]
                               : (has_r1 ? x1_4[p * 128 + c_ld] : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        __syncthreads();
#pragma unroll 1
        for (int kt = k_sub; kt < k_p; kt += 8) {
            const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
            const float4* p0 = sx4 + kt * 16 + k4;
            const float4* p1 = p0 + 128;
            dot4v_u8(wv.x, p0[0],  p1[0]);
            dot4v_u8(wv.y, p0[4],  p1[4]);
            dot4v_u8(wv.z, p0[8],  p1[8]);
            dot4v_u8(wv.w, p0[12], p1[12]);
        }
        __syncthreads();
    }

    float* sx = reinterpret_cast<float*>(sx4);
    sx[tid] = a0;
    sx[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sx[512 + slot] = (sx[tid] + sx[tid + 1]) + (sx[tid + 2] + sx[tid + 3]);
        sx[576 + slot] = (sx[256 + tid] + sx[256 + tid + 1]) + (sx[256 + tid + 2] + sx[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sx[512 + k * 8 + tid];
                s1 += sx[576 + k * 8 + tid];
            }
            partials[(size_t(r_base) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (has_r1) {
                partials[(size_t(r_base + 1) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Wave X81 mode=2: FP16 sx_h2[1024] (4,096 B, 2x fewer passes/barriers)
// + cross-pass 2-deep register wv prefetch + FP32 accumulation (non-0-ULP due to FP16 activation cache).
template <bool IS_U4_DOWN>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_136_f32m_smem4k_h16p2_r2_kernel(const uint4* __restrict__ w_down,
                                             const float* __restrict__ gr_xn,
                                             float* __restrict__ partials,
                                             int n_in, int n_out_padded, int rows) {
    const int sg8 = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int sg16 = sg8 >> 1;
    const int half = sg8 & 1;
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int l64 = (half * 8 + r8) * 4 + k4;
    const int k_sub = tid >> 5;

    __shared__ union {
        __half2 sx_h2[1024]; // 2 rows x 1024 half = 4,096 B (same SMEM cliff as mode=0/1, 2x fewer passes/barriers)
        float sx_f[1024];
    } sm;
    const float4* x0v = reinterpret_cast<const float4*>(gr_xn + size_t(ks) * 2048u);
    const float4* x1v = reinterpret_cast<const float4*>(gr_xn + 8192u + size_t(ks) * 2048u);
    float a0 = 0.0f, a1 = 0.0f;

    if constexpr (!IS_U4_DOWN) {
        const int k64 = n_in >> 6;
        const int k64_s = k64 >> 2;   // 32 for n_in=8192
        const int k_p = k64_s / 2;    // 16 kt per pass (2 passes total)
        const int kt_b = ks * k64_s;
        const uint4* wp = w_down + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(l64) + size_t(kt_b + k_sub) * 256u;
        auto dot4_h2_u8 = [&](uint32_t ww, const __half2* p0, const __half2* p1) {
            const float2 x0a = __half22float2(p0[0]), x0b = __half22float2(p0[1]);
            const float2 x1a = __half22float2(p1[0]), x1b = __half22float2(p1[1]);
            a0 = fmaf(imma_u8_to_f32_magic(ww),       x0a.x, a0); a1 = fmaf(imma_u8_to_f32_magic(ww),       x1a.x, a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 8),  x0a.y, a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 8),  x1a.y, a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 16), x0b.x, a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 16), x1b.x, a1);
            a0 = fmaf(imma_u8_to_f32_magic(ww >> 24), x0b.y, a0); a1 = fmaf(imma_u8_to_f32_magic(ww >> 24), x1b.y, a1);
        };
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const float4 f0 = x0v[p * 256 + tid];
            sm.sx_h2[tid * 2 + 0] = __floats2half2_rn(f0.x, f0.y);
            sm.sx_h2[tid * 2 + 1] = __floats2half2_rn(f0.z, f0.w);
            if (rows > 1) {
                const float4 f1 = x1v[p * 256 + tid];
                sm.sx_h2[512 + tid * 2 + 0] = __floats2half2_rn(f1.x, f1.y);
                sm.sx_h2[512 + tid * 2 + 1] = __floats2half2_rn(f1.z, f1.w);
            } else {
                sm.sx_h2[512 + tid * 2 + 0] = __floats2half2_rn(0.0f, 0.0f);
                sm.sx_h2[512 + tid * 2 + 1] = __floats2half2_rn(0.0f, 0.0f);
            }
            __syncthreads();
            const uint4 w_nxt0 = wp[size_t(p * k_p + 8) * 256u];
            {
                const __half2* p0 = sm.sx_h2 + k_sub * 32 + k4 * 2;
                const __half2* p1 = p0 + 512;
                dot4_h2_u8(w_cur.x, p0 + 0,  p1 + 0);
                dot4_h2_u8(w_cur.y, p0 + 8,  p1 + 8);
                dot4_h2_u8(w_cur.z, p0 + 16, p1 + 16);
                dot4_h2_u8(w_cur.w, p0 + 24, p1 + 24);
            }
            const uint4 w_nxt1 = (p + 1 < 2) ? wp[size_t((p + 1) * k_p) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            {
                const __half2* p0 = sm.sx_h2 + (k_sub + 8) * 32 + k4 * 2;
                const __half2* p1 = p0 + 512;
                dot4_h2_u8(w_nxt0.x, p0 + 0,  p1 + 0);
                dot4_h2_u8(w_nxt0.y, p0 + 8,  p1 + 8);
                dot4_h2_u8(w_nxt0.z, p0 + 16, p1 + 16);
                dot4_h2_u8(w_nxt0.w, p0 + 24, p1 + 24);
            }
            w_cur = w_nxt1;
            __syncthreads();
        }
    }

    sm.sx_f[tid] = a0;
    sm.sx_f[256 + tid] = a1;
    __syncthreads();
    if (k4 == 0) {
        const int slot = k_sub * 8 + r8;
        sm.sx_f[512 + slot] = (sm.sx_f[tid] + sm.sx_f[tid + 1]) + (sm.sx_f[tid + 2] + sm.sx_f[tid + 3]);
        sm.sx_f[576 + slot] = (sm.sx_f[256 + tid] + sm.sx_f[256 + tid + 1]) + (sm.sx_f[256 + tid + 2] + sm.sx_f[256 + tid + 3]);
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
        if (mr < n_out_padded) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s0 += sm.sx_f[512 + k * 8 + tid];
                s1 += sm.sx_f[576 + k * 8 + tid];
            }
            partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0;
            if (rows > 1) {
                partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
    }
}

// Wave X82 mode=3: 0-SMEM, 0-barrier register-reuse f32magic GR down kernel (mirrors B6_reg_reuse_0smem: 1,899.5 GB/s!).
// Launches (34, 4) = 136? NO: grid=(9, 4) = 36? Wait: let each CTA handle 32 cols -> (9, 4)=36 CTAs,
// OR grid=(17, 4) = 68 CTAs x 256T: each thread reads 1x float4 (x0/x1) per step and reuses across 2x mr (half=0,1),
// OR grid=(34, 4)=136 CTAs x 128T? Better: grid=(17, 4)=68 CTAs x 256T (sub_g16=0..16, ks=0..3):
//   Each thread loads x0/x1 (4 floats each) from gr_xn ONCE into registers and multiplies 2 cols (half=0,1 -> 2 uint4s)!
//   ZERO SMEM (0 B!), ZERO __syncthreads() in K-loop!
// Even better reuse: grid=(9, 4) = 36 CTAs x 256T? At 9x4=36 CTAs, only 1.125 wave on 32 MPs -> 4 cols/thread?
// For exact 100% 32-MP utilization with max reuse: grid=(17, 4) = 68 CTAs x 256T (2.125 CTA/MP, 0 SMEM, 8x128T=4x256T)!
// Wait: in w_down layout, l64 = (half*8 + r8)*4 + k4. So two columns (half=0 and half=1) share IDENTICAL (r8, k4, k_sub) => IDENTICAL x0/x1 floats!
// Generalize via COLS_PER_THR=2 (68 CTAs, 2x reuse) — let's use exact sub_g16 mapping, 2048 B only? NO: 512 B reduction SMEM only!
template <bool IS_U4_DOWN>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_68_f32m_reg_r2_kernel(const uint4* __restrict__ w_down,
                                   const float* __restrict__ gr_xn,
                                   float* __restrict__ partials,
                                   int n_in, int n_out_padded, int rows) {
    const int sg16 = int(blockIdx.x); // 0..16
    const int ks = int(blockIdx.y);   // 0..3
    const int tid = int(threadIdx.x);
    const int b64 = sg16 >> 2;
    const int sub = sg16 & 3;
    const int l32 = tid & 31;
    const int r8 = l32 >> 2;
    const int k4 = l32 & 3;
    const int k_sub = tid >> 5;       // 0..7

    const float* x0b = gr_xn + size_t(ks) * 2048u;
    const float* x1b = gr_xn + 8192u + size_t(ks) * 2048u;
    float a0_h0 = 0.0f, a1_h0 = 0.0f;
    float a0_h1 = 0.0f, a1_h1 = 0.0f;

    if constexpr (!IS_U4_DOWN) {
        const int k64 = n_in >> 6;
        const int k64_s = k64 >> 2;   // 32 for n_in=8192
        const size_t w_base = (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(ks * k64_s) * 256u;
        const uint4* wp0 = w_down + w_base + size_t(r8 * 4 + k4) + size_t(k_sub) * 256u;
        const uint4* wp1 = wp0 + 32u; // half=1 => l64 = 32 + r8*4 + k4 (SAME x0/x1!)
        auto dot4_x = [&](uint32_t ww, const float4 x0, const float4 x1, float& acc0, float& acc1) {
            const float w0 = imma_u8_to_f32_magic(ww);
            const float w1 = imma_u8_to_f32_magic(ww >> 8);
            const float w2 = imma_u8_to_f32_magic(ww >> 16);
            const float w3 = imma_u8_to_f32_magic(ww >> 24);
            acc0 = fmaf(w0, x0.x, acc0); acc1 = fmaf(w0, x1.x, acc1);
            acc0 = fmaf(w1, x0.y, acc0); acc1 = fmaf(w1, x1.y, acc1);
            acc0 = fmaf(w2, x0.z, acc0); acc1 = fmaf(w2, x1.z, acc1);
            acc0 = fmaf(w3, x0.w, acc0); acc1 = fmaf(w3, x1.w, acc1);
        };
        // 4 passes x 1 uint4 per half, ZERO SMEM, ZERO pass barriers!
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint4 wv0 = wp0[size_t(p * 8) * 256u];
            const uint4 wv1 = wp1[size_t(p * 8) * 256u];
            const int xoff = p * 512 + k_sub * 64 + k4 * 4;
            const float4 x0a = __ldg(reinterpret_cast<const float4*>(x0b + xoff + 0));
            const float4 x1a = (rows > 1) ? __ldg(reinterpret_cast<const float4*>(x1b + xoff + 0)) : make_float4(0,0,0,0);
            dot4_x(wv0.x, x0a, x1a, a0_h0, a1_h0); dot4_x(wv1.x, x0a, x1a, a0_h1, a1_h1);
            const float4 x0b4 = __ldg(reinterpret_cast<const float4*>(x0b + xoff + 16));
            const float4 x1b4 = (rows > 1) ? __ldg(reinterpret_cast<const float4*>(x1b + xoff + 16)) : make_float4(0,0,0,0);
            dot4_x(wv0.y, x0b4, x1b4, a0_h0, a1_h0); dot4_x(wv1.y, x0b4, x1b4, a0_h1, a1_h1);
            const float4 x0c = __ldg(reinterpret_cast<const float4*>(x0b + xoff + 32));
            const float4 x1c = (rows > 1) ? __ldg(reinterpret_cast<const float4*>(x1b + xoff + 32)) : make_float4(0,0,0,0);
            dot4_x(wv0.z, x0c, x1c, a0_h0, a1_h0); dot4_x(wv1.z, x0c, x1c, a0_h1, a1_h1);
            const float4 x0d = __ldg(reinterpret_cast<const float4*>(x0b + xoff + 48));
            const float4 x1d = (rows > 1) ? __ldg(reinterpret_cast<const float4*>(x1b + xoff + 48)) : make_float4(0,0,0,0);
            dot4_x(wv0.w, x0d, x1d, a0_h0, a1_h0); dot4_x(wv1.w, x0d, x1d, a0_h1, a1_h1);
        }
    }

    // Strictly 2,048 B SMEM (<< 3,072 B 8-CTA/MP cliff on mp_21!).
    __shared__ float sr[2][256];
    auto reduce_store = [&](float a0, float a1, int half) {
        sr[0][tid] = a0;
        sr[1][tid] = a1;
        __syncthreads();
        float v0 = 0.0f, v1 = 0.0f;
        if (k4 == 0) {
            v0 = (sr[0][tid] + sr[0][tid + 1]) + (sr[0][tid + 2] + sr[0][tid + 3]);
            v1 = (sr[1][tid] + sr[1][tid + 1]) + (sr[1][tid + 2] + sr[1][tid + 3]);
        }
        __syncthreads();
        if (k4 == 0) {
            const int slot = k_sub * 8 + r8;
            sr[0][slot] = v0;
            sr[1][slot] = v1;
        }
        __syncthreads();
        if (tid < 8) {
            const int mr = b64 * 64 + sub * 16 + half * 8 + tid;
            if (mr < n_out_padded) {
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s0 += sr[0][k * 8 + tid];
                    s1 += sr[1][k * 8 + tid];
                }
                partials[size_t(ks) * size_t(n_out_padded) + size_t(mr)] = s0;
                if (rows > 1) partials[(4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = s1;
            }
        }
        __syncthreads();
    };
    reduce_store(a0_h0, a1_h0, 0);
    reduce_store(a0_h1, a1_h1, 1);
}

template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_r2_kernel(const float* __restrict__ partials,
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
                                               int hc_lr, int rows, bool qsim = false) {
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
        float s_lo[512];  // 2 rows x 256 floats = 2,048 B
        float s_mix[128]; // 2 rows x 16 cols x 4 streams = 512 B
    } buf;
    __shared__ float s_qa[16];
    static_assert(sizeof(buf) <= 2560u, "gr_up_f32magic_r2 SMEM must stay <= 2,560 B");

    // 1 thread/elem over hc_lr==256: reads 2 rows x 4 ks x 256 floats = 8 KiB/CTA (0 row_amax, 0 quant).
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
        buf.s_lo[tid] = y0;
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
        buf.s_lo[256 + tid] = y1;
        if (qsim) {
            // Diagnostic-only (default OFF): simulate finish_lo_quant U8 round-trip to isolate quantization vs kernel bug.
            __syncthreads();
            if (tid < 16) {
                const int base = (tid >> 3) * 256 + (tid & 7) * 32;
                float m = fabsf(buf.s_lo[base]);
                for (int i = 1; i < 32; ++i) m = fmaxf(m, fabsf(buf.s_lo[base + i]));
                s_qa[tid] = m;
            }
            __syncthreads();
            const float am0 = fmaxf(fmaxf(fmaxf(s_qa[0], s_qa[1]), fmaxf(s_qa[2], s_qa[3])),
                                    fmaxf(fmaxf(s_qa[4], s_qa[5]), fmaxf(s_qa[6], s_qa[7])));
            const float am1 = fmaxf(fmaxf(fmaxf(s_qa[8], s_qa[9]), fmaxf(s_qa[10], s_qa[11])),
                                    fmaxf(fmaxf(s_qa[12], s_qa[13]), fmaxf(s_qa[14], s_qa[15])));
            if (am0 > 0.0f) {
                const float inv0 = 127.0f / am0;
                const float sc0 = am0 * (1.0f / 127.0f);
                const int q0 = max(-127, min(127, __float2int_rn(y0 * inv0)));
                buf.s_lo[tid] = float(q0) * sc0;
            }
            if (rows > 1 && am1 > 0.0f) {
                const float inv1 = 127.0f / am1;
                const float sc1 = am1 * (1.0f / 127.0f);
                const int q1 = max(-127, min(127, __float2int_rn(y1 * inv1)));
                buf.s_lo[256 + tid] = float(q1) * sc1;
            }
            __syncthreads();
        }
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
    __syncthreads(); // WAR barrier before reusing buf.s_lo
    buf.s_lo[tid] = a0;
    buf.s_lo[256 + tid] = a1;
    __syncthreads();
    float s0_r = 0.0f, s1_r = 0.0f;
    if (k4 == 0) {
        s0_r = (buf.s_lo[tid] + buf.s_lo[tid + 1]) + (buf.s_lo[tid + 2] + buf.s_lo[tid + 3]);
        s1_r = (buf.s_lo[256 + tid] + buf.s_lo[256 + tid + 1]) + (buf.s_lo[256 + tid + 2] + buf.s_lo[256 + tid + 3]);
    }
    __syncthreads(); // WAR barrier: all warps finish reading buf.s_lo before any writes buf.s_mix (union alias!)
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
            buf.s_mix[row16 * 4 + c] = fmaf(gr_xn[size_t(c) * 2048u + size_t(d)], sig0, 0.0f);
            if (rows > 1) {
                buf.s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            buf.s_mix[row16 * 4 + c] = sig0;
            if (rows > 1) buf.s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                out_mixed[size_t(r) * 2048u + size_t(d)] = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
            }
        }
    }
}

// Wave X90: Standalone float4-vectorized GR up f32magic v3 (!IS_U4_UP / U8 weights, 128 CTAs x 256T).
// Uses float4 s_lo4[128] (2,048 B) + s_mix[128] (512 B) = 2,560 B raw SMEM (<= 3,072 B, 4x fewer SMEM loads, 0-ULP vs v2).
template <bool UPDATE_R, bool OPT_WARP = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel(const float* __restrict__ partials,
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
                out_mixed[size_t(r) * 2048u + size_t(od)] = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
            }
        }
    } else if (c == 0 && k4 == 0) {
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

// Campaign 3: Standalone O-24 R=3/4 float4-vectorized GR up f32magic v3 (!IS_U4_UP, grid=(128, 2) x 256T).
// blockIdx.y selects row-pair [2*y, 2*y+1] -> preserves 2,560 B SMEM (<=3,072 B) and ~31V, 0-atomic, priv=0.
template <bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r34_kernel(const float* __restrict__ partials,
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

    __shared__ float4 s_lo4[128]; // 2,048 B
    __shared__ float s_mix[128];  // 512 B -> total raw SMEM = 2,560 B (<= 3,072 B)
    float* s_lo = reinterpret_cast<float*>(s_lo4);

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
        s_lo[tid] = y0;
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
        s_lo[256 + tid] = y1;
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
            s_mix[row16 * 4 + c] = fmaf(gr_xn[(size_t(r_base) * 4u + size_t(c)) * 2048u + size_t(d)], sig0, 0.0f);
            if (has_r1) {
                s_mix[(16 + row16) * 4 + c] = fmaf(gr_xn[(size_t(r_base + 1) * 4u + size_t(c)) * 2048u + size_t(d)], sig1, 0.0f);
            }
        } else {
            s_mix[row16 * 4 + c] = sig0;
            if (has_r1) s_mix[(16 + row16) * 4 + c] = sig1;
        }
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int r_abs = r_base + r;
            if (r_abs < rows) {
                const float* m4 = &s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r_abs) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r_abs) * 4u + 3u) * 2048u + size_t(d)];
                out_mixed[size_t(r_abs) * 2048u + size_t(d)] = (fmaf(xv1, m4[1], m4[0]) + fmaf(xv3, m4[3], m4[2])) * 0.25f;
            }
        }
    }
}

// Wave X112: T97 U7 coupled prescale + c13_premux clone of up_128cta_f32magic_v3_vec4_r2_kernel (28V/2592B).
// Requires paired imma_gr_down_136_f32m_smem4k_vec4_prescale_r2_kernel (fused_inj uses sum4 * 4.0f).
