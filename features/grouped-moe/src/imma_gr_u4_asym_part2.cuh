template <int G>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_lo_quant_s8_kernel(const float* __restrict__ partials,
                                  float down_out_scale, int part_stride,
                                  float* __restrict__ gr_lo,
                                  float* __restrict__ out_inj, bool fused_inj,
                                  uint32_t* __restrict__ lo_u32,
                                  float* __restrict__ lo_sc_out,
                                  float* __restrict__ lo_gsum_out,
                                  float up_out_scale, int hc_lr) {
    static_assert(G == 64 || G == 128);
    constexpr int kUpGroups = 256 / G;
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ union {
        float f[256];
        int i[256];
        alignas(4) uint8_t b[256];
    } s_red; // 1,024 B (total 1,088 B <= 2,500 B; reclaims 512 B implicit shfl SMEM)

    const float* pbase = partials + size_t(row) * 4u * size_t(part_stride);
    auto finish_dot = [&](int mr) -> float {
        const float sum4 = pbase[0u * size_t(part_stride) + size_t(mr)]
                         + pbase[1u * size_t(part_stride) + size_t(mr)]
                         + pbase[2u * size_t(part_stride) + size_t(mr)]
                         + pbase[3u * size_t(part_stride) + size_t(mr)];
        return sum4 * down_out_scale;
    };

    if (fused_inj && out_inj && tid < 4) {
        out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
    }

    float y = 0.0f;
    if (tid < hc_lr) {
        const float v = finish_dot(tid) * 0.25f;
        y = gr_asym_siluf(v);
        if (gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
    }

    const float row_amax = gr_asym_block_max_256_smem(fabsf(y), s_red.f, s_wmax);
    const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    int q = 0;
    if (tid < hc_lr && row_amax > 0.0f) {
        q = max(-127, min(127, __float2int_rn(y * lo_inv)));
    }

    s_red.b[tid] = static_cast<uint8_t>(q + 128);
    __syncthreads();
    if (tid < hc_lr && (tid & 3) == 0) {
        lo_u32[size_t(row) * 64u + size_t(tid >> 2)] =
            uint32_t(s_red.b[tid])
            | (uint32_t(s_red.b[tid + 1]) << 8)
            | (uint32_t(s_red.b[tid + 2]) << 16)
            | (uint32_t(s_red.b[tid + 3]) << 24);
    }
    __syncthreads();

    // 0-shfl 32-element sum -> merge 2 groups (G=64) or 4 groups (G=128) -> pre-scale by 0.25f
    s_red.i[tid] = q;
    __syncthreads();
    if (tid < 8) s_wsum[tid] = gr_asym_tree32_sum_i(s_red.i + tid * 32);
    __syncthreads();

    if constexpr (G == 64) {
        if (tid < 4) {
            lo_gsum_out[size_t(row) * size_t(kUpGroups) + size_t(tid)] =
                float(s_wsum[tid * 2] + s_wsum[tid * 2 + 1]) * 0.25f;
        }
    } else {
        if (tid < 2) {
            lo_gsum_out[size_t(row) * size_t(kUpGroups) + size_t(tid)] =
                float(s_wsum[tid * 4 + 0] + s_wsum[tid * 4 + 1] +
                      s_wsum[tid * 4 + 2] + s_wsum[tid * 4 + 3]) * 0.25f;
        }
    }
    if (tid == 0) lo_sc_out[row] = lo_sc;
}

// ============================================================================
// Kernel 4: 128-CTA Asymmetric Group-U4 GR Up + Gate + Mean + Deferred r_io Update
// 100% 1-cycle unsigned __dp4a + centered constant + single offline w_up_bias subtraction.
// Grid: (128), Block: 256, __launch_bounds__(256, 4).
// Raw SMEM: R=1: 276/268 B, R=2: 552/536 B, R=4: 1104/1072 B, R=8: 2208/2144 B (<= 2500 B).
// ============================================================================
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel(const uint32_t* __restrict__ lo_u32,
                                              const float* __restrict__ lo_sc_in,
                                              const float* __restrict__ lo_gsum_in,
                                              const uint4* __restrict__ w_up,
                                              const void* __restrict__ w_up_meta,
                                              const float* __restrict__ w_up_bias,
                                              const float* __restrict__ gr_xn,
                                              float* __restrict__ out_mixed,
                                              float* __restrict__ r_io,
                                              const float* __restrict__ prev_ao,
                                              const float* __restrict__ prev_inj,
                                              int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4 || R == 8 || R == 16);
    constexpr int kUpGroups = 256 / G; // 4 (G=64) or 2 (G=128)
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3 (HC stream)
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;  // 0..2047
    const int mr = c * 2048 + d;     // 0..8191

    constexpr int kRedF = (R >= 8) ? 512 : 256; // 256 for R in {1,2,4}, 512 for R in {8,16} (+0 B on R<=8!)
    __shared__ union {
        uint32_t s_lo[R * 64];
        float s_mix[R * 64];
        float s_red[kRedF];
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    __shared__ float s_gw[R * 4]; // Eliminates 16x redundant SFU sigmoid in UPDATE_R (R=8: 128 B, total <= 2336 B <= 2500 B)

    if constexpr (R == 1) {
        if (tid < 64) buf.s_lo[tid] = lo_u32[tid];
    } else if constexpr (R == 2) {
        if (tid < 128) {
            const int r = tid >> 6;
            buf.s_lo[tid] = (r < rows) ? lo_u32[tid] : 0x80808080u;
        }
    } else if constexpr (R == 4) {
        const int r = tid >> 6;
        buf.s_lo[tid] = (r < rows) ? lo_u32[tid] : 0x80808080u;
    } else if constexpr (R == 8) {
        const int r0 = tid >> 6;
        const int r1 = r0 + 4;
        buf.s_lo[tid]       = (r0 < rows) ? lo_u32[tid]       : 0x80808080u;
        buf.s_lo[256 + tid] = (r1 < rows) ? lo_u32[256 + tid] : 0x80808080u;
    } else {
        const int r0 = tid >> 6;
        buf.s_lo[tid]       = (r0 < rows)      ? lo_u32[tid]       : 0x80808080u;
        buf.s_lo[256 + tid] = (r0 + 4 < rows)  ? lo_u32[256 + tid] : 0x80808080u;
        buf.s_lo[512 + tid] = (r0 + 8 < rows)  ? lo_u32[512 + tid] : 0x80808080u;
        buf.s_lo[768 + tid] = (r0 + 12 < rows) ? lo_u32[768 + tid] : 0x80808080u;
    }
    if (tid < R) {
        s_lo_sc[tid] = (tid < rows) ? lo_sc_in[tid] : 0.0f;
    }
    if (tid < R * kUpGroups) {
        const int r = tid / kUpGroups;
        s_lo_gsum[tid] = (r < rows) ? lo_gsum_in[tid] : 0.0f;
    }
    if constexpr (UPDATE_R) {
        if (tid < R * 4) {
            const int r = tid >> 2;
#if defined(__MUSA_ARCH__)
            s_gw[tid] = (r < rows) ? (2.0f * herd::musa_math::sigmoidf_fast(prev_inj[tid] * 0.25f)) : 0.0f;
#else
            s_gw[tid] = (r < rows) ? (2.0f * (1.0f / (1.0f + __expf(-prev_inj[tid] * 0.25f)))) : 0.0f;
#endif
        }
    }
    __syncthreads();

    if constexpr (UPDATE_R) {
        // 100% coalesced 64B half-warp transactions with 0 SFU __expf (broadcast from s_gw)
        const int u_col = tid & 15;
        const int u_c = (tid >> 4) & 3;
        const int u_r = tid >> 6;
        const int u_d = b16 * 16 + u_col;
        if (u_r < rows) {
            const float gw = s_gw[u_r * 4 + u_c];
            const float ao = prev_ao[size_t(u_r) * 2048u + size_t(u_d)];
            const size_t r_off = (size_t(u_r) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
        if constexpr (R >= 8) {
            const int r2 = 4 + u_r;
            if (r2 < rows) {
                const float gw = s_gw[r2 * 4 + u_c];
                const float ao = prev_ao[size_t(r2) * 2048u + size_t(u_d)];
                const size_t r_off = (size_t(r2) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
        if constexpr (R == 16) {
            const int r3 = 8 + u_r;
            if (r3 < rows) {
                const float gw = s_gw[r3 * 4 + u_c];
                const float ao = prev_ao[size_t(r3) * 2048u + size_t(u_d)];
                const size_t r_off = (size_t(r3) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
            const int r4 = 12 + u_r;
            if (r4 < rows) {
                const float gw = s_gw[r4 * 4 + u_c];
                const float ao = prev_ao[size_t(r4) * 2048u + size_t(u_d)];
                const size_t r_off = (size_t(r4) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a_hi[(R == 16) ? 8 : 1] = {};

    auto accum_word_quad = [&](uint32_t ww, const uint32_t* xp_base, int n_active,
                               uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo, xp_base[0 * 64], d0);
        if (n_active >= 2) d1 = gr_asym_dp4a_u8(lo, xp_base[1 * 64], d1);
        if (n_active >= 4) {
            d2 = gr_asym_dp4a_u8(lo, xp_base[2 * 64], d2);
            d3 = gr_asym_dp4a_u8(lo, xp_base[3 * 64], d3);
        }
        if constexpr (R >= 4) gr_asym_pin_u4(d0, d1, d2, d3);
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi, xp_base[0 * 64 + 4], d0);
        if (n_active >= 2) d1 = gr_asym_dp4a_u8(hi, xp_base[1 * 64 + 4], d1);
        if (n_active >= 4) {
            d2 = gr_asym_dp4a_u8(hi, xp_base[2 * 64 + 4], d2);
            d3 = gr_asym_dp4a_u8(hi, xp_base[3 * 64 + 4], d3);
        }
        if constexpr (R >= 4) gr_asym_pin_u4(d0, d1, d2, d3);
    };

    auto accum_group64 = [&](uint32_t w0, uint32_t w1, uint32_t h2_bits, int off, int g) {
        float sg, mg;
        gr_asym_unpack_h2(h2_bits, sg, mg);
        constexpr int kFirstQuad = (R >= 4) ? 4 : R;
        {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            accum_word_quad(w0, buf.s_lo + off,     kFirstQuad, d0, d1, d2, d3);
            accum_word_quad(w1, buf.s_lo + off + 8, kFirstQuad, d0, d1, d2, d3);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            if constexpr (R >= 2) a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            if constexpr (R >= 4) {
                a2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
                a3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
                gr_asym_pin_f4(a0, a1, a2, a3);
            }
        }
        if constexpr (R >= 8) {
            uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
            accum_word_quad(w0, buf.s_lo + 4 * 64 + off,     4, d4, d5, d6, d7);
            accum_word_quad(w1, buf.s_lo + 4 * 64 + off + 8, 4, d4, d5, d6, d7);
            a4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
            a5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
            a6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
            a7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
            gr_asym_pin_f4(a4, a5, a6, a7);
        }
        if constexpr (R == 16) {
            {
                uint32_t d8 = 0u, d9 = 0u, d10 = 0u, d11 = 0u;
                accum_word_quad(w0, buf.s_lo + 8 * 64 + off,     4, d8, d9, d10, d11);
                accum_word_quad(w1, buf.s_lo + 8 * 64 + off + 8, 4, d8, d9, d10, d11);
                a_hi[0] = fmaf(sg, float(int32_t(d8)  - kCenter), fmaf(mg, s_lo_gsum[8  * kUpGroups + g], a_hi[0]));
                a_hi[1] = fmaf(sg, float(int32_t(d9)  - kCenter), fmaf(mg, s_lo_gsum[9  * kUpGroups + g], a_hi[1]));
                a_hi[2] = fmaf(sg, float(int32_t(d10) - kCenter), fmaf(mg, s_lo_gsum[10 * kUpGroups + g], a_hi[2]));
                a_hi[3] = fmaf(sg, float(int32_t(d11) - kCenter), fmaf(mg, s_lo_gsum[11 * kUpGroups + g], a_hi[3]));
                gr_asym_pin_f4(a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
            }
            {
                uint32_t d12 = 0u, d13 = 0u, d14 = 0u, d15 = 0u;
                accum_word_quad(w0, buf.s_lo + 12 * 64 + off,     4, d12, d13, d14, d15);
                accum_word_quad(w1, buf.s_lo + 12 * 64 + off + 8, 4, d12, d13, d14, d15);
                a_hi[4] = fmaf(sg, float(int32_t(d12) - kCenter), fmaf(mg, s_lo_gsum[12 * kUpGroups + g], a_hi[4]));
                a_hi[5] = fmaf(sg, float(int32_t(d13) - kCenter), fmaf(mg, s_lo_gsum[13 * kUpGroups + g], a_hi[5]));
                a_hi[6] = fmaf(sg, float(int32_t(d14) - kCenter), fmaf(mg, s_lo_gsum[14 * kUpGroups + g], a_hi[6]));
                a_hi[7] = fmaf(sg, float(int32_t(d15) - kCenter), fmaf(mg, s_lo_gsum[15 * kUpGroups + g], a_hi[7]));
                gr_asym_pin_f4(a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
            }
        }
    };

    auto accum_group128 = [&](uint4 wv, uint32_t h2_bits, int off, int g) {
        float sg, mg;
        gr_asym_unpack_h2(h2_bits, sg, mg);
        constexpr int kFirstQuad = (R >= 4) ? 4 : R;
        {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            accum_word_quad(wv.x, buf.s_lo + off + 0,  kFirstQuad, d0, d1, d2, d3);
            accum_word_quad(wv.y, buf.s_lo + off + 8,  kFirstQuad, d0, d1, d2, d3);
            accum_word_quad(wv.z, buf.s_lo + off + 16, kFirstQuad, d0, d1, d2, d3);
            accum_word_quad(wv.w, buf.s_lo + off + 24, kFirstQuad, d0, d1, d2, d3);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            if constexpr (R >= 2) a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            if constexpr (R >= 4) {
                a2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
                a3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
                gr_asym_pin_f4(a0, a1, a2, a3);
            }
        }
        if constexpr (R >= 8) {
            uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
            accum_word_quad(wv.x, buf.s_lo + 4 * 64 + off + 0,  4, d4, d5, d6, d7);
            accum_word_quad(wv.y, buf.s_lo + 4 * 64 + off + 8,  4, d4, d5, d6, d7);
            accum_word_quad(wv.z, buf.s_lo + 4 * 64 + off + 16, 4, d4, d5, d6, d7);
            accum_word_quad(wv.w, buf.s_lo + 4 * 64 + off + 24, 4, d4, d5, d6, d7);
            a4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
            a5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
            a6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
            a7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
            gr_asym_pin_f4(a4, a5, a6, a7);
        }
        if constexpr (R == 16) {
            {
                uint32_t d8 = 0u, d9 = 0u, d10 = 0u, d11 = 0u;
                accum_word_quad(wv.x, buf.s_lo + 8 * 64 + off + 0,  4, d8, d9, d10, d11);
                accum_word_quad(wv.y, buf.s_lo + 8 * 64 + off + 8,  4, d8, d9, d10, d11);
                accum_word_quad(wv.z, buf.s_lo + 8 * 64 + off + 16, 4, d8, d9, d10, d11);
                accum_word_quad(wv.w, buf.s_lo + 8 * 64 + off + 24, 4, d8, d9, d10, d11);
                a_hi[0] = fmaf(sg, float(int32_t(d8)  - kCenter), fmaf(mg, s_lo_gsum[8  * kUpGroups + g], a_hi[0]));
                a_hi[1] = fmaf(sg, float(int32_t(d9)  - kCenter), fmaf(mg, s_lo_gsum[9  * kUpGroups + g], a_hi[1]));
                a_hi[2] = fmaf(sg, float(int32_t(d10) - kCenter), fmaf(mg, s_lo_gsum[10 * kUpGroups + g], a_hi[2]));
                a_hi[3] = fmaf(sg, float(int32_t(d11) - kCenter), fmaf(mg, s_lo_gsum[11 * kUpGroups + g], a_hi[3]));
                gr_asym_pin_f4(a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
            }
            {
                uint32_t d12 = 0u, d13 = 0u, d14 = 0u, d15 = 0u;
                accum_word_quad(wv.x, buf.s_lo + 12 * 64 + off + 0,  4, d12, d13, d14, d15);
                accum_word_quad(wv.y, buf.s_lo + 12 * 64 + off + 8,  4, d12, d13, d14, d15);
                accum_word_quad(wv.z, buf.s_lo + 12 * 64 + off + 16, 4, d12, d13, d14, d15);
                accum_word_quad(wv.w, buf.s_lo + 12 * 64 + off + 24, 4, d12, d13, d14, d15);
                a_hi[4] = fmaf(sg, float(int32_t(d12) - kCenter), fmaf(mg, s_lo_gsum[12 * kUpGroups + g], a_hi[4]));
                a_hi[5] = fmaf(sg, float(int32_t(d13) - kCenter), fmaf(mg, s_lo_gsum[13 * kUpGroups + g], a_hi[5]));
                a_hi[6] = fmaf(sg, float(int32_t(d14) - kCenter), fmaf(mg, s_lo_gsum[14 * kUpGroups + g], a_hi[6]));
                a_hi[7] = fmaf(sg, float(int32_t(d15) - kCenter), fmaf(mg, s_lo_gsum[15 * kUpGroups + g], a_hi[7]));
                gr_asym_pin_f4(a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
            }
        }
    };

    const int k128 = hc_lr >> 7; // 2 (standard hc_lr=256) or 1 (hc_lr=128)
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R10-B3 (HIP-only): Unified rolled k128 loop + pin_u4/pin_f4 stops LLVM from hoisting
    // 64+ simultaneous ds_read_b32 operands (drops <128,16> VGPR from 148/72 -> <= 64, 0 spill!).
    const size_t m_idx1 = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(row16);
#pragma unroll 1
    for (int t = 0; t < k128; ++t) {
        const uint4 wt = wp[size_t(t) * 256u];
        if constexpr (G == 64) {
            const uint2 mt = (k128 == 2)
                ? reinterpret_cast<const uint2*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                : reinterpret_cast<const uint2*>(w_up_meta)[m_idx1];
            accum_group64(wt.x, wt.y, mt.x, t * 32 + 0 + k4, t * 2 + 0);
            accum_group64(wt.z, wt.w, mt.y, t * 32 + 16 + k4, t * 2 + 1);
        } else {
            const uint32_t mt = (k128 == 2)
                ? reinterpret_cast<const uint32_t*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                : reinterpret_cast<const uint32_t*>(w_up_meta)[m_idx1];
            accum_group128(wt, mt, t * 32 + k4, t);
        }
    }
#else
    if (k128 == 2) {
        if constexpr (G == 64) {
            const uint4 m4 = reinterpret_cast<const uint4*>(w_up_meta)[mr];
            {
                const uint4 w0 = wp[0];
                accum_group64(w0.x, w0.y, m4.x, 0 + k4, 0);
                accum_group64(w0.z, w0.w, m4.y, 16 + k4, 1);
            }
            {
                const uint4 w1 = wp[256];
                accum_group64(w1.x, w1.y, m4.z, 32 + k4, 2);
                accum_group64(w1.z, w1.w, m4.w, 48 + k4, 3);
            }
        } else {
            const uint2 m2 = reinterpret_cast<const uint2*>(w_up_meta)[mr];
            accum_group128(wp[0],   m2.x, 0 + k4, 0);
            accum_group128(wp[256], m2.y, 32 + k4, 1);
        }
    } else if (k128 == 1) {
        const uint4 w0 = wp[0];
        const size_t m_idx = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(row16);
        if constexpr (G == 64) {
            const uint2 m2 = reinterpret_cast<const uint2*>(w_up_meta)[m_idx];
            accum_group64(w0.x, w0.y, m2.x, 0 + k4, 0);
            accum_group64(w0.z, w0.w, m2.y, 16 + k4, 1);
        } else {
            const uint32_t mb = reinterpret_cast<const uint32_t*>(w_up_meta)[m_idx];
            accum_group128(w0, mb, 0 + k4, 0);
        }
    }
#endif

    __syncthreads(); // WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    if constexpr (R >= 8) {
        gr_asym_reduce4_f_pair_smem(a0, a1, buf.s_red);
        gr_asym_reduce4_f_pair_smem(a2, a3, buf.s_red);
        gr_asym_reduce4_f_pair_smem(a4, a5, buf.s_red);
        gr_asym_reduce4_f_pair_smem(a6, a7, buf.s_red);
        if constexpr (R == 16) {
            gr_asym_reduce4_f_pair_smem(a_hi[0], a_hi[1], buf.s_red);
            gr_asym_reduce4_f_pair_smem(a_hi[2], a_hi[3], buf.s_red);
            gr_asym_reduce4_f_pair_smem(a_hi[4], a_hi[5], buf.s_red);
            gr_asym_reduce4_f_pair_smem(a_hi[6], a_hi[7], buf.s_red);
        }
    } else {
        gr_asym_reduce4_f_smem(a0, buf.s_red);
        if constexpr (R >= 2) gr_asym_reduce4_f_smem(a1, buf.s_red);
        if constexpr (R >= 4) {
            gr_asym_reduce4_f_smem(a2, buf.s_red);
            gr_asym_reduce4_f_smem(a3, buf.s_red);
        }
    }
    if (k4 == 0) {
        const float b_u4 = w_up_bias[mr];
        auto store_sig = [&](int r, float acc) {
            if (r >= rows) return;
            const float gate = (acc - b_u4) * s_lo_sc[r];
            buf.s_mix[(r * 4 + c) * 16 + row16] = gr_asym_sigmoidf(gate);
        };
        store_sig(0, a0);
        if constexpr (R >= 2) store_sig(1, a1);
        if constexpr (R >= 4) { store_sig(2, a2); store_sig(3, a3); }
        if constexpr (R >= 8) {
            store_sig(4, a4); store_sig(5, a5);
            store_sig(6, a6); store_sig(7, a7);
        }
        if constexpr (R == 16) {
            store_sig(8,  a_hi[0]); store_sig(9,  a_hi[1]);
            store_sig(10, a_hi[2]); store_sig(11, a_hi[3]);
            store_sig(12, a_hi[4]); store_sig(13, a_hi[5]);
            store_sig(14, a_hi[6]); store_sig(15, a_hi[7]);
        }
    }
    __syncthreads();
    // Parallel coalesced 16-lane-contiguous epilogue across all R rows (zero serial row loop!)
    if (tid < R * 16) {
        const int r = tid >> 4;
        const int col16 = tid & 15;
        if (r < rows) {
            const int dd = b16 * 16 + col16;
            const float* gx_r = gr_xn + size_t(r) * 8192u + size_t(dd);
            const float* sm_r = &buf.s_mix[r * 64 + col16];
            const float mh01 = fmaf(gx_r[2048u], sm_r[16], fmaf(gx_r[0u],    sm_r[0],  0.0f));
            const float mh23 = fmaf(gx_r[6144u], sm_r[48], fmaf(gx_r[4096u], sm_r[32], 0.0f));
            out_mixed[size_t(r) * 2048u + size_t(dd)] = (mh01 + mh23) * 0.25f;
        }
    }
}

// ============================================================================
// Kernel 4b (Wave R13-C + X64 D1-A, MUSA 0-shfl & HIP): 128-CTA Single-Pass w_up with Inline Finish + Lo-Quant
// Eliminates standalone imma_gr_finish_lo_quant_s8_kernel launch (80 launches/step)
// while reading w_up strictly 1x across rows in [5..16] (grid = 128u, block = 256).
// Only CTA b16 == 0 writes optional out_inj / gr_lo so CTAs 1..127 never race-write.
// LDS (G=64, R=16, UPDATE_R=true): 4096 + 64 + 256 + 256 + 32 + 32 + 256 = 4,992 B (<= 6,144 B).
// O-12 (0-shfl SMEM finish_up): R=2 G=128 SMEM=2,104 B <= 3,072 B, target <= 48 VGPR (4-Cluster).
// ============================================================================
template <int G, int R, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel(
    const float* __restrict__ partials,
    float down_out_scale, int part_stride,
    float* __restrict__ gr_lo,
    float* __restrict__ out_inj,
    bool fused_inj,
    const uint4* __restrict__ w_up,
    const void* __restrict__ w_up_meta,
    const float* __restrict__ w_up_bias,
    const float* __restrict__ gr_xn,
    float* __restrict__ out_mixed,
    float* __restrict__ r_io,
    const float* __restrict__ prev_ao,
    const float* __restrict__ prev_inj,
    float up_out_scale, int hc_lr, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    constexpr int kUpGroups = 256 / G; // 4 (G=64) or 2 (G=128)
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int b16 = int(blockIdx.x); // 0..127
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3 (HC stream)
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;  // 0..2047
    const int mr = c * 2048 + d;     // 0..8191

    __shared__ union {
        uint32_t s_lo[R * 64];
        float s_mix[R * 64];
        float s_red[512];
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ float s_lo_gsum[R * kUpGroups];
    __shared__ float s_gw[UPDATE_R ? (R * 4) : 1];

    // Phase 1: Wave32 1-wave-per-row 0-barrier inline 4-stream partial reduce + optional
    // out_inj/gr_lo (b16==0 only) + SiLU + Wave32 unsigned-offset lo-quant directly into SMEM.
    // Up to 8 waves process rows in parallel (R in {2,4,8}: 1 pass; R=16: 2 passes) with 0 intra-phase
    // __syncthreads(), 0 extra scratch LDS, and coalesced 128-bit float4 loads.
    {
        const int wave = tid >> 5;   // 0..7 (wave-uniform row index r = pass * 8 + wave)
        const int lane = tid & 31;   // 0..31 (each lane owns 8 contiguous cols [8*lane .. 8*lane+7])
        const int col0 = lane * 8;
        const size_t ps = size_t(part_stride);
        const bool vec4_ok = ((reinterpret_cast<uintptr_t>(partials) & 15u) == 0u) && ((part_stride & 3) == 0);
        constexpr int kPasses = (R + 7) >> 3;
#if !(defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__))
        float* const s_red_f = buf.s_red + wave * 32;
        int* const s_red_i = reinterpret_cast<int*>(buf.s_red) + wave * 32;
        // Keep packed s_lo words in registers until all passes finish reusing buf.s_red (0 extra SMEM).
        uint32_t keep_w0[kPasses];
        uint32_t keep_w1[kPasses];
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            keep_w0[pass] = 0x80808080u;
            keep_w1[pass] = 0x80808080u;
        }
#endif
#pragma unroll 1
        for (int pass = 0; pass < kPasses; ++pass) {
            const int r = pass * 8 + wave;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            if (r < R && r < rows) {
                float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
                float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
#else
            const bool active_row = (r < R && r < rows);
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
            float am = 0.0f;
            if (active_row) {
#endif
                const float* pbase = partials + size_t(r) * 4u * ps;
                auto finish_dot = [&](int col) -> float {
                    const float sum4 = pbase[0u * ps + size_t(col)]
                                     + pbase[1u * ps + size_t(col)]
                                     + pbase[2u * ps + size_t(col)]
                                     + pbase[3u * ps + size_t(col)];
                    return sum4 * down_out_scale;
                };
                if (b16 == 0 && fused_inj && out_inj && lane < 4) {
                    out_inj[size_t(r) * 4u + size_t(lane)] = finish_dot(hc_lr + lane);
                }
                if (col0 + 7 < hc_lr) {
                    float4 s0, s1;
                    if (vec4_ok) {
                        const size_t ps4 = ps >> 2;
                        const float4* p4 = reinterpret_cast<const float4*>(pbase);
                        const float4 a0 = p4[0u * ps4 + size_t(lane * 2 + 0)];
                        const float4 a1 = p4[0u * ps4 + size_t(lane * 2 + 1)];
                        const float4 b0 = p4[1u * ps4 + size_t(lane * 2 + 0)];
                        const float4 b1 = p4[1u * ps4 + size_t(lane * 2 + 1)];
                        const float4 c0 = p4[2u * ps4 + size_t(lane * 2 + 0)];
                        const float4 c1 = p4[2u * ps4 + size_t(lane * 2 + 1)];
                        const float4 d0 = p4[3u * ps4 + size_t(lane * 2 + 0)];
                        const float4 d1 = p4[3u * ps4 + size_t(lane * 2 + 1)];
                        s0 = make_float4(((a0.x + b0.x) + c0.x) + d0.x,
                                         ((a0.y + b0.y) + c0.y) + d0.y,
                                         ((a0.z + b0.z) + c0.z) + d0.z,
                                         ((a0.w + b0.w) + c0.w) + d0.w);
                        s1 = make_float4(((a1.x + b1.x) + c1.x) + d1.x,
                                         ((a1.y + b1.y) + c1.y) + d1.y,
                                         ((a1.z + b1.z) + c1.z) + d1.z,
                                         ((a1.w + b1.w) + c1.w) + d1.w);
                    } else {
                        auto sum4_at = [&](int c_i) -> float {
                            return ((pbase[0u * ps + size_t(c_i)] + pbase[1u * ps + size_t(c_i)])
                                  + pbase[2u * ps + size_t(c_i)]) + pbase[3u * ps + size_t(c_i)];
                        };
                        s0 = make_float4(sum4_at(col0 + 0), sum4_at(col0 + 1), sum4_at(col0 + 2), sum4_at(col0 + 3));
                        s1 = make_float4(sum4_at(col0 + 4), sum4_at(col0 + 5), sum4_at(col0 + 6), sum4_at(col0 + 7));
                    }
                    y0 = gr_asym_siluf((s0.x * down_out_scale) * 0.25f);
                    y1 = gr_asym_siluf((s0.y * down_out_scale) * 0.25f);
                    y2 = gr_asym_siluf((s0.z * down_out_scale) * 0.25f);
                    y3 = gr_asym_siluf((s0.w * down_out_scale) * 0.25f);
                    y4 = gr_asym_siluf((s1.x * down_out_scale) * 0.25f);
                    y5 = gr_asym_siluf((s1.y * down_out_scale) * 0.25f);
                    y6 = gr_asym_siluf((s1.z * down_out_scale) * 0.25f);
                    y7 = gr_asym_siluf((s1.w * down_out_scale) * 0.25f);
                    if (b16 == 0 && gr_lo) {
                        const size_t go = size_t(r) * size_t(hc_lr) + size_t(col0);
                        gr_lo[go + 0u] = y0; gr_lo[go + 1u] = y1;
                        gr_lo[go + 2u] = y2; gr_lo[go + 3u] = y3;
                        gr_lo[go + 4u] = y4; gr_lo[go + 5u] = y5;
                        gr_lo[go + 6u] = y6; gr_lo[go + 7u] = y7;
                    }
                } else if (col0 < hc_lr) {
                    float ys[8] = {};
                    for (int j = 0; j < 8; ++j) {
                        if (col0 + j < hc_lr) {
                            ys[j] = gr_asym_siluf(finish_dot(col0 + j) * 0.25f);
                            if (b16 == 0 && gr_lo) {
                                gr_lo[size_t(r) * size_t(hc_lr) + size_t(col0 + j)] = ys[j];
                            }
                        }
                    }
                    y0 = ys[0]; y1 = ys[1]; y2 = ys[2]; y3 = ys[3];
                    y4 = ys[4]; y5 = ys[5]; y6 = ys[6]; y7 = ys[7];
                }
#if !defined(__MUSA_BUILD__) && (defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__))
                // Restore warp-shuffle Phase-1 reduction on HIP (drops 8 CTA barriers injected by MUSA O-12).
                float am = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                                 fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                const float lo_sc = ((am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
                const float lo_inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                int qs = 0;
                if (col0 < hc_lr && am > 0.0f) {
                    auto q1 = [&](float yv) -> int { return max(-127, min(127, __float2int_rn(yv * lo_inv))); };
                    const int q0 = q1(y0), q1v = q1(y1), q2 = q1(y2), q3 = q1(y3);
                    const int q4 = q1(y4), q5 = q1(y5), q6 = q1(y6), q7 = q1(y7);
                    buf.s_lo[r * 64 + lane * 2 + 0] = uint32_t(q0 + 128) | (uint32_t(q1v + 128) << 8)
                                                    | (uint32_t(q2 + 128) << 16) | (uint32_t(q3 + 128) << 24);
                    buf.s_lo[r * 64 + lane * 2 + 1] = uint32_t(q4 + 128) | (uint32_t(q5 + 128) << 8)
                                                    | (uint32_t(q6 + 128) << 16) | (uint32_t(q7 + 128) << 24);
                    qs = (q0 + q1v + q2 + q3) + (q4 + q5 + q6 + q7);
                } else {
                    buf.s_lo[r * 64 + lane * 2 + 0] = 0x80808080u;
                    buf.s_lo[r * 64 + lane * 2 + 1] = 0x80808080u;
                }
                qs += __shfl_xor_sync(0xffffffffu, qs, 1);
                qs += __shfl_xor_sync(0xffffffffu, qs, 2);
                qs += __shfl_xor_sync(0xffffffffu, qs, 4);
                if constexpr (G == 64) {
                    if ((lane & 7) == 0) {
                        s_lo_gsum[r * kUpGroups + (lane >> 3)] = float(qs) * 0.25f;
                    }
                } else {
                    qs += __shfl_xor_sync(0xffffffffu, qs, 8);
                    if ((lane & 15) == 0) {
                        s_lo_gsum[r * kUpGroups + (lane >> 4)] = float(qs) * 0.25f;
                    }
                }
                if (lane == 0) s_lo_sc[r] = lo_sc;
            } else if (r < R) {
                buf.s_lo[r * 64 + lane * 2 + 0] = 0x80808080u;
                buf.s_lo[r * 64 + lane * 2 + 1] = 0x80808080u;
                if (lane < kUpGroups) s_lo_gsum[r * kUpGroups + lane] = 0.0f;
                if (lane == 0) s_lo_sc[r] = 0.0f;
            }
#else
                am = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                           fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
            }
            // O-12 0-shfl SMEM tree max reduction per wave (reuses buf.s_red, 0 extra SMEM)
            s_red_f[lane] = am;
            __syncthreads();
            if (lane < 16) s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 16]);
            __syncthreads();
            if (lane < 8)  s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 8]);
            __syncthreads();
            if (lane < 4)  s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 4]);
            __syncthreads();
            if (lane < 2)  s_red_f[lane] = fmaxf(s_red_f[lane], s_red_f[lane + 2]);
            __syncthreads();
            const float am_max = fmaxf(s_red_f[0], s_red_f[1]);
            int qs = 0;
            if (active_row) {
                const float lo_sc = ((am_max > 0.0f) ? (am_max * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
                const float lo_inv = (am_max > 0.0f) ? (127.0f / am_max) : 0.0f;
                if (col0 < hc_lr && am_max > 0.0f) {
                    auto q1 = [&](float yv) -> int { return max(-127, min(127, __float2int_rn(yv * lo_inv))); };
                    const int q0 = q1(y0), q1v = q1(y1), q2 = q1(y2), q3 = q1(y3);
                    const int q4 = q1(y4), q5 = q1(y5), q6 = q1(y6), q7 = q1(y7);
                    keep_w0[pass] = uint32_t(q0 + 128) | (uint32_t(q1v + 128) << 8)
                                  | (uint32_t(q2 + 128) << 16) | (uint32_t(q3 + 128) << 24);
                    keep_w1[pass] = uint32_t(q4 + 128) | (uint32_t(q5 + 128) << 8)
                                  | (uint32_t(q6 + 128) << 16) | (uint32_t(q7 + 128) << 24);
                    qs = (q0 + q1v + q2 + q3) + (q4 + q5 + q6 + q7);
                }
                if (lane == 0) s_lo_sc[r] = lo_sc;
            } else if (r < R) {
                if (lane < kUpGroups) s_lo_gsum[r * kUpGroups + lane] = 0.0f;
                if (lane == 0) s_lo_sc[r] = 0.0f;
            }
            // Ensure all lanes finished reading am_max from s_red_f before reusing for qs.
            __syncthreads();
            s_red_i[lane] = qs;
            __syncthreads();
            if (active_row) {
                if constexpr (G == 64) {
                    if ((lane & 7) == 0) {
                        const int gsum = ((s_red_i[lane + 0] + s_red_i[lane + 1])
                                        + (s_red_i[lane + 2] + s_red_i[lane + 3]))
                                       + ((s_red_i[lane + 4] + s_red_i[lane + 5])
                                        + (s_red_i[lane + 6] + s_red_i[lane + 7]));
                        s_lo_gsum[r * kUpGroups + (lane >> 3)] = float(gsum) * 0.25f;
                    }
                } else {
                    if ((lane & 15) == 0) {
                        int gsum = 0;
#pragma unroll
                        for (int k = 0; k < 16; ++k) gsum += s_red_i[lane + k];
                        s_lo_gsum[r * kUpGroups + (lane >> 4)] = float(gsum) * 0.25f;
                    }
                }
            }
            __syncthreads();
#endif
        }
#if !(defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__))
        // All passes finished reading buf.s_red; materialize packed s_lo words.
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            const int r = pass * 8 + wave;
            if (r < R) {
                buf.s_lo[r * 64 + lane * 2 + 0] = keep_w0[pass];
                buf.s_lo[r * 64 + lane * 2 + 1] = keep_w1[pass];
            }
        }
#endif
    }

    if constexpr (UPDATE_R) {
        if (tid < R * 4) {
            const int r = tid >> 2;
            s_gw[tid] = (r < rows) ? (2.0f * gr_asym_sigmoidf(prev_inj[tid] * 0.25f)) : 0.0f;
        }
    }
    __syncthreads();

    if constexpr (UPDATE_R) {
        const int u_col = tid & 15;
        const int u_c = (tid >> 4) & 3;
        const int u_r = tid >> 6;
        const int u_d = b16 * 16 + u_col;
#pragma unroll 1
        for (int base = 0; base < R; base += 4) {
            const int rr = base + u_r;
            if (rr < R && rr < rows) {
                const float gw = s_gw[rr * 4 + u_c];
                const float ao = prev_ao[size_t(rr) * 2048u + size_t(u_d)];
                const size_t r_off = (size_t(rr) * 4u + size_t(u_c)) * 2048u + size_t(u_d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }

    // Phase 2: 128-CTA Single-Pass Asymmetric Group-U4 Up + Gate + Mean (rolled k128 + pin_u4/f4)
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a_hi[(R == 16) ? 8 : 1] = {};

    auto accum_word_pair = [&](uint32_t ww, const uint32_t* xp_base,
                               uint32_t& d0, uint32_t& d1) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo, xp_base[0 * 64], d0);
        d1 = gr_asym_dp4a_u8(lo, xp_base[1 * 64], d1);
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi, xp_base[0 * 64 + 4], d0);
        d1 = gr_asym_dp4a_u8(hi, xp_base[1 * 64 + 4], d1);
    };

    auto accum_word_quad = [&](uint32_t ww, const uint32_t* xp_base,
                               uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(lo, xp_base[0 * 64], d0);
        d1 = gr_asym_dp4a_u8(lo, xp_base[1 * 64], d1);
        d2 = gr_asym_dp4a_u8(lo, xp_base[2 * 64], d2);
        d3 = gr_asym_dp4a_u8(lo, xp_base[3 * 64], d3);
        gr_asym_pin_u4(d0, d1, d2, d3);
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        d0 = gr_asym_dp4a_u8(hi, xp_base[0 * 64 + 4], d0);
        d1 = gr_asym_dp4a_u8(hi, xp_base[1 * 64 + 4], d1);
        d2 = gr_asym_dp4a_u8(hi, xp_base[2 * 64 + 4], d2);
        d3 = gr_asym_dp4a_u8(hi, xp_base[3 * 64 + 4], d3);
        gr_asym_pin_u4(d0, d1, d2, d3);
    };

    auto accum_group64 = [&](uint32_t w0, uint32_t w1, uint32_t h2_bits, int off, int g) {
        float sg, mg;
        gr_asym_unpack_h2(h2_bits, sg, mg);
        if constexpr (R == 2) {
            uint32_t d0 = 0u, d1 = 0u;
            accum_word_pair(w0, buf.s_lo + off,     d0, d1);
            accum_word_pair(w1, buf.s_lo + off + 8, d0, d1);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            gr_asym_pin_f2(a0, a1);
        } else {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            accum_word_quad(w0, buf.s_lo + off,     d0, d1, d2, d3);
            accum_word_quad(w1, buf.s_lo + off + 8, d0, d1, d2, d3);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            a2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
            a3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
            gr_asym_pin_f4(a0, a1, a2, a3);
        }
        if constexpr (R >= 8) {
            uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
            accum_word_quad(w0, buf.s_lo + 4 * 64 + off,     d4, d5, d6, d7);
            accum_word_quad(w1, buf.s_lo + 4 * 64 + off + 8, d4, d5, d6, d7);
            a4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
            a5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
            a6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
            a7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
            gr_asym_pin_f4(a4, a5, a6, a7);
        }
        if constexpr (R == 16) {
            {
                uint32_t d8 = 0u, d9 = 0u, d10 = 0u, d11 = 0u;
                accum_word_quad(w0, buf.s_lo + 8 * 64 + off,     d8, d9, d10, d11);
                accum_word_quad(w1, buf.s_lo + 8 * 64 + off + 8, d8, d9, d10, d11);
                a_hi[0] = fmaf(sg, float(int32_t(d8)  - kCenter), fmaf(mg, s_lo_gsum[8  * kUpGroups + g], a_hi[0]));
                a_hi[1] = fmaf(sg, float(int32_t(d9)  - kCenter), fmaf(mg, s_lo_gsum[9  * kUpGroups + g], a_hi[1]));
                a_hi[2] = fmaf(sg, float(int32_t(d10) - kCenter), fmaf(mg, s_lo_gsum[10 * kUpGroups + g], a_hi[2]));
                a_hi[3] = fmaf(sg, float(int32_t(d11) - kCenter), fmaf(mg, s_lo_gsum[11 * kUpGroups + g], a_hi[3]));
                gr_asym_pin_f4(a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
            }
            {
                uint32_t d12 = 0u, d13 = 0u, d14 = 0u, d15 = 0u;
                accum_word_quad(w0, buf.s_lo + 12 * 64 + off,     d12, d13, d14, d15);
                accum_word_quad(w1, buf.s_lo + 12 * 64 + off + 8, d12, d13, d14, d15);
                a_hi[4] = fmaf(sg, float(int32_t(d12) - kCenter), fmaf(mg, s_lo_gsum[12 * kUpGroups + g], a_hi[4]));
                a_hi[5] = fmaf(sg, float(int32_t(d13) - kCenter), fmaf(mg, s_lo_gsum[13 * kUpGroups + g], a_hi[5]));
                a_hi[6] = fmaf(sg, float(int32_t(d14) - kCenter), fmaf(mg, s_lo_gsum[14 * kUpGroups + g], a_hi[6]));
                a_hi[7] = fmaf(sg, float(int32_t(d15) - kCenter), fmaf(mg, s_lo_gsum[15 * kUpGroups + g], a_hi[7]));
                gr_asym_pin_f4(a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
            }
        }
    };

    auto accum_group128 = [&](uint4 wv, uint32_t h2_bits, int off, int g) {
        float sg, mg;
        gr_asym_unpack_h2(h2_bits, sg, mg);
        if constexpr (R == 2) {
            uint32_t d0 = 0u, d1 = 0u;
            accum_word_pair(wv.x, buf.s_lo + off + 0,  d0, d1);
            accum_word_pair(wv.y, buf.s_lo + off + 8,  d0, d1);
            accum_word_pair(wv.z, buf.s_lo + off + 16, d0, d1);
            accum_word_pair(wv.w, buf.s_lo + off + 24, d0, d1);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            gr_asym_pin_f2(a0, a1);
        } else {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            accum_word_quad(wv.x, buf.s_lo + off + 0,  d0, d1, d2, d3);
            accum_word_quad(wv.y, buf.s_lo + off + 8,  d0, d1, d2, d3);
            accum_word_quad(wv.z, buf.s_lo + off + 16, d0, d1, d2, d3);
            accum_word_quad(wv.w, buf.s_lo + off + 24, d0, d1, d2, d3);
            a0 = fmaf(sg, float(int32_t(d0) - kCenter), fmaf(mg, s_lo_gsum[0 * kUpGroups + g], a0));
            a1 = fmaf(sg, float(int32_t(d1) - kCenter), fmaf(mg, s_lo_gsum[1 * kUpGroups + g], a1));
            a2 = fmaf(sg, float(int32_t(d2) - kCenter), fmaf(mg, s_lo_gsum[2 * kUpGroups + g], a2));
            a3 = fmaf(sg, float(int32_t(d3) - kCenter), fmaf(mg, s_lo_gsum[3 * kUpGroups + g], a3));
            gr_asym_pin_f4(a0, a1, a2, a3);
        }
        if constexpr (R >= 8) {
            uint32_t d4 = 0u, d5 = 0u, d6 = 0u, d7 = 0u;
            accum_word_quad(wv.x, buf.s_lo + 4 * 64 + off + 0,  d4, d5, d6, d7);
            accum_word_quad(wv.y, buf.s_lo + 4 * 64 + off + 8,  d4, d5, d6, d7);
            accum_word_quad(wv.z, buf.s_lo + 4 * 64 + off + 16, d4, d5, d6, d7);
            accum_word_quad(wv.w, buf.s_lo + 4 * 64 + off + 24, d4, d5, d6, d7);
            a4 = fmaf(sg, float(int32_t(d4) - kCenter), fmaf(mg, s_lo_gsum[4 * kUpGroups + g], a4));
            a5 = fmaf(sg, float(int32_t(d5) - kCenter), fmaf(mg, s_lo_gsum[5 * kUpGroups + g], a5));
            a6 = fmaf(sg, float(int32_t(d6) - kCenter), fmaf(mg, s_lo_gsum[6 * kUpGroups + g], a6));
            a7 = fmaf(sg, float(int32_t(d7) - kCenter), fmaf(mg, s_lo_gsum[7 * kUpGroups + g], a7));
            gr_asym_pin_f4(a4, a5, a6, a7);
        }
        if constexpr (R == 16) {
            {
                uint32_t d8 = 0u, d9 = 0u, d10 = 0u, d11 = 0u;
                accum_word_quad(wv.x, buf.s_lo + 8 * 64 + off + 0,  d8, d9, d10, d11);
                accum_word_quad(wv.y, buf.s_lo + 8 * 64 + off + 8,  d8, d9, d10, d11);
                accum_word_quad(wv.z, buf.s_lo + 8 * 64 + off + 16, d8, d9, d10, d11);
                accum_word_quad(wv.w, buf.s_lo + 8 * 64 + off + 24, d8, d9, d10, d11);
                a_hi[0] = fmaf(sg, float(int32_t(d8)  - kCenter), fmaf(mg, s_lo_gsum[8  * kUpGroups + g], a_hi[0]));
                a_hi[1] = fmaf(sg, float(int32_t(d9)  - kCenter), fmaf(mg, s_lo_gsum[9  * kUpGroups + g], a_hi[1]));
                a_hi[2] = fmaf(sg, float(int32_t(d10) - kCenter), fmaf(mg, s_lo_gsum[10 * kUpGroups + g], a_hi[2]));
                a_hi[3] = fmaf(sg, float(int32_t(d11) - kCenter), fmaf(mg, s_lo_gsum[11 * kUpGroups + g], a_hi[3]));
                gr_asym_pin_f4(a_hi[0], a_hi[1], a_hi[2], a_hi[3]);
            }
            {
                uint32_t d12 = 0u, d13 = 0u, d14 = 0u, d15 = 0u;
                accum_word_quad(wv.x, buf.s_lo + 12 * 64 + off + 0,  d12, d13, d14, d15);
                accum_word_quad(wv.y, buf.s_lo + 12 * 64 + off + 8,  d12, d13, d14, d15);
                accum_word_quad(wv.z, buf.s_lo + 12 * 64 + off + 16, d12, d13, d14, d15);
                accum_word_quad(wv.w, buf.s_lo + 12 * 64 + off + 24, d12, d13, d14, d15);
                a_hi[4] = fmaf(sg, float(int32_t(d12) - kCenter), fmaf(mg, s_lo_gsum[12 * kUpGroups + g], a_hi[4]));
                a_hi[5] = fmaf(sg, float(int32_t(d13) - kCenter), fmaf(mg, s_lo_gsum[13 * kUpGroups + g], a_hi[5]));
                a_hi[6] = fmaf(sg, float(int32_t(d14) - kCenter), fmaf(mg, s_lo_gsum[14 * kUpGroups + g], a_hi[6]));
                a_hi[7] = fmaf(sg, float(int32_t(d15) - kCenter), fmaf(mg, s_lo_gsum[15 * kUpGroups + g], a_hi[7]));
                gr_asym_pin_f4(a_hi[4], a_hi[5], a_hi[6], a_hi[7]);
            }
        }
    };

    const int k128 = hc_lr >> 7; // 2 (standard hc_lr=256) or 1 (hc_lr=128)
    const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
    const size_t m_idx1 = (size_t(c * 32 + b64) * 4u + size_t(sub16)) * 16u + size_t(row16);
#pragma unroll 1
    for (int t = 0; t < k128; ++t) {
        const uint4 wt = wp[size_t(t) * 256u];
        if constexpr (G == 64) {
            const uint2 mt = (k128 == 2)
                ? reinterpret_cast<const uint2*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                : reinterpret_cast<const uint2*>(w_up_meta)[m_idx1];
            accum_group64(wt.x, wt.y, mt.x, t * 32 + 0 + k4, t * 2 + 0);
            accum_group64(wt.z, wt.w, mt.y, t * 32 + 16 + k4, t * 2 + 1);
        } else {
            const uint32_t mt = (k128 == 2)
                ? reinterpret_cast<const uint32_t*>(w_up_meta)[size_t(mr) * 2u + size_t(t)]
                : reinterpret_cast<const uint32_t*>(w_up_meta)[m_idx1];
            accum_group128(wt, mt, t * 32 + k4, t);
        }
    }

    __syncthreads(); // Convergent WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    gr_asym_reduce4_f_pair_smem(a0, a1, buf.s_red);
    if constexpr (R >= 4) gr_asym_reduce4_f_pair_smem(a2, a3, buf.s_red);
    if constexpr (R >= 8) {
        gr_asym_reduce4_f_pair_smem(a4, a5, buf.s_red);
        gr_asym_reduce4_f_pair_smem(a6, a7, buf.s_red);
    }
    if constexpr (R == 16) {
        gr_asym_reduce4_f_pair_smem(a_hi[0], a_hi[1], buf.s_red);
        gr_asym_reduce4_f_pair_smem(a_hi[2], a_hi[3], buf.s_red);
        gr_asym_reduce4_f_pair_smem(a_hi[4], a_hi[5], buf.s_red);
        gr_asym_reduce4_f_pair_smem(a_hi[6], a_hi[7], buf.s_red);
    }
    if (k4 == 0) {
        const float b_u4 = w_up_bias[mr];
        auto store_sig = [&](int r, float acc) {
            if (r >= rows) return;
            const float gate = (acc - b_u4) * s_lo_sc[r];
            buf.s_mix[(r * 4 + c) * 16 + row16] = gr_asym_sigmoidf(gate);
        };
        store_sig(0, a0); store_sig(1, a1);
        if constexpr (R >= 4) { store_sig(2, a2); store_sig(3, a3); }
        if constexpr (R >= 8) {
            store_sig(4, a4); store_sig(5, a5); store_sig(6, a6); store_sig(7, a7);
        }
        if constexpr (R == 16) {
            store_sig(8,  a_hi[0]); store_sig(9,  a_hi[1]);
            store_sig(10, a_hi[2]); store_sig(11, a_hi[3]);
            store_sig(12, a_hi[4]); store_sig(13, a_hi[5]);
            store_sig(14, a_hi[6]); store_sig(15, a_hi[7]);
        }
    }
    __syncthreads();
    if (tid < R * 16) {
        const int r = tid >> 4;
        const int col16 = tid & 15;
        if (r < rows) {
            const int dd = b16 * 16 + col16;
            const float* gx_r = gr_xn + size_t(r) * 8192u + size_t(dd);
            const float* sm_r = &buf.s_mix[r * 64 + col16];
            const float mh01 = fmaf(gx_r[2048u], sm_r[16], fmaf(gx_r[0u],    sm_r[0],  0.0f));
            const float mh23 = fmaf(gx_r[6144u], sm_r[48], fmaf(gx_r[4096u], sm_r[32], 0.0f));
            out_mixed[size_t(r) * 2048u + size_t(dd)] = (mh01 + mh23) * 0.25f;
        }
    }
}


// ============================================================================
// Kernel 5: General Unsigned-Offset Grouped Activation Quantizer (Prefill & Dense Decode)
// Supports arbitrary n_in >= 128 (n_in % 128 == 0, including n_in == 256 and n_in == 8192)
// and arbitrary rows >= 1 with safe stride loop.
// Grid: (rows), Block: 256, __launch_bounds__(256, 4), raw SMEM = 64 B.
// ============================================================================
template <int G>
__global__ void __launch_bounds__(256, 4)
imma_quant_compact_s8_grouped_kernel(const float* __restrict__ x,
                                     uint32_t* __restrict__ dst_u32,
                                     float* __restrict__ dst_sc,
                                     float* __restrict__ dst_gsum,
                                     int32_t* __restrict__ dst_xsum,
                                     int n_in) {
    static_assert(G == 64 || G == 128);
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int n4 = n_in >> 2;
    const int n_groups = n_in / G;
    const float4* x4 = reinterpret_cast<const float4*>(x + size_t(row) * size_t(n_in));

    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ union {
        float f[256];
        int i[256];
    } s_red; // 1,024 B (total 1,088 B <= 2,500 B; reclaims 512 B implicit shfl SMEM)

    float am = 0.0f;
#pragma unroll 1
    for (int v = tid; v < n4; v += 256) {
        const float4 f = x4[v];
        const float fa = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
        am = fmaxf(am, fa);
    }
    const float amax = gr_asym_block_max_256_smem(am, s_red.f, s_wmax);
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) dst_sc[row] = sc;

    uint32_t* out_u32 = dst_u32 + size_t(row) * size_t(n4);
    float* out_gsum = dst_gsum + size_t(row) * size_t(n_groups);

    int row_xsum = 0;
#pragma unroll 1
    for (int v_base = 0; v_base < n4; v_base += 256) {
        const int v = v_base + tid;
        int q4_sum = 0;
        if (v < n4) {
            if (amax > 0.0f) {
                out_u32[v] = gr_asym_pack4_u8_from_f4(x4[v], qinv, q4_sum);
            } else {
                out_u32[v] = 0x80808080u;
            }
        }
        row_xsum += q4_sum;
        s_red.i[tid] = q4_sum;
        __syncthreads();
        if constexpr (G == 64) {
            if (tid < 16) {
                const int g = (v_base >> 4) + tid;
                if (g < n_groups) out_gsum[g] = float(gr_asym_tree16_sum_i(s_red.i + tid * 16)) * 0.25f;
            }
        } else {
            if (tid < 8) {
                const int g = (v_base >> 5) + tid;
                if (g < n_groups) out_gsum[g] = float(gr_asym_tree32_sum_i(s_red.i + tid * 32)) * 0.25f;
            }
        }
        __syncthreads(); // Convergent WAR barrier before next v_base or row_xsum reuses s_red.i
    }

    s_red.i[tid] = row_xsum;
    __syncthreads();
    if (tid < 8) s_wsum[tid] = gr_asym_tree32_sum_i(s_red.i + tid * 32);
    __syncthreads();
    if (tid == 0) {
        int tot = s_wsum[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) tot += s_wsum[i];
        dst_xsum[row] = tot;
    }
}

// Wave R9-B: Remove post-__syncthreads() read-only volatile on HIP to eliminate 24x unintended flat_load glc/dlc
// cache-bypass penalties per dense kernel while preserving exact MUSA anti-LICM __volatile__ semantics.
#if defined(__HIP_DEVICE_COMPILE__)
#define GR_ASYM_EP_REF(s) const auto& ep = (s)
#else
#define GR_ASYM_EP_REF(s) const __volatile__ auto& ep = (s)
#endif

// ============================================================================
// Kernel 6: General Asymmetric Group-U4 + U8 Tail Dense Decode / Prefill GEMM
// Grid: ((n_out + 15) / 16, (rows + R - 1) / R, 1), Block: 256, __launch_bounds__(256, 4).
// Raw SMEM: sx[512] (2048 B) + s_gsum[2048/G] (128 B / 64 B) = 2176 B / 2112 B (<= 2500 B).
// ============================================================================
template <int G, int R, bool META_ROWMAJOR>
__global__ void __launch_bounds__(256, 4)
imma_u4_asym_dense_rN_prequant_kernel(const uint4* __restrict__ w_u4,
                                      const void* __restrict__ w_meta,
                                      const uint4* __restrict__ w_tail,
                                      const float* __restrict__ w_tail_scales,
                                      const float* __restrict__ w_u4_bias,
                                      const uint32_t* __restrict__ w_tail_bias,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_sc,
                                      const float* __restrict__ x_gsum,
                                      const int32_t* __restrict__ x_xsum,
                                      float* __restrict__ y,
                                      int n_in, int n_out, int u4_rows, int tail_rows,
