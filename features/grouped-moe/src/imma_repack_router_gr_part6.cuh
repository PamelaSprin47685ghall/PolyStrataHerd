template <int R, bool IS_U4_UP>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_inline_lo_128cta_rN_kernel(const float* __restrict__ gr_lo,
                                      const uint4* __restrict__ w_up,
                                      const float* __restrict__ wu_scales,
                                      const uint32_t* __restrict__ wu_sums,
                                      const float* __restrict__ gr_xn,
                                      float* __restrict__ out_mixed,
                                      float up_out_scale, int hc_lr, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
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
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 64];   // R=8: 2,048 B
        uint32_t s_red[512];   // 2,048 B
    } buf;
    __shared__ union {
        float f[64];
        uint32_t u[64];
    } s_q;
    __shared__ float s_q8[8];
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    static_assert(sizeof(buf) + sizeof(s_q) + sizeof(s_q8) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2700u,
                  "gr_up_inline_lo_128cta raw SMEM must stay <= 2,700 B (<< 3 KiB cliff)");

    // Phase 1: 64T float4 0-shfl inline quantization of SLC-hot gr_lo (1 KiB/row, 0-ULP vs finish_lo_quant).
    const int n4 = hc_lr >> 2; // 32 (hc_lr=128) or 64 (hc_lr=256)
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < n4) {
            v4 = reinterpret_cast<const float4*>(gr_lo + size_t(r) * size_t(hc_lr))[tid];
            s_q.f[tid] = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
        }
        __syncthreads();
        if (tid < 8) {
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = tid * 8 + k;
                if (idx < n4) m = fmaxf(m, s_q.f[idx]);
            }
            s_q8[tid] = m;
        }
        __syncthreads();
        const float row_amax = fmaxf(fmaxf(fmaxf(s_q8[0], s_q8[1]), fmaxf(s_q8[2], s_q8[3])),
                                     fmaxf(fmaxf(s_q8[4], s_q8[5]), fmaxf(s_q8[6], s_q8[7])));
        if (tid < n4) {
            uint32_t lsum = 0u;
            if (row_amax > 0.0f) {
                const float lo_inv = 127.0f / row_amax;
                buf.s_lo[r * 64 + tid] = pack4_u8_from_f4(v4, lo_inv, lsum);
            } else {
                buf.s_lo[r * 64 + tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
            s_q.u[tid] = lsum;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t tot_su = 0u;
#pragma unroll 1
            for (int k = 0; k < n4; ++k) tot_su += s_q.u[k];
            s_lo_sc[r] = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            s_lo_su[r] = tot_su;
        }
        if (r + 1 < rows) __syncthreads();
    }
    if (rows < R) {
#pragma unroll 1
        for (int r = rows; r < R; ++r) {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
        }
        if (tid < R && tid >= rows) {
            s_lo_sc[tid] = 0.0f;
            s_lo_su[tid] = 0u;
        }
    }
    __syncthreads();

    // Phase 2: 128-CTA 4-stream-parallel w_up GEMV + sigmoidf_fast gate + exact 4-stream mean.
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
                if constexpr (R >= 4) {
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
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
                if constexpr (R >= 4) {
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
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

    __syncthreads(); // WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    if constexpr (R >= 4) {
        imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
        imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);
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
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        if constexpr (R >= 4) {
            store_stream(2, a2);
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
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}

// Wave X65-D2: 64-CTA 0-shfl GR Down for DO_MOE=false (hc_ffn, 40x/beat) rows in {3, 4}.
// Opt-in via musa_gr_fpd_r34=1 (default OFF, fail-closed); leaves the retired R==4
// fused single-kernel path and the existing R==2 split path untouched. Uses 4-pass chunking
// over sm.sx[512] (kStride=128, kPasses=4) so static SMEM stays exactly 2,656 B (<< 3,072 B
// 4-Cluster hard limit): sm 2048B + sr_w 256B + s_xsc 16B + s_xsu 16B + sr_inj 256B +
// sr_inj_w 64B = 2656B. Consumes seg_* scratch written by imma_gr_fused_prep_r2_kernel
// (r_io read-only; deferred r_io update executes race-free in finish_up UPDATE_R=true).
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_fpd_r34_down_64cta_kernel(const uint4* __restrict__ w,
                                   const uint32_t* __restrict__ seg_u32,
                                   const float* __restrict__ seg_sc,
                                   const uint32_t* __restrict__ seg_su,
                                   float* __restrict__ partials,
                                   int n_in, int n_out_padded, int rows,
                                   int inj_row_base) {
    constexpr int R = 4;
    if (rows < 3 || rows > 4) return;
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    constexpr int kSxWords = 512;
    __shared__ union {
        uint32_t sx[kSxWords];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ float s_xsc[R];
    __shared__ uint32_t s_xsu[R];
    __shared__ unsigned int sr_inj[R][16];
    __shared__ unsigned int sr_inj_w[16];
    // R==4 4-pass static-SMEM ledger: 2048 + 256 + 16 + 16 + 256 + 64 = 2656 B (<= 3072 B).
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_xsc) + sizeof(s_xsu) + sizeof(sr_inj) + sizeof(sr_inj_w) <= 2656u,
                  "gr_fpd_r34_down_64cta raw SMEM exceeded budget");

    const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
    auto load_chunk = [&](int p) {
        const int ri = tid >> 7;
        const int wi = tid & 127;
        const int off = p * 128 + wi;
        sm.sx[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
        sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
    };

    load_chunk(0);
    if (tid < R) {
        s_xsc[tid] = (tid < rows) ? seg_sc[size_t(ks) * 8u + size_t(tid)] : 0.0f;
        s_xsu[tid] = (tid < rows) ? seg_su[size_t(ks) * 8u + size_t(tid)] : 2048u * 128u;
    }
    if (inj_row_base > 0 && sub_g < 4 && tid < 16) {
        sr_inj_w[tid] = 0u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) sr_inj[ri][tid] = 0u;
    }
    __syncthreads();

    constexpr int kStride = 128;
    constexpr int kPasses = 4;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int wsum = 0u;

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses; // 4
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
            acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
            acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
            const uint4* wp_p = wp + size_t(p * k_p) * 256u;
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                const uint4 wv = wp_p[size_t(kt - k_sub) * 256u];
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp0 + 0);
                asm volatile("" ::: "memory");
                dp_u4_w(wv.y, xp0 + 8);
                asm volatile("" ::: "memory");
                dp_u4_w(wv.z, xp0 + 16);
                asm volatile("" ::: "memory");
                dp_u4_w(wv.w, xp0 + 24);
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k128) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = sr_inj_w[slot16];
                auto dp_inj_u4 = [&](uint32_t ww, const uint32_t* xpi) {
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    wsum_i = __dp4a(lo, 0x01010101u, wsum_i);
                    wsum_i = __dp4a(hi, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        unsigned int ia = sr_inj[ri][slot16];
                        ia = __dp4a(lo, xpi[ri * kStride], ia);
                        ia = __dp4a(hi, xpi[ri * kStride + 4], ia);
                        sr_inj[ri][slot16] = ia;
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                    dp_inj_u4(wvi.x, xp0 + 0);
                    dp_inj_u4(wvi.y, xp0 + 8);
                    dp_inj_u4(wvi.z, xp0 + 16);
                    dp_inj_u4(wvi.w, xp0 + 24);
                }
                sr_inj_w[slot16] = wsum_i;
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
        const int k_p = k64_seg / kPasses; // 8
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
            acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
#pragma unroll 1
        for (int p = 0; p < kPasses; ++p) {
            const uint4* wp_p = wp + size_t(p * k_p) * 256u;
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                const uint4 wv = wp_p[size_t(kt - k_sub) * 256u];
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                dp_u8_w(wv.x, xp0 + 0);
                asm volatile("" ::: "memory");
                dp_u8_w(wv.y, xp0 + 4);
                asm volatile("" ::: "memory");
                dp_u8_w(wv.z, xp0 + 8);
                asm volatile("" ::: "memory");
                dp_u8_w(wv.w, xp0 + 12);
            }
            if (inj_row_base > 0 && sub_g < 4 && lane64 < 4) {
                const int slot16 = k_sub * 4 + k4;
                const uint4* wp_i_base = w + size_t(inj_row_base >> 6) * size_t(k64) * 256u
                                           + size_t(sub_g * 4 + k4)
                                           + size_t(kt_beg + p * k_p) * 256u;
                unsigned int wsum_i = sr_inj_w[slot16];
                auto dp_inj_u8 = [&](uint32_t ww, const uint32_t* xpi) {
                    wsum_i = __dp4a(ww, 0x01010101u, wsum_i);
#pragma unroll
                    for (int ri = 0; ri < R; ++ri) {
                        sr_inj[ri][slot16] = __dp4a(ww, xpi[ri * kStride], sr_inj[ri][slot16]);
                    }
                };
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 4) {
                    const uint4 wvi = wp_i_base[size_t(kt) * 256u];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    dp_inj_u8(wvi.x, xp0 + 0);
                    dp_inj_u8(wvi.y, xp0 + 4);
                    dp_inj_u8(wvi.z, xp0 + 8);
                    dp_inj_u8(wvi.w, xp0 + 12);
                }
                sr_inj_w[slot16] = wsum_i;
            }
            if (p + 1 < kPasses) {
                __syncthreads();
                load_chunk(p + 1);
                __syncthreads();
            }
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.sx for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        sm.sr_a[2][rslot] = acc2;
        sm.sr_a[3][rslot] = acc3;
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                     + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                const uint32_t xsu_r = s_xsu[ri];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                    float(sd) * s_xsc[ri];
            }
        }
    } else if (tid == 16 && inj_row_base > 0 && sub_g < 4) {
        uint32_t ws_u = 0u;
#pragma unroll
        for (int s = 0; s < 16; ++s) ws_u += sr_inj_w[s];
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                uint32_t dot_u = 0u;
#pragma unroll
                for (int s = 0; s < 16; ++s) dot_u += sr_inj[ri][s];
                const uint32_t xsu_r = s_xsu[ri];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(inj_row_base + sub_g)] =
                    float(sd) * s_xsc[ri];
            }
        }
    }
}

// Wave X10-A Part B: 128-CTA 0-shfl / 64T-float4 / SFU Fused Finish + Lo-Quant + Up-Gate-Mean.
// Eliminates ALL 80x/beat imma_gr_finish_lo_quant_kernel micro-launches without legacy CF-06 shfl
// contention or slow __expf: Phase 1 uses only tid < n4 (64T) float4 reads of SLC-hot partials,
// strict left-associative 4-partial sums, native SFU sigmoidf_fast, and double-buffered s_qf/s_qu
// (2*rows + 2 barriers total, 0 WAR/RAW races, raw SMEM <= 2,656 B << 3 KiB, 100% 0-ULP).
template <int R, bool IS_U4_UP, bool UPDATE_R = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_0shfl_128cta_rN_kernel(const float* __restrict__ partials,
                                         const float* __restrict__ wd_scales,
                                         float down_out_scale, int down_n_pad,
                                         float* __restrict__ gr_lo,
                                         float* __restrict__ out_inj, bool fused_inj,
                                         const uint4* __restrict__ w_up,
                                         const float* __restrict__ wu_scales,
                                         const uint32_t* __restrict__ wu_sums,
                                         const float* __restrict__ gr_xn,
                                         float* __restrict__ out_mixed,
                                         float up_out_scale, int hc_lr, int rows,
                                         float* __restrict__ r_io_upd = nullptr,
                                         const float* __restrict__ block_out_upd = nullptr,
                                         const float* __restrict__ prev_inj_upd = nullptr) {
    static_assert(R == 2 || R == 4 || R == 8);
    if (rows <= 0) return;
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
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 64];   // R=8: 2,048 B
        uint32_t s_red[512];   // 2,048 B
    } buf;
    __shared__ float s_qf[64];
    __shared__ uint32_t s_qu[64];
    __shared__ float s_q8[8];
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    static_assert(sizeof(buf) + sizeof(s_qf) + sizeof(s_qu) + sizeof(s_q8) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2700u,
                  "gr_finish_up_0shfl_128cta raw SMEM must stay <= 2,700 B (<< 3 KiB cliff)");

    // Phase 1: 64T float4 0-shfl fused finish_lo_quant (strictly 0-ULP vs imma_gr_finish_lo_quant_kernel).
    const int n4 = hc_lr >> 2; // 32 (hc_lr=128) or 64 (hc_lr=256)
    const size_t pad_s = size_t(down_n_pad);
    float4 wds4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < n4) {
        const float4 raw_wds = reinterpret_cast<const float4*>(wd_scales)[tid];
        wds4 = make_float4(raw_wds.x * down_out_scale, raw_wds.y * down_out_scale,
                           raw_wds.z * down_out_scale, raw_wds.w * down_out_scale);
    }
    const float wds_inj = (b16 == 0 && fused_inj && out_inj && tid < 4)
                              ? (wd_scales[hc_lr + tid] * down_out_scale)
                              : 0.0f;

    auto silu_eval = [](float v) -> float {
#if defined(__MUSA_ARCH__)
        return v * herd::musa_math::sigmoidf_fast(v);
#else
        return v / (1.0f + __expf(-v));
#endif
    };

#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const float* pbase = partials + size_t(r) * 4u * pad_s;
        if (b16 == 0 && fused_inj && out_inj && tid < 4) {
            const size_t mr = size_t(hc_lr + tid);
            const float sum4_inj = ((pbase[0u * pad_s + mr] + pbase[1u * pad_s + mr])
                                  + pbase[2u * pad_s + mr]) + pbase[3u * pad_s + mr];
            out_inj[size_t(r) * 4u + size_t(tid)] = sum4_inj * wds_inj;
        }
        float4 y4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < n4) {
            const float4 p0 = reinterpret_cast<const float4*>(pbase + 0u * pad_s)[tid];
            const float4 p1 = reinterpret_cast<const float4*>(pbase + 1u * pad_s)[tid];
            const float4 p2 = reinterpret_cast<const float4*>(pbase + 2u * pad_s)[tid];
            const float4 p3 = reinterpret_cast<const float4*>(pbase + 3u * pad_s)[tid];
            const float vx = ((((p0.x + p1.x) + p2.x) + p3.x) * wds4.x) * 0.25f;
            const float vy = ((((p0.y + p1.y) + p2.y) + p3.y) * wds4.y) * 0.25f;
            const float vz = ((((p0.z + p1.z) + p2.z) + p3.z) * wds4.z) * 0.25f;
            const float vw = ((((p0.w + p1.w) + p2.w) + p3.w) * wds4.w) * 0.25f;
            y4 = make_float4(silu_eval(vx), silu_eval(vy), silu_eval(vz), silu_eval(vw));
            if (b16 == 0 && gr_lo) {
                reinterpret_cast<float4*>(gr_lo + size_t(r) * size_t(hc_lr))[tid] = y4;
            }
            s_qf[tid] = fmaxf(fmaxf(fabsf(y4.x), fabsf(y4.y)), fmaxf(fabsf(y4.z), fabsf(y4.w)));
        }
        __syncthreads(); // Sync A: s_qf[0..n4-1] ready & previous row s_qu[0..n4-1] ready
        if (tid < 8) {
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = tid * 8 + k;
                if (idx < n4) m = fmaxf(m, s_qf[idx]);
            }
            s_q8[tid] = m;
        }
        if (r > 0 && tid == 0) {
            uint32_t prev_su = 0u;
#pragma unroll 1
            for (int k = 0; k < n4; ++k) prev_su += s_qu[k];
            s_lo_su[r - 1] = prev_su;
        }
        __syncthreads(); // Sync B: s_q8 ready, s_qf retired for next row, previous s_qu retired
        const float row_amax = fmaxf(fmaxf(fmaxf(s_q8[0], s_q8[1]), fmaxf(s_q8[2], s_q8[3])),
                                     fmaxf(fmaxf(s_q8[4], s_q8[5]), fmaxf(s_q8[6], s_q8[7])));
        if (tid < n4) {
            uint32_t lsum = 0u;
            if (row_amax > 0.0f) {
                const float lo_inv = 127.0f / row_amax;
                buf.s_lo[r * 64 + tid] = pack4_u8_from_f4(y4, lo_inv, lsum);
            } else {
                buf.s_lo[r * 64 + tid] = 0x80808080u;
                lsum = 4u * 128u;
            }
            s_qu[tid] = lsum;
        }
        if (tid == 0) {
            s_lo_sc[r] = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
        }
    }
    __syncthreads(); // Final row s_qu ready
    if (tid == 0) {
        uint32_t last_su = 0u;
#pragma unroll 1
        for (int k = 0; k < n4; ++k) last_su += s_qu[k];
        s_lo_su[rows - 1] = last_su;
    }
    if (rows < R) {
#pragma unroll 1
        for (int r = rows; r < R; ++r) {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
        }
        if (tid < R && tid >= rows) {
            s_lo_sc[tid] = 0.0f;
            s_lo_su[tid] = 0u;
        }
    }
    __syncthreads();

    // Phase 2: 128-CTA 4-stream-parallel w_up GEMV + sigmoidf_fast gate + exact 4-stream mean.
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
                if constexpr (R >= 4) {
                    dp_u4_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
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
                if constexpr (R >= 4) {
                    dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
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

    __syncthreads(); // WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    if constexpr (R >= 4) {
        imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
        imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);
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
                buf.s_mix[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream(0, a0);
        store_stream(1, a1);
        if constexpr (R >= 4) {
            store_stream(2, a2);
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
                const float* m4 = &buf.s_mix[(r * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
    // Wave X10-C1: Compile-time gated race-free deferred r_io update (128 CTA x 64 k4==0 threads = exact 8192 coverage!).
    if constexpr (UPDATE_R) {
        if (r_io_upd && k4 == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < rows) {
                    const float pv = prev_inj_upd[size_t(r) * 4u + size_t(c)] * 0.25f;
#if defined(__MUSA_ARCH__)
                    const float gw = 2.0f * herd::musa_math::sigmoidf_fast(pv);
#else
                    const float gw = 2.0f * (1.0f / (1.0f + expf(-pv)));
#endif
                    const size_t roff = (size_t(r) * 4u + size_t(c)) * 2048u + size_t(d);
                    r_io_upd[roff] = fmaf(block_out_upd[size_t(r) * 2048u + size_t(d)], gw, r_io_upd[roff]);
                }
            }
        }
    }
}

// Wave CDM-9G-1: 128-CTA Fused GR Finish + Lo-Quant + Up-Gate-Mean (cuts 80 micro-launches/beat!).
// Eliminates the 2/4/8-CTA imma_gr_finish_lo_quant_kernel full-GPU drain by folding SLC-hot
// 4-partial reduction + SiLU + Compact-U8 quantize directly into the 128-CTA prologue.
// Separate s_wmax[8] & s_wsum[8] (+64 B) form a race-free alternating-sync pipeline across rows:
// R=2: 592 B, R=4: 1120 B, R=8: 2176 B raw SMEM (strictly <= 3072 B 4-Cluster cliff, 0 atomics, 0-ULP).
template <int R, bool IS_U4_UP, bool UPDATE_R, bool P1_PAR4 = false, bool P2_PF4 = false, bool P1_PF_UP = false, bool SPLIT_BUF = false, bool DROP_B2 = false, bool P2_PF_GRXN = false, bool P2_PF_META = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_128cta_rN_kernel(const float* __restrict__ partials,
                                   const float* __restrict__ wd_scales,
                                   float down_out_scale, int down_n_pad,
                                   float* __restrict__ gr_lo,
                                   float* __restrict__ out_inj, bool fused_inj,
                                   const uint4* __restrict__ w_up,
                                   const float* __restrict__ wu_scales,
                                   const uint32_t* __restrict__ wu_sums,
                                   const float* __restrict__ gr_xn,
                                   float* __restrict__ out_mixed,
                                   float* __restrict__ r_io,
                                   const float* __restrict__ prev_ao,
                                   const float* __restrict__ prev_inj,
                                   float up_out_scale, int hc_lr, int rows) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    const int b16 = int(blockIdx.x); // 0..127 (128 CTAs = 4 CTAs/MP across all 32 MPs)
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 64];   // R=8: 8 rows x 16 cols x 4 streams = 2,048 B
    } buf;
    __shared__ float s_mix_sep[SPLIT_BUF ? (R * 64) : 1];
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_wsum4_top[(DROP_B2 && R == 4) ? 4 : 1][8];

    // Phase 1: Fused finish_lo_quant prologue (0-ULP identical to imma_gr_finish_lo_quant_kernel).
    // Only CTA b16 == 0 publishes global gr_lo and out_inj to eliminate multi-CTA write races.
    const float wds_tid = (tid < hc_lr) ? (wd_scales[tid] * down_out_scale) : 0.0f;
    const float wds_inj = (b16 == 0 && fused_inj && out_inj && tid < 4)
                              ? (wd_scales[hc_lr + tid] * down_out_scale)
                              : 0.0f;
    uint4 w_up_pf0 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (P1_PF_UP && R == 4 && P1_PAR4 && !IS_U4_UP) {
        const int k64_pf = hc_lr >> 6;
        if (k64_pf > 0) {
            const int c_pf = tid >> 6;
            const int b64_pf = b16 >> 2;
            const int loff_pf = (b16 & 3) * 64 + (tid & 63);
            const uint4* wp_pf = w_up + size_t(c_pf * 32 + b64_pf) * size_t(k64_pf) * 256u + size_t(loff_pf);
            w_up_pf0 = wp_pf[0];
        }
    }
    if constexpr (P1_PAR4 && R == 4) {
        __shared__ float s_wmax4[4][8];
        __shared__ uint32_t s_wsum4[4][8];
        const size_t np = size_t(down_n_pad);
        const size_t row_stride = 4u * np;
        const float* p0 = partials + 0u * row_stride;
        const float* p1 = partials + 1u * row_stride;
        const float* p2 = partials + 2u * row_stride;
        const float* p3 = partials + 3u * row_stride;
        if (b16 == 0 && fused_inj && out_inj && tid < 4) {
            const int mr_inj = hc_lr + tid;
            const float s0 = p0[0 * np + size_t(mr_inj)] + p0[1 * np + size_t(mr_inj)] + p0[2 * np + size_t(mr_inj)] + p0[3 * np + size_t(mr_inj)];
            const float s1 = p1[0 * np + size_t(mr_inj)] + p1[1 * np + size_t(mr_inj)] + p1[2 * np + size_t(mr_inj)] + p1[3 * np + size_t(mr_inj)];
            const float s2 = p2[0 * np + size_t(mr_inj)] + p2[1 * np + size_t(mr_inj)] + p2[2 * np + size_t(mr_inj)] + p2[3 * np + size_t(mr_inj)];
            const float s3 = p3[0 * np + size_t(mr_inj)] + p3[1 * np + size_t(mr_inj)] + p3[2 * np + size_t(mr_inj)] + p3[3 * np + size_t(mr_inj)];
            out_inj[0u * 4u + size_t(tid)] = s0 * wds_inj;
            out_inj[1u * 4u + size_t(tid)] = s1 * wds_inj;
            out_inj[2u * 4u + size_t(tid)] = s2 * wds_inj;
            out_inj[3u * 4u + size_t(tid)] = s3 * wds_inj;
        }
        const float t0 = p0[0 * np + size_t(tid)] + p0[1 * np + size_t(tid)] + p0[2 * np + size_t(tid)] + p0[3 * np + size_t(tid)];
        const float t1 = p1[0 * np + size_t(tid)] + p1[1 * np + size_t(tid)] + p1[2 * np + size_t(tid)] + p1[3 * np + size_t(tid)];
        const float t2 = p2[0 * np + size_t(tid)] + p2[1 * np + size_t(tid)] + p2[2 * np + size_t(tid)] + p2[3 * np + size_t(tid)];
        const float t3 = p3[0 * np + size_t(tid)] + p3[1 * np + size_t(tid)] + p3[2 * np + size_t(tid)] + p3[3 * np + size_t(tid)];
        const float v0 = (t0 * wds_tid) * 0.25f;
        const float v1 = (t1 * wds_tid) * 0.25f;
        const float v2 = (t2 * wds_tid) * 0.25f;
        const float v3 = (t3 * wds_tid) * 0.25f;
        const float y0 = v0 / (1.0f + __expf(-v0));
        const float y1 = v1 / (1.0f + __expf(-v1));
        const float y2 = v2 / (1.0f + __expf(-v2));
        const float y3 = v3 / (1.0f + __expf(-v3));
        if (b16 == 0 && gr_lo) {
            gr_lo[0u * size_t(hc_lr) + size_t(tid)] = y0;
            gr_lo[1u * size_t(hc_lr) + size_t(tid)] = y1;
            gr_lo[2u * size_t(hc_lr) + size_t(tid)] = y2;
            gr_lo[3u * size_t(hc_lr) + size_t(tid)] = y3;
        }
        auto wmax32 = [](float a) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
            return a;
        };
        const float m0 = wmax32(fabsf(y0));
        const float m1 = wmax32(fabsf(y1));
        const float m2 = wmax32(fabsf(y2));
        const float m3 = wmax32(fabsf(y3));
        if ((tid & 31) == 0) {
            const int wi = tid >> 5;
            s_wmax4[0][wi] = m0; s_wmax4[1][wi] = m1;
            s_wmax4[2][wi] = m2; s_wmax4[3][wi] = m3;
        }
        __syncthreads();
        auto rmax8 = [&](int r) {
            const float* sw = s_wmax4[r];
            return fmaxf(fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3])),
                         fmaxf(fmaxf(sw[4], sw[5]), fmaxf(sw[6], sw[7])));
        };
        auto quant_pack = [&](int r, float y, float ramax) -> uint32_t {
            const float lo_inv = (ramax > 0.0f) ? (127.0f / ramax) : 0.0f;
            const uint32_t u = (ramax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
            const uint32_t b0 = u & 0xFFu;
            const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
            if ((tid & 3) == 0) {
                buf.s_lo[r * 64 + (tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            return u;
        };
        const float amax0 = rmax8(0), amax1 = rmax8(1), amax2 = rmax8(2), amax3 = rmax8(3);
        const uint32_t u0 = quant_pack(0, y0, amax0);
        const uint32_t u1 = quant_pack(1, y1, amax1);
        const uint32_t u2 = quant_pack(2, y2, amax2);
        const uint32_t u3 = quant_pack(3, y3, amax3);
        auto wsum32 = [](uint32_t v) {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        const uint32_t su0 = wsum32(u0), su1 = wsum32(u1), su2 = wsum32(u2), su3 = wsum32(u3);
        if constexpr (DROP_B2 && R == 4) {
            if ((tid & 31) == 0) {
                const int wi = tid >> 5;
                s_wsum4_top[0][wi] = su0; s_wsum4_top[1][wi] = su1;
                s_wsum4_top[2][wi] = su2; s_wsum4_top[3][wi] = su3;
            }
            if (tid < 4) {
                const int r = tid;
                const float ramax = (r == 0) ? amax0 : ((r == 1) ? amax1 : ((r == 2) ? amax2 : amax3));
                s_lo_sc[r] = ((ramax > 0.0f) ? (ramax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            }
        } else {
            if ((tid & 31) == 0) {
                const int wi = tid >> 5;
                s_wsum4[0][wi] = su0; s_wsum4[1][wi] = su1;
                s_wsum4[2][wi] = su2; s_wsum4[3][wi] = su3;
            }
            __syncthreads();
            if (tid < 4) {
                const int r = tid;
                const float ramax = (r == 0) ? amax0 : ((r == 1) ? amax1 : ((r == 2) ? amax2 : amax3));
                s_lo_sc[r] = ((ramax > 0.0f) ? (ramax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
                const uint32_t* sw = s_wsum4[r];
                s_lo_su[r] = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
            }
        }
    } else if constexpr (P1_PAR4 && R == 2) {
        __shared__ float s_wmax2[2][8];
        __shared__ uint32_t s_wsum2[2][8];
        const size_t np = size_t(down_n_pad);
        const size_t row_stride = 4u * np;
        const float* p0 = partials + 0u * row_stride;
        const float* p1 = partials + 1u * row_stride;
        if (b16 == 0 && fused_inj && out_inj && tid < 4) {
            const int mr_inj = hc_lr + tid;
            const float s0 = p0[0 * np + size_t(mr_inj)] + p0[1 * np + size_t(mr_inj)] + p0[2 * np + size_t(mr_inj)] + p0[3 * np + size_t(mr_inj)];
            const float s1 = p1[0 * np + size_t(mr_inj)] + p1[1 * np + size_t(mr_inj)] + p1[2 * np + size_t(mr_inj)] + p1[3 * np + size_t(mr_inj)];
            out_inj[0u * 4u + size_t(tid)] = s0 * wds_inj;
            out_inj[1u * 4u + size_t(tid)] = s1 * wds_inj;
        }
        const float t0 = p0[0 * np + size_t(tid)] + p0[1 * np + size_t(tid)] + p0[2 * np + size_t(tid)] + p0[3 * np + size_t(tid)];
        const float t1 = p1[0 * np + size_t(tid)] + p1[1 * np + size_t(tid)] + p1[2 * np + size_t(tid)] + p1[3 * np + size_t(tid)];
        const float v0 = (t0 * wds_tid) * 0.25f;
        const float v1 = (t1 * wds_tid) * 0.25f;
        const float y0 = v0 / (1.0f + __expf(-v0));
        const float y1 = v1 / (1.0f + __expf(-v1));
        if (b16 == 0 && gr_lo) {
            gr_lo[0u * size_t(hc_lr) + size_t(tid)] = y0;
            gr_lo[1u * size_t(hc_lr) + size_t(tid)] = y1;
        }
        auto wmax32 = [](float a) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
            return a;
        };
        const float m0 = wmax32(fabsf(y0));
        const float m1 = wmax32(fabsf(y1));
        if ((tid & 31) == 0) {
            const int wi = tid >> 5;
            s_wmax2[0][wi] = m0; s_wmax2[1][wi] = m1;
        }
        __syncthreads();
        auto rmax8 = [&](int r) {
            const float* sw = s_wmax2[r];
            return fmaxf(fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3])),
                         fmaxf(fmaxf(sw[4], sw[5]), fmaxf(sw[6], sw[7])));
        };
        auto quant_pack = [&](int r, float y, float ramax) -> uint32_t {
            const float lo_inv = (ramax > 0.0f) ? (127.0f / ramax) : 0.0f;
            const uint32_t u = (ramax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
            const uint32_t b0 = u & 0xFFu;
            const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
            if ((tid & 3) == 0) {
                buf.s_lo[r * 64 + (tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            return u;
        };
        const float amax0 = rmax8(0), amax1 = rmax8(1);
        const uint32_t u0 = quant_pack(0, y0, amax0);
        const uint32_t u1 = quant_pack(1, y1, amax1);
        auto wsum32 = [](uint32_t v) {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        const uint32_t su0 = wsum32(u0), su1 = wsum32(u1);
        if ((tid & 31) == 0) {
            const int wi = tid >> 5;
            s_wsum2[0][wi] = su0; s_wsum2[1][wi] = su1;
        }
        __syncthreads();
        if (tid < 2) {
            const float ramax = (tid == 0) ? amax0 : amax1;
            s_lo_sc[tid] = ((ramax > 0.0f) ? (ramax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            const uint32_t* sw = s_wsum2[tid];
            s_lo_su[tid] = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
        }
    } else {
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const float* pbase = partials + size_t(r) * 4u * size_t(down_n_pad);
        if (b16 == 0 && fused_inj && out_inj && tid < 4) {
            const int mr_inj = hc_lr + tid;
            const float sum4_inj = pbase[0 * size_t(down_n_pad) + size_t(mr_inj)]
                                 + pbase[1 * size_t(down_n_pad) + size_t(mr_inj)]
                                 + pbase[2 * size_t(down_n_pad) + size_t(mr_inj)]
                                 + pbase[3 * size_t(down_n_pad) + size_t(mr_inj)];
            out_inj[size_t(r) * 4u + size_t(tid)] = sum4_inj * wds_inj;
        }
        float y = 0.0f;
        if (tid < hc_lr) {
            const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(tid)]
                             + pbase[1 * size_t(down_n_pad) + size_t(tid)]
                             + pbase[2 * size_t(down_n_pad) + size_t(tid)]
                             + pbase[3 * size_t(down_n_pad) + size_t(tid)];
            const float v = (sum4 * wds_tid) * 0.25f;
            y = v / (1.0f + __expf(-v));
            if (b16 == 0 && gr_lo) gr_lo[size_t(r) * size_t(hc_lr) + size_t(tid)] = y;
        }
        const float row_amax = imma_block_max_256_shfl(fabsf(y), s_wmax);
        const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
        const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t u = 0u;
        if (tid < hc_lr) {
            u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
        }
        const uint32_t b0 = u & 0xFFu;
        const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
        const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
        const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b0, 3);
        if (tid < hc_lr && (tid & 3) == 0) {
            buf.s_lo[r * 64 + (tid >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        const uint32_t lo_su = imma_block_sum_u_256_shfl(u, s_wsum);
        if (tid == 0) {
            s_lo_sc[r] = lo_sc;
            s_lo_su[r] = lo_su;
        }
    }
    if (rows < R) {
#pragma unroll 1
        for (int r = rows; r < R; ++r) {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
        }
        if (tid < R && tid >= rows) {
            s_lo_sc[tid] = 0.0f;
            s_lo_su[tid] = 0u;
        }
    }
    }

    const int c = tid >> 6;          // 0..3 (1 quarter per HC stream)
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    if constexpr (UPDATE_R) {
        if (k4 < rows) {
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(k4) * 4u + size_t(c)] * 0.25f)));
            const float ao = prev_ao[size_t(k4) * 2048u + size_t(d)];
            const size_t r_off = (size_t(k4) * 4u + size_t(c)) * 2048u + size_t(d);
            r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
        }
        if constexpr (R == 8) {
            const int r2 = 4 + k4;
            if (r2 < rows) {
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r2) * 4u + size_t(c)] * 0.25f)));
                const float ao = prev_ao[size_t(r2) * 2048u + size_t(d)];
                const size_t r_off = (size_t(r2) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }
    __syncthreads();

    // Phase 2: 128-CTA 4-stream-parallel w_up GEMV + sigmoid gate + exact 4-stream mean.
    float gx1_0 = 0.0f, gx1_1 = 0.0f, gx1_2 = 0.0f, gx1_3 = 0.0f;
    float gx3_0 = 0.0f, gx3_1 = 0.0f, gx3_2 = 0.0f, gx3_3 = 0.0f;
    if constexpr (P2_PF_GRXN && R == 4) {
        if (c == 0 && k4 == 0) {
            gx1_0 = gr_xn[1u * 2048u + size_t(d)];
            gx3_0 = gr_xn[3u * 2048u + size_t(d)];
            gx1_1 = gr_xn[5u * 2048u + size_t(d)];
            gx3_1 = gr_xn[7u * 2048u + size_t(d)];
            gx1_2 = gr_xn[9u * 2048u + size_t(d)];
            gx3_2 = gr_xn[11u * 2048u + size_t(d)];
            gx1_3 = gr_xn[13u * 2048u + size_t(d)];
            gx3_3 = gr_xn[15u * 2048u + size_t(d)];
        }
    }
    uint32_t wu_su_pf = 0u;
    float wu_sc_pf = 0.0f;
    float gxe_0 = 0.0f, gxe_1 = 0.0f, gxe_2 = 0.0f, gxe_3 = 0.0f;
    if constexpr (P2_PF_META && R == 4) {
        if (k4 == 0) {
            const int mr_pf = c * 2048 + d;
            wu_su_pf = wu_sums[mr_pf];
            wu_sc_pf = wu_scales[mr_pf];
            if ((c & 1) == 0) {
                gxe_0 = gr_xn[(0u * 4u + size_t(c)) * 2048u + size_t(d)];
                gxe_1 = gr_xn[(1u * 4u + size_t(c)) * 2048u + size_t(d)];
                gxe_2 = gr_xn[(2u * 4u + size_t(c)) * 2048u + size_t(d)];
                gxe_3 = gr_xn[(3u * 4u + size_t(c)) * 2048u + size_t(d)];
            }
        }
    }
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
            if constexpr (P2_PF4 && R == 4) {
                if (k64 == 4) {
                    const uint4 w0 = wp[0];
                    const uint4 w1 = wp[256u];
                    const uint4 w2 = wp[512u];
                    const uint4 w3 = wp[768u];
                    dp_u8_row(w0, buf.s_lo + 0 * 64 + 0 + k4, a0);
                    dp_u8_row(w0, buf.s_lo + 1 * 64 + 0 + k4, a1);
                    dp_u8_row(w0, buf.s_lo + 2 * 64 + 0 + k4, a2);
                    dp_u8_row(w0, buf.s_lo + 3 * 64 + 0 + k4, a3);
                    dp_u8_row(w1, buf.s_lo + 0 * 64 + 16 + k4, a0);
                    dp_u8_row(w1, buf.s_lo + 1 * 64 + 16 + k4, a1);
                    dp_u8_row(w1, buf.s_lo + 2 * 64 + 16 + k4, a2);
                    dp_u8_row(w1, buf.s_lo + 3 * 64 + 16 + k4, a3);
                    dp_u8_row(w2, buf.s_lo + 0 * 64 + 32 + k4, a0);
                    dp_u8_row(w2, buf.s_lo + 1 * 64 + 32 + k4, a1);
                    dp_u8_row(w2, buf.s_lo + 2 * 64 + 32 + k4, a2);
                    dp_u8_row(w2, buf.s_lo + 3 * 64 + 32 + k4, a3);
                    dp_u8_row(w3, buf.s_lo + 0 * 64 + 48 + k4, a0);
                    dp_u8_row(w3, buf.s_lo + 1 * 64 + 48 + k4, a1);
                    dp_u8_row(w3, buf.s_lo + 2 * 64 + 48 + k4, a2);
                    dp_u8_row(w3, buf.s_lo + 3 * 64 + 48 + k4, a3);
                } else {
                    uint4 w_cur = wp[0];
#pragma unroll 1
                    for (int kt = 0; kt < k64; ++kt) {
                        const uint4 w_nxt = (kt + 1 < k64) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                        const int off = kt * 16 + k4;
                        dp_u8_row(w_cur, buf.s_lo + 0 * 64 + off, a0);
                        dp_u8_row(w_cur, buf.s_lo + 1 * 64 + off, a1);
                        dp_u8_row(w_cur, buf.s_lo + 2 * 64 + off, a2);
                        dp_u8_row(w_cur, buf.s_lo + 3 * 64 + off, a3);
                        w_cur = w_nxt;
                    }
                }
            } else {
            uint4 w_cur;
            if constexpr (P1_PF_UP && R == 4 && P1_PAR4 && !IS_U4_UP) {
                w_cur = w_up_pf0;
            } else {
                w_cur = wp[0];
            }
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
    }

    auto shfl4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
    shfl4(a0); shfl4(a1);
    if constexpr (R >= 3) { shfl4(a2); }
    if constexpr (R >= 4) { shfl4(a3); }
    if constexpr (R == 8) { shfl4(a4); shfl4(a5); shfl4(a6); shfl4(a7); }

    if constexpr (!SPLIT_BUF) { __syncthreads(); } // WAR barrier: retire buf.s_lo before writing buf.s_mix
    float* s_mix_ptr = SPLIT_BUF ? s_mix_sep : buf.s_mix;
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = (P2_PF_META && R == 4) ? wu_su_pf : wu_sums[mr];
        const float wu_sc = (P2_PF_META && R == 4) ? wu_sc_pf : wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const float lo_sc = s_lo_sc[r];
            uint32_t lo_su;
            if constexpr (DROP_B2 && R == 4) {
                const uint32_t* sw = s_wsum4_top[r];
                lo_su = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
            } else {
                lo_su = s_lo_su[r];
            }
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
                float xv;
                if constexpr (P2_PF_META && R == 4) {
                    xv = (r == 0) ? gxe_0 : ((r == 1) ? gxe_1 : ((r == 2) ? gxe_2 : gxe_3));
                } else {
                    xv = gr_xn[(size_t(r) * 4u + size_t(c)) * 2048u + size_t(d)];
                }
                s_mix_ptr[(r * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                s_mix_ptr[(r * 16 + row16) * 4 + c] = sig;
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
                const float* m4 = &s_mix_ptr[(r * 16 + row16) * 4];
                float xv1, xv3;
                if constexpr (P2_PF_GRXN && R == 4) {
                    xv1 = (r == 0) ? gx1_0 : ((r == 1) ? gx1_1 : ((r == 2) ? gx1_2 : gx1_3));
                    xv3 = (r == 0) ? gx3_0 : ((r == 1) ? gx3_1 : ((r == 2) ? gx3_2 : gx3_3));
                } else {
                    xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                    xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                }
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}

// 2h. Wave F3: 1-Launch Heterogeneous U4+U8 Mixed Decode for rows==1, n_in==2048
//     Inlines 8 KiB FP32 -> SMEM sx[512] quantization in named float4 registers
//     and uses unrolled scalar parameters (ZERO arrays -> 0 localSizeBytes!).
// ============================================================================
__device__ __forceinline__ void
inline_quant_fp32_2048_to_sx(const float* __restrict__ x, uint32_t* sx,
                             float& out_scale, uint32_t& out_sum) {
    const int tid = int(threadIdx.x); // 256 threads, 2x float4 = 8 floats/thread
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4 v0 = x4[tid];
    const float4 v1 = x4[256 + tid];

    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float row_amax = imma_block_max_256_shfl(am, s_wmax);

    out_scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        auto pack4 = [&](const float4& v) -> uint32_t {
            const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * inv))) + 128);
            const uint32_t b = uint32_t(max(-127, min(127, __float2int_rn(v.y * inv))) + 128);
            const uint32_t c = uint32_t(max(-127, min(127, __float2int_rn(v.z * inv))) + 128);
            const uint32_t d = uint32_t(max(-127, min(127, __float2int_rn(v.w * inv))) + 128);
            lsum += a + b + c + d;
            return a | (b << 8) | (c << 16) | (d << 24);
        };
        sx[tid] = pack4(v0);
        sx[256 + tid] = pack4(v1);
    } else {
        sx[tid] = 0x80808080u;
        sx[256 + tid] = 0x80808080u;
        lsum = 8u * 128u;
    }
    out_sum = imma_block_sum_u_256_shfl(lsum, s_wsum);
}

__device__ __forceinline__ void
exec_c64_fw256_tile_2048(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                         float* y, int logical_n_out, float out_scale, int b64,
                         const uint32_t* sx, float x_scale, uint32_t x_sum) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);

    unsigned int acc = 0u;
    if (is_u4) {
        constexpr int k128 = 16; // 2048 / 128
        const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(tid);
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
    } else {
        constexpr int k64 = 32; // 2048 / 64
        const uint4* wp = w_u4 + size_t(b64) * size_t(k64) * 256u + size_t(tid);
        uint4 w_cur = wp[0];
        for (int kt = 0; kt < k64; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < k64) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp = sx + kt * 16 + k4;
            acc = __dp4a(w_cur.x, xp[0],  acc);
            acc = __dp4a(w_cur.y, xp[4],  acc);
            acc = __dp4a(w_cur.z, xp[8],  acc);
            acc = __dp4a(w_cur.w, xp[12], acc);
            w_cur = w_nxt;
        }
    }

    // Wave H6: 4-lane warp-shuffle epilogue (0 sred SMEM, 0 end barrier! wqkv_gate 54.84 -> 50.64 us).
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            int32_t sd;
            if (is_u4) {
                sd = int32_t(acc - (w_su[mr] << 7) - (x_sum << 3) + (2048u << 10));
            } else {
                sd = int32_t(acc - ((w_su[mr] + x_sum) << 7) + 2048u * 16384u);
            }
            y[mr] = float(sd) * (w_sc[mr] * out_scale * x_scale);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_r1_kernel(const float* __restrict__ x,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    const int blk = int(blockIdx.x);
    if (blk < nb0) {
        exec_c64_fw256_tile_2048(u4_0, b0, sc0, ws0, y0, no0, os0, blk, sx, x_scale, x_sum);
    } else if (blk < nb0 + nb1) {
        exec_c64_fw256_tile_2048(u4_1, b1, sc1, ws1, y1, no1, os1, blk - nb0, sx, x_scale, x_sum);
    }
}

// Wave M1 (O-07 / P0-1): Zero-barrier, zero-atomic, 0-LMEM fused GDN projection + conv4 + SiLU + past + gates.
// Wave M10-GDN-1: 192-CTA straggler-free layout (6.00 exact waves on 32-MP S80, eliminating 193-CTA tail!).
// All b64 in [0..nb_wqkv) run 16-step U4 wqkv_gate -> mr < conv_dim runs exact fmaf conv4 + past/snap_past + SiLU -> qkv_out,
// while mr in [conv_dim..wqkv_n_out) writes z gate directly to qkv_gate_out[mr];
// CTAs b64 in [0..ba_n_out) piggyback row `b64` of 32-step U8 beta_alpha on tid 0..3 -> beta_out/alpha_out directly (0 extra CTA, 0-ULP exact!).
// Exact 4-warp shfl L2 norm for Q/K is performed in downstream leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true>.
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r1_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    (void)snap_stride;
    __shared__ uint32_t sx[512];
    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);

    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    const auto* w_sc = reinterpret_cast<const float*>(wb + wqkv_sc_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off);
    unsigned int acc = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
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
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const int32_t sd = int32_t(acc - (w_su[mr] << 7) - (x_sum << 3) + (2048u << 10));
            const float v = float(sd) * (w_sc[mr] * wqkv_os * x_scale);
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                float* st = past + size_t(mr) * 3u;
                const float s0 = st[0], s1 = st[1], s2 = st[2];
                const float sum = fmaf(v, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                if (snap_past && (snaps & 1u)) {
                    float* dst = snap_past + size_t(mr) * 3u;
                    dst[0] = s1;
                    dst[1] = s2;
                    dst[2] = v;
                }
                st[0] = s1;
                st[1] = s2;
                st[2] = v;
                qkv_out[mr] = sum * (1.0f / (1.0f + expf(-sum)));
            } else {
                qkv_gate_out[mr] = v;
            }
        }
    }

    if (b64 < ba_n_out) {
        // Piggyback row `b64` of U8 beta_alpha (64 rows -> CTAs 0..ba_n_out-1, tid 0..3) while sx[512] stays live.
        unsigned int ba_acc = 0u;
        if (tid < 4) {
            constexpr int k64 = 32;
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_wb) + size_t(b64 * 4 + k4);
            uint4 bw_cur = ba_wp[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                uint4 bw_nxt;
                if (kt + 1 < k64) bw_nxt = ba_wp[size_t(kt + 1) * 256u];
                const uint32_t* xp = sx + kt * 16 + k4;
                ba_acc = __dp4a(bw_cur.x, xp[0],  ba_acc);
                ba_acc = __dp4a(bw_cur.y, xp[4],  ba_acc);
                ba_acc = __dp4a(bw_cur.z, xp[8],  ba_acc);
                ba_acc = __dp4a(bw_cur.w, xp[12], ba_acc);
                bw_cur = bw_nxt;
            }
        }
        if (tid < 32) {
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 1);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 2);
            if (tid == 0) {
                const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
                const float w_sc_b = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[b64];
                const uint32_t w_su_b = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[b64];
                const int32_t sd = int32_t(ba_acc - ((w_su_b + x_sum) << 7) + 2048u * 16384u);
                const float val = float(sd) * (w_sc_b * ba_os * x_scale);
                if (b64 < v_heads) {
                    beta_out[b64] = 1.0f / (1.0f + expf(-val));
                } else {
                    const int i = b64 - v_heads;
                    if (i < v_heads) {
                        const float g = val + dt[i];
                        alpha_out[i] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[i]);
                    }
                }
            }
        }
    }
}

// Wave M4-B (O-07-r2): Zero-reload 2-Pass K-Half quantizer for 2 rows using ONLY sx[512] (2,048 B)
// + s_wmax/s_wsum (64 B) = 2,112 B <= 3,072 B S80 4-Cluster SMEM cliff!
// Holds the second K-half [1024..2048) quantized words in 2 registers (q0_hi, q1_hi) -> 0 extra global loads, 0-ULP exact!
__device__ __forceinline__ void
inline_quant_fp32_2048_r2_half0(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0, uint32_t& q0_hi,
                                float& xsc1, uint32_t& xsu1, uint32_t& q1_hi) {
    const int tid = int(threadIdx.x);
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[16]; // Wave X7-A: double-buffered row0/row1 sums -> 6 -> 4 barriers (96 B SMEM <= 128 B).

    // Wave X3.5 (CF-06b) + Wave X7-A: Primary hot caller is 32-CTA contention-free router_shgate_inline_rN
    // (1 CTA/Cluster); double-buffered s_wsum eliminates inter-row WAR & trailing redundant RAW barriers!
    auto quant_row = [&](const float* rx, uint32_t* dst_lo, uint32_t* sw_sum,
                         float& out_sc, uint32_t& out_su, uint32_t& out_hi) {
        const float4* x4 = reinterpret_cast<const float4*>(rx);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(am, s_wmax);
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            auto pack4 = [&](const float4& v) -> uint32_t {
                const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * inv))) + 128);
                const uint32_t b = uint32_t(max(-127, min(127, __float2int_rn(v.y * inv))) + 128);
                const uint32_t c = uint32_t(max(-127, min(127, __float2int_rn(v.z * inv))) + 128);
                const uint32_t d = uint32_t(max(-127, min(127, __float2int_rn(v.w * inv))) + 128);
                lsum += a + b + c + d;
                return a | (b << 8) | (c << 16) | (d << 24);
            };
            dst_lo[tid] = pack4(v0);
            out_hi = pack4(v1);
        } else {
            dst_lo[tid] = 0x80808080u;
            out_hi = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = imma_block_sum_u_256_shfl(lsum, sw_sum);
    };

    quant_row(x, sx, s_wsum, xsc0, xsu0, q0_hi);
    const int r1 = (1 < rows) ? 1 : 0;
    quant_row(x + size_t(r1) * 2048u, sx + 256, s_wsum + 8, xsc1, xsu1, q1_hi);
}

// Wave M4-B (O-07-r2) + M10-GDN-1: 192-CTA straggler-free (6.00 exact waves on 32-MP S80),
// zero-barrier, zero-atomic, 0-LMEM, <= 3 KiB SMEM (2,112 B) fused 2-row GDN projection
// + 2-step causal conv4 + SiLU + past/snap_past(__popc) + piggybacked alpha/beta epilogue for B=2 --batch-mtp & Pure MTP!
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r2_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    __shared__ uint32_t sx[512];
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
    inline_quant_fp32_2048_r2_half0(x, 2, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);

    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u;
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u;

    auto dp_u4_r2_word = [&](uint32_t w, const uint32_t* xp0, const uint32_t* xp1, int o0, int o1) {
        const uint32_t lo = w & 0x0F0F0F0Fu;
        const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[o0], acc0);
        acc0 = __dp4a(hi, xp0[o1], acc0);
        acc1 = __dp4a(lo, xp1[o0], acc1);
        acc1 = __dp4a(hi, xp1[o1], acc1);
    };

    // Pass 0 (K[0..1023]): U4 wqkv_gate (kt=0..7) + piggybacked row `b64` of U8 beta_alpha (kt=0..15, tid<4)
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
        const uint4 w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        const uint32_t* xp0 = sx + ko;
        const uint32_t* xp1 = sx + 256 + ko;
        dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4);
        dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12);
        dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20);
        dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28);
        w_cur = w_nxt;
    }
    if (b64 < ba_n_out && tid < 4) {
        const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
        uint4 bw_cur = ba_wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            uint4 bw_nxt;
            if (kt + 1 < 16) bw_nxt = ba_wp[size_t(kt + 1) * 256u];
            const int ko = kt * 16 + k4;
            const uint32_t* xp0 = sx + ko;
            const uint32_t* xp1 = sx + 256 + ko;
            ba_acc0 = __dp4a(bw_cur.x, xp0[0],  ba_acc0); ba_acc0 = __dp4a(bw_cur.y, xp0[4],  ba_acc0);
            ba_acc0 = __dp4a(bw_cur.z, xp0[8],  ba_acc0); ba_acc0 = __dp4a(bw_cur.w, xp0[12], ba_acc0);
            ba_acc1 = __dp4a(bw_cur.x, xp1[0],  ba_acc1); ba_acc1 = __dp4a(bw_cur.y, xp1[4],  ba_acc1);
            ba_acc1 = __dp4a(bw_cur.z, xp1[8],  ba_acc1); ba_acc1 = __dp4a(bw_cur.w, xp1[12], ba_acc1);
            bw_cur = bw_nxt;
        }
    }

    // Convergent CTA-wide swap to K-half 1 [1024..2047]
    __syncthreads();
    sx[tid] = q0_hi;
    sx[256 + tid] = q1_hi;
    __syncthreads();

    // Pass 1 (K[1024..2047]): U4 wqkv_gate (kt=8..15) + epilogue
#pragma unroll 1
    for (int kt = 8; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = (kt - 8) * 32 + k4;
        const uint32_t* xp0 = sx + ko;
        const uint32_t* xp1 = sx + 256 + ko;
        dp_u4_r2_word(w_cur.x, xp0, xp1, 0,  4);
        dp_u4_r2_word(w_cur.y, xp0, xp1, 8,  12);
        dp_u4_r2_word(w_cur.z, xp0, xp1, 16, 20);
        dp_u4_r2_word(w_cur.w, xp0, xp1, 24, 28);
        w_cur = w_nxt;
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            const float v0 = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * xsc0);
            const float v1 = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * xsc1);
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                float* st = past + size_t(mr) * 3u;
                const float s0 = st[0], s1 = st[1], s2 = st[2];
                const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                const float sum1 = fmaf(v1, wc[3], fmaf(v0, wc[2], fmaf(s2, wc[1], __fmul_rn(s1, wc[0]))));
                if (snap_past && (snaps & 1u)) {
                    float* dst0 = snap_past + size_t(mr) * 3u;
                    dst0[0] = s1;
                    dst0[1] = s2;
                    dst0[2] = v0;
                }
                if (snap_past && (snaps & 2u)) {
                    const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;
                    float* dst1 = snap_past + slot1 + size_t(mr) * 3u;
                    dst1[0] = s2;
                    dst1[1] = v0;
                    dst1[2] = v1;
                }
                st[0] = s2;
                st[1] = v0;
                st[2] = v1;
                qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
                qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
            } else {
                qkv_gate_out[mr] = v0;
                qkv_gate_out[size_t(wqkv_n_out) + size_t(mr)] = v1;
            }
        }
    }

    // Pass 1 (K[1024..2047]): piggybacked row `b64` of U8 beta_alpha (kt=16..31) + gates epilogue
    if (b64 < ba_n_out) {
        if (tid < 4) {
            constexpr int k64 = 32;
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
            uint4 bw_cur = ba_wp[16u * 256u];
#pragma unroll 1
            for (int kt = 16; kt < k64; ++kt) {
                uint4 bw_nxt;
                if (kt + 1 < k64) bw_nxt = ba_wp[size_t(kt + 1) * 256u];
                const int ko = (kt - 16) * 16 + k4;
                const uint32_t* xp0 = sx + ko;
                const uint32_t* xp1 = sx + 256 + ko;
                ba_acc0 = __dp4a(bw_cur.x, xp0[0],  ba_acc0); ba_acc0 = __dp4a(bw_cur.y, xp0[4],  ba_acc0);
                ba_acc0 = __dp4a(bw_cur.z, xp0[8],  ba_acc0); ba_acc0 = __dp4a(bw_cur.w, xp0[12], ba_acc0);
                ba_acc1 = __dp4a(bw_cur.x, xp1[0],  ba_acc1); ba_acc1 = __dp4a(bw_cur.y, xp1[4],  ba_acc1);
                ba_acc1 = __dp4a(bw_cur.z, xp1[8],  ba_acc1); ba_acc1 = __dp4a(bw_cur.w, xp1[12], ba_acc1);
                bw_cur = bw_nxt;
            }
        }
        if (tid < 32) {
            ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1); ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
            ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1); ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
            if (tid == 0) {
                const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
                const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[b64] * ba_os;
                const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[b64];
                const float val0 = float(int32_t(ba_acc0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
                const float val1 = float(int32_t(ba_acc1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
                if (b64 < v_heads) {
                    beta_out[b64] = 1.0f / (1.0f + expf(-val0));
                    beta_out[v_heads + b64] = 1.0f / (1.0f + expf(-val1));
                } else {
                    const int i = b64 - v_heads;
                    if (i < v_heads) {
                        const float dt_i = dt[i];
                        const float a_i = a[i];
                        const float g0 = val0 + dt_i;
                        const float g1 = val1 + dt_i;
                        alpha_out[i] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a_i);
                        alpha_out[v_heads + i] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a_i);
                    }
                }
            }
        }
    }
}

// Wave M10-D: Zero-reload 4-Pass K-Quarter quantizer for R in {3, 4} (K=2048 -> 128 u32 words/row/pass).
// R=3 uses only sx[384] + 32 B rbuf = 1,568 B raw (~2,100 B ELF <= 3 KiB);
// R=4 uses only sx[512] + 32 B rbuf = 2,080 B raw (~2,612 B ELF <= 3 KiB).
// Zero local arrays -> 0 B/thread LMEM; convergent __syncthreads() around rbuf union reuse.
