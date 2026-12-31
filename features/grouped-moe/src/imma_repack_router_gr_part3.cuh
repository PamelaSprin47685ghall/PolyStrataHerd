#if defined(__MUSA_BUILD__)
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_r8_2half_kernel(const uint4* __restrict__ w,
                                      const uint32_t* __restrict__ seg_u32,
                                      const float* __restrict__ seg_sc,
                                      const uint32_t* __restrict__ seg_su,
                                      float* __restrict__ partials,
                                      int n_in, int n_out_padded, int rows) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[8][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    static_assert(sizeof(sm) + sizeof(sr_w) <= 2560u,
                  "gr_down_prequant_r8_2half raw SMEM must stay <= 2,560 B (<< 3 KiB cliff)");

    constexpr int kStride = 64;
    constexpr int kPasses = 8;

#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int r_base = half * 8;
        const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;
        if (h_rows <= 0) break;
        if (half > 0) __syncthreads(); // WAR barrier: retire sm.sr_a / sr_w before next half load_chunk(0)

        const size_t sc_base = size_t(half) * 32u + size_t(ks) * 8u;
        const uint32_t* seg_base = seg_u32 + sc_base * 512u;
        unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
        unsigned int wsum = 0u;

        auto load_chunk = [&](int p) {
            const int ri = tid >> 6;        // 0..3
            const int wi = tid & 63;        // 0..63
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < h_rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < h_rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        };

        load_chunk(0);
        __syncthreads();

        if constexpr (IS_U4) {
            const int k128 = n_in >> 7;
            const int k128_seg = k128 >> 2;
            const int k_p = k128_seg / kPasses;
            const int kt_beg = ks * k128_seg;
            const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                                + size_t(kt_beg + k_sub) * 256u;
            auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
                acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
                acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
                acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
                acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
                acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
                acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
                acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
                wsum = __dp4a(lo, 0x01010101u, wsum);
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
                acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
                acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
                acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
                acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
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
            const int k_p = k64_seg / kPasses;
            const int kt_beg = ks * k64_seg;
            const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                                + size_t(kt_beg + k_sub) * 256u;
            auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
                acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
                acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
                acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
                acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
                acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
                wsum = __dp4a(ww, 0x01010101u, wsum);
            };
            uint4 wv = wp[0];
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

        __syncthreads();
        imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
        imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
        imma_reduce4_u32_smem(wsum, sm.sx);

        if (k4 == 0) {
            const int rslot = k_sub * 16 + (lane64 >> 2);
            sm.sr_a[0][rslot] = acc0;
            sm.sr_a[1][rslot] = acc1;
            sm.sr_a[2][rslot] = acc2;
            sm.sr_a[3][rslot] = acc3;
            sm.sr_a[4][rslot] = acc4;
            sm.sr_a[5][rslot] = acc5;
            sm.sr_a[6][rslot] = acc6;
            sm.sr_a[7][rslot] = acc7;
            sr_w[rslot] = wsum;
        }
        __syncthreads();
        if (tid < 16) {
            const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                if (ri < h_rows) {
                    const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                         + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                    const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                    int32_t sd;
                    if constexpr (IS_U4) {
                        sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                    } else {
                        sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                    }
                    partials[(size_t(r_base + ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                        float(sd) * seg_sc[sc_base + size_t(ri)];
                }
            }
        }
    }
}
#endif // defined(__MUSA_BUILD__)

// Wave X23-A + Wave X25-A: 0-Loop 4-Cluster 2-Half Grid GR Down Prequant for rows in [9..16] (256T).
// Adjacent CTAs (2*sub_g, 2*sub_g+1) map to (half=0, half=1) on the exact same weight tile so L1/SLC coalesces
// concurrent weight reads. Wave X25-A parks (half, sub_g, ks, h_rows) in __shared__ volatile int s_ep[4] (16 B)
// so all 9 cross-K-loop scalar/pointer VGPRs die before the K-loop (U8 50 -> <=44, U4 53 -> <=47, 4-Cluster, 0-ULP).
#if defined(__MUSA_BUILD__)
template <bool IS_U4, bool PIGGYBACK_INJ = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_r8_2half_grid_kernel(const uint4* __restrict__ w,
                                           const uint32_t* __restrict__ seg_u32,
                                           const float* __restrict__ seg_sc,
                                           const uint32_t* __restrict__ seg_su,
                                           float* __restrict__ partials,
                                           int n_in, int n_out_padded, int rows,
                                           const uint4* __restrict__ w_inj = nullptr,
                                           const uint32_t* __restrict__ seg_u32_inj = nullptr,
                                           int n_in_inj = 0) {
    const int half = int(blockIdx.x) & 1;
    const int sub_g = int(blockIdx.x) >> 1;
    const int ks = int(blockIdx.y);
    const int r_base = half * 8;
    const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;
    if (h_rows <= 0) return;

    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[8][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ volatile int s_ep[4];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_ep) <= 2560u,
                  "gr_down_prequant_r8_2half_grid raw SMEM must stay <= 2,560 B (<< 3 KiB cliff)");

    constexpr int kStride = 64;
    constexpr int kPasses = 8;

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    if (tid == 0) {
        s_ep[0] = half;
        s_ep[1] = sub_g;
        s_ep[2] = ks;
        s_ep[3] = h_rows;
    }
    {
        const uint32_t* seg0 = seg_u32 + (size_t(half) * 32u + size_t(ks) * 8u) * 512u;
        const int ri = tid >> 6;        // 0..3
        const int wi = tid & 63;        // 0..63
        sm.sx[ri * 64 + wi]       = (ri < h_rows)     ? seg0[size_t(ri) * 512u + size_t(wi)]     : 0x80808080u;
        sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < h_rows) ? seg0[size_t(ri + 4) * 512u + size_t(wi)] : 0x80808080u;
    }
    __syncthreads();

    auto load_chunk = [&](int p) {
        const int ep_half = s_ep[0];
        const int ep_ks = s_ep[2];
        const int ep_h_rows = s_ep[3];
        const uint32_t* seg_base = seg_u32 + (size_t(ep_half) * 32u + size_t(ep_ks) * 8u) * 512u;
        const int ri = tid >> 6;        // 0..3
        const int wi = tid & 63;        // 0..63
        const int off = p * 64 + wi;
        sm.sx[ri * 64 + wi]       = (ri < ep_h_rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
        sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < ep_h_rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
    };

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses;
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
            acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            acc4 = __dp4a(lo, xp0[4 * kStride], acc4);
            acc5 = __dp4a(lo, xp0[5 * kStride], acc5);
            acc6 = __dp4a(lo, xp0[6 * kStride], acc6);
            acc7 = __dp4a(lo, xp0[7 * kStride], acc7);
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
            acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
            acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
            acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
            acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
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
        const int k_p = k64_seg / kPasses;
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
            acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
            acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
            acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
            acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        uint4 wv = wp[0];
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

    __syncthreads();
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
    imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = tid >> 2;
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        sm.sr_a[2][rslot] = acc2;
        sm.sr_a[3][rslot] = acc3;
        sm.sr_a[4][rslot] = acc4;
        sm.sr_a[5][rslot] = acc5;
        sm.sr_a[6][rslot] = acc6;
        sm.sr_a[7][rslot] = acc7;
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const int ep_half = s_ep[0];
        const int ep_sub_g = s_ep[1];
        const int ep_ks = s_ep[2];
        const int ep_h_rows = s_ep[3];
        const int ep_r_base = ep_half * 8;
        const size_t ep_sc_base = size_t(ep_half) * 32u + size_t(ep_ks) * 8u;
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            if (ri < ep_h_rows) {
                const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                     + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                const uint32_t xsu_r = seg_su[ep_sc_base + size_t(ri)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ep_r_base + ri) * 4u + size_t(ep_ks)) * size_t(n_out_padded) + size_t(ep_sub_g * 16 + tid)] =
                    float(sd) * seg_sc[ep_sc_base + size_t(ri)];
            }
        }
    }
    // Wave X33-E: Post-epilogue CTA-uniform piggyback of the 4 fused out_inj columns (sub_g < 4 -> 1 col/CTA),
    // eliminating the 8-CTA 2nd wave tail (136 -> 128 CTAs) with +0 B SMEM, V<=44 (4-Cluster), strict 0-ULP.
    if constexpr (PIGGYBACK_INJ) {
        const int ep_sub_g_i = s_ep[1];
        if (ep_sub_g_i < 4) {
            const int inj_row_base = (int(gridDim.x) >> 1) * 16;
            unsigned int i_acc0 = 0u, i_acc1 = 0u, i_acc2 = 0u, i_acc3 = 0u;
            unsigned int i_acc4 = 0u, i_acc5 = 0u, i_acc6 = 0u, i_acc7 = 0u;
            unsigned int i_wsum = 0u;
            {
                const int ep_half_i = s_ep[0];
                const int ep_ks_i = s_ep[2];
                const int ep_h_rows_i = s_ep[3];
                const int b64_i = inj_row_base >> 6;
                const int sub_i = (inj_row_base >> 4) & 3;
                const int kt_init = tid >> 2;
                const uint32_t* seg_i = seg_u32_inj + (size_t(ep_half_i) * 32u + size_t(ep_ks_i) * 8u) * 512u;
                if constexpr (IS_U4) {
                    const int k128_i = n_in_inj >> 7;
                    const int k128_seg_i = k128_i >> 2;
                    if (kt_init < k128_seg_i) {
                        const uint4* wpi = w_inj + (size_t(b64_i) * size_t(k128_i) * 4u + size_t(sub_i)) * 64u
                                         + size_t(ep_sub_g_i * 4 + k4)
                                         + size_t(ep_ks_i * k128_seg_i + kt_init) * 256u;
                        const uint4 wv = wpi[0];
                        const int xoff_base = kt_init * 32 + k4;
#pragma unroll 1
                        for (int wi = 0; wi < 4; ++wi) {
                            const uint32_t ww = (wi == 0) ? wv.x : (wi == 1) ? wv.y : (wi == 2) ? wv.z : wv.w;
#pragma unroll 1
                            for (int nib = 0; nib < 2; ++nib) {
                                const uint32_t wn = (nib == 0) ? (ww & 0x0F0F0F0Fu) : ((ww >> 4) & 0x0F0F0F0Fu);
                                const uint32_t* xp = seg_i + size_t(xoff_base + wi * 8 + nib * 4);
                                i_acc0 = __dp4a(wn, (0 < ep_h_rows_i) ? xp[0 * 512] : 0x80808080u, i_acc0);
                                i_acc1 = __dp4a(wn, (1 < ep_h_rows_i) ? xp[1 * 512] : 0x80808080u, i_acc1);
                                i_acc2 = __dp4a(wn, (2 < ep_h_rows_i) ? xp[2 * 512] : 0x80808080u, i_acc2);
                                i_acc3 = __dp4a(wn, (3 < ep_h_rows_i) ? xp[3 * 512] : 0x80808080u, i_acc3);
                                i_acc4 = __dp4a(wn, (4 < ep_h_rows_i) ? xp[4 * 512] : 0x80808080u, i_acc4);
                                i_acc5 = __dp4a(wn, (5 < ep_h_rows_i) ? xp[5 * 512] : 0x80808080u, i_acc5);
                                i_acc6 = __dp4a(wn, (6 < ep_h_rows_i) ? xp[6 * 512] : 0x80808080u, i_acc6);
                                i_acc7 = __dp4a(wn, (7 < ep_h_rows_i) ? xp[7 * 512] : 0x80808080u, i_acc7);
                                i_wsum = __dp4a(wn, 0x01010101u, i_wsum);
                            }
                        }
                    }
                } else {
                    const int k64_i = n_in_inj >> 6;
                    const int k64_seg_i = k64_i >> 2;
                    if (kt_init < k64_seg_i) {
                        const uint4* wpi = w_inj + (size_t(b64_i) * size_t(k64_i) * 4u + size_t(sub_i)) * 64u
                                         + size_t(ep_sub_g_i * 4 + k4)
                                         + size_t(ep_ks_i * k64_seg_i + kt_init) * 256u;
                        const uint4 wv = wpi[0];
                        const int xoff_base = kt_init * 16 + k4;
#pragma unroll 1
                        for (int wi = 0; wi < 4; ++wi) {
                            const uint32_t ww = (wi == 0) ? wv.x : (wi == 1) ? wv.y : (wi == 2) ? wv.z : wv.w;
                            const uint32_t* xp = seg_i + size_t(xoff_base + wi * 4);
                            i_acc0 = __dp4a(ww, (0 < ep_h_rows_i) ? xp[0 * 512] : 0x80808080u, i_acc0);
                            i_acc1 = __dp4a(ww, (1 < ep_h_rows_i) ? xp[1 * 512] : 0x80808080u, i_acc1);
                            i_acc2 = __dp4a(ww, (2 < ep_h_rows_i) ? xp[2 * 512] : 0x80808080u, i_acc2);
                            i_acc3 = __dp4a(ww, (3 < ep_h_rows_i) ? xp[3 * 512] : 0x80808080u, i_acc3);
                            i_acc4 = __dp4a(ww, (4 < ep_h_rows_i) ? xp[4 * 512] : 0x80808080u, i_acc4);
                            i_acc5 = __dp4a(ww, (5 < ep_h_rows_i) ? xp[5 * 512] : 0x80808080u, i_acc5);
                            i_acc6 = __dp4a(ww, (6 < ep_h_rows_i) ? xp[6 * 512] : 0x80808080u, i_acc6);
                            i_acc7 = __dp4a(ww, (7 < ep_h_rows_i) ? xp[7 * 512] : 0x80808080u, i_acc7);
                            i_wsum = __dp4a(ww, 0x01010101u, i_wsum);
                        }
                    }
                }
            }
            __syncthreads();
            imma_reduce4_u32_pair_smem(i_acc0, i_acc1, sm.sx);
            imma_reduce4_u32_pair_smem(i_acc2, i_acc3, sm.sx);
            imma_reduce4_u32_pair_smem(i_acc4, i_acc5, sm.sx);
            imma_reduce4_u32_pair_smem(i_acc6, i_acc7, sm.sx);
            imma_reduce4_u32_smem(i_wsum, sm.sx);
            if (k4 == 0) {
                const int rslot = tid >> 2;
                sm.sr_a[0][rslot] = i_acc0;
                sm.sr_a[1][rslot] = i_acc1;
                sm.sr_a[2][rslot] = i_acc2;
                sm.sr_a[3][rslot] = i_acc3;
                sm.sr_a[4][rslot] = i_acc4;
                sm.sr_a[5][rslot] = i_acc5;
                sm.sr_a[6][rslot] = i_acc6;
                sm.sr_a[7][rslot] = i_acc7;
                sr_w[rslot] = i_wsum;
            }
            __syncthreads();
            if (tid < 8) {
                const int ri = tid;
                const int ep_h_rows2 = s_ep[3];
                if (ri < ep_h_rows2) {
                    const int ep_half2 = s_ep[0];
                    const int ep_sub_g2 = s_ep[1];
                    const int ep_ks2 = s_ep[2];
                    const size_t ep_sc_base = size_t(ep_half2) * 32u + size_t(ep_ks2) * 8u;
                    uint32_t dot_u = 0u;
                    uint32_t ws_u = 0u;
#pragma unroll 1
                    for (int s = 0; s < 64; ++s) {
                        dot_u += sm.sr_a[ri][s];
                        ws_u += sr_w[s];
                    }
                    const uint32_t xsu_r = seg_su[ep_sc_base + size_t(ri)];
                    int32_t sd;
                    if constexpr (IS_U4) {
                        sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                    } else {
                        sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                    }
                    partials[(size_t(ep_half2 * 8 + ri) * 4u + size_t(ep_ks2)) * size_t(n_out_padded)
                             + size_t(inj_row_base + ep_sub_g2)] =
                        float(sd) * seg_sc[ep_sc_base + size_t(ri)];
                }
            }
        }
    }
}
#endif // defined(__MUSA_BUILD__)

// Wave X25-A: 8-CTA 16-way L1-direct GR Down Fused Out-Inj4 Kernel (grid=(2, 4), 256T, 0-ULP, 0 __shfl, 0 atomic).
// Eliminates the 8-CTA 2nd wave tail on down_grid (136 -> 128 CTAs = 1.000 full 4-Cluster wave for hc_lr=256).
// 16 groups of k_sub = tid >> 4 x 16 lanes (col4 = lane16 >> 2, k4 = lane16 & 3) run 1 iter (U4) / 2 iters (U8).
#if defined(__MUSA_BUILD__)
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_inj4_r8_2half_kernel(const uint4* __restrict__ w,
                                  const uint32_t* __restrict__ seg_u32,
                                  const float* __restrict__ seg_sc,
                                  const uint32_t* __restrict__ seg_su,
                                  float* __restrict__ partials,
                                  int n_in, int n_out_padded, int hc_lr, int rows) {
    const int half = int(blockIdx.x) & 1;
    const int ks = int(blockIdx.y);
    const int r_base = half * 8;
    const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;
    if (h_rows <= 0) return;

    const int tid = int(threadIdx.x);
    const int k_sub = tid >> 4;        // 0..15
    const int lane16 = tid & 15;       // 0..15 (col4 = lane16 >> 2, k4 = lane16 & 3)
    const int col4 = lane16 >> 2;      // 0..3
    const int k4 = lane16 & 3;         // 0..3
    const int b64 = hc_lr >> 6;
    const int sub = (hc_lr >> 4) & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[8][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ volatile int s_ep[4];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_ep) <= 2560u,
                  "gr_down_inj4_r8_2half raw SMEM must stay <= 2,560 B (<< 3 KiB cliff)");

    if (tid == 0) {
        s_ep[0] = half;
        s_ep[1] = ks;
        s_ep[2] = h_rows;
        s_ep[3] = 0;
    }
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const uint4* wp_base = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane16)
                                 + size_t(ks * k128_seg) * 256u;
#pragma unroll 1
        for (int kt = k_sub; kt < k128_seg; kt += 16) {
            const uint4 wv = wp_base[size_t(kt) * 256u];
            const int xoff_base = kt * 32 + k4;
#pragma unroll 1
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t ww = (wi == 0) ? wv.x : (wi == 1) ? wv.y : (wi == 2) ? wv.z : wv.w;
#pragma unroll 1
                for (int nib = 0; nib < 2; ++nib) {
                    const uint32_t wn = (nib == 0) ? (ww & 0x0F0F0F0Fu) : ((ww >> 4) & 0x0F0F0F0Fu);
                    const int hr = s_ep[2];
                    const uint32_t* xp = seg_u32
                        + (size_t(s_ep[0]) * 32u + size_t(s_ep[1]) * 8u) * 512u
                        + size_t(xoff_base + wi * 8 + nib * 4);
                    acc0 = __dp4a(wn, (0 < hr) ? xp[0 * 512] : 0x80808080u, acc0);
                    acc1 = __dp4a(wn, (1 < hr) ? xp[1 * 512] : 0x80808080u, acc1);
                    acc2 = __dp4a(wn, (2 < hr) ? xp[2 * 512] : 0x80808080u, acc2);
                    acc3 = __dp4a(wn, (3 < hr) ? xp[3 * 512] : 0x80808080u, acc3);
                    acc4 = __dp4a(wn, (4 < hr) ? xp[4 * 512] : 0x80808080u, acc4);
                    acc5 = __dp4a(wn, (5 < hr) ? xp[5 * 512] : 0x80808080u, acc5);
                    acc6 = __dp4a(wn, (6 < hr) ? xp[6 * 512] : 0x80808080u, acc6);
                    acc7 = __dp4a(wn, (7 < hr) ? xp[7 * 512] : 0x80808080u, acc7);
                    wsum = __dp4a(wn, 0x01010101u, wsum);
                }
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const uint4* wp_base = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane16)
                                 + size_t(ks * k64_seg) * 256u;
#pragma unroll 1
        for (int kt = k_sub; kt < k64_seg; kt += 16) {
            const uint4 wv = wp_base[size_t(kt) * 256u];
            const int xoff_base = kt * 16 + k4;
#pragma unroll 1
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t ww = (wi == 0) ? wv.x : (wi == 1) ? wv.y : (wi == 2) ? wv.z : wv.w;
                const int hr = s_ep[2];
                const uint32_t* xp = seg_u32
                    + (size_t(s_ep[0]) * 32u + size_t(s_ep[1]) * 8u) * 512u
                    + size_t(xoff_base + wi * 4);
                acc0 = __dp4a(ww, (0 < hr) ? xp[0 * 512] : 0x80808080u, acc0);
                acc1 = __dp4a(ww, (1 < hr) ? xp[1 * 512] : 0x80808080u, acc1);
                acc2 = __dp4a(ww, (2 < hr) ? xp[2 * 512] : 0x80808080u, acc2);
                acc3 = __dp4a(ww, (3 < hr) ? xp[3 * 512] : 0x80808080u, acc3);
                acc4 = __dp4a(ww, (4 < hr) ? xp[4 * 512] : 0x80808080u, acc4);
                acc5 = __dp4a(ww, (5 < hr) ? xp[5 * 512] : 0x80808080u, acc5);
                acc6 = __dp4a(ww, (6 < hr) ? xp[6 * 512] : 0x80808080u, acc6);
                acc7 = __dp4a(ww, (7 < hr) ? xp[7 * 512] : 0x80808080u, acc7);
                wsum = __dp4a(ww, 0x01010101u, wsum);
            }
        }
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
    imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = k_sub * 4 + col4;
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        sm.sr_a[2][rslot] = acc2;
        sm.sr_a[3][rslot] = acc3;
        sm.sr_a[4][rslot] = acc4;
        sm.sr_a[5][rslot] = acc5;
        sm.sr_a[6][rslot] = acc6;
        sm.sr_a[7][rslot] = acc7;
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 4) {
        const int ep_half = s_ep[0];
        const int ep_ks = s_ep[1];
        const int ep_h_rows = s_ep[2];
        const int ep_r_base = ep_half * 8;
        const size_t ep_sc_base = size_t(ep_half) * 32u + size_t(ep_ks) * 8u;
        uint32_t ws_u = 0u;
#pragma unroll 1
        for (int ks16 = 0; ks16 < 16; ++ks16) {
            ws_u += sr_w[ks16 * 4 + tid];
        }
#pragma unroll 1
        for (int ri = 0; ri < 8; ++ri) {
            if (ri < ep_h_rows) {
                uint32_t dot_u = 0u;
#pragma unroll 1
                for (int ks16 = 0; ks16 < 16; ++ks16) {
                    dot_u += sm.sr_a[ri][ks16 * 4 + tid];
                }
                const uint32_t xsu_r = seg_su[ep_sc_base + size_t(ri)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ep_r_base + ri) * 4u + size_t(ep_ks)) * size_t(n_out_padded) + size_t(hc_lr + tid)] =
                    float(sd) * seg_sc[ep_sc_base + size_t(ri)];
            }
        }
    }
}
#endif // defined(__MUSA_BUILD__)

// Wave X10-A Part A: Zero-Tail 64-CTA (hc_lr=256, 2.000 full waves) / 32-CTA (hc_lr=128, 1.000 full wave)
// GR Down Prequant kernel. Piggybacks the 4 fused out_inj rows (inj_row_base + 0..3) onto sub_g < 4 via
// SMEM accumulators sr_inj[R][16] + sr_inj_w[16] (+0 persistent VGPRs, +0 barriers, <3 KiB SMEM, 0-ULP).
template <int R, bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_64cta_rN_kernel(const uint4* __restrict__ w,
                                      const uint32_t* __restrict__ seg_u32,
                                      const float* __restrict__ seg_sc,
                                      const uint32_t* __restrict__ seg_su,
                                      float* __restrict__ partials,
                                      int n_in, int n_out_padded, int rows,
                                      int inj_row_base) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    __shared__ unsigned int sr_inj[R][16];
    __shared__ unsigned int sr_inj_w[16];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(sr_inj) + sizeof(sr_inj_w) <= 2944u,
                  "gr_down_prequant_64cta raw SMEM must stay <= 2,944 B (< 3 KiB cliff)");

    const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]          : 0x80808080u;
            sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)]   : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]       : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)]   : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    constexpr int kStride = (R == 2) ? 256 : ((R == 3 || R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 3 || R == 4) ? 4 : 8);

    load_chunk(0);
    if (inj_row_base > 0 && sub_g < 4 && tid < 16) {
        sr_inj_w[tid] = 0u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            sr_inj[ri][tid] = 0u;
        }
    }
    __syncthreads();

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses; // 8 for R=2, 4 for R=4, 2 for R=8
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
        const int k_p = k64_seg / kPasses; // 16 for R=2, 8 for R=4, 4 for R=8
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

    __syncthreads(); // WAR barrier before reusing sm.sx[512] for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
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
    if (tid < 16) {
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid];
        const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                     + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                    float(sd) * seg_sc[sc_base + size_t(ri)];
            }
        }
    } else if (tid == 16 && inj_row_base > 0 && sub_g < 4) {
        uint32_t ws_u = 0u;
#pragma unroll
        for (int s = 0; s < 16; ++s) ws_u += sr_inj_w[s];
        const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            if (ri < rows) {
                uint32_t dot_u = 0u;
#pragma unroll
                for (int s = 0; s < 16; ++s) dot_u += sr_inj[ri][s];
                const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(inj_row_base + sub_g)] =
                    float(sd) * seg_sc[sc_base + size_t(ri)];
            }
        }
    }
}

// Wave X10-C1 split (VGPR relief): standalone 8-CTA prep for the R==2 split path.
// Byte-identical 0-ULP math to the retired in-kernel Phase 0 of
// imma_gr_fused_prep_down_64cta_rN_kernel (same reduce32 xor-tree, same amax/8-way-max,
// same lsum summaries, same pack4_u8_from_f4) but writes seg_* scratch instead of holding
// q_lo/q_hi registers across the down GEMV (they pushed the fused R2 instances to VGPR 75/79,
// over the 64-VGPR 2-Cluster cliff). grid=(4, rows); each CTA owns (ks, r_idx).
// WRITE_PREV: r_io read-only here; the deferred r_io update stays in finish_up (UPDATE_R),
// exactly as the fused kernel and the 3-launch fallback prep (WRITE_R_INPLACE=false under
// fused semantics). NOTE: fused Phase 0 wrote gr_xn only from sub_g==0 CTAs; here every
// (ks, r_idx) CTA writes its own stream exactly once -- same values, no cross-CTA race.
// VGPR of this kernel is NOT locally verified (no mcc on this host); see scope report.
template <bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_prep_r2_kernel(float* __restrict__ r_io,
                             const float* __restrict__ block_out,
                             const float* __restrict__ prev_inj,
                             const float* __restrict__ w_norm,
                             const uint16_t* __restrict__ w_smooth,
                             float* __restrict__ gr_xn,
                             uint32_t* __restrict__ seg_u32,
                             float* __restrict__ seg_sc,
                             uint32_t* __restrict__ seg_su,
                             float eps) {
    const int ks = int(blockIdx.x);    // 0..3
    const int r_idx = int(blockIdx.y); // 0..rows-1 (rows==2 on the split path)
    const int tid = int(threadIdx.x);

    __shared__ union {
        float red_f[256];
        uint32_t red_u[256];
    } sm0;
    __shared__ union {
        float s_wrms[16];
        uint32_t s_wsum[16];
    } sr0;
    // R==2 static-SMEM ledger: sm0 1024B + sr0 64B = 1088B (<< 3072B hard gate).
    static_assert(sizeof(sm0) + sizeof(sr0) <= 2656u,
                  "gr_fused_prep_r2 raw SMEM exceeded budget");

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    const size_t seg_idx = size_t(ks) * 8u + size_t(r_idx);
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
    const uint16_t* smooth_s = w_smooth ? (w_smooth + size_t(ks) * 2048u) : nullptr;

    auto reduce32_xor_tree_f = [](const float* p) -> float {
        const float s0a = (p[0] + p[16]) + (p[8] + p[24]);
        asm volatile("" ::: "memory");
        const float s0 = s0a + ((p[4] + p[20]) + (p[12] + p[28]));
        asm volatile("" ::: "memory");
        const float s1a = (p[2] + p[18]) + (p[10] + p[26]);
        asm volatile("" ::: "memory");
        const float s1 = s1a + ((p[6] + p[22]) + (p[14] + p[30]));
        asm volatile("" ::: "memory");
        const float s01 = s0 + s1;
        const float s2a = (p[1] + p[17]) + (p[9] + p[25]);
        asm volatile("" ::: "memory");
        const float s2 = s2a + ((p[5] + p[21]) + (p[13] + p[29]));
        asm volatile("" ::: "memory");
        const float s3a = (p[3] + p[19]) + (p[11] + p[27]);
        asm volatile("" ::: "memory");
        const float s3 = s3a + ((p[7] + p[23]) + (p[15] + p[31]));
        return s01 + (s2 + s3);
    };

    const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
    float4 f0 = r4[tid];
    float4 f1 = r4[256 + tid];
    if constexpr (WRITE_PREV) {
        const float pv = prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f;
#if defined(__MUSA_ARCH__)
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(pv);
#else
        const float gw = 2.0f * (1.0f / (1.0f + expf(-pv)));
#endif
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        {
            const float4 b0 = b4[tid];
            f0 = make_float4(fmaf(b0.x, gw, f0.x), fmaf(b0.y, gw, f0.y),
                             fmaf(b0.z, gw, f0.z), fmaf(b0.w, gw, f0.w));
        }
        asm volatile("" ::: "memory");
        {
            const float4 b1 = b4[256 + tid];
            f1 = make_float4(fmaf(b1.x, gw, f1.x), fmaf(b1.y, gw, f1.y),
                             fmaf(b1.z, gw, f1.z), fmaf(b1.w, gw, f1.w));
        }
    }
    const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    const float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    sm0.red_f[tid] = ss0;
    __syncthreads();
    if (tid < 8) sr0.s_wrms[tid] = reduce32_xor_tree_f(sm0.red_f + tid * 32);
    __syncthreads();
    sm0.red_f[tid] = ss1;
    __syncthreads();
    if (tid < 8) sr0.s_wrms[8 + tid] = reduce32_xor_tree_f(sm0.red_f + tid * 32);
    __syncthreads();
    float ss_tot = sr0.s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += sr0.s_wrms[i];
#if defined(__MUSA_ARCH__)
    const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
#else
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
#endif
    {
        const float4 w0 = wn4[tid];
        f0 = make_float4((f0.x * inv) * w0.x, (f0.y * inv) * w0.y,
                         (f0.z * inv) * w0.z, (f0.w * inv) * w0.w);
        reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = f0;
    }
    {
        const float4 w1 = wn4[256 + tid];
        f1 = make_float4((f1.x * inv) * w1.x, (f1.y * inv) * w1.y,
                         (f1.z * inv) * w1.z, (f1.w * inv) * w1.w);
        reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = f1;
    }
    if (smooth_s) {
        f0 = imma_apply_smooth_f4(f0, smooth_s, tid);
        f1 = imma_apply_smooth_f4(f1, smooth_s, 256 + tid);
    }

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    sm0.red_f[tid] = am;
    __syncthreads();
    if (tid < 8) {
        const float* wp_r = sm0.red_f + tid * 32;
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) m = fmaxf(m, wp_r[j]);
        sr0.s_wrms[tid] = m;
    }
    __syncthreads();
    const float amax = fmaxf(fmaxf(fmaxf(sr0.s_wrms[0], sr0.s_wrms[1]),
                                   fmaxf(sr0.s_wrms[2], sr0.s_wrms[3])),
                             fmaxf(fmaxf(sr0.s_wrms[4], sr0.s_wrms[5]),
                                   fmaxf(sr0.s_wrms[6], sr0.s_wrms[7])));
    uint32_t lsum = 0u;
    uint32_t v_lo = 0x80808080u;
    uint32_t v_hi = 0x80808080u;
    if (amax > 0.0f) {
        const float qinv = 127.0f / amax;
        v_lo = pack4_u8_from_f4(f0, qinv, lsum);
        v_hi = pack4_u8_from_f4(f1, qinv, lsum);
    } else {
        lsum = 8u * 128u;
    }
    uint32_t* dst = seg_u32 + seg_idx * 512u;
    dst[tid] = v_lo;
    dst[256 + tid] = v_hi;
    sm0.red_u[tid] = lsum;
    __syncthreads();
    if (tid < 8) {
        const uint32_t* wp_u = sm0.red_u + tid * 32;
        uint32_t su = 0u;
#pragma unroll
        for (int j = 0; j < 32; ++j) su += wp_u[j];
        sr0.s_wsum[tid] = su;
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t xsu = ((sr0.s_wsum[0] + sr0.s_wsum[1]) + (sr0.s_wsum[2] + sr0.s_wsum[3]))
                           + ((sr0.s_wsum[4] + sr0.s_wsum[5]) + (sr0.s_wsum[6] + sr0.s_wsum[7]));
        seg_sc[seg_idx] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        seg_su[seg_idx] = xsu;
    }
}

// Wave X10-C1: 64-CTA 0-shfl Down for DO_MOE=false (hc_ffn, 40x/beat, R==2 only), split from
// its former fused prep (Phase 0 now lives in imma_gr_fused_prep_r2_kernel above; VGPR relief).
// The R==4 instance is retired: its static SMEM totaled 4724B > 3072B hard limit (sx alone
// 1024 words = 4096B), so rows>=3 take the 3-launch fallback in imma_gr_64cta_fused_norm_down_and_up_gate_mean.
// Poka-yoke: r_io is strictly read-only when WRITE_PREV=true (WRITE_R_INPLACE=false) so sub_g==0
// and sub_g>0 NEVER race on r_io; deferred r_io update executes race-free in Launch 2 (finish_up).
template <int R, bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_prep_down_64cta_rN_kernel(const uint4* __restrict__ w,
                                        const uint32_t* __restrict__ seg_u32,
                                        const float* __restrict__ seg_sc,
                                        const uint32_t* __restrict__ seg_su,
                                        float* __restrict__ partials,
                                        int n_in, int n_out_padded, int rows,
                                        int inj_row_base) {
    static_assert(R == 2, "gr_fused_prep_down_64cta_rN_kernel: R==4 retired (SMEM 4724B > 3072B hard limit); rows>=3 use the 3-launch fallback");
    static_assert(!WRITE_PREV, "gr_fused_prep_down: prep moved to imma_gr_fused_prep_r2_kernel (VGPR relief)");
    if (rows <= 0) return;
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
    // R==2 static-SMEM ledger: sm 2048B + sr_w 256B + s_xsc/s_xsu 16B + sr_inj 128B + sr_inj_w 64B = 2512B.
    // Hard gate is 3072B (<= 2656u budget kept); the retired R==4 instance totaled 4724B, hence banned above.
    // Phase 0 (prep) was split into imma_gr_fused_prep_r2_kernel: the quantized words are no
    // longer held in registers across the GEMV (VGPR relief, fused R2 was 75/79 > 64-VGPR cliff);
    // the seg_* scratch written by the prep kernel is the handoff (layout unchanged).
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_xsc) + sizeof(s_xsu) + sizeof(sr_inj) + sizeof(sr_inj_w) <= 2656u,
                  "gr_fused_prep_down_64cta raw SMEM exceeded budget");

    // Phase 0 (prep) was split into imma_gr_fused_prep_r2_kernel (VGPR relief); seg_* scratch
    // written by that kernel is the handoff. This kernel consumes it exactly like the sibling
    // imma_gr_down_prequant_64cta_rN_kernel (same seg layout, 0-ULP identical down math).
    const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;

    // Stage Pass 0 (low half, 256 words per row) from seg_u32 scratch into sm.sx (verbatim
    // sibling load_chunk(0) for R==2) and zero out_inj SMEM accumulators.
    {
        const int off = tid;
        sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]          : 0x80808080u;
        sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)]   : 0x80808080u;
    }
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

    // Phase 1: 2-pass 64-CTA zero-tail GR Down GEMV + sub_g < 4 LPT out_inj piggyback.
    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int wsum = 0u;

    if constexpr (IS_U4) {
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_p = k128_seg / kPasses; // 8
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0 * kStride], acc0);
            acc1 = __dp4a(lo, xp0[1 * kStride], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
                acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
            }
            wsum = __dp4a(lo, 0x01010101u, wsum);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
            acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
                acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            }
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
                {
                    const int off = (p + 1) * 256 + tid;
                    sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]          : 0x80808080u;
                    sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)]   : 0x80808080u;
                }
                __syncthreads();
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_p = k64_seg / kPasses; // 16
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp0) {
            acc0 = __dp4a(ww, xp0[0 * kStride], acc0);
            acc1 = __dp4a(ww, xp0[1 * kStride], acc1);
            if constexpr (R == 4) {
                acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
                acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            }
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
                {
                    const int off = (p + 1) * 256 + tid;
                    sm.sx[tid]       = (0 < rows) ? seg_base[size_t(off)]          : 0x80808080u;
                    sm.sx[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)]   : 0x80808080u;
                }
                __syncthreads();
            }
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.sx for 0-shuffle 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R == 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx); }
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        if constexpr (R == 4) {
            sm.sr_a[2][rslot] = acc2;
            sm.sr_a[3][rslot] = acc3;
        }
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

__global__ void __launch_bounds__(256, 4)
imma_gr_finish_lo_quant_kernel(const float* __restrict__ partials,
                               const float* __restrict__ wd_scales,
                               float down_out_scale, int down_n_pad,
                               float* __restrict__ gr_lo,
                               float* __restrict__ out_inj, bool fused_inj,
                               uint32_t* __restrict__ lo_u32,
                               float* __restrict__ lo_sc_out,
                               uint32_t* __restrict__ lo_su_out,
                               float up_out_scale, int hc_lr) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    // Wave X33-E: 0-shfl SMEM tree + s_b[256] byte pack eliminates all 13 MUTEX_LOCK_CLUSTER per launch
    // (V=22, SMEM=1332 B, 0 __shfl*, 0 reinterpret_cast, exact __expf, strict 0-ULP).
    __shared__ union {
        float s_f[256];
        uint32_t s_u[256];
    } rw;
    __shared__ union {
        float sw_f[8];
        uint32_t sw_u[8];
    } rsw;
    __shared__ uint8_t s_b[256];

    const float* pbase = partials + size_t(row) * 4u * size_t(down_n_pad);
    auto finish_dot = [&](int mr) -> float {
        const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[1 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[2 * size_t(down_n_pad) + size_t(mr)]
                         + pbase[3 * size_t(down_n_pad) + size_t(mr)];
        return sum4 * (wd_scales[mr] * down_out_scale);
    };
    if (fused_inj && out_inj && tid < 4) {
        out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
    }
    float y = 0.0f;
    if (tid < hc_lr) {
        const float v = finish_dot(tid) * 0.25f;
#if defined(__MUSA_ARCH__)
        y = v * herd::musa_math::sigmoidf_fast(v);
#else
        y = v / (1.0f + __expf(-v));
#endif
        if (gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
    }
    const float row_amax = imma_block_max_256_smem(fabsf(y), rw.s_f, rsw.sw_f);
    const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t u = 0u;
    if (tid < hc_lr) {
        u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
    }
    s_b[tid] = uint8_t(u & 0xFFu);
    __syncthreads();
    if (tid < (hc_lr >> 2)) {
        const int b = tid << 2;
        lo_u32[size_t(row) * 64u + size_t(tid)] =
            uint32_t(s_b[b]) | (uint32_t(s_b[b + 1]) << 8) |
            (uint32_t(s_b[b + 2]) << 16) | (uint32_t(s_b[b + 3]) << 24);
    }
    const uint32_t lo_su = imma_block_sum_u_256_smem(u, rw.s_u, rsw.sw_u);
    if (tid == 0) {
        lo_sc_out[row] = lo_sc;
        lo_su_out[row] = lo_su;
    }
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_rN_kernel(const uint32_t* __restrict__ lo_u32,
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
    const int b16 = int(blockIdx.x); // 0..127 (128 CTAs = 100% of all 128 MPs!)
    const int tid = int(threadIdx.x);
    const int c = tid >> 6;          // 0..3 (1 quarter per HC stream!)
    const int l64 = tid & 63;        // 0..63
    const int row16 = l64 >> 2;      // 0..15
    const int k4 = l64 & 3;          // 0..3
    const int b64 = b16 >> 2;        // 0..31
    const int sub16 = b16 & 3;       // 0..3
    const int loff = sub16 * 64 + l64;
    const int d = b16 * 16 + row16;

    __shared__ union {
        uint32_t s_lo[R * 64]; // R=8: 2,048 B
        float s_mix[R * 64];   // R=8: 8 rows x 16 cols x 4 streams = 2,048 B
        uint32_t s_red[512];   // Wave X8-C: unified 512-word scratch enables pair_smem for R=2/4/8 (-2/-4 barriers, <=2112 B << 3 KiB)
    } buf;
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];

    // Load pre-quantized lo_u32 (SLC-hot 0.5-2 KiB) into SMEM
    if constexpr (R == 2) {
        if (tid < 128) {
            const int r = tid >> 6;
            buf.s_lo[tid] = (r < rows) ? lo_u32[tid] : 0x80808080u;
        }
    } else if constexpr (R == 3) {
        const int r0 = tid >> 7;
        const int r1 = r0 + 2;
        buf.s_lo[r0 * 64 + (tid & 63)] = (r0 < rows) ? lo_u32[r0 * 64 + (tid & 63)] : 0x80808080u;
        buf.s_lo[r1 * 64 + (tid & 63)] = (r1 < rows) ? lo_u32[r1 * 64 + (tid & 63)] : 0x80808080u;
    } else if constexpr (R == 4) {
        const int r = tid >> 6;
        buf.s_lo[tid] = (r < rows) ? lo_u32[tid] : 0x80808080u;
    } else {
        const int r0 = tid >> 6;
        const int r1 = r0 + 4;
        buf.s_lo[tid] = (r0 < rows) ? lo_u32[tid] : 0x80808080u;
        buf.s_lo[256 + tid] = (r1 < rows) ? lo_u32[256 + tid] : 0x80808080u;
    }
    if (tid < R) {
        s_lo_sc[tid] = (tid < rows) ? lo_sc_in[tid] : 0.0f;
        s_lo_su[tid] = (tid < rows) ? lo_su_in[tid] : 0u;
    }
    if constexpr (UPDATE_R) {
        // 256 threads = 4 streams x 16 cols x 4 rows (k4) -> zero SMEM needed!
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
        if constexpr (R == 8) {
            const int r2 = 4 + k4;
            if (r2 < rows) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r2) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r2) * 4u + size_t(c)] * 0.25f)));
#endif
                const float ao = prev_ao[size_t(r2) * 2048u + size_t(d)];
                const size_t r_off = (size_t(r2) * 4u + size_t(c)) * 2048u + size_t(d);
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

    __syncthreads(); // WAR barrier: retire buf.s_lo before reusing buf.s_red / buf.s_mix
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    if constexpr (R >= 4) {
        imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    } else if constexpr (R == 3) {
        unsigned int a2_zero = 0u;
        imma_reduce4_u32_pair_smem(a2, a2_zero, buf.s_red);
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

// Wave X73: Parameterized 256/512-CTA GR up_gate_mean (default OFF via musa_gr_up_ctas).
// Preserves exact w_up layout (loff 0..255), 0-atomic, and 0-ULP reduction ordering.
static int imma_gr_up_ctas_mode() {
    return 128;
}

// Wave X76: Default-OFF fail-closed toggle for Zero-Finish GR Up via IEEE-754 FP32 Magic Unpack.
// Keeps down_136_t8 (4 KiB/CTA) untouched, skips imma_gr_finish_lo_quant_kernel completely,
// and reads 4-ks partials (8 KiB/CTA) directly inside up_128 with exact (nib - 8) FP32 unpack.
static bool imma_gr_up_f32magic_enabled() noexcept {
    return false;
}

static bool imma_gr_up_f32magic_qsim_enabled() noexcept {
    return false;
}

// Wave X78b: Revived Anti-Broadcast NOQ 3-Launch GR (default OFF + fail-closed).
// Skips amax + U8 quant in prep_t512 (writes FP32 gr_xn only), skips finish_lo_quant,
// reads gr_xn into 4 KiB SMEM (defeating GlobalL1CacheSupported=0 SLC repeat blowup!),
// and computes down+up via exact IEEE-754 FP32 magic unpack (0 quantization loss in GR!).
static bool imma_gr_noq_smem4k_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

// Wave X81: Default-OFF fail-closed toggle for NOQ SMEM4K down kernel variants:
//   0 = legacy imma_gr_down_136_f32m_smem4k_r2_kernel (no prefetch, 4 passes)
//   1 = 2-deep register wv prefetch (keeps FP32 sx[1024] == 4,096 B, 0-ULP vs mode 0!)
//   2 = 2-pass FP16 sx (2,048 FP16 = 4,096 B, halves passes 4->2 & barriers 8->4, + 2-deep wv prefetch; non-0-ULP vs mode 0)
//   3 = 68-CTA 0-SMEM-K-loop register-reuse f32magic down (2 cols/thread, 2,048 B reduction SMEM, 0 pass barriers)
static int imma_gr_noq_down_v2_mode() noexcept {
    return 0;
}

// Wave X82: Default-OFF fail-closed toggle for Router 128CTA v2:
//   0 = legacy imma_u8_router_shgate_128cta_r2_kernel (sh_gate blocks 126 CTAs at barrier!)
//   1 = strict 0-ULP deferred sh_gate (126 CTAs skip sh_gate wait; sh_gate runs ONLY after rl_out write on blk<rows!)
static int imma_router_128cta_v2_mode() noexcept {
    return 0;
}

// Wave X83: Default-OFF fail-closed toggle for B=2 GDN seqs4_rN<2> specialization (cuts passes 4->2,
// drops wasted rows 2..3 and 1 redundant imma_reduce4_u32_pair_smem; 0-ULP).
static bool imma_gdn_seqs4_r2_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

// Wave X88: Default-OFF fail-closed toggle for 128-CTA persistent 1-wave loops in:
//   - GDN qkv_ba_conv (imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<2, true>, 192 -> 128 CTAs)
//   - QSA lin_mixed   (imma_mixed4_u4u8_prequant_rN_kernel<2, true>, 146 -> 128 CTAs)
static bool imma_mixed_persist128_enabled() noexcept {
    return false;
}

// Wave X113 (T104 / T99 M1): Default-OFF fail-closed toggle for QSA lin_mixed R=2 1-pass 4KB SMEM kernel
// (70V / 4116B, all_u4 -1.517 us/L, mix_16u8 -1.076 us/L, 0-ULP).
static bool imma_mixed4_1pass_4k_r2_enabled() noexcept {
    return false;
}

// Campaign 3: Default-OFF fail-closed toggle for Trunk R=3/4 fast-kernel paths
// (GR noq_4k down/up, Router 128-CTA, lm_head persist128). Zero impact on rows<=2.
static bool imma_musa_trunk_r34_fast_enabled() noexcept {
    return false;
}

static int imma_router_128cta_mode() noexcept {
#if defined(__MUSA_BUILD__)
    return 2;
#else
    return 0;
#endif
}

// Wave X84: Default-OFF fail-closed toggle for GR up f32magic zero-alias 2-barrier + 0-s_qa variant.
//   0 = legacy imma_gr_up_gate_mean_128cta_f32magic_r2_kernel (4 epilogue barriers, s_qa[16] 64B dead SMEM)
//   1 = exact 0-ULP optimized epilogue (drops s_qa[16], separates s_lo[512] + s_mix[128] = 2,580 B <= 3,072 B, 1 fewer barrier!)
static bool imma_gr_up_f32m_v2_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

// Wave X86: Default-OFF fail-closed toggle for 0-shfl SMEM reduction in imma_gr_prep_norm_noq_t512_kernel.
static bool imma_gr_prep_noq_0shfl_enabled() noexcept {
    return false;
}

// Wave X86: Default-OFF fail-closed toggle for 32-CTA x 128T BAR32 GR prep_noq:
//   0 = legacy 8x512T imma_gr_prep_norm_noq_t512_kernel
//   1 = 32-CTA BAR32 for DO_MOE (gr0: eliminates 4x redundant d_exp/fo reads, 576->144 KiB/call)
//   2 = 32-CTA BAR32 for both DO_MOE and WRITE_PREV (gr0 + gr1: fills all 32 MPs)
static int imma_gr_prep_noq_bar32_mode() noexcept {
    return 0;
}

__device__ __forceinline__ float imma_u4_to_f32_magic(uint32_t nib) {
    return __uint_as_float(0x4B000000u | (nib & 0xFu)) - 8388616.0f;
}

__device__ __forceinline__ float imma_u8_to_f32_magic(uint32_t b) {
    return __uint_as_float(0x4B000000u | (b & 0xFFu)) - 8388736.0f;
}

struct ImmaGrNoqRed512Empty { float a[1]; };
struct ImmaGrNoqRed512Full  { float a[512]; };

