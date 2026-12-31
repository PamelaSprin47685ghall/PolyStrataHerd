                                      int n_bias_segs, int rows, float out_scale) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4);

    constexpr int kChunkU32 = 512 / R;            // 512, 256, 128 uint32s per row per pass
    constexpr int kChunkElems = kChunkU32 * 4;    // 2048, 1024, 512 elems per row per pass
    constexpr int kChunkK128 = kChunkElems >> 7;  // 16, 8, 4
    constexpr int kChunkK64 = kChunkElems >> 6;   // 32, 16, 8
    constexpr int kChunkGroups = kChunkElems / G; // 32/16/8 (G=64) or 16/8/4 (G=128)
    constexpr int kTotalGsum = R * kChunkGroups;  // 32 (G=64) or 16 (G=128)
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int sub_g = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * R;
    const int tid = int(threadIdx.x);
    const int u4_sub_groups = u4_rows >> 4;
    const int n4 = n_in >> 2;
    const int n_groups = n_in / G;
    const int n_passes = (n_in + kChunkElems - 1) / kChunkElems;

    __shared__ union {
        uint32_t sx[512];
        float sf[512];
        uint32_t su[512];
        float sr_f[R][64];
        uint32_t sr_tail[R][64];
    } sm;
    __shared__ float s_gsum[kTotalGsum];
    __shared__ struct {
        uint64_t w_tail;
        uint64_t w_tail_scales;
        uint64_t w_u4_bias;
        uint64_t w_tail_bias;
        uint64_t x_sc;
        uint64_t x_xsum;
        uint64_t y;
        float out_scale;
        int n_out;
        int u4_rows;
        int tail_rows;
        int n_bias_segs;
        int rows;
        int sub_g;
        int row_base;
    } s_ep;
    if (tid == 0) {
        s_ep.w_tail = reinterpret_cast<uint64_t>(w_tail);
        s_ep.w_tail_scales = reinterpret_cast<uint64_t>(w_tail_scales);
        s_ep.w_u4_bias = reinterpret_cast<uint64_t>(w_u4_bias);
        s_ep.w_tail_bias = reinterpret_cast<uint64_t>(w_tail_bias);
        s_ep.x_sc = reinterpret_cast<uint64_t>(x_sc);
        s_ep.x_xsum = reinterpret_cast<uint64_t>(x_xsum);
        s_ep.y = reinterpret_cast<uint64_t>(y);
        s_ep.out_scale = out_scale;
        s_ep.n_out = n_out;
        s_ep.u4_rows = u4_rows;
        s_ep.tail_rows = tail_rows;
        s_ep.n_bias_segs = n_bias_segs;
        s_ep.rows = rows;
        s_ep.sub_g = sub_g;
        s_ep.row_base = row_base;
    }

    auto load_chunk = [&](int p, bool need_gsum) {
        const int u32_off = p * kChunkU32;
        if constexpr (R == 1) {
            const int i0 = u32_off + tid;
            const int i1 = u32_off + 256 + tid;
            sm.sx[tid]       = (row_base < rows && i0 < n4) ? x_u32[size_t(row_base) * size_t(n4) + size_t(i0)] : 0x80808080u;
            sm.sx[256 + tid] = (row_base < rows && i1 < n4) ? x_u32[size_t(row_base) * size_t(n4) + size_t(i1)] : 0x80808080u;
        } else if constexpr (R == 2) {
            const int i0 = u32_off + tid;
            const int r0 = row_base + 0;
            const int r1 = row_base + 1;
            sm.sx[tid]       = (r0 < rows && i0 < n4) ? x_u32[size_t(r0) * size_t(n4) + size_t(i0)] : 0x80808080u;
            sm.sx[256 + tid] = (r1 < rows && i0 < n4) ? x_u32[size_t(r1) * size_t(n4) + size_t(i0)] : 0x80808080u;
        } else {
            const int ri = tid >> 7;  // 0..1
            const int wi = tid & 127; // 0..127
            const int i0 = u32_off + wi;
            const int r0 = row_base + ri;
            const int r2 = row_base + ri + 2;
            sm.sx[ri * 128 + wi]       = (r0 < rows && i0 < n4) ? x_u32[size_t(r0) * size_t(n4) + size_t(i0)] : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (r2 < rows && i0 < n4) ? x_u32[size_t(r2) * size_t(n4) + size_t(i0)] : 0x80808080u;
        }
        if (need_gsum && tid < kTotalGsum) {
            const int ri = tid / kChunkGroups;
            const int gi = tid & (kChunkGroups - 1);
            const int r_act = row_base + ri;
            const int g_act = p * kChunkGroups + gi;
            s_gsum[tid] = (r_act < rows && g_act < n_groups)
                              ? x_gsum[size_t(r_act) * size_t(n_groups) + size_t(g_act)]
                              : 0.0f;
        }
    };

    if (sub_g < u4_sub_groups) {
        const int b64 = sub_g >> 2;
        const int sub = sub_g & 3;
        const int lane64 = tid & 63;
        const int r16 = lane64 >> 2;
        const int k4 = lane64 & 3;
        const int k_sub = tid >> 6;
        const int k128 = n_in >> 7;
        const int mr = sub_g * 16 + r16;

        auto accum_word_rN = [](uint32_t ww, const uint32_t* xp0,
                                uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            d0 = gr_asym_dp4a_u8(lo, xp0[0 * kChunkU32], d0);
            if constexpr (R >= 2) d1 = gr_asym_dp4a_u8(lo, xp0[1 * kChunkU32], d1);
            if constexpr (R >= 4) {
                d2 = gr_asym_dp4a_u8(lo, xp0[2 * kChunkU32], d2);
                d3 = gr_asym_dp4a_u8(lo, xp0[3 * kChunkU32], d3);
            }
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            d0 = gr_asym_dp4a_u8(hi, xp0[0 * kChunkU32 + 4], d0);
            if constexpr (R >= 2) d1 = gr_asym_dp4a_u8(hi, xp0[1 * kChunkU32 + 4], d1);
            if constexpr (R >= 4) {
                d2 = gr_asym_dp4a_u8(hi, xp0[2 * kChunkU32 + 4], d2);
                d3 = gr_asym_dp4a_u8(hi, xp0[3 * kChunkU32 + 4], d3);
            }
        };

        float facc0 = 0.0f, facc1 = 0.0f, facc2 = 0.0f, facc3 = 0.0f;

#pragma unroll 1
        for (int p = 0; p < n_passes; ++p) {
            if (p > 0) __syncthreads();
            load_chunk(p, true);
            __syncthreads();

            const int kt_base = p * kChunkK128;
            const int kt_rem = min(kChunkK128, k128 - kt_base);
#pragma unroll 1
            for (int kt = k_sub; kt < kt_rem; kt += 4) {
                const int kt_glob = kt_base + kt;
                const uint4 wv = w_u4[((size_t(b64) * size_t(k128) + size_t(kt_glob)) * 4u + size_t(sub)) * 64u +
                                      size_t(lane64)];
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                if constexpr (G == 64) {
                    uint2 m2;
                    if constexpr (META_ROWMAJOR) {
                        m2 = reinterpret_cast<const uint2*>(w_meta)[size_t(mr) * size_t(k128) + size_t(kt_glob)];
                    } else {
                        const size_t m_idx =
                            ((size_t(b64) * size_t(k128) + size_t(kt_glob)) * 4u + size_t(sub)) * 16u + size_t(r16);
                        m2 = reinterpret_cast<const uint2*>(w_meta)[m_idx];
                    }
                    float s0, z0;
                    {
                        uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                        accum_word_rN(wv.x, xp0 + 0, d0, d1, d2, d3);
                        accum_word_rN(wv.y, xp0 + 8, d0, d1, d2, d3);
                        gr_asym_unpack_h2(m2.x, s0, z0);
                        const int g0 = kt * 2;
                        facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[0 * kChunkGroups + g0], facc0));
                        if constexpr (R >= 2) facc1 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[1 * kChunkGroups + g0], facc1));
                        if constexpr (R >= 4) {
                            facc2 = fmaf(s0, float(int32_t(d2) - kCenter), fmaf(z0, s_gsum[2 * kChunkGroups + g0], facc2));
                            facc3 = fmaf(s0, float(int32_t(d3) - kCenter), fmaf(z0, s_gsum[3 * kChunkGroups + g0], facc3));
                        }
                    }
                    {
                        uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                        accum_word_rN(wv.z, xp0 + 16, d0, d1, d2, d3);
                        accum_word_rN(wv.w, xp0 + 24, d0, d1, d2, d3);
                        gr_asym_unpack_h2(m2.y, s0, z0);
                        const int g1 = kt * 2 + 1;
                        facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[0 * kChunkGroups + g1], facc0));
                        if constexpr (R >= 2) facc1 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[1 * kChunkGroups + g1], facc1));
                        if constexpr (R >= 4) {
                            facc2 = fmaf(s0, float(int32_t(d2) - kCenter), fmaf(z0, s_gsum[2 * kChunkGroups + g1], facc2));
                            facc3 = fmaf(s0, float(int32_t(d3) - kCenter), fmaf(z0, s_gsum[3 * kChunkGroups + g1], facc3));
                        }
                    }
                } else {
                    uint32_t mb;
                    if constexpr (META_ROWMAJOR) {
                        mb = reinterpret_cast<const uint32_t*>(w_meta)[size_t(mr) * size_t(k128) + size_t(kt_glob)];
                    } else {
                        const size_t m_idx =
                            ((size_t(b64) * size_t(k128) + size_t(kt_glob)) * 4u + size_t(sub)) * 16u + size_t(r16);
                        mb = reinterpret_cast<const uint32_t*>(w_meta)[m_idx];
                    }
                    uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                    accum_word_rN(wv.x, xp0 + 0,  d0, d1, d2, d3);
                    accum_word_rN(wv.y, xp0 + 8,  d0, d1, d2, d3);
                    accum_word_rN(wv.z, xp0 + 16, d0, d1, d2, d3);
                    accum_word_rN(wv.w, xp0 + 24, d0, d1, d2, d3);
                    float s0, z0;
                    gr_asym_unpack_h2(mb, s0, z0);
                    const int g0 = kt;
                    facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[0 * kChunkGroups + g0], facc0));
                    if constexpr (R >= 2) facc1 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[1 * kChunkGroups + g0], facc1));
                    if constexpr (R >= 4) {
                        facc2 = fmaf(s0, float(int32_t(d2) - kCenter), fmaf(z0, s_gsum[2 * kChunkGroups + g0], facc2));
                        facc3 = fmaf(s0, float(int32_t(d3) - kCenter), fmaf(z0, s_gsum[3 * kChunkGroups + g0], facc3));
                    }
                }
            }
        }

        __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.sf
        if constexpr (R == 1) {
            gr_asym_reduce4_f_smem(facc0, sm.sf);
        } else {
            gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);
            if constexpr (R >= 4) gr_asym_reduce4_f_pair_smem(facc2, facc3, sm.sf);
        }
        if (k4 == 0) {
            const int rslot = k_sub * 16 + r16;
            sm.sr_f[0][rslot] = facc0;
            if constexpr (R >= 2) sm.sr_f[1][rslot] = facc1;
            if constexpr (R >= 4) {
                sm.sr_f[2][rslot] = facc2;
                sm.sr_f[3][rslot] = facc3;
            }
        }
        __syncthreads();
        if (tid < 16) {
            GR_ASYM_EP_REF(s_ep);
            const int ep_sg = ep.sub_g;
            const int ep_nout = ep.n_out;
            const int ep_u4 = ep.u4_rows;
            const int ep_nbs = ep.n_bias_segs;
            const int ep_rows = ep.rows;
            const int ep_rb = ep.row_base;
            const float ep_os = ep.out_scale;
            const float* ep_bias = reinterpret_cast<const float*>(static_cast<size_t>(ep.w_u4_bias));
            const float* ep_xsc = reinterpret_cast<const float*>(static_cast<size_t>(ep.x_sc));
            float* ep_y = reinterpret_cast<float*>(static_cast<size_t>(ep.y));
            const int out_col = ep_sg * 16 + tid;
            if (out_col < ep_nout) {
                float b_u4 = ep_bias[out_col];
                if (ep_nbs == 4) {
                    b_u4 += ep_bias[size_t(ep_u4) + size_t(out_col)]
                          + ep_bias[2u * size_t(ep_u4) + size_t(out_col)]
                          + ep_bias[3u * size_t(ep_u4) + size_t(out_col)];
                }
#pragma unroll
                for (int ri = 0; ri < R; ++ri) {
                    const int r_act = ep_rb + ri;
                    if (r_act < ep_rows) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid]
                                          + sm.sr_f[ri][32 + tid] + sm.sr_f[ri][48 + tid];
                        ep_y[size_t(r_act) * size_t(ep_nout) + size_t(out_col)] =
                            (dot_f - b_u4) * (ep_xsc[r_act] * ep_os);
                    }
                }
            }
        }
    } else {
        // CTA-uniform U8 tail branch (handles arbitrary tail_rows in 4-row sub-batches)
        __syncthreads();
        GR_ASYM_EP_REF(s_ep);
        const uint4* const wt_ptr = reinterpret_cast<const uint4*>(static_cast<size_t>(ep.w_tail));
        const int t_rows = ep.tail_rows;
        const int tail_base = (ep.sub_g - u4_sub_groups) * 16;
        const int tail_cnt = min(16, max(0, t_rows - tail_base));
        const int k64 = n_in >> 6;
        const int k_sub16 = tid >> 4; // 0..15
        const int tr4 = (tid >> 2) & 3;
        const int k4 = tid & 3;

#pragma unroll 1
        for (int tb = 0; tb < tail_cnt; tb += 4) {
            const int tr_abs = tail_base + tb + tr4;
            const bool active = (tb + tr4 < tail_cnt);
            uint32_t acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;

#pragma unroll 1
            for (int p = 0; p < n_passes; ++p) {
                if (p > 0 || tb > 0) __syncthreads();
                load_chunk(p, false);
                __syncthreads();
                const int kt_base = p * kChunkK64;
                const int kt_rem = min(kChunkK64, k64 - kt_base);
                if (active) {
#pragma unroll 1
                    for (int kt = k_sub16; kt < kt_rem; kt += 16) {
                        const int kt_glob = kt_base + kt;
                        const uint4 wv =
                            wt_ptr[(size_t(kt_glob) * size_t(t_rows) + size_t(tr_abs)) * 4u + size_t(k4)];
                        const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                        gr_asym_dp_u8_u4(wv, xp0 + 0 * kChunkU32, acc0);
                        if constexpr (R >= 2) gr_asym_dp_u8_u4(wv, xp0 + 1 * kChunkU32, acc1);
                        if constexpr (R >= 4) {
                            gr_asym_dp_u8_u4(wv, xp0 + 2 * kChunkU32, acc2);
                            gr_asym_dp_u8_u4(wv, xp0 + 3 * kChunkU32, acc3);
                        }
                    }
                }
            }
            __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.su
            if constexpr (R == 1) {
                gr_asym_reduce4_u_smem(acc0, sm.su);
            } else {
                gr_asym_reduce4_u_pair_smem(acc0, acc1, sm.su);
                if constexpr (R >= 4) gr_asym_reduce4_u_pair_smem(acc2, acc3, sm.su);
            }
            if (k4 == 0) {
                const int tslot = tr4 * 16 + k_sub16;
                sm.sr_tail[0][tslot] = acc0;
                if constexpr (R >= 2) sm.sr_tail[1][tslot] = acc1;
                if constexpr (R >= 4) {
                    sm.sr_tail[2][tslot] = acc2;
                    sm.sr_tail[3][tslot] = acc3;
                }
            }
            __syncthreads();
            const int rem4 = min(4, tail_cnt - tb);
            if (tid < rem4) {
                const int ep_nout = ep.n_out;
                const int ep_u4 = ep.u4_rows;
                const int ep_nbs = ep.n_bias_segs;
                const int ep_rows = ep.rows;
                const int ep_rb = ep.row_base;
                const float ep_os = ep.out_scale;
                const float* ep_tsc = reinterpret_cast<const float*>(static_cast<size_t>(ep.w_tail_scales));
                const uint32_t* ep_tb = reinterpret_cast<const uint32_t*>(static_cast<size_t>(ep.w_tail_bias));
                const float* ep_xsc = reinterpret_cast<const float*>(static_cast<size_t>(ep.x_sc));
                const int32_t* ep_xsum = reinterpret_cast<const int32_t*>(static_cast<size_t>(ep.x_xsum));
                float* ep_y = reinterpret_cast<float*>(static_cast<size_t>(ep.y));
                const int tr_out = tail_base + tb + tid;
                const int out_col = ep_u4 + tr_out;
                const float tsc = ep_tsc[tr_out] * ep_os;
                uint32_t t_sum = ep_tb[tr_out];
                if (ep_nbs == 4) {
                    t_sum += ep_tb[size_t(t_rows) + size_t(tr_out)]
                           + ep_tb[2u * size_t(t_rows) + size_t(tr_out)]
                           + ep_tb[3u * size_t(t_rows) + size_t(tr_out)];
                }
#pragma unroll
                for (int ri = 0; ri < R; ++ri) {
                    const int r_act = ep_rb + ri;
                    if (r_act < ep_rows) {
                        uint32_t udot = 0u;
#pragma unroll
                        for (int s = 0; s < 16; ++s) udot += sm.sr_tail[ri][tid * 16 + s];
                        const int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(ep_xsum[r_act]) << 7));
                        ep_y[size_t(r_act) * size_t(ep_nout) + size_t(out_col)] = float(sdot) * (tsc * ep_xsc[r_act]);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Wave CDM-12B/12C: 2-Launch Full Fusion for Asymmetric Group-U4 GR (rows in {1, 2})
//   100% 1-cycle unsigned __dp4a + centered constant + offline bias subtraction.
//   Raw SMEM <= 2,344 B (ELF <= 3,072 B 4-Cluster cliff, 0 atomics, 0 __shfl_down_sync).
// ============================================================================

template <int G, class Scratch, class ProjDesc>
__device__ __forceinline__ void imma_gr_down_u4_asym_project_r2(const ProjDesc& s_proj,
                                                                Scratch& sm,
                                                                float* s_gsum,
                                                                const uint32_t* s_ep,
                                                                uint32_t q0_hi, uint32_t q1_hi,
                                                                float g0_hi, float g1_hi,
                                                                int tid) {
    static_assert(G == 64 || G == 128);
    constexpr int k128 = 64;              // 8192 / 128
    constexpr int k128_seg = 16;          // 2048 / 128
    constexpr int kHalf128 = 8;           // 1024 / 128
    constexpr int kHalfGroups = 1024 / G; // 16 (G=64) or 8 (G=128)
    constexpr int kGroupThreads = G / 4;  // 16 (G=64) or 32 (G=128)
    constexpr int kGroupShift = (G == 64) ? 4 : 5;
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    int ks = int(s_ep[2]);
    int sub_g = int(s_ep[3]);
    HERD_KEEP_REG_2(ks, sub_g);

    const int u4_rows = s_proj.u4_rows;
    const int u4_sub_groups = u4_rows >> 4;

    if (sub_g < u4_sub_groups) {
        const uint4* w_u4 = s_proj.w_u4;
        const void* w_meta = s_proj.w_meta;
        const int b64 = sub_g >> 2;
        const int sub = sub_g & 3;
        const int lane64 = tid & 63;
        const int r16 = lane64 >> 2;
        const int k4 = lane64 & 3;
        const int k_sub = tid >> 6;
        const int kt_beg = ks * k128_seg;

        const size_t w_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        const size_t m_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                            + size_t(kt_beg + k_sub) * 64u;
        const uint4* wp = w_u4 + w_base;
        size_t m_cur = m_base;

        float facc0 = 0.0f;
        float facc1 = 0.0f;

        auto accum_word_2 = [](uint32_t ww, const uint32_t* xp0, uint32_t& d0, uint32_t& d1) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            d0 = gr_asym_dp4a_u8(lo, xp0[0], d0);
            d1 = gr_asym_dp4a_u8(lo, xp0[256], d1);
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            d0 = gr_asym_dp4a_u8(hi, xp0[4], d0);
            d1 = gr_asym_dp4a_u8(hi, xp0[260], d1);
        };

        auto accum_tile = [&](uint4 wv, int kt) {
            const uint32_t* xp0 = sm.sx + kt * 32 + k4;
            if constexpr (G == 64) {
                const uint2 m2 = reinterpret_cast<const uint2*>(w_meta)[m_cur];
                float s0, z0;
                {
                    uint32_t d0 = 0u, d1 = 0u;
                    accum_word_2(wv.x, xp0 + 0, d0, d1);
                    accum_word_2(wv.y, xp0 + 8, d0, d1);
                    gr_asym_unpack_h2(m2.x, s0, z0);
                    const int g0 = kt * 2;
                    facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[0 * kHalfGroups + g0], facc0));
                    facc1 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[1 * kHalfGroups + g0], facc1));
                }
                asm volatile("" ::: "memory");
                {
                    uint32_t d0 = 0u, d1 = 0u;
                    accum_word_2(wv.z, xp0 + 16, d0, d1);
                    accum_word_2(wv.w, xp0 + 24, d0, d1);
                    gr_asym_unpack_h2(m2.y, s0, z0);
                    const int g1 = kt * 2 + 1;
                    facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[0 * kHalfGroups + g1], facc0));
                    facc1 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[1 * kHalfGroups + g1], facc1));
                }
            } else {
                const uint32_t mb = reinterpret_cast<const uint32_t*>(w_meta)[m_cur];
                uint32_t d0 = 0u, d1 = 0u;
                accum_word_2(wv.x, xp0 + 0,  d0, d1);
                accum_word_2(wv.y, xp0 + 8,  d0, d1);
                accum_word_2(wv.z, xp0 + 16, d0, d1);
                accum_word_2(wv.w, xp0 + 24, d0, d1);
                float s0, z0;
                gr_asym_unpack_h2(mb, s0, z0);
                const int g0 = kt;
                facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[0 * kHalfGroups + g0], facc0));
                facc1 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[1 * kHalfGroups + g0], facc1));
            }
        };

        // Pass 0 (K-half [0..1023], kt = 0..7); last step prefetches Pass 1 first tile!
        uint4 wv = wp[0];
#pragma unroll 1
        for (int kt = k_sub; kt < kHalf128; kt += 4) {
            wp += 1024u;
            const uint4 wv_nxt = wp[0];
            accum_tile(wv, kt);
            m_cur += 256u;
            wv = wv_nxt;
        }

        // Convergent swap: load Pass 1 sx and Pass 1 gsum from registers (0 DRAM round-trip).
        __syncthreads();
        sm.sx[tid] = q0_hi;
        sm.sx[256 + tid] = q1_hi;
        if ((tid & (kGroupThreads - 1)) == 0) {
            const int g_lo = tid >> kGroupShift;
            s_gsum[0 * kHalfGroups + g_lo] = g0_hi;
            s_gsum[1 * kHalfGroups + g_lo] = g1_hi;
        }
        __syncthreads();

        // Pass 1 (K-half [1024..2047], kt = 0..7 -> global kt_beg + 8 + kt)
#pragma unroll 1
        for (int kt = k_sub; kt < kHalf128; kt += 4) {
            uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 4 < kHalf128) {
                wp += 1024u;
                wv_nxt = wp[0];
            }
            accum_tile(wv, kt);
            m_cur += 256u;
            wv = wv_nxt;
        }

        __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.sf
        gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);
        if (k4 == 0) {
            const int rslot = k_sub * 16 + r16;
            sm.red.sr_f[0][rslot] = facc0;
            sm.red.sr_f[1][rslot] = facc1;
        }
        __syncthreads();
        if (tid < 16) {
            float* const partials = s_proj.partials;
            const int part_stride = s_proj.part_stride;
            int ep_ks = int(s_ep[2]);
            int ep_sub_g = int(s_ep[3]);
            HERD_KEEP_REG_2(ep_ks, ep_sub_g);
            const float xsc0 = __uint_as_float(s_ep[0]);
            const float xsc1 = __uint_as_float(s_ep[1]);
            const int col = ep_sub_g * 16 + tid;
            const float b_u4 = s_proj.w_u4_bias[size_t(ep_ks) * size_t(u4_rows) + size_t(col)];
            const float dot0 = sm.red.sr_f[0][tid] + sm.red.sr_f[0][16 + tid]
                             + sm.red.sr_f[0][32 + tid] + sm.red.sr_f[0][48 + tid];
            const float dot1 = sm.red.sr_f[1][tid] + sm.red.sr_f[1][16 + tid]
                             + sm.red.sr_f[1][32 + tid] + sm.red.sr_f[1][48 + tid];
            partials[(0u * 4u + size_t(ep_ks)) * size_t(part_stride) + size_t(col)] = (dot0 - b_u4) * xsc0;
            partials[(1u * 4u + size_t(ep_ks)) * size_t(part_stride) + size_t(col)] = (dot1 - b_u4) * xsc1;
        }
    } else {
        // CTA-uniform Branch B: Unsigned-Offset U8 Inject Tail (up to 4 rows)
        const uint4* w_tail = s_proj.w_tail;
        const float* w_tail_scales = s_proj.w_tail_scales;
        const int tail_rows = s_proj.tail_rows;
        const int kt64_beg = ks * 32;
        const int k_sub16 = tid >> 4;  // 0..15 (exact match for 16 tiles/pass!)
        const int tr = (tid >> 2) & 3; // 0..3
        const int k4 = tid & 3;

        uint32_t acc0 = 0u;
        uint32_t acc1 = 0u;
        if (tr < tail_rows) {
            const int kt_glob = kt64_beg + k_sub16;
            const uint4 wv = w_tail[(size_t(kt_glob) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
            const uint32_t* xp0 = sm.sx + k_sub16 * 16 + k4;
            gr_asym_dp_u8_u4(wv, xp0, acc0);
            gr_asym_dp_u8_u4(wv, xp0 + 256, acc1);
        }

        __syncthreads();
        sm.sx[tid] = q0_hi;
        sm.sx[256 + tid] = q1_hi;
        __syncthreads();

        if (tr < tail_rows) {
            const int kt_glob = kt64_beg + 16 + k_sub16;
            const uint4 wv = w_tail[(size_t(kt_glob) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
            const uint32_t* xp0 = sm.sx + k_sub16 * 16 + k4;
            gr_asym_dp_u8_u4(wv, xp0, acc0);
            gr_asym_dp_u8_u4(wv, xp0 + 256, acc1);
        }

        __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.su
        gr_asym_reduce4_u_pair_smem(acc0, acc1, sm.su);
        if (k4 == 0) {
            const int tslot = tr * 16 + k_sub16;
            sm.red.sr_tail[0][tslot] = acc0;
            sm.red.sr_tail[1][tslot] = acc1;
        }
        __syncthreads();
        if (tid < tail_rows) {
            float* const partials = s_proj.partials;
            const int part_stride = s_proj.part_stride;
            const int ep_ks = int(s_ep[2]);
            const float tsc = w_tail_scales[tid];
            const float xsc0 = __uint_as_float(s_ep[0]);
            const float xsc1 = __uint_as_float(s_ep[1]);
            const uint32_t t_sum = s_proj.w_tail_bias[size_t(ep_ks) * size_t(tail_rows) + size_t(tid)];
            uint32_t udot0 = 0u;
            uint32_t udot1 = 0u;
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                udot0 += sm.red.sr_tail[0][tid * 16 + s];
                udot1 += sm.red.sr_tail[1][tid * 16 + s];
            }
            const int32_t sdot0 = int32_t(udot0 - (t_sum << 7) - (s_ep[4] << 7));
            const int32_t sdot1 = int32_t(udot1 - (t_sum << 7) - (s_ep[5] << 7));
            const size_t col = size_t(u4_rows + tid);
            partials[(0u * 4u + size_t(ep_ks)) * size_t(part_stride) + col] = float(sdot0) * (tsc * xsc0);
            partials[(1u * 4u + size_t(ep_ks)) * size_t(part_stride) + col] = float(sdot1) * (tsc * xsc1);
        }
    }
}


template <int G, class Scratch, class ProjDesc>
__device__ __forceinline__ void imma_gr_down_u4_asym_project_r1(const ProjDesc& s_proj,
                                                                Scratch& sm,
                                                                const float* s_gsum,
                                                                const uint32_t* s_ep,
                                                                int tid) {
    static_assert(G == 64 || G == 128);
    constexpr int k128 = 64;
    constexpr int k128_seg = 16;
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    int ks = int(s_ep[1]);
    int sub_g = int(s_ep[2]);
    HERD_KEEP_REG_2(ks, sub_g);

    const int u4_rows = s_proj.u4_rows;
    const int u4_sub_groups = u4_rows >> 4;

    if (sub_g < u4_sub_groups) {
        const uint4* w_u4 = s_proj.w_u4;
        const void* w_meta = s_proj.w_meta;
        const int b64 = sub_g >> 2;
        const int sub = sub_g & 3;
        const int lane64 = tid & 63;
        const int r16 = lane64 >> 2;
        const int k4 = lane64 & 3;
        const int k_sub = tid >> 6;
        const int kt_beg = ks * k128_seg;

        const size_t w_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + k_sub) * 256u;
        const size_t m_base = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                            + size_t(kt_beg + k_sub) * 64u;
        const uint4* wp = w_u4 + w_base;
        size_t m_cur = m_base;

        float facc0 = 0.0f;
        uint4 wv = wp[0];
#pragma unroll 1
        for (int kt = k_sub; kt < k128_seg; kt += 4) {
            uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 4 < k128_seg) {
                wp += 1024u;
                wv_nxt = wp[0];
            }
            const uint32_t* xp0 = sm.sx + kt * 32 + k4;
            if constexpr (G == 64) {
                const uint2 m2 = reinterpret_cast<const uint2*>(w_meta)[m_cur];
                float s0, z0;
                const uint32_t d0 = gr_asym_dp_u4_pair_u8(wv.x, wv.y, xp0);
                gr_asym_unpack_h2(m2.x, s0, z0);
                facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[kt * 2], facc0));
                const uint32_t d1 = gr_asym_dp_u4_pair_u8(wv.z, wv.w, xp0 + 16);
                gr_asym_unpack_h2(m2.y, s0, z0);
                facc0 = fmaf(s0, float(int32_t(d1) - kCenter), fmaf(z0, s_gsum[kt * 2 + 1], facc0));
            } else {
                const uint32_t mb = reinterpret_cast<const uint32_t*>(w_meta)[m_cur];
                const uint32_t d0 = gr_asym_dp_u4_pair_u8(wv.x, wv.y, xp0)
                                  + gr_asym_dp_u4_pair_u8(wv.z, wv.w, xp0 + 16);
                float s0, z0;
                gr_asym_unpack_h2(mb, s0, z0);
                facc0 = fmaf(s0, float(int32_t(d0) - kCenter), fmaf(z0, s_gsum[kt], facc0));
            }
            m_cur += 256u;
            wv = wv_nxt;
        }

        __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.sf
        gr_asym_reduce4_f_smem(facc0, sm.sf);
        if (k4 == 0) {
            sm.red.sr_f[k_sub * 16 + r16] = facc0;
        }
        __syncthreads();
        if (tid < 16) {
            float* const partials = s_proj.partials;
            const int part_stride = s_proj.part_stride;
            const int ep_ks = int(s_ep[1]);
            const int ep_sub_g = int(s_ep[2]);
            const float xsc0 = __uint_as_float(s_ep[0]);
            const int col = ep_sub_g * 16 + tid;
            const float b_u4 = s_proj.w_u4_bias[size_t(ep_ks) * size_t(u4_rows) + size_t(col)];
            const float dot0 = sm.red.sr_f[tid] + sm.red.sr_f[16 + tid]
                             + sm.red.sr_f[32 + tid] + sm.red.sr_f[48 + tid];
            partials[size_t(ep_ks) * size_t(part_stride) + size_t(col)] = (dot0 - b_u4) * xsc0;
        }
    } else {
        const uint4* w_tail = s_proj.w_tail;
        const float* w_tail_scales = s_proj.w_tail_scales;
        const int tail_rows = s_proj.tail_rows;
        const int kt64_beg = ks * 32;
        const int k_sub16 = tid >> 4;
        const int tr = (tid >> 2) & 3;
        const int k4 = tid & 3;

        uint32_t acc0 = 0u;
        if (tr < tail_rows) {
#pragma unroll 1
            for (int kt = k_sub16; kt < 32; kt += 16) {
                const int kt_glob = kt64_beg + kt;
                const uint4 wv = w_tail[(size_t(kt_glob) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                gr_asym_dp_u8_u4(wv, xp0, acc0);
            }
        }

        __syncthreads(); // WAR barrier: retire sm.sx before reusing sm.su
        gr_asym_reduce4_u_smem(acc0, sm.su);
        if (k4 == 0) {
            sm.red.sr_tail[tr * 16 + k_sub16] = acc0;
        }
        __syncthreads();
        if (tid < tail_rows) {
            float* const partials = s_proj.partials;
            const int part_stride = s_proj.part_stride;
            const int ep_ks = int(s_ep[1]);
            const float tsc = w_tail_scales[tid];
            const float xsc0 = __uint_as_float(s_ep[0]);
            const uint32_t t_sum = s_proj.w_tail_bias[size_t(ep_ks) * size_t(tail_rows) + size_t(tid)];
            uint32_t udot0 = 0u;
#pragma unroll
            for (int s = 0; s < 16; ++s) udot0 += sm.red.sr_tail[tid * 16 + s];
            const int32_t sdot0 = int32_t(udot0 - (t_sum << 7) - (s_ep[3] << 7));
            partials[size_t(ep_ks) * size_t(part_stride) + size_t(u4_rows + tid)] = float(sdot0) * (tsc * xsc0);
        }
    }
}


// ============================================================================

template <int G, int R>
void launch_gr_up_kernel(const uint32_t* lo_u32, const float* lo_sc, const float* lo_gsum,
                         const uint4* wu_u4, const void* wu_meta, const float* wu_bias,
                         const float* gr_xn, float* out_mixed, float* r_io,
                         const float* upd_ao, const float* upd_inj, int hc_lr, int rows,
                         bool update_r, cudaStream_t s) noexcept {
    if (update_r) {
        imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, true><<<128u, 256, 0, s>>>(
            lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
            r_io, upd_ao, upd_inj, hc_lr, rows);
    } else {
        imma_gr_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, false><<<128u, 256, 0, s>>>(
            lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
            r_io, nullptr, nullptr, hc_lr, rows);
    }
}

template <int G, int R>
void launch_gr_finish_up_128cta_kernel(const float* partials, float down_out_scale, int part_stride,
                                       float* gr_lo, float* out_inj, bool fused_inj,
                                       const uint4* wu_u4, const void* wu_meta, const float* wu_bias,
                                       const float* gr_xn, float* out_mixed, float* r_io,
                                       const float* upd_ao, const float* upd_inj,
                                       float up_out_scale, int hc_lr, int rows,
                                       bool update_r, cudaStream_t s) noexcept {
    if (update_r) {
        imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, true><<<128u, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
            up_out_scale, hc_lr, rows);
    } else {
        imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel<G, R, false><<<128u, 256, 0, s>>>(
            partials, down_out_scale, part_stride, gr_lo, out_inj, fused_inj,
            wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, nullptr, nullptr, nullptr,
            up_out_scale, hc_lr, rows);
    }
}


template <int G, int R, bool RM>
void launch_dense_gemm_kernel(const uint4* w_u4, const void* w_meta,
                              const uint4* w_tail, const float* w_tail_sc,
                              const float* w_u4_bias, const uint32_t* w_tail_bias,
                              const uint32_t* x_u32, const float* x_sc,
                              const float* x_gsum, const int32_t* x_xsum,
                              float* y_chunk, int n_in, int n_out, int u4_rows, int tail_rows,
                              int n_bias_segs, int cr, float eff_scale, unsigned grid_x, cudaStream_t s) noexcept {
    const dim3 grid(grid_x, unsigned((cr + R - 1) / R), 1u);
    imma_u4_asym_dense_rN_prequant_kernel<G, R, RM><<<grid, 256, 0, s>>>(
        w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
        x_u32, x_sc, x_gsum, x_xsum, y_chunk,
        n_in, n_out, u4_rows, tail_rows, n_bias_segs, cr, eff_scale);
}

template <int G_DOWN, int G_UP>
bool dispatch_gr_fused_g(const ImmaGrAsymDesc& w_down, const ImmaGrAsymDesc& w_up,
                         float* r_io, const float* block_out, const float* prev_inj,
                         const float* w_norm, float* gr_xn, float* gr_lo,
                         float* out_inj, float* out_mixed,
                         int hc_lr, int rows, float eps,
                         bool write_prev, bool fused_inj,
                         const ImmaGrFusedMoeCombine* moe_combine,
                         void* work_scratch, size_t work_bytes, cudaStream_t s,
                         bool skip_prep = false) noexcept {
    constexpr int kSegGroups = 2048 / G_DOWN;
    constexpr int kUpGroups = 256 / G_UP;

    const bool do_moe = (moe_combine != nullptr);
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const int part_stride = (n_act + 15) & ~15;

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(part_stride) * sizeof(float));

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const void* wd_meta = wdb + w_down.meta_off;
    const auto* wd_tail = (w_down.tail_rows > 0) ? reinterpret_cast<const uint4*>(wdb + w_down.tail_off) : nullptr;
    const auto* wd_tail_sc =
        (w_down.tail_rows > 0) ? reinterpret_cast<const float*>(wdb + w_down.tail_scales_off) : nullptr;
    const auto* wd_u4_bias = reinterpret_cast<const float*>(wdb + w_down.u4_bias_off);
    const auto* wd_tail_bias =
        (w_down.tail_rows > 0) ? reinterpret_cast<const uint32_t*>(wdb + w_down.tail_bias_off) : nullptr;

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const void* wu_meta = wub + w_up.meta_off;
    const auto* wu_bias = reinterpret_cast<const float*>(wub + w_up.u4_bias_off);

    const dim3 down_grid(unsigned((n_act + 15) / 16), 4u, 1u);
    // rows==2 dedicated grid: main U4 sub-groups only (((n_act/64)*4) x 4 = 64
    // CTAs at n_act=260, single wave at the <=48 VGPR budget); the 4 U8 tail
    // CTAs piggyback inside the R==2 kernel (sub_g 0..3), removing the wave.
    const dim3 down_grid_r2(unsigned((n_act / 64) * 4), 4u, 1u);

    // Stage 1 scratch (seg_u32 + seg_sc + seg_gsum + seg_xsum), reused by Stage 2 (lo_u32 + lo_sc + lo_gsum)
    const size_t seg_u32_b = imma_align16(4u * size_t(rows) * 512u * sizeof(uint32_t));
    const size_t seg_sc_b = imma_align16(4u * size_t(rows) * sizeof(float));
    const size_t seg_gsum_b = imma_align16(4u * size_t(rows) * size_t(kSegGroups) * sizeof(float));
    const size_t seg_xsum_b = imma_align16(4u * size_t(rows) * sizeof(int32_t));
    const size_t stage1_b = seg_u32_b + seg_sc_b + seg_gsum_b + seg_xsum_b;

    const size_t lo_u32_b = imma_align16(size_t(rows) * 64u * sizeof(uint32_t));
    const size_t lo_sc_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t lo_gsum_b = imma_align16(size_t(rows) * size_t(kUpGroups) * sizeof(float));
    const size_t stage2_b = lo_u32_b + lo_sc_b + lo_gsum_b;

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R19-B2a1: 128-CTA Wave32 single-pass finish+up is unconditional for rows in [2..16] on HIP.
    const bool use_fused_up_128cta = (rows >= 2);
#else
    constexpr bool use_fused_up_128cta = false;
#endif
    const size_t need_b = part_b + (use_fused_up_128cta ? stage1_b : std::max(stage1_b, stage2_b));
    if (need_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    uint8_t* stage_ptr = sb + part_b;

    auto* seg_u32 = reinterpret_cast<uint32_t*>(stage_ptr);
    auto* seg_sc = reinterpret_cast<float*>(stage_ptr + seg_u32_b);
    auto* seg_gsum = reinterpret_cast<float*>(stage_ptr + seg_u32_b + seg_sc_b);
    auto* seg_xsum = reinterpret_cast<int32_t*>(stage_ptr + seg_u32_b + seg_sc_b + seg_gsum_b);

    // Launch 1: Prep (in-place r_io MoE combine / prev-inject + RMSNorm + unsigned-offset grouped quant)
    // Wave R15-A: When skip_prep==true, upstream fused AR+GR-Prep already updated r_io, wrote
    // gr_xn, and populated stage_ptr (seg_u32/seg_sc/seg_gsum/seg_xsum), so skip Launch 1.
    const dim3 prep_grid(4u, unsigned(rows));
    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    constexpr bool update_r = false;
    if (!skip_prep) {
        if (do_moe) {
            imma_gr_prep_norm_quant_s8_kernel<G_DOWN, true, false, true><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                moe_combine->inject, w_norm, gr_xn, nullptr,
                seg_u32, seg_sc, seg_gsum, seg_xsum, moe_combine->n_used, rows, eps);
        } else if (write_prev) {
            imma_gr_prep_norm_quant_s8_kernel<G_DOWN, false, true, true><<<prep_grid, 256, 0, s>>>(
                r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                prev_inj, w_norm, gr_xn, nullptr,
                seg_u32, seg_sc, seg_gsum, seg_xsum, 0, rows, eps);
        } else {
            imma_gr_prep_norm_quant_s8_kernel<G_DOWN, false, false, false><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, w_norm, gr_xn, nullptr,
                seg_u32, seg_sc, seg_gsum, seg_xsum, 0, rows, eps);
        }
    }

    // Launch 2: Asymmetric Group-U4 Down + U8 Inject Tail (1-cycle unsigned __dp4a)
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (rows >= 9) {
        const dim3 down_grid_z2(down_grid.x, down_grid.y, 2u);
        imma_gr_down_u4_asym_rN_kernel<G_DOWN, 8><<<down_grid_z2, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else
#endif
    if (rows >= 5) {
        imma_gr_down_u4_asym_rN_kernel<G_DOWN, 8><<<down_grid, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else if (rows >= 3) {
        imma_gr_down_u4_asym_rN_kernel<G_DOWN, 4><<<down_grid, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else if (rows == 2) {
        imma_gr_down_u4_asym_rN_kernel<G_DOWN, 2><<<down_grid_r2, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    } else {
        imma_gr_down_u4_asym_rN_kernel<G_DOWN, 1><<<down_grid, 256, 0, s>>>(
            wd_u4, wd_meta, wd_tail, wd_tail_sc, wd_u4_bias, wd_tail_bias,
            seg_u32, seg_sc, seg_gsum, seg_xsum,
            partials, w_down.n_in, w_down.u4_rows, w_down.tail_rows, part_stride, rows);
    }

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Wave R13-C + R19-B2a1: 128-CTA single-pass w_up with inline finish+lo_quant (HIP rows in [2..16]).
    if (use_fused_up_128cta) {
        if (rows >= 9) {
            launch_gr_finish_up_128cta_kernel<G_UP, 16>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        } else if (rows >= 5) {
            launch_gr_finish_up_128cta_kernel<G_UP, 8>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        } else if (rows >= 3) {
            launch_gr_finish_up_128cta_kernel<G_UP, 4>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        } else {
            launch_gr_finish_up_128cta_kernel<G_UP, 2>(
                partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
                wu_u4, wu_meta, wu_bias, gr_xn, out_mixed, r_io, upd_ao, upd_inj,
                w_up.out_scale, hc_lr, rows, update_r, s);
        }
        return true;
    }
#endif

    // Launch 3: Finish 4-stream reduction + SiLU + unsigned-offset Lo-Quant (reuses stage_ptr safely)
    auto* lo_u32 = reinterpret_cast<uint32_t*>(stage_ptr);
    auto* lo_sc = reinterpret_cast<float*>(stage_ptr + lo_u32_b);
    auto* lo_gsum = reinterpret_cast<float*>(stage_ptr + lo_u32_b + lo_sc_b);
    imma_gr_finish_lo_quant_s8_kernel<G_UP><<<unsigned(rows), 256, 0, s>>>(
        partials, w_down.out_scale, part_stride, gr_lo, out_inj, fused_inj,
        lo_u32, lo_sc, lo_gsum, w_up.out_scale, hc_lr);

    // Launch 4: 128-CTA Asymmetric Group-U4 Up + Gate + Mean + optional deferred r_io update
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (rows >= 9) {
        launch_gr_up_kernel<G_UP, 16>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
                                   r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    } else
#endif
    if (rows >= 5) {
        launch_gr_up_kernel<G_UP, 8>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
                                  r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    } else if (rows >= 3) {
        launch_gr_up_kernel<G_UP, 4>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
                                  r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    } else if (rows == 2) {
        launch_gr_up_kernel<G_UP, 2>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
                                  r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    } else {
        launch_gr_up_kernel<G_UP, 1>(lo_u32, lo_sc, lo_gsum, wu_u4, wu_meta, wu_bias, gr_xn, out_mixed,
                                  r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    }

    return true;
}

template <int G>
bool dispatch_dense_g(const ImmaGrAsymDesc& w, const float* x, float* y, int rows,
                      void* work_scratch, size_t work_bytes, cudaStream_t s,
