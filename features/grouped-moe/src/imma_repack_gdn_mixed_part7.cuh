template <bool SHGATE_BF16, int R, bool R4_FAST_OPT = false, bool R4_SN64 = false>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_fast_rN_kernel(const uint4* __restrict__ w64,
                                     const float* __restrict__ w_scales,
                                     const uint32_t* __restrict__ w_sums,
                                     const void* __restrict__ w_shgate,
                                     const float* __restrict__ xn_f32,
                                     uint32_t* __restrict__ xn_u32_out,
                                     float* __restrict__ xn_sc_out,
                                     uint32_t* __restrict__ xn_su_out,
                                     float* __restrict__ rl_out,
                                     float* __restrict__ sg_out,
                                     float router_scale, int n_expert, int rows,
                                     int32_t* __restrict__ d_ids_out = nullptr,
                                     float* __restrict__ d_wts_out = nullptr,
                                     int parity_rank = -1,
                                     uint32_t* __restrict__ d_done_cnt = nullptr) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    if (xn_u32_out) xn_u32_out += size_t(row_base) * 512u;
    if (xn_sc_out) xn_sc_out += row_base;
    if (xn_su_out) xn_su_out += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    if (d_ids_out) d_ids_out += size_t(row_base) * 8u;
    if (d_wts_out) d_wts_out += size_t(row_base) * 8u;
    rows = rem;

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Wave R17-F: Keep static LDS <= 16,384 B (4 CTA/CU on gfx1030) for R==8 by aliasing
    // phase-disjoint metadata (sf in Phase 0, p3.{sr,xsc,xsu} in Phase 3, is_last in Phase 4)
    // inside `sm` union, with zero swap barriers in Phase 2 (1-pass 16,384 B)!
    __shared__ union {
        uint32_t sx[R * 512];
        float sf[8];
        struct {
            uint32_t sx_pad[(R < 8) ? (R * 512) : 1];
            float wmax[8];
            uint32_t wsum[8];
        } r24;
        struct {
            unsigned int sr[R * 64];
            float xsc[8];
            uint32_t xsu[8];
        } p3;
        struct {
            uint32_t s_u[256];     // 1,024 B: bit-exact sortable keys
            int32_t  s_top_id[8];  //    32 B
            float    s_top_val[8]; //    32 B
            float    s_e[8];       //    32 B
            int32_t  s_to;         //     4 B: BAR32 timeout flag
            uint32_t s_ep;         //     4 B: monotonic device epoch
        } m_t8;
        uint32_t is_last;
    } sm;
    static_assert(sizeof(sm) <= 16384u, "router_shgate_fast_rN static LDS must stay <= 16,384 B (4 CTA/CU)");
    float* const s_wmax = sm.r24.wmax;
    uint32_t* const s_wsum = sm.r24.wsum;

    // Phase 0: Distributed 1-row 256T sh_gate on CTAs [0..rows-1] (0-ULP bit-identical, 1 barrier, 0 CTA0 straggler).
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
        const float tot = imma_block_sum_f_256_shfl(acc, sm.sf);
        if (tid == 0) sg_out[blk] = tot;
        // WAR barrier: retire all sm.sf[0..7] reads before Phase 1 overwrites union-aliased sm.sx.
        __syncthreads();
    }

    // Phase 1: Sub-CTA Parallel 1-Pass Quantization of all R rows into sm.sx[0..R*512-1].
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    if constexpr (R == 2) {
        const int q_row = tid >> 7;  // 0..1 (128 threads / 4 warps per row)
        const int q_lt  = tid & 127; // 0..127
        float4 v0{}, v1{}, v2{}, v3{};
        float am = 0.0f;
        if (q_row < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(q_row) * 2048u);
            v0 = x4[q_lt];
            v1 = x4[128 + q_lt];
            v2 = x4[256 + q_lt];
            v3 = x4[384 + q_lt];
            am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        if (lane == 0) s_wmax[warp] = am;
        __syncthreads(); // Quant Barrier #1: warp maxima ready for both rows.

        const int wb = q_row * 4;
        const float row_amax = fmaxf(fmaxf(s_wmax[wb + 0], s_wmax[wb + 1]),
                                     fmaxf(s_wmax[wb + 2], s_wmax[wb + 3]));
        uint32_t lsum = 0u;
        const int sx_base = q_row * 512 + q_lt;
        if (q_row < rows && row_amax > 0.0f) {
            const float inv = 127.0f / row_amax;
            sm.sx[sx_base +   0] = pack4_u8_from_f4(v0, inv, lsum);
            sm.sx[sx_base + 128] = pack4_u8_from_f4(v1, inv, lsum);
            sm.sx[sx_base + 256] = pack4_u8_from_f4(v2, inv, lsum);
            sm.sx[sx_base + 384] = pack4_u8_from_f4(v3, inv, lsum);
        } else {
            sm.sx[sx_base +   0] = 0x80808080u;
            sm.sx[sx_base + 128] = 0x80808080u;
            sm.sx[sx_base + 256] = 0x80808080u;
            sm.sx[sx_base + 384] = 0x80808080u;
            lsum = (q_row < rows) ? (16u * 128u) : 0u;
        }
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
        if (lane == 0) s_wsum[warp] = lsum;
        __syncthreads(); // Quant Barrier #2: warp sums & full sm.sx[0..1023] ready!

        const float amax0 = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float amax1 = fmaxf(fmaxf(s_wmax[4], s_wmax[5]), fmaxf(s_wmax[6], s_wmax[7]));
        xsc0 = (0 < rows && amax0 > 0.0f) ? (amax0 * (1.0f / 127.0f)) : 0.0f;
        xsc1 = (1 < rows && amax1 > 0.0f) ? (amax1 * (1.0f / 127.0f)) : 0.0f;
        xsu0 = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        xsu1 = (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);
    } else if constexpr (R == 4) {
        const int q_row = tid >> 6; // 0..3 (64 threads / 2 warps per row)
        const int q_lt  = tid & 63; // 0..63
        float am = 0.0f;
        if (q_row < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(q_row) * 2048u);
#pragma unroll 1
            for (int c = 0; c < 8; ++c) {
                const float4 v = x4[c * 64 + q_lt];
                am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        if (lane == 0) s_wmax[warp] = am;
        __syncthreads(); // Quant Barrier #1: warp maxima ready for all 4 rows.

        const float row_amax = fmaxf(s_wmax[q_row * 2], s_wmax[q_row * 2 + 1]);
        uint32_t lsum = 0u;
        const int sx_base = q_row * 512 + q_lt;
        if (q_row < rows && row_amax > 0.0f) {
            const float inv = 127.0f / row_amax;
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(q_row) * 2048u);
#pragma unroll 1
            for (int c = 0; c < 8; ++c) {
                sm.sx[sx_base + c * 64] = pack4_u8_from_f4(x4[c * 64 + q_lt], inv, lsum);
            }
        } else {
#pragma unroll 1
            for (int c = 0; c < 8; ++c) {
                sm.sx[sx_base + c * 64] = 0x80808080u;
            }
            lsum = (q_row < rows) ? (32u * 128u) : 0u;
        }
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
        if (lane == 0) s_wsum[warp] = lsum;
        __syncthreads(); // Quant Barrier #2: warp sums & full sm.sx[0..2047] ready!

        const float amax0 = fmaxf(s_wmax[0], s_wmax[1]);
        const float amax1 = fmaxf(s_wmax[2], s_wmax[3]);
        const float amax2 = fmaxf(s_wmax[4], s_wmax[5]);
        const float amax3 = fmaxf(s_wmax[6], s_wmax[7]);
        xsc0 = (0 < rows && amax0 > 0.0f) ? (amax0 * (1.0f / 127.0f)) : 0.0f;
        xsc1 = (1 < rows && amax1 > 0.0f) ? (amax1 * (1.0f / 127.0f)) : 0.0f;
        xsc2 = (2 < rows && amax2 > 0.0f) ? (amax2 * (1.0f / 127.0f)) : 0.0f;
        xsc3 = (3 < rows && amax3 > 0.0f) ? (amax3 * (1.0f / 127.0f)) : 0.0f;
        xsu0 = s_wsum[0] + s_wsum[1];
        xsu1 = s_wsum[2] + s_wsum[3];
        xsu2 = s_wsum[4] + s_wsum[5];
        xsu3 = s_wsum[6] + s_wsum[7];
    } else if constexpr (R == 8) {
        // Wave R11-B + Wave R17-F (R == 8): 8x32T per-Wave32 1-barrier quantization.
        // Keep per-warp xsc/xsu in registers (xsc0/xsu0) across 1-pass Phase 2 so sm stays
        // strictly 16,384 B (4 CTA/CU on gfx1030), then publish to union-aliased sm.p3.{xsc,xsu} in Phase 3!
        const int q_row = warp; // 0..7 (32 threads / 1 Wave32 per row)
        float am = 0.0f;
        if (q_row < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(q_row) * 2048u);
#pragma unroll 1
            for (int c = 0; c < 16; ++c) {
                const float4 v = x4[c * 32 + lane];
                am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));

        uint32_t lsum = 0u;
        const int sx_base = q_row * 512 + lane;
        if (q_row < rows && am > 0.0f) {
            const float inv = 127.0f / am;
            const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(q_row) * 2048u);
#pragma unroll 1
            for (int c = 0; c < 16; ++c) {
                sm.sx[sx_base + c * 32] = pack4_u8_from_f4(x4[c * 32 + lane], inv, lsum);
            }
        } else {
#pragma unroll 1
            for (int c = 0; c < 16; ++c) {
                sm.sx[sx_base + c * 32] = 0x80808080u;
            }
            lsum = (q_row < rows) ? (64u * 128u) : 0u;
        }
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
        xsc0 = (q_row < rows && am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        xsu0 = lsum;
        __syncthreads(); // Strictly 1 Quant Barrier: full sm.sx[0..4095] ready!
    }

    // Phase 1D: Distributed CompactX writeback on CTAs [rows..2*rows-1] (disjoint from sh_gate CTAs [0..rows-1]!),
    // with automatic blk==0 fallback if a tiny grid has fewer than 2*rows CTAs.
    if (xn_u32_out) {
        const int n_blks = (R4_SN64 && R == 4) ? int(gridDim.x) : ((n_expert + 7) >> 3);
        if (n_blks >= 2 * rows) {
            if (blk >= rows && blk < 2 * rows) {
                const int ri = blk - rows;
                const int sx_off = ri * 512;
                uint32_t* dst = xn_u32_out + size_t(ri) * 512u;
                dst[tid] = sm.sx[sx_off + tid];
                dst[256 + tid] = sm.sx[sx_off + 256 + tid];
                if constexpr (R == 8) {
                    if (warp == ri && lane == 0) {
                        xn_sc_out[ri] = xsc0;
                        xn_su_out[ri] = xsu0;
                    }
                } else if (tid == 0) {
                    xn_sc_out[ri] = (ri == 0) ? xsc0 : ((ri == 1) ? xsc1 : ((ri == 2) ? xsc2 : xsc3));
                    xn_su_out[ri] = (ri == 0) ? xsu0 : ((ri == 1) ? xsu1 : ((ri == 2) ? xsu2 : xsu3));
                }
            }
        } else if (blk == 0) {
            for (int ri = 0; ri < rows; ++ri) {
                const int sx_off = ri * 512;
                uint32_t* dst = xn_u32_out + size_t(ri) * 512u;
                dst[tid] = sm.sx[sx_off + tid];
                dst[256 + tid] = sm.sx[sx_off + 256 + tid];
            }
            if constexpr (R == 8) {
                if (warp < rows && lane == 0) {
                    xn_sc_out[warp] = xsc0;
                    xn_su_out[warp] = xsu0;
                }
            } else if (tid == 0) {
                xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0;
                if (1 < rows) { xn_sc_out[1] = xsc1; xn_su_out[1] = xsu1; }
                if constexpr (R == 4) {
                    if (2 < rows) { xn_sc_out[2] = xsc2; xn_su_out[2] = xsu2; }
                    if (3 < rows) { xn_sc_out[3] = xsc3; xn_su_out[3] = xsu3; }
                }
            }
        }
    }

    // Phase 2: 1-Pass SK8 K-loop (0 swap barriers! Full 2048-dim activation already resident in sm.sx).
    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    if constexpr (R == 4 && R4_SN64) {
        const int orig_blk = blk >> 1;
        const int sub4 = blk & 1;
        const int b64_s = orig_blk >> 3;
        const int sub16_s = (orig_blk >> 1) & 3;
        const int sub8_s = orig_blk & 1;
        const int lane32_s = sub4 * 16 + (tid & 15);
        const int k_sub_s = tid >> 4; // 0..15
        const uint4* wp_s = w64 + ((size_t(b64_s) * 32u * 4u + size_t(sub16_s)) * 64u + size_t(sub8_s) * 32u + size_t(lane32_s));
        const uint4 wv0 = wp_s[size_t(k_sub_s) * 256u];
        const uint4 wv1 = wp_s[size_t(k_sub_s + 16) * 256u];
        const int ko0 = k_sub_s * 16 + k4;
        const int ko1 = (k_sub_s + 16) * 16 + k4;
        acc0 = __dp4a(wv0.x, sm.sx[ko0 +  0], acc0); acc0 = __dp4a(wv0.y, sm.sx[ko0 +  4], acc0);
        acc0 = __dp4a(wv0.z, sm.sx[ko0 +  8], acc0); acc0 = __dp4a(wv0.w, sm.sx[ko0 + 12], acc0);
        acc1 = __dp4a(wv0.x, sm.sx[512 + ko0 +  0], acc1); acc1 = __dp4a(wv0.y, sm.sx[512 + ko0 +  4], acc1);
        acc1 = __dp4a(wv0.z, sm.sx[512 + ko0 +  8], acc1); acc1 = __dp4a(wv0.w, sm.sx[512 + ko0 + 12], acc1);
        acc2 = __dp4a(wv0.x, sm.sx[1024 + ko0 +  0], acc2); acc2 = __dp4a(wv0.y, sm.sx[1024 + ko0 +  4], acc2);
        acc2 = __dp4a(wv0.z, sm.sx[1024 + ko0 +  8], acc2); acc2 = __dp4a(wv0.w, sm.sx[1024 + ko0 + 12], acc2);
        acc3 = __dp4a(wv0.x, sm.sx[1536 + ko0 +  0], acc3); acc3 = __dp4a(wv0.y, sm.sx[1536 + ko0 +  4], acc3);
        acc3 = __dp4a(wv0.z, sm.sx[1536 + ko0 +  8], acc3); acc3 = __dp4a(wv0.w, sm.sx[1536 + ko0 + 12], acc3);

        acc0 = __dp4a(wv1.x, sm.sx[ko1 +  0], acc0); acc0 = __dp4a(wv1.y, sm.sx[ko1 +  4], acc0);
        acc0 = __dp4a(wv1.z, sm.sx[ko1 +  8], acc0); acc0 = __dp4a(wv1.w, sm.sx[ko1 + 12], acc0);
        acc1 = __dp4a(wv1.x, sm.sx[512 + ko1 +  0], acc1); acc1 = __dp4a(wv1.y, sm.sx[512 + ko1 +  4], acc1);
        acc1 = __dp4a(wv1.z, sm.sx[512 + ko1 +  8], acc1); acc1 = __dp4a(wv1.w, sm.sx[512 + ko1 + 12], acc1);
        acc2 = __dp4a(wv1.x, sm.sx[1024 + ko1 +  0], acc2); acc2 = __dp4a(wv1.y, sm.sx[1024 + ko1 +  4], acc2);
        acc2 = __dp4a(wv1.z, sm.sx[1024 + ko1 +  8], acc2); acc2 = __dp4a(wv1.w, sm.sx[1024 + ko1 + 12], acc2);
        acc3 = __dp4a(wv1.x, sm.sx[1536 + ko1 +  0], acc3); acc3 = __dp4a(wv1.y, sm.sx[1536 + ko1 +  4], acc3);
        acc3 = __dp4a(wv1.z, sm.sx[1536 + ko1 +  8], acc3); acc3 = __dp4a(wv1.w, sm.sx[1536 + ko1 + 12], acc3);
    } else if constexpr (R == 4 && R4_FAST_OPT) {
#pragma unroll 1
        for (int pair = 0; pair < 2; ++pair) {
            const int it0 = pair * 2;
            const uint4 wv0 = wp[size_t(k_sub + (it0 + 0) * 8) * 256u];
            const uint4 wv1 = wp[size_t(k_sub + (it0 + 1) * 8) * 256u];
            const uint4 wvs[2] = {wv0, wv1};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint4 wv = wvs[j];
                const int ko = (k_sub + (it0 + j) * 8) * 16 + k4;
                acc0 = __dp4a(wv.x, sm.sx[ko +  0], acc0); acc0 = __dp4a(wv.y, sm.sx[ko +  4], acc0);
                acc0 = __dp4a(wv.z, sm.sx[ko +  8], acc0); acc0 = __dp4a(wv.w, sm.sx[ko + 12], acc0);
                acc1 = __dp4a(wv.x, sm.sx[512 + ko +  0], acc1); acc1 = __dp4a(wv.y, sm.sx[512 + ko +  4], acc1);
                acc1 = __dp4a(wv.z, sm.sx[512 + ko +  8], acc1); acc1 = __dp4a(wv.w, sm.sx[512 + ko + 12], acc1);
                acc2 = __dp4a(wv.x, sm.sx[1024 + ko +  0], acc2); acc2 = __dp4a(wv.y, sm.sx[1024 + ko +  4], acc2);
                acc2 = __dp4a(wv.z, sm.sx[1024 + ko +  8], acc2); acc2 = __dp4a(wv.w, sm.sx[1024 + ko + 12], acc2);
                acc3 = __dp4a(wv.x, sm.sx[1536 + ko +  0], acc3); acc3 = __dp4a(wv.y, sm.sx[1536 + ko +  4], acc3);
                acc3 = __dp4a(wv.z, sm.sx[1536 + ko +  8], acc3); acc3 = __dp4a(wv.w, sm.sx[1536 + ko + 12], acc3);
            }
        }
    } else {
    uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32)
            ? wp[size_t(kt + 8) * 256u]
            : make_uint4(0u, 0u, 0u, 0u);
        const int ko = kt * 16 + k4;
        acc0 = __dp4a(wv.x, sm.sx[ko +  0], acc0); acc0 = __dp4a(wv.y, sm.sx[ko +  4], acc0);
        acc0 = __dp4a(wv.z, sm.sx[ko +  8], acc0); acc0 = __dp4a(wv.w, sm.sx[ko + 12], acc0);

        acc1 = __dp4a(wv.x, sm.sx[512 + ko +  0], acc1); acc1 = __dp4a(wv.y, sm.sx[512 + ko +  4], acc1);
        acc1 = __dp4a(wv.z, sm.sx[512 + ko +  8], acc1); acc1 = __dp4a(wv.w, sm.sx[512 + ko + 12], acc1);

        if constexpr (R >= 4) {
            acc2 = __dp4a(wv.x, sm.sx[1024 + ko +  0], acc2); acc2 = __dp4a(wv.y, sm.sx[1024 + ko +  4], acc2);
            acc2 = __dp4a(wv.z, sm.sx[1024 + ko +  8], acc2); acc2 = __dp4a(wv.w, sm.sx[1024 + ko + 12], acc2);

            acc3 = __dp4a(wv.x, sm.sx[1536 + ko +  0], acc3); acc3 = __dp4a(wv.y, sm.sx[1536 + ko +  4], acc3);
            acc3 = __dp4a(wv.z, sm.sx[1536 + ko +  8], acc3); acc3 = __dp4a(wv.w, sm.sx[1536 + ko + 12], acc3);
        }
        if constexpr (R == 8) {
            acc4 = __dp4a(wv.x, sm.sx[2048 + ko +  0], acc4); acc4 = __dp4a(wv.y, sm.sx[2048 + ko +  4], acc4);
            acc4 = __dp4a(wv.z, sm.sx[2048 + ko +  8], acc4); acc4 = __dp4a(wv.w, sm.sx[2048 + ko + 12], acc4);

            acc5 = __dp4a(wv.x, sm.sx[2560 + ko +  0], acc5); acc5 = __dp4a(wv.y, sm.sx[2560 + ko +  4], acc5);
            acc5 = __dp4a(wv.z, sm.sx[2560 + ko +  8], acc5); acc5 = __dp4a(wv.w, sm.sx[2560 + ko + 12], acc5);

            acc6 = __dp4a(wv.x, sm.sx[3072 + ko +  0], acc6); acc6 = __dp4a(wv.y, sm.sx[3072 + ko +  4], acc6);
            acc6 = __dp4a(wv.z, sm.sx[3072 + ko +  8], acc6); acc6 = __dp4a(wv.w, sm.sx[3072 + ko + 12], acc6);

            acc7 = __dp4a(wv.x, sm.sx[3584 + ko +  0], acc7); acc7 = __dp4a(wv.y, sm.sx[3584 + ko +  4], acc7);
            acc7 = __dp4a(wv.z, sm.sx[3584 + ko +  8], acc7); acc7 = __dp4a(wv.w, sm.sx[3584 + ko + 12], acc7);
        }
        wv = wv_nxt;
    }
    }

    // Phase 3: 4-lane warp-xor + union-aliased sm.p3.{sr,xsc,xsu} 8-way k_sub epilogue.
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if constexpr (R >= 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    if constexpr (R == 8) {
        acc4 += __shfl_xor_sync(0xffffffffu, acc4, 1); acc4 += __shfl_xor_sync(0xffffffffu, acc4, 2);
        acc5 += __shfl_xor_sync(0xffffffffu, acc5, 1); acc5 += __shfl_xor_sync(0xffffffffu, acc5, 2);
        acc6 += __shfl_xor_sync(0xffffffffu, acc6, 1); acc6 += __shfl_xor_sync(0xffffffffu, acc6, 2);
        acc7 += __shfl_xor_sync(0xffffffffu, acc7, 1); acc7 += __shfl_xor_sync(0xffffffffu, acc7, 2);
    }
    __syncthreads(); // Convergent WAR barrier: all warps finished reading sm.sx before writing sm.p3.
    if (k4 == 0) {
        const int idx = (R4_SN64 && R == 4) ? ((tid >> 4) * 4 + ((tid >> 2) & 3)) : (k_sub * 8 + (lane32 >> 2));
        sm.p3.sr[idx] = acc0;
        sm.p3.sr[64 + idx] = acc1;
        if constexpr (R >= 4) {
            sm.p3.sr[128 + idx] = acc2;
            sm.p3.sr[192 + idx] = acc3;
        }
        if constexpr (R == 8) {
            sm.p3.sr[256 + idx] = acc4;
            sm.p3.sr[320 + idx] = acc5;
            sm.p3.sr[384 + idx] = acc6;
            sm.p3.sr[448 + idx] = acc7;
        }
    }
    if constexpr (R == 8) {
        if (lane == 0) {
            sm.p3.xsc[warp] = xsc0;
            sm.p3.xsu[warp] = xsu0;
        }
    }
    __syncthreads(); // Convergent RAW barrier: sm.p3.{sr,xsc,xsu} ready for tid < 8 reduction.
    if constexpr (R == 4 && R4_SN64) {
        if (tid < 4) {
            const int mr = blk * 4 + tid;
            if (mr < n_expert) {
                const float ws = w_scales[mr] * router_scale;
                const uint32_t wsu = w_sums[mr];
                const size_t ldo = size_t(n_expert);
                uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
#pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    d0 += sm.p3.sr[ks * 4 + tid];
                    d1 += sm.p3.sr[64 + ks * 4 + tid];
                    d2 += sm.p3.sr[128 + ks * 4 + tid];
                    d3 += sm.p3.sr[192 + ks * 4 + tid];
                }
                rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
                if (1 < rows) rl_out[ldo + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
                if (2 < rows) rl_out[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(d2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
                if (3 < rows) rl_out[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(d3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
            }
        }
    } else if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(n_expert);
            if constexpr (R == 8) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < rows) {
                        const int base = r * 64 + tid;
                        const uint32_t dr = sm.p3.sr[base] + sm.p3.sr[base + 8] + sm.p3.sr[base + 16] + sm.p3.sr[base + 24]
                                          + sm.p3.sr[base + 32] + sm.p3.sr[base + 40] + sm.p3.sr[base + 48] + sm.p3.sr[base + 56];
                        rl_out[size_t(r) * ldo + size_t(mr)] =
                            float(static_cast<int32_t>(dr - ((wsu + sm.p3.xsu[r]) << 7) + 2048u * 16384u)) * (ws * sm.p3.xsc[r]);
                    }
                }
            } else {
                const uint32_t d0 = sm.p3.sr[tid] + sm.p3.sr[8 + tid] + sm.p3.sr[16 + tid] + sm.p3.sr[24 + tid]
                                  + sm.p3.sr[32 + tid] + sm.p3.sr[40 + tid] + sm.p3.sr[48 + tid] + sm.p3.sr[56 + tid];
                rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
                if (1 < rows) {
                    const uint32_t d1 = sm.p3.sr[64 + tid] + sm.p3.sr[72 + tid] + sm.p3.sr[80 + tid] + sm.p3.sr[88 + tid]
                                      + sm.p3.sr[96 + tid] + sm.p3.sr[104 + tid] + sm.p3.sr[112 + tid] + sm.p3.sr[120 + tid];
                    rl_out[ldo + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
                }
                if constexpr (R == 4) {
                    if (2 < rows) {
                        const uint32_t d2 = sm.p3.sr[128 + tid] + sm.p3.sr[136 + tid] + sm.p3.sr[144 + tid] + sm.p3.sr[152 + tid]
                                          + sm.p3.sr[160 + tid] + sm.p3.sr[168 + tid] + sm.p3.sr[176 + tid] + sm.p3.sr[184 + tid];
                        rl_out[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(d2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
                    }
                    if (3 < rows) {
                        const uint32_t d3 = sm.p3.sr[192 + tid] + sm.p3.sr[200 + tid] + sm.p3.sr[208 + tid] + sm.p3.sr[216 + tid]
                                          + sm.p3.sr[224 + tid] + sm.p3.sr[232 + tid] + sm.p3.sr[240 + tid] + sm.p3.sr[248 + tid];
                        rl_out[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(d3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
                    }
                }
            }
        }
    }

    // Phase 4 (Wave R11-B): Optional HIP Last-CTA 8-Wave32 Fused Top-8 Softmax + Post-Softmax Parity Filter.
#if defined(__HIP_DEVICE_COMPILE__)
    if (d_ids_out && d_wts_out && d_done_cnt && n_expert <= 256) {
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            const uint32_t done = atomicAdd(&d_done_cnt[blockIdx.y], 1u) + 1u;
            const uint32_t is_last = (done == gridDim.x) ? 1u : 0u;
            sm.is_last = is_last;
            if (is_last) {
                d_done_cnt[blockIdx.y] = 0u;
            }
        }
        __syncthreads();
        if (sm.is_last) {
            if (warp < rows) {
                const float* lg = rl_out + size_t(warp) * size_t(n_expert);
                uint64_t keys[8];
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int id = lane + s * 32;
                    if (id < n_expert) {
                        // Volatile global-AS load bypasses L0/L1 for L2 visibility with 0 flat_load_dword.
                        const float v = *HERD_AS_GLOBAL(const volatile float, lg + id);
                        keys[s] = (uint64_t(imma_route_float_to_sortable_u32(v)) << 32) | uint32_t(255 - id);
                    } else {
                        keys[s] = 0ULL;
                    }
                }

                int32_t my_id = 0;
                float my_v = -3.4e38f;
                float top0_v = -3.4e38f;
                for (int j = 0; j < 8; ++j) {
                    uint64_t bk = keys[0];
#pragma unroll
                    for (int s = 1; s < 8; ++s) {
                        if (keys[s] > bk) bk = keys[s];
                    }
                    uint32_t b_hi = static_cast<uint32_t>(bk >> 32);
                    uint32_t b_lo = static_cast<uint32_t>(bk & 0xffffffffu);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const uint32_t p_hi = __shfl_xor_sync(0xffffffffu, b_hi, off);
                        const uint32_t p_lo = __shfl_xor_sync(0xffffffffu, b_lo, off);
                        if (p_hi > b_hi || (p_hi == b_hi && p_lo > b_lo)) {
                            b_hi = p_hi;
                            b_lo = p_lo;
                        }
                    }
                    const int win_id = 255 - int(b_lo & 0xFFu);
                    const float win_v = ((b_hi | b_lo) != 0u) ? imma_route_sortable_u32_to_float(b_hi) : -3.4e38f;
                    if (j == 0) top0_v = win_v;
                    if (lane == j) {
                        my_id = win_id;
                        my_v = win_v;
                    }
                    if ((win_id & 31) == lane) {
                        const int win_s = win_id >> 5;
#pragma unroll
                        for (int s = 0; s < 8; ++s) {
                            if (s == win_s) keys[s] = 0ULL;
                        }
                    }
                }

                const float ev = (lane < 8) ? expf(my_v - top0_v) : 0.0f;
                float sum = ev;
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                sum += __shfl_xor_sync(0xffffffffu, sum, 4);
                if (lane < 8) {
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    int32_t out_id = my_id;
                    float out_w = ev / denom;
                    const bool drop_parity = !imma_expert_owned_by_rank(out_id, parity_rank);
                    if (drop_parity) {
                        out_id = -1;
                        out_w = 0.0f;
                    }
                    const size_t out_off = size_t(warp) * 8u + size_t(lane);
                    d_ids_out[out_off] = out_id;
                    d_wts_out[out_off] = out_w;
                }
            }
        }
    }
#elif defined(__MUSA_BUILD__)
    // Wave X80 (0-atomic, 0-shfl, 100% Graph-replay-safe):
    // Single BAR32 across grid=(32,1) CTAs using device-side monotonic epoch `d_done_cnt[1024]`,
    // followed by CTA 0 running bit-identical rank-count Top-8 + expf_fast softmax (matching
    // imma_u4_route_top8_batch_kernel exactly, including raw __float_as_uint -0.0f ordering).
    if (d_ids_out && d_wts_out && d_done_cnt && n_expert <= 256 && gridDim.x == 32u && gridDim.y == 1u) {
        // Full-CTA sync + fence so ALL lanes (0..7) writing rl_out are globally visible before flag publish!
        __syncthreads();
        __threadfence();
        uint32_t ep = 0u;
        if (tid == 0) {
            ep = reinterpret_cast<const volatile uint32_t*>(d_done_cnt)[1024] + 1u;
            sm.m_t8.s_ep = ep;
            sm.m_t8.s_to = 0;
            reinterpret_cast<volatile uint32_t*>(d_done_cnt)[blk * 32] = ep;
        }
        __syncthreads();
        ep = sm.m_t8.s_ep;
        __syncthreads(); // Ensure flag publish happens before any warp diverges or blk==0 starts spin.
        // Only CTA 0 waits for all 32 CTAs to publish rl_out (other CTAs exit right away!).
        if (blk == 0) {
            if (tid < 32) {
                const uint64_t t0 = clock64();
                while (reinterpret_cast<const volatile uint32_t*>(d_done_cnt)[tid * 32] < ep) {
                    if ((clock64() - t0) > 250000ull) {
                        sm.m_t8.s_to = 1;
                        break;
                    }
                }
            }
            __syncthreads();
            if (sm.m_t8.s_to != 0) {
                // Fail-closed sentinel on impossible timeout: never leave stale d_ids_out/d_wts_out.
                if (tid == 0) {
                    reinterpret_cast<volatile uint32_t*>(d_done_cnt)[1025] = ep;
                }
                for (int r = 0; r < rows; ++r) {
                    if (tid < 8) {
                        const size_t base_out = size_t(r) * 8u + size_t(tid);
                        d_ids_out[base_out] = -1;
                        d_wts_out[base_out] = 0.0f;
                    }
                }
                __threadfence();
            }
            if (sm.m_t8.s_to == 0) {
                for (int r = 0; r < rows; ++r) {
                    const float* lg = rl_out + size_t(r) * size_t(n_expert);
                    float v0 = -3.4e38f;
                    uint32_t u0 = 0u;
                    if (tid < n_expert) {
                        v0 = reinterpret_cast<const volatile float*>(lg)[tid];
                        const uint32_t bits = __float_as_uint(v0);
                        u0 = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                    }
                    sm.m_t8.s_u[tid] = u0;
                    __syncthreads();

                    int rank = 0;
                    if (tid < n_expert) {
                        const int warp_base = tid & ~31;
#pragma unroll 1
                        for (int b = 0; b < 256; b += 32) {
                            if (rank >= 8) break;
                            if (b < warp_base) {
#pragma unroll 1
                                for (int k = 0; k < 32; k += 4) {
                                    rank += int(sm.m_t8.s_u[b + k + 0] >= u0)
                                          + int(sm.m_t8.s_u[b + k + 1] >= u0)
                                          + int(sm.m_t8.s_u[b + k + 2] >= u0)
                                          + int(sm.m_t8.s_u[b + k + 3] >= u0);
                                }
                            } else if (b > warp_base) {
#pragma unroll 1
                                for (int k = 0; k < 32; k += 4) {
                                    rank += int(sm.m_t8.s_u[b + k + 0] > u0)
                                          + int(sm.m_t8.s_u[b + k + 1] > u0)
                                          + int(sm.m_t8.s_u[b + k + 2] > u0)
                                          + int(sm.m_t8.s_u[b + k + 3] > u0);
                                }
                            } else {
#pragma unroll 1
                                for (int k = 0; k < 32; k += 4) {
                                    const uint32_t a0 = sm.m_t8.s_u[b + k + 0];
                                    const uint32_t a1 = sm.m_t8.s_u[b + k + 1];
                                    const uint32_t a2 = sm.m_t8.s_u[b + k + 2];
                                    const uint32_t a3 = sm.m_t8.s_u[b + k + 3];
                                    rank += int((a0 > u0) || (a0 == u0 && (b + k + 0) < tid))
                                          + int((a1 > u0) || (a1 == u0 && (b + k + 1) < tid))
                                          + int((a2 > u0) || (a2 == u0 && (b + k + 2) < tid))
                                          + int((a3 > u0) || (a3 == u0 && (b + k + 3) < tid));
                                }
                            }
                        }
                        if (rank < 8) {
                            sm.m_t8.s_top_id[rank] = tid;
                            sm.m_t8.s_top_val[rank] = v0;
                        }
                    } else if (tid < 8) {
                        sm.m_t8.s_top_id[tid] = 255;
                        sm.m_t8.s_top_val[tid] = -3.4e38f;
                    }
                    __syncthreads();
                    if (tid < 8) {
#if defined(__MUSA_ARCH__)
                        sm.m_t8.s_e[tid] = herd::musa_math::expf_fast(sm.m_t8.s_top_val[tid] - sm.m_t8.s_top_val[0]);
#else
                        sm.m_t8.s_e[tid] = expf(sm.m_t8.s_top_val[tid] - sm.m_t8.s_top_val[0]);
#endif
                    }
                    __syncthreads();
                    if (tid < 8) {
                        const float denom = fmaxf(((sm.m_t8.s_e[0] + sm.m_t8.s_e[1]) + (sm.m_t8.s_e[2] + sm.m_t8.s_e[3]))
                                                + ((sm.m_t8.s_e[4] + sm.m_t8.s_e[5]) + (sm.m_t8.s_e[6] + sm.m_t8.s_e[7])),
                                                6.103515625e-5f);
                        const size_t base_out = size_t(r) * 8u + size_t(tid);
                        d_ids_out[base_out] = sm.m_t8.s_top_id[tid];
                        d_wts_out[base_out] = sm.m_t8.s_e[tid] / denom;
                    }
                    __syncthreads();
                }
            }
            if (tid == 0) {
                // Bump device epoch unconditionally after all CTAs arrived (or timeout) so next Graph replay sees fresh ep.
                reinterpret_cast<volatile uint32_t*>(d_done_cnt)[1024] = ep;
                __threadfence();
            }
        }
    }
#else
    (void)d_ids_out;
    (void)d_wts_out;
    (void)parity_rank;
    (void)d_done_cnt;
#endif
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include "rocm_tp3_route_top8.cuh"
#endif


// 0-ULP split-N (8 out/CTA) x split-K=8 kernel for small-N (e.g. n_pad==64 -> 8 CTAs on 60 CU).
__global__ void __launch_bounds__(256, 4)
imma_u8_c64_fw256_inline_q2048_r4_sn8_sk8_kernel(const void* base, size_t scales_off, size_t wsums_off,
                                                 const float* __restrict__ x, float* __restrict__ y,
                                                 int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x); // 0..255
    const int k4 = tid & 3;
    const int local_out = (tid >> 2) & 7; // 0..7
    const int ks = tid >> 5;              // 0..7
    const int b8 = int(blockIdx.x);
    const int b64 = b8 >> 3;
    const int lane_off = (b8 & 7) * 32 + (tid & 31);

    __shared__ uint32_t sx[4 * 512];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[16];
    __shared__ uint32_t s_acc[8][4][8]; // [ks][r][local_out]

    float xsc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t xsu[4] = {0u, 0u, 0u, 0u};

#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        if (ri < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
            const float4 v0 = x4[tid];
            const float4 v1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            const float row_amax = imma_block_max_256_shfl(am, s_wmax);
            const float r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u;
            uint32_t v_hi = 0x80808080u;
            if (row_amax > 0.0f) {
                v_lo = pack4_u8_from_f4(v0, inv, lsum);
                v_hi = pack4_u8_from_f4(v1, inv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            sx[ri * 512 + tid] = v_lo;
            sx[ri * 512 + 256 + tid] = v_hi;
            xsc[ri] = r_sc;
            xsu[ri] = imma_block_sum_u_256_shfl(lsum, s_wsum + ((ri & 1) << 3));
        } else {
            sx[ri * 512 + tid] = 0x80808080u;
            sx[ri * 512 + 256 + tid] = 0x80808080u;
        }
    }
    __syncthreads();

    constexpr int k64 = 32; // 2048 / 64
    const auto* wb = static_cast<const uint8_t*>(base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + (size_t(b64) * size_t(k64) + size_t(ks)) * 256u + size_t(lane_off);

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp[0];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int kt = ks + step * 8;
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (step < 3) {
            wp += 8u * 256u;
            w_nxt = wp[0];
        }
        const int ko = kt * 16 + k4;
        const uint32_t* xp0 = sx + 0 * 512 + ko;
        const uint32_t* xp1 = sx + 1 * 512 + ko;
        const uint32_t* xp2 = sx + 2 * 512 + ko;
        const uint32_t* xp3 = sx + 3 * 512 + ko;
        acc0 = __dp4a(w_cur.x, xp0[0], acc0); acc0 = __dp4a(w_cur.y, xp0[4], acc0);
        acc0 = __dp4a(w_cur.z, xp0[8], acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
        acc1 = __dp4a(w_cur.x, xp1[0], acc1); acc1 = __dp4a(w_cur.y, xp1[4], acc1);
        acc1 = __dp4a(w_cur.z, xp1[8], acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);
        acc2 = __dp4a(w_cur.x, xp2[0], acc2); acc2 = __dp4a(w_cur.y, xp2[4], acc2);
        acc2 = __dp4a(w_cur.z, xp2[8], acc2); acc2 = __dp4a(w_cur.w, xp2[12], acc2);
        acc3 = __dp4a(w_cur.x, xp3[0], acc3); acc3 = __dp4a(w_cur.y, xp3[4], acc3);
        acc3 = __dp4a(w_cur.z, xp3[8], acc3); acc3 = __dp4a(w_cur.w, xp3[12], acc3);
        w_cur = w_nxt;
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    if (k4 == 0) {
        s_acc[ks][0][local_out] = acc0;
        s_acc[ks][1][local_out] = acc1;
        s_acc[ks][2][local_out] = acc2;
        s_acc[ks][3][local_out] = acc3;
    }
    __syncthreads();
    if (ks == 0 && k4 == 0) {
        const int mr = b8 * 8 + local_out;
        if (mr < logical_n_out) {
            uint32_t t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
#pragma unroll
            for (int k_i = 0; k_i < 8; ++k_i) {
                t0 += s_acc[k_i][0][local_out];
                t1 += s_acc[k_i][1][local_out];
                t2 += s_acc[k_i][2][local_out];
                t3 += s_acc[k_i][3][local_out];
            }
            const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
            const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
            const float ws = w_sc[mr] * out_scale;
            const uint32_t wsu = w_su[mr];
            const size_t ldo = size_t(logical_n_out);
            y[0u * ldo + size_t(mr)] = float(int32_t(t0 - ((wsu + xsu[0]) << 7) + 2048u * 16384u)) * (ws * xsc[0]);
            if (1 < rows) y[1u * ldo + size_t(mr)] = float(int32_t(t1 - ((wsu + xsu[1]) << 7) + 2048u * 16384u)) * (ws * xsc[1]);
            if (2 < rows) y[2u * ldo + size_t(mr)] = float(int32_t(t2 - ((wsu + xsu[2]) << 7) + 2048u * 16384u)) * (ws * xsc[2]);
            if (3 < rows) y[3u * ldo + size_t(mr)] = float(int32_t(t3 - ((wsu + xsu[3]) << 7) + 2048u * 16384u)) * (ws * xsc[3]);
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_c64_fw256_inline_q2048_rN_kernel(const void* base, size_t scales_off, size_t wsums_off,
                                         const float* __restrict__ x, float* __restrict__ y,
                                         int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4);
    __shared__ uint32_t sx[512];
    if constexpr (R == 2) {
        float xsc0 = 0.0f, xsc1 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
        inline_quant_fp32_2048_r2_half0(x, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        exec_c64_fw256_tile_2048_r2_2pass(false, base, scales_off, wsums_off, y, logical_n_out, out_scale,
                                          int(blockIdx.x), rows, sx,
                                          xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
        uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
        uint32_t q_a0 = 0x80808080u, q_a1 = 0x80808080u, q_a2 = 0x80808080u, q_a3 = 0x80808080u;
        uint32_t q_b0 = 0x80808080u, q_b1 = 0x80808080u, q_b2 = 0x80808080u, q_b3 = 0x80808080u;
        inline_quant_fp32_2048_r4_qtr0(x, rows, sx,
                                       xsc0, xsu0, q_a0, q_b0,
                                       xsc1, xsu1, q_a1, q_b1,
                                       xsc2, xsu2, q_a2, q_b2,
                                       xsc3, xsu3, q_a3, q_b3);
        exec_c64_fw256_tile_2048_r4_4pass(false, base, scales_off, wsums_off, y, logical_n_out, out_scale,
                                          int(blockIdx.x), rows, sx,
                                          xsc0, xsu0, q_a0, q_b0,
                                          xsc1, xsu1, q_a1, q_b1,
                                          xsc2, xsu2, q_a2, q_b2,
                                          xsc3, xsu3, q_a3, q_b3);
    }
}

// (Wave F: old x_packed Contig64 decode kernels replaced by imma_u8_c64_direct_decode_kernel above!)

