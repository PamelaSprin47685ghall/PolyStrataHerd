#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (w.n_in == 2048) {
        if (!w.base || !att || !qg || !y || !stream || rows < 1 || rows > 32) return false;
        const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
        if (n_pad < 1024 || (n_pad & 63) != 0 || n_pad < w.n_out) return false;
        if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) return false;
        const size_t codes_b = imma_align16(size_t(rows) * 2048u);
        const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
        const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
        if (!x_scratch || codes_b + sc_b + su_b > x_scratch_bytes) return false;
        auto* sb = static_cast<uint8_t*>(x_scratch);
        auto* xu = reinterpret_cast<uint32_t*>(sb);
        auto* xsc = reinterpret_cast<float*>(sb + codes_b);
        auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
        auto st = static_cast<cudaStream_t>(stream);
        imma_u8_quant_compact_mulsig_2048_kernel<<<unsigned(rows), 256, 0, st>>>(att, qg, xu, xsc, xsu);
        ImmaCompactX cx{xu, xsc, xsu, 2048, rows};
        return imma_u8_decode_prequant(w, cx, y, stream, out_scale);
    }
#else
    (void)x_scratch;
    (void)x_scratch_bytes;
#endif
    if (!imma_musa_u8_mulsig_sk4_enabled()) return false;
    if (!w.base || !att || !qg || !y || !stream || rows < 1 || rows > 4) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (w.n_in != 4096 || n_pad < 1024 || (n_pad & 63) != 0 || n_pad < w.n_out) return false;
    if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    auto st = static_cast<cudaStream_t>(stream);
    if (rows == 1) {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel<<<unsigned(n_pad / 32), 512, 0, st>>>(
            w64, w_sc, w_su, att, qg, y, w.n_out, out_scale);
    } else if (rows == 2) {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel<<<unsigned(n_pad / 32), 512, 0, st>>>(
            w64, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
    } else {
        imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel<<<unsigned(n_pad / 32), 512, 0, st>>>(
            w64, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
    }
    return true;
}

// --- S2B: Full-Wave 32x256T SK4 U8 Shared GU+SwiGLU (2048->512) & Inline-q512 U8 Shared Down (512->2048) ---
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel(const uint4* __restrict__ wg64,
                                                    const float* __restrict__ wg_scales,
                                                    const uint32_t* __restrict__ wg_sums,
                                                    const uint4* __restrict__ wu64,
                                                    const float* __restrict__ wu_scales,
                                                    const uint32_t* __restrict__ wu_sums,
                                                    const uint32_t* __restrict__ x_u32,
                                                    const float* __restrict__ x_scales,
                                                    const uint32_t* __restrict__ x_sums,
                                                    float* __restrict__ h_buf,
                                                    int logical_n_out, int rows,
                                                    float clamp_limit, float gate_scale, float up_scale) {
    static_assert(R == 1 || R == 2 || R == 4);
    constexpr int kPass = R;
    constexpr int kWordsPerPass = 512 / R;
    constexpr int kTilesPerPass = 32 / R;
    constexpr int kKtPerSub = kTilesPerPass / 4;

    const int b16 = int(blockIdx.x);
    const int b64 = b16 >> 2;
    const int sub4 = b16 & 3;
    const int tid = int(threadIdx.x);
    const int k_sub = tid >> 6;
    const int l64 = tid & 63;
    const int col = l64 >> 2;
    const int k4 = l64 & 3;
    const int lane256 = sub4 * 64 + l64;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int g[R * 48];
            unsigned int u[R * 48];
        } sp;
    } sm;

    const uint4* wg_base = wg64 + size_t(b64) * 32u * 256u + size_t(lane256);
    const uint4* wu_base = wu64 + size_t(b64) * 32u * 256u + size_t(lane256);

    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
    unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
    const size_t first_tile = size_t(k_sub * kKtPerSub);
    uint4 wg_cur = wg_base[first_tile * 256u];
    uint4 wu_cur = wu_base[first_tile * 256u];

#pragma unroll 1
    for (int pass = 0; pass < kPass; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 256 + tid;
            const int rr_i = idx / kWordsPerPass;
            const int wi = idx & (kWordsPerPass - 1);
            const int r_src = (rr_i < rows) ? rr_i : 0;
            sm.sx[idx] = x_u32[size_t(r_src) * 512u + size_t(pass * kWordsPerPass + wi)];
        }
        __syncthreads();
        const uint4* wgp = wg_base + size_t(pass * kTilesPerPass + k_sub * kKtPerSub) * 256u;
        const uint4* wup = wu_base + size_t(pass * kTilesPerPass + k_sub * kKtPerSub) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < kKtPerSub; ++kt) {
            const uint32_t* xp = sm.sx + (k_sub * kKtPerSub + kt) * 16 + k4;
            auto acc_vec = [&](const uint4& w, unsigned int& a0, unsigned int& a1,
                               unsigned int& a2, unsigned int& a3) {
                auto dp_w = [&](uint32_t ww, int off) {
                    a0 = __dp4a(ww, xp[off], a0);
                    if constexpr (R >= 2) a1 = __dp4a(ww, xp[kWordsPerPass + off], a1);
                    if constexpr (R == 4) {
                        a2 = __dp4a(ww, xp[2 * kWordsPerPass + off], a2);
                        a3 = __dp4a(ww, xp[3 * kWordsPerPass + off], a3);
                    }
                };
                dp_w(w.x, 0);
                asm volatile("" ::: "memory");
                dp_w(w.y, 4);
                asm volatile("" ::: "memory");
                dp_w(w.z, 8);
                asm volatile("" ::: "memory");
                dp_w(w.w, 12);
            };
            acc_vec(wg_cur, ag0, ag1, ag2, ag3);
            if (kt + 1 < kKtPerSub) wg_cur = wgp[size_t(kt + 1) * 256u];
            else if (pass + 1 < kPass) wg_cur = wg_base[size_t((pass + 1) * kTilesPerPass + k_sub * kKtPerSub) * 256u];
            acc_vec(wu_cur, au0, au1, au2, au3);
            if (kt + 1 < kKtPerSub) wu_cur = wup[size_t(kt + 1) * 256u];
            else if (pass + 1 < kPass) wu_cur = wu_base[size_t((pass + 1) * kTilesPerPass + k_sub * kKtPerSub) * 256u];
        }
    }

    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };
    ag0 = shfl4(ag0); au0 = shfl4(au0);
    if constexpr (R >= 2) { ag1 = shfl4(ag1); au1 = shfl4(au1); }
    if constexpr (R == 4) { ag2 = shfl4(ag2); au2 = shfl4(au2); ag3 = shfl4(ag3); au3 = shfl4(au3); }

    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int s_off = (k_sub - 1) * 16 + col;
        sm.sp.g[0 * 48 + s_off] = ag0; sm.sp.u[0 * 48 + s_off] = au0;
        if constexpr (R >= 2) { sm.sp.g[1 * 48 + s_off] = ag1; sm.sp.u[1 * 48 + s_off] = au1; }
        if constexpr (R == 4) {
            sm.sp.g[2 * 48 + s_off] = ag2; sm.sp.u[2 * 48 + s_off] = au2;
            sm.sp.g[3 * 48 + s_off] = ag3; sm.sp.u[3 * 48 + s_off] = au3;
        }
    }
    __syncthreads();

    if (k_sub == 0 && k4 == 0) {
        const int row = b16 * 16 + col;
        if (row < logical_n_out) {
            const float wgs_c = wg_scales[row] * gate_scale;
            const float wus_c = wu_scales[row] * up_scale;
            const uint32_t wgs = wg_sums[row];
            const uint32_t wus = wu_sums[row];
            auto emit_row = [&](int rr_idx, unsigned int dg, unsigned int du) {
                if (rr_idx >= rows) return;
                const uint32_t xsu = x_sums[rr_idx];
                const float xs = x_scales[rr_idx];
                const uint32_t tot_g = dg + sm.sp.g[rr_idx * 48 + col] + sm.sp.g[rr_idx * 48 + 16 + col] + sm.sp.g[rr_idx * 48 + 32 + col];
                const uint32_t tot_u = du + sm.sp.u[rr_idx * 48 + col] + sm.sp.u[rr_idx * 48 + 16 + col] + sm.sp.u[rr_idx * 48 + 32 + col];
                const int32_t sg_i = static_cast<int32_t>(tot_g - ((wgs + xsu) << 7) + 2048u * 16384u);
                const int32_t su_i = static_cast<int32_t>(tot_u - ((wus + xsu) << 7) + 2048u * 16384u);
                float gv = float(sg_i) * (wgs_c * xs);
                float uv = float(su_i) * (wus_c * xs);
                if (clamp_limit > 0.0f) {
                    gv = fminf(gv, clamp_limit);
                    uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
                }
                h_buf[size_t(rr_idx) * size_t(logical_n_out) + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
            };
            emit_row(0, ag0, au0);
            if constexpr (R >= 2) emit_row(1, ag1, au1);
            if constexpr (R == 4) { emit_row(2, ag2, au2); emit_row(3, ag3, au3); }
        }
    }
}

// Wave CDM-9B (B3): 64-CTA (8-row/CTA, 2 full waves on 32-MP S80) low-VGPR U8 Shared GU+SwiGLU for R in {2, 4}.
// Drops VGPR 75/95 -> <=56 (4-CTA/MP) by capping per-thread accumulators to 4 (ag0, ag1, au0, au1) and
// using 0-extra-VGPR gate/up ping-pong with union-aliased SMEM <= 2,048 B raw (0 LMEM, 0 atomic, 0-ULP).
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel(const uint4* __restrict__ wg64,
                                                  const float* __restrict__ wg_scales,
                                                  const uint32_t* __restrict__ wg_sums,
                                                  const uint4* __restrict__ wu64,
                                                  const float* __restrict__ wu_scales,
                                                  const uint32_t* __restrict__ wu_sums,
                                                  const uint32_t* __restrict__ x_u32,
                                                  const float* __restrict__ x_scales,
                                                  const uint32_t* __restrict__ x_sums,
                                                  float* __restrict__ h_buf,
                                                  int logical_n_out, int rows,
                                                  float clamp_limit, float gate_scale, float up_scale) {
    static_assert(R == 2 || R == 4);
    constexpr int kPass = R;
    constexpr int kWordsPerPass = 512 / R;
    constexpr int kTilesPerPass = 32 / R;
    constexpr int kSplitK = (R == 2) ? 8 : 4;
    constexpr int kKtPerSub = kTilesPerPass / kSplitK; // 2 for both R=2 and R=4
    constexpr int kSubStride = (kSplitK - 1) * 8;

    const int b8 = int(blockIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int tid = int(threadIdx.x);
    const int r_grp = (R == 4) ? (tid >> 7) : 0;
    const int r_base = r_grp * 2;
    const int k_sub = (R == 4) ? ((tid >> 5) & 3) : (tid >> 5);
    const int l32 = tid & 31;
    const int col = l32 >> 2;
    const int k4 = l32 & 3;
    const int lane256 = sub8 * 32 + l32;

    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int g[R * kSubStride];
            unsigned int u[R * kSubStride];
        } sp;
    } sm;
    static_assert(sizeof(sm) == 512u * sizeof(uint32_t), "b8 shared_gu SMEM must stay <= 2,048 B");

    const uint4* wg_base = wg64 + size_t(b64) * 32u * 256u + size_t(lane256);
    const uint4* wu_base = wu64 + size_t(b64) * 32u * 256u + size_t(lane256);

    unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
    uint4 w_cur = wg_base[size_t(k_sub * kKtPerSub) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < kPass; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 256 + tid;
            const int rr_i = idx / kWordsPerPass;
            const int wi = idx & (kWordsPerPass - 1);
            const int r_src = (rr_i < rows) ? rr_i : 0;
            sm.sx[idx] = x_u32[size_t(r_src) * 512u + size_t(pass * kWordsPerPass + wi)];
        }
        __syncthreads();
#pragma unroll 1
        for (int kt = 0; kt < kKtPerSub; ++kt) {
            const int tile_idx = pass * kTilesPerPass + k_sub * kKtPerSub + kt;
            const uint4 wu = wu_base[size_t(tile_idx) * 256u];
            const uint32_t* xp = sm.sx + r_base * kWordsPerPass + (k_sub * kKtPerSub + kt) * 16 + k4;
            auto acc_vec = [&](const uint4& w, unsigned int& a0, unsigned int& a1) {
                a0 = __dp4a(w.x, xp[0],  a0); a1 = __dp4a(w.x, xp[kWordsPerPass + 0],  a1);
                asm volatile("" ::: "memory");
                a0 = __dp4a(w.y, xp[4],  a0); a1 = __dp4a(w.y, xp[kWordsPerPass + 4],  a1);
                asm volatile("" ::: "memory");
                a0 = __dp4a(w.z, xp[8],  a0); a1 = __dp4a(w.z, xp[kWordsPerPass + 8],  a1);
                asm volatile("" ::: "memory");
                a0 = __dp4a(w.w, xp[12], a0); a1 = __dp4a(w.w, xp[kWordsPerPass + 12], a1);
            };
            acc_vec(w_cur, ag0, ag1);
            if (kt + 1 < kKtPerSub) {
                w_cur = wg_base[size_t(tile_idx + 1) * 256u];
            } else if (pass + 1 < kPass) {
                w_cur = wg_base[size_t((pass + 1) * kTilesPerPass + k_sub * kKtPerSub) * 256u];
            }
            acc_vec(wu, au0, au1);
        }
    }

    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };
    ag0 = shfl4(ag0); ag1 = shfl4(ag1);
    au0 = shfl4(au0); au1 = shfl4(au1);

    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int s_off = (k_sub - 1) * 8 + col;
        sm.sp.g[(r_base + 0) * kSubStride + s_off] = ag0;
        sm.sp.g[(r_base + 1) * kSubStride + s_off] = ag1;
        sm.sp.u[(r_base + 0) * kSubStride + s_off] = au0;
        sm.sp.u[(r_base + 1) * kSubStride + s_off] = au1;
    }
    __syncthreads();

    if (k_sub == 0 && k4 == 0) {
        const int row = b8 * 8 + col;
        if (row < logical_n_out) {
            const float wgs_c = wg_scales[row] * gate_scale;
            const float wus_c = wu_scales[row] * up_scale;
            const uint32_t wgs = wg_sums[row];
            const uint32_t wus = wu_sums[row];
            auto emit_row = [&](int rr_idx, unsigned int dg, unsigned int du) {
                if (rr_idx >= rows) return;
                uint32_t tot_g = dg;
                uint32_t tot_u = du;
#pragma unroll
                for (int ks = 0; ks < kSplitK - 1; ++ks) {
                    tot_g += sm.sp.g[rr_idx * kSubStride + ks * 8 + col];
                    tot_u += sm.sp.u[rr_idx * kSubStride + ks * 8 + col];
                }
                const uint32_t xsu = x_sums[rr_idx];
                const float xs = x_scales[rr_idx];
                const int32_t sg_i = static_cast<int32_t>(tot_g - ((wgs + xsu) << 7) + 2048u * 16384u);
                const int32_t su_i = static_cast<int32_t>(tot_u - ((wus + xsu) << 7) + 2048u * 16384u);
                float gv = float(sg_i) * (wgs_c * xs);
                float uv = float(su_i) * (wus_c * xs);
                if (clamp_limit > 0.0f) {
                    gv = fminf(gv, clamp_limit);
                    uv = fminf(fmaxf(uv, -clamp_limit), clamp_limit);
                }
                h_buf[size_t(rr_idx) * size_t(logical_n_out) + size_t(row)] = (gv / (1.0f + __expf(-gv))) * uv;
            };
            emit_row(r_base + 0, ag0, au0);
            emit_row(r_base + 1, ag1, au1);
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel(const uint4* __restrict__ w64,
                                                    const float* __restrict__ w_scales,
                                                    const uint32_t* __restrict__ w_sums,
                                                    const float* __restrict__ h_buf,
                                                    float* __restrict__ y,
                                                    int logical_n_out, int rows, float out_scale) {
    static_assert(R == 1 || R == 2 || R == 4);
    const int bx = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;

    __shared__ uint32_t sh[R * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[R];
    __shared__ uint32_t s_hsu[R];

    {
        float hsc = 0.0f;
        uint32_t hsu = 0u;
        u8_quant_h512_256t(h_buf + 0u, sh + 0 * 128, s_wmax, s_wsum, tid, hsc, hsu);
        if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
        if constexpr (R >= 2) {
            const int r1 = (1 < rows) ? 1 : 0;
            u8_quant_h512_256t(h_buf + size_t(r1) * 512u, sh + 1 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
        }
        if constexpr (R == 4) {
            const int r2 = (2 < rows) ? 2 : 0;
            const int r3 = (3 < rows) ? 3 : 0;
            u8_quant_h512_256t(h_buf + size_t(r2) * 512u, sh + 2 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[2] = hsc; s_hsu[2] = hsu; }
            u8_quant_h512_256t(h_buf + size_t(r3) * 512u, sh + 3 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[3] = hsc; s_hsu[3] = hsu; }
        }
    }
    __syncthreads();

    const uint4* const wp = w64 + size_t(bx) * 8u * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
        uint4 w_nxt{};
        if (kt + 1 < 8) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 16 + k4;
        const uint32_t* xp0 = sh + ko;
        acc0 = __dp4a(w_cur.x, xp0[0],  acc0); acc0 = __dp4a(w_cur.y, xp0[4],  acc0);
        acc0 = __dp4a(w_cur.z, xp0[8],  acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
        if constexpr (R >= 2) {
            const uint32_t* xp1 = sh + 128 + ko;
            acc1 = __dp4a(w_cur.x, xp1[0],  acc1); acc1 = __dp4a(w_cur.y, xp1[4],  acc1);
            acc1 = __dp4a(w_cur.z, xp1[8],  acc1); acc1 = __dp4a(w_cur.w, xp1[12], acc1);
        }
        if constexpr (R == 4) {
            const uint32_t* xp2 = sh + 256 + ko;
            const uint32_t* xp3 = sh + 384 + ko;
            acc2 = __dp4a(w_cur.x, xp2[0],  acc2); acc2 = __dp4a(w_cur.y, xp2[4],  acc2);
            acc2 = __dp4a(w_cur.z, xp2[8],  acc2); acc2 = __dp4a(w_cur.w, xp2[12], acc2);
            acc3 = __dp4a(w_cur.x, xp3[0],  acc3); acc3 = __dp4a(w_cur.y, xp3[4],  acc3);
            acc3 = __dp4a(w_cur.z, xp3[8],  acc3); acc3 = __dp4a(w_cur.w, xp3[12], acc3);
        }
        w_cur = w_nxt;
    }

    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };
    acc0 = shfl4(acc0);
    if constexpr (R >= 2) acc1 = shfl4(acc1);
    if constexpr (R == 4) { acc2 = shfl4(acc2); acc3 = shfl4(acc3); }

    if (k4 == 0) {
        const int mr = bx * 64 + (tid >> 2);
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(logical_n_out);
            auto emit_one = [&](int rr_idx, unsigned int acc) {
                if (rr_idx >= rows) return;
                const int32_t d = static_cast<int32_t>(acc - ((wsu + s_hsu[rr_idx]) << 7) + 512u * 16384u);
                y[size_t(rr_idx) * ldo + size_t(mr)] = float(d) * (ws * s_hsc[rr_idx]);
            };
            emit_one(0, acc0);
            if constexpr (R >= 2) emit_one(1, acc1);
            if constexpr (R == 4) { emit_one(2, acc2); emit_one(3, acc3); }
        }
    }
}

static inline bool imma_musa_u8_shexp_fused_enabled() noexcept {
    return true;
}

bool imma_u8_shared_gate_up_swiglu(const ImmaU8Meta& w_gate, const ImmaU8Meta& w_up,
                                   const float* x, const void* xq, float* h_buf,
                                   int rows, float clamp_limit,
                                   void* x_scratch, size_t x_scratch_bytes, void* stream,
                                   float gate_scale, float up_scale,
                                   const ImmaCompactX* prequant_x) {
    if (!imma_musa_u8_shexp_fused_enabled()) return false;
    if (!w_gate.base || !w_up.base || (!x && !xq && !prequant_x) || !h_buf || !stream) return false;
    if (rows < 1 || rows > 4 || w_gate.n_in != 2048 || w_up.n_in != 2048 ||
        w_gate.n_out != 512 || w_up.n_out != 512) return false;

    ImmaCompactX cx{};
    if (prequant_x && prequant_x->x_u32 && prequant_x->n_in == 2048 && prequant_x->rows == rows) {
        cx = *prequant_x;
    } else {
        if (!x_scratch) return false;
        if (!imma_quant_compact_u8(x, xq, 2048, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    }

    const auto* gb = static_cast<const uint8_t*>(w_gate.base);
    const auto* ub = static_cast<const uint8_t*>(w_up.base);
    const auto* wg64 = reinterpret_cast<const uint4*>(gb);
    const auto* wg_sc = reinterpret_cast<const float*>(gb + w_gate.scales_off);
    const auto* wg_su = reinterpret_cast<const uint32_t*>(gb + w_gate.wsums_off);
    const auto* wu64 = reinterpret_cast<const uint4*>(ub);
    const auto* wu_sc = reinterpret_cast<const float*>(ub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(ub + w_up.wsums_off);
    auto st = static_cast<cudaStream_t>(stream);

    if (rows == 1) {
        imma_u8_shared_gu_swiglu_b16_sk4_2048_512_rN_kernel<1><<<32u, 256, 0, st>>>(
            wg64, wg_sc, wg_su, wu64, wu_sc, wu_su,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, 512, 1, clamp_limit, gate_scale, up_scale);
    } else if (rows == 2) {
        imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel<2><<<64u, 256, 0, st>>>(
            wg64, wg_sc, wg_su, wu64, wu_sc, wu_su,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, 512, rows, clamp_limit, gate_scale, up_scale);
    } else {
        imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel<4><<<64u, 256, 0, st>>>(
            wg64, wg_sc, wg_su, wu64, wu_sc, wu_su,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, 512, rows, clamp_limit, gate_scale, up_scale);
    }
    return true;
}

bool imma_u8_shared_down_inline_q512(const ImmaU8Meta& w_down, const float* h_buf, float* y,
                                     int rows, void* stream, float out_scale) {
    if (!imma_musa_u8_shexp_fused_enabled()) return false;
    if (!w_down.base || !h_buf || !y || !stream || rows < 1 || rows > 4) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (w_down.n_in != 512 || n_pad <= 0 || (n_pad & 63) != 0 || n_pad < w_down.n_out) return false;
    if ((reinterpret_cast<uintptr_t>(h_buf) & 7u) != 0u) return false;

    const auto* db = static_cast<const uint8_t*>(w_down.base);
    const auto* wd64 = reinterpret_cast<const uint4*>(db);
    const auto* wd_sc = reinterpret_cast<const float*>(db + w_down.scales_off);
    const auto* wd_su = reinterpret_cast<const uint32_t*>(db + w_down.wsums_off);
    auto st = static_cast<cudaStream_t>(stream);

    if (rows == 1) {
        imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<1><<<unsigned(n_pad / 64), 256, 0, st>>>(
            wd64, wd_sc, wd_su, h_buf, y, w_down.n_out, 1, out_scale);
    } else if (rows == 2) {
        imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<2><<<unsigned(n_pad / 64), 256, 0, st>>>(
            wd64, wd_sc, wd_su, h_buf, y, w_down.n_out, rows, out_scale);
    } else {
        imma_u8_shared_down_c64_fw256_inline_q512_rN_kernel<4><<<unsigned(n_pad / 64), 256, 0, st>>>(
            wd64, wd_sc, wd_su, h_buf, y, w_down.n_out, rows, out_scale);
    }
    return true;
}

// --- S2C + Wave CDM-9B (B2) + Wave CDM-15C: 1-Pass 16-Scalar-Register 0-ULP MTP eh_concat + CompactX(4096) ---
// Single DRAM read of er/hr/w_enorm/wh (-60% read traffic, 0 local arrays, 64 B SMEM, <= 48 VGPR 4-Cluster).
__device__ __forceinline__ void
imma_u8_eh_concat_compact_4096_body(const float* __restrict__ er,
                                    const float* __restrict__ hr,
                                    const float* __restrict__ w_enorm,
                                    const float* __restrict__ wh,
                                    uint32_t* __restrict__ dst,
                                    float* __restrict__ x_scales,
                                    uint32_t* __restrict__ x_sums,
                                    int b, float eps) {
    __shared__ float s_part[8];
    __shared__ uint32_t s_sum[8];
    const int tid = int(threadIdx.x);

    float e0 = er[tid +    0], e1 = er[tid +  256], e2 = er[tid +  512], e3 = er[tid +  768];
    float e4 = er[tid + 1024], e5 = er[tid + 1280], e6 = er[tid + 1536], e7 = er[tid + 1792];
    float h0 = hr[tid +    0], h1 = hr[tid +  256], h2 = hr[tid +  512], h3 = hr[tid +  768];
    float h4 = hr[tid + 1024], h5 = hr[tid + 1280], h6 = hr[tid + 1536], h7 = hr[tid + 1792];

    float sse = fmaf(e0, e0, 0.0f);
    sse = fmaf(e1, e1, sse); sse = fmaf(e2, e2, sse); sse = fmaf(e3, e3, sse);
    sse = fmaf(e4, e4, sse); sse = fmaf(e5, e5, sse); sse = fmaf(e6, e6, sse); sse = fmaf(e7, e7, sse);

    float ssh = fmaf(h0, h0, 0.0f);
    ssh = fmaf(h1, h1, ssh); ssh = fmaf(h2, h2, ssh); ssh = fmaf(h3, h3, ssh);
    ssh = fmaf(h4, h4, ssh); ssh = fmaf(h5, h5, ssh); ssh = fmaf(h6, h6, ssh); ssh = fmaf(h7, h7, ssh);

    const float inv_e = rsqrtf(u8_block_fsum_256_shfl(sse, s_part) / 2048.0f + eps);
    const float inv_h = rsqrtf(u8_block_fsum_256_shfl(ssh, s_part) / 2048.0f + eps);

    e0 = e0 * inv_e * w_enorm[tid +    0]; h0 = h0 * inv_h * wh[tid +    0];
    e1 = e1 * inv_e * w_enorm[tid +  256]; h1 = h1 * inv_h * wh[tid +  256];
    e2 = e2 * inv_e * w_enorm[tid +  512]; h2 = h2 * inv_h * wh[tid +  512];
    e3 = e3 * inv_e * w_enorm[tid +  768]; h3 = h3 * inv_h * wh[tid +  768];
    e4 = e4 * inv_e * w_enorm[tid + 1024]; h4 = h4 * inv_h * wh[tid + 1024];
    e5 = e5 * inv_e * w_enorm[tid + 1280]; h5 = h5 * inv_h * wh[tid + 1280];
    e6 = e6 * inv_e * w_enorm[tid + 1536]; h6 = h6 * inv_h * wh[tid + 1536];
    e7 = e7 * inv_e * w_enorm[tid + 1792]; h7 = h7 * inv_h * wh[tid + 1792];

    float am = fmaxf(fabsf(e0), fabsf(h0));
    am = fmaxf(am, fmaxf(fabsf(e1), fabsf(h1)));
    am = fmaxf(am, fmaxf(fabsf(e2), fabsf(h2)));
    am = fmaxf(am, fmaxf(fabsf(e3), fabsf(h3)));
    am = fmaxf(am, fmaxf(fabsf(e4), fabsf(h4)));
    am = fmaxf(am, fmaxf(fabsf(e5), fabsf(h5)));
    am = fmaxf(am, fmaxf(fabsf(e6), fabsf(h6)));
    am = fmaxf(am, fmaxf(fabsf(e7), fabsf(h7)));
    const float row_amax = u8_block_max_256_shfl(am, s_part);

    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;

    auto emit_u8_lane = [&](float v, uint32_t* out_base, int d_idx) {
        uint32_t ub = 128u;
        if (row_amax > 0.0f) {
            int q = __float2int_rn(v * inv);
            q = max(-127, min(127, q));
            ub = uint32_t(q + 128);
        }
        lsum += ub;
        const uint32_t b1 = __shfl_xor_sync(0xffffffffu, ub, 1);
        const uint32_t p16 = ub | (b1 << 8);
        const uint32_t hi16 = __shfl_xor_sync(0xffffffffu, p16, 2);
        if ((tid & 3) == 0) out_base[d_idx >> 2] = p16 | (hi16 << 16);
    };

    emit_u8_lane(e0, dst, tid +    0); emit_u8_lane(h0, dst + 512, tid +    0);
    emit_u8_lane(e1, dst, tid +  256); emit_u8_lane(h1, dst + 512, tid +  256);
    emit_u8_lane(e2, dst, tid +  512); emit_u8_lane(h2, dst + 512, tid +  512);
    emit_u8_lane(e3, dst, tid +  768); emit_u8_lane(h3, dst + 512, tid +  768);
    emit_u8_lane(e4, dst, tid + 1024); emit_u8_lane(h4, dst + 512, tid + 1024);
    emit_u8_lane(e5, dst, tid + 1280); emit_u8_lane(h5, dst + 512, tid + 1280);
    emit_u8_lane(e6, dst, tid + 1536); emit_u8_lane(h6, dst + 512, tid + 1536);
    emit_u8_lane(e7, dst, tid + 1792); emit_u8_lane(h7, dst + 512, tid + 1792);

    const uint32_t xsu = u8_block_sum_256_shfl(lsum, s_sum);
    if (tid == 0) {
        x_scales[b] = scale;
        x_sums[b] = xsu;
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_kernel(const float* __restrict__ e,
                                      const float* __restrict__ h,
                                      const float* __restrict__ w_enorm,
                                      const float* __restrict__ w_hnorm,
                                      uint32_t* __restrict__ x_u32_out,
                                      float* __restrict__ x_scales,
                                      uint32_t* __restrict__ x_sums,
                                      int hc, float eps) {
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    imma_u8_eh_concat_compact_4096_body(
        e + size_t(t) * 2048u,
        h + (size_t(t) * size_t(hc) + size_t(c)) * 2048u,
        w_enorm,
        w_hnorm + size_t(c) * 2048u,
        x_u32_out + size_t(b) * 1024u,
        x_scales, x_sums, b, eps);
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_dptrs_kernel(const float* __restrict__ e,
                                            const float* const* __restrict__ d_h_ptrs,
                                            const float* __restrict__ w_enorm,
                                            const float* __restrict__ w_hnorm,
                                            uint32_t* __restrict__ x_u32_out,
                                            float* __restrict__ x_scales,
                                            uint32_t* __restrict__ x_sums,
                                            int hc, float eps) {
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    imma_u8_eh_concat_compact_4096_body(
        e + size_t(t) * 2048u,
        d_h_ptrs[t] + size_t(c) * 2048u,
        w_enorm,
        w_hnorm + size_t(c) * 2048u,
        x_u32_out + size_t(b) * 1024u,
        x_scales, x_sums, b, eps);
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_ptrs_kernel(const float* __restrict__ e,
                                           ImmaEhHPtrs4 h_ptrs,
                                           const float* __restrict__ w_enorm,
                                           const float* __restrict__ w_hnorm,
                                           uint32_t* __restrict__ x_u32_out,
                                           float* __restrict__ x_scales,
                                           uint32_t* __restrict__ x_sums,
                                           int hc, float eps) {
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    const float* hr_base = (t == 0) ? h_ptrs.p[0]
                         : (t == 1) ? h_ptrs.p[1]
                         : (t == 2) ? h_ptrs.p[2]
                                    : h_ptrs.p[3];
    imma_u8_eh_concat_compact_4096_body(
        e + size_t(t) * 2048u,
        hr_base + size_t(c) * 2048u,
        w_enorm,
        w_hnorm + size_t(c) * 2048u,
        x_u32_out + size_t(b) * 1024u,
        x_scales, x_sums, b, eps);
}

static inline bool imma_musa_u8_eh_compact_enabled() noexcept {
    return true;
}

bool imma_u8_eh_concat_compact_4096(const float* e, const float* h,
                                    const float* w_enorm, const float* w_hnorm,
                                    int n_embd, int hc, int rows, float eps,
                                    void* x_scratch, size_t x_scratch_bytes,
                                    void* stream, ImmaCompactX* out_cx) {
    if (!imma_musa_u8_eh_compact_enabled()) return false;
    if (!e || !h || !w_enorm || !w_hnorm || !x_scratch || !stream || !out_cx) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1) return false;
    const int total_rows = rows * hc;
    if (total_rows < 1 || total_rows > 32) return false;

    const size_t need = imma_compact_x_bytes(4096, total_rows);
    if (need == 0 || need > x_scratch_bytes) return false;

    const size_t codes_b = imma_align16(size_t(total_rows) * 4096u);
    const size_t scales_b = imma_align16(size_t(total_rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(x_scratch);
    auto* x_u32 = reinterpret_cast<uint32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
    auto st = static_cast<cudaStream_t>(stream);

    imma_u8_eh_concat_compact_4096_kernel<<<unsigned(total_rows), 256, 0, st>>>(
        e, h, w_enorm, w_hnorm, x_u32, x_scales, x_sums, hc, eps);

    out_cx->x_u32 = x_u32;
    out_cx->x_scales = x_scales;
    out_cx->x_sums = x_sums;
    out_cx->n_in = 4096;
    out_cx->rows = total_rows;
    return true;
}

bool imma_u8_eh_concat_compact_4096_dptrs(const float* e, const float* const* d_h_ptrs,
                                          const float* w_enorm, const float* w_hnorm,
                                          int n_embd, int hc, int rows, float eps,
                                          void* x_scratch, size_t x_scratch_bytes,
                                          void* stream, ImmaCompactX* out_cx) {
    if (!imma_musa_u8_eh_compact_enabled()) return false;
    if (!e || !d_h_ptrs || !w_enorm || !w_hnorm || !x_scratch || !stream || !out_cx) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1 || rows > 16) return false;
    const int total_rows = rows * hc;
    if (total_rows < 1 || total_rows > 64) return false;

    const size_t need = imma_compact_x_bytes(4096, total_rows);
    if (need == 0 || need > x_scratch_bytes) return false;

    const size_t codes_b = imma_align16(size_t(total_rows) * 4096u);
    const size_t scales_b = imma_align16(size_t(total_rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(x_scratch);
    auto* x_u32 = reinterpret_cast<uint32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
    auto st = static_cast<cudaStream_t>(stream);

    imma_u8_eh_concat_compact_4096_dptrs_kernel<<<unsigned(total_rows), 256, 0, st>>>(
        e, d_h_ptrs, w_enorm, w_hnorm, x_u32, x_scales, x_sums, hc, eps);

    out_cx->x_u32 = x_u32;
    out_cx->x_scales = x_scales;
    out_cx->x_sums = x_sums;
    out_cx->n_in = 4096;
    out_cx->rows = total_rows;
    return true;
}

bool imma_u8_eh_concat_compact_4096_ptrs(const float* e, ImmaEhHPtrs4 h_ptrs,
                                         const float* w_enorm, const float* w_hnorm,
                                         int n_embd, int hc, int rows, float eps,
                                         void* x_scratch, size_t x_scratch_bytes,
                                         void* stream, ImmaCompactX* out_cx) {
    if (!imma_musa_u8_eh_compact_enabled()) return false;
    if (!e || !w_enorm || !w_hnorm || !x_scratch || !stream || !out_cx) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1 || rows > 4) return false;
    for (int k = 0; k < rows; ++k) {
        if (!h_ptrs.p[k]) return false;
    }
    const int total_rows = rows * hc;
    if (total_rows < 1 || total_rows > 32) return false;

    const size_t need = imma_compact_x_bytes(4096, total_rows);
    if (need == 0 || need > x_scratch_bytes) return false;

    const size_t codes_b = imma_align16(size_t(total_rows) * 4096u);
    const size_t scales_b = imma_align16(size_t(total_rows) * sizeof(float));
    auto* base = static_cast<uint8_t*>(x_scratch);
    auto* x_u32 = reinterpret_cast<uint32_t*>(base);
    auto* x_scales = reinterpret_cast<float*>(base + codes_b);
    auto* x_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
    auto st = static_cast<cudaStream_t>(stream);

    imma_u8_eh_concat_compact_4096_ptrs_kernel<<<unsigned(total_rows), 256, 0, st>>>(
        e, h_ptrs, w_enorm, w_hnorm, x_u32, x_scales, x_sums, hc, eps);

    out_cx->x_u32 = x_u32;
    out_cx->x_scales = x_scales;
    out_cx->x_sums = x_sums;
    out_cx->n_in = 4096;
    out_cx->rows = total_rows;
    return true;
}

// ============================================================================
// Wave X71 (Item 2a): Template-isolated N_TILE=8 128-CTA GR down_prequant prototype
// - Splits N_TILE=16 into two N_TILE=8 CTAs (34x4=136 CTA for n_act=260, 18x4=72 CTA for n_act=132).
// - Keeps EXACT partials[(ri*4+ks)*n_out_padded + col] layout (0 changes to finish_lo_quant).
// - 0-atomic, 0-shfl, static SMEM <= 2,304 B (<= 2,560 B budget), tail OOB guard on n_out_padded.
// - Default OFF + fail-closed via musa_gr_down_128cta_tile (does NOT alter default dispatch).
// ============================================================================
bool imma_gr_down_128cta_tile_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

static bool imma_gr_down_t8_prefetch_enabled() noexcept {
    return false;
}

template <int R, bool IS_U4, bool PREFETCH = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_128cta_tile_rN_kernel(const uint4* __restrict__ w,
                                             const uint32_t* __restrict__ seg_u32,
                                             const float* __restrict__ seg_sc,
                                             const uint32_t* __restrict__ seg_su,
                                             float* __restrict__ partials,
                                             int n_in, int n_out_padded, int rows) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    const int sub_g8 = int(blockIdx.x);   // 0..(2 * ((n_act+15)/16) - 1)
    const int ks = int(blockIdx.y);       // 0..3
    const int tid = int(threadIdx.x);     // 0..255
    const int sub_g16 = sub_g8 >> 1;
    const int half = sub_g8 & 1;
    const int b64 = sub_g16 >> 2;
    const int sub = sub_g16 & 3;
    const int lane32 = tid & 31;
    const int row8 = lane32 >> 2;         // 0..7
    const int k4 = lane32 & 3;            // 0..3
    const int lane64 = (half * 8 + row8) * 4 + k4;
    const int k_sub = tid >> 5;           // 0..7

    __shared__ union {
        uint32_t x_u32[512];
        unsigned int ra[R][64];
    } sbuf;
    __shared__ unsigned int sr_w[64];
    static_assert(sizeof(sbuf) + sizeof(sr_w) <= 2560u,
                  "imma_gr_down_prequant_128cta_tile_rN_kernel static SMEM exceeds 2560 B");

    const uint32_t* seg_base = seg_u32 + size_t(ks) * 8u * 512u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sbuf.x_u32[tid]       = (0 < rows) ? seg_base[size_t(off)]        : 0x80808080u;
            sbuf.x_u32[256 + tid] = (1 < rows) ? seg_base[512u + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 3 || R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sbuf.x_u32[ri * 128 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sbuf.x_u32[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sbuf.x_u32[ri * 64 + wi]       = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sbuf.x_u32[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };

    constexpr int kStride = (R == 2) ? 256 : ((R == 3 || R == 4) ? 128 : 64);
    constexpr int kPasses = (R == 2) ? 2 : ((R == 3 || R == 4) ? 4 : 8);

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
            if constexpr (R >= 3) acc2 = __dp4a(lo, xp0[2 * kStride], acc2);
            if constexpr (R >= 4) acc3 = __dp4a(lo, xp0[3 * kStride], acc3);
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
            if constexpr (R >= 3) acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
            if constexpr (R >= 4) acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
            if constexpr (R == 8) {
                acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
                acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
                acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
                acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
            }
            wsum = __dp4a(hi, 0x01010101u, wsum);
        };
        auto prefetch_chunk = [&](int p, uint32_t& n0, uint32_t& n1) {
            if constexpr (R == 2) {
                const int off = p * 256 + tid;
                n0 = (0 < rows) ? seg_base[size_t(off)]        : 0x80808080u;
                n1 = (1 < rows) ? seg_base[512u + size_t(off)] : 0x80808080u;
            } else if constexpr (R == 3 || R == 4) {
                const int ri = tid >> 7;
                const int wi = tid & 127;
                const int off = p * 128 + wi;
                n0 = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
                n1 = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
            } else {
                const int ri = tid >> 6;
                const int wi = tid & 63;
                const int off = p * 64 + wi;
                n0 = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
                n1 = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
            }
        };
        auto store_chunk = [&](uint32_t n0, uint32_t n1) {
            if constexpr (R == 2) {
                sbuf.x_u32[tid]       = n0;
                sbuf.x_u32[256 + tid] = n1;
            } else if constexpr (R == 3 || R == 4) {
                const int ri = tid >> 7;
                const int wi = tid & 127;
                sbuf.x_u32[ri * 128 + wi]       = n0;
                sbuf.x_u32[(ri + 2) * 128 + wi] = n1;
            } else {
                const int ri = tid >> 6;
                const int wi = tid & 63;
                sbuf.x_u32[ri * 64 + wi]       = n0;
                sbuf.x_u32[(ri + 4) * 64 + wi] = n1;
            }
        };
        if constexpr (PREFETCH) {
            const uint4* wp_p = wp;
            const size_t kp_stride = size_t(k_p) * 256u;
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
                uint32_t n0 = 0x80808080u, n1 = 0x80808080u;
                if (p + 1 < kPasses) prefetch_chunk(p + 1, n0, n1);
                const uint4* wp_cur = wp_p;
                uint4 w_cur = (k_sub < k_p) ? *wp_cur : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 w_nxt = (kt + 8 < k_p) ? wp_cur[2048u] : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t* xp0 = sbuf.x_u32 + kt * 32 + k4;
                    dp_u4_w(w_cur.x, xp0 + 0);
                    dp_u4_w(w_cur.y, xp0 + 8);
                    dp_u4_w(w_cur.z, xp0 + 16);
                    dp_u4_w(w_cur.w, xp0 + 24);
                    w_cur = w_nxt;
                    wp_cur += 2048u;
                }
                wp_p += kp_stride;
                if (p + 1 < kPasses) {
                    __syncthreads();
                    store_chunk(n0, n1);
                    __syncthreads();
                }
            }
        } else {
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
                    const uint32_t* xp0 = sbuf.x_u32 + kt * 32 + k4;
                    dp_u4_w(wv.x, xp0 + 0);
                    dp_u4_w(wv.y, xp0 + 8);
                    dp_u4_w(wv.z, xp0 + 16);
                    dp_u4_w(wv.w, xp0 + 24);
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(p + 1);
                    __syncthreads();
                }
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
            if constexpr (R >= 3) acc2 = __dp4a(ww, xp0[2 * kStride], acc2);
            if constexpr (R >= 4) acc3 = __dp4a(ww, xp0[3 * kStride], acc3);
            if constexpr (R == 8) {
                acc4 = __dp4a(ww, xp0[4 * kStride], acc4);
                acc5 = __dp4a(ww, xp0[5 * kStride], acc5);
                acc6 = __dp4a(ww, xp0[6 * kStride], acc6);
                acc7 = __dp4a(ww, xp0[7 * kStride], acc7);
            }
            wsum = __dp4a(ww, 0x01010101u, wsum);
        };
        auto prefetch_chunk = [&](int p, uint32_t& n0, uint32_t& n1) {
            if constexpr (R == 2) {
                const int off = p * 256 + tid;
                n0 = (0 < rows) ? seg_base[size_t(off)]        : 0x80808080u;
                n1 = (1 < rows) ? seg_base[512u + size_t(off)] : 0x80808080u;
            } else if constexpr (R == 3 || R == 4) {
                const int ri = tid >> 7;
                const int wi = tid & 127;
                const int off = p * 128 + wi;
                n0 = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
                n1 = (ri + 2 < rows) ? seg_base[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
            } else {
                const int ri = tid >> 6;
                const int wi = tid & 63;
                const int off = p * 64 + wi;
                n0 = (ri < rows)     ? seg_base[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
                n1 = (ri + 4 < rows) ? seg_base[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
            }
        };
        auto store_chunk = [&](uint32_t n0, uint32_t n1) {
            if constexpr (R == 2) {
                sbuf.x_u32[tid]       = n0;
                sbuf.x_u32[256 + tid] = n1;
            } else if constexpr (R == 3 || R == 4) {
                const int ri = tid >> 7;
                const int wi = tid & 127;
                sbuf.x_u32[ri * 128 + wi]       = n0;
                sbuf.x_u32[(ri + 2) * 128 + wi] = n1;
            } else {
                const int ri = tid >> 6;
                const int wi = tid & 63;
                sbuf.x_u32[ri * 64 + wi]       = n0;
                sbuf.x_u32[(ri + 4) * 64 + wi] = n1;
            }
        };
        if constexpr (PREFETCH) {
            const uint4* wp_p = wp;
            const size_t kp_stride = size_t(k_p) * 256u;
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
                uint32_t n0 = 0x80808080u, n1 = 0x80808080u;
                if (p + 1 < kPasses) prefetch_chunk(p + 1, n0, n1);
                const uint4* wp_cur = wp_p;
                uint4 w_cur = (k_sub < k_p) ? *wp_cur : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 w_nxt = (kt + 8 < k_p) ? wp_cur[2048u] : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t* xp0 = sbuf.x_u32 + kt * 16 + k4;
                    dp_u8_w(w_cur.x, xp0 + 0);
                    dp_u8_w(w_cur.y, xp0 + 4);
                    dp_u8_w(w_cur.z, xp0 + 8);
                    dp_u8_w(w_cur.w, xp0 + 12);
                    w_cur = w_nxt;
                    wp_cur += 2048u;
                }
                wp_p += kp_stride;
                if (p + 1 < kPasses) {
                    __syncthreads();
                    store_chunk(n0, n1);
                    __syncthreads();
                }
            }
        } else {
#pragma unroll 1
            for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
                for (int kt = k_sub; kt < k_p; kt += 8) {
                    const uint4 wv = wp[size_t(p * k_p + kt - k_sub) * 256u];
                    const uint32_t* xp0 = sbuf.x_u32 + kt * 16 + k4;
                    dp_u8_w(wv.x, xp0 + 0);
                    dp_u8_w(wv.y, xp0 + 4);
                    dp_u8_w(wv.z, xp0 + 8);
                    dp_u8_w(wv.w, xp0 + 12);
                }
                if (p + 1 < kPasses) {
                    __syncthreads();
                    load_chunk(p + 1);
                    __syncthreads();
                }
            }
        }
    }

    __syncthreads(); // WAR barrier before reusing sbuf.x_u32[512] for 0-shfl 4-lane reductions.
    imma_reduce4_u32_pair_smem(acc0, acc1, sbuf.x_u32);
    if constexpr (R >= 4) { imma_reduce4_u32_pair_smem(acc2, acc3, sbuf.x_u32); }
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sbuf.x_u32);
        imma_reduce4_u32_pair_smem(acc6, acc7, sbuf.x_u32);
    }
    if constexpr (R == 3) { imma_reduce4_u32_smem(acc2, sbuf.x_u32); }
    imma_reduce4_u32_smem(wsum, sbuf.x_u32);

    if (k4 == 0) {
        const int rslot = k_sub * 8 + row8;
        sbuf.ra[0][rslot] = acc0;
        sbuf.ra[1][rslot] = acc1;
        if constexpr (R >= 3) sbuf.ra[2][rslot] = acc2;
        if constexpr (R >= 4) sbuf.ra[3][rslot] = acc3;
        if constexpr (R == 8) {
            sbuf.ra[4][rslot] = acc4;
            sbuf.ra[5][rslot] = acc5;
            sbuf.ra[6][rslot] = acc6;
            sbuf.ra[7][rslot] = acc7;
        }
        sr_w[rslot] = wsum;
    }
    __syncthreads();
    if (tid < 8) {
        const int col = sub_g8 * 8 + tid;
        if (col < n_out_padded) {
            uint32_t ws_u = 0u;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) ws_u += sr_w[kk * 8 + tid];
            const size_t sc_base = size_t(ks) * 8u;
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) dot_u += sbuf.ra[ri][kk * 8 + tid];
                    const uint32_t xsu_r = seg_su[sc_base + size_t(ri)];
                    int32_t sd;
                    if constexpr (IS_U4) {
                        sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                    } else {
                        sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                    }
                    partials[(size_t(ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(col)] =
                        float(sd) * seg_sc[sc_base + size_t(ri)];
                }
            }
        }
    }
}

static void imma_gr_launch_down_128cta_tile(
    const uint4* wd_u4, const uint32_t* seg_u32, const float* seg_sc, const uint32_t* seg_su,
    float* partials, int n_in, int n_pad, int rows, int n_act, bool is_u4, cudaStream_t s) noexcept {
    const dim3 dgrid_t8(unsigned(2 * ((n_act + 15) / 16)), 4u, 1u);
    const bool use_pf = imma_gr_down_t8_prefetch_enabled();
    auto launch = [&](auto tag) {
        constexpr int R = decltype(tag)::value;
        if (is_u4) {
            if (use_pf) {
                imma_gr_down_prequant_128cta_tile_rN_kernel<R, true, true><<<dgrid_t8, 256, 0, s>>>(
                    wd_u4, seg_u32, seg_sc, seg_su, partials, n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_128cta_tile_rN_kernel<R, true, false><<<dgrid_t8, 256, 0, s>>>(
                    wd_u4, seg_u32, seg_sc, seg_su, partials, n_in, n_pad, rows);
            }
        } else {
            if (use_pf) {
                imma_gr_down_prequant_128cta_tile_rN_kernel<R, false, true><<<dgrid_t8, 256, 0, s>>>(
                    wd_u4, seg_u32, seg_sc, seg_su, partials, n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_128cta_tile_rN_kernel<R, false, false><<<dgrid_t8, 256, 0, s>>>(
                    wd_u4, seg_u32, seg_sc, seg_su, partials, n_in, n_pad, rows);
            }
        }
    };
    if (rows >= 5) launch(std::integral_constant<int, 8>{});
    else if (rows >= 4) launch(std::integral_constant<int, 4>{});
    else if (rows == 3) launch(std::integral_constant<int, 3>{});
    else launch(std::integral_constant<int, 2>{});
}

// ============================================================================
// Wave X71 (Item 2b): Standalone Graph horizontal overlap schedule prototype for 2xGR
// - Default OFF + fail-closed via musa_gr_graph_overlap.
// - Preserves prep -> down -> finish -> up as 4 DISTINCT kernel launches (NO register-file merge).
// - Uses cudaEventRecord + cudaStreamWaitEvent only (0-atomic) to fence an independent side
//   branch on aux_stream overlapping low-CTA micro-kernels (prep 8 CTA, finish 2 CTA).
// - Null aux_stream / fork_event / join_event safely fall back to serial main_stream execution.
// ============================================================================
bool imma_gr_graph_overlap_enabled() noexcept {
    return false;
}

ImmaGrOverlapSchedule imma_gr_build_overlap_schedule(
    void* main_stream, void* aux_stream, void* fork_event, void* join_event) noexcept {
    ImmaGrOverlapSchedule sched{};
    sched.main_stream = main_stream;
    sched.aux_stream = aux_stream;
    sched.fork_event = fork_event;
    sched.join_event = join_event;
    const bool handles_ok = (main_stream != nullptr && aux_stream != nullptr &&
                             aux_stream != main_stream &&
                             fork_event != nullptr && join_event != nullptr &&
                             fork_event != join_event);
    if (imma_gr_graph_overlap_enabled() && handles_ok) {
        sched.use_aux_overlap = true;
        sched.serial_fallback = false;
    } else {
        sched.use_aux_overlap = false;
        sched.serial_fallback = true;
    }
    return sched;
}

bool imma_gr_dispatch_overlap_schedule(
    const ImmaGrOverlapSchedule& sched,
    ImmaGrStageFn prep_fn,
    ImmaGrStageFn down_fn,
    ImmaGrStageFn finish_fn,
    ImmaGrStageFn up_fn,
    ImmaGrStageFn side_fn,
    void* ctx) noexcept {
    if (!sched.main_stream || !prep_fn || !down_fn || !finish_fn || !up_fn) {
        return false;
    }
    if (sched.use_aux_overlap && side_fn && sched.aux_stream &&
        sched.fork_event && sched.join_event) {
        auto main_s = static_cast<cudaStream_t>(sched.main_stream);
        auto aux_s = static_cast<cudaStream_t>(sched.aux_stream);
        auto fork_e = static_cast<cudaEvent_t>(sched.fork_event);
        auto join_e = static_cast<cudaEvent_t>(sched.join_event);
        cudaEventRecord(fork_e, main_s);
        cudaStreamWaitEvent(aux_s, fork_e, 0u);
        prep_fn(sched.main_stream, ctx);
        side_fn(sched.aux_stream, ctx);
        cudaEventRecord(join_e, aux_s);
        down_fn(sched.main_stream, ctx);
        finish_fn(sched.main_stream, ctx);
        cudaStreamWaitEvent(main_s, join_e, 0u);
        up_fn(sched.main_stream, ctx);
        return true;
    }
    prep_fn(sched.main_stream, ctx);
    down_fn(sched.main_stream, ctx);
    finish_fn(sched.main_stream, ctx);
    up_fn(sched.main_stream, ctx);
    if (side_fn) side_fn(sched.main_stream, ctx);
    return true;
}

