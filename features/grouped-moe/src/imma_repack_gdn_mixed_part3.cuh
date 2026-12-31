__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_1pass_4k_r2_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    struct EpSmem {
        uint32_t red[512];
        float sv[2][64];
        uint32_t ba[64];
    };

    __shared__ union {
        uint32_t s_x[1024];
        EpSmem ep_u;
    } sm;
    static_assert(sizeof(sm) == 4096u, "prequant_gdn_conv_1pass_4k_r2 raw SMEM must stay 4,096 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const int ba_start = 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    reinterpret_cast<uint4*>(sm.s_x)[tid] = reinterpret_cast<const uint4*>(x_u32)[tid];
    __syncthreads();

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * 16u * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    unsigned int acc0 = 0u, acc1 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u;

    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.s_x[ko_off], acc0);       acc0 = __dp4a(hi, sm.s_x[ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.s_x[512 + ko_off], acc1); acc1 = __dp4a(hi, sm.s_x[512 + ko_off + 4], acc1);
    };

#pragma unroll 1
    for (int kt = 0; kt < 16; ++kt) {
        const uint4 w_nxt = (kt + 1 < 16) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const int ko = kt * 32 + k4;
        dp_word(w_cur.x, ko + 0);
        dp_word(w_cur.y, ko + 8);
        dp_word(w_cur.z, ko + 16);
        dp_word(w_cur.w, ko + 24);
        w_cur = w_nxt;
    }

    if (do_ba && tid < 32) {
        const int sub_k = tid >> 2;
        const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
#pragma unroll 1
        for (int ch = 0; ch < 4; ++ch) {
            const uint4 bw = bwp[size_t(ch * 8 + sub_k) * 256u];
            const int ko = (ch * 8 + sub_k) * 16 + k4;
            ba0 = __dp4a(bw.x, sm.s_x[ko + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.s_x[ko + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.s_x[ko + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.s_x[ko + 12], ba0);
            ba1 = __dp4a(bw.x, sm.s_x[512 + ko + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.s_x[512 + ko + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.s_x[512 + ko + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.s_x[512 + ko + 12], ba1);
        }
    }

    __syncthreads();
    sm.ep_u.red[tid]       = acc0;
    sm.ep_u.red[256 + tid] = acc1;
    if (do_ba && tid < 32) {
        sm.ep_u.ba[tid]      = ba0;
        sm.ep_u.ba[32 + tid] = ba1;
    }
    __syncthreads();

    if (do_ba && tid == 0 && ba_row < 2 * v_heads) {
        const uint32_t s0 = imma_tree32_sum_u(sm.ep_u.ba);
        const uint32_t s1 = imma_tree32_sum_u(sm.ep_u.ba + 32);
        const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
        const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
        const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
        const float v0 = float(int32_t(s0 - ((wsu + x_sums[0]) << 7) + 2048u * 16384u)) * (ws * x_scales[0]);
        const float v1 = float(int32_t(s1 - ((wsu + x_sums[1]) << 7) + 2048u * 16384u)) * (ws * x_scales[1]);
        if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
            beta_out[size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v0);
            beta_out[size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v1);
#else
            beta_out[size_t(ba_row)] = 1.0f / (1.0f + expf(-v0));
            beta_out[size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-v1));
#endif
        } else {
            const int h = ba_row - v_heads;
            const float dt_h = dt[h];
            const float a_h = a[h];
            const float g0 = v0 + dt_h;
            const float g1 = v1 + dt_h;
#if defined(__MUSA_ARCH__)
            alpha_out[size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g0) * a_h);
            alpha_out[size_t(v_heads) + size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g1) * a_h);
#else
            alpha_out[size_t(h)] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a_h);
            alpha_out[size_t(v_heads) + size_t(h)] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a_h);
#endif
        }
    }

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const uint32_t d0 = (sm.ep_u.red[tid] + sm.ep_u.red[tid + 1]) + (sm.ep_u.red[tid + 2] + sm.ep_u.red[tid + 3]);
            const int o = 256 + tid;
            const uint32_t d1 = (sm.ep_u.red[o] + sm.ep_u.red[o + 1]) + (sm.ep_u.red[o + 2] + sm.ep_u.red[o + 3]);
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            sm.ep_u.sv[0][r64] = float(int32_t(d0 - (wsu << 7) - (x_sums[0] << 3) + (2048u << 10))) * (ws * x_scales[0]);
            sm.ep_u.sv[1][r64] = float(int32_t(d1 - (wsu << 7) - (x_sums[1] << 3) + (2048u << 10))) * (ws * x_scales[1]);
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
            const float* wc = conv_w + size_t(mr) * 4u;
            float* st = past + size_t(mr) * 3u;
            const float s0 = st[0], s1 = st[1], s2 = st[2];
            const float v0 = sm.ep_u.sv[0][col];
            const float v1 = sm.ep_u.sv[1][col];
            const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
            const float sum1 = fmaf(v1, wc[3], fmaf(v0, wc[2], fmaf(s2, wc[1], __fmul_rn(s1, wc[0]))));
            if (snap_past && (snaps & 1u)) {
                float* dst0 = snap_past + size_t(mr) * 3u;
                dst0[0] = s1; dst0[1] = s2; dst0[2] = v0;
            }
            if (snap_past && (snaps & 2u)) {
                const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;
                float* dst1 = snap_past + slot1 + size_t(mr) * 3u;
                dst1[0] = s2; dst1[1] = v0; dst1[2] = v1;
            }
            st[0] = s2; st[1] = v0; st[2] = v1;
#if defined(__MUSA_ARCH__)
            qkv_out[mr] = sum0 * herd::musa_math::sigmoidf_fast(sum0);
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * herd::musa_math::sigmoidf_fast(sum1);
#else
            qkv_out[mr] = sum0 / (1.0f + expf(-sum0));
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 / (1.0f + expf(-sum1));
#endif
        }
    } else if (mr < wqkv_n_out) {
        if (s < 2) qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.ep_u.sv[s][col];
    }
}

// Wave X17-B: Fail-closed opt-in toggle for 0-barrier SLC-direct GDN seqs4 proj kernel (R=4/8).
// S80 ELF/bench verdict: slc<4> V=92 / slc<8> V=124 PRIV=136 (-27% b8, -50% b16) vs orig V=50/58 PRIV=0.
// Default OFF (opt-in via "1"): unset/""/"0" -> false, "1" -> true, any other value aborts (refuse to guess).
static inline bool imma_musa_gdn_slc_direct_enabled() noexcept {
    return false;
}

// Wave X10-B2: 192-CTA zero-tail 0-shfl SFU streaming inline-quant GDN conv kernel for R==2.
// Eliminates 30x/beat fast_quant_compact_u8(2048) drains AND legacy 193-CTA tail/shfl/slow-math bottlenecks
// (SMEM 2,104 B << 2,400 B << 3 KiB, 0-shfl, 0-atomic, 0-LMEM, 100% 0-ULP vs prequant_gdn_conv_r2).
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_inline_gdn_conv_192_0shfl_r2_kernel(
    const float* __restrict__ x,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float red_f[256];
        uint32_t red_u[256];
        float sv[2][64];
    } sm;
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } s_red;
    __shared__ float s_xsc[2];
    __shared__ uint32_t s_xsu[2];
    __shared__ float s_inv[2];
    static_assert(sizeof(sm) + sizeof(s_red) + sizeof(s_xsc) + sizeof(s_xsu) + sizeof(s_inv) <= 2400u,
                  "inline_gdn_conv_192_0shfl_r2 raw SMEM must stay <= 2,400 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    // Pass A: 0-shfl row-wise amax over SLC-hot 2x8 KiB FP32 input.
#pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        const float4* xr = reinterpret_cast<const float4*>(x + size_t(r) * 2048u);
        const float4 v0 = xr[tid];
        const float4 v1 = xr[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        sm.red_f[tid] = am;
        __syncthreads();
        if (tid < 8) {
            const float* p = sm.red_f + tid * 32;
            float m = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) m = fmaxf(m, p[j]);
            s_red.wmax[tid] = m;
        }
        __syncthreads();
        if (tid == 0) {
            const float amax = fmaxf(fmaxf(fmaxf(s_red.wmax[0], s_red.wmax[1]),
                                           fmaxf(s_red.wmax[2], s_red.wmax[3])),
                                     fmaxf(fmaxf(s_red.wmax[4], s_red.wmax[5]),
                                           fmaxf(s_red.wmax[6], s_red.wmax[7])));
            s_xsc[r] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            s_inv[r] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        }
        __syncthreads();
    }

    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;
    uint32_t lsum0 = 0u, lsum1 = 0u;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        const float inv0 = s_inv[0];
        if (inv0 > 0.0f) {
            sm.sx[tid] = pack4_u8_from_f4(reinterpret_cast<const float4*>(x)[off], inv0, lsum0);
        } else {
            sm.sx[tid] = 0x80808080u;
            lsum0 += 4u * 128u;
        }
        const float inv1 = s_inv[1];
        if (inv1 > 0.0f) {
            sm.sx[256 + tid] = pack4_u8_from_f4(reinterpret_cast<const float4*>(x + 2048u)[off], inv1, lsum1);
        } else {
            sm.sx[256 + tid] = 0x80808080u;
            lsum1 += 4u * 128u;
        }
    };

    load_chunk(0);
    __syncthreads();

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u;

    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
    };

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < k_p; ++kt) {
            const uint4 wv = wp[size_t(p * k_p + kt) * 256u];
            const int ko = kt * 32 + k4;
            dp_word(wv.x, ko + 0);
            asm volatile("" ::: "memory");
            dp_word(wv.y, ko + 8);
            asm volatile("" ::: "memory");
            dp_word(wv.z, ko + 16);
            asm volatile("" ::: "memory");
            dp_word(wv.w, ko + 24);
        }
        if (do_ba && tid < 32) {
            const int sub_k = tid >> 2;
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
            uint4 bw = bwp[size_t(p * 16 + sub_k) * 256u];
            const int ko0 = sub_k * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko0 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko0 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko0 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko0 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko0 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko0 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko0 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko0 + 12], ba1);
            asm volatile("" ::: "memory");
            bw = bwp[size_t(p * 16 + 8 + sub_k) * 256u];
            const int ko1 = (8 + sub_k) * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko1 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko1 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko1 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko1 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko1 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko1 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko1 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko1 + 12], ba1);
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads(); // WAR barrier before reducing lsum0/lsum1 in sm.red_u.
    auto reduce_lsum = [&](uint32_t lv, int r_dst) {
        sm.red_u[tid] = lv;
        __syncthreads();
        if (tid < 8) {
            const uint32_t* p = sm.red_u + tid * 32;
            uint32_t su = 0u;
#pragma unroll
            for (int j = 0; j < 32; ++j) su += p[j];
            s_red.wsum[tid] = su;
        }
        __syncthreads();
        if (tid == 0) {
            s_xsu[r_dst] = ((s_red.wsum[0] + s_red.wsum[1]) + (s_red.wsum[2] + s_red.wsum[3]))
                         + ((s_red.wsum[4] + s_red.wsum[5]) + (s_red.wsum[6] + s_red.wsum[7]));
        }
        __syncthreads();
    };
    reduce_lsum(lsum0, 0);
    reduce_lsum(lsum1, 1);

    if (do_ba) {
        if (tid < 32) {
            sm.sx[tid] = ba0;
            sm.sx[32 + tid] = ba1;
        }
        __syncthreads();
        if (tid == 0 && ba_row < 2 * v_heads) {
            ba0 = imma_tree32_sum_u(sm.sx);
            ba1 = imma_tree32_sum_u(sm.sx + 32);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float v0 = float(int32_t(ba0 - ((wsu + s_xsu[0]) << 7) + 2048u * 16384u)) * (ws * s_xsc[0]);
            const float v1 = float(int32_t(ba1 - ((wsu + s_xsu[1]) << 7) + 2048u * 16384u)) * (ws * s_xsc[1]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v0);
                beta_out[size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v1);
#else
                beta_out[size_t(ba_row)] = 1.0f / (1.0f + expf(-v0));
                beta_out[size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-v1));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float dt_h = dt[h];
                const float a_h = a[h];
                const float g0 = v0 + dt_h;
                const float g1 = v1 + dt_h;
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g0) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g1) * a_h);
#else
                alpha_out[size_t(h)] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a_h);
#endif
            }
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (s_xsu[0] << 3) + (2048u << 10))) * (ws * s_xsc[0]);
            sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (s_xsu[1] << 3) + (2048u << 10))) * (ws * s_xsc[1]);
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
            const float* wc = conv_w + size_t(mr) * 4u;
            float* st = past + size_t(mr) * 3u;
            const float s0 = st[0], s1 = st[1], s2 = st[2];
            const float v0 = sm.sv[0][col];
            const float v1 = sm.sv[1][col];
            const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
            const float sum1 = fmaf(v1, wc[3], fmaf(v0, wc[2], fmaf(s2, wc[1], __fmul_rn(s1, wc[0]))));
            if (snap_past && (snaps & 1u)) {
                float* dst0 = snap_past + size_t(mr) * 3u;
                dst0[0] = s1; dst0[1] = s2; dst0[2] = v0;
            }
            if (snap_past && (snaps & 2u)) {
                const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;
                float* dst1 = snap_past + slot1 + size_t(mr) * 3u;
                dst1[0] = s2; dst1[1] = v0; dst1[2] = v1;
            }
            st[0] = s2; st[1] = v0; st[2] = v1;
#if defined(__MUSA_ARCH__)
            qkv_out[mr] = sum0 * herd::musa_math::sigmoidf_fast(sum0);
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * herd::musa_math::sigmoidf_fast(sum1);
#else
            qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
#endif
        }
    } else if (mr < wqkv_n_out) {
        if (s < 2) {
            qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
        }
    }
}

// Wave CDM-9E (E1) + Wave CDM-15C: Prequantized 2-row single-seq 192-CTA full-wave (6x32MP, zero tail wave!)
// fused GDN U4 wqkv_gate + LPT-piggybacked U8 beta_alpha + 0-ULP fmaf causal conv4 + SiLU + arbitrary snaps mask.
// Piggybacks 64 ba rows onto the lightest z-only CTAs (z_start = conv_dim>>6, fallback 0), Warp-0 32T serial 2xuint4
// + 5-step __shfl_xor_sync, preserving exact 2,048 B SMEM and <= 48 VGPR (4-CTA/MP).
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float sv[2][64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "prequant_gdn_conv_r2 raw SMEM must stay <= 2,048 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    // LPT piggyback: place ba rows on the lightest z-only CTAs (blk >= conv_dim>>6) when they fit.
    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        sm.sx[tid]       = x_u32[size_t(off)];
        sm.sx[256 + tid] = x_u32[512u + size_t(off)];
    };

    load_chunk(0);
    __syncthreads();

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    unsigned int acc0 = 0u, acc1 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u;

    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
    };

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < k_p; ++kt) {
            const int kt_nxt = p * k_p + kt + 1;
            const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
        if (do_ba && tid < 32) {
            // Warp-0 (32 threads): serially reuse ONE live uint4 register across 2 tiles/pass
            // covering all 16 k64 tiles x 4 lanes = 64 uint4s for 1 row of U8 beta_alpha per pass.
            const int sub_k = tid >> 2; // 0..7
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
            uint4 bw = bwp[size_t(p * 16 + sub_k) * 256u];
            const int ko0 = sub_k * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko0 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko0 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko0 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko0 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko0 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko0 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko0 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko0 + 12], ba1);
            asm volatile("" ::: "memory");
            bw = bwp[size_t(p * 16 + 8 + sub_k) * 256u];
            const int ko1 = (8 + sub_k) * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko1 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko1 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko1 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko1 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko1 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko1 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko1 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko1 + 12], ba1);
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // WAR barrier: all threads finished reading sm.sx before reusing sm.sx for 0-shuffle reductions.
    __syncthreads();

    // Complete piggybacked U8 beta_alpha row before wqkv epilogue so ba live-range never overlaps conv4/z!
    // do_ba is CTA-uniform so all 256 threads enter/exit together for convergent SMEM barriers.
    if (do_ba) {
        if (tid < 32) {
            sm.sx[tid] = ba0;
            sm.sx[32 + tid] = ba1;
        }
        __syncthreads();
        if (tid == 0 && ba_row < 2 * v_heads) {
            ba0 = imma_tree32_sum_u(sm.sx);
            ba1 = imma_tree32_sum_u(sm.sx + 32);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float v0 = float(int32_t(ba0 - ((wsu + x_sums[0]) << 7) + 2048u * 16384u)) * (ws * x_scales[0]);
            const float v1 = float(int32_t(ba1 - ((wsu + x_sums[1]) << 7) + 2048u * 16384u)) * (ws * x_scales[1]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v0);
                beta_out[size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v1);
#else
                beta_out[size_t(ba_row)] = 1.0f / (1.0f + expf(-v0));
                beta_out[size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-v1));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float dt_h = dt[h];
                const float a_h = a[h];
                const float g0 = v0 + dt_h;
                const float g1 = v1 + dt_h;
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g0) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g1) * a_h);
#else
                alpha_out[size_t(h)] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a_h);
#endif
            }
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            const uint32_t xsu0 = x_sums[0];
            const uint32_t xsu1 = x_sums[1];
            sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * x_scales[0]);
            sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * x_scales[1]);
        }
    }
    __syncthreads();

    // Parallel epilogue (s = tid >> 6 in 0..3, col = tid & 63): exact 0-ULP parity with serp_r2_kernel.
    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
            const float* wc = conv_w + size_t(mr) * 4u;
            float* st = past + size_t(mr) * 3u;
            const float s0 = st[0], s1 = st[1], s2 = st[2];
            const float v0 = sm.sv[0][col];
            const float v1 = sm.sv[1][col];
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
#if defined(__MUSA_ARCH__)
            qkv_out[mr] = sum0 * herd::musa_math::sigmoidf_fast(sum0);
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * herd::musa_math::sigmoidf_fast(sum1);
#else
            qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
#endif
        }
    } else if (mr < wqkv_n_out) {
        if (s < 2) {
            qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
        }
    }
}

// Wave X99: Standalone O-24 SMEM pre-reduction clone of the 42V prequant R2 body.
// The 16 disjoint integer part sums are reduced once into standard row sums before load_chunk,
// so the GEMV and both epilogues retain the prequant kernel's standard x_sums semantics.
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_smemred_r2_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_part_sums,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float sv[2][64];
    } sm;
    __shared__ uint32_t s_xsu[2];
    static_assert(sizeof(sm) == 2048u, "prequant_gdn_conv_smemred_r2 union SMEM must stay 2,048 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    // Pre-reduce x_part_sums[2][16] in the still-unused code union. The final
    // barrier is required before load_chunk overwrites sm.sx with packed codes.
    if (tid < 32) {
        sm.sx[tid] = x_part_sums[tid];
    }
    __syncthreads();
    if (tid < 16) {
        const int pidx = ((tid & 8) ? 16 : 0) + (tid & 7);
        sm.sx[pidx] += sm.sx[pidx + 8];
    }
    __syncthreads();
    if (tid < 2) {
        const uint32_t* sp = sm.sx + tid * 16;
        uint32_t su = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) su += sp[i];
        s_xsu[tid] = su;
    }
    __syncthreads();

    // LPT piggyback: place ba rows on the lightest z-only CTAs (blk >= conv_dim>>6) when they fit.
    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        sm.sx[tid]       = x_u32[size_t(off)];
        sm.sx[256 + tid] = x_u32[512u + size_t(off)];
    };

    load_chunk(0);
    __syncthreads();

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    unsigned int acc0 = 0u, acc1 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u;

    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
    };

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < k_p; ++kt) {
            const int kt_nxt = p * k_p + kt + 1;
            const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
        if (do_ba && tid < 32) {
            const int sub_k = tid >> 2;
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
            uint4 bw = bwp[size_t(p * 16 + sub_k) * 256u];
            const int ko0 = sub_k * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko0 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko0 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko0 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko0 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko0 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko0 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko0 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko0 + 12], ba1);
            asm volatile("" ::: "memory");
            bw = bwp[size_t(p * 16 + 8 + sub_k) * 256u];
            const int ko1 = (8 + sub_k) * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko1 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko1 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko1 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko1 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko1 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko1 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko1 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko1 + 12], ba1);
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads();

    if (do_ba) {
        if (tid < 32) {
            sm.sx[tid] = ba0;
            sm.sx[32 + tid] = ba1;
        }
        __syncthreads();
        if (tid == 0 && ba_row < 2 * v_heads) {
            ba0 = imma_tree32_sum_u(sm.sx);
            ba1 = imma_tree32_sum_u(sm.sx + 32);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float v0 = float(int32_t(ba0 - ((wsu + s_xsu[0]) << 7) + 2048u * 16384u)) * (ws * x_scales[0]);
            const float v1 = float(int32_t(ba1 - ((wsu + s_xsu[1]) << 7) + 2048u * 16384u)) * (ws * x_scales[1]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v0);
                beta_out[size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v1);
#else
                beta_out[size_t(ba_row)] = 1.0f / (1.0f + expf(-v0));
                beta_out[size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-v1));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float dt_h = dt[h];
                const float a_h = a[h];
                const float g0 = v0 + dt_h;
                const float g1 = v1 + dt_h;
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g0) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g1) * a_h);
#else
                alpha_out[size_t(h)] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a_h);
#endif
            }
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            const uint32_t xsu0 = s_xsu[0];
            const uint32_t xsu1 = s_xsu[1];
            sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * x_scales[0]);
            sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * x_scales[1]);
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
            const float* wc = conv_w + size_t(mr) * 4u;
            float* st = past + size_t(mr) * 3u;
            const float s0 = st[0], s1 = st[1], s2 = st[2];
            const float v0 = sm.sv[0][col];
            const float v1 = sm.sv[1][col];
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
#if defined(__MUSA_ARCH__)
            qkv_out[mr] = sum0 * herd::musa_math::sigmoidf_fast(sum0);
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * herd::musa_math::sigmoidf_fast(sum1);
#else
            qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
#endif
        }
    } else if (mr < wqkv_n_out) {
        if (s < 2) {
            qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
        }
    }
}

// Wave X99: Standalone O-24 partial-amax consumer-self-quant clone of the 42V prequant R2 body.
// GR_up supplies exact disjoint partial row maxima, so this kernel removes both the standalone
// fast_quant launch and the redundant full-row amax pass, packs the same standard U8 codes in
// registers, and locally reduces standard row sums for the otherwise unchanged epilogue.
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_pmax_inline_gdn_conv_r2_kernel(
    const float* __restrict__ x,
    const float* __restrict__ partial_amax,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float sf[512];
        float sv[2][64];
    } sm;
    __shared__ float s_xsc[2];
    __shared__ float s_inv[2];
    __shared__ uint32_t s_xsu[2];
    __shared__ uint32_t s_psum[128];
    static_assert(sizeof(sm) + sizeof(s_xsc) + sizeof(s_inv) + sizeof(s_xsu) + sizeof(s_psum) == 2584u,
                  "pmax_inline_gdn_conv_r2 raw SMEM layout must stay 2,584 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    // partial_amax is [2][128]. Reduce both rows concurrently without reading x.
    if (tid < 32) {
        const float4* pm4 = reinterpret_cast<const float4*>(partial_amax);
        const int idx = (tid >> 4) * 32 + (tid & 15) * 2;
        const float4 p0 = pm4[idx];
        const float4 p1 = pm4[idx + 1];
        float m = fmaxf(fmaxf(p0.x, p0.y), fmaxf(p0.z, p0.w));
        m = fmaxf(m, fmaxf(fmaxf(p1.x, p1.y), fmaxf(p1.z, p1.w)));
        sm.sf[tid] = m;
    }
    __syncthreads();
    if (tid < 16) {
        const int pidx = ((tid & 8) ? 16 : 0) + (tid & 7);
        sm.sf[pidx] = fmaxf(sm.sf[pidx], sm.sf[pidx + 8]);
    }
    __syncthreads();
    if (tid < 2) {
        const float* pm = sm.sf + tid * 16;
        float row_amax = pm[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) row_amax = fmaxf(row_amax, pm[i]);
        s_xsc[tid] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        s_inv[tid] = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    }
    __syncthreads();

    // LPT piggyback: place ba rows on the lightest z-only CTAs (blk >= conv_dim>>6) when they fit.
    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;
    uint32_t lsum0 = 0u, lsum1 = 0u;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        const float inv0 = s_inv[0];
        if (inv0 > 0.0f) {
            sm.sx[tid] = pack4_u8_from_f4(reinterpret_cast<const float4*>(x)[off], inv0, lsum0);
        } else {
            sm.sx[tid] = 0x80808080u;
            lsum0 += 4u * 128u;
        }
        const float inv1 = s_inv[1];
        if (inv1 > 0.0f) {
            sm.sx[256 + tid] = pack4_u8_from_f4(reinterpret_cast<const float4*>(x + 2048u)[off], inv1, lsum1);
        } else {
            sm.sx[256 + tid] = 0x80808080u;
            lsum1 += 4u * 128u;
        }
    };

    load_chunk(0);
    __syncthreads();

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    unsigned int acc0 = 0u, acc1 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u;

    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.sx[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.sx[1 * kStride + ko_off + 4], acc1);
    };

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < k_p; ++kt) {
            const int kt_nxt = p * k_p + kt + 1;
            const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
        if (do_ba && tid < 32) {
            const int sub_k = tid >> 2; // 0..7
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
            uint4 bw = bwp[size_t(p * 16 + sub_k) * 256u];
            const int ko0 = sub_k * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko0 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko0 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko0 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko0 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko0 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko0 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko0 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko0 + 12], ba1);
            asm volatile("" ::: "memory");
            bw = bwp[size_t(p * 16 + 8 + sub_k) * 256u];
            const int ko1 = (8 + sub_k) * 16 + k4;
            ba0 = __dp4a(bw.x, sm.sx[0 * kStride + ko1 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.sx[0 * kStride + ko1 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.sx[0 * kStride + ko1 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.sx[0 * kStride + ko1 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.sx[1 * kStride + ko1 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.sx[1 * kStride + ko1 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.sx[1 * kStride + ko1 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.sx[1 * kStride + ko1 + 12], ba1);
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // Reduce both standard integer row sums locally; this barrier also guards sx reuse.
    __syncthreads();
    sm.sx[tid] = lsum0;
    sm.sx[256 + tid] = lsum1;
    __syncthreads();
    if (tid < 64) {
        const int base = tid * 4;
        const uint32_t su0 = (sm.sx[base] + sm.sx[base + 1]) + (sm.sx[base + 2] + sm.sx[base + 3]);
        const uint32_t su1 = (sm.sx[256 + base] + sm.sx[256 + base + 1]) +
                             (sm.sx[256 + base + 2] + sm.sx[256 + base + 3]);
        s_psum[tid] = su0;
        s_psum[64 + tid] = su1;
    }
    __syncthreads();
    if (tid < 2) {
        const uint32_t* sp = s_psum + tid * 64;
        uint32_t su = 0u;
#pragma unroll
        for (int i = 0; i < 64; ++i) su += sp[i];
        s_xsu[tid] = su;
    }
    __syncthreads();

    if (do_ba) {
        if (tid < 32) {
            sm.sx[tid] = ba0;
            sm.sx[32 + tid] = ba1;
        }
        __syncthreads();
        if (tid == 0 && ba_row < 2 * v_heads) {
            ba0 = imma_tree32_sum_u(sm.sx);
            ba1 = imma_tree32_sum_u(sm.sx + 32);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float v0 = float(int32_t(ba0 - ((wsu + s_xsu[0]) << 7) + 2048u * 16384u)) * (ws * s_xsc[0]);
            const float v1 = float(int32_t(ba1 - ((wsu + s_xsu[1]) << 7) + 2048u * 16384u)) * (ws * s_xsc[1]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v0);
                beta_out[size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v1);
#else
                beta_out[size_t(ba_row)] = 1.0f / (1.0f + expf(-v0));
                beta_out[size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-v1));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float dt_h = dt[h];
                const float a_h = a[h];
                const float g0 = v0 + dt_h;
                const float g1 = v1 + dt_h;
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g0) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g1) * a_h);
#else
                alpha_out[size_t(h)] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a_h);
#endif
            }
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            const uint32_t xsu0 = s_xsu[0];
            const uint32_t xsu1 = s_xsu[1];
            sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * s_xsc[0]);
            sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * s_xsc[1]);
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
            const float* wc = conv_w + size_t(mr) * 4u;
            float* st = past + size_t(mr) * 3u;
            const float s0 = st[0], s1 = st[1], s2 = st[2];
            const float v0 = sm.sv[0][col];
            const float v1 = sm.sv[1][col];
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
#if defined(__MUSA_ARCH__)
            qkv_out[mr] = sum0 * herd::musa_math::sigmoidf_fast(sum0);
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * herd::musa_math::sigmoidf_fast(sum1);
#else
            qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
#endif
        }
    } else if (mr < wqkv_n_out) {
        if (s < 2) {
            qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
        }
    }
}

// Wave X94 (Campaign 2A-PMAX): Standalone O-24 clone of imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel
// consuming 16-way x_part_sums[2][16] in epilogue (0-ULP, 0 extra main-loop VGPR, <= 44V).
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_pxsum_r2_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_part_sums,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t xbuf[512];
        float vbuf[2][64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "prequant_gdn_conv_pxsum_r2 raw SMEM must stay <= 2,048 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    constexpr int kStride = 256;
    constexpr int kPasses = 2;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        sm.xbuf[tid]       = x_u32[size_t(off)];
        sm.xbuf[256 + tid] = x_u32[512u + size_t(off)];
    };

    load_chunk(0);
    __syncthreads();

    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
    unsigned int acc0 = 0u, acc1 = 0u;
    unsigned int ba0 = 0u, ba1 = 0u;

    auto dp_word = [&](uint32_t ww, int ko_off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.xbuf[0 * kStride + ko_off], acc0); acc0 = __dp4a(hi, sm.xbuf[0 * kStride + ko_off + 4], acc0);
        acc1 = __dp4a(lo, sm.xbuf[1 * kStride + ko_off], acc1); acc1 = __dp4a(hi, sm.xbuf[1 * kStride + ko_off + 4], acc1);
    };

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < k_p; ++kt) {
            const int kt_nxt = p * k_p + kt + 1;
            const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int ko = kt * 32 + k4;
            dp_word(w_cur.x, ko + 0);
            dp_word(w_cur.y, ko + 8);
            dp_word(w_cur.z, ko + 16);
            dp_word(w_cur.w, ko + 24);
            w_cur = w_nxt;
        }
        if (do_ba && tid < 32) {
            const int sub_k = tid >> 2;
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4);
            uint4 bw = bwp[size_t(p * 16 + sub_k) * 256u];
            const int ko0 = sub_k * 16 + k4;
            ba0 = __dp4a(bw.x, sm.xbuf[0 * kStride + ko0 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.xbuf[0 * kStride + ko0 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.xbuf[0 * kStride + ko0 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.xbuf[0 * kStride + ko0 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.xbuf[1 * kStride + ko0 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.xbuf[1 * kStride + ko0 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.xbuf[1 * kStride + ko0 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.xbuf[1 * kStride + ko0 + 12], ba1);
            asm volatile("" ::: "memory");
            bw = bwp[size_t(p * 16 + 8 + sub_k) * 256u];
            const int ko1 = (8 + sub_k) * 16 + k4;
            ba0 = __dp4a(bw.x, sm.xbuf[0 * kStride + ko1 + 0],  ba0);
            ba0 = __dp4a(bw.y, sm.xbuf[0 * kStride + ko1 + 4],  ba0);
            ba0 = __dp4a(bw.z, sm.xbuf[0 * kStride + ko1 + 8],  ba0);
            ba0 = __dp4a(bw.w, sm.xbuf[0 * kStride + ko1 + 12], ba0);
            ba1 = __dp4a(bw.x, sm.xbuf[1 * kStride + ko1 + 0],  ba1);
            ba1 = __dp4a(bw.y, sm.xbuf[1 * kStride + ko1 + 4],  ba1);
            ba1 = __dp4a(bw.z, sm.xbuf[1 * kStride + ko1 + 8],  ba1);
            ba1 = __dp4a(bw.w, sm.xbuf[1 * kStride + ko1 + 12], ba1);
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads();

    if (do_ba) {
        if (tid < 32) {
            sm.xbuf[tid] = ba0;
            sm.xbuf[32 + tid] = ba1;
        }
        __syncthreads();
        if (tid == 0 && ba_row < 2 * v_heads) {
            ba0 = imma_tree32_sum_u(sm.xbuf);
            ba1 = imma_tree32_sum_u(sm.xbuf + 32);
            uint32_t xsu0 = 0u, xsu1 = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                xsu0 += x_part_sums[i];
                xsu1 += x_part_sums[16 + i];
        }
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float v0 = float(int32_t(ba0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * x_scales[0]);
            const float v1 = float(int32_t(ba1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * x_scales[1]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v0);
                beta_out[size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(v1);
#else
                beta_out[size_t(ba_row)] = 1.0f / (1.0f + expf(-v0));
                beta_out[size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-v1));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float dt_h = dt[h];
                const float a_h = a[h];
                const float g0 = v0 + dt_h;
                const float g1 = v1 + dt_h;
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g0) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g1) * a_h);
#else
                alpha_out[size_t(h)] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a_h);
                alpha_out[size_t(v_heads) + size_t(h)] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a_h);
#endif
    }
        }
        __syncthreads();
    }

    imma_reduce4_u32_pair_smem(acc0, acc1, sm.xbuf);

    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            uint32_t xsu0 = 0u, xsu1 = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                xsu0 += x_part_sums[i];
                xsu1 += x_part_sums[16 + i];
}
            sm.vbuf[0][r64] = float(int32_t(acc0 - (wsu << 7) - (xsu0 << 3) + (2048u << 10))) * (ws * x_scales[0]);
            sm.vbuf[1][r64] = float(int32_t(acc1 - (wsu << 7) - (xsu1 << 3) + (2048u << 10))) * (ws * x_scales[1]);
        }
    }
    __syncthreads();

    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
            const float* wc = conv_w + size_t(mr) * 4u;
            float* st = past + size_t(mr) * 3u;
            const float s0 = st[0], s1 = st[1], s2 = st[2];
            const float v0 = sm.vbuf[0][col];
            const float v1 = sm.vbuf[1][col];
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
#if defined(__MUSA_ARCH__)
            qkv_out[mr] = sum0 * herd::musa_math::sigmoidf_fast(sum0);
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * herd::musa_math::sigmoidf_fast(sum1);
#else
            qkv_out[mr] = sum0 * (1.0f / (1.0f + expf(-sum0)));
            qkv_out[size_t(conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + expf(-sum1)));
#endif
        }
    } else if (mr < wqkv_n_out) {
        if (s < 2) {
            qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.vbuf[s][col];
        }
    }
}

// Wave X1: 192-CTA prequant fused GDN U4 wqkv_gate + LPT-piggybacked U8 beta_alpha + 0-ULP fmaf causal conv4
// + SiLU + arbitrary snaps mask for R in {3, 4} (eliminates wlen=3/4 fallback to 91-VGPR serp_rN).
// Preserves exact 2,048 B raw SMEM (kStride=128, kPasses=4), 0 global atomics, 0 __shfl_down_sync, <= 64 VGPR.
