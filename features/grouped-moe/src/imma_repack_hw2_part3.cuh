        constexpr int R = decltype(r_tag)::value;
        if (w_down.is_u4) {
            imma_gr_down_prequant_64cta_rN_kernel<R, true><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        } else {
            imma_gr_down_prequant_64cta_rN_kernel<R, false><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials,
                w_down.n_in, n_pad, rows, inj_row_base);
        }
        if (w_up.is_u4) {
            imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true><<<128u, 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        } else {
            imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false><<<128u, 256, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows);
        }
    };
    if (rows >= 5) launch_down_up(std::integral_constant<int, 8>{});
    else if (rows >= 3) launch_down_up(std::integral_constant<int, 4>{});
    else launch_down_up(std::integral_constant<int, 2>{});
    return true;
}

#if defined(__MUSA_BUILD__)
// Wave X23-A: Fail-closed toggle selecting 0-loop 4-Cluster grid 2-half GR R=16 kernels (default ON).
static inline bool musa_gr_r16_2half_grid_enabled() noexcept {
    return true;
}

// Wave X25-A: Fail-closed toggle splitting fused 4 out_inj columns into 8-CTA 16-way kernel
// so down_grid runs an exact 128-CTA single 4-Cluster wave (default OFF; opt-in =1 after dual-S80 A/B).
static inline bool musa_gr_r16_split_inj4_enabled() noexcept {
    return false;
}

// Wave X30-B: Fail-closed toggle selecting 0-shfl SMEM-tree prep_r16 kernel (default ON, 4-Cluster safe).
static inline bool musa_gr_prep_r16_0shfl_enabled() noexcept {
    return true;
}

// Wave X33-E: Fail-closed toggle enabling CTA-uniform piggyback of the 4 fused out_inj columns inside
// down_grid (128 CTAs, V=45/48, +0 B SMEM, strict 0-ULP; default OFF after S80 A/B showed +0.53 ms/beat
// regression from 32-CTA serial 2x K-loop stragglers vs 8-CTA tail wave; retained opt-in).
static inline bool musa_gr_r16_piggyback_inj_enabled() noexcept {
    return false;
}

// Wave X37-A: Fail-closed opt-in toggle selecting 16-row single-pass 4-Cluster GR up_gate_mean (default OFF:
// S80 A/B showed +0.46..+0.97 ms/beat regression from 2-wave 256-CTA -> 1-wave 128-CTA + SH=114 occupancy drop).
static inline bool musa_gr_r16_up_16row_enabled() noexcept {
    return false;
}

// Wave X37-A: Fail-closed opt-in toggle selecting 16-row single-pass 4-Cluster GR down_prequant (default OFF:
// S80 A/B showed +0.52..+0.58 ms/beat regression on b16_16uniq from 68-CTA under-occupancy vs 128-CTA wave).
static inline bool musa_gr_r16_down_16row_enabled() noexcept {
    return false;
}

// Wave X38-3: Fail-closed toggle enabling 128T 4-Cluster native IMMA GR R16 down_prequant (U8 Contig64,
// 2x1024 B DBUF SMEM + 0-bank-conflict XOR swizzle, 1x weight read, 1 barrier/kt, strict 0-ULP). Default ON.
static inline bool musa_gr_r16_imma_down_enabled() noexcept {
    return true;
}

// Wave X38-3 / X39-1: Fail-closed toggle enabling 128T 4-Cluster native IMMA GR R16 up_gate_mean (U8 Contig64,
// 128 CTAs 1.0 full wave, 1x weight read, 3 total barriers, 0 s_mix, 128T parallel epilogue, strict 0-ULP).
// Default OFF after X38 isolated S80 A/B showed -0.98 tok/s vs 256T 2-half path; opt-in via =1.
static inline bool musa_gr_r16_imma_up_enabled() noexcept {
    return false;
}

// Wave X37-A: 16-row Single-Pass 4-Cluster GR Down Prequant.
// Grid = dim3((n_act + 15) / 16, 4, 1) (68 CTAs for hc_lr=256, fused_inj=true), 256T, 0 shfl, 0 atomic.
// Each 64-thread group handles one (half, k_pair): half in {0,1} selects rows 0..7 / 8..15; k_pair in {0,1}
// splits K tiles inside the ks segment. Both halves share the weight tiles and 16x32 activation SMEM;
// strict 0-ULP vs imma_gr_down_prequant_r8_2half_grid_kernel<IS_U4, false>.
template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_r16_singlepass_kernel(const uint4* __restrict__ w,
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
    const int k_sub = tid >> 6;        // 0..3
    const int half = k_sub >> 1;       // 0 or 1
    const int k_pair = k_sub & 1;      // 0 or 1
    const int k4 = tid & 3;
    const int col = lane64 >> 2;       // 0..15

    __shared__ union {
        uint32_t sx[512];              // 16 rows x 32 u32 = 2,048 B
        unsigned int sr_a[16][32];     // 16 rows x (2 k_pair x 16 cols) = 2,048 B
    } sm;
    __shared__ unsigned int sr_w[32];
    __shared__ volatile int s_ep[8];
    static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_ep) <= 2560u,
                  "gr_down_prequant_r16_singlepass raw SMEM must stay <= 2,560 B");

    constexpr int kStride = 32;

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    unsigned int wsum = 0u;

    if (tid == 0) {
        s_ep[0] = sub_g;
        s_ep[1] = ks;
        s_ep[2] = rows;
        s_ep[3] = n_out_padded;
    }

    auto load_chunk = [&](int p) {
        const int ri = tid >> 4;      // 0..15
        const int wi = tid & 15;      // 0..15
        const int r_half = ri >> 3;
        const int rl = ri & 7;
        const uint32_t* src = seg_u32 + (size_t(r_half) * 32u + size_t(ks) * 8u + size_t(rl)) * 512u;
        const int base = p * 32 + wi;
        sm.sx[ri * 32 + wi]      = (ri < rows) ? src[size_t(base)]      : 0x80808080u;
        sm.sx[ri * 32 + wi + 16] = (ri < rows) ? src[size_t(base + 16)] : 0x80808080u;
    };

    const int k64 = n_in >> 6;
    const int k64_seg = k64 >> 2;
    const int k128 = n_in >> 7;
    const int k128_seg = k128 >> 2;
    const int kPasses = IS_U4 ? k128_seg : (k64_seg >> 1);

    load_chunk(0);
    __syncthreads();

#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
        if (p > 0) {
            __syncthreads();
            load_chunk(p);
            __syncthreads();
        }
        if constexpr (IS_U4) {
            const int kt_beg = ks * k128_seg;
            const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u
                                + size_t(lane64) + size_t(kt_beg + p) * 256u;
            const uint4 wv = wp[0];
            const uint32_t* xp0 = sm.sx + half * 256 + k4;
            auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp[0 * kStride], acc0);
                acc1 = __dp4a(lo, xp[1 * kStride], acc1);
                acc2 = __dp4a(lo, xp[2 * kStride], acc2);
                acc3 = __dp4a(lo, xp[3 * kStride], acc3);
                acc4 = __dp4a(lo, xp[4 * kStride], acc4);
                acc5 = __dp4a(lo, xp[5 * kStride], acc5);
                acc6 = __dp4a(lo, xp[6 * kStride], acc6);
                acc7 = __dp4a(lo, xp[7 * kStride], acc7);
                wsum = __dp4a(lo, 0x01010101u, wsum);
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(hi, xp[0 * kStride + 4], acc0);
                acc1 = __dp4a(hi, xp[1 * kStride + 4], acc1);
                acc2 = __dp4a(hi, xp[2 * kStride + 4], acc2);
                acc3 = __dp4a(hi, xp[3 * kStride + 4], acc3);
                acc4 = __dp4a(hi, xp[4 * kStride + 4], acc4);
                acc5 = __dp4a(hi, xp[5 * kStride + 4], acc5);
                acc6 = __dp4a(hi, xp[6 * kStride + 4], acc6);
                acc7 = __dp4a(hi, xp[7 * kStride + 4], acc7);
                wsum = __dp4a(hi, 0x01010101u, wsum);
            };
            if (k_pair == 0) {
                dp_u4_w(wv.x, xp0 + 0);
                dp_u4_w(wv.y, xp0 + 8);
            } else {
                dp_u4_w(wv.z, xp0 + 16);
                dp_u4_w(wv.w, xp0 + 24);
            }
        } else {
            const int kt_beg = ks * k64_seg;
            const int kt = kt_beg + p * 2 + k_pair;
            const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                                + size_t(lane64) + size_t(kt) * 256u;
            const uint4 wv = wp[0];
            const uint32_t* xp0 = sm.sx + half * 256 + k_pair * 16 + k4;
            auto dp_u8_w = [&](uint32_t ww, const uint32_t* xp) {
                acc0 = __dp4a(ww, xp[0 * kStride], acc0);
                acc1 = __dp4a(ww, xp[1 * kStride], acc1);
                acc2 = __dp4a(ww, xp[2 * kStride], acc2);
                acc3 = __dp4a(ww, xp[3 * kStride], acc3);
                acc4 = __dp4a(ww, xp[4 * kStride], acc4);
                acc5 = __dp4a(ww, xp[5 * kStride], acc5);
                acc6 = __dp4a(ww, xp[6 * kStride], acc6);
                acc7 = __dp4a(ww, xp[7 * kStride], acc7);
                wsum = __dp4a(ww, 0x01010101u, wsum);
            };
            dp_u8_w(wv.x, xp0 + 0);
            dp_u8_w(wv.y, xp0 + 4);
            dp_u8_w(wv.z, xp0 + 8);
            dp_u8_w(wv.w, xp0 + 12);
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
    imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    imma_reduce4_u32_smem(wsum, sm.sx);

    if (k4 == 0) {
        const int r0 = half * 8;
        const int cr = k_pair * 16 + col;
        sm.sr_a[r0 + 0][cr] = acc0;
        sm.sr_a[r0 + 1][cr] = acc1;
        sm.sr_a[r0 + 2][cr] = acc2;
        sm.sr_a[r0 + 3][cr] = acc3;
        sm.sr_a[r0 + 4][cr] = acc4;
        sm.sr_a[r0 + 5][cr] = acc5;
        sm.sr_a[r0 + 6][cr] = acc6;
        sm.sr_a[r0 + 7][cr] = acc7;
        if (half == 0) sr_w[cr] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const int ep_sub_g = s_ep[0];
        const int ep_ks = s_ep[1];
        const int ep_rows = s_ep[2];
        const int ep_npad = s_ep[3];
        const uint32_t ws_u = sr_w[tid] + sr_w[16 + tid];
#pragma unroll
        for (int r16 = 0; r16 < 16; ++r16) {
            if (r16 < ep_rows) {
                const uint32_t dot_u = sm.sr_a[r16][tid] + sm.sr_a[r16][16 + tid];
                const size_t seg_idx = size_t(r16 >> 3) * 32u + size_t(ep_ks) * 8u + size_t(r16 & 7);
                const uint32_t xsu_r = seg_su[seg_idx];
                int32_t sd;
                if constexpr (IS_U4) {
                    sd = int32_t(dot_u - (ws_u << 7) - (xsu_r << 3) + (2048u << 10));
                } else {
                    sd = int32_t(dot_u - ((ws_u + xsu_r) << 7) + 2048u * 16384u);
                }
                partials[(size_t(r16) * 4u + size_t(ep_ks)) * size_t(ep_npad) + size_t(ep_sub_g * 16 + tid)] =
                    float(sd) * seg_sc[seg_idx];
            }
        }
    }
}

// Wave X38-3: 128T 4-Cluster Native IMMA GR R16 Down Prequant (U8 Contig64 weights, single-pass 16 rows).
// Grid = dim3((n_act + 15) / 16, 4, 1) (68 CTAs for hc_lr=256, fused_inj=true), 128T, 2048 B DBUF SMEM,
// 0-__shfl, 0-atomic, 0-bank-conflict XOR swizzle, 1 barrier/kt, halves weight traffic vs 2-half grid, strict 0-ULP.
__global__ void __launch_bounds__(128, 4)
imma_gr_down_imma_r16_kernel(const uint4* __restrict__ w,
                             const uint32_t* __restrict__ seg_u32,
                             const float* __restrict__ seg_sc,
                             const uint32_t* __restrict__ seg_su,
                             float* __restrict__ partials,
                             int n_in, int n_out_padded, int rows) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;

    const int k64 = n_in >> 6;
    const int k64_seg = k64 >> 2;
    const int kt_beg = ks * k64_seg;
    const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(lane & 63) + size_t(kt_beg) * 256u;

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int sw_r = (b_c8 >> 1) & 3;

    const int bx_r = lane >> 2;
    const int bx_q = lane & 3;
    const bool in_tile = (bx_r < 16);
    const bool act_x = in_tile && (bx_r < rows);
    const int bx_r_safe = act_x ? bx_r : 0;
    const int half_x = bx_r_safe >> 3;
    const int ri_x = bx_r_safe & 7;
    const uint4* xp_vec = reinterpret_cast<const uint4*>(
        seg_u32 + (size_t(half_x) * 32u + size_t(ks) * 8u + size_t(ri_x)) * 512u) + size_t(bx_q);
    const int wr_idx = (bx_r << 2) | (bx_q ^ ((bx_r >> 1) & 3));

    __shared__ union {
        uint4 s_x[128];
        uint32_t s_w[64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "gr_down_imma_r16 raw SMEM must stay == 2,048 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(sm.s_x);

    int32_t acc[2] = {0, 0};
    uint32_t wsum = 0u;

    uint4 wc = {0u, 0u, 0u, 0u};
    if (k64_seg > 0 && act_a) wc = wp[0];
    uint4 xc = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
    if (k64_seg > 0 && act_x) xc = xp_vec[0];
    if (k64_seg > 0) {
        if (in_tile) sm.s_x[wr_idx] = xc;
        __syncthreads();
    }

    for (int kt = 0; kt < k64_seg; ++kt) {
        const int cur_off = (kt & 1) * 64;
        uint4 wn = {0u, 0u, 0u, 0u};
        if (kt + 1 < k64_seg && act_a) wn = wp[size_t(kt + 1) * 256u];
        xc = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
        if (kt + 1 < k64_seg && act_x) xc = xp_vec[size_t(kt + 1) * 4u];

        if (act_a) {
            wsum = __dp4a(wc.x, 0x01010101u, wsum);
            wsum = __dp4a(wc.y, 0x01010101u, wsum);
            wsum = __dp4a(wc.z, 0x01010101u, wsum);
            wsum = __dp4a(wc.w, 0x01010101u, wsum);
        }

        int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
            if (act_b) {
                const int rb = cur_off + ((nb * 8 + b_c8) << 2);
                bx = int(sx_u32[((rb | (0 ^ sw_r)) << 2) | b_k4]);
                by = int(sx_u32[((rb | (1 ^ sw_r)) << 2) | b_k4]);
                bz = int(sx_u32[((rb | (2 ^ sw_r)) << 2) | b_k4]);
                bw = int(sx_u32[((rb | (3 ^ sw_r)) << 2) | b_k4]);
            }
            __musa_imma_m16n8k16_mma(&acc[nb], &ax, &bx, &acc[nb], 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc[nb], &ay, &by, &acc[nb], 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc[nb], &az, &bz, &acc[nb], 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc[nb], &aw, &bw, &acc[nb], 0, 0, 0, false, 0, 1);
        }

        if (kt + 1 < k64_seg) {
            const int nxt_off = ((kt & 1) ^ 1) * 64;
            if (in_tile) sm.s_x[nxt_off + wr_idx] = xc;
            __syncthreads();
        }
        wc = wn;
    }

    __syncthreads(); // WAR barrier before reusing sm.s_x for 64-lane weight-sum reduction.
    if (act_a) sm.s_w[lane] = wsum;
    __syncthreads();

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int mr = sub_g * 16 + r16;
    const uint32_t ws_u = sm.s_w[r16 * 4 + 0] + sm.s_w[r16 * 4 + 1]
                        + sm.s_w[r16 * 4 + 2] + sm.s_w[r16 * 4 + 3];
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
        const int r = nb * 8 + c8;
        if (r < rows && mr < n_out_padded) {
            const size_t sc_idx = size_t(nb) * 32u + size_t(ks) * 8u + size_t(c8);
            const int32_t sd = int32_t(uint32_t(acc[nb]) - ((ws_u + seg_su[sc_idx]) << 7) + 2048u * 16384u);
            partials[(size_t(r) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = float(sd) * seg_sc[sc_idx];
        }
    }
}

// Wave X37-A: 16-row Single-Pass 4-Cluster GR Up-Gate-Mean.
// Grid = 128 CTAs (1.000 full 4-Cluster wave), 256T, 0 shfl, 0 atomic; 2 K-passes of 16 rows x 32 u32
// (2,048 B s_lo) halve weight reads vs the 2-half 256-CTA grid; strict 0-ULP vs
// imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<IS_U4_UP, UPDATE_R>.
template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_r16_singlepass_kernel(const uint32_t* __restrict__ lo_u32,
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
        uint32_t s_lo[16 * 32]; // 2,048 B
        float s_mix[8 * 64];    // 2,048 B
        uint32_t s_red[512];    // 2,048 B
    } buf;
    __shared__ float s_lo_sc[16];
    __shared__ uint32_t s_lo_su[16];
    static_assert(sizeof(buf) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2240u,
                  "gr_up_gate_mean_r16_singlepass raw SMEM must stay <= 2,240 B");

    if (tid < 16) {
        s_lo_sc[tid] = (tid < rows) ? lo_sc_in[tid] : 0.0f;
        s_lo_su[tid] = (tid < rows) ? lo_su_in[tid] : 0u;
    }

    auto load_pass = [&](int kp) {
        const int r16 = tid >> 4;   // 0..15
        const int c32 = tid & 15;   // 0..15
        const int base = kp * 32 + c32;
        buf.s_lo[r16 * 32 + c32]      = (r16 < rows) ? lo_u32[size_t(r16) * 64u + size_t(base)]      : 0x80808080u;
        buf.s_lo[r16 * 32 + c32 + 16] = (r16 < rows) ? lo_u32[size_t(r16) * 64u + size_t(base + 16)] : 0x80808080u;
    };
    load_pass(0);

    if constexpr (UPDATE_R) {
#pragma unroll
        for (int rq = 0; rq < 4; ++rq) {
            const int r = rq * 4 + k4;
            if (r < rows) {
                const int rg = r;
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
    }
    __syncthreads();

    unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    unsigned int a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    unsigned int a8 = 0u, a9 = 0u, a10 = 0u, a11 = 0u;
    unsigned int a12 = 0u, a13 = 0u, a14 = 0u, a15 = 0u;
    const int n_pass = (hc_lr > 128) ? 2 : 1;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k128) * 256u + size_t(loff);
        auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
            a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0],  a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4],  a);
            a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8],  a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
            a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
            a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
        };
#pragma unroll 1
        for (int kp = 0; kp < n_pass; ++kp) {
            if (kp > 0) {
                __syncthreads();
                load_pass(kp);
                __syncthreads();
            }
            const uint4 wv = wp[size_t(kp) * 256u];
            const uint32_t* xb = buf.s_lo + k4;
            dp_u4_row(wv, xb + 0 * 32,  a0);
            dp_u4_row(wv, xb + 1 * 32,  a1);
            dp_u4_row(wv, xb + 2 * 32,  a2);
            dp_u4_row(wv, xb + 3 * 32,  a3);
            dp_u4_row(wv, xb + 4 * 32,  a4);
            dp_u4_row(wv, xb + 5 * 32,  a5);
            dp_u4_row(wv, xb + 6 * 32,  a6);
            dp_u4_row(wv, xb + 7 * 32,  a7);
            dp_u4_row(wv, xb + 8 * 32,  a8);
            dp_u4_row(wv, xb + 9 * 32,  a9);
            dp_u4_row(wv, xb + 10 * 32, a10);
            dp_u4_row(wv, xb + 11 * 32, a11);
            dp_u4_row(wv, xb + 12 * 32, a12);
            dp_u4_row(wv, xb + 13 * 32, a13);
            dp_u4_row(wv, xb + 14 * 32, a14);
            dp_u4_row(wv, xb + 15 * 32, a15);
        }
    } else {
        const int k64 = hc_lr >> 6;
        const uint4* wp = w_up + size_t(c * 32 + b64) * size_t(k64) * 256u + size_t(loff);
        auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
            a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4],  a);
            a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
        };
#pragma unroll 1
        for (int kp = 0; kp < n_pass; ++kp) {
            if (kp > 0) {
                __syncthreads();
                load_pass(kp);
                __syncthreads();
            }
            const int kt0 = kp * 2;
            {
                const uint4 wv = wp[size_t(kt0) * 256u];
                const uint32_t* xb = buf.s_lo + k4;
                dp_u8_row(wv, xb + 0 * 32,  a0);
                dp_u8_row(wv, xb + 1 * 32,  a1);
                dp_u8_row(wv, xb + 2 * 32,  a2);
                dp_u8_row(wv, xb + 3 * 32,  a3);
                dp_u8_row(wv, xb + 4 * 32,  a4);
                dp_u8_row(wv, xb + 5 * 32,  a5);
                dp_u8_row(wv, xb + 6 * 32,  a6);
                dp_u8_row(wv, xb + 7 * 32,  a7);
                dp_u8_row(wv, xb + 8 * 32,  a8);
                dp_u8_row(wv, xb + 9 * 32,  a9);
                dp_u8_row(wv, xb + 10 * 32, a10);
                dp_u8_row(wv, xb + 11 * 32, a11);
                dp_u8_row(wv, xb + 12 * 32, a12);
                dp_u8_row(wv, xb + 13 * 32, a13);
                dp_u8_row(wv, xb + 14 * 32, a14);
                dp_u8_row(wv, xb + 15 * 32, a15);
            }
            {
                const uint4 wv = wp[size_t(kt0 + 1) * 256u];
                const uint32_t* xb = buf.s_lo + k4 + 16;
                dp_u8_row(wv, xb + 0 * 32,  a0);
                dp_u8_row(wv, xb + 1 * 32,  a1);
                dp_u8_row(wv, xb + 2 * 32,  a2);
                dp_u8_row(wv, xb + 3 * 32,  a3);
                dp_u8_row(wv, xb + 4 * 32,  a4);
                dp_u8_row(wv, xb + 5 * 32,  a5);
                dp_u8_row(wv, xb + 6 * 32,  a6);
                dp_u8_row(wv, xb + 7 * 32,  a7);
                dp_u8_row(wv, xb + 8 * 32,  a8);
                dp_u8_row(wv, xb + 9 * 32,  a9);
                dp_u8_row(wv, xb + 10 * 32, a10);
                dp_u8_row(wv, xb + 11 * 32, a11);
                dp_u8_row(wv, xb + 12 * 32, a12);
                dp_u8_row(wv, xb + 13 * 32, a13);
                dp_u8_row(wv, xb + 14 * 32, a14);
                dp_u8_row(wv, xb + 15 * 32, a15);
            }
        }
    }

    __syncthreads();
    imma_reduce4_u32_pair_smem(a0, a1, buf.s_red);
    imma_reduce4_u32_pair_smem(a2, a3, buf.s_red);
    imma_reduce4_u32_pair_smem(a4, a5, buf.s_red);
    imma_reduce4_u32_pair_smem(a6, a7, buf.s_red);
    imma_reduce4_u32_pair_smem(a8, a9, buf.s_red);
    imma_reduce4_u32_pair_smem(a10, a11, buf.s_red);
    imma_reduce4_u32_pair_smem(a12, a13, buf.s_red);
    imma_reduce4_u32_pair_smem(a14, a15, buf.s_red);

    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream = [&](int r, uint32_t dot) {
            if (r >= rows) return;
            const int rg = r;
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
    __syncthreads();
    if (k4 == 0) {
        const int mr = c * 2048 + d;
        const uint32_t wu_su = wu_sums[mr];
        const float wu_sc = wu_scales[mr];
        auto store_stream_hi = [&](int r8, uint32_t dot) {
            const int r = 8 + r8;
            if (r >= rows) return;
            const int rg = r;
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
                buf.s_mix[(r8 * 16 + row16) * 4 + c] = fmaf(xv, sig, 0.0f);
            } else {
                buf.s_mix[(r8 * 16 + row16) * 4 + c] = sig;
            }
        };
        store_stream_hi(0, a8);
        store_stream_hi(1, a9);
        store_stream_hi(2, a10);
        store_stream_hi(3, a11);
        store_stream_hi(4, a12);
        store_stream_hi(5, a13);
        store_stream_hi(6, a14);
        store_stream_hi(7, a15);
    }
    __syncthreads();
    if (c == 0 && k4 == 0) {
#pragma unroll
        for (int r8 = 0; r8 < 8; ++r8) {
            const int r = 8 + r8;
            if (r < rows) {
                const float* m4 = &buf.s_mix[(r8 * 16 + row16) * 4];
                const float xv1 = gr_xn[(size_t(r) * 4u + 1u) * 2048u + size_t(d)];
                const float xv3 = gr_xn[(size_t(r) * 4u + 3u) * 2048u + size_t(d)];
                const float mh01 = fmaf(xv1, m4[1], m4[0]);
                const float mh23 = fmaf(xv3, m4[3], m4[2]);
                out_mixed[size_t(r) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
            }
        }
    }
}

// Wave X38-3: 128T 4-Cluster Native IMMA GR R16 Up-Gate-Mean (U8 Contig64 weights, single-pass 16 rows).
// Grid = 128 CTAs (1.000 full wave), 128T, 2176 B SMEM, 0-__shfl, 0-atomic, 0 s_mix, 3 total barriers (hc_lr=256),
// 1x weight read, 128T full-parallel epilogue with exact fmaf order (strict 0-ULP vs 2half_grid).
template <bool UPDATE_R>
__global__ void __launch_bounds__(128, 4)
imma_gr_up_gate_mean_imma_r16_kernel(const uint32_t* __restrict__ lo_u32,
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
    const int b16 = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;

    const int k64 = hc_lr >> 6;
    const int n_pass = hc_lr >> 7;

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;

    const int bx_r = lane >> 3;
    const int bx_q = lane & 7;
    const bool act_x = (bx_r < rows);
    const int bx_r_safe = act_x ? bx_r : 0;
    const uint4* xp_vec = reinterpret_cast<const uint4*>(lo_u32) + size_t(bx_r_safe) * 16u + size_t(bx_q);
    const int wr_idx = (bx_r << 3) | (bx_q ^ (bx_r & 7));

    __shared__ uint4 s_lo[128];
    __shared__ float s_lo_sc[16];
    __shared__ uint32_t s_lo_su[16];
    static_assert(sizeof(s_lo) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2240u,
                  "gr_up_gate_mean_imma_r16 raw SMEM must stay <= 2,240 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(s_lo);

    if (lane < 16) {
        s_lo_sc[lane] = (lane < rows) ? lo_sc_in[lane] : 0.0f;
        s_lo_su[lane] = (lane < rows) ? lo_su_in[lane] : 0u;
    }

    int32_t a00 = 0, a01 = 0, a10 = 0, a11 = 0;
    int32_t a20 = 0, a21 = 0, a30 = 0, a31 = 0;

    const size_t w_c_stride = size_t(32) * size_t(k64) * 256u;
    const uint4* w_base = w_up + size_t(b64) * size_t(k64) * 256u + size_t(sub16 * 64 + (lane & 63));
    const int rb0 = b_c8 << 3;
    const int rb1 = (8 + b_c8) << 3;

#pragma unroll 1
    for (int kp = 0; kp < n_pass; ++kp) {
        if (kp > 0) __syncthreads();
        uint4 xv = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
        if (act_x) xv = xp_vec[size_t(kp) * 8u];
        s_lo[wr_idx] = xv;
        __syncthreads();

#pragma unroll 1
        for (int kt_sub = 0; kt_sub < 2; ++kt_sub) {
            const int kt = kp * 2 + kt_sub;
            const int q0 = kt_sub * 4;
            const uint4* wkt = w_base + size_t(kt) * 256u;
#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                uint4 wc = {0u, 0u, 0u, 0u};
                if (act_a) wc = wkt[size_t(c) * w_c_stride];
                int32_t x0 = (c == 0) ? a00 : (c == 1) ? a10 : (c == 2) ? a20 : a30;
                int32_t x1 = (c == 0) ? a01 : (c == 1) ? a11 : (c == 2) ? a21 : a31;
#pragma unroll 1
                for (int q = 0; q < 4; ++q) {
                    int ax = int((q == 0) ? wc.x : (q == 1) ? wc.y : (q == 2) ? wc.z : wc.w);
                    int b0 = int(0x80808080u), b1 = int(0x80808080u);
                    if (act_b) {
                        const int qi = (q0 + q) ^ b_c8;
                        b0 = int(sx_u32[((rb0 | qi) << 2) | b_k4]);
                        b1 = int(sx_u32[((rb1 | qi) << 2) | b_k4]);
                    }
                    __musa_imma_m16n8k16_mma(&x0, &ax, &b0, &x0, 0, 0, 0, false, 0, 1);
                    __musa_imma_m16n8k16_mma(&x1, &ax, &b1, &x1, 0, 0, 0, false, 0, 1);
                }
                if (c == 0)      { a00 = x0; a01 = x1; }
                else if (c == 1) { a10 = x0; a11 = x1; }
                else if (c == 2) { a20 = x0; a21 = x1; }
                else             { a30 = x0; a31 = x1; }
            }
        }
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int d = b16 * 16 + r16;

    if constexpr (UPDATE_R) {
#pragma unroll 1
        for (int nb = 0; nb < 2; ++nb) {
            const int rg = nb * 8 + c8;
            if (rg < rows) {
                const float ao = prev_ao[size_t(rg) * 2048u + size_t(d)];
#pragma unroll 1
                for (int c = 0; c < 4; ++c) {
#if defined(__MUSA_ARCH__)
                    const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f);
#else
                    const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(rg) * 4u + size_t(c)] * 0.25f)));
#endif
                    const size_t r_off = (size_t(rg) * 4u + size_t(c)) * 2048u + size_t(d);
                    r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
                }
            }
        }
    }

    const uint32_t bias_u = uint32_t(hc_lr) * 16384u;
#pragma unroll 1
    for (int nb = 0; nb < 2; ++nb) {
        const int rg = nb * 8 + c8;
        if (rg < rows) {
            const float lo_sc = s_lo_sc[rg];
            const uint32_t lo_su = s_lo_su[rg];
            auto eval_sig = [&](int c, int32_t a) -> float {
                const int mr = c * 2048 + d;
                const int32_t sd = int32_t(uint32_t(a) - ((wu_sums[mr] + lo_su) << 7) + bias_u);
                const float gate = float(sd) * (wu_scales[mr] * lo_sc);
#if defined(__MUSA_ARCH__)
                return herd::musa_math::sigmoidf_fast(gate);
#else
                return 1.0f / (1.0f + __expf(-gate));
#endif
            };
            const float m0 = fmaf(gr_xn[(size_t(rg) * 4u + 0u) * 2048u + size_t(d)], eval_sig(0, nb == 0 ? a00 : a01), 0.0f);
            const float mh01 = fmaf(gr_xn[(size_t(rg) * 4u + 1u) * 2048u + size_t(d)], eval_sig(1, nb == 0 ? a10 : a11), m0);
            const float m2 = fmaf(gr_xn[(size_t(rg) * 4u + 2u) * 2048u + size_t(d)], eval_sig(2, nb == 0 ? a20 : a21), 0.0f);
            const float mh23 = fmaf(gr_xn[(size_t(rg) * 4u + 3u) * 2048u + size_t(d)], eval_sig(3, nb == 0 ? a30 : a31), m2);
            out_mixed[size_t(rg) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
        }
    }
}

bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                          float* r_io, const float* block_out, const float* prev_inj,
                                                          const float* w_norm, float* gr_xn, float* gr_lo,
                                                          float* out_inj, float* out_mixed,
                                                          int hc_lr, int n_embd, int hc, int rows, float eps,
                                                          bool write_prev, bool fused_inj,
                                                          const ImmaGrFusedMoeCombine* moe_combine,
                                                          void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 9 || rows > 16) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    constexpr bool gr_inplace_r = true;

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t comb_b = do_moe ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    const size_t seg_u32_b = imma_align16(2u * 4u * 8u * 512u * sizeof(uint32_t)); // 128 KiB (2 halves)
    const size_t seg_meta_b = imma_align16(2u * 4u * 8u * (sizeof(float) + sizeof(uint32_t))); // 512 B
    const size_t lo_buf_b = 4096u + 64u + 64u; // 16 rows x 64 u32 + 16 floats + 16 u32 = 4,224 B
    const size_t tail_b = (seg_u32_b + seg_meta_b > lo_buf_b) ? (seg_u32_b + seg_meta_b) : lo_buf_b;
    if (part_b + comb_b + tail_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + comb_b + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + seg_u32_b + 64u * sizeof(float));

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);
    const auto* wd_sm = (w_down.is_u4 && w_down.smooth_off != 0u)
                            ? reinterpret_cast<const uint16_t*>(wdb + w_down.smooth_off)
                            : nullptr;

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;
    const bool inplace_r_in_prep = gr_inplace_r && (do_moe || write_prev);

    // Wave X30-B: optional uncaptured 4-stage profiling + 0-shfl prep selection.
    static const bool prof_gr = herd::env_flag_01("HERD_MUSA_PROFILE_GR", false);
    static int prof_r16_cnt = 0;
    cudaEvent_t pev[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool do_pgr = prof_gr &&
                        (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess) &&
                        (cap_st == cudaStreamCaptureStatusNone) &&
                        (prof_r16_cnt++ < 44);
    if (do_pgr) {
        for (int pi = 0; pi < 5; ++pi) cudaEventCreate(&pev[pi]);
        cudaEventRecord(pev[0], s);
    }
    const bool prep_0shfl = musa_gr_prep_r16_0shfl_enabled();

    // Launch 1: 64-CTA Single-Launch Prep for all rows in [9..16] (Wave X30-B 0-shfl toggle)
    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        if (inplace_r_in_prep) {
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_r16_kernel<true, false, true, true><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            } else {
                imma_gr_prep_norm_quant_r16_kernel<true, false, true, false><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            }
            update_r = false;
        } else {
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_r16_kernel<true, false, false, true><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, comb_buf,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            } else {
                imma_gr_prep_norm_quant_r16_kernel<true, false, false, false><<<prep_grid, 256, 0, s>>>(
                    r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                    moe_combine->inject, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, comb_buf,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            }
            upd_ao = comb_buf;
            upd_inj = moe_combine->inject;
            update_r = true;
        }
    } else if (write_prev) {
        if (inplace_r_in_prep) {
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_r16_kernel<false, true, true, true><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            } else {
                imma_gr_prep_norm_quant_r16_kernel<false, true, true, false><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            }
            update_r = false;
        } else {
            if (prep_0shfl) {
                imma_gr_prep_norm_quant_r16_kernel<false, true, false, true><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            } else {
                imma_gr_prep_norm_quant_r16_kernel<false, true, false, false><<<prep_grid, 256, 0, s>>>(
                    r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                    prev_inj, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                    fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            }
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        }
    } else {
        if (prep_0shfl) {
            imma_gr_prep_norm_quant_r16_kernel<false, false, false, true><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
        } else {
            imma_gr_prep_norm_quant_r16_kernel<false, false, false, false><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, w_norm, w_down.is_u4 ? wd_sm : nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
        }
    }
    if (do_pgr) cudaEventRecord(pev[1], s);

    // Launch 2: Single-Launch 2-Half Down Prequant (Wave X23-A 4-Cluster grid default, X22-C loop fallback;
    // Wave X25-A splits 4 fused out_inj columns into an 8-CTA 16-way kernel to eliminate the 8-CTA tail wave!)
    const bool gr_r16_2half_grid = musa_gr_r16_2half_grid_enabled();
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const dim3 dgrid(unsigned((n_act + 15) / 16), 4u, 1u);
    if (gr_r16_2half_grid) {
        const dim3 dgrid_2half_notail(2u * unsigned(hc_lr / 16), 4u, 1u);
        if (musa_gr_r16_split_inj4_enabled() && fused_inj) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_r8_2half_grid_kernel<true, false><<<dgrid_2half_notail, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    nullptr, nullptr, 0);
                imma_gr_down_inj4_r8_2half_kernel<true><<<dim3(2u, 4u, 1u), 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, hc_lr, rows);
            } else {
                imma_gr_down_prequant_r8_2half_grid_kernel<false, false><<<dgrid_2half_notail, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    nullptr, nullptr, 0);
                imma_gr_down_inj4_r8_2half_kernel<false><<<dim3(2u, 4u, 1u), 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, hc_lr, rows);
            }
        } else if (musa_gr_r16_piggyback_inj_enabled() && fused_inj) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_r8_2half_grid_kernel<true, true><<<dgrid_2half_notail, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    wd_u4, fast_seg_u32, w_down.n_in);
            } else {
                imma_gr_down_prequant_r8_2half_grid_kernel<false, true><<<dgrid_2half_notail, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    wd_u4, fast_seg_u32, w_down.n_in);
            }
        } else if (musa_gr_r16_down_16row_enabled()) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_r16_singlepass_kernel<true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            } else {
                imma_gr_down_prequant_r16_singlepass_kernel<false><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
            }
        } else if (!w_down.is_u4 && ((reinterpret_cast<uintptr_t>(fast_seg_u32) & 15u) == 0u) &&
                   musa_gr_r16_imma_down_enabled()) {
            imma_gr_down_imma_r16_kernel<<<dgrid, 128, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
        } else {
            const dim3 dgrid_2half_grid(2u * unsigned((n_act + 15) / 16), 4u, 1u);
            if (w_down.is_u4) {
                imma_gr_down_prequant_r8_2half_grid_kernel<true, false><<<dgrid_2half_grid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    nullptr, nullptr, 0);
            } else {
                imma_gr_down_prequant_r8_2half_grid_kernel<false, false><<<dgrid_2half_grid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows,
                    nullptr, nullptr, 0);
            }
        }
    } else {
        if (w_down.is_u4) {
            imma_gr_down_prequant_r8_2half_kernel<true><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
        } else {
            imma_gr_down_prequant_r8_2half_kernel<false><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
        }
    }
    if (do_pgr) cudaEventRecord(pev[2], s);

    // Launch 3: 16-CTA Finish + Lo-Quant (reuses sb + part_b + comb_b with 4,096 B lo_u32 stride)
    auto* lo_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
    auto* lo_sc_buf = reinterpret_cast<float*>(sb + part_b + comb_b + 4096u);
    auto* lo_su_buf = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + 4096u + 64u);
    imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256, 0, s>>>(
        partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
        lo_u32, lo_sc_buf, lo_su_buf, w_up.out_scale, hc_lr);
    if (do_pgr) cudaEventRecord(pev[3], s);

    // Launch 4: Single-Launch 2-Half Up-Gate-Mean (Wave X23-A 256-CTA 4-Cluster grid default, X22-C loop fallback)
    if (gr_r16_2half_grid && musa_gr_r16_up_16row_enabled()) {
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<true, true><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<true, false><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<false, true><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<false, false><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        }
    } else if (gr_r16_2half_grid && !w_up.is_u4 && ((reinterpret_cast<uintptr_t>(lo_u32) & 15u) == 0u) &&
               musa_gr_r16_imma_up_enabled()) {
        if (update_r) {
            imma_gr_up_gate_mean_imma_r16_kernel<true><<<128u, 128, 0, s>>>(
                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
        } else {
            imma_gr_up_gate_mean_imma_r16_kernel<false><<<128u, 128, 0, s>>>(
                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
        }
    } else if (gr_r16_2half_grid) {
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<true, true><<<256u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<true, false><<<256u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<false, true><<<256u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<false, false><<<256u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        }
    } else {
        if (w_up.is_u4) {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r8_2half_kernel<true, true><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r8_2half_kernel<true, false><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        } else {
            if (update_r) {
                imma_gr_up_gate_mean_128cta_r8_2half_kernel<false, true><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, hc_lr, rows);
            } else {
                imma_gr_up_gate_mean_128cta_r8_2half_kernel<false, false><<<128u, 256, 0, s>>>(
                    lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
            }
        }
    }
    if (do_pgr) {
        cudaEventRecord(pev[4], s);
        cudaEventSynchronize(pev[4]);
        float t_prep = 0.0f, t_down = 0.0f, t_fin = 0.0f, t_up = 0.0f, t_tot = 0.0f;
        cudaEventElapsedTime(&t_prep, pev[0], pev[1]);
        cudaEventElapsedTime(&t_down, pev[1], pev[2]);
        cudaEventElapsedTime(&t_fin, pev[2], pev[3]);
        cudaEventElapsedTime(&t_up, pev[3], pev[4]);
        cudaEventElapsedTime(&t_tot, pev[0], pev[4]);
        std::fprintf(stderr,
                     "[herd-prof-gr-r16] rows=%d do_moe=%d write_prev=%d split_inj4=%d prep0shfl=%d: "
                     "tot=%.3fms (prep=%.3fms down=%.3fms finish=%.3fms up=%.3fms)\n",
                     rows, do_moe ? 1 : 0, write_prev ? 1 : 0,
                     (musa_gr_r16_split_inj4_enabled() && fused_inj) ? 1 : 0,
                     prep_0shfl ? 1 : 0, t_tot, t_prep, t_down, t_fin, t_up);
        for (int pi = 0; pi < 5; ++pi) cudaEventDestroy(pev[pi]);
    }
    return true;
}

// ============================================================================
// Wave X39-1b: 128T 4-Cluster Native IMMA GR for rows in [2..8] (U8 Contig64)
//   - musa_gr_r8_imma_enabled():             musa_gr_r8_imma (default ON)
//   - musa_gr_r8_imma_fuse_finish_mode():    musa_gr_r8_imma_fuse_finish (0|1|2|3, default 0; explicit 1/2/3 opt-in rows<=2/4/8)
//   - musa_gr_r8_imma_down_enabled():        musa_gr_r8_imma_down (default OFF)
//   - Standalone host entry imma_gr_r8_imma_norm_down_and_up_gate_mean() leaves
//     imma_gr_fused_norm_down_and_up_gate_mean() 100% untouched.
// ============================================================================
static inline bool musa_gr_r8_imma_enabled() noexcept {
    return true;
}

static inline int musa_gr_r8_imma_fuse_finish_mode() noexcept {
    return 0;
}

static inline bool musa_gr_r8_imma_down_enabled() noexcept {
    return false;
}

// Wave X39-1b: 128T 4-Cluster 4-kt-per-pass Native IMMA GR R8 Down Prequant (U8 Contig64, opt-in).
// Grid = dim3((n_act + 15) / 16, 4, 1), 128T, 2048 B union SMEM (s_x[128] / s_w[64]),
// 0-bank-conflict XOR swizzle, 0-__shfl, 0-atomic, strict 0-ULP vs imma_gr_down_prequant_rN_kernel.
__global__ void __launch_bounds__(128, 4)
imma_gr_down_imma_r8_kernel(const uint4* __restrict__ w,
                            const uint32_t* __restrict__ seg_u32,
                            const float* __restrict__ seg_sc,
                            const uint32_t* __restrict__ seg_su,
                            float* __restrict__ partials,
                            int n_in, int n_out_padded, int rows) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;

    const int k64 = n_in >> 6;
    const int k64_seg = k64 >> 2;
    const int k_u4_seg = k64_seg << 2;
    const int kt_beg = ks * k64_seg;
    const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u
                        + size_t(lane & 63) + size_t(kt_beg) * 256u;

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int rb = b_c8 << 4;

    const int bx_r = lane >> 4;
    const int bx_q = lane & 15;
    const bool act_x = (bx_r < rows);
    const int bx_r_safe = act_x ? bx_r : 0;
    const uint4* xp_row = reinterpret_cast<const uint4*>(
        seg_u32 + (size_t(ks) * 8u + size_t(bx_r_safe)) * 512u);
    const int wr_idx = (bx_r << 4) | (bx_q ^ (bx_r & 7));

    __shared__ union {
        uint4 s_x[128];
        uint32_t s_w[64];
    } sm;
    static_assert(sizeof(sm) <= 2048u, "gr_down_imma_r8 raw SMEM must stay <= 2,048 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(sm.s_x);

    int32_t acc = 0;
    uint32_t wsum = 0u;

    uint4 wc = {0u, 0u, 0u, 0u};
    if (k64_seg > 0 && act_a) wc = wp[0];

#pragma unroll 1
    for (int kt0 = 0; kt0 < k64_seg; kt0 += 4) {
        if (kt0 > 0) __syncthreads(); // WAR barrier before refilling sm.s_x for the next 4-kt pass.
        const int q_abs = (kt0 << 2) + bx_q;
        uint4 xv = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
        if (act_x && q_abs < k_u4_seg) xv = xp_row[size_t(q_abs)];
        sm.s_x[wr_idx] = xv;
        __syncthreads(); // RAW barrier before IMMA B-operand reads.

        const int kt_rem = k64_seg - kt0;
        const int kt_cnt = (kt_rem < 4) ? kt_rem : 4;
#pragma unroll 1
        for (int ks_i = 0; ks_i < kt_cnt; ++ks_i) {
            const int kt = kt0 + ks_i;
            uint4 wn = {0u, 0u, 0u, 0u};
            if (kt + 1 < k64_seg && act_a) wn = wp[size_t(kt + 1) * 256u];

            if (act_a) {
                wsum = __dp4a(wc.x, 0x01010101u, wsum);
                wsum = __dp4a(wc.y, 0x01010101u, wsum);
                wsum = __dp4a(wc.z, 0x01010101u, wsum);
                wsum = __dp4a(wc.w, 0x01010101u, wsum);
            }

            int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
            int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
            if (act_b) {
                const int q0 = ks_i << 2;
                bx = int(sx_u32[((rb | ((q0 | 0) ^ b_c8)) << 2) | b_k4]);
                by = int(sx_u32[((rb | ((q0 | 1) ^ b_c8)) << 2) | b_k4]);
                bz = int(sx_u32[((rb | ((q0 | 2) ^ b_c8)) << 2) | b_k4]);
                bw = int(sx_u32[((rb | ((q0 | 3) ^ b_c8)) << 2) | b_k4]);
            }
            __musa_imma_m16n8k16_mma(&acc, &ax, &bx, &acc, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc, &ay, &by, &acc, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc, &az, &bz, &acc, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc, &aw, &bw, &acc, 0, 0, 0, false, 0, 1);
            wc = wn;
        }
    }

    __syncthreads(); // WAR barrier before reusing sm.s_x as sm.s_w for 64-lane weight-sum reduction.
    if (act_a) sm.s_w[lane] = wsum;
    __syncthreads();

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int mr = sub_g * 16 + r16;
    const uint32_t ws_u = sm.s_w[r16 * 4 + 0] + sm.s_w[r16 * 4 + 1]
                        + sm.s_w[r16 * 4 + 2] + sm.s_w[r16 * 4 + 3];
    if (c8 < rows && mr < n_out_padded) {
        const size_t sc_idx = size_t(ks) * 8u + size_t(c8);
        const int32_t sd = int32_t(uint32_t(acc) - ((ws_u + seg_su[sc_idx]) << 7) + 2048u * 16384u);
        partials[(size_t(c8) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(mr)] = float(sd) * seg_sc[sc_idx];
    }
}

// Wave X39-1b: 128T 4-Cluster Native IMMA GR R8 Up-Gate-Mean (U8 Contig64, 1-pass s_lo, 1 barrier total).
// Grid = 128 CTAs (1.000 full 4-Cluster wave), 128T, 2,112 B SMEM (<= 2,176 B), 0 s_mix, 0-__shfl,
// 0-atomic, 0-bank-conflict XOR swizzle, 4 int32_t accumulators, 128T parallel exact fmaf epilogue, 0-ULP.
template <bool UPDATE_R>
__global__ void __launch_bounds__(128, 4)
imma_gr_up_gate_mean_imma_r8_kernel(const uint32_t* __restrict__ lo_u32,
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
    const int b16 = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int k64 = hc_lr >> 6;
    const int q_lim = hc_lr >> 4;

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int rb = b_c8 << 4;

    const int bx_r = lane >> 4;
    const int bx_q = lane & 15;
    const bool act_x = (bx_r < rows) && (bx_q < q_lim);
    const int bx_r_safe = act_x ? bx_r : 0;
    const int bx_q_safe = act_x ? bx_q : 0;
    const uint4* xp_vec = reinterpret_cast<const uint4*>(lo_u32) + size_t(bx_r_safe) * 16u + size_t(bx_q_safe);
    const int wr_idx = (bx_r << 4) | (bx_q ^ (bx_r & 7));

    __shared__ uint4 s_lo[128];
    __shared__ float s_lo_sc[8];
    __shared__ uint32_t s_lo_su[8];
    static_assert(sizeof(s_lo) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2176u,
                  "gr_up_gate_mean_imma_r8 raw SMEM must stay <= 2,176 B");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(s_lo);

    uint4 xv = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
    if (act_x) xv = xp_vec[0];
    s_lo[wr_idx] = xv;
    if (lane < 8) {
        s_lo_sc[lane] = (lane < rows) ? lo_sc_in[lane] : 0.0f;
        s_lo_su[lane] = (lane < rows) ? lo_su_in[lane] : 0u;
    }
    __syncthreads();

    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    const size_t w_c_stride = size_t(32) * size_t(k64) * 256u;
    const uint4* w_base = w_up + size_t(b64) * size_t(k64) * 256u + size_t(sub16 * 64 + (lane & 63));

#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const int q0 = kt << 2;
        int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
        if (act_b) {
            bx = int(sx_u32[((rb | ((q0 | 0) ^ b_c8)) << 2) | b_k4]);
            by = int(sx_u32[((rb | ((q0 | 1) ^ b_c8)) << 2) | b_k4]);
            bz = int(sx_u32[((rb | ((q0 | 2) ^ b_c8)) << 2) | b_k4]);
            bw = int(sx_u32[((rb | ((q0 | 3) ^ b_c8)) << 2) | b_k4]);
        }
        const uint4* wkt = w_base + size_t(kt) * 256u;
        uint4 wc = {0u, 0u, 0u, 0u};
        if (act_a) wc = wkt[0];
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            uint4 wn = {0u, 0u, 0u, 0u};
            if (c + 1 < 4 && act_a) wn = wkt[size_t(c + 1) * w_c_stride];
            int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
            int32_t acc_c = (c == 0) ? a0 : (c == 1) ? a1 : (c == 2) ? a2 : a3;
            __musa_imma_m16n8k16_mma(&acc_c, &ax, &bx, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &ay, &by, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &az, &bz, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &aw, &bw, &acc_c, 0, 0, 0, false, 0, 1);
            if (c == 0)      a0 = acc_c;
            else if (c == 1) a1 = acc_c;
            else if (c == 2) a2 = acc_c;
            else             a3 = acc_c;
            wc = wn;
        }
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int d = b16 * 16 + r16;

    if constexpr (UPDATE_R) {
        if (c8 < rows) {
            const float ao = prev_ao[size_t(c8) * 2048u + size_t(d)];
#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(c8) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(c8) * 4u + size_t(c)] * 0.25f)));
#endif
                const size_t r_off = (size_t(c8) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }

    const uint32_t bias_u = uint32_t(hc_lr) * 16384u;
    if (c8 < rows) {
        const float lo_sc = s_lo_sc[c8];
        const uint32_t lo_su = s_lo_su[c8];
        auto eval_sig = [&](int c, int32_t a) -> float {
            const int mr = c * 2048 + d;
            const int32_t sd = int32_t(uint32_t(a) - ((wu_sums[mr] + lo_su) << 7) + bias_u);
            const float gate = float(sd) * (wu_scales[mr] * lo_sc);
#if defined(__MUSA_ARCH__)
            return herd::musa_math::sigmoidf_fast(gate);
#else
            return 1.0f / (1.0f + __expf(-gate));
#endif
        };
        const float m0 = fmaf(gr_xn[(size_t(c8) * 4u + 0u) * 2048u + size_t(d)], eval_sig(0, a0), 0.0f);
        const float mh01 = fmaf(gr_xn[(size_t(c8) * 4u + 1u) * 2048u + size_t(d)], eval_sig(1, a1), m0);
        const float m2 = fmaf(gr_xn[(size_t(c8) * 4u + 2u) * 2048u + size_t(d)], eval_sig(2, a2), 0.0f);
        const float mh23 = fmaf(gr_xn[(size_t(c8) * 4u + 3u) * 2048u + size_t(d)], eval_sig(3, a3), m2);
        out_mixed[size_t(c8) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
    }
}

// Wave X39-1b: 128T 4-Cluster Fused Finish + Lo-Quant + Native IMMA GR R8 Up-Gate-Mean.
// Phase 1 writes packed uint32_t directly into XOR-swizzled s_lo[128] (0 extra copy, 0 extra barrier).
// Grid = 128 CTAs, 128T, 2,656 B SMEM (<= 2,700 B), 0-__shfl, 0-atomic, strict 0-ULP vs finish_lo + up.
template <bool UPDATE_R>
__global__ void __launch_bounds__(128, 4)
imma_gr_finish_up_imma_r8_kernel(const float* __restrict__ partials,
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
                                 float* __restrict__ r_io = nullptr,
                                 const float* __restrict__ prev_ao = nullptr,
                                 const float* __restrict__ prev_inj = nullptr) {
    if (rows <= 0) return;
    const int b16 = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub16 = b16 & 3;
    const int k64 = hc_lr >> 6;
    const int n4 = hc_lr >> 2;

    __shared__ uint4 s_lo[128];
    __shared__ float s_qf[64];
    __shared__ uint32_t s_qu[64];
    __shared__ float s_q8[8];
    __shared__ float s_lo_sc[8];
    __shared__ uint32_t s_lo_su[8];
    static_assert(sizeof(s_lo) + sizeof(s_qf) + sizeof(s_qu) + sizeof(s_q8) +
                  sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2700u,
                  "gr_finish_up_imma_r8 raw SMEM must stay <= 2,700 B");
    uint32_t* const sx_u32 = reinterpret_cast<uint32_t*>(s_lo);

    // Initialize full s_lo/meta before Sync A so inactive rows (r >= rows) and hc_lr=128 upper half are clean.
    s_lo[lane] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    if (lane < 8) {
        s_lo_sc[lane] = 0.0f;
        s_lo_su[lane] = 0u;
    }

    const size_t pad_s = size_t(down_n_pad);
    float4 wds4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane < n4) {
        const float4 raw_wds = reinterpret_cast<const float4*>(wd_scales)[lane];
        wds4 = make_float4(raw_wds.x * down_out_scale, raw_wds.y * down_out_scale,
                           raw_wds.z * down_out_scale, raw_wds.w * down_out_scale);
    }
    const float wds_inj = (b16 == 0 && fused_inj && out_inj && lane < 4)
                              ? (wd_scales[hc_lr + lane] * down_out_scale)
                              : 0.0f;

    auto silu_eval = [](float v) -> float {
#if defined(__MUSA_ARCH__)
        return v * herd::musa_math::sigmoidf_fast(v);
#else
        return v / (1.0f + __expf(-v));
#endif
    };

    // Phase 1: 64T float4 0-shfl fused finish_lo_quant writing directly into XOR-swizzled s_lo.
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const float* pbase = partials + size_t(r) * 4u * pad_s;
        if (b16 == 0 && fused_inj && out_inj && lane < 4) {
            const size_t mr = size_t(hc_lr + lane);
            const float sum4_inj = ((pbase[0u * pad_s + mr] + pbase[1u * pad_s + mr])
                                  + pbase[2u * pad_s + mr]) + pbase[3u * pad_s + mr];
            out_inj[size_t(r) * 4u + size_t(lane)] = sum4_inj * wds_inj;
        }
        float4 y4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane < n4) {
            const float4 p0 = reinterpret_cast<const float4*>(pbase + 0u * pad_s)[lane];
            const float4 p1 = reinterpret_cast<const float4*>(pbase + 1u * pad_s)[lane];
            const float4 p2 = reinterpret_cast<const float4*>(pbase + 2u * pad_s)[lane];
            const float4 p3 = reinterpret_cast<const float4*>(pbase + 3u * pad_s)[lane];
            const float vx = ((((p0.x + p1.x) + p2.x) + p3.x) * wds4.x) * 0.25f;
            const float vy = ((((p0.y + p1.y) + p2.y) + p3.y) * wds4.y) * 0.25f;
            const float vz = ((((p0.z + p1.z) + p2.z) + p3.z) * wds4.z) * 0.25f;
            const float vw = ((((p0.w + p1.w) + p2.w) + p3.w) * wds4.w) * 0.25f;
            y4 = make_float4(silu_eval(vx), silu_eval(vy), silu_eval(vz), silu_eval(vw));
            if (b16 == 0 && gr_lo) {
                reinterpret_cast<float4*>(gr_lo + size_t(r) * size_t(hc_lr))[lane] = y4;
            }
            s_qf[lane] = fmaxf(fmaxf(fabsf(y4.x), fabsf(y4.y)), fmaxf(fabsf(y4.z), fabsf(y4.w)));
        }
        __syncthreads(); // Sync A: s_lo zero-init done (r==0), s_qf ready, previous s_qu ready.
        if (lane < 8) {
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = lane * 8 + k;
                if (idx < n4) m = fmaxf(m, s_qf[idx]);
            }
            s_q8[lane] = m;
        }
        if (r > 0 && lane == 0) {
            uint32_t prev_su = 0u;
#pragma unroll 1
            for (int k = 0; k < n4; ++k) prev_su += s_qu[k];
            s_lo_su[r - 1] = prev_su;
        }
        __syncthreads(); // Sync B: s_q8 ready, s_qf retired, previous s_qu retired.
        const float row_amax = fmaxf(fmaxf(fmaxf(s_q8[0], s_q8[1]), fmaxf(s_q8[2], s_q8[3])),
                                     fmaxf(fmaxf(s_q8[4], s_q8[5]), fmaxf(s_q8[6], s_q8[7])));
        if (lane < n4) {
            uint32_t lsum = 0u;
            uint32_t packed = 0x80808080u;
            if (row_amax > 0.0f) {
                const float lo_inv = 127.0f / row_amax;
                packed = pack4_u8_from_f4(y4, lo_inv, lsum);
            } else {
                lsum = 4u * 128u;
            }
            const int sw_idx = ((((r << 4) | ((lane >> 2) ^ (r & 7))) << 2) | (lane & 3));
            sx_u32[sw_idx] = packed;
            s_qu[lane] = lsum;
        }
        if (lane == 0) {
            s_lo_sc[r] = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
        }
    }
    __syncthreads(); // Final row s_lo + s_qu ready.
    if (lane == 0) {
        uint32_t last_su = 0u;
#pragma unroll 1
        for (int k = 0; k < n4; ++k) last_su += s_qu[k];
        s_lo_su[rows - 1] = last_su;
    }
    __syncthreads(); // Ensure s_lo_su[rows - 1] visible to all lanes.

    // Phase 2: 128T Native IMMA w_up + exact fmaf gate_mean epilogue.
    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int rb = b_c8 << 4;

    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    const size_t w_c_stride = size_t(32) * size_t(k64) * 256u;
    const uint4* w_base = w_up + size_t(b64) * size_t(k64) * 256u + size_t(sub16 * 64 + (lane & 63));

#pragma unroll 1
    for (int kt = 0; kt < k64; ++kt) {
        const int q0 = kt << 2;
        int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
        if (act_b) {
            bx = int(sx_u32[((rb | ((q0 | 0) ^ b_c8)) << 2) | b_k4]);
            by = int(sx_u32[((rb | ((q0 | 1) ^ b_c8)) << 2) | b_k4]);
            bz = int(sx_u32[((rb | ((q0 | 2) ^ b_c8)) << 2) | b_k4]);
            bw = int(sx_u32[((rb | ((q0 | 3) ^ b_c8)) << 2) | b_k4]);
        }
        const uint4* wkt = w_base + size_t(kt) * 256u;
        uint4 wc = {0u, 0u, 0u, 0u};
        if (act_a) wc = wkt[0];
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            uint4 wn = {0u, 0u, 0u, 0u};
            if (c + 1 < 4 && act_a) wn = wkt[size_t(c + 1) * w_c_stride];
            int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
            int32_t acc_c = (c == 0) ? a0 : (c == 1) ? a1 : (c == 2) ? a2 : a3;
            __musa_imma_m16n8k16_mma(&acc_c, &ax, &bx, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &ay, &by, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &az, &bz, &acc_c, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc_c, &aw, &bw, &acc_c, 0, 0, 0, false, 0, 1);
            if (c == 0)      a0 = acc_c;
            else if (c == 1) a1 = acc_c;
            else if (c == 2) a2 = acc_c;
            else             a3 = acc_c;
            wc = wn;
        }
    }

    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const int d = b16 * 16 + r16;

    if constexpr (UPDATE_R) {
        if (c8 < rows) {
            const float ao = prev_ao[size_t(c8) * 2048u + size_t(d)];
#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
#if defined(__MUSA_ARCH__)
                const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(c8) * 4u + size_t(c)] * 0.25f);
#else
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(c8) * 4u + size_t(c)] * 0.25f)));
#endif
                const size_t r_off = (size_t(c8) * 4u + size_t(c)) * 2048u + size_t(d);
                r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
            }
        }
    }

    const uint32_t bias_u = uint32_t(hc_lr) * 16384u;
    if (c8 < rows) {
        const float lo_sc = s_lo_sc[c8];
        const uint32_t lo_su = s_lo_su[c8];
        auto eval_sig = [&](int c, int32_t a) -> float {
            const int mr = c * 2048 + d;
            const int32_t sd = int32_t(uint32_t(a) - ((wu_sums[mr] + lo_su) << 7) + bias_u);
            const float gate = float(sd) * (wu_scales[mr] * lo_sc);
#if defined(__MUSA_ARCH__)
            return herd::musa_math::sigmoidf_fast(gate);
#else
            return 1.0f / (1.0f + __expf(-gate));
#endif
        };
        const float m0 = fmaf(gr_xn[(size_t(c8) * 4u + 0u) * 2048u + size_t(d)], eval_sig(0, a0), 0.0f);
        const float mh01 = fmaf(gr_xn[(size_t(c8) * 4u + 1u) * 2048u + size_t(d)], eval_sig(1, a1), m0);
        const float m2 = fmaf(gr_xn[(size_t(c8) * 4u + 2u) * 2048u + size_t(d)], eval_sig(2, a2), 0.0f);
        const float mh23 = fmaf(gr_xn[(size_t(c8) * 4u + 3u) * 2048u + size_t(d)], eval_sig(3, a3), m2);
        out_mixed[size_t(c8) * 2048u + size_t(d)] = (mh01 + mh23) * 0.25f;
    }
}

bool imma_gr_r8_imma_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                               float* r_io, const float* block_out, const float* prev_inj,
                                               const float* w_norm, float* gr_xn, float* gr_lo,
                                               float* out_inj, float* out_mixed,
                                               int hc_lr, int n_embd, int hc, int rows, float eps,
                                               bool write_prev, bool fused_inj,
                                               const ImmaGrFusedMoeCombine* moe_combine,
                                               void* work_scratch, size_t work_bytes, void* stream) {
    if (!musa_gr_r8_imma_enabled()) return false;
    if (w_down.is_u4 || w_up.is_u4) return false;
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 2 || rows > 8) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    const int n_pad = (w_down.n_out_padded > 0) ? w_down.n_out_padded : w_down.n_out;
    if (n_pad < w_down.n_out || (n_pad & 63) != 0) return false;
    if (fused_inj && w_down.n_out < hc_lr + 4) return false;
    if (!fused_inj && w_down.n_out < hc_lr) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn) | reinterpret_cast<uintptr_t>(work_scratch)) & 15u) != 0u)
        return false;

    const bool do_moe = (moe_combine != nullptr);
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    constexpr bool gr_inplace_r = true;

    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t comb_b = do_moe ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t));
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    if (part_b + comb_b + seg_u32_b + seg_meta_b > work_bytes) return false;

    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* comb_buf = do_moe ? reinterpret_cast<float*>(sb + part_b) : nullptr;
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + comb_b + seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + seg_u32_b + 32u * sizeof(float));

    const auto* wdb = static_cast<const uint8_t*>(w_down.base);
    const auto* wd_u4 = reinterpret_cast<const uint4*>(wdb);
    const auto* wd_sc = reinterpret_cast<const float*>(wdb + w_down.scales_off);

    const auto* wub = static_cast<const uint8_t*>(w_up.base);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(wub);
    const auto* wu_sc = reinterpret_cast<const float*>(wub + w_up.scales_off);
    const auto* wu_su = reinterpret_cast<const uint32_t*>(wub + w_up.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);

    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;
    const bool inplace_r_in_prep = gr_inplace_r && (do_moe || write_prev);

    // Launch 1: 4*rows-CTA Prep + Norm + Segmented Quant (U8 weights -> no smooth scale).
    const dim3 prep_grid(4u, unsigned(rows));
    if (do_moe) {
        if (inplace_r_in_prep) {
            imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                moe_combine->inject, w_norm, nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            update_r = false;
        } else {
            imma_gr_prep_norm_quant_kernel<true, false, false><<<prep_grid, 256, 0, s>>>(
                r_io, nullptr, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                moe_combine->inject, w_norm, nullptr, gr_xn, comb_buf,
                fast_seg_u32, fast_seg_sc, fast_seg_su, moe_combine->n_used, eps);
            upd_ao = comb_buf;
            upd_inj = moe_combine->inject;
            update_r = true;
        }
    } else if (write_prev) {
        if (inplace_r_in_prep) {
            imma_gr_prep_norm_quant_kernel<false, true, true><<<prep_grid, 256, 0, s>>>(
                r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                prev_inj, w_norm, nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            update_r = false;
        } else {
            imma_gr_prep_norm_quant_kernel<false, true, false><<<prep_grid, 256, 0, s>>>(
                r_io, block_out, nullptr, nullptr, nullptr, nullptr,
                prev_inj, w_norm, nullptr, gr_xn, nullptr,
                fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        }
    } else {
        imma_gr_prep_norm_quant_kernel<false, false, false><<<prep_grid, 256, 0, s>>>(
            r_io, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, w_norm, nullptr, gr_xn, nullptr,
            fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    }

    // Launch 2: Down Prequant (opt-in 128T 4-kt IMMA down vs proven 256T down_prequant_rN<2/4/8>).
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const dim3 dgrid(unsigned((n_act + 15) / 16), 4u, 1u);
    if (musa_gr_r8_imma_down_enabled() && ((reinterpret_cast<uintptr_t>(fast_seg_u32) & 15u) == 0u)) {
        imma_gr_down_imma_r8_kernel<<<dgrid, 128, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    } else if (rows <= 2) {
        imma_gr_down_prequant_rN_kernel<2, false><<<dgrid, 256, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    } else if (rows == 3) {
        imma_gr_down_prequant_rN_kernel<3, false><<<dgrid, 256, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    } else if (rows <= 4) {
        imma_gr_down_prequant_rN_kernel<4, false><<<dgrid, 256, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    } else {
        imma_gr_down_prequant_rN_kernel<8, false><<<dgrid, 256, 0, s>>>(
            wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
    }

    // Launch 3 (fused) or Launch 3+4 (split): Finish + Lo-Quant + 128T Native IMMA Up-Gate-Mean.
    const int fuse_mode = musa_gr_r8_imma_fuse_finish_mode();
    const bool fuse_fin = ((fuse_mode == 1 && rows <= 2) ||
                           (fuse_mode == 2 && rows <= 4) ||
                           (fuse_mode == 3 && rows <= 8)) &&
                          (!gr_lo || ((reinterpret_cast<uintptr_t>(gr_lo) & 15u) == 0u)) &&
                          ((reinterpret_cast<uintptr_t>(wd_sc) & 15u) == 0u);
    if (fuse_fin) {
        if (update_r) {
            imma_gr_finish_up_imma_r8_kernel<true><<<128u, 128, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                r_io, upd_ao, upd_inj);
        } else {
            imma_gr_finish_up_imma_r8_kernel<false><<<128u, 128, 0, s>>>(
                partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
                wu_u4, wu_sc, wu_su, gr_xn, out_mixed, w_up.out_scale, hc_lr, rows,
                nullptr, nullptr, nullptr);
        }
    } else {
        auto* lo_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
        auto* lo_sc_buf = reinterpret_cast<float*>(sb + part_b + comb_b + 2048u);
        auto* lo_su_buf = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + 2048u + 32u);
        imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256, 0, s>>>(
            partials, wd_sc, w_down.out_scale, n_pad, gr_lo, out_inj, fused_inj,
            lo_u32, lo_sc_buf, lo_su_buf, w_up.out_scale, hc_lr);
        if (update_r) {
            imma_gr_up_gate_mean_imma_r8_kernel<true><<<128u, 128, 0, s>>>(
                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed,
                r_io, upd_ao, upd_inj, hc_lr, rows);
        } else {
            imma_gr_up_gate_mean_imma_r8_kernel<false><<<128u, 128, 0, s>>>(
                lo_u32, lo_sc_buf, lo_su_buf, wu_u4, wu_sc, wu_su, gr_xn, out_mixed,
                r_io, nullptr, nullptr, hc_lr, rows);
        }
    }
    return true;
}
#else
bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean(const ImmaGrMatDesc&, const ImmaGrMatDesc&,
                                                          float*, const float*, const float*, const float*,
                                                          float*, float*, float*, float*, int, int, int, int,
                                                          float, bool, bool, const ImmaGrFusedMoeCombine*,
                                                          void*, size_t, void*) {
    return false;
}
bool imma_gr_r8_imma_norm_down_and_up_gate_mean(const ImmaGrMatDesc&, const ImmaGrMatDesc&,
                                                float*, const float*, const float*, const float*,
                                                float*, float*, float*, float*, int, int, int, int,
                                                float, bool, bool, const ImmaGrFusedMoeCombine*,
                                                void*, size_t, void*) {
    return false;
}
#endif // defined(__MUSA_BUILD__)

bool imma_mixed_u4u8_decode(const ImmaGrMatDesc* mats, float* const* ys, int count,
                            const float* x, int rows, void* stream) {
    if (!mats || !ys || !x || !stream) return false;
    if (rows < 1 || rows > 8) return false;
    if (count < 2 || count > 5) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) return false;
    int nb[5]{};
    int total_nb = 0;
    bool any_u3 = false;
    for (int i = 0; i < count; ++i) {
        const auto& m = mats[i];
        if (!m.base || !ys[i] || m.n_in != 2048 || m.n_out < 1) return false;
        const int np = (m.n_out_padded > 0) ? m.n_out_padded : m.n_out;
        if ((np & 63) != 0 || np < m.n_out) return false;
        nb[i] = np >> 6;
        total_nb += nb[i];
        if (m.is_u3) any_u3 = true;
    }
    if (total_nb <= 0) return false;
    auto s = static_cast<cudaStream_t>(stream);
    if (any_u3) {
        // Wave I: Dedicated 0-LMEM U3_g256 + U8 2-matrix kernel (GDN wqkv_gate U3 + ssm_beta_alpha U8).
        // Any other U3 combination (or rows > 2) fails closed cleanly to prequant loop.
        if (rows <= 2 && count == 2 && mats[0].is_u3 && !mats[1].is_u3 && !mats[1].is_u4) {
            if (rows == 1) {
                imma_mixed2_u3u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    x,
                    mats[0].base, mats[0].scales_off, ys[0], mats[0].n_out, nb[0], mats[0].out_scale,
                    mats[1].base, mats[1].scales_off, mats[1].wsums_off, ys[1], mats[1].n_out, nb[1], mats[1].out_scale);
            } else {
                imma_mixed2_u3u8_r2_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    x, rows,
                    mats[0].base, mats[0].scales_off, ys[0], mats[0].n_out, nb[0], mats[0].out_scale,
                    mats[1].base, mats[1].scales_off, mats[1].wsums_off, ys[1], mats[1].n_out, nb[1], mats[1].out_scale);
            }
            return true;
        }
        return false;
    }
    // Wave L5 (P0-3): Stable host-side U8-first partition for non-U3 mixed projections.
    // Places 32-step U8 small matrices (GDN ba, QSA wk/wv) at blk 0.. so the final partial wave
    // on 32 MPs executes 2x shorter 16-step U4 blocks (wqkv_gate/wq) instead of a lone slow U8 CTA!
    ImmaGrMatDesc om[5]{};
    float* oy[5]{};
    int onb[5]{};
    {
